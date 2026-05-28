import logging

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from modules import devices, images, scripts, shared
from modules.sd_samplers_common import images_tensor_to_samples


logger = logging.getLogger(__name__)
_PATCHED_MODEL_WRAPPERS = []


def _restore_wrappers():
    global _PATCHED_MODEL_WRAPPERS
    for unet, had_wrapper, original_wrapper in reversed(_PATCHED_MODEL_WRAPPERS):
        try:
            options = getattr(unet, "model_options", None)
            if not isinstance(options, dict):
                continue
            current = options.get("model_function_wrapper")
            if getattr(current, "_anima_reference_img2img_wrapper", False):
                if had_wrapper:
                    options["model_function_wrapper"] = original_wrapper
                else:
                    options.pop("model_function_wrapper", None)
        except Exception:
            logger.exception("Failed to restore Anima reference wrapper")
    _PATCHED_MODEL_WRAPPERS = []


def _call_model(apply_model, args, previous_wrapper):
    if previous_wrapper is not None:
        return previous_wrapper(apply_model, args)
    c = args.get("c", {})
    return apply_model(args.get("input"), args.get("timestep"), **c)


def _fit_reference_to_input(ref, x):
    if ref.ndim == 4:
        ref = ref.unsqueeze(2)
    if ref.ndim != 5:
        raise ValueError(f"Reference latent must be 4D or 5D, got {tuple(ref.shape)}")

    ref = ref.to(device=x.device, dtype=x.dtype)

    if ref.shape[-2:] != x.shape[-2:]:
        ref = F.interpolate(
            ref,
            size=(ref.shape[2], x.shape[-2], x.shape[-1]),
            mode="trilinear",
            align_corners=False,
        )

    batch_x = x.shape[0]
    batch_ref = ref.shape[0]
    if batch_ref != batch_x:
        if batch_x % batch_ref == 0:
            ref = ref.repeat(batch_x // batch_ref, 1, 1, 1, 1)
        elif batch_ref == 1:
            ref = ref.expand(batch_x, -1, -1, -1, -1)
        else:
            raise ValueError(f"Cannot match reference batch {batch_ref} to sampling batch {batch_x}")

    return ref


def _install_reference_wrapper(unet, reference_latents):
    options = getattr(unet, "model_options", None)
    if not isinstance(options, dict):
        return False, "Current UNet has no model_options dict"

    existing = options.get("model_function_wrapper")
    if getattr(existing, "_anima_reference_img2img_wrapper", False):
        existing._anima_reference_img2img_latents = reference_latents
        existing._anima_reference_img2img_logged_call = False
        existing._anima_reference_img2img_logged_output = False
        return True, "updated"

    had_wrapper = "model_function_wrapper" in options

    def reference_wrapper(apply_model, args):
        x = args.get("input")
        refs = getattr(reference_wrapper, "_anima_reference_img2img_latents", None) or []
        if not refs or not isinstance(x, torch.Tensor):
            return _call_model(apply_model, args, existing)

        if x.ndim != 5:
            if not getattr(reference_wrapper, "_anima_reference_warned_ndim", False):
                logger.warning("Anima Reference: expected 5D Anima/Cosmos latent, got %s; bypassing.", tuple(x.shape))
                reference_wrapper._anima_reference_warned_ndim = True
            return _call_model(apply_model, args, existing)

        original_t = x.shape[2]
        extended = x
        try:
            for ref in refs:
                extended = torch.cat([extended, _fit_reference_to_input(ref, extended)], dim=2)
        except Exception:
            logger.exception("Anima Reference: failed to prepare reference latent; bypassing.")
            return _call_model(apply_model, args, existing)

        if not getattr(reference_wrapper, "_anima_reference_img2img_logged_call", False):
            logger.info(
                "Anima Reference: wrapper active. sample_shape=%s ref_shapes=%s extended_shape=%s",
                tuple(x.shape),
                [tuple(ref.shape) for ref in refs],
                tuple(extended.shape),
            )
            reference_wrapper._anima_reference_img2img_logged_call = True

        patched_args = args.copy()
        patched_args["input"] = extended
        out = _call_model(apply_model, patched_args, existing)
        if isinstance(out, torch.Tensor) and out.ndim == 5:
            out = out[:, :, :original_t, :, :]
            if not getattr(reference_wrapper, "_anima_reference_img2img_logged_output", False):
                logger.info("Anima Reference: wrapper output cropped. output_shape=%s original_time=%s", tuple(out.shape), original_t)
                reference_wrapper._anima_reference_img2img_logged_output = True
        return out

    reference_wrapper._anima_reference_img2img_wrapper = True
    reference_wrapper._anima_reference_img2img_latents = reference_latents
    reference_wrapper._anima_reference_img2img_logged_call = False
    reference_wrapper._anima_reference_img2img_logged_output = False
    options["model_function_wrapper"] = reference_wrapper
    _PATCHED_MODEL_WRAPPERS.append((unet, had_wrapper, existing))
    return True, "installed"


def _pil_to_tensor(image):
    if not isinstance(image, Image.Image):
        raise ValueError("Reference image is empty")
    image = image.convert("RGB")
    array = np.asarray(image).astype(np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    return tensor


def _as_pil_image(image):
    if image is None:
        return None
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, np.ndarray):
        return Image.fromarray(image)
    return None


def _first_init_image(p):
    init_images = getattr(p, "init_images", None) or []
    for image in init_images:
        image = _as_pil_image(image)
        if image is not None:
            return image
    return None


def _img2img_resize_mode(p):
    try:
        return int(getattr(p, "resize_mode", 1))
    except Exception:
        return 1


def _prepare_reference_image(p, image):
    if image is None:
        return None

    image = images.flatten(image.convert("RGBA"), shared.opts.img2img_background_color)
    img2img_resize_mode = _img2img_resize_mode(p)
    if img2img_resize_mode != 3:
        image = images.resize_image(img2img_resize_mode, image, int(p.width), int(p.height))
    return image


def _encode_reference(p, image):
    image = _prepare_reference_image(p, image)
    if image is None:
        return None

    tensor = _pil_to_tensor(image)
    with torch.inference_mode(), devices.autocast():
        latent = images_tensor_to_samples(tensor, model=p.sd_model).detach()
    if latent.ndim == 4 and getattr(p.sd_model, "is_wan", False):
        latent = latent.unsqueeze(2)
    return latent


class Script(scripts.Script):
    def title(self):
        return "参考图（Anima）"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if is_img2img else False

    def ui(self, is_img2img):
        with gr.Accordion("参考图（Anima）", open=False, elem_id=self.elem_id("accordion")):
            enabled = gr.Checkbox(label="启用参考图", value=False, elem_id=self.elem_id("enabled"))

        return [enabled]

    def before_process(self, p, enabled, *args):
        _restore_wrappers()
        reference_image = _first_init_image(p) if enabled else None
        p._anima_reference_img2img_resolved_image = reference_image
        p._anima_reference_img2img_enabled = bool(enabled and reference_image is not None)
        p._anima_reference_img2img_latents = None
        p._anima_reference_img2img_wrapper_status = None
        p._anima_reference_img2img_logged_no_refs = False

        if not enabled:
            logger.info("Anima Reference: disabled; img2img input will not be injected.")
            return
        if reference_image is None:
            logger.warning("Anima Reference: enabled but no img2img input image was found; injection is disabled for this run.")
            return

        logger.info(
            "Anima Reference: enabled; using img2img input image as reference. source_size=%sx%s target_size=%sx%s resize_mode=%s",
            reference_image.width,
            reference_image.height,
            getattr(p, "width", None),
            getattr(p, "height", None),
            _img2img_resize_mode(p),
        )

    def process(self, p, enabled, *args):
        reference_image = getattr(p, "_anima_reference_img2img_resolved_image", None)
        if not getattr(p, "_anima_reference_img2img_enabled", False) or reference_image is None:
            return
        if not getattr(p.sd_model, "is_wan", False):
            logger.warning("Anima Reference: current model does not look like Anima/Cosmos/Wan; wrapper will bypass if latent is not 5D.")

        try:
            latent = _encode_reference(p, reference_image)
        except Exception:
            logger.exception("Anima Reference: failed to encode reference image")
            return

        if latent is None:
            logger.warning("Anima Reference: reference image encoded to None; injection is disabled for this run.")
            return
        p._anima_reference_img2img_enabled = True
        p._anima_reference_img2img_latents = [latent]
        p.extra_generation_params["Anima Reference"] = "enabled"
        p.extra_generation_params["Anima Reference Source"] = "img2img input"
        p.extra_generation_params["Anima Reference Resize"] = "follow img2img"
        logger.info(
            "Anima Reference: reference latent encoded. latent_shape=%s dtype=%s device=%s",
            tuple(latent.shape),
            latent.dtype,
            latent.device,
        )

    def process_batch(self, p, enabled, *args, **kwargs):
        self._ensure_wrapper(p)

    def process_before_every_sampling(self, p, enabled, *args, **kwargs):
        self._ensure_wrapper(p)

    def _ensure_wrapper(self, p):
        refs = getattr(p, "_anima_reference_img2img_latents", None)
        if not refs:
            if getattr(p, "_anima_reference_img2img_enabled", False) and not getattr(p, "_anima_reference_img2img_logged_no_refs", False):
                logger.warning("Anima Reference: enabled but no reference latent is available; wrapper was not installed.")
                p._anima_reference_img2img_logged_no_refs = True
            return
        try:
            unet = p.sd_model.forge_objects.unet
        except Exception:
            logger.exception("Anima Reference: cannot access current Forge UNet")
            return
        ok, status = _install_reference_wrapper(unet, refs)
        p._anima_reference_img2img_wrapper_status = status if ok else "failed"
        if ok:
            logger.info("Anima Reference: model wrapper %s. refs=%d", status, len(refs))
        else:
            logger.warning("Anima Reference: model wrapper not installed: %s", status)

    def postprocess(self, p, processed, enabled, *args):
        _restore_wrappers()
        logger.info(
            "Anima Reference: finished. enabled=%s latent_ready=%s wrapper_status=%s",
            bool(enabled),
            bool(getattr(p, "_anima_reference_img2img_latents", None)),
            getattr(p, "_anima_reference_img2img_wrapper_status", None),
        )
        p._anima_reference_img2img_latents = None
