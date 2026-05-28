# Anima Reference Img2Img for Forge Classic Neo

Adds an img2img script panel named **参考图（Anima）**.

When enabled, the script uses the normal Forge img2img input image as the Anima reference image. It encodes that image to latent with the currently loaded Forge VAE, then temporarily patches the current Anima/Cosmos-style UNet wrapper so the reference latent is concatenated on the latent time axis during sampling. The model output is cropped back to the original time length after each UNet call.

This is intended for Anima/Cosmos models that use 5D latent tensors. For ordinary SD/SDXL/Flux image models, the wrapper bypasses itself.

## Usage

1. Restart WebUI after installing the extension.
2. Open img2img.
3. Put the source image in the normal img2img input area.
4. Expand **参考图（Anima）** in the script panel area and enable it.
5. Use the normal img2img sampler, size, resize mode, denoising, batch count, CFG, Shift, and other settings.
6. Generate with an Anima/Cosmos-compatible model.

The plugin UI intentionally only contains an enable/disable checkbox. All image source, resolution, resize, and generation behavior comes from Forge img2img itself.

## Logging

The console log reports whether the plugin is disabled, enabled without an input image, successfully encoded the reference latent, installed/updated the model wrapper, and whether the wrapper actually became active during sampling. Look for lines starting with `Anima Reference:`.

## Compatibility Notes

- This is a WebUI/Forge adaptation of the reference latent injection idea from `Mirumo0u0/ComfyUI-Cosmos-Reference`.
- It patches `model_options["model_function_wrapper"]` only while a generation is active and restores the previous wrapper afterward.
- It chains with an existing wrapper when one is already installed, but extensions that also alter the same wrapper can still conflict depending on load order.
- Reference image resizing follows Forge img2img's own resize mode so the encoded latent spatial shape follows the sampled latent.

## License

This extension contains derivative logic adapted from:

- https://github.com/Mirumo0u0/ComfyUI-Cosmos-Reference

The upstream project is licensed under Apache-2.0. See `NOTICE` and `THIRD_PARTY_LICENSES/ComfyUI-Cosmos-Reference-Apache-2.0.txt`.
