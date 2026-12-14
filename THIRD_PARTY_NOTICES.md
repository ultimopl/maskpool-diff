# Third-Party Notices

MaskPool-Diff's original source code is licensed under the [MIT License](LICENSE).
That license applies **only** to original MaskPool-Diff contributions and grants
no additional rights to third-party code, models, or weights referenced or
downloaded separately by users.

## Upstream Code & Dependencies

### stable-diffusion.cpp & Bundled Third-Party Libraries
- **Upstream:** [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp),
  [jahu00/stable-diffusion.cpp (`rd-flow-64` branch)](https://github.com/jahu00/stable-diffusion.cpp/tree/rd-flow-64)
- **Pinned build revision:** `7e14e72`
- **License:** MIT License ([upstream LICENSE](https://github.com/jahu00/stable-diffusion.cpp/blob/7e14e72/LICENSE))
- **Usage:** C++ patches (`patches/sd-cpp-rdflow-maskpool.patch`,
  `patches/sd-cpp-qwen-image-maskpool.patch`) apply on top of
  `jahu00/stable-diffusion.cpp@7e14e72`. Prebuilt `sd-cli` and `sd-server`
  release archives compiled from this tree bundle the exact verbatim upstream
  license files under `licenses/`:
  - `licenses/LICENSE-stable-diffusion.cpp` (from `sd-cpp/LICENSE` at `7e14e72`)
  - `licenses/LICENSE-ggml` (from `sd-cpp/ggml/LICENSE` at submodule `e9e6fe2c4c`, [ggml](https://github.com/ggml-org/ggml))
  - `licenses/LICENSE-darts_clone.txt` (from `sd-cpp/thirdparty/LICENSE.darts_clone.txt` at `7e14e72`)
  - `licenses/COPYING-oniguruma` (from `sd-cpp/thirdparty/oniguruma/COPYING` at `7e14e72`)
  - `licenses/LICENSE-utf8proc.md` (from `sd-cpp/thirdparty/utf8proc/LICENSE.md` at `7e14e72`)
  - `licenses/LICENSE-sageattention` (CUDA archives only; from `sd-cpp/src/core/cuda/sageattention/LICENSE` at `7e14e72`)

### Retro Diffusion — RD Flow 64 Inference Code
- **Upstream:** [Retro-Diffusion/rd-flow-64](https://github.com/Retro-Diffusion/rd-flow-64)
- **License:** MIT License ([LICENSE](https://github.com/Retro-Diffusion/rd-flow-64/blob/main/LICENSE))
- **Copyright:** Astropulse / Retro Diffusion
- **Usage:** MaskPool-Diff's Python integration wraps the external `rdflow`
  `Pipeline` and model forward pass at runtime; RD Flow 64 weights are never
  bundled in this repository or its release archives.

## Third-Party Model Weights (Downloaded Separately by Users)

### RD Flow 64 Model Weights
- **Upstream:** [RD Flow 64 by Retro Diffusion](https://retrodiffusion.ai)
  ([MODEL_LICENSE.md](https://github.com/Retro-Diffusion/rd-flow-64/blob/main/MODEL_LICENSE.md))
- **Terms summary (upstream license governs):**
  - Limited to **noncommercial use** unless separate written permission is
    obtained from Astropulse.
  - Quantized and converted copies (including GGUF files) count as derivatives.
  - **No training on outputs (Section 4):** Generated images (including alpha
    channels or masks extracted from them) must not be used to train or improve
    machine learning models.

### Qwen Models & Prompt Reader
- **Upstream:** [Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511),
  [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
- **License:** Apache License 2.0 (see upstream `LICENSE` and `NOTICE` files
  for exact version terms).
