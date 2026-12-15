# MaskPool-Diff Quick Start & Setup Guide

MaskPool-Diff speeds up Diffusion Transformers on sprites, characters, icons, and isolated objects by pooling flat/transparent background patches into **1 shared background token** — with **zero retraining**.

---

## 1. Choose Your Path

| Goal | Recommended Setup | Needs Compilation? |
|---|---|---|
| Fastest local CLI / server (`rd-flow-64`, `Qwen-Image-Edit`, `FLUX.2`) | [Prebuilt `v0.1.1` binaries](#2-prebuilt-binaries-vulkan--cuda) | No |
| Integrate into a Python / PyTorch script | [Python API (`maskpool_diff`)](#3-python-api--tests) | No |
| Visual workflow in ComfyUI (local or remote BC-250 / Colab) | [ComfyUI custom nodes](#4-comfyui-setup) | No |

---

## 2. Prebuilt Binaries (Vulkan & CUDA)

Download `sd-cli` and `sd-server` from [**Releases (`v0.1.1`)**](https://github.com/ultimopl/maskpool-diff/releases/tag/v0.1.1):

### Linux x86_64 — Vulkan (AMD / Intel / NVIDIA)
```bash
curl -LO https://github.com/ultimopl/maskpool-diff/releases/download/v0.1.1/maskpool-diff-sd-cpp-linux-x64-vulkan.tar.gz
curl -LO https://github.com/ultimopl/maskpool-diff/releases/download/v0.1.1/SHA256SUMS-vulkan.txt
sha256sum -c SHA256SUMS-vulkan.txt
tar -xzf maskpool-diff-sd-cpp-linux-x64-vulkan.tar.gz
```

### Linux x86_64 — CUDA 12.6 (NVIDIA T4 / RTX 30–40 / A100 / H100)
```bash
curl -LO https://github.com/ultimopl/maskpool-diff/releases/download/v0.1.1/maskpool-diff-sd-cpp-linux-x64-cuda.tar.gz
curl -LO https://github.com/ultimopl/maskpool-diff/releases/download/v0.1.1/SHA256SUMS-cuda.txt
sha256sum -c SHA256SUMS-cuda.txt
tar -xzf maskpool-diff-sd-cpp-linux-x64-cuda.tar.gz
```
*(On CUDA 13 hosts without `libcudart.so.12`, install `pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12`.)*

### Run with MaskPool Enabled

**RD-Flow-64 (transparent pixel-art sprites):**
```bash
RD_FLOW_MASKPOOL=1 ./sd-cli \
  --model rd-flow-64-f32.gguf \
  --llm qwen3-vl-4b-l27-q8_0.gguf \
  -p "pixel art golden sword, transparent background" \
  --seed 42 -o sword.png
```

**Qwen-Image-Edit 2511 (foreground edits on flat/transparent backgrounds):**
```bash
QWEN_MASKPOOL=1 ./sd-cli \
  --diffusion-model qwen-image-edit-2511-Q4_0.gguf \
  --vae qwen_image_vae_f16.safetensors \
  --llm Qwen2.5-VL-7B-Instruct-Q4_0.gguf \
  --llm_vision mmproj-F16.gguf \
  -r input.png -p "change armor color to crimson red" \
  -W 512 -H 640 --steps 4 --cfg-scale 1.0 --seed 42 -o edited.png
```

**FLUX.2-klein-4B (experimental, solid-background assets):**
```bash
FLUX2_MASKPOOL=1 ./sd-cli \
  --diffusion-model flux-2-klein-4b-Q4_0.gguf \
  --vae flux2_klein_vae.safetensors \
  --llm Qwen3-4B-Q4_K_M.gguf \
  -p "pixel art health potion on solid white background" \
  -W 512 -H 512 --steps 4 --cfg-scale 1.0 --seed 42 -o potion.png
```

---

## 3. Python API & Tests

Requires Python 3.11+ and `uv` (or `pip`):

```bash
git clone https://github.com/ultimopl/maskpool-diff.git
cd maskpool-diff
uv sync --locked
uv run pytest -q
```

### Minimal Python Usage (`rd-flow-64`)
```python
from maskpool_diff import MaskPool, MaskPoolConfig

cfg = MaskPoolConfig(mode="auto", steps=16, warmup_steps=4, tail_steps=2, dilation=1, min_savings=0.15)
with MaskPool(pipe.model, cfg) as pool:
    img = pipe("pixel art knight", n=1, seed=42, transparent=True, steps=16)[0]

print(pool.stats)  # active_tokens, token_savings, first_sparse_step, elapsed_s
```

### Faster Same-Seed Re-Runs (`SeedMaskCache`, opt-in)
Skip all 4 dense warmup steps (`4-10-2` → `0-14-2`) when re-running with the same seed:

```python
from maskpool_diff import MaskPool, MaskPoolConfig, SeedMaskCache, make_seed_cache_key

cache = SeedMaskCache()
key = make_seed_cache_key(seed=42, width=64, height=64, prompt="pixel art knight")
cfg = MaskPoolConfig(mode="auto", steps=16, warmup_steps=4, tail_steps=2, mask_cache=cache, cache_key=key)

with MaskPool(pipe.model, cfg):  # Run 1: warmup=4, caches mask16
    img1 = pipe("pixel art knight", n=1, seed=42, transparent=True, steps=16)[0]

with MaskPool(pipe.model, cfg):  # Run 2: cache hit -> sparse from Step 1
    img2 = pipe("pixel art knight", n=1, seed=42, transparent=True, steps=16)[0]
```

*(Pass `strict_prompt=False` for deliberate same-seed color/lighting tweaks; avoid reusing a mask if you change the subject, pose, or composition.)*

---

## 4. ComfyUI Setup

```bash
# 1. Install maskpool-diff into ComfyUI's Python environment
/path/to/ComfyUI/.venv/bin/pip install -e /path/to/maskpool-diff

# 2. Symlink the custom node pack
ln -s /path/to/maskpool-diff/comfyui_maskpool /path/to/ComfyUI/custom_nodes/comfyui_maskpool
```

Restart ComfyUI and load [examples/comfyui_maskpool_workflow.json](../examples/comfyui_maskpool_workflow.json):
- **Local RD-Flow:** use `Apply MaskPool-Diff` (`bw_model="none"` by default for zero-training auto-silhouette; toggle `show_mask=True` to preview, or enable `reuse_seed_mask=True` with a `seed` to skip warmup on repeat runs).
- **Remote GPU (`sd-server`):** use `MaskPool Remote Generate (BC250 / Colab)` and pick `local` (`http://127.0.0.1:1234`), `bc250` (`http://bc250:1234`), or `colab_custom` with your tunnel URL.

---

## 5. Environment Variable Cheat Sheet

| Model | Enable | Key Knobs (with defaults) |
|---|---|---|
| **RD-Flow-64** | `RD_FLOW_MASKPOOL=1` | `RD_FLOW_MASKPOOL_WARMUP=4`, `RD_FLOW_MASKPOOL_TAIL=2`, `RD_FLOW_MASKPOOL_THRESH=-0.6`, `RD_FLOW_MASKPOOL_DIL=1` |
| **Qwen-Image-Edit** | `QWEN_MASKPOOL=1` | `QWEN_MASKPOOL_THRESH=0.25`, `QWEN_MASKPOOL_DIL=2`, `QWEN_MASKPOOL_MIN_T=0` |
| **FLUX.2** *(exp.)* | `FLUX2_MASKPOOL=1` | `FLUX2_MASKPOOL_THRESH=0.75`, `FLUX2_MASKPOOL_DIL=1`, `FLUX2_MASKPOOL_MIN_SAVINGS=0.15` |

### Quick Troubleshooting
- **Busy / full-frame scene looks unchanged and same speed?** That's expected — automatic dense fallback keeps quality identical (`1.00×`) when there isn't enough flat/transparent background to pool.
- **Thin edges or floating accessories clipped?** Increase border dilation (`--dilation 2` / `*_DIL=2`) and keep `tail >= 2` dense tail steps.
- **Background changed during `Qwen-Image-Edit`?** `QWEN_MASKPOOL=1` locks the reference background; disable it (`QWEN_MASKPOOL=0`) if you want to recolor or replace the background.
