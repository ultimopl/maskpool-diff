# maskpool-diff

[![Made with Gemini Neon](https://img.shields.io/badge/Made%20with-Gemini%20Neon-8E75B2?logo=googlegemini&logoColor=white)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Zero-training background token pooling for Diffusion Transformers (DiT / Flow models).**

> **In plain English:** Image generation models normally do the same heavy math on every pixel, even when most of the canvas is empty or a flat color. **MaskPool-Diff** makes the model skip redundant work on large blocks of same-color/transparent background pixels by grouping and calculating them all together as one shared block — speeding up generation with zero retraining.

When generating sprites, characters, or isolated objects on transparent or solid backgrounds, Diffusion Transformers waste **40–75% of their compute** running global self-attention and MLP layers over empty background patches.

**MaskPool-Diff** omits that wasted computation with **zero retraining**:
1. **Gather** only active foreground patches (+ a 1-patch border for outline context) before the Transformer core.
2. **Pool** all blank background patches into **1 shared background summary token** (preserving global attention-sink / framing behavior so zero background artifacts appear).
3. **Scatter** active tokens back and broadcast the pooled background token to dropped positions before decoding.

---

## Quick Start

> Full step-by-step setup, env-var cheat sheet, and troubleshooting: **[docs/QUICKSTART.md](docs/QUICKSTART.md)**

**1. Prebuilt C++ Binaries (`v0.1.1`, no compilation):**
```bash
# Vulkan (or swap 'vulkan' -> 'cuda' for NVIDIA GPUs)
curl -LO https://github.com/ultimopl/maskpool-diff/releases/download/v0.1.1/maskpool-diff-sd-cpp-linux-x64-vulkan.tar.gz
tar -xzf maskpool-diff-sd-cpp-linux-x64-vulkan.tar.gz

RD_FLOW_MASKPOOL=1 ./sd-cli --model rd-flow-64-f32.gguf --llm qwen3-vl-4b-l27-q8_0.gguf -p "pixel art knight, transparent background" -o out.png
# Also supports: QWEN_MASKPOOL=1 (Qwen-Image-Edit) and FLUX2_MASKPOOL=1 (experimental FLUX.2)
```

**2. Python API & Tests (`uv`, Python 3.11+):**
```bash
git clone https://github.com/ultimopl/maskpool-diff.git && cd maskpool-diff
uv sync --locked && uv run pytest -q
```

**3. ComfyUI Custom Nodes:**
```bash
/path/to/ComfyUI/.venv/bin/pip install -e /path/to/maskpool-diff
ln -s /path/to/maskpool-diff/comfyui_maskpool /path/to/ComfyUI/custom_nodes/comfyui_maskpool
```

---

## How It Works

```
  Input 64×64 (OKLab + alpha)
        │
  ┌─────▼──────────────────────────────┐
  │ Downsample: 64×64 → 32×32 → 16×16  │  (256 spatial tokens)
  └─────┬──────────────────────────────┘
        │
  ┌─────▼─────────────────────────────────────────────────────────┐
  │ Dense Core Layers [0 .. layer_start)                          │
  ├───────────────────────────────────────────────────────────────┤
  │ Sparse Pooled Core Layers [layer_start .. layer_end):         │
  │   • Active silhouette + border:  K tokens (original RoPE xy)  │
  │   • Dropped blank background:    1 mean-pooled token (NaN xy) │
  │   → Run Transformer blocks on (S + K + 1) instead of (S + 256)│
  │   → Scatter K back, broadcast pooled BG token to dropped idx  │
  ├───────────────────────────────────────────────────────────────┤
  │ Dense Core Layers [layer_end .. 16)                           │
  └─────┬─────────────────────────────────────────────────────────┘
        │
  ┌─────▼──────────────────────────────┐
  │ Upsample: 16×16 → 32×32 → 64×64    │  (skip connections + palette head)
  └────────────────────────────────────┘
```

### Why 1 Pooled Background Token Matters
- **Hard dropping** blank patches leaves stale pre-core features in the skipped positions, which decode into gray background blobs when merged with `32×32` and `64×64` skip connections.
- **Averaging** all blank patches into **1 shared background token** (with position-free `NaN` RoPE) lets foreground tokens still attend to "empty background" while updating the background representation cleanly at **1/N** cost.
- **Dense → Sparse → Dense Sandwich (`4-10-2`)**: Running the first 4 steps dense lets the model sketch its own `alpha` silhouette automatically (zero extra models!), running the middle 10 steps sparse skips the bulk of compute, and running the final 2 steps dense restores razor-sharp 1px pixel-art outlines on thin shapes like sword blades.

---

## Verified Benchmarks (`rd-flow-64`, 16 steps, `bc250`)

> **Benchmark Asset & Model Notice:** Comparison sprites in Sections 1–5 and 7 were generated with [RD Flow 64 by Retro Diffusion](https://retrodiffusion.ai) for noncommercial benchmarking. Per the [RD Flow 64 Model License](https://github.com/Retro-Diffusion/rd-flow-64/blob/main/MODEL_LICENSE.md), RD Flow 64 weights are licensed for noncommercial use only and **generated outputs (including alpha masks) must not be used to train or improve ML models**.

### 1. Known-Mask Core Pruning (Dense vs. Hard Drop vs. 1 Pooled BG Token)

| Mode | Active `16×16` Core Tokens | Denoising Time | Speedup | Visual Result |
|---|---:|---:|---:|---|
| **Dense Baseline** | 256 / 256 (100%) | 23.29 s | 1.00× | Clean baseline sprite |
| **Hard Pruned (No BG Token)** | 144 / 256 (56%) | 16.41 s | 1.42× | Gray background blob artifacts |
| **Pruned + 1 Pooled BG Token** | 145 / 256 (57%) | **16.24 s** | **1.43×** | **Zero artifacts, virtually identical to Dense** |

![Dense vs Hard Pruned vs Pooled BG Token](results/sparse_compare.png)

### 2. Zero-Training Auto-Silhouette (3 Dense → 13 Pooled Sparse)

| Prompt | Dense (16/16) | Auto-Sparse (3-13) | Active Core Tokens | Speedup |
|---|---:|---:|---:|---:|
| **Knight** | 23.23 s | **18.18 s** | 152 / 256 (59%) | **1.28×** |
| **Golden Sword** | 23.35 s | **15.14 s** | 83 / 256 (32%) | **1.54×** |

![Dense vs Auto-Sparse Comparison](results/auto_sparse_compare.png)

### 3. Dense → Sparse → Dense Sandwich (4 Dense → 10 Pooled Sparse → 2 Dense)
Adding 2 dense tail steps sharpens 1px outlines on thin geometry (e.g., sword blades):

| Prompt | Dense (16/16) | Sandwich (4-10-2) | Active Core Tokens | Speedup |
|---|---:|---:|---:|---:|
| **Knight** | 23.45 s | **19.08 s** | 150 / 256 (59%) | **1.23×** |
| **Golden Sword** | 23.21 s | **16.82 s** | 85 / 256 (33%) | **1.38×** |

![Dense vs Sandwich 4-10-2 Comparison](results/sandwich_compare.png)

### 4. Core + Pooled Sparse `8×8` Windows (`down0`/`down1`/`up1`/`up0`, Sandwich 4-10-2)
Skipping empty `8×8` windows (with 1 pooled background window in attention + 1 pooled background token in Conv-SwiGLU) further cuts denoising time and suppresses stray background specks:

| Prompt | Dense (16/16) | Core-Only (4-10-2) | Core + Sparse Windows (4-10-2) | Active Core Tokens | Speedup |
|---|---:|---:|---:|---:|---:|
| **Knight** | 22.54 s | 18.36 s (1.23×) | **18.00 s** | 145 / 256 (57%) | **1.25×** |
| **Golden Sword** | 23.09 s | 16.88 s (1.37×) | **16.00 s** | 85 / 256 (33%) | **1.44×** |

![Dense vs Core-Only vs Core+Sparse Windows](results/window_sparse_compare.png)

### 5. Native `ggml-vulkan` C++ Port (`sd-cpp-rdflow`, AMD BC-250 `RADV GFX1013`)
Ported directly into `stable-diffusion.cpp` (`rd-flow-64` branch) via `ggml_get_rows` gather, `ggml_mul_mat(..., 1/D)` background pooling, and single-op `ggml_get_rows(..., scatter_map)` broadcast (patch: [patches/sd-cpp-rdflow-maskpool.patch](patches/sd-cpp-rdflow-maskpool.patch)):

| Prompt | Dense Step Speed | MaskPool Step Speed (`4-10-2`) | Active Core Tokens | Per-Step Speedup |
|---|---:|---:|---:|---:|
| **Knight** | 7.90 it/s (126.6 ms) | **9.75 it/s** (102.6 ms) | 145 / 256 (57%) | **1.23×** |
| **Golden Sword** | 7.78 it/s (128.5 ms) | **11.23 it/s** (89.0 ms) | 85 / 256 (33%) | **1.44×** |

```bash
# Enable in sd-cli / sd-server (defaults: warmup=4, tail=2, thresh=-0.6, dil=1)
RD_FLOW_MASKPOOL=1 rd-flow-64 --prompt "..." --seed 42 -o out.png
```

![Dense vs MaskPool-Diff Vulkan C++ Comparison](results/vulkan_compare.png)

#### 12-Character Silhouette Sweep (`rd-flow-64` Vulkan, `dil=1` vs `dil=0`)
Testing 12 diverse character archetypes (compact → wide/winged) shows how active `4×4` core chunks scale with silhouette area and reveals the exact **speed vs. safety tradeoff** between `dil=1` (8-neighbor border ring) and `dil=0` (tight silhouette, relying on the 2 dense tail steps) (raw metrics: [results/char_bench_12_dil0_vulkan.json](results/char_bench_12_dil0_vulkan.json)):

| Character Archetype | FG Pixels | `dil=1` Chunks → Speedup | `dil=0` Chunks → Speedup | Visual Check (`dil=0`) |
|---|---:|---:|---:|---|
| **Crimson Knight / Alchemist** (compact) | 30.9–32.8% | 59–67% → **1.18×** | 42–47% → **1.22–1.26×** | Clean |
| **Tiny Fairy** (translucent wings) | 22.9% | 59% → **1.19×** | 36% → **1.40×** | Background foliage specks (use `dil=1`) |
| **Goblin / Rogue / Skeleton / Mage / Samurai** | 28.7–43.1% | 70–82% → **1.08–1.11×** | 46–63% → **1.20–1.25×** | Clean |
| **Orc / Paladin / Shadow Demon** (bulky/winged) | 57.2–64.9% | 93–98% → **0.99–1.03×** | 75–84% → **1.06–1.12×** | Clean (even floating fireballs) |
| **Winged Angel** (faint detached halo) | 46.5% | 93% → **1.00×** | 70% → **1.08×** | Faint halo dropped (use `dil=1`) |

![12-Character Dense vs dil=1 vs dil=0 Vulkan Sweep](results/char_bench_12_dil0_vulkan.png)

### 6. Native `ggml-vulkan` C++ Port on `Qwen-Image-Edit 2511` (60-Layer MMDiT, AMD BC-250)
On a pure 60-layer MMDiT (`512×640`, 4-step Lightning, `Q4_0`), MaskPool-Diff detects uniform background patches directly on `ref_latents[0]` at Step 0, pools dropped target and reference background tokens into **1 summary token each**, and applies exact analytic flow velocity `v_bg = (x_t - ref) / sigma` to dropped background patches (patch: [patches/sd-cpp-qwen-image-maskpool.patch](patches/sd-cpp-qwen-image-maskpool.patch)):

| Mode | Active Image Tokens (per stream) | Step Speed (Steps 2–4) | Total Sampling (incl. Step 1 load) | Per-Step Speedup |
|---|---:|---:|---:|---:|
| **Dense Baseline** | 1280 / 1280 (100%) | 8.24 s/it | 51.76 s | 1.00× |
| **`QWEN_MASKPOOL=1`** | **599 / 1280 (46.8%)** | **4.27 s/it** | **35.08 s** | **1.93×** |

```bash
# Enable in sd-cli / sd-server (defaults: thresh=0.25, dil=2, min_t=0)
QWEN_MASKPOOL=1 sd-cli --diffusion-model qwen-image-edit-2511-Q4_0.gguf -r ref.png -p "..." -o out.png
```

![Reference vs Dense vs Qwen-Image-Edit MaskPool Comparison](results/qwen_maskpool_compare.png)

#### 6-Character Silhouette Sweep (`Qwen-Image-Edit 2511`, `512×512`, `dil=2`)
Across 6 diverse character silhouettes (compact → bulky/winged), every edit speeds up cleanly on the 60-layer MMDiT with zero background noise or seams (raw metrics: [results/qwen_char_bench_6.json](results/qwen_char_bench_6.json)):

| Character → Edit | Active Tokens (`dil=2`) | Steps 2–4 (`s/it`) | Per-Step Speedup | Total Sampling |
|---|---:|---:|---:|---:|
| **Tiny Fairy → Autumn Fairy** | 562 / 1024 (55.0%) | 7.09 → **4.11** | **1.73×** | 46.5s → **35.1s** (1.33×) |
| **Crimson Knight → Emerald Paladin** | 570 / 1024 (55.8%) | 6.83 → **4.23** | **1.61×** | 45.2s → **34.5s** (1.31×) |
| **Goblin Archer → Frost Goblin** | 656 / 1024 (64.2%) | 6.64 → **4.64** | **1.43×** | 44.5s → **36.8s** (1.21×) |
| **Arcane Mage → Fire Mage** | 770 / 1024 (75.3%) | 7.01 → **5.29** | **1.33×** | 46.2s → **39.2s** (1.18×) |
| **Winged Angel → Dark Valkyrie** | 868 / 1024 (84.9%) | 6.70 → **6.09** | **1.10×** | 46.0s → **42.2s** (1.09×) |
| **Orc Berserker → Magma Orc** | 910 / 1024 (89.0%) | 6.71 → **6.07** | **1.11×** | 45.1s → **42.0s** (1.07×) |

![6-Character Qwen-Image-Edit Dense vs MaskPool Sweep](results/qwen_char_bench_6.png)

### 7. Step-1 B/W Binary Mask (Manual & Stage-1 Micro Predictor, Zero Warmup)
Supplying a `16×16` B/W binary mask directly (`--bw-mask`) or predicting it in **`< 1 ms`** with `MicroSilhouettePredictor` (`silhouette_net.py`, 792K params, `0.35–0.56 ms` on CPU) eliminates the 4 dense warmup steps completely (14 sparse steps + 2 dense tail steps):

| Mode | Stage-1 Overhead | Active Core Tokens | Denoising Time | Speedup |
|---|---:|---:|---:|---:|
| **Dense Baseline (16/16)** | — | 256 / 256 (100%) | 23.02 s | 1.00× |
| **Manual B/W Binary Mask (Step 1)** | 0.00 ms | 85 / 256 (33%) | **13.30 s** | **1.73×** |
| **Stage-1 Micro Predictor (Step 1)** | **0.56 ms** | 83 / 256 (32%) | **13.48 s** | **1.71×** |

![B/W Mask vs Dense vs Manual B/W vs Predicted B/W](results/bw_mask_compare.png)

---

## Google Colab (NVIDIA CUDA Validation)

Run and benchmark MaskPool-Diff directly on NVIDIA GPUs (**Free T4 16GB**, **L4**, or **A100**) with zero local setup:

| Notebook | What it benchmarks | Launch |
|---|---|---|
| [notebooks/01_rdflow64_nvidia_benchmark.ipynb](notebooks/01_rdflow64_nvidia_benchmark.ipynb) | **RD-Flow-64 (PyTorch CUDA)** — single-sprite mode breakdown, 12-character silhouette sweep (`dil=1` vs `dil=0`), and Step-1 B/W binary mask | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ultimopl/maskpool-diff/blob/main/notebooks/01_rdflow64_nvidia_benchmark.ipynb) |
| [notebooks/02_qwen_image_edit_nvidia_benchmark.ipynb](notebooks/02_qwen_image_edit_nvidia_benchmark.ipynb) | **Qwen-Image-Edit 2511 (`sd-cpp` CUDA)** — downloads the prebuilt CUDA `sd-cli` from Release `v0.1.0` (~10s) and benchmarks Dense vs `QWEN_MASKPOOL=1` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ultimopl/maskpool-diff/blob/main/notebooks/02_qwen_image_edit_nvidia_benchmark.ipynb) |

### Validated Results on NVIDIA Tesla T4 (14.6 GB VRAM, CUDA 13.0)
Speedups on NVIDIA CUDA closely match AMD BC-250 Vulkan (raw metrics: [results/nvidia_rdflow_results.json](results/nvidia_rdflow_results.json), [results/nvidia_qwen_results.json](results/nvidia_qwen_results.json), [results/nvidia_qwen_prebuilt_cuda_results.json](results/nvidia_qwen_prebuilt_cuda_results.json)):

| Model & Benchmark | Dense | MaskPool-Diff | Active Tokens | Speedup |
|---|---:|---:|---:|---:|
| **Qwen-Image-Edit 2511** (`512×640`, `Q4_0`, prebuilt `v0.1.0` CUDA binary, Steps 2–4) | 4.81 s/it | **2.56 s/it** | 623 / 1280 (48.8%) | **1.88×** (`1.26×` wall, 53s setup) |
| **Qwen-Image-Edit 2511** (`512×640`, `Q4_0`, source-built CUDA, Steps 2–4) | 4.87 s/it | **2.54 s/it** | 623 / 1280 (48.8%) | **1.92×** |
| **RD-Flow-64 Golden Sword** (Step-1 B/W Mask, `dil=1`) | 2.18 s | **1.28 s** | 84 / 256 (32.8%) | **1.70×** |
| **RD-Flow-64 Golden Sword** (Auto-Silhouette `dil=0` / `dil=1`) | 1.90 s | **1.31 s / 1.44 s** | 40 / 78 of 256 | **1.45× / 1.31×** |
| **RD-Flow-64 12-Character Sweep** (`dil=0` / `dil=1`) | 2.08–2.21 s | **1.60–2.02 s** | 91–213 / 256 | **1.05–1.32×** (`dil=0`) |

![NVIDIA Tesla T4 Qwen-Image-Edit 2511 Comparison](results/nvidia_qwen_compare.png)

---

## Prebuilt Binaries (GitHub Releases)

Skip compiling `stable-diffusion.cpp` from source — download prebuilt `sd-cli` & `sd-server` binaries with `RD_FLOW_MASKPOOL=1`, `QWEN_MASKPOOL=1`, and experimental `FLUX2_MASKPOOL=1` baked in from [**Releases (`v0.1.1`)**](https://github.com/ultimopl/maskpool-diff/releases/tag/v0.1.1):

| Backend | Archive | Notes |
|---|---|---|
| **Linux x86_64 Vulkan** | [`maskpool-diff-sd-cpp-linux-x64-vulkan.tar.gz`](https://github.com/ultimopl/maskpool-diff/releases/download/v0.1.1/maskpool-diff-sd-cpp-linux-x64-vulkan.tar.gz) | Includes `sd-cli` + `sd-server` + bundled `licenses/` (requires `libvulkan.so.1`; verify with [`SHA256SUMS-vulkan.txt`](https://github.com/ultimopl/maskpool-diff/releases/download/v0.1.1/SHA256SUMS-vulkan.txt)) |
| **Linux x86_64 CUDA** | [`maskpool-diff-sd-cpp-linux-x64-cuda.tar.gz`](https://github.com/ultimopl/maskpool-diff/releases/download/v0.1.1/maskpool-diff-sd-cpp-linux-x64-cuda.tar.gz) | Includes `sd-cli` + `sd-server` + bundled `licenses/` built with CUDA 12.6 for SM `75;80;86;89;90` (T4, A100, RTX 30/40, H100; verify with [`SHA256SUMS-cuda.txt`](https://github.com/ultimopl/maskpool-diff/releases/download/v0.1.1/SHA256SUMS-cuda.txt)). On CUDA 13 hosts without `libcudart.so.12`, install `nvidia-cuda-runtime-cu12 nvidia-cublas-cu12` via pip. |

```bash
# Vulkan (AMD / Intel / NVIDIA)
curl -LO https://github.com/ultimopl/maskpool-diff/releases/download/v0.1.1/maskpool-diff-sd-cpp-linux-x64-vulkan.tar.gz
tar -xzf maskpool-diff-sd-cpp-linux-x64-vulkan.tar.gz

# CUDA (NVIDIA T4 / L4 / RTX 30xx-40xx / A100 / H100)
curl -LO https://github.com/ultimopl/maskpool-diff/releases/download/v0.1.1/maskpool-diff-sd-cpp-linux-x64-cuda.tar.gz
tar -xzf maskpool-diff-sd-cpp-linux-x64-cuda.tar.gz

RD_FLOW_MASKPOOL=1 ./sd-cli --model rd-flow-64-f32.gguf --llm qwen3-vl-4b-l27-q8_0.gguf -p "pixel art knight, transparent background" -o out.png
```

---

## Setup and tests

With uv and Python 3.11 or newer, run these commands from the repository root.

```bash
uv sync --locked
uv run pytest -q
```

The tests use CPU PyTorch and a small stand-in for RD Flow. They exercise
mask selection, dense fallback, layer scheduling, pooling, and scattering
without downloading model weights.

### Reproducible Paired Benchmark Harness (`benchmarks/run_bench.py`)

Run paired Dense vs MaskPool generations with automated foreground SSIM, Alpha IoU, RGB MAE, and dense-fallback overhead reporting (example BC-250 CPU report: [results/bc250_pytorch_rdflow_report.json](results/bc250_pytorch_rdflow_report.json) — `1.36×` median pooled speedup, `-0.55%` fallback overhead, bit-exact adaptive fallback on wide silhouettes):

```bash
uv run python benchmarks/run_bench.py --backend pytorch-rdflow --rdflow-dir ~/rd-flow-64 --min-savings 0.15 --out-dir out/bench_cpu
```

## Usage

Image generation requires a separate RD Flow 64 checkout with its own
dependencies and weights. The examples assume its environment is at
`~/rd-flow-64/.venv`. The uv setup above covers the standalone tests.

### Interactive Layer & Step Playground (`ui.py`)
Includes sliders for **Mask Start Layer (`0–15`)**, **Mask End Layer (`1–16`)**, **Warmup Dense Steps**, **Tail Dense Steps**, **Alpha Threshold**, and **Mask Border Dilation**, with a live 16-block layer visualizer and side-by-side Dense vs. MaskPool comparison:

```bash
~/rd-flow-64/.venv/bin/python ui.py --rdflow-dir ~/rd-flow-64 --host 0.0.0.0 --port 8199
```
Open `http://<host>:8199/` in your browser.

### Interactive ComfyUI Custom Nodes (`comfyui_maskpool/`, experimental)
Install the repository into ComfyUI's Python environment first so `maskpool_diff` and `silhouette_net` are importable, then symlink `comfyui_maskpool/` into ComfyUI's `custom_nodes/` folder (local RD-Flow sampling also requires the `rdflow` package in that environment):

```bash
# 1. Install maskpool-diff into ComfyUI's Python environment
/path/to/ComfyUI/.venv/bin/pip install -e /path/to/maskpool-diff

# 2. Link the custom node pack
ln -s /path/to/maskpool-diff/comfyui_maskpool /path/to/ComfyUI/custom_nodes/comfyui_maskpool
```

Then import [examples/comfyui_maskpool_workflow.json](examples/comfyui_maskpool_workflow.json) or add the nodes directly:

- **`Apply MaskPool-Diff` (`MaskPoolPatch`)**: wraps a local RD-Flow model in a branch-isolated proxy (unpatched branches remain untouched) with `bw_model` defaulting to **`none`** (zero-training Auto-Silhouette; optional `MicroSilhouettePredictor` `.pt` checkpoints discovered from `models/maskpool/` or `checkpoints/`), optional `manual_mask` (ComfyUI MaskEditor, single-dilated by default), opt-in same-seed mask reuse (`reuse_seed_mask`, `seed`, `cache_extra_dilation`, `workflow_id`, scoped by model/workflow/resolution/mask settings and checked at generation start), and a `show_mask` inline preview toggle.
- **`Inspect MaskPool Mask` (`MaskPoolInspectMask`)**: optional post-sample node displaying the exact B/W mask used or generated (`bw_mask`, `overlay`, or `side_by_side`), plus a ComfyUI `MASK` output and token-savings `stats`.
- **`Predict B/W Silhouette` (`MaskPoolPredictMask`)**: `<1 ms` pre-sampling silhouette predictor for previewing or hand-editing a B/W mask before running the sampler.
- **`MaskPool Remote Generate (BC250 / Colab)` (`MaskPoolRemoteGenerate`)**: choose `server_preset` (`local` → `http://127.0.0.1:1234`, `bc250` → `http://bc250:1234`, or `colab_custom` with an explicit `http://`/`https://` `server_url` and optional `api_key`). Supports both `/sdapi/v1/txt2img` and `/v1/images/generations` (`sd_cpp_extra_args`) and distinguishes unavailable/null server telemetry from explicit `0.0%` savings.

### Same-Seed Mask Caching (`SeedMaskCache`, opt-in)

When re-generating with the **same seed** (for example, adjusting CFG, step count, or tweaking colors/materials on a locked seed), reusing the `16×16` silhouette mask from Run 1 skips all dense warmup steps (`4-10-2` → `0-14-2`):

```python
from maskpool_diff import MaskPool, MaskPoolConfig, SeedMaskCache, make_seed_cache_key

cache = SeedMaskCache(max_entries=128)
key = make_seed_cache_key(seed=42, width=64, height=64, prompt="a golden fantasy broadsword")
cfg = MaskPoolConfig(mode="auto", steps=16, warmup_steps=4, tail_steps=2, mask_cache=cache, cache_key=key)

with MaskPool(pipe.model, cfg) as run1:  # cache miss: warmup=4, caches valid mask16
    img1 = pipe("a golden fantasy broadsword", n=1, seed=42, transparent=True, steps=16)[0]

with MaskPool(pipe.model, cfg) as run2:  # cache hit: first_sparse_step=1 (0-14-2)
    img2 = pipe("a golden fantasy broadsword", n=1, seed=42, transparent=True, steps=16)[0]
```

> **Note:** `make_seed_cache_key(..., strict_prompt=True)` (default) only reuses masks for identical prompts. Set `strict_prompt=False` (or `reuse_seed_mask=True` in ComfyUI) for deliberate same-seed color/lighting edits; changing the subject, pose, or composition can move foreground outside the cached silhouette (add `cache_dilation=1` or disable reuse in that case).

Measured on AMD BC-250 (`rd-flow-64`, 16 steps, CPU, seed 42):

| Sprite | Active Tokens | Token Savings | Dense (`16` dense) | Run 1 — Auto (`4-10-2`) | Run 2 — Cached (`0-14-2`) | Wall-Clock Speedup (vs. Dense / vs. Run 1) | Alpha Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Golden Sword** | 74 / 256 | 71.1% | 21.66 s | 14.20 s (1.52×) | **11.23 s** | **1.93×** (**+20.9%** faster) | 0.984 |
| **Armored Knight** | 169 / 256 | 34.0% | 21.87 s | 18.25 s (1.20×) | **16.70 s** | **1.31×** (**+8.5%** faster) | 0.962 |

### CLI Benchmark (`experiments/rdflow_sparse_bench.py`)

```bash
# Recommended balanced preset (crisp 1px outlines)
~/rd-flow-64/.venv/bin/python experiments/rdflow_sparse_bench.py \
  --rdflow-dir ~/rd-flow-64 \
  --warmup 4 --tail 2 --layer-start 0 --layer-end 16

# Mid-layer-only masking (keep first 2 & last 2 core layers dense)
~/rd-flow-64/.venv/bin/python experiments/rdflow_sparse_bench.py \
  --rdflow-dir ~/rd-flow-64 \
  --warmup 3 --tail 1 --layer-start 2 --layer-end 14
```

| Parameter | Default | Description |
|---|---:|---|
| `--warmup` | `4` | Initial dense denoising steps before extracting the `alpha` silhouette |
| `--tail` | `2` | Final dense denoising steps for crisp 1px outline sharpening |
| `--layer-start` | `0` | First `16×16` core Transformer block (`0..15`) to run in Pooled Sparse mode |
| `--layer-end` | `16` | End `16×16` core Transformer block (`1..16`, exclusive) |
| `--no-sparse-windows` | `False` | Disable pooled empty `8×8` window skipping in `down0`/`down1`/`up1`/`up0` |
| `--bw-mask` | `""` | Path to a B/W binary mask PNG (white = active, black = BG); skips warmup steps |
| `--silhouette-ckpt` | `""` | Path to a trained `MicroSilhouettePredictor` `.pt` checkpoint (`silhouette_net.py`); predicts `16×16` B/W mask in `<1 ms` at Step 1 |

---

## Applicability Beyond `rd-flow-64`

| Model | Core Architecture | Expected Gain | Notes |
|---|---|---|---|
| **`rd-flow-64`** | Hourglass + 16-layer `16×16` core | **1.25–1.6×** (core-only) / **~2×+** with empty `8×8` window skipping | Has native `alpha` channel for zero-training auto-silhouette |
| **`Qwen-Image-Edit 2511`** | Pure 60-layer RoPE MMDiT | **2.5–3×** | No dense hourglass overhead; reference image gives exact background mask at Step 0 |
| **`FLUX.2-klein-4B`** *(experimental)* | Pure RoPE MMDiT (double + single stream) | **1.10–1.40×** (`512×512`–`640×512`, 4 steps) | Opt-in via `FLUX2_MASKPOOL=1` (`patches/sd-cpp-flux2-maskpool.patch`); dense by default |

### Experimental: FLUX.2-klein-4B (`FLUX2_MASKPOOL=1`)

`patches/sd-cpp-flux2-maskpool.patch` adds opt-in MaskPool-Diff support for `FLUX.2` / `FLUX.2-klein-4B` in `stable-diffusion.cpp` (`sd-cli` & `sd-server`, included in both the Vulkan and CUDA CI workflows).

- **How it works**: Step 1 runs dense, estimates `x0_hat = x_t - sigma * v_pred`, builds a foreground mask by RMS distance from the 4-corner background average + dilation, and reuses that mask across Steps 2..N (including repeated-sigma CFG / multistage evaluations). Dropped background patches receive exact Rectified Flow noise-canceling velocities `v_drop = (x_t - x0_bg_hat) / sigma`.
- **Dense fallback**: Disabled by default (`FLUX2_MASKPOOL` unset = 100% dense). When enabled, if a detailed scene or corner-touching subject drops below `FLUX2_MASKPOOL_MIN_SAVINGS`, it falls back to dense execution (`0.0%` savings, `0.00/255` MAE vs. dense).

| Variable | Default | Purpose |
| --- | --- | --- |
| `FLUX2_MASKPOOL` | Off (`0`) | Set to `1` to enable MaskPool on FLUX.2 / FLUX.2-klein |
| `FLUX2_MASKPOOL_THRESH` | `0.75` | RMS distance from the 4-corner background estimate above which a patch is kept |
| `FLUX2_MASKPOOL_DIL` | `1` | Number of 3×3 mask dilation passes |
| `FLUX2_MASKPOOL_MIN_SAVINGS` | `0.15` | Minimum fraction of image tokens saved `(dropped - 1) / total` before falling back to dense |

#### Measured BC-250 Vulkan Benchmark (`FLUX.2-klein-4B-Q4_0` + `Limbicnation/pixel-art-lora`, 4 steps, seed 42, Euler)

Warm `sd-server` end-to-end latency on AMD BC-250 (`RADV GFX1013`, `Qwen3-4B-Q4_K_M`, `flux2_klein_vae.safetensors`), reporting token savings separately from wall-clock speedup:

| Case | Resolution / CFG | Active Tokens | Token Savings | Dense | `FLUX2_MASKPOOL=1` | Speedup | MAE (/255) |
|---|---|---:|---:|---:|---:|---:|---:|
| Golden broadsword (solid BG) | `512×512`, CFG 1.0 | 734 / 1024 | 28.32% | 6.12 s | **5.56 s** | **1.10×** | 3.08 |
| Armored knight (solid BG) | `512×512`, CFG 1.0 | 477 / 1024 | 53.42% | 6.10 s | **4.92 s** | **1.24×** | 12.51 |
| Health potion (solid BG) | `640×512`, CFG 1.0 | 393 / 1280 | 69.30% | 7.40 s | **5.28 s** | **1.40×** | 9.48 |
| Armored knight (CFG 2.0, repeated σ) | `512×512`, CFG 2.0 | 477 / 1024 | 53.42% | 10.92 s | **8.51 s** | **1.28×** | 10.66 |
| Detailed forest scene *(dense fallback)* | `512×512`, CFG 1.0 | 1024 / 1024 | 0.00% | 6.13 s | 6.13 s | 1.00× | **0.00** |
| Corner-to-corner brick wall *(dense fallback)* | `512×512`, CFG 1.0 | 1024 / 1024 | 0.00% | 6.13 s | 6.14 s | 1.00× | **0.00** |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for C++ / `ggml-vulkan` (`stable-diffusion.cpp`) implementation notes.

---

## Limitations & Tradeoffs

MaskPool-Diff is a **sparsity-dependent** optimization, not a universal speedup:

- **Large subjects & busy/opaque backgrounds**: Speedup scales with the fraction of blank background patches dropped. If the subject (plus border dilation) fills **> 80–85%** of the canvas — or if generating a full-frame opaque scene (landscapes, interiors, textured backgrounds) — almost no tokens can be pooled and runtime converges to **1.0×** (automatic dense fallback avoids regressions, but provides no gain).
- **Locked silhouette boundary (no large expansion)**: Once the active mask is fixed (Step 0 for `Qwen-Image-Edit` / B/W masks, or after warmup for auto-silhouette), new elements like wide wings, capes, or floating particles cannot extend beyond the dilated mask. Use larger dilation (`--dilation 2` / `QWEN_MASKPOOL_DIL=2`) when edits expand the silhouette.
- **Preserved background in `Qwen-Image-Edit`**: Dropped background patches use the analytic flow velocity `v_bg = (x_t - ref) / sigma`, which locks the outer region to the reference image's background. Asking the prompt to recolor or replace the background will cause a visible seam at the mask boundary — use `QWEN_MASKPOOL=1` only for foreground edits that keep the original background.
- **Thin 1px outlines need dense tail steps**: Running sparse all the way to the final step (`--tail 0`) can slightly jitter 1px pixel-art outlines on narrow geometry (e.g., sword blades). Keeping 1–2 final dense tail steps (`4-10-2` sandwich) fixes this at a small latency cost.
- **Fixed non-DiT overhead**: Text encoding (`Qwen3-VL` / `Qwen2.5-VL`), VAE encode/decode, and initial model weight loading are unaffected, so total wall-clock speedup is smaller than per-step DiT speedup on short (e.g. 4-step) runs.
- **Stage-1 predictor domain fit & data provenance**: `MicroSilhouettePredictor` is a lightweight MLP that only generalizes to the prompt/asset distribution it is trained on; out-of-distribution prompts should fall back to zero-training Auto-Silhouette or a manual B/W mask. Train `MicroSilhouettePredictor` only on independently drawn, procedural, or permissively licensed silhouette datasets (never on outputs of models whose license forbids training on generated images).

---

## Related Work
- **UltraTex (2026)** — Background Token Dropping for 3D multi-view DiT texturing.
- **SparseDiT (NeurIPS)** & **CoReDiT (CVPRW)** — Spatial token pruning and pooling/reconstruction in Diffusion Transformers.
- **ToCa / SiTo** — Training-free token caching and merging for DiTs.

`MaskPool-Diff` focuses on **zero-training, single-token background pooling + RGBA auto-silhouette sandwich scheduling** for local, consumer-GPU sprite & character pipelines (`rd-flow-64`, `stable-diffusion.cpp`, `Qwen-Image-Edit`).

## Roadmap
- [x] PyTorch proof-of-concept on `rd-flow-64` (Known-Mask + 1 Pooled BG Token)
- [x] Zero-training Auto-Silhouette Early-Exit (`alpha` → Pooled Sparse Core)
- [x] Dense → Sparse → Dense (`4-10-2`) sandwich for razor-sharp 1px outlines
- [x] Per-layer core masking sliders (`--layer-start` / `--layer-end`) & interactive web UI (`ui.py`)
- [x] Skip empty `8×8` windows in `down0`/`down1`/`up1`/`up0` for additional speedup
- [x] Port Pooled Sparse Core to `sd-cpp-rdflow` (`ggml-vulkan` C++)
- [x] Port Known-Background Token Pooling to `Qwen-Image-Edit` 60-layer MMDiT in `stable-diffusion.cpp`
- [x] Optional Stage-1 micro B/W silhouette predictor (`16×16` binary mask in `<5 ms`) & direct B/W mask input (`silhouette_net.py`)
- [x] Experimental `FLUX.2` / `FLUX.2-klein-4B` MaskPool-Diff patch (`FLUX2_MASKPOOL=1`) with native C++17 regression tests
- [x] Interactive ComfyUI custom nodes (`comfyui_maskpool/`) with local RD-Flow and remote BC-250/Colab `sd-server` support
- [x] Opt-in same-seed mask caching (`SeedMaskCache`) to skip dense warmup steps on re-runs

## License & Third-Party Notices

- **Original MaskPool-Diff code:** MIT — see [LICENSE](LICENSE).
- **Third-party code & models:** See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No model weights are distributed in this repository or its release archives. Users downloading models separately must comply with each model's license, including the [RD Flow 64 Model License](https://github.com/Retro-Diffusion/rd-flow-64/blob/main/MODEL_LICENSE.md) (noncommercial use; no training on outputs) and the Apache 2.0 licenses for Qwen models and prompt readers.
