# maskpool-diff

**Zero-training background token pooling for Diffusion Transformers (DiT / Flow models).**

When generating sprites, characters, or isolated objects on transparent or solid backgrounds, Diffusion Transformers waste 40–75% of their compute running global self-attention and MLP layers over empty background patches.

**MaskPool-Diff** omits that wasted computation with zero retraining by:
1. **Gathering** only active foreground patches (+ a 1-patch border for outline context) before the Transformer core.
2. **Pooling** all blank background patches into **1 shared background summary token** (preserving global attention-sink / framing behavior so zero background artifacts appear).
3. **Scattering** active tokens back and broadcasting the pooled background token to dropped positions before decoding.

It supports two modes:
- **Known-Mask Mode**: When the silhouette or edit region is known at Step 0 (e.g., sprite editing, modular character parts, masked inpainting).
- **Auto-Silhouette Mode (Zero Extra Models)**: Runs Steps 1–3 dense so the model sketches its own rough `alpha` silhouette, then automatically switches to Pooled Sparse Core for Steps 4–16.

---

## Verified Benchmarks (`rd-flow-64`, 16 steps, `bc250`)

### 1. Known-Mask Core Pruning (Dense vs. Hard Drop vs. 1 Pooled BG Token)

| Mode | Active `16×16` Core Tokens | Denoising Time | Speedup | Visual Result |
|---|---:|---:|---:|---|
| **Dense Baseline** | 256 / 256 (100%) | 23.29 s | 1.00× | Clean baseline sprite |
| **Hard Pruned (No BG Token)** | 144 / 256 (56%) | 16.41 s | 1.42× | Gray background blob artifacts |
| **Pruned + 1 Pooled BG Token** | 145 / 256 (57%) | **16.24 s** | **1.43×** | **Zero artifacts, virtually identical to Dense** |

![Dense vs Hard Pruned vs Pooled BG Token](results/sparse_compare.png)

### 2. Zero-Training Auto-Silhouette (Steps 1–3 Dense → Steps 4–16 Pooled Sparse)

| Prompt | Dense (16/16) | Auto-Sparse (3 dense → 13 sparse) | Active Core Tokens | Speedup |
|---|---:|---:|---:|---:|
| **Knight** | 23.23 s | **18.18 s** | 152 / 256 (59%) | **1.28×** |
| **Golden Sword** | 23.35 s | **15.14 s** | 83 / 256 (32%) | **1.54×** |

![Dense vs Auto-Sparse Comparison](results/auto_sparse_compare.png)

### 3. Dense → Sparse → Dense Sandwich (4 Dense → 10 Pooled Sparse → 2 Dense)
Running the final 2 steps dense restores razor-sharp 1px outlines on thin geometry (like sword blades):

| Prompt | Dense (16/16) | Sandwich (4-10-2) | Active Core Tokens | Speedup |
|---|---:|---:|---:|---:|
| **Knight** | 23.45 s | **19.08 s** | 150 / 256 (59%) | **1.23×** |
| **Golden Sword** | 23.21 s | **16.82 s** | 85 / 256 (33%) | **1.38×** |

![Dense vs Sandwich 4-10-2 Comparison](results/sandwich_compare.png)

---

## Running the Benchmark

```bash
python experiments/rdflow_sparse_bench.py --rdflow-dir ~/rd-flow-64
```

## Roadmap
- [x] PyTorch proof-of-concept on `rd-flow-64` (Known-Mask + 1 Pooled BG Token)
- [x] Zero-training Auto-Silhouette Early-Exit (Step 3 `alpha` → Steps 4–16 sparse)
- [ ] Skip empty `8×8` windows in `down0`/`down1`/`up1`/`up0` for additional speedup
- [ ] Port Pooled Sparse Core to `sd-cpp-rdflow` (`ggml-vulkan` C++)
- [ ] Port Known-Background Token Pooling to `Qwen-Image-Edit` 60-layer MMDiT in `stable-diffusion.cpp`
- [ ] Optional Stage-1 micro B/W silhouette predictor (`16×16` binary mask in <5 ms)
