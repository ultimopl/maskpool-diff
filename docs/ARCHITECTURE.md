# MaskPool-Diff Architecture & `ggml` Porting Notes

## 1. Core Tensor Flow (PyTorch Reference)

Given a `16×16` binary occupancy mask `mask16` (`K` active patches, `D = 256 - K` dropped blank patches):

1. **Gather active tokens**:
   - `hc_keep = hc[:, keep_idx]` — shape `[B, K, dc]`
   - `xy_keep = full_xy[keep_idx]` — shape `[K, 2]` (preserves exact 2D RoPE spatial coordinates!)
2. **Pool blank background tokens**:
   - `bg_tok = hc[:, drop_idx].mean(dim=1, keepdim=True)` — shape `[B, 1, dc]`
   - `bg_xy = [NaN, NaN]` (disables rotary phase shift so the background summary is position-invariant)
3. **Run Transformer core blocks `[layer_start .. layer_end)`**:
   - Input sequence: `[registers (R), text (L), palette (P), hc_keep (K), bg_tok (1)]`
   - Attention cost drops from `O((S + 256)²)` to `O((S + K + 1)²)`; MLP cost drops linearly from `S + 256` to `S + K + 1`.
4. **Scatter & Broadcast**:
   - `hc_out[:, keep_idx] = out_img[:, :K]`
   - `hc_out[:, drop_idx] = out_img[:, K:K+1].expand(-1, D, -1)`

---

## 2. Porting to `sd-cpp-rdflow` (`ggml-vulkan`) — Implemented

Implemented in [patches/sd-cpp-rdflow-maskpool.patch](patches/sd-cpp-rdflow-maskpool.patch) (`rd_flow.hpp` + `rd_flow_sampler.hpp`) and verified on AMD BC-250 (`RADV GFX1013` Vulkan):

- `keep_idx` and `drop_idx` are `[K, B]` and `[D, B]` `GGML_TYPE_I32` index tensors.
- **Gather**: `ggml_get_rows(g, mc_mod, core_keep_idx)` gives `[dc, K, B]`.
- **Pool**: `ggml_get_rows(g, mc_mod, core_drop_idx)` → `ggml_cont(g, ggml_transpose(g, hc_drop))` (`[D, dc, B]`) → `ggml_mul_mat(g, hc_dropT, core_bg_weights)` (with `[D, 1, B]` constant `1/D`) gives `[dc, 1, B]` natively on all ggml backends.
- **RoPE**: `make_sparse_core_rope` builds `[leading (no-pos), keep_idx (x, y), bg_tok (no-pos)]` on CPU when the silhouette locks at Step `warmup + 1`.
- **Scatter**: Build a single `[256, B]` index map `scatter_map` where `scatter_map[keep_idx[i]] = i` and `scatter_map[drop_idx[j]] = K` (pointing all dropped positions at the pooled BG token at index `K`!). Then a **single `ggml_get_rows(g, out_img, core_scatter_idx)`** reconstructs the full `[dc, 256, B]` tensor in one GPU op with zero scatter kernel needed!
- **Runtime controls**: `RD_FLOW_MASKPOOL=1`, `RD_FLOW_MASKPOOL_WARMUP=4`, `RD_FLOW_MASKPOOL_TAIL=2`, `RD_FLOW_MASKPOOL_THRESH=-0.6`, `RD_FLOW_MASKPOOL_DIL=1`.

> **Trick**: Using `ggml_get_rows(out_img, scatter_map)` avoids needing a `scatter_add` Vulkan shader — every dropped index simply reads row `K` (the pooled BG token)!

---

## 3. Porting to `Qwen-Image-Edit` (`qwen_image.hpp` in `stable-diffusion.cpp`) — Implemented

Implemented in [patches/sd-cpp-qwen-image-maskpool.patch](patches/sd-cpp-qwen-image-maskpool.patch) and verified on AMD BC-250 (`RADV GFX1013` Vulkan, **1.93× per-step speedup**: `8.24 s/it → 4.27 s/it`):

- `Qwen-Image-Edit` runs 60 MMDiT blocks over `[text, target_latents (H/16 * W/16), ref_latents (H/16 * W/16)]`.
- Since `ref_latents[0]` is known at **Step 0**, detect uniform background patches directly in latent space (RMS distance to corner patch `(0, 0)` ≤ `QWEN_MASKPOOL_THRESH`, default `0.25`, dilated by `QWEN_MASKPOOL_DIL`, default `2` patches = 32 px).
- Apply **Gather + 1 Pooled BG Token** to *both* `target_latents` and `ref_latents`, slice `pe` and `modulate_index` to `[n_txt, K+1, K+1]`, and run all 60 MMDiT blocks on the compact sequence.
- **Velocity-prediction detail**: Because `Qwen-Image-Edit` predicts flow velocity `v = (x_t - x_0) / sigma` (not clean `x_0`), dropped background pixels have independent per-pixel Gaussian noise. After scattering active outputs via `ggml_get_rows(..., scatter_map)`, substitute the exact analytic background velocity `v_bg = (img_orig - ref_orig) / sigma` on dropped patches, guaranteeing exact zero-noise preservation of the reference background at `sigma = 0`.
- **Runtime controls**: `QWEN_MASKPOOL=1`, `QWEN_MASKPOOL_THRESH=0.25`, `QWEN_MASKPOOL_DIL=2`, `QWEN_MASKPOOL_MIN_T=0`.

---

## 4. Porting to `FLUX.2` / `FLUX.2-klein-4B` (`flux.hpp` + `flux2_maskpool.hpp` in `stable-diffusion.cpp`) — Experimental

Implemented in [patches/sd-cpp-flux2-maskpool.patch](patches/sd-cpp-flux2-maskpool.patch) (`flux2_maskpool.hpp`, `flux.hpp`, `model.hpp`, `sampling.cpp`) and verified on AMD BC-250 (`RADV GFX1013` Vulkan, **1.10–1.40×** end-to-end speedup; `0.00/255` MAE on dense fallback):

- **Step-1 auto-masking**: Step 1 runs dense, estimates `x0_hat = x_t - sigma * v_pred`, computes patch-wise RMS distance from the 4-corner background average + `FLUX2_MASKPOOL_DIL` (default `1`) dilation, and caches the mask for Steps 2..N (including repeated-sigma CFG evaluations).
- **Per-generation state reset**: `DiffusionModel::reset_maskpool_state()` is invoked by `sample()` in `sampling.cpp` at the start of every generation so consecutive requests (including 1-step → 2-step transitions at `sigma=1.0`) never inherit a stale mask.
- **Exact Rectified Flow noise-canceling scatter**: Dropped background patches receive `v_drop = (img_orig - x0_bg_hat) / sigma`, where `x0_bg_hat = bg_pool - sigma * v_bg`, cancelling independent per-pixel Gaussian noise and preserving spotless solid backgrounds at `sigma = 0`.
- **Runtime controls**: `FLUX2_MASKPOOL=1` (opt-in; dense by default), `FLUX2_MASKPOOL_THRESH=0.75`, `FLUX2_MASKPOOL_DIL=1`, `FLUX2_MASKPOOL_MIN_SAVINGS=0.15` (`(dropped - 1) / total`).
