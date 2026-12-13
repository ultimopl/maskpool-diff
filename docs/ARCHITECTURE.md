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

## 2. Porting to `sd-cpp-rdflow` (`ggml-vulkan`)

In `stable-diffusion.cpp` (`rd-flow-64` branch):

- `keep_idx` and `drop_idx` are 1D `GGML_TYPE_I32` index tensors of length `K` and `D`.
- **Gather**: `ggml_get_rows(ctx, hc, keep_idx)` gives `[dc, K, B]`.
- **Pool**: `ggml_get_rows(ctx, hc, drop_idx)` → `ggml_mean` (or matrix multiply by a `[D, 1]` constant `1/D` vector) gives `[dc, 1, B]`.
- **RoPE**: Precompute `cos/sin` tables for `[nan_S, xy_keep, nan_1]` on CPU once when the mask locks at Step 4.
- **Scatter**: Build a single `[256]` index map `scatter_map` where `scatter_map[keep_idx[i]] = i` and `scatter_map[drop_idx[j]] = K` (pointing all dropped positions at the pooled BG token at index `K`!). Then a **single `ggml_get_rows(ctx, out_img, scatter_map)`** reconstructs the full `[dc, 256, B]` tensor in one GPU op with zero scatter kernel needed!

> **Trick**: Using `ggml_get_rows(out_img, scatter_map)` avoids needing a `scatter_add` Vulkan shader — every dropped index simply reads row `K` (the pooled BG token)!

---

## 3. Porting to `Qwen-Image-Edit` (`qwen_image.hpp` in `stable-diffusion.cpp`)

- `Qwen-Image-Edit` runs 60 MMDiT blocks over `[text, target_latents (H/16 * W/16), ref_latents (H/16 * W/16)]`.
- Since the reference image is known at **Step 0**, detect solid-color background patches on the reference image (dilated by 1 latent patch = 16px) to produce `keep_idx` and `drop_idx` before Step 1.
- Apply the exact same **Gather + 1 Pooled BG Token** to *both* `target_latents` and `ref_latents`, run all 60 MMDiT blocks on the compact sequence, and reconstruct with `ggml_get_rows(..., scatter_map)` before the final linear projection and VAE decode.
