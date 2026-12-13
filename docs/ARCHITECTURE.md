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

## 3. Porting to `Qwen-Image-Edit` (`qwen_image.hpp` in `stable-diffusion.cpp`)

- `Qwen-Image-Edit` runs 60 MMDiT blocks over `[text, target_latents (H/16 * W/16), ref_latents (H/16 * W/16)]`.
- Since the reference image is known at **Step 0**, detect solid-color background patches on the reference image (dilated by 1 latent patch = 16px) to produce `keep_idx` and `drop_idx` before Step 1.
- Apply the exact same **Gather + 1 Pooled BG Token** to *both* `target_latents` and `ref_latents`, run all 60 MMDiT blocks on the compact sequence, and reconstruct with `ggml_get_rows(..., scatter_map)` before the final linear projection and VAE decode.
