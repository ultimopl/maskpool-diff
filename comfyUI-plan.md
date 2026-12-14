# Interactive ComfyUI Mode Plan (`comfyui_maskpool/`)

## Goal

Add a lightweight, zero-bloat ComfyUI custom-node pack for **MaskPool-Diff** that lets users:

1. **Choose the B/W silhouette model** (`bw_model`), with **`none` as the default** (zero-training automatic masking / dense fallback).
2. **Inspect or paint the B/W mask interactively** (at user discretion via a `show_mask` toggle and standard ComfyUI `MASK` / `IMAGE` sockets).
3. **Tune MaskPool-Diff parameters** (`warmup_steps`, `tail_steps`, `layer_start`, `layer_end`, `dilation`, `thresh`, `min_savings`) directly in the ComfyUI graph.

---

## ComfyUI DAG Lifecycle Note

ComfyUI executes graph nodes topologically: a model-patching node runs **before** `KSampler`.

- **Pre-sample masks** (`manual_mask` from ComfyUI's MaskEditor or `bw_model != "none"` via `MicroSilhouettePredictor`) are known immediately before sampling and can be previewed/edited before running the heavy sampler.
- **Auto-generated masks** (`bw_model == "none"`, extracted from warmup denoising steps) only exist **during/after** `KSampler`.

To handle both cleanly without fragile global state, `MaskPoolPatch` returns a lightweight `MASKPOOL_STATE` handle that a post-sample `MaskPoolInspectMask` node reads once `KSampler` / `VAEDecode` finishes.

---

## Custom Nodes (`comfyui_maskpool/`)

### 1. `MaskPoolPatch` (*Apply MaskPool-Diff*)

Patches a loaded model (`RD Flow 64` or compatible DiT wrapper) with MaskPool-Diff and configures the mask source.

#### Inputs
- **Required**:
  - `model` (`MODEL`): target diffusion model
  - `bw_model` (`COMBO`): `["none", ...sorted *.pt checkpoints in models/maskpool/]` — **`none` is the default** (zero-training auto-silhouette)
  - `warmup_steps` (`INT`, default `4`, min `0`, max `64`): initial dense steps (auto-skipped to `0` when `manual_mask` or `bw_model != "none"` is active)
  - `tail_steps` (`INT`, default `2`, min `0`, max `32`): final dense outline-sharpening steps
  - `layer_start` (`INT`, default `0`, min `0`, max `60`)
  - `layer_end` (`INT`, default `16`, min `1`, max `60`)
  - `dilation` (`INT`, default `1`, min `0`, max `4`): 3×3 safety-margin dilation passes on the token mask
  - `thresh` (`FLOAT`, default `0.50`, min `0.05`, max `0.95`, step `0.05`): alpha / predictor probability threshold
  - `min_savings` (`FLOAT`, default `0.15`, min `0.0`, max `0.90`, step `0.05`): automatic dense fallback threshold
  - `show_mask` (`BOOLEAN`, default `False`): **user-discretion toggle** — when `True` and a pre-sample mask (`manual_mask` or `bw_model != "none"`) is available, emits an inline ComfyUI node preview (`ui: {"images": [...]}`)
- **Optional**:
  - `manual_mask` (`MASK`): painted in ComfyUI's built-in **MaskEditor** or loaded from `LoadImage`; overrides `bw_model`
  - `conditioning` (`CONDITIONING`): optional text conditioning used when `bw_model != "none"` to preview the `< 1 ms` predicted mask before sampling

#### Outputs
- `model` (`MODEL`): patched model (cloned/wrapped cleanly so unpatched branches are unaffected)
- `maskpool_state` (`MASKPOOL_STATE`): per-run state handle recording the active mask, mask source, active token count, and fallback reason
- `pre_mask_preview` (`IMAGE`): B/W visualization of the pre-sample mask (or neutral placeholder when `bw_model == "none"` and no `manual_mask` is connected)

---

### 2. `MaskPoolInspectMask` (*Inspect MaskPool Mask*)

Optional post-sample node placed after `KSampler` or `VAEDecode` (user's choice whether to attach it).

#### Inputs
- **Required**:
  - `maskpool_state` (`MASKPOOL_STATE`): from `MaskPoolPatch`
  - `image` (`IMAGE`): decoded output from `VAEDecode` (enforces DAG ordering after sampling and enables optional side-by-side / overlay preview)
  - `show_mask` (`BOOLEAN`, default `True`): **user-discretion toggle** — when `True`, renders an inline preview directly on the node
  - `preview_mode` (`COMBO`, default `"bw_mask"`):
    - `"bw_mask"` — crisp white-on-black token mask upscaled with nearest-neighbor
    - `"overlay"` — active mask tinted over the generated image
    - `"side_by_side"` — generated image next to the exact B/W mask used
  - `show_grid` (`BOOLEAN`, default `True`): draw 16×16 token cell boundaries on the preview

#### Outputs
- `mask_preview` (`IMAGE`): visual mask/overlay image (connectable to `PreviewImage` / `SaveImage`)
- `used_mask` (`MASK`): exact ComfyUI `MASK` tensor (`[1, H, W]`, `1.0` = active foreground, `0.0` = pooled background; all `1.0` on dense fallback)
- `stats` (`STRING`): human-readable summary, e.g.
  `source=auto | bw_model=none | active=74/256 (71.1% saved) | first_sparse_step=5 | fallback=none`

---

### 3. `MaskPoolPredictMask` (*Predict B/W Silhouette — Optional Pre-Edit Node*)

Lightweight interactive helper for users who want to **generate → inspect → hand-edit** a B/W silhouette before running the sampler:

- **Inputs**: `conditioning` (`CONDITIONING`), `bw_model` (`COMBO`, default `"none"`), `thresh` (`FLOAT`, default `0.35`), `dilation` (`INT`, default `1`), `show_mask` (`BOOLEAN`, default `True`).
- **Outputs**: `predicted_mask` (`MASK`), `mask_preview` (`IMAGE`).
- **Behavior**: When `bw_model == "none"`, returns an all-ones mask cleanly without loading any checkpoint. When a `MicroSilhouettePredictor` `.pt` is selected, predicts the `16×16` B/W mask in `< 1 ms` on CPU so the user can tweak `thresh`/`dilation` or touch it up in ComfyUI's MaskEditor before wiring it into `MaskPoolPatch.manual_mask`.

---

## Checkpoint Discovery & Legal Provenance

- Scan `models/maskpool/` (and optional `checkpoints/` fallback) for `*.pt` files; always prepend `"none"` as the first/default option.
- Validate loaded checkpoints via `MicroSilhouettePredictor.load(...)` (`weights_only=True`) and display checkpoint metadata (`sources`, `rights`, `encoder_revision`) in `stats` / tooltip logs so users know the provenance of any loaded B/W model.
- Never bundle or require any noncommercial or RD-Flow-derived checkpoint; `none` (training-free Auto-Silhouette) works out of the box.

---

## File Layout

```text
comfyui_maskpool/
  __init__.py          # Exports NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
  nodes.py             # MaskPoolPatch, MaskPoolInspectMask, MaskPoolPredictMask
  preview.py           # Pure Pillow/torch B/W mask, grid, and overlay renderer
examples/
  comfyui_maskpool_workflow.json   # Ready-to-import ComfyUI workflow JSON
tests/
  test_comfyui_nodes.py            # Offline unit tests (no live ComfyUI server required)
```

---

## Implementation & Verification Plan

1. **Core preview & state helpers (`comfyui_maskpool/preview.py`)**:
   - Pure tensor-to-preview helpers (`bw_mask`, `overlay`, `side_by_side`, optional 16×16 grid lines) and `format_stats(state, bw_model)`.
2. **Nodes (`comfyui_maskpool/nodes.py` & `__init__.py`)**:
   - Implement `MaskPoolPatch`, `MaskPoolInspectMask`, and `MaskPoolPredictMask` with `bw_model="none"` default, `show_mask` toggle, safe model-clone wrapping, and clean dense fallback reporting.
   - Graceful fallback when ComfyUI's `folder_paths` is absent (so standalone tests and CLI tools import cleanly).
3. **Unit tests (`tests/test_comfyui_nodes.py`)**:
   - Verify `bw_model="none"` is the default on all nodes with a `bw_model` selector.
   - Verify `manual_mask` overrides `bw_model` and skips warmup.
   - Verify `bw_model=<synthetic .pt>` predicts a mask and reports provenance in `stats`.
   - Verify `show_mask=False` omits UI preview payload while `show_mask=True` emits valid preview metadata.
   - Verify dense fallback returns an all-ones `used_mask` and `fallback=<reason>` in `stats`.
   - Verify `MaskPoolInspectMask` reads the exact mask captured during sampling (`auto`, `bw_mask`, `predicted_bw`, and `dense_fallback`).
4. **Example workflow & docs**:
   - Add `examples/comfyui_maskpool_workflow.json` and a short ComfyUI install/usage section in `README.md`.
5. **Verification**:
   - Run `uv run --locked pytest -v -W error::DeprecationWarning` and `uv lock --check`.
