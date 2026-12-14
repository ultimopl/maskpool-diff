"""Pure Pillow/torch preview, mask conversion, and checkpoint discovery helpers
for the MaskPool-Diff ComfyUI custom nodes."""

from __future__ import annotations

import os
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


def discover_bw_models(extra_dirs: list[str | os.PathLike] | None = None) -> list[str]:
    """Return ['none', ...sorted *.pt checkpoint paths/names] for ComfyUI COMBO widgets.

    Always places 'none' first so zero-training Auto-Silhouette is the default.
    """
    candidates: list[str] = []
    seen: set[str] = set()
    search_dirs: list[Path] = []

    if extra_dirs:
        search_dirs.extend(Path(d) for d in extra_dirs)

    # Optional ComfyUI folder_paths integration when running inside ComfyUI.
    try:
        import folder_paths  # type: ignore[import-not-found]

        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            search_dirs.append(Path(models_dir) / "maskpool")
    except Exception:
        pass

    repo_root = Path(__file__).resolve().parent.parent
    search_dirs.append(repo_root / "checkpoints")
    search_dirs.append(Path("models/maskpool"))

    for d in search_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.pt")):
            key = str(p.resolve())
            if key not in seen:
                seen.add(key)
                candidates.append(str(p))

    return ["none", *candidates]


def mask16_to_comfy_mask(mask16: torch.Tensor | None, height: int = 256, width: int = 256) -> torch.Tensor:
    """Convert a [G, G] bool/float occupancy mask into a ComfyUI MASK tensor [1, H, W].

    If mask16 is None (dense fallback), returns an all-ones mask [1, H, W].
    """
    if mask16 is None:
        return torch.ones((1, height, width), dtype=torch.float32)
    m = mask16.detach().float().cpu()
    if m.ndim == 3:
        m = m[0]
    elif m.ndim == 4:
        m = m[0, 0]
    m4 = m[None, None]
    up = F.interpolate(m4, size=(height, width), mode="nearest")
    return (up[:, 0] > 0.5).float()


def pil_to_comfy_image(img: Image.Image) -> torch.Tensor:
    """Convert a PIL RGB image to a ComfyUI IMAGE tensor [1, H, W, 3] in [0, 1]."""
    arr = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def comfy_image_to_pil(image: torch.Tensor) -> Image.Image:
    """Convert a ComfyUI IMAGE tensor [B, H, W, C] (or [H, W, C]) to a PIL RGB image."""
    t = image.detach().float().cpu()
    if t.ndim == 4:
        t = t[0]
    if t.shape[-1] == 4:
        t = t[..., :3]
    arr = np.clip(t.numpy() * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def extract_bw_mask_from_rgb(img: Image.Image, tol: int = 24) -> tuple[torch.Tensor, torch.Tensor]:
    """Border-connected flood fill from corner background -> (mask_hw [1,H,W], mask16 [16,16] bool)."""
    rgb = np.array(img.convert("RGB"), dtype=np.int16)
    h, w, _ = rgb.shape
    corners = np.array([rgb[0, 0], rgb[0, w - 1], rgb[h - 1, 0], rgb[h - 1, w - 1]])
    bg = np.median(corners, axis=0)
    dist = np.max(np.abs(rgb - bg[None, None, :]), axis=2)
    is_bg = dist <= tol

    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        for y in (0, h - 1):
            if is_bg[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_bg[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    fg = (~visited).astype(np.float32)
    mask_hw = torch.from_numpy(fg).unsqueeze(0)
    m4 = F.adaptive_max_pool2d(mask_hw.unsqueeze(0), (16, 16))
    mask16 = m4[0, 0] > 0.5
    return mask_hw, mask16


def render_mask_preview(
    mask16: torch.Tensor | None,
    image: torch.Tensor | None = None,
    mode: str = "bw_mask",
    show_grid: bool = True,
    size: int = 256,
) -> tuple[torch.Tensor, Image.Image]:
    """Render a MaskPool mask preview as both ComfyUI IMAGE [1,H,W,3] and PIL RGB image.

    Modes:
      - 'bw_mask': crisp white-on-black token mask
      - 'overlay': green tint for active cells, dark tint for pooled background over `image`
      - 'side_by_side': `image` beside the B/W token mask
    """
    if image is not None:
        base_pil = comfy_image_to_pil(image).resize((size, size), Image.Resampling.NEAREST)
    else:
        base_pil = Image.new("RGB", (size, size), (24, 24, 30))

    grid_size = 16
    if mask16 is None:
        grid = np.ones((grid_size, grid_size), dtype=bool)
    else:
        m = mask16.detach().float().cpu()
        if m.ndim == 3:
            m = m[0]
        elif m.ndim == 4:
            m = m[0, 0]
        if m.shape[0] != grid_size or m.shape[1] != grid_size:
            m = F.adaptive_max_pool2d(m[None, None], (grid_size, grid_size))[0, 0]
        grid = (m > 0.5).numpy()

    cell = max(1, size // grid_size)
    bw_img = Image.new("RGB", (grid_size * cell, grid_size * cell), (18, 18, 24))
    draw = ImageDraw.Draw(bw_img)
    pad = 1 if show_grid and cell >= 4 else 0
    for r in range(grid_size):
        for c in range(grid_size):
            col = (242, 242, 248) if grid[r, c] else (22, 22, 30)
            draw.rectangle(
                [c * cell + pad, r * cell + pad, (c + 1) * cell - 1, (r + 1) * cell - 1],
                fill=col,
            )
    if bw_img.size != (size, size):
        bw_img = bw_img.resize((size, size), Image.Resampling.NEAREST)

    if mode == "overlay" and image is not None:
        base_arr = np.array(base_pil, dtype=np.float32)
        up_mask = np.array(
            Image.fromarray((grid.astype(np.uint8) * 255), mode="L").resize((size, size), Image.Resampling.NEAREST)
        ) > 127
        tinted = base_arr.copy()
        # Slightly brighten active foreground with green edge hint; dim pooled background
        tinted[up_mask] = np.clip(tinted[up_mask] * 0.85 + np.array([15.0, 45.0, 15.0]), 0, 255)
        tinted[~up_mask] = tinted[~up_mask] * 0.35
        out_pil = Image.fromarray(tinted.astype(np.uint8), mode="RGB")
        if show_grid:
            odraw = ImageDraw.Draw(out_pil)
            step = size / grid_size
            for i in range(1, grid_size):
                pos = int(round(i * step))
                odraw.line([(pos, 0), (pos, size)], fill=(60, 70, 85), width=1)
                odraw.line([(0, pos), (size, pos)], fill=(60, 70, 85), width=1)
    elif mode == "side_by_side" and image is not None:
        gap = 8
        out_pil = Image.new("RGB", (size * 2 + gap, size), (24, 24, 30))
        out_pil.paste(base_pil, (0, 0))
        out_pil.paste(bw_img, (size + gap, 0))
    else:
        out_pil = bw_img

    return pil_to_comfy_image(out_pil), out_pil


def save_temp_ui_preview(pil_img: Image.Image, prefix: str = "maskpool_preview") -> list[dict[str, str]]:
    """Save a temporary PNG into ComfyUI's temp dir (when available) for inline node UI preview."""
    try:
        import folder_paths  # type: ignore[import-not-found]

        out_dir = Path(folder_paths.get_temp_directory())
    except Exception:
        out_dir = Path(os.environ.get("MASKPOOL_PREVIEW_DIR", "/tmp/comfyui_maskpool_previews"))
    out_dir.mkdir(parents=True, exist_ok=True)
    counter = len(list(out_dir.glob(f"{prefix}_*.png"))) + 1
    filename = f"{prefix}_{counter:05d}.png"
    pil_img.save(out_dir / filename)
    return [{"filename": filename, "subfolder": "", "type": "temp"}]


def format_stats(
    state: dict[str, Any],
    bw_model: str = "none",
    server_label: str = "local",
) -> str:
    """Format a concise, single-line status string describing the MaskPool run."""
    total = int(state.get("total_tokens", 256))
    source = state.get("mask_source") or "auto"
    first_step = state.get("first_sparse_step")
    fallback = state.get("fallback_reason")
    keep_idx = state.get("keep_idx")
    drop_idx = state.get("drop_idx")

    if first_step is not None and keep_idx is not None and drop_idx is not None and len(drop_idx) > 0:
        active = len(keep_idx) + 1
        saved_pct = 100.0 * max(0, len(drop_idx) - 1) / max(1, total)
        fb_str = "none"
    else:
        active = total
        saved_pct = 0.0
        fb_str = str(fallback or "dense")

    bw_name = "none" if not bw_model or bw_model == "none" else Path(bw_model).name
    parts = [
        f"server={server_label}",
        f"source={source}",
        f"bw_model={bw_name}",
        f"active={active}/{total} ({saved_pct:.1f}% saved)",
        f"first_sparse_step={first_step}",
        f"fallback={fb_str}",
    ]
    rights = state.get("bw_model_rights")
    if rights:
        parts.append(f"rights={rights}")
    return " | ".join(parts)
