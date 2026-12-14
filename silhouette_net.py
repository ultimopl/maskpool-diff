#!/usr/bin/env python3
"""
Stage-1 Micro B/W Silhouette Predictor for MaskPool-Diff.

Predicts a 16x16 binary foreground occupancy mask directly from a pooled text
embedding in < 1 ms on CPU, allowing Stage-2 (DiT / Flow models) to run in
Pooled Sparse mode from Step 1 with zero warmup dense steps.

Train only on independently drawn, procedural, or permissively licensed
silhouette datasets (never on outputs of models whose license forbids training
on generated images).

Usage:
    python silhouette_net.py --bench
    python silhouette_net.py --manifest data/manifest.jsonl --embeddings data/embs.pt --out checkpoints/silhouette16.pt
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def load_bw_mask16(mask_source, thresh: float = 0.5, dilation: int = 1, device=None) -> torch.Tensor:
    """
    Convert a B/W binary mask (file path, PIL Image, or 2D/3D/4D torch.Tensor)
    into a [16, 16] bool occupancy mask (True = active foreground, False = blank BG).
    """
    if isinstance(mask_source, (str, os.PathLike)):
        img = Image.open(mask_source).convert("L")
        t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).float().view(img.height, img.width) / 255.0
    elif isinstance(mask_source, Image.Image):
        img = mask_source.convert("L")
        t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).float().view(img.height, img.width) / 255.0
    elif isinstance(mask_source, torch.Tensor):
        t = mask_source.detach().float()
        if t.ndim == 4:
            t = t[0, 0]
        elif t.ndim == 3:
            t = t[0]
        if t.max() > 1.0:
            t = t / 255.0
    else:
        raise TypeError(f"Unsupported mask_source type: {type(mask_source)}")

    if device is not None:
        t = t.to(device)

    m4 = t[None, None]
    h, w = m4.shape[-2], m4.shape[-1]
    if h > 16 or w > 16:
        m4 = F.adaptive_max_pool2d(m4, (min(h, 16), min(w, 16)))
    if m4.shape[-2] < 16 or m4.shape[-1] < 16:
        m4 = F.interpolate(m4, size=(16, 16), mode="nearest")

    mask = (m4 > thresh).float()
    for _ in range(max(0, int(dilation))):
        mask = F.max_pool2d(mask, 3, stride=1, padding=1)
    return mask[0, 0] > 0


def parse_bw_grid16(text: str, grid_size: int = 16, dilation: int = 0, device=None) -> torch.Tensor:
    """
    Parse a strict grid_size x grid_size binary text grid ('0'/'1' per cell,
    top-to-bottom rows, left-to-right columns) into a [grid_size, grid_size] bool tensor.
    Raises ValueError on malformed rows, invalid characters, or wrong dimensions.
    """
    if not isinstance(text, str):
        raise ValueError(f"Expected str grid, got {type(text).__name__}")
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if len(lines) != grid_size:
        raise ValueError(f"Expected {grid_size} non-empty rows, got {len(lines)}")
    rows = []
    for idx, line in enumerate(lines):
        if len(line) != grid_size:
            raise ValueError(f"Row {idx} has length {len(line)}, expected {grid_size}")
        if any(ch not in ("0", "1") for ch in line):
            raise ValueError(f"Row {idx} contains non-binary characters: {line!r}")
        rows.append([1.0 if ch == "1" else 0.0 for ch in line])

    t = torch.tensor(rows, dtype=torch.float32, device=device)
    if dilation > 0:
        m4 = t[None, None]
        for _ in range(int(dilation)):
            m4 = F.max_pool2d(m4, 3, stride=1, padding=1)
        t = m4[0, 0]
    return t > 0.5


def load_silhouette_manifest(
    manifest_path: str | os.PathLike,
    split: str | None = None,
    check_splits: bool = True,
) -> list[dict[str, Any]]:
    """
    Load and validate a JSONL silhouette dataset manifest.

    Required keys per record: 'id', 'prompt', 'split', 'source', 'rights',
    plus either 'mask' (image path) or 'grid' (16x16 binary text grid).
    Rejects duplicate IDs and train/eval split leakage on prompt or group.
    """
    path = Path(manifest_path)
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    prompt_splits: dict[str, set[str]] = {}
    group_splits: dict[str, set[str]] = {}

    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
        if not isinstance(rec, dict):
            raise ValueError(f"Line {line_no} of {path} must be a JSON object")

        for key in ("id", "prompt", "split", "source", "rights"):
            val = rec.get(key)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Line {line_no} of {path} missing non-empty string field '{key}'")

        rec_id = rec["id"].strip()
        has_mask = isinstance(rec.get("mask"), str) and bool(rec["mask"].strip())
        has_grid = isinstance(rec.get("grid"), str) and bool(rec["grid"].strip())
        if "mask" in rec and rec["mask"] is not None and not has_mask:
            raise ValueError(f"Line {line_no} (id='{rec_id}') of {path} has invalid/blank 'mask' field")
        if "grid" in rec and rec["grid"] is not None and not has_grid:
            raise ValueError(f"Line {line_no} (id='{rec_id}') of {path} has invalid/blank 'grid' field")
        if has_mask == has_grid:
            raise ValueError(
                f"Line {line_no} (id='{rec_id}') of {path} must provide exactly one of 'mask' or 'grid'"
            )

        if rec_id in seen_ids:
            raise ValueError(f"Duplicate record id '{rec_id}' in {path}")
        seen_ids.add(rec_id)
        rec["id"] = rec_id

        rec_split = rec["split"].strip().lower()
        norm_prompt = " ".join(rec["prompt"].strip().lower().split())
        prompt_splits.setdefault(norm_prompt, set()).add(rec_split)
        if rec.get("group"):
            group_key = str(rec["group"]).strip().lower()
            group_splits.setdefault(group_key, set()).add(rec_split)

        records.append(rec)

    if not records:
        raise ValueError(f"Manifest {path} contains no records")

    if check_splits:
        leaked_prompts = [p for p, sp in prompt_splits.items() if len(sp) > 1]
        if leaked_prompts:
            raise ValueError(f"Split leakage detected for prompt(s): {leaked_prompts[:3]}")
        leaked_groups = [g for g, sp in group_splits.items() if len(sp) > 1]
        if leaked_groups:
            raise ValueError(f"Split leakage detected for group(s): {leaked_groups[:3]}")

    if split is not None:
        want = split.strip().lower()
        records = [r for r in records if r["split"].strip().lower() == want]
        if not records:
            raise ValueError(f"No records found for split '{split}' in {path}")

    return records


def load_manifest_masks(
    records: list[dict[str, Any]],
    base_dir: str | os.PathLike,
    thresh: float = 0.5,
    dilation: int = 0,
) -> torch.Tensor:
    """Load [N, 16, 16] bool masks from validated manifest records."""
    base = Path(base_dir)
    masks = []
    for rec in records:
        if rec.get("grid"):
            m = parse_bw_grid16(rec["grid"], grid_size=16, dilation=dilation)
        else:
            mask_path = Path(rec["mask"])
            if not mask_path.is_absolute():
                mask_path = base / mask_path
            m = load_bw_mask16(mask_path, thresh=thresh, dilation=dilation)
        masks.append(m)
    return torch.stack(masks)


class MicroSilhouettePredictor(nn.Module):
    """
    Ultra-lightweight Stage-1 B/W silhouette predictor:
    pooled text embedding [B, text_dim] -> [B, 16, 16] binary mask logits.
    Runs in < 1 ms on CPU (~0.7M params at hidden=256).
    """

    def __init__(
        self,
        text_dim: int = 2560,
        hidden_dim: int = 256,
        grid_size: int = 16,
        metadata: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.text_dim = int(text_dim)
        self.hidden_dim = int(hidden_dim)
        self.grid_size = int(grid_size)
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.net = nn.Sequential(
            nn.LayerNorm(self.text_dim),
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.grid_size * self.grid_size),
        )

    def forward(self, pooled_text: torch.Tensor) -> torch.Tensor:
        """pooled_text: [B, text_dim] -> logits [B, grid_size, grid_size]."""
        if pooled_text.ndim != 2 or pooled_text.shape[-1] != self.text_dim:
            raise ValueError(
                f"Expected pooled_text shape [B, {self.text_dim}], got {tuple(pooled_text.shape)}"
            )
        B = pooled_text.shape[0]
        return self.net(pooled_text.float()).view(B, self.grid_size, self.grid_size)

    @torch.no_grad()
    def predict_mask16(
        self,
        pooled_text: torch.Tensor,
        thresh: float = 0.5,
        dilation: int = 1,
        min_active: int = 16,
    ) -> torch.Tensor:
        """Predict a [16, 16] bool mask from pooled_text [B, text_dim] in < 1 ms."""
        logits = self.forward(pooled_text)
        probs = torch.sigmoid(logits)
        mask = (probs > thresh).any(dim=0)[None, None].float()  # [1, 1, grid_size, grid_size]
        for _ in range(max(0, int(dilation))):
            mask = F.max_pool2d(mask, 3, stride=1, padding=1)
        out = mask[0, 0] > 0
        if out.sum() < min_active:
            out[:] = True
        return out

    def save(self, path: str | os.PathLike, metadata: dict[str, Any] | None = None) -> None:
        os.makedirs(os.path.dirname(str(path)) or ".", exist_ok=True)
        merged_meta = dict(self.metadata)
        if metadata:
            merged_meta.update(metadata)
        self.metadata = merged_meta
        torch.save(
            {
                "text_dim": self.text_dim,
                "hidden_dim": self.hidden_dim,
                "grid_size": self.grid_size,
                "metadata": merged_meta,
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | os.PathLike, map_location="cpu") -> "MicroSilhouettePredictor":
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        model = cls(
            text_dim=ckpt["text_dim"],
            hidden_dim=ckpt["hidden_dim"],
            grid_size=ckpt.get("grid_size", 16),
            metadata=ckpt.get("metadata") or {},
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model


def train_predictor(
    embeddings: torch.Tensor,
    masks16: torch.Tensor,
    hidden_dim: int = 256,
    epochs: int = 150,
    lr: float = 3e-3,
    pos_weight: float = 2.0,
    seed: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> MicroSilhouettePredictor:
    """
    Train MicroSilhouettePredictor on (pooled_text [N, D], binary mask [N, 16, 16]).
    Uses pos_weight > 1.0 to bias toward recall (never clip foreground pixels).
    """
    if embeddings.ndim != 2:
        raise ValueError(f"Expected embeddings shape [N, D], got {tuple(embeddings.shape)}")
    if masks16.ndim != 3 or masks16.shape[0] != embeddings.shape[0]:
        raise ValueError(
            f"Expected masks16 shape [{embeddings.shape[0]}, H, W], got {tuple(masks16.shape)}"
        )
    if masks16.shape[1] != masks16.shape[2]:
        raise ValueError(f"Expected square masks [N, G, G], got {tuple(masks16.shape)}")

    if seed is not None:
        torch.manual_seed(int(seed))

    grid_size = int(masks16.shape[1])
    model = MicroSilhouettePredictor(
        text_dim=embeddings.shape[-1],
        hidden_dim=hidden_dim,
        grid_size=grid_size,
        metadata=metadata,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    pw = torch.tensor([pos_weight], dtype=torch.float32, device=embeddings.device)
    targets = masks16.float()

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(embeddings)
        loss = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)
        loss.backward()
        opt.step()

    model.eval()
    return model


def _load_embeddings_for_records(
    embeddings_path: str | os.PathLike,
    records: list[dict[str, Any]],
) -> torch.Tensor:
    """
    Load precomputed pooled text embeddings from a .pt file.
    Supports either:
      - dict[record_id -> 1D Tensor[D]] (recommended; order-independent)
      - 2D Tensor[N, D] aligned with the selected manifest records
    """
    raw = torch.load(embeddings_path, map_location="cpu", weights_only=True)
    if isinstance(raw, dict):
        missing = [r["id"] for r in records if r["id"] not in raw]
        if missing:
            raise ValueError(f"Embeddings file missing record id(s): {missing[:5]}")
        vecs = [torch.as_tensor(raw[r["id"]], dtype=torch.float32) for r in records]
        dims = {v.shape for v in vecs}
        if len(dims) != 1 or len(next(iter(dims))) != 1:
            raise ValueError(f"Inconsistent 1D embedding shapes in {embeddings_path}: {dims}")
        return torch.stack(vecs)
    if isinstance(raw, torch.Tensor):
        if raw.ndim != 2 or raw.shape[0] != len(records):
            raise ValueError(
                f"Expected tensor of shape [{len(records)}, D], got {tuple(raw.shape)}"
            )
        return raw.float()
    raise TypeError(f"Unsupported embeddings payload type: {type(raw).__name__}")


def main():
    ap = argparse.ArgumentParser(
        description="Benchmark or train Stage-1 Micro B/W Silhouette Predictor from an independent dataset manifest"
    )
    ap.add_argument("--bench", action="store_true", help="Benchmark CPU inference latency")
    ap.add_argument("--manifest", default="", help="Path to JSONL dataset manifest (independent/licensed masks)")
    ap.add_argument("--embeddings", default="", help="Path to precomputed pooled text embeddings (.pt dict or [N, D] tensor)")
    ap.add_argument("--split", default="train", help="Manifest split to train on (default: train)")
    ap.add_argument("--out", default="checkpoints/silhouette16.pt")
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--pos-weight", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--encoder-revision", default="", help="Optional text encoder revision recorded in checkpoint metadata")
    ap.add_argument("--pooling", default="masked_mean", help="Pooling strategy recorded in checkpoint metadata")
    args = ap.parse_args()

    if args.bench or not args.manifest:
        model = MicroSilhouettePredictor(text_dim=2560, hidden_dim=args.hidden_dim).eval()
        x = torch.randn(1, 2560)
        for _ in range(10):
            model.predict_mask16(x)
        t0 = time.perf_counter()
        n_runs = 200
        for _ in range(n_runs):
            m = model.predict_mask16(x)
        ms = (time.perf_counter() - t0) * 1000.0 / n_runs
        params = sum(p.numel() for p in model.parameters())
        print(f"MicroSilhouettePredictor: {params:,} params | {ms:.3f} ms/call on CPU | output shape {tuple(m.shape)}")
        return

    if not args.embeddings:
        ap.error("--embeddings is required when --manifest is provided")

    manifest_path = Path(args.manifest)
    records = load_silhouette_manifest(manifest_path, split=args.split, check_splits=True)
    X = _load_embeddings_for_records(args.embeddings, records)
    Y = load_manifest_masks(records, base_dir=manifest_path.parent, dilation=0).float()

    metadata = {
        "dataset_manifest": str(manifest_path),
        "split": args.split,
        "num_examples": len(records),
        "sources": sorted({r["source"] for r in records}),
        "rights": sorted({r["rights"] for r in records}),
        "encoder_revision": args.encoder_revision,
        "pooling": args.pooling,
        "seed": args.seed,
    }
    model = train_predictor(
        X,
        Y,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        lr=args.lr,
        pos_weight=args.pos_weight,
        seed=args.seed,
        metadata=metadata,
    )
    model.save(args.out, metadata=metadata)
    with torch.no_grad():
        preds = (torch.sigmoid(model(X)) > 0.5).float()
        iou = (preds * Y).sum() / ((preds + Y) > 0).float().sum().clamp_min(1)
        recall = (preds * Y).sum() / Y.sum().clamp_min(1)
    print(
        f"Saved {args.out} ({len(records)} examples, split={args.split}) "
        f"| Train IoU={iou:.3f} | Foreground Recall={recall:.3f}"
    )


if __name__ == "__main__":
    main()
