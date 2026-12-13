#!/usr/bin/env python3
"""
Stage-1 Micro B/W Silhouette Predictor for MaskPool-Diff.

Predicts a 16x16 binary foreground occupancy mask directly from a pooled text
embedding in < 1 ms on CPU, allowing Stage-2 (RD Flow 64 / DiT) to run in
Pooled Sparse mode from Step 1 with zero warmup dense steps.

Usage (training on a folder of prompt+RGBA pairs or distilling from RD Flow 64):
    python silhouette_net.py --train-dir ./dataset --out checkpoints/silhouette16.pt
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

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
        t = torch.tensor(list(img.getdata()), dtype=torch.float32).view(img.height, img.width) / 255.0
    elif isinstance(mask_source, Image.Image):
        img = mask_source.convert("L")
        t = torch.tensor(list(img.getdata()), dtype=torch.float32).view(img.height, img.width) / 255.0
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
    if m4.shape[-2:] != (16, 16):
        # Max-pool / area downscale so thin 1px strokes are never lost
        if m4.shape[-2] >= 16 and m4.shape[-1] >= 16:
            m4 = F.adaptive_max_pool2d(m4, (16, 16))
        else:
            m4 = F.interpolate(m4, size=(16, 16), mode="nearest")

    mask = (m4 > thresh).float()
    for _ in range(max(0, int(dilation))):
        mask = F.max_pool2d(mask, 3, stride=1, padding=1)
    return mask[0, 0] > 0


class MicroSilhouettePredictor(nn.Module):
    """
    Ultra-lightweight Stage-1 B/W silhouette predictor:
    pooled text embedding [B, text_dim] -> [B, 16, 16] binary mask logits.
    Runs in < 1 ms on CPU (~0.7M params at hidden=256).
    """

    def __init__(self, text_dim: int = 2560, hidden_dim: int = 256, grid_size: int = 16):
        super().__init__()
        self.text_dim = int(text_dim)
        self.hidden_dim = int(hidden_dim)
        self.grid_size = int(grid_size)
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
        probs = torch.sigmoid(logits[0:1, None])  # [1, 1, 16, 16]
        mask = (probs > thresh).float()
        for _ in range(max(0, int(dilation))):
            mask = F.max_pool2d(mask, 3, stride=1, padding=1)
        out = mask[0, 0] > 0
        if out.sum() < min_active:
            out[:] = True
        return out

    def save(self, path: str | os.PathLike) -> None:
        os.makedirs(os.path.dirname(str(path)) or ".", exist_ok=True)
        torch.save(
            {
                "text_dim": self.text_dim,
                "hidden_dim": self.hidden_dim,
                "grid_size": self.grid_size,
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
) -> MicroSilhouettePredictor:
    """
    Train MicroSilhouettePredictor on (pooled_text [N, D], binary mask [N, 16, 16]).
    Uses pos_weight > 1.0 to bias toward recall (never clip foreground pixels).
    """
    model = MicroSilhouettePredictor(text_dim=embeddings.shape[-1], hidden_dim=hidden_dim)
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


def main():
    ap = argparse.ArgumentParser(description="Benchmark or train Stage-1 Micro B/W Silhouette Predictor")
    ap.add_argument("--bench", action="store_true", help="Benchmark CPU inference latency")
    ap.add_argument("--distill-rdflow", default="", help="Path to ~/rd-flow-64 to distill from live prompts")
    ap.add_argument("--out", default="checkpoints/silhouette16.pt")
    ap.add_argument("--epochs", type=int, default=200)
    args = ap.parse_args()

    if args.bench or not args.distill_rdflow:
        model = MicroSilhouettePredictor(text_dim=2560, hidden_dim=256).eval()
        x = torch.randn(1, 2560)
        # Warmup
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

    import sys
    sys.path.insert(0, os.path.expanduser(args.distill_rdflow))
    from rdflow.pipeline import Pipeline

    prompts = [
        "pixel art game character sprite, female knight in crimson steel armor, idle pose, transparent background",
        "pixel art game asset, ornate golden fantasy longsword with glowing blue gem, vertical, transparent background",
        "pixel art game asset, glowing red health potion bottle with cork, transparent background",
        "pixel art game character sprite, hooded dark mage holding wooden staff, transparent background",
        "pixel art game asset, wooden kite shield with iron rim, transparent background",
        "pixel art game asset, silver battle axe, vertical, transparent background",
        "pixel art game character sprite, small green goblin with dagger, transparent background",
        "pixel art game asset, golden treasure chest closed, transparent background",
    ]

    pipe = Pipeline.load(text_device="cpu", model_device="cpu")
    embs, masks = [], []
    for i, pr in enumerate(prompts):
        text, tmask = pipe.read(pr)
        pooled = (text * tmask[..., None]).sum(1) / tmask.sum(1, keepdim=True).clamp_min(1)
        img = pipe(pr, n=1, seed=42, transparent=True, steps=16)[0]
        alpha = torch.tensor([px[3] for px in img.getdata()], dtype=torch.float32).view(64, 64) / 255.0
        m16 = load_bw_mask16(alpha, thresh=0.1, dilation=0)
        embs.append(pooled[0].float())
        masks.append(m16.float())
        print(f"[{i+1}/{len(prompts)}] active={int(m16.sum())}/256 | {pr[:50]}...")

    X = torch.stack(embs)
    Y = torch.stack(masks)
    model = train_predictor(X, Y, epochs=args.epochs)
    model.save(args.out)
    with torch.no_grad():
        preds = (torch.sigmoid(model(X)) > 0.5).float()
        iou = (preds * Y).sum() / ((preds + Y) > 0).float().sum().clamp_min(1)
        recall = (preds * Y).sum() / Y.sum().clamp_min(1)
    print(f"Saved {args.out} | Train IoU={iou:.3f} | Foreground Recall={recall:.3f}")


if __name__ == "__main__":
    main()
