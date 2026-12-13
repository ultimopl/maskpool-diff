#!/usr/bin/env python3
"""
MaskPool-Diff benchmark for RD Flow 64:
Compares Dense (256/256 core tokens) vs. Auto-Silhouette Pooled Sparse Core
(Steps 1-3 dense -> Steps 4-16 active tokens + 1 pooled background token).
"""

import argparse
import os
import sys
import time
import types
from PIL import Image
import torch
import torch.nn.functional as F


def make_auto_sparse_forward(
    model,
    orig_forward,
    steps=16,
    warmup_steps=4,
    tail_steps=2,
    layer_start=0,
    layer_end=16,
    alpha_thresh=-0.6,
    dilation=1,
    state=None,
):
    from rdflow.layers import grid_xy, merge, split, rope_tables, timestep_embed
    from rdflow.model import CHANNELS

    if state is None:
        state = {"step": 0, "keep_idx": None, "drop_idx": None}

    def auto_sparse_forward(self, x_t, t, style, source, text, text_mask, pal=None, attrs=None, sc=None, bg=None):
        state["step"] += 1
        s = state["step"]
        if s <= warmup_steps or s > (steps - tail_steps) or sc is None or layer_start >= layer_end:
            return orig_forward(x_t, t, style, source, text, text_mask, pal=pal, attrs=attrs, sc=sc, bg=bg)

        if state["keep_idx"] is None:
            alpha_pred = sc[0, :, :, 3]
            p16 = F.max_pool2d(alpha_pred[None, None], 4, stride=4)
            mask16 = (p16 > alpha_thresh).float()
            for _ in range(max(0, int(dilation))):
                mask16 = F.max_pool2d(mask16, 3, stride=1, padding=1)
            mask16_dil = mask16[0, 0] > 0
            if mask16_dil.sum() < 16:
                mask16_dil[:] = True
            state["keep_idx"] = torch.where(mask16_dil.reshape(-1))[0]
            state["drop_idx"] = torch.where(~mask16_dil.reshape(-1))[0]

        keep_idx = state["keep_idx"]
        drop_idx = state["drop_idx"]
        if len(drop_idx) == 0:
            return orig_forward(x_t, t, style, source, text, text_mask, pal=pal, attrs=attrs, sc=sc, bg=bg)

        cfg = self.cfg
        B = x_t.shape[0]
        dropped = ~text_mask.any(1)
        text = torch.where(dropped[:, None, None], torch.zeros_like(text), text)
        text = torch.cat([self.null_text[None].expand(B, -1, -1).to(text.dtype), text], 1)
        tmask = torch.cat([dropped[:, None], text_mask], 1)
        pooled = (text * tmask[..., None]).sum(1) / tmask.sum(1, keepdim=True).clamp_min(1)
        c = (
            self.t_mlp(timestep_embed(t, 256))
            + self.style(style)
            + self.source(source)
            + self.text_pool(pooled.to(self.text_pool.weight.dtype))
        )
        if cfg.attrs and attrs is not None:
            for j, emb in enumerate(self.attr_emb):
                c = c + emb(attrs[:, j])
        if cfg.bg_mode and bg is not None:
            c = c + self.bg_emb(bg)

        xin = x_t.reshape(B, -1, CHANNELS)
        if cfg.self_cond:
            prev = sc if sc is not None else torch.zeros_like(x_t)
            xin = torch.cat([xin, prev.reshape(B, -1, CHANNELS).to(xin.dtype)], -1)

        h0 = self.down0(self.inp(xin), c)
        h1 = self.down1(self.merge0(merge(h0, self.n0)), c)
        ctx = self.text_proj(text.to(self.text_proj.weight.dtype))
        if cfg.text_adapter:
            L0 = ctx.shape[1]
            tc, ts = rope_tables(torch.full((L0, 2), float("nan"), device=x_t.device), cfg.head_dim, cfg.rope_theta)
            zmod = torch.zeros(B, 6, cfg.dc, device=x_t.device, dtype=ctx.dtype)
            amask = tmask[:, None, None, :]
            for blk in self.adapter:
                ctx = blk(ctx, zmod, lambda attn, h: attn(h, tc, ts, amask))

        hc_full = self.merge1(merge(h1, self.n1))
        R, L = cfg.n_registers, text.shape[1]
        parts = [self.registers[None].expand(B, -1, -1) + self.modality[0], ctx + self.modality[1]]
        masks = [torch.ones(B, R, dtype=torch.bool, device=x_t.device), tmask]
        Pn = 0
        if cfg.palette_tokens and pal is not None:
            Pn = int(pal["valid"].shape[1])
            pt = self.pal_tok(self.palette_embed(pal).to(self.pal_tok.weight.dtype))
            parts.append(pt + self.modality[3])
            masks.append(pal["valid"])
        S = R + L + Pn

        full_xy = grid_xy(self.nc, x_t.device)
        nan_s = torch.full((S, 2), float("nan"), device=x_t.device)
        mod = self.core_ada(F.silu(c)).view(B, 6, cfg.dc)

        n_layers = len(self.core)
        ls = max(0, min(n_layers, int(layer_start)))
        le = max(ls, min(n_layers, int(layer_end)))

        # Pre-sparse dense core layers [0 .. ls)
        prefix_toks = torch.cat(parts, 1)
        hc_cur = hc_full + self.modality[2]
        if ls > 0:
            tok_dense = torch.cat([prefix_toks, hc_cur], 1)
            cos_d, sin_d = rope_tables(torch.cat([nan_s, full_xy]), cfg.head_dim, cfg.rope_theta)
            km_d = torch.cat(masks + [torch.ones(B, self.nc ** 2, dtype=torch.bool, device=x_t.device)], 1)[:, None, None, :]
            for blk in self.core[:ls]:
                tok_dense = blk(tok_dense, mod, lambda attn, h: attn(h, cos_d, sin_d, km_d))
            prefix_toks = tok_dense[:, :S]
            hc_cur = tok_dense[:, S:]

        # Sparse pooled core layers [ls .. le)
        if le > ls:
            hc_keep = hc_cur[:, keep_idx]
            bg_tok = hc_cur[:, drop_idx].mean(dim=1, keepdim=True)
            img_toks = torch.cat([hc_keep, bg_tok], dim=1)
            img_xy = torch.cat([full_xy[keep_idx], torch.full((1, 2), float("nan"), device=x_t.device)], dim=0)
            tok_sp = torch.cat([prefix_toks, img_toks], 1)
            cos_s, sin_s = rope_tables(torch.cat([nan_s, img_xy]), cfg.head_dim, cfg.rope_theta)
            km_s = torch.cat(masks + [torch.ones(B, img_toks.shape[1], dtype=torch.bool, device=x_t.device)], 1)[:, None, None, :]
            for blk in self.core[ls:le]:
                tok_sp = blk(tok_sp, mod, lambda attn, h: attn(h, cos_s, sin_s, km_s))
            prefix_toks = tok_sp[:, :S]
            out_img = tok_sp[:, S:]
            hc_out = hc_cur.clone()
            hc_out[:, keep_idx] = out_img[:, : len(keep_idx)]
            hc_out[:, drop_idx] = out_img[:, -1:].expand(-1, len(drop_idx), -1)
            hc_cur = hc_out

        # Post-sparse dense core layers [le .. n_layers)
        if le < n_layers:
            tok_dense = torch.cat([prefix_toks, hc_cur], 1)
            cos_d, sin_d = rope_tables(torch.cat([nan_s, full_xy]), cfg.head_dim, cfg.rope_theta)
            km_d = torch.cat(masks + [torch.ones(B, self.nc ** 2, dtype=torch.bool, device=x_t.device)], 1)[:, None, None, :]
            for blk in self.core[le:]:
                tok_dense = blk(tok_dense, mod, lambda attn, h: attn(h, cos_d, sin_d, km_d))
            hc_cur = tok_dense[:, S:]

        u1 = self.up1(self.skip1(torch.cat([split(self.split1(hc_cur), self.n1), h1], -1)), c)
        u0 = self.out_norm(self.up0(self.skip0(torch.cat([split(self.split0(u1), self.n0), h0], -1)), c))
        return self.x_head(u0).view(B, self.n0, self.n0, CHANNELS), u0

    return types.MethodType(auto_sparse_forward, model), state


def main():
    ap = argparse.ArgumentParser(description="Benchmark MaskPool-Diff on RD Flow 64")
    ap.add_argument("--rdflow-dir", default=os.path.expanduser("~/rd-flow-64"))
    ap.add_argument("--prompt", default="pixel art game asset, ornate golden fantasy longsword with glowing blue gem, vertical, dark crisp outlines, transparent background")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--tail", type=int, default=2)
    ap.add_argument("--layer-start", type=int, default=0, help="First core layer to mask (0..15)")
    ap.add_argument("--layer-end", type=int, default=16, help="End core layer to mask (exclusive, 1..16)")
    ap.add_argument("--out", default="out/compare.png")
    args = ap.parse_args()

    sys.path.insert(0, args.rdflow_dir)
    from rdflow.pipeline import Pipeline

    pipe = Pipeline.load(text_device="cpu", model_device="cpu")
    orig_forward = pipe.model.forward
    pipe.read(args.prompt)

    pipe.model.forward = orig_forward
    t0 = time.perf_counter()
    img_dense = pipe(args.prompt, n=1, seed=args.seed, transparent=True, steps=args.steps)[0]
    t_dense = time.perf_counter() - t0

    sparse_fn, state = make_auto_sparse_forward(
        pipe.model,
        orig_forward,
        steps=args.steps,
        warmup_steps=args.warmup,
        tail_steps=args.tail,
        layer_start=args.layer_start,
        layer_end=args.layer_end,
    )
    pipe.model.forward = sparse_fn
    t0 = time.perf_counter()
    img_sparse = pipe(args.prompt, n=1, seed=args.seed, transparent=True, steps=args.steps)[0]
    t_sparse = time.perf_counter() - t0

    k = len(state["keep_idx"]) if state["keep_idx"] is not None else 256
    print(f"Dense: {t_dense:.2f}s | Auto-Sparse ({k + 1}/256 tokens from step {args.warmup + 1}): {t_sparse:.2f}s | Speedup: {t_dense / t_sparse:.2f}x")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    grid = Image.new("RGBA", (64 * 2 + 12, 64 + 8), (32, 36, 48, 255))
    grid.alpha_composite(img_dense, (4, 4))
    grid.alpha_composite(img_sparse, (64 + 8, 4))
    grid.resize((grid.width * 4, grid.height * 4), Image.NEAREST).save(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
