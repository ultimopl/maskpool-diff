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

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from silhouette_net import MicroSilhouettePredictor, load_bw_mask16


def _sparse_window_level(level, x, c, mask_2d, rope_tables, grid_xy):
    """Run a WindowLevel skipping empty 8x8 windows (+1 pooled BG window) and blank MLP tokens."""
    B, _, D = x.shape
    n, w = level.n, level.w
    nw = (n // w) ** 2
    mod = level.ada(F.silu(c)).view(B, 6, D)
    xy = grid_xy(n, x.device)

    flat_mask = mask_2d.reshape(-1)
    keep_tok = torch.where(flat_mask)[0]
    drop_tok = torch.where(~flat_mask)[0]
    has_drop_tok = len(drop_tok) > 0

    for i, blk in enumerate(level.blocks):
        shift = (w // 2) if i % 2 else 0
        m_shift = torch.roll(mask_2d, (-shift, -shift), (0, 1)) if shift else mask_2d
        win_active = m_shift.view(n // w, w, n // w, w).permute(0, 2, 1, 3).reshape(nw, w * w).any(dim=1)
        keep_w = torch.where(win_active)[0]
        drop_w = torch.where(~win_active)[0]

        cos, sin = rope_tables(level._windows(xy[None], shift).reshape(-1, 2), level.head_dim, level.theta)
        cos = cos.view(nw, w * w, -1)[:, None]
        sin = sin.view(nw, w * w, -1)[:, None]

        sh1, sc1, g1, sh2, sc2, g2 = (mod + blk.table[None]).unbind(1)
        h_attn = blk.n1(x) * (1 + sc1[:, None]) + sh1[:, None]
        hw_ = level._windows(h_attn, shift)
        if len(drop_w) == 0:
            o = blk.attn(hw_, cos.repeat(B, 1, 1, 1), sin.repeat(B, 1, 1, 1))
            attn_out = level._unwindows(o, shift, B)
        else:
            Kw, Dw = len(keep_w), len(drop_w)
            hw_v = hw_.view(B, nw, w * w, D)
            hw_bg = hw_v[:, drop_w].mean(dim=1, keepdim=True)
            hw_sp = torch.cat([hw_v[:, keep_w], hw_bg], dim=1).reshape(B * (Kw + 1), w * w, D)
            cos_bg = torch.ones((1, 1, w * w, cos.shape[-1]), device=cos.device, dtype=cos.dtype)
            sin_bg = torch.zeros_like(cos_bg)
            cos_sp = torch.cat([cos[keep_w], cos_bg], dim=0).repeat(B, 1, 1, 1)
            sin_sp = torch.cat([sin[keep_w], sin_bg], dim=0).repeat(B, 1, 1, 1)
            o_sp = blk.attn(hw_sp, cos_sp, sin_sp).view(B, Kw + 1, w * w, D)
            o_full = torch.empty((B, nw, w * w, D), device=x.device, dtype=o_sp.dtype)
            o_full[:, keep_w] = o_sp[:, :Kw]
            o_full[:, drop_w] = o_sp[:, -1:].expand(-1, Dw, -1, -1)
            attn_out = level._unwindows(o_full.reshape(B * nw, w * w, D), shift, B)
        x = x + g1[:, None] * attn_out

        h_mlp = blk.n2(x) * (1 + sc2[:, None]) + sh2[:, None]
        if not has_drop_tok:
            mlp_out = blk.mlp(h_mlp, (n, n))
        else:
            Kt, Dt = len(keep_tok), len(drop_tok)
            h_bg = h_mlp[:, drop_tok].mean(dim=1, keepdim=True)
            h_sp = torch.cat([h_mlp[:, keep_tok], h_bg], dim=1)
            a_sp, g_sp = blk.mlp.w1(h_sp).chunk(2, -1)
            if blk.mlp.conv is not None:
                H = a_sp.shape[-1]
                a_grid = torch.empty((B, n * n, H), device=x.device, dtype=a_sp.dtype)
                a_grid[:, keep_tok] = a_sp[:, :Kt]
                a_grid[:, drop_tok] = a_sp[:, -1:].expand(-1, Dt, -1)
                a_grid = blk.mlp.conv(a_grid.transpose(1, 2).reshape(B, H, n, n)).reshape(B, H, n * n).transpose(1, 2)
                a_sp = torch.cat([a_grid[:, keep_tok], a_grid[:, drop_tok].mean(dim=1, keepdim=True)], dim=1)
            out_sp = blk.mlp.w2(F.silu(g_sp) * a_sp)
            mlp_out = torch.empty((B, n * n, D), device=x.device, dtype=out_sp.dtype)
            mlp_out[:, keep_tok] = out_sp[:, :Kt]
            mlp_out[:, drop_tok] = out_sp[:, -1:].expand(-1, Dt, -1)
        x = x + g2[:, None] * mlp_out

    return x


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
    sparse_windows=True,
    init_mask=None,
    silhouette_predictor=None,
    predictor_thresh=0.5,
    min_savings=0.0,
    state=None,
    *,
    init_mask_source="bw_mask",
    on_mask_ready=None,
    mask_lookup=None,
    cache_dilation=0,
):
    from rdflow.layers import grid_xy, merge, split, rope_tables, timestep_embed
    from rdflow.model import CHANNELS

    if isinstance(silhouette_predictor, (str, os.PathLike)):
        silhouette_predictor = MicroSilhouettePredictor.load(silhouette_predictor)

    def _init_state_fields(target_state):
        target_state["step"] = 0
        target_state["evals"] = 0
        target_state["sparse_steps"] = 0
        target_state["total_tokens"] = 256
        target_state["keep_idx"] = None
        target_state["drop_idx"] = None
        target_state["mask16"] = None
        target_state["mask32"] = None
        target_state["mask64"] = None
        target_state["mask_source"] = "auto"
        target_state["first_sparse_step"] = None
        target_state["fallback_reason"] = None
        target_state["cache_hit"] = False
        target_state["_run_init_mask"] = None
        target_state["_run_init_mask_source"] = None
        target_state["_run_dilation"] = None
        target_state["_prev_t"] = None
        target_state["_t_dir"] = 0

    if state is None:
        state = {}
        _init_state_fields(state)
    else:
        state.setdefault("step", 0)
        state.setdefault("evals", 0)
        state.setdefault("sparse_steps", 0)
        state.setdefault("total_tokens", 256)
        state.setdefault("keep_idx", None)
        state.setdefault("drop_idx", None)
        state.setdefault("mask16", None)
        state.setdefault("mask32", None)
        state.setdefault("mask64", None)
        state.setdefault("mask_source", "auto")
        state.setdefault("first_sparse_step", None)
        state.setdefault("fallback_reason", None)
        state.setdefault("cache_hit", False)
        state.setdefault("_run_init_mask", None)
        state.setdefault("_run_init_mask_source", None)
        state.setdefault("_run_dilation", None)
        state.setdefault("_prev_t", None)
        state.setdefault("_t_dir", 0)

    def _reset_run():
        _init_state_fields(state)

    state["reset"] = _reset_run
    state["begin_generation"] = _reset_run

    def _set_mask16(mask16_dil, source_name):
        if mask16_dil.sum() < 16:
            mask16_dil = torch.ones_like(mask16_dil, dtype=torch.bool)
            if state["first_sparse_step"] is None:
                state["fallback_reason"] = "tiny_foreground"
        state["total_tokens"] = int(mask16_dil.numel())
        state["mask16"] = mask16_dil
        state["mask32"] = F.interpolate(mask16_dil[None, None].float(), scale_factor=2, mode="nearest")[0, 0] > 0
        state["mask64"] = F.interpolate(mask16_dil[None, None].float(), scale_factor=4, mode="nearest")[0, 0] > 0
        state["keep_idx"] = torch.where(mask16_dil.reshape(-1))[0]
        state["drop_idx"] = torch.where(~mask16_dil.reshape(-1))[0]
        state["mask_source"] = source_name

    def auto_sparse_forward(self, x_t, t, style, source, text, text_mask, pal=None, attrs=None, sc=None, bg=None):
        cur_t = float(t.reshape(-1)[0].item()) if (t is not None and t.numel() > 0) else None
        prev_t = state.get("_prev_t")
        t_dir = state.get("_t_dir", 0)

        # Automatically reset per-run state when a new sampling trajectory starts:
        # 1) timestep direction reverses (e.g. Run 2 restarts at t=0 after Run 1 ended at t=0.94), or
        # 2) previous run already reached `steps` and a new logical step arrives.
        # Repeated evaluations at the same timestep (including t=0.0 for CFG) belong to the same step.
        same_t = (
            cur_t is not None
            and prev_t is not None
            and abs(cur_t - prev_t) <= 1e-5
        )
        if state["step"] > 0:
            reversed_t = (
                cur_t is not None
                and prev_t is not None
                and t_dir != 0
                and (cur_t - prev_t) * t_dir < -1e-5
            )
            finished_prev = state["step"] >= steps and not same_t
            if reversed_t or finished_prev:
                _reset_run()
                prev_t = None
                t_dir = 0
                same_t = False

        if cur_t is not None and prev_t is not None and abs(cur_t - prev_t) > 1e-5 and t_dir == 0:
            state["_t_dir"] = 1 if cur_t > prev_t else -1

        state["evals"] = state.get("evals", 0) + 1
        if not same_t or state["step"] == 0:
            state["step"] += 1
        state["_prev_t"] = cur_t
        s = state["step"]

        # At the start of each generation, check dynamic mask_lookup (e.g. SeedMaskCache)
        # unless an explicit manual init_mask was supplied.
        if s == 1 and state["evals"] == 1 and init_mask is None and mask_lookup is not None:
            looked_up = mask_lookup()
            if looked_up is not None:
                state["_run_init_mask"] = looked_up
                state["_run_init_mask_source"] = "seed_cache"
                state["_run_dilation"] = max(0, int(cache_dilation))
                state["cache_hit"] = True
            else:
                state["cache_hit"] = False

        run_init_mask = init_mask if init_mask is not None else state.get("_run_init_mask")
        run_mask_source = init_mask_source if init_mask is not None else (state.get("_run_init_mask_source") or "bw_mask")
        run_dilation = dilation if (init_mask is not None or state.get("_run_init_mask") is None) else int(state.get("_run_dilation", 0))
        has_step1_mask = run_init_mask is not None or silhouette_predictor is not None
        eff_warmup = 0 if has_step1_mask else warmup_steps

        n_layers = len(self.core) if hasattr(self, "core") else None
        if n_layers is not None:
            ls = max(0, min(n_layers, int(layer_start)))
            le = max(ls, min(n_layers, int(layer_end)))
        else:
            ls = max(0, int(layer_start))
            le = max(ls, int(layer_end))
        if ls >= le:
            if state["first_sparse_step"] is None:
                state["fallback_reason"] = "disabled_layers"
            return orig_forward(x_t, t, style, source, text, text_mask, pal=pal, attrs=attrs, sc=sc, bg=bg)
        if s <= eff_warmup or s > (steps - tail_steps):
            return orig_forward(x_t, t, style, source, text, text_mask, pal=pal, attrs=attrs, sc=sc, bg=bg)
        if not has_step1_mask and sc is None:
            if state["first_sparse_step"] is None:
                state["fallback_reason"] = "missing_self_cond"
            return orig_forward(x_t, t, style, source, text, text_mask, pal=pal, attrs=attrs, sc=sc, bg=bg)

        if state["keep_idx"] is None:
            if run_init_mask is not None:
                m16 = load_bw_mask16(run_init_mask, thresh=0.5, dilation=run_dilation, device=x_t.device)
                _set_mask16(m16, run_mask_source)
            elif silhouette_predictor is not None:
                dropped_p = ~text_mask.any(1)
                t_clean = torch.where(dropped_p[:, None, None], torch.zeros_like(text), text)
                pooled_p = (t_clean * text_mask[..., None]).sum(1) / text_mask.sum(1, keepdim=True).clamp_min(1)
                cond_pooled = pooled_p[~dropped_p] if (~dropped_p).any() else pooled_p
                m16 = silhouette_predictor.predict_mask16(
                    cond_pooled.to(next(silhouette_predictor.parameters()).device),
                    thresh=predictor_thresh,
                    dilation=dilation,
                ).to(x_t.device)
                _set_mask16(m16, "predicted_bw")
            else:
                alpha_pred = sc[:, :, :, 3]
                p16 = F.max_pool2d(alpha_pred[:, None], 4, stride=4)
                mask16 = (p16 > alpha_thresh).any(dim=0, keepdim=True).float()
                for _ in range(max(0, int(dilation))):
                    mask16 = F.max_pool2d(mask16, 3, stride=1, padding=1)
                _set_mask16(mask16[0, 0] > 0, "auto")

        keep_idx = state["keep_idx"]
        drop_idx = state["drop_idx"]
        if len(drop_idx) == 0:
            if state["first_sparse_step"] is None and state["fallback_reason"] is None:
                state["fallback_reason"] = "full_mask"
            return orig_forward(x_t, t, style, source, text, text_mask, pal=pal, attrs=attrs, sc=sc, bg=bg)

        total_tokens = int(state.get("total_tokens", 256))
        savings = 1.0 - (len(keep_idx) + 1) / max(total_tokens, 1)
        if min_savings > 0.0 and savings < min_savings:
            if state["first_sparse_step"] is None:
                state["fallback_reason"] = "low_savings"
            return orig_forward(x_t, t, style, source, text, text_mask, pal=pal, attrs=attrs, sc=sc, bg=bg)

        state["fallback_reason"] = None
        state["sparse_steps"] += 1
        if state.get("first_sparse_step") is None:
            state["first_sparse_step"] = s
            if on_mask_ready is not None and not state.get("cache_hit", False) and state.get("mask16") is not None:
                on_mask_ready(state["mask16"])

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

        def run_window(level, h, mask_2d):
            if sparse_windows and hasattr(level, "blocks"):
                return _sparse_window_level(level, h, c, mask_2d, rope_tables, grid_xy)
            return level(h, c)

        h0 = run_window(self.down0, self.inp(xin), state["mask64"])
        h1 = run_window(self.down1, self.merge0(merge(h0, self.n0)), state["mask32"])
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

        u1 = run_window(self.up1, self.skip1(torch.cat([split(self.split1(hc_cur), self.n1), h1], -1)), state["mask32"])
        u0 = self.out_norm(run_window(self.up0, self.skip0(torch.cat([split(self.split0(u1), self.n0), h0], -1)), state["mask64"]))
        return self.x_head(u0).view(B, self.n0, self.n0, CHANNELS), u0

    return types.MethodType(auto_sparse_forward, model), state


def active_token_count(state, total_tokens=256):
    total = int(state.get("total_tokens", total_tokens))
    keep_idx = state.get("keep_idx")
    drop_idx = state.get("drop_idx")
    if (
        state.get("first_sparse_step") is not None
        and keep_idx is not None
        and drop_idx is not None
        and len(drop_idx) > 0
    ):
        return len(keep_idx) + 1
    return total


def format_bench_summary(state, t_dense, t_sparse, total_tokens=256):
    total = int(state.get("total_tokens", total_tokens))
    first_step = state.get("first_sparse_step")
    k = active_token_count(state, total_tokens=total)
    speedup = t_dense / max(t_sparse, 1e-9)
    if first_step is None:
        reason = state.get("fallback_reason")
        suffix = f", reason={reason}" if reason else ""
        return f"Dense: {t_dense:.2f}s | Auto-Sparse (dense fallback, {k}/{total} tokens{suffix}): {t_sparse:.2f}s | Speedup: {speedup:.2f}x"
    return f"Dense: {t_dense:.2f}s | Auto-Sparse ({k}/{total} tokens from step {first_step}): {t_sparse:.2f}s | Speedup: {speedup:.2f}x"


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
    ap.add_argument("--no-sparse-windows", action="store_true", help="Disable empty 8x8 window skipping in down0/down1/up1/up0")
    ap.add_argument("--bw-mask", default="", help="Optional B/W binary mask PNG (white=active, black=BG); skips warmup steps")
    ap.add_argument("--silhouette-ckpt", default="", help="Optional Stage-1 MicroSilhouettePredictor .pt checkpoint; predicts 16x16 B/W mask at Step 1")
    ap.add_argument("--min-savings", type=float, default=0.0, help="Minimum fraction of spatial tokens saved to enable pooling (e.g. 0.15); falls back to dense below this")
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
        sparse_windows=not args.no_sparse_windows,
        init_mask=args.bw_mask or None,
        silhouette_predictor=args.silhouette_ckpt or None,
        min_savings=args.min_savings,
    )
    pipe.model.forward = sparse_fn
    t0 = time.perf_counter()
    img_sparse = pipe(args.prompt, n=1, seed=args.seed, transparent=True, steps=args.steps)[0]
    t_sparse = time.perf_counter() - t0

    print(format_bench_summary(state, t_dense, t_sparse))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    grid = Image.new("RGBA", (64 * 2 + 12, 64 + 8), (32, 36, 48, 255))
    grid.alpha_composite(img_dense, (4, 4))
    grid.alpha_composite(img_sparse, (64 + 8, 4))
    grid.resize((grid.width * 4, grid.height * 4), Image.NEAREST).save(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
