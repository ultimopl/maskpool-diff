import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from experiments.rdflow_sparse_bench import (
    _sparse_window_level,
    active_token_count,
    format_bench_summary,
    make_auto_sparse_forward,
)
from silhouette_net import MicroSilhouettePredictor, load_bw_mask16, train_predictor


@pytest.fixture
def inputs(monkeypatch):
    # Keep one feature vector per 4x4 patch throughout the toy encoder.
    layers = SimpleNamespace(
        grid_xy=lambda n, device: torch.cartesian_prod(torch.arange(n), torch.arange(n)).float(),
        merge=lambda h, n: h,
        split=lambda h, n: h,
        rope_tables=lambda xy, dim, theta: (xy, xy),
        timestep_embed=lambda t, dim: torch.zeros(1, 4),
    )
    monkeypatch.setitem(sys.modules, "rdflow.layers", layers)
    monkeypatch.setitem(sys.modules, "rdflow.model", SimpleNamespace(CHANNELS=4))
    sc = torch.full((1, 64, 64, 4), -1.0)
    sc[:, 16:32, 16:32, 3] = 1
    return dict(x_t=torch.zeros_like(sc), t=None, style=None, source=None,
                text=torch.zeros(1, 1, 4), text_mask=torch.ones(1, 1, dtype=torch.bool), sc=sc)


@pytest.mark.parametrize("reason", ["missing", "empty", "tiny", "full", "disabled"])
def test_dense_fallback(inputs, reason):
    if reason == "missing":
        inputs["sc"] = None
    elif reason in ("empty", "tiny", "full"):
        inputs["sc"].fill_(1 if reason == "full" else -1)
        if reason == "tiny":
            inputs["sc"][0, 20, 20, 3] = 1
    dense = Mock()
    forward, _ = make_auto_sparse_forward(
        object(), dense, warmup_steps=0, layer_end=0 if reason == "disabled" else 16
    )
    assert forward(**inputs) is dense.return_value
    dense.assert_called_once()
    assert dense.call_args.kwargs["sc"] is inputs["sc"]


def test_sandwich_pool_scatter_and_cached_mask(inputs):
    tokens = torch.arange(256 * 4).float().view(1, 256, 4)
    seen = []

    def block(h, mod, attend):
        def attention(x, xy, sin, mask):
            assert mask.shape == (1, 1, 1, x.size(1))
            assert xy.shape == (x.size(1), 2)
            seen.append((x.clone(), xy))
            return x + 1
        return attend(attention, h)

    def identity(h, *args):
        return h

    cfg = SimpleNamespace(attrs=False, bg_mode=False, self_cond=False, text_adapter=False,
                          palette_tokens=False, n_registers=1, head_dim=4, rope_theta=10000, dc=4)
    model = SimpleNamespace(
        cfg=cfg, n0=64, n1=32, nc=16, null_text=torch.zeros(1, 4),
        registers=torch.zeros(1, 4), modality=torch.zeros(3, 4),
        t_mlp=identity, style=lambda _: 0, source=lambda _: 0,
        text_pool=torch.nn.Linear(4, 4), text_proj=torch.nn.Linear(4, 4),
        inp=lambda _: tokens, down0=identity, down1=identity, merge0=identity, merge1=identity,
        core_ada=lambda _: torch.zeros(1, 24), core=[block] * 3,
        split1=identity, split0=identity, skip1=lambda x: x[..., :4], skip0=lambda x: x[..., :4],
        up1=identity, up0=identity, out_norm=identity, x_head=lambda x: x.repeat_interleave(16, 1),
    )
    dense = Mock()
    forward, state = make_auto_sparse_forward(
        model, dense, steps=4, warmup_steps=1, tail_steps=1, layer_start=1, layer_end=2
    )
    assert forward(**inputs) is dense.return_value
    _, result = forward(**inputs)
    # One register, null text, and one prompt token precede the spatial tokens.
    assert [x.size(1) for x, _ in seen] == [259, 3 + 36 + 1, 259]
    keep = torch.arange(256).view(16, 16)[3:9, 3:9].flatten()
    assert torch.equal(state["keep_idx"], keep)
    drop = state["drop_idx"]
    assert torch.equal(torch.cat([keep, drop]).sort().values, torch.arange(256))
    sparse, xy = seen[1]
    assert xy[-1].isnan().all()
    torch.testing.assert_close(xy[3:-1], seen[0][1][3 + keep])
    mean = tokens[:, drop].mean(1)
    torch.testing.assert_close(sparse[:, -1], mean + 1)
    torch.testing.assert_close(result[:, keep], tokens[:, keep] + 3)
    torch.testing.assert_close(result[:, drop], (mean + 3).expand(1, len(drop), 4))

    inputs["sc"].fill_(1)
    forward(**inputs)
    assert torch.equal(state["keep_idx"], keep)
    assert forward(**inputs) is dense.return_value
    assert dense.call_count == 2


def test_sparse_window_level_skips_empty_windows_and_pools_bg():
    torch.manual_seed(0)
    n, w, D = 16, 8, 4  # 2x2 = 4 windows of 8x8
    nw = (n // w) ** 2
    attn_batches = []
    mlp_w1_tokens = []

    class DummyMLP:
        def __init__(self):
            self.w1_lin = torch.nn.Linear(D, 2 * D, bias=False)
            self.w2_lin = torch.nn.Linear(D, D, bias=False)
            self.conv = torch.nn.Conv2d(D, D, 3, padding=1, groups=D)

        def w1(self, x):
            mlp_w1_tokens.append(x.shape[1])
            return self.w1_lin(x)

        def w2(self, x):
            return self.w2_lin(x)

        def __call__(self, x, hw):
            a, g = self.w1(x).chunk(2, -1)
            B, N, C = a.shape
            a = self.conv(a.transpose(1, 2).reshape(B, C, hw[0], hw[1])).reshape(B, C, N).transpose(1, 2)
            return self.w2(torch.nn.functional.silu(g) * a)

    def make_block():
        def attn(hw_, cos, sin):
            attn_batches.append(hw_.shape[0])
            assert cos.shape[0] == hw_.shape[0]
            assert sin.shape[0] == hw_.shape[0]
            return hw_ * 0.5

        return SimpleNamespace(
            n1=lambda x: x,
            n2=lambda x: x,
            attn=attn,
            mlp=DummyMLP(),
            table=torch.ones(6, D),
        )

    def _windows(x, shift):
        B, _, C = x.shape
        g = x.view(B, n, n, C)
        if shift:
            g = torch.roll(g, (-shift, -shift), (1, 2))
        return g.view(B, n // w, w, n // w, w, C).permute(0, 1, 3, 2, 4, 5).reshape(B * nw, w * w, C)

    def _unwindows(x, shift, B):
        C = x.shape[-1]
        g = x.view(B, n // w, n // w, w, w, C).permute(0, 1, 3, 2, 4, 5).reshape(B, n, n, C)
        if shift:
            g = torch.roll(g, (shift, shift), (1, 2))
        return g.reshape(B, n * n, C)

    level = SimpleNamespace(
        n=n, w=w, head_dim=4, theta=100.0,
        ada=lambda c: torch.zeros(c.shape[0], 6 * D),
        blocks=[make_block(), make_block()],
        _windows=_windows,
        _unwindows=_unwindows,
    )
    grid_xy = lambda sz, dev: torch.cartesian_prod(torch.arange(sz), torch.arange(sz)).float()
    rope_tables = lambda xy, dim, theta: (torch.ones(xy.shape[0], dim // 2), torch.zeros(xy.shape[0], dim // 2))

    # Only top-left 4x4 pixels active -> 1 active window out of 4 at shift=0, 1 active at shift=4.
    mask = torch.zeros((n, n), dtype=torch.bool)
    mask[0:4, 0:4] = True
    x = torch.randn(1, n * n, D)
    c = torch.zeros(1, D)
    out = _sparse_window_level(level, x, c, mask, rope_tables, grid_xy)
    assert out.shape == x.shape
    assert not out.isnan().any()
    # Each block should run 1 active window + 1 pooled BG window = 2 windows (instead of 4)
    assert attn_batches == [2, 2]
    # Each block's MLP w1 should see 16 active tokens + 1 pooled BG token = 17 (instead of 256)
    assert mlp_w1_tokens == [17, 17]

    # Full mask -> runs all 4 windows and all 256 tokens densely
    attn_batches.clear()
    mlp_w1_tokens.clear()
    out_full = _sparse_window_level(level, x, c, torch.ones((n, n), dtype=torch.bool), rope_tables, grid_xy)
    assert out_full.shape == x.shape
    assert attn_batches == [4, 4]
    assert mlp_w1_tokens == [256, 256]


def test_bw_mask_and_micro_predictor_step1_sparse(inputs, tmp_path):
    # 1. Direct B/W binary mask (without prediction) runs sparse from Step 1 even with sc=None
    tokens = torch.zeros(1, 256, 4)
    seen_lens = []

    def block(h, mod, attend):
        def attention(x, xy, sin, mask):
            seen_lens.append(x.size(1))
            return x
        return attend(attention, h)

    identity = lambda h, *args: h
    cfg = SimpleNamespace(attrs=False, bg_mode=False, self_cond=False, text_adapter=False,
                          palette_tokens=False, n_registers=1, head_dim=4, rope_theta=10000, dc=4)
    model = SimpleNamespace(
        cfg=cfg, n0=64, n1=32, nc=16, null_text=torch.zeros(1, 4),
        registers=torch.zeros(1, 4), modality=torch.zeros(3, 4),
        t_mlp=identity, style=lambda _: 0, source=lambda _: 0,
        text_pool=torch.nn.Linear(4, 4), text_proj=torch.nn.Linear(4, 4),
        inp=lambda _: tokens, down0=identity, down1=identity, merge0=identity, merge1=identity,
        core_ada=lambda _: torch.zeros(1, 24), core=[block],
        split1=identity, split0=identity, skip1=lambda x: x[..., :4], skip0=lambda x: x[..., :4],
        up1=identity, up0=identity, out_norm=identity, x_head=lambda x: x.repeat_interleave(16, 1),
    )

    bw = torch.zeros(64, 64)
    bw[16:32, 16:32] = 1.0  # 4x4 core patches -> 6x6 = 36 with dilation=1
    m16 = load_bw_mask16(bw, thresh=0.5, dilation=1)
    assert int(m16.sum()) == 36

    dense = Mock()
    inputs_step1 = dict(inputs, sc=None)
    fwd_bw, st_bw = make_auto_sparse_forward(
        model, dense, steps=4, warmup_steps=4, tail_steps=1, dilation=1, init_mask=bw
    )
    fwd_bw(**inputs_step1)
    assert dense.call_count == 0  # skipped warmup completely!
    assert st_bw["mask_source"] == "bw_mask"
    assert seen_lens == [3 + 36 + 1]

    # 2. Stage-1 MicroSilhouettePredictor trains, saves/loads, and runs sparse from Step 1
    torch.manual_seed(0)
    emb = torch.tensor([[1.0, -1.0, 0.5, 0.25]])
    target = torch.zeros(1, 16, 16)
    target[0, 4:8, 4:8] = 1.0
    pred = train_predictor(emb, target, hidden_dim=32, epochs=120, lr=1e-2)
    ckpt = tmp_path / "sil.pt"
    pred.save(ckpt)
    loaded = MicroSilhouettePredictor.load(ckpt)

    seen_lens.clear()
    inputs_pred = dict(inputs_step1, text=emb.unsqueeze(1))
    fwd_p, st_p = make_auto_sparse_forward(
        model, dense, steps=4, warmup_steps=4, tail_steps=1, dilation=1, silhouette_predictor=loaded
    )
    fwd_p(**inputs_pred)
    assert dense.call_count == 0
    assert st_p["mask_source"] == "predicted_bw"
    assert seen_lens == [3 + 36 + 1]

    # 3. CFG batch [cond, uncond(text_mask all False)] must exclude zeroed uncond row from predictor
    class _CondOnlyPredictor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.seen_batches = []

        def predict_mask16(self, pooled_text, thresh=0.5, dilation=1, min_active=16):
            self.seen_batches.append(pooled_text.detach().clone())
            out = torch.zeros((16, 16), dtype=torch.bool)
            out[4:8, 4:8] = True
            return out

    cfg_pred = _CondOnlyPredictor()
    tokens_b2 = torch.zeros(2, 256, 4)
    model_b2 = _make_toy_model(tokens_b2)
    fwd_cfg, st_cfg = make_auto_sparse_forward(
        model_b2, Mock(), steps=4, warmup_steps=4, tail_steps=1, dilation=0, silhouette_predictor=cfg_pred
    )
    text_b2 = torch.stack([emb, torch.zeros_like(emb)], dim=0)  # [2, 1, 4]
    mask_b2 = torch.tensor([[True], [False]])  # row 0 = cond, row 1 = CFG uncond
    fwd_cfg(
        x_t=torch.zeros(2, 64, 64, 4),
        t=torch.zeros(2),
        style=torch.zeros(2, dtype=torch.long),
        source=torch.zeros(2, dtype=torch.long),
        text=text_b2,
        text_mask=mask_b2,
        sc=None,
    )
    assert st_cfg["mask_source"] == "predicted_bw"
    assert len(cfg_pred.seen_batches) == 1
    assert cfg_pred.seen_batches[0].shape == (1, 4)
    assert torch.allclose(cfg_pred.seen_batches[0], emb)


def _make_toy_model(tokens, block_fn=None):
    if block_fn is None:
        def block_fn(h, mod, attend):
            return attend(lambda x, xy, sin, mask: x, h)

    identity = lambda h, *args: h
    cfg = SimpleNamespace(
        attrs=False, bg_mode=False, self_cond=False, text_adapter=False,
        palette_tokens=False, n_registers=1, head_dim=4, rope_theta=10000, dc=4,
    )
    return SimpleNamespace(
        cfg=cfg, n0=64, n1=32, nc=16, null_text=torch.zeros(1, 4),
        registers=torch.zeros(1, 4), modality=torch.zeros(3, 4),
        t_mlp=identity, style=lambda _: 0, source=lambda _: 0,
        text_pool=torch.nn.Linear(4, 4), text_proj=torch.nn.Linear(4, 4),
        inp=lambda _: tokens, down0=identity, down1=identity, merge0=identity, merge1=identity,
        core_ada=lambda c: torch.zeros(c.shape[0], 24), core=[block_fn],
        split1=identity, split0=identity, skip1=lambda x: x[..., :4], skip0=lambda x: x[..., :4],
        up1=identity, up0=identity, out_norm=identity, x_head=lambda x: x.repeat_interleave(16, 1),
    )


def test_load_bw_mask16_preserves_thin_strokes_on_rectangular_masks():
    mask_wide = torch.zeros(8, 64)
    mask_wide[:, 1] = 1
    out_wide = load_bw_mask16(mask_wide, dilation=0)
    assert out_wide.shape == (16, 16)
    assert out_wide.any()
    assert out_wide[:, 0].all()

    mask_tall = mask_wide.T
    out_tall = load_bw_mask16(mask_tall, dilation=0)
    assert out_tall.shape == (16, 16)
    assert out_tall.any()
    assert out_tall[0, :].all()


def test_batch_mask_union_auto_and_predictor(inputs):
    # Two batch items with disjoint foreground regions: top-left and bottom-right.
    sc = torch.full((2, 64, 64, 4), -1.0)
    sc[0, 0:16, 0:16, 3] = 1.0     # patches [0:4, 0:4]
    sc[1, 48:64, 48:64, 3] = 1.0   # patches [12:16, 12:16]
    batch_inputs = dict(
        x_t=torch.zeros_like(sc), t=None, style=None, source=None,
        text=torch.zeros(2, 1, 4), text_mask=torch.ones(2, 1, dtype=torch.bool), sc=sc,
    )
    model = _make_toy_model(torch.zeros(2, 256, 4))
    dense = Mock()
    fwd, st = make_auto_sparse_forward(model, dense, steps=4, warmup_steps=0, tail_steps=0, dilation=0)
    fwd(**batch_inputs)
    assert st["mask16"][0:4, 0:4].all()
    assert st["mask16"][12:16, 12:16].all()
    assert int(st["mask16"].sum()) == 32  # 16 + 16 union

    # Predictor union across batch items
    pred = MicroSilhouettePredictor(text_dim=4, hidden_dim=8)
    fixed_logits = torch.full((2, 16, 16), -10.0)
    fixed_logits[0, 0:4, 0:4] = 10.0
    fixed_logits[1, 12:16, 12:16] = 10.0
    pred.forward = lambda pooled_text: fixed_logits
    m16 = pred.predict_mask16(torch.zeros(2, 4), thresh=0.5, dilation=0)
    assert m16[0:4, 0:4].all()
    assert m16[12:16, 12:16].all()
    assert int(m16.sum()) == 32


def test_active_token_count_and_first_sparse_step_reporting(inputs):
    model = _make_toy_model(torch.zeros(1, 256, 4))

    # 1. Full mask -> dense fallback: 256/256, no first_sparse_step
    dense = Mock()
    full_inputs = dict(inputs, sc=torch.ones_like(inputs["sc"]))
    fwd_full, st_full = make_auto_sparse_forward(model, dense, steps=4, warmup_steps=0, tail_steps=0)
    fwd_full(**full_inputs)
    assert active_token_count(st_full) == 256
    assert st_full["first_sparse_step"] is None
    assert "dense fallback, 256/256 tokens" in format_bench_summary(st_full, 1.0, 1.0)

    # 2. Disabled sparse interval -> dense fallback: 256/256, no first_sparse_step
    dense_dis = Mock()
    fwd_dis, st_dis = make_auto_sparse_forward(model, dense_dis, steps=4, warmup_steps=0, tail_steps=0, layer_start=8, layer_end=8)
    fwd_dis(**inputs)
    assert active_token_count(st_dis) == 256
    assert st_dis["first_sparse_step"] is None
    assert "dense fallback, 256/256 tokens" in format_bench_summary(st_dis, 1.0, 1.0)

    # 2b. Out-of-range sparse interval entirely beyond the last block (16-block model, [16, 17)) or below 0 ([-2, 0))
    model16 = _make_toy_model(torch.zeros(1, 256, 4))
    model16.core = [model16.core[0]] * 16
    for ls_bad, le_bad in [(16, 17), (20, 25), (-2, 0)]:
        dense_oor = Mock()
        fwd_oor, st_oor = make_auto_sparse_forward(
            model16, dense_oor, steps=4, warmup_steps=0, tail_steps=0,
            layer_start=ls_bad, layer_end=le_bad, sparse_windows=False,
        )
        assert fwd_oor(**inputs) is dense_oor.return_value
        dense_oor.assert_called_once()
        assert active_token_count(st_oor) == 256
        assert st_oor["first_sparse_step"] is None
        assert "dense fallback, 256/256 tokens" in format_bench_summary(st_oor, 1.0, 1.0)

    # 3. Auto mode with warmup=2 -> first sparse step is 3
    dense_auto = Mock()
    fwd_auto, st_auto = make_auto_sparse_forward(model, dense_auto, steps=5, warmup_steps=2, tail_steps=1, dilation=1)
    for _ in range(5):
        fwd_auto(**inputs)
    assert st_auto["first_sparse_step"] == 3
    assert active_token_count(st_auto) == 37
    assert "37/256 tokens from step 3" in format_bench_summary(st_auto, 2.0, 1.0)

    # 4. Explicit B/W mask bypasses warmup=4 -> first sparse step is 1
    bw = torch.zeros(16, 16)
    bw[4:8, 4:8] = 1.0
    dense_bw = Mock()
    fwd_bw, st_bw = make_auto_sparse_forward(model, dense_bw, steps=4, warmup_steps=4, tail_steps=1, dilation=1, init_mask=bw)
    fwd_bw(**dict(inputs, sc=None))
    assert st_bw["first_sparse_step"] == 1
    assert active_token_count(st_bw) == 37
    assert "37/256 tokens from step 1" in format_bench_summary(st_bw, 2.0, 1.0)

    # 5. Predicted B/W mask bypasses warmup=4 -> first sparse step is 1
    pred = MicroSilhouettePredictor(text_dim=4, hidden_dim=8)
    logits = torch.full((1, 16, 16), -10.0)
    logits[0, 4:8, 4:8] = 10.0
    pred.forward = lambda pooled_text: logits
    dense_pr = Mock()
    fwd_pr, st_pr = make_auto_sparse_forward(model, dense_pr, steps=4, warmup_steps=4, tail_steps=1, dilation=1, silhouette_predictor=pred)
    fwd_pr(**dict(inputs, sc=None))
    assert st_pr["first_sparse_step"] == 1
    assert active_token_count(st_pr) == 37
    assert "37/256 tokens from step 1" in format_bench_summary(st_pr, 2.0, 1.0)


def test_ui_concurrent_requests_serialized_and_restores_forward(inputs, monkeypatch):
    import json
    import threading
    import time
    import urllib.request
    from http.server import ThreadingHTTPServer
    from PIL import Image
    import ui

    model = _make_toy_model(torch.zeros(1, 256, 4))

    def orig_forward(*args, **kwargs):
        time.sleep(0.01)
        return torch.zeros(1, 64, 64, 4), torch.zeros(1, 256, 4)

    model.forward = orig_forward

    class FakePipe:
        def __init__(self, m):
            self.model = m

        def read(self, prompt):
            return None

        def __call__(self, prompt, n=1, seed=42, transparent=True, steps=16):
            # Call model.forward for 2 steps so mid-run interleaving would corrupt state if unlocked.
            for _ in range(2):
                time.sleep(0.015)
                self.model.forward(**dict(inputs, sc=None))
            # Encode whether sparse forward was active into a deterministic solid color image.
            color = (10, 20, 30, 255) if self.model.forward is orig_forward else (40, 50, 60, 255)
            return [Image.new("RGBA", (64, 64), color)]

    pipe = FakePipe(model)
    monkeypatch.setattr(ui, "PIPE", pipe)
    monkeypatch.setattr(ui, "ORIG_FORWARD", orig_forward)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), ui.Handler)
    port = srv.server_address[1]
    t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
    t_srv.start()

    def post_run(payload):
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/run",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    # Two distinct B/W masks: 4x4 (16 + 1 = 17 tokens at dil=0) vs 6x6 (36 + 1 = 37 tokens at dil=0)
    m_small = [0] * 256
    for r in range(4, 8):
        for c in range(4, 8):
            m_small[r * 16 + c] = 1
    m_large = [0] * 256
    for r in range(4, 10):
        for c in range(4, 10):
            m_large[r * 16 + c] = 1

    req_a = {"prompt": "sword", "maskMode": "bw", "bwMask": m_small, "dilation": 0, "warmup": 4, "tail": 0}
    req_b = {"prompt": "shield", "maskMode": "bw", "bwMask": m_large, "dilation": 0, "warmup": 4, "tail": 0}

    try:
        seq_a = post_run(req_a)
        seq_b = post_run(req_b)
        assert seq_a["activeTokens"] == 17
        assert seq_b["activeTokens"] == 37
        assert pipe.model.forward is orig_forward

        results = {}
        barrier = threading.Barrier(2)

        def worker(key, payload):
            barrier.wait()
            results[key] = post_run(payload)

        ta = threading.Thread(target=worker, args=("a", req_a))
        tb = threading.Thread(target=worker, args=("b", req_b))
        ta.start()
        tb.start()
        ta.join()
        tb.join()

        assert results["a"]["activeTokens"] == seq_a["activeTokens"] == 17
        assert results["b"]["activeTokens"] == seq_b["activeTokens"] == 37
        assert results["a"]["sparsePng"] == seq_a["sparsePng"]
        assert results["b"]["sparsePng"] == seq_b["sparsePng"]
        assert pipe.model.forward is orig_forward

        # Full mask via UI should report 256 (not 257)
        req_full = {"prompt": "full", "maskMode": "bw", "bwMask": [1] * 256, "dilation": 0, "warmup": 0, "tail": 0}
        res_full = post_run(req_full)
        assert res_full["activeTokens"] == 256
        assert pipe.model.forward is orig_forward
    finally:
        srv.shutdown()
        srv.server_close()
