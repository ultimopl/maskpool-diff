import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from experiments.rdflow_sparse_bench import _sparse_window_level, make_auto_sparse_forward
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
