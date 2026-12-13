import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from experiments.rdflow_sparse_bench import make_auto_sparse_forward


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
