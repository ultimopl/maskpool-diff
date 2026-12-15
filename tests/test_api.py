from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from maskpool_diff import (
    MaskPool,
    MaskPoolConfig,
    SeedMaskCache,
    format_bench_summary,
    make_seed_cache_key,
)


@pytest.fixture
def toy_env(monkeypatch):
    import sys

    layers = SimpleNamespace(
        grid_xy=lambda n, device: torch.cartesian_prod(torch.arange(n), torch.arange(n)).float(),
        merge=lambda h, n: h,
        split=lambda h, n: h,
        rope_tables=lambda xy, dim, theta: (xy, xy),
        timestep_embed=lambda t, dim: torch.zeros(1, 4),
    )
    monkeypatch.setitem(sys.modules, "rdflow.layers", layers)
    monkeypatch.setitem(sys.modules, "rdflow.model", SimpleNamespace(CHANNELS=4))

    def block(h, mod, attend):
        return attend(lambda x, xy, sin, mask: x, h)

    identity = lambda h, *args: h
    cfg = SimpleNamespace(
        attrs=False, bg_mode=False, self_cond=False, text_adapter=False,
        palette_tokens=False, n_registers=1, head_dim=4, rope_theta=10000, dc=4,
    )
    tokens = torch.zeros(1, 256, 4)
    orig = Mock(return_value=(torch.zeros(1, 64, 64, 4), tokens))
    model = SimpleNamespace(
        cfg=cfg, n0=64, n1=32, nc=16, null_text=torch.zeros(1, 4),
        registers=torch.zeros(1, 4), modality=torch.zeros(3, 4),
        t_mlp=identity, style=lambda _: 0, source=lambda _: 0,
        text_pool=torch.nn.Linear(4, 4), text_proj=torch.nn.Linear(4, 4),
        inp=lambda _: tokens, down0=identity, down1=identity, merge0=identity, merge1=identity,
        core_ada=lambda c: torch.zeros(c.shape[0], 24), core=[block] * 4,
        split1=identity, split0=identity, skip1=lambda x: x[..., :4], skip0=lambda x: x[..., :4],
        up1=identity, up0=identity, out_norm=identity, x_head=lambda x: x.repeat_interleave(16, 1),
        forward=orig,
    )
    sc = torch.full((1, 64, 64, 4), -1.0)
    sc[:, 16:32, 16:32, 3] = 1.0  # 4x4 patches -> 6x6 = 36 with dilation=1
    inputs = dict(
        x_t=torch.zeros_like(sc), t=None, style=None, source=None,
        text=torch.zeros(1, 1, 4), text_mask=torch.ones(1, 1, dtype=torch.bool), sc=sc,
    )
    return model, orig, inputs


@pytest.mark.parametrize("kwargs", [
    {"mode": "invalid"},
    {"steps": 0},
    {"warmup_steps": -1},
    {"tail_steps": -1},
    {"layer_start": -1},
    {"layer_end": -1},
    {"dilation": -1},
    {"min_savings": -0.1},
    {"min_savings": 1.0},
    {"predictor_thresh": 1.5},
    {"mode": "bw"},
    {"mode": "predict"},
    {"mode": "auto", "init_mask": torch.ones(16, 16)},
])
def test_config_validation_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        MaskPoolConfig(**kwargs)


def test_context_manager_runs_pooling_and_restores_forward(toy_env):
    model, orig, inputs = toy_env
    cfg = MaskPoolConfig(mode="auto", steps=6, warmup_steps=2, tail_steps=1, dilation=1, min_savings=0.15)
    with MaskPool(model, cfg) as pool:
        assert model.forward is not orig
        for _ in range(6):
            model.forward(**inputs)
    assert model.forward is orig
    assert orig.call_count == 3  # 2 warmup + 1 tail

    st = pool.stats
    assert st.used_pooling is True
    assert st.steps_run == 6
    assert st.sparse_steps == 3
    assert st.first_sparse_step == 3
    assert st.total_tokens == 256
    assert st.active_tokens == 37
    assert st.kept_tokens == 36
    assert st.dropped_tokens == 220
    assert st.token_savings == pytest.approx(1.0 - 37 / 256, abs=1e-4)
    assert st.fallback_reason is None
    assert st.elapsed_s >= 0.0


def test_context_manager_restores_forward_on_exception(toy_env):
    model, orig, inputs = toy_env
    cfg = MaskPoolConfig(mode="auto", steps=4, warmup_steps=0, tail_steps=0)
    with pytest.raises(RuntimeError, match="boom"):
        with MaskPool(model, cfg) as pool:
            model.forward(**inputs)
            raise RuntimeError("boom")
    assert model.forward is orig
    assert pool.stats.steps_run == 1


def test_min_savings_triggers_adaptive_dense_fallback(toy_env):
    model, orig, inputs = toy_env
    # Fill ~90% of the canvas (15x15 = 225 patches -> 226/256 active -> 11.7% savings < 15% threshold)
    inputs["sc"].fill_(-1.0)
    inputs["sc"][:, 0:60, 0:60, 3] = 1.0

    cfg = MaskPoolConfig(mode="auto", steps=4, warmup_steps=0, tail_steps=0, dilation=0, min_savings=0.15)
    with MaskPool(model, cfg) as pool:
        for _ in range(4):
            model.forward(**inputs)

    assert orig.call_count == 4
    st = pool.stats
    assert st.used_pooling is False
    assert st.active_tokens == 256
    assert st.first_sparse_step is None
    assert st.token_savings == 0.0
    assert st.fallback_reason == "low_savings"
    assert "dense fallback, 256/256 tokens, reason=low_savings" in format_bench_summary(pool._state, 1.0, 1.0)


def test_fallback_reasons_recorded_accurately(toy_env):
    model, orig, inputs = toy_env

    # 1. Disabled layers (beyond model.core length 4)
    with MaskPool(model, MaskPoolConfig(steps=2, warmup_steps=0, tail_steps=0, layer_start=4, layer_end=8)) as p_dis:
        model.forward(**inputs)
    assert p_dis.stats.fallback_reason == "disabled_layers"
    assert p_dis.stats.active_tokens == 256

    # 2. Missing self-conditioning in auto mode
    with MaskPool(model, MaskPoolConfig(steps=2, warmup_steps=0, tail_steps=0)) as p_sc:
        model.forward(**dict(inputs, sc=None))
    assert p_sc.stats.fallback_reason == "missing_self_cond"
    assert p_sc.stats.active_tokens == 256

    # 3. No sparse window (warmup + tail >= steps)
    with MaskPool(model, MaskPoolConfig(steps=4, warmup_steps=2, tail_steps=2)) as p_win:
        for _ in range(4):
            model.forward(**inputs)
    assert p_win.stats.fallback_reason == "no_sparse_window"
    assert p_win.stats.active_tokens == 256


def test_seed_mask_cache_lru_and_keys():
    k_strict_1 = make_seed_cache_key(42, 64, 64, "  red   knight ", strict_prompt=True)
    k_strict_2 = make_seed_cache_key(42, 64, 64, "red knight", strict_prompt=True)
    k_loose = make_seed_cache_key(42, 64, 64, "blue knight", strict_prompt=False)
    assert k_strict_1 == k_strict_2
    assert k_loose == (42, 64, 64)

    cache = SeedMaskCache(max_entries=2)
    m1 = torch.zeros(16, 16, dtype=torch.bool)
    m1[4:8, 4:8] = True
    cache.put("a", m1)
    cache.put("b", torch.ones(16, 16, dtype=torch.bool))

    # Mutating returned tensor does not corrupt cache; reading refreshes LRU order
    got_a = cache.get("a")
    assert got_a is not None
    got_a.fill_(False)
    assert int(cache.get("a").sum()) == 16

    # Adding "c" evicts least-recently-used ("b"), keeping "a"
    cache.put("c", m1)
    assert "a" in cache
    assert "c" in cache
    assert "b" not in cache


def test_maskpool_reuses_cached_mask_for_same_seed_and_skips_warmup(toy_env):
    model, orig, inputs = toy_env
    cache = SeedMaskCache()
    key = make_seed_cache_key(seed=42, width=64, height=64, prompt="pixel knight")

    # Run 1 (cache miss): 2 warmup dense + 3 sparse + 1 tail dense
    cfg1 = MaskPoolConfig(
        mode="auto", steps=6, warmup_steps=2, tail_steps=1, dilation=1,
        mask_cache=cache, cache_key=key,
    )
    with MaskPool(model, cfg1) as p1:
        for _ in range(6):
            model.forward(**inputs)
    assert p1.stats.mask_source == "auto"
    assert p1.stats.first_sparse_step == 3
    assert p1.stats.sparse_steps == 3
    assert key in cache

    # Run 2 (cache hit): skips warmup completely -> 5 sparse + 1 tail dense
    orig.reset_mock()
    cfg2 = MaskPoolConfig(
        mode="auto", steps=6, warmup_steps=2, tail_steps=1, dilation=1,
        mask_cache=cache, cache_key=key,
    )
    with MaskPool(model, cfg2) as p2:
        for _ in range(6):
            model.forward(**inputs)
    assert p2.stats.mask_source == "seed_cache"
    assert p2.stats.first_sparse_step == 1
    assert p2.stats.sparse_steps == 5
    assert orig.call_count == 1  # only the 1 tail dense step

    # Dense fallback must NOT poison the cache
    orig.reset_mock()
    inputs["sc"].fill_(1.0)  # full foreground -> full_mask fallback
    bad_key = make_seed_cache_key(seed=99, width=64, height=64, prompt="dense forest")
    cfg_bad = MaskPoolConfig(
        mode="auto", steps=4, warmup_steps=0, tail_steps=0, dilation=0,
        mask_cache=cache, cache_key=bad_key,
    )
    with MaskPool(model, cfg_bad) as p_bad:
        for _ in range(4):
            model.forward(**inputs)
    assert p_bad.stats.fallback_reason == "full_mask"
    assert bad_key not in cache


def test_make_auto_sparse_forward_preserves_positional_api_compatibility(toy_env):
    from maskpool_diff import MicroSilhouettePredictor, make_auto_sparse_forward

    model, orig, inputs = toy_env
    pred = MicroSilhouettePredictor(text_dim=4, hidden_dim=8)
    with torch.no_grad():
        pred.net[-1].weight.zero_()
        pred.net[-1].bias.fill_(-5.0)
        # Turn on a 6x6 center block (36 tokens) so predictor produces a valid sparse mask
        bias_2d = pred.net[-1].bias.view(16, 16)
        bias_2d[5:11, 5:11] = 5.0

    pos_state: dict = {}
    kw_state: dict = {}
    fwd_pos, returned_pos = make_auto_sparse_forward(
        model, orig, 4, 0, 0, 0, 4, -0.6, 0, True, None, pred, 0.5, 0.0, pos_state
    )
    fwd_kw, returned_kw = make_auto_sparse_forward(
        model, orig, steps=4, warmup_steps=0, tail_steps=0, layer_start=0, layer_end=4,
        alpha_thresh=-0.6, dilation=0, sparse_windows=True, init_mask=None,
        silhouette_predictor=pred, predictor_thresh=0.5, min_savings=0.0, state=kw_state,
    )
    assert returned_pos is pos_state
    assert returned_kw is kw_state

    fwd_pos(**inputs)
    fwd_kw(**inputs)
    assert pos_state["mask_source"] == "predicted_bw"
    assert kw_state["mask_source"] == "predicted_bw"
    assert torch.equal(pos_state["mask16"], kw_state["mask16"])
