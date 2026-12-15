"""Offline unit & regression tests for comfyui_maskpool custom nodes."""

from __future__ import annotations

import base64
import io
import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from comfyui_maskpool import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from comfyui_maskpool.nodes import (
    MaskPoolInspectMask,
    MaskPoolPatch,
    MaskPoolPredictMask,
    MaskPoolRemoteGenerate,
    _validate_server_url,
    clear_seed_mask_cache,
)
from comfyui_maskpool.preview import discover_bw_models
from silhouette_net import train_predictor


def _install_stub_rdflow(monkeypatch):
    """Install lightweight stub rdflow modules matching tests/test_sparse.py."""
    rdflow_pkg = types.ModuleType("rdflow")
    layers_mod = types.ModuleType("rdflow.layers")
    model_mod = types.ModuleType("rdflow.model")
    model_mod.CHANNELS = 4  # type: ignore[attr-defined]
    layers_mod.grid_xy = lambda sz, dev: torch.cartesian_prod(torch.arange(sz), torch.arange(sz)).float().to(dev)  # type: ignore[attr-defined]
    layers_mod.merge = lambda x, n: x[:, :256]  # type: ignore[attr-defined]
    layers_mod.split = lambda x, n: x  # type: ignore[attr-defined]
    layers_mod.rope_tables = lambda xy, dim, theta: (torch.ones(xy.shape[0], dim // 2), torch.zeros(xy.shape[0], dim // 2))  # type: ignore[attr-defined]
    layers_mod.timestep_embed = lambda t, dim: torch.zeros(t.shape[0], 4)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rdflow", rdflow_pkg)
    monkeypatch.setitem(sys.modules, "rdflow.layers", layers_mod)
    monkeypatch.setitem(sys.modules, "rdflow.model", model_mod)


def _make_stub_rdflow_model():
    """Minimal RD-Flow-compatible model that records dense vs sparse calls."""
    seen_lens: list[int] = []
    dense_calls = [0]

    def core_block(h, mod, attend):
        def attention(x, xy, sin, mask):
            seen_lens.append(int(x.size(1)))
            return x
        return attend(attention, h)

    identity = lambda h, *args: h
    cfg = SimpleNamespace(
        attrs=False, bg_mode=False, self_cond=False, text_adapter=False,
        palette_tokens=False, n_registers=1, head_dim=4, rope_theta=10000, dc=4,
    )

    class _StubRDFlow:
        def __init__(self):
            self.cfg = cfg
            self.n0 = 64
            self.n1 = 32
            self.nc = 16
            self.null_text = torch.zeros(1, 4)
            self.registers = torch.zeros(1, 4)
            self.modality = torch.zeros(3, 4)
            self.t_mlp = identity
            self.style = lambda _: 0
            self.source = lambda _: 0
            self.text_pool = torch.nn.Linear(4, 4)
            self.text_proj = torch.nn.Linear(4, 4)
            self.inp = lambda x: torch.zeros(x.shape[0], 256, 4)
            self.down0 = identity
            self.down1 = identity
            self.merge0 = identity
            self.merge1 = identity
            self.core_ada = lambda _: torch.zeros(1, 24)
            self.core = [core_block]
            self.split1 = identity
            self.split0 = identity
            self.skip1 = lambda x: x[..., :4]
            self.skip0 = lambda x: x[..., :4]
            self.up1 = identity
            self.up0 = identity
            self.out_norm = identity
            self.x_head = lambda x: x.repeat_interleave(16, 1)

        def forward(self, x_t, t, style, source, text, text_mask, pal=None, attrs=None, sc=None, bg=None):
            dense_calls[0] += 1
            return torch.full_like(x_t, 7.0), torch.zeros(x_t.shape[0], 256, 4)

    return _StubRDFlow(), seen_lens, dense_calls


def _sample_inputs(t_val: float, fg_box: tuple[int, int, int, int] = (16, 32, 16, 32)):
    sc = torch.full((1, 64, 64, 4), -1.0)
    y0, y1, x0, x1 = fg_box
    sc[:, y0:y1, x0:x1, 3] = 1.0
    return dict(
        x_t=torch.zeros(1, 64, 64, 4),
        t=torch.tensor([t_val]),
        style=torch.zeros(1, dtype=torch.long),
        source=torch.zeros(1, dtype=torch.long),
        text=torch.ones(1, 1, 4),
        text_mask=torch.ones(1, 1, dtype=torch.bool),
        sc=sc,
    )


def test_node_mappings_and_default_bw_model_is_none():
    assert set(NODE_CLASS_MAPPINGS.keys()) == {
        "MaskPoolPatch",
        "MaskPoolInspectMask",
        "MaskPoolPredictMask",
        "MaskPoolRemoteGenerate",
    }
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == set(NODE_CLASS_MAPPINGS.keys())

    for cls in (MaskPoolPatch, MaskPoolPredictMask):
        choices, opts = cls.INPUT_TYPES()["required"]["bw_model"]
        assert choices[0] == "none"
        assert opts["default"] == "none"

    # Remote node must NOT expose unused bw_model or manual_mask controls
    remote_req = MaskPoolRemoteGenerate.INPUT_TYPES()["required"]
    remote_opt = MaskPoolRemoteGenerate.INPUT_TYPES()["optional"]
    assert "bw_model" not in remote_req and "bw_model" not in remote_opt
    assert "manual_mask" not in remote_req and "manual_mask" not in remote_opt
    assert remote_req["server_url"][1]["default"] == ""


def test_discover_bw_models_lists_none_first_and_finds_checkpoints(tmp_path: Path):
    ckpt_a = tmp_path / "a_model.pt"
    ckpt_b = tmp_path / "b_model.pt"
    ckpt_a.write_bytes(b"placeholder")
    ckpt_b.write_bytes(b"placeholder")
    found = discover_bw_models(extra_dirs=[tmp_path])
    assert found[0] == "none"
    assert str(ckpt_a) in found
    assert str(ckpt_b) in found


def test_maskpool_patch_isolates_shared_model_branches_and_rejects_unsupported(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MASKPOOL_PREVIEW_DIR", str(tmp_path))
    _install_stub_rdflow(monkeypatch)

    inner, seen_lens, dense_calls = _make_stub_rdflow_model()
    orig_forward_fn = inner.forward

    class _SharedWrapper:
        def __init__(self, m):
            self.model = m

        def clone(self):
            # ComfyUI ModelPatcher.clone() shares the underlying `self.model`
            return _SharedWrapper(self.model)

    branch_unpatched = _SharedWrapper(inner)
    manual = torch.zeros((1, 64, 64), dtype=torch.float32)
    manual[:, 16:32, 16:32] = 1.0

    node = MaskPoolPatch()
    branch_patched, state, _ = node.apply(
        branch_unpatched, bw_model="none", steps=4, warmup_steps=4, tail_steps=1,
        dilation=1, show_mask=False, manual_mask=manual,
    )

    # Underlying shared model's forward() MUST remain completely untouched
    assert branch_unpatched.model is inner
    assert branch_unpatched.model.forward == orig_forward_fn

    # Order 1: run patched branch, then unpatched branch
    inp = _sample_inputs(0.1)
    branch_patched.model.forward(**inp)
    assert len(seen_lens) == 1  # ran sparse
    assert dense_calls[0] == 0

    out_dense, _ = branch_unpatched.model.forward(**inp)
    assert dense_calls[0] == 1
    assert float(out_dense.mean()) == 7.0

    # Order 2: run unpatched branch, then patched branch
    branch_unpatched.model.forward(**inp)
    assert dense_calls[0] == 2
    branch_patched.model.forward(**_sample_inputs(0.3))
    assert len(seen_lens) == 2

    # Unsupported model type reports explicit fallback without mutating
    class _UnsupportedModel:
        def forward(self, x):
            return x

    unsupported = _UnsupportedModel()
    _, st_unsup, _ = node.apply(unsupported, bw_model="none", show_mask=False)
    assert st_unsup["fallback_reason"] == "unsupported_model_type"


def test_consecutive_runs_reset_state_and_support_multistage_evals(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MASKPOOL_PREVIEW_DIR", str(tmp_path))
    _install_stub_rdflow(monkeypatch)

    inner, seen_lens, _ = _make_stub_rdflow_model()
    node = MaskPoolPatch()
    patched, state, _ = node.apply(
        inner, bw_model="none", steps=4, warmup_steps=1, tail_steps=1,
        dilation=0, thresh=0.0, min_savings=0.1, show_mask=False,
    )

    # Run 1 (seed A): 4 steps with foreground in top-left [16:32, 16:32] (4x4 = 16 tokens)
    for tv in (0.05, 0.35, 0.65, 0.95):
        patched.forward(**_sample_inputs(tv, fg_box=(16, 32, 16, 32)))
    assert state["step"] == 4
    assert state["first_sparse_step"] == 2
    mask_run1 = state["mask16"].clone()

    # Run 2 (seed B) on SAME cached patched node: foreground in bottom-right [32:56, 32:56] (6x6 = 36 tokens)
    for tv in (0.05, 0.35, 0.65, 0.95):
        patched.forward(**_sample_inputs(tv, fg_box=(32, 56, 32, 56)))
    assert state["step"] == 4  # reset cleanly, NOT 8!
    assert state["first_sparse_step"] == 2
    mask_run2 = state["mask16"].clone()
    assert not torch.equal(mask_run1, mask_run2)

    # Compare Run 2 against a fresh patch instance
    inner_fresh, _, _ = _make_stub_rdflow_model()
    patched_fresh, state_fresh, _ = node.apply(
        inner_fresh, bw_model="none", steps=4, warmup_steps=1, tail_steps=1,
        dilation=0, thresh=0.0, min_savings=0.1, show_mask=False,
    )
    for tv in (0.05, 0.35, 0.65, 0.95):
        patched_fresh.forward(**_sample_inputs(tv, fg_box=(32, 56, 32, 56)))
    assert torch.equal(mask_run2, state_fresh["mask16"])

    # Inspector reads Run 2's completed mask
    inspector = MaskPoolInspectMask()
    _, used_mask, stats = inspector.inspect(state, torch.zeros((1, 64, 64, 3)), show_mask=False)
    assert abs(float(used_mask.mean()) - (36.0 / 256.0)) < 1e-4
    assert "fallback=none" in stats

    # Multistage sampler: 2 evals per step at identical non-zero t
    for tv in (0.05, 0.05, 0.35, 0.35, 0.65, 0.65, 0.95, 0.95):
        patched.forward(**_sample_inputs(tv, fg_box=(16, 32, 16, 32)))
    assert state["step"] == 4
    assert state["evals"] == 8
    assert state["sparse_steps"] == 4  # steps 2 and 3, 2 evals each


def test_predict_to_patch_applies_dilation_once(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MASKPOOL_PREVIEW_DIR", str(tmp_path))
    torch.manual_seed(0)
    emb = torch.tensor([[1.0, -1.0, 0.5, 0.25]])
    target = torch.zeros(1, 16, 16)
    target[0, 6:10, 6:10] = 1.0  # centered 4x4 block
    pred = train_predictor(emb, target, hidden_dim=32, epochs=150, lr=1e-2)
    ckpt = tmp_path / "sil_4x4.pt"
    pred.save(ckpt, metadata={"rights": ["apache-2.0"]})

    cond = [[emb.unsqueeze(1), {}]]
    pred_node = MaskPoolPredictMask()
    pred_mask, _, stats_pred = pred_node.predict(
        cond, bw_model=str(ckpt), thresh=0.5, dilation=1, width=64, height=64, show_mask=False
    )
    assert "sil_4x4.pt" in stats_pred
    assert "apache-2.0" in stats_pred

    # Wiring pred_mask -> MaskPoolPatch with default dilate_manual_mask=False keeps 6x6 (36 cells), NOT 8x8 (64)
    patch_node = MaskPoolPatch()
    inner, _, _ = _make_stub_rdflow_model()
    _, st_once, _ = patch_node.apply(
        inner, bw_model="none", dilation=1, manual_mask=pred_mask, show_mask=False
    )
    assert int(st_once["mask16"].sum().item()) == 36  # 6x6 = single dilation pass

    # Explicit dilate_manual_mask=True expands once more to 8x8 (64 cells)
    _, st_twice, _ = patch_node.apply(
        inner, bw_model="none", dilation=1, manual_mask=pred_mask, dilate_manual_mask=True, show_mask=False
    )
    assert int(st_twice["mask16"].sum().item()) == 64  # 8x8 = two passes


def test_maskpool_inspect_mask_modes_and_dense_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MASKPOOL_PREVIEW_DIR", str(tmp_path))
    img = torch.ones((1, 128, 128, 3), dtype=torch.float32) * 0.5

    node = MaskPoolInspectMask()
    m16 = torch.zeros((16, 16), dtype=torch.bool)
    m16[4:12, 4:12] = True
    state_sparse = {
        "total_tokens": 256,
        "mask_source": "auto",
        "first_sparse_step": 5,
        "mask16": m16,
        "keep_idx": list(range(64)),
        "drop_idx": list(range(192)),
        "fallback_reason": None,
        "bw_model": "none",
    }
    for mode in ("bw_mask", "overlay", "side_by_side"):
        out = node.inspect(state_sparse, img, show_mask=False, preview_mode=mode, show_grid=True)
        assert isinstance(out, tuple)
        prev, used_mask, stats = out
        assert used_mask.shape == (1, 128, 128)
        assert abs(float(used_mask.mean()) - 0.25) < 1e-4
        assert "source=auto" in stats and "fallback=none" in stats
        if mode == "side_by_side":
            assert prev.shape[2] > prev.shape[1]

    state_fb = {
        "total_tokens": 256,
        "mask_source": "auto",
        "first_sparse_step": None,
        "fallback_reason": "low_savings",
        "bw_model": "none",
    }
    _, used_fb, stats_fb = node.inspect(state_fb, img, show_mask=False)
    assert float(used_fb.min()) == 1.0
    assert "fallback=low_savings" in stats_fb


def test_remote_generate_url_validation():
    # Preset 'local' MUST resolve to loopback even if a stale server_url is present
    assert _validate_server_url("local", "") == "http://127.0.0.1:1234"
    assert _validate_server_url("local", "http://bc250:1234") == "http://127.0.0.1:1234"
    assert _validate_server_url("bc250", "") == "http://bc250:1234"
    assert _validate_server_url("bc250", "https://other.example") == "http://bc250:1234"
    assert _validate_server_url("colab_custom", "https://demo.trycloudflare.com/") == "https://demo.trycloudflare.com"
    with pytest.raises(ValueError, match="server_url is required"):
        _validate_server_url("colab_custom", "")
    with pytest.raises(ValueError, match="Invalid server_url"):
        _validate_server_url("colab_custom", "file:///etc/passwd")


def test_remote_generate_dense_server_claims_no_measured_savings_and_supports_both_apis(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MASKPOOL_PREVIEW_DIR", str(tmp_path))

    sprite = Image.new("RGB", (64, 64), (255, 255, 255))
    for y in range(16, 48):
        for x in range(16, 48):
            sprite.putpixel((x, y), (220, 40, 40))
    buf = io.BytesIO()
    sprite.save(buf, format="PNG")
    sprite_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    received: list[dict[str, object]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append({
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "body": body,
            })
            if self.path == "/v1/images/generations":
                resp = json.dumps({"data": [{"b64_json": sprite_b64}]}).encode("utf-8")
            else:
                resp = json.dumps({"images": [sprite_b64]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        node = MaskPoolRemoteGenerate()

        # 1. sdapi/v1/txt2img against a dense server (no maskpool telemetry returned)
        out_sdapi = node.generate(
            server_preset="colab_custom",
            server_url=f"http://127.0.0.1:{port}",
            backend_api="sd_server_txt2img",
            prompt="pixel art red square",
            width=64,
            height=64,
            steps=6,
            cfg_scale=2.5,
            seed=77,
            show_mask=True,
            preview_mode="side_by_side",
            api_key="super-secret-token",
        )
        assert isinstance(out_sdapi, dict)
        img_t, preview_mask, _, stats = out_sdapi["result"]
        assert received[0]["path"] == "/sdapi/v1/txt2img"
        assert received[0]["auth"] == "Bearer super-secret-token"
        assert received[0]["body"]["steps"] == 6
        assert received[0]["body"]["cfg_scale"] == 2.5
        assert received[0]["body"]["seed"] == 77
        assert img_t.shape == (1, 64, 64, 3)
        assert abs(float(preview_mask.mean()) - 0.25) < 0.02
        # Must NOT claim measured savings or first_sparse_step when server returns no telemetry
        assert "server_telemetry=unavailable" in stats
        assert "first_sparse_step=" not in stats
        assert "super-secret-token" not in stats

        # 2. OpenAI /v1/images/generations with pinned sd-server@7e14e72 nested sd_cpp_extra_args
        out_oai = node.generate(
            server_preset="colab_custom",
            server_url=f"http://127.0.0.1:{port}",
            backend_api="sd_server_openai",
            prompt="pixel art red square",
            width=64,
            height=64,
            steps=6,
            cfg_scale=2.5,
            seed=77,
            show_mask=False,
        )
        assert isinstance(out_oai, tuple)
        assert received[1]["path"] == "/v1/images/generations"
        oai_prompt = str(received[1]["body"]["prompt"])
        assert "<sd_cpp_extra_args>" in oai_prompt
        extra_str = oai_prompt.split("<sd_cpp_extra_args>")[1].split("</sd_cpp_extra_args>")[0]
        extra_json = json.loads(extra_str)
        assert extra_json == {
            "seed": 77,
            "sample_params": {
                "sample_steps": 6,
                "guidance": {"txt_cfg": 2.5},
            },
        }
    finally:
        server.shutdown()
        server.server_close()


def test_comfyui_patch_reuses_same_seed_mask_and_skips_warmup(monkeypatch):
    clear_seed_mask_cache()
    _install_stub_rdflow(monkeypatch)
    try:
        model, _, _ = _make_stub_rdflow_model()
        ts = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]

        patch = MaskPoolPatch()

        # Run 1 (seed=42, cache miss): warmup=2 -> first sparse step is 3
        patched_1, state_1, _ = patch.apply(
            model=model, bw_model="none", steps=6, warmup_steps=2, tail_steps=1,
            dilation=1, show_mask=False, reuse_seed_mask=True, seed=42,
        )
        assert state_1["cache_hit"] is False
        for t_val in ts:
            patched_1(**_sample_inputs(t_val, fg_box=(20, 44, 20, 44)))
        assert state_1["mask_source"] == "auto"
        assert state_1["first_sparse_step"] == 3
        assert state_1["sparse_steps"] == 3

        # Run 2 (seed=42, cache hit): skips warmup -> first sparse step is 1
        patched_2, state_2, _ = patch.apply(
            model=model, bw_model="none", steps=6, warmup_steps=2, tail_steps=1,
            dilation=1, show_mask=False, reuse_seed_mask=True, seed=42,
        )
        assert state_2["cache_hit"] is True
        for t_val in ts:
            patched_2(**_sample_inputs(t_val, fg_box=(20, 44, 20, 44)))
        assert state_2["mask_source"] == "seed_cache"
        assert state_2["first_sparse_step"] == 1
        assert state_2["sparse_steps"] == 5

        # Run 3 (different seed=99): misses cache -> normal warmup
        patched_3, state_3, _ = patch.apply(
            model=model, bw_model="none", steps=6, warmup_steps=2, tail_steps=1,
            dilation=1, show_mask=False, reuse_seed_mask=True, seed=99,
        )
        assert state_3["cache_hit"] is False
        for t_val in ts:
            patched_3(**_sample_inputs(t_val, fg_box=(20, 44, 20, 44)))
        assert state_3["mask_source"] == "auto"
        assert state_3["first_sparse_step"] == 3
    finally:
        clear_seed_mask_cache()


def test_repeated_zero_timesteps_counted_as_single_warmup_step(monkeypatch):
    _install_stub_rdflow(monkeypatch)
    model, _, dense_calls = _make_stub_rdflow_model()
    patch = MaskPoolPatch()
    patched, state, _ = patch.apply(
        model=model, bw_model="none", steps=4, warmup_steps=1, tail_steps=0,
        dilation=0, show_mask=False,
    )
    seq = [0.0, 0.0, 0.25, 0.25, 0.50, 0.50, 0.75, 0.75]
    for t_val in seq:
        patched(**_sample_inputs(t_val, fg_box=(16, 32, 16, 32)))
    assert dense_calls[0] == 2  # both t=0.0 evals stayed dense
    assert state["step"] == 4
    assert state["evals"] == 8
    assert state["first_sparse_step"] == 2
    assert state["mask16"] is not None
    assert int(state["mask16"].sum()) == 16


def test_consecutive_one_step_generations_isolated_via_begin_generation(monkeypatch):
    _install_stub_rdflow(monkeypatch)
    model, _, _ = _make_stub_rdflow_model()
    patch = MaskPoolPatch()
    patched, state, _ = patch.apply(
        model=model, bw_model="none", steps=1, warmup_steps=0, tail_steps=0,
        dilation=0, show_mask=False,
    )

    # Run 1: 16 foreground tokens at t=0.5 (preserved after completion for inspection)
    patched(**_sample_inputs(0.5, fg_box=(16, 32, 16, 32)))
    assert state["evals"] == 1
    assert int(state["mask16"].sum()) == 16

    # Run 2: explicit generation start -> fresh 36-token mask matching a fresh runner
    patched.begin_generation()
    patched(**_sample_inputs(0.5, fg_box=(16, 40, 16, 40)))
    assert state["evals"] == 1
    mask_run2 = state["mask16"].clone()
    assert int(mask_run2.sum()) == 36

    fresh_model, _, _ = _make_stub_rdflow_model()
    fresh_patched, fresh_state, _ = patch.apply(
        model=fresh_model, bw_model="none", steps=1, warmup_steps=0, tail_steps=0,
        dilation=0, show_mask=False,
    )
    fresh_patched(**_sample_inputs(0.5, fg_box=(16, 40, 16, 40)))
    assert torch.equal(mask_run2, fresh_state["mask16"])

    # Two CFG evals at t=0.5 within a single generation share one mask
    patched.begin_generation()
    patched(**_sample_inputs(0.5, fg_box=(16, 32, 16, 32)))
    patched(**_sample_inputs(0.5, fg_box=(16, 40, 16, 40)))
    assert state["step"] == 1
    assert state["evals"] == 2
    assert int(state["mask16"].sum()) == 16


def test_reused_patched_model_hits_seed_cache_on_second_run_and_resets_on_seed_change(monkeypatch):
    clear_seed_mask_cache()
    _install_stub_rdflow(monkeypatch)
    try:
        model, _, _ = _make_stub_rdflow_model()
        ts = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]
        patch = MaskPoolPatch()

        patched, state, _ = patch.apply(
            model=model, bw_model="none", steps=6, warmup_steps=2, tail_steps=1,
            dilation=1, show_mask=False, reuse_seed_mask=True, seed=42, workflow_id="wf_a",
        )

        # Run 1 on single patched model: miss -> warmup=2 -> first sparse step 3
        for t_val in ts:
            patched(**_sample_inputs(t_val, fg_box=(20, 44, 20, 44)))
        assert state["cache_hit"] is False
        assert state["mask_source"] == "auto"
        assert state["first_sparse_step"] == 3

        # Run 2 on the SAME patched model (no re-apply): hit -> first sparse step 1
        for t_val in ts:
            patched(**_sample_inputs(t_val, fg_box=(20, 44, 20, 44)))
        assert state["cache_hit"] is True
        assert state["mask_source"] == "seed_cache"
        assert state["first_sparse_step"] == 1
        assert state["sparse_steps"] == 5

        # Changing seed restores warmup
        patched.begin_generation(seed=99)
        for t_val in ts:
            patched(**_sample_inputs(t_val, fg_box=(20, 44, 20, 44)))
        assert state["cache_hit"] is False
        assert state["first_sparse_step"] == 3

        # Clearing cache restores warmup for seed 42
        clear_seed_mask_cache()
        patched.begin_generation(seed=42)
        for t_val in ts:
            patched(**_sample_inputs(t_val, fg_box=(20, 44, 20, 44)))
        assert state["cache_hit"] is False
        assert state["first_sparse_step"] == 3
    finally:
        clear_seed_mask_cache()


def test_seed_cache_isolates_models_workflows_and_settings(monkeypatch):
    clear_seed_mask_cache()
    _install_stub_rdflow(monkeypatch)
    try:
        model_a, _, _ = _make_stub_rdflow_model()
        model_b, _, _ = _make_stub_rdflow_model()
        ts = [0.0, 0.25, 0.50, 0.75]
        patch = MaskPoolPatch()

        # Populate cache for model_a, wf_1, thresh=0.5, dilation=1
        p_a, st_a, _ = patch.apply(
            model=model_a, bw_model="none", steps=4, warmup_steps=1, tail_steps=0,
            dilation=1, thresh=0.5, show_mask=False, reuse_seed_mask=True, seed=42, workflow_id="wf_1",
        )
        for t_val in ts:
            p_a(**_sample_inputs(t_val, fg_box=(20, 44, 20, 44)))
        assert st_a["first_sparse_step"] == 2

        # Different model -> miss
        _, st_b, _ = patch.apply(
            model=model_b, bw_model="none", steps=4, warmup_steps=1, tail_steps=0,
            dilation=1, thresh=0.5, show_mask=False, reuse_seed_mask=True, seed=42, workflow_id="wf_1",
        )
        assert st_b["cache_hit"] is False

        # Different workflow -> miss
        _, st_wf, _ = patch.apply(
            model=model_a, bw_model="none", steps=4, warmup_steps=1, tail_steps=0,
            dilation=1, thresh=0.5, show_mask=False, reuse_seed_mask=True, seed=42, workflow_id="wf_2",
        )
        assert st_wf["cache_hit"] is False

        # Different dilation -> miss
        _, st_dil, _ = patch.apply(
            model=model_a, bw_model="none", steps=4, warmup_steps=1, tail_steps=0,
            dilation=2, thresh=0.5, show_mask=False, reuse_seed_mask=True, seed=42, workflow_id="wf_1",
        )
        assert st_dil["cache_hit"] is False

        # Identical model/workflow/settings (intentional prompt edit on same seed) -> hit
        _, st_hit, _ = patch.apply(
            model=model_a, bw_model="none", steps=4, warmup_steps=1, tail_steps=0,
            dilation=1, thresh=0.5, show_mask=False, reuse_seed_mask=True, seed=42, workflow_id="wf_1",
        )
        assert st_hit["cache_hit"] is True
    finally:
        clear_seed_mask_cache()


def test_remote_telemetry_distinguishes_missing_null_zero_and_positive():
    sprite = Image.new("RGB", (32, 32), (255, 255, 255))
    buf = io.BytesIO()
    sprite.save(buf, format="PNG")
    sprite_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    cases = [
        ({}, "server_telemetry=unavailable"),
        ({"maskpool": {"active_tokens": 120, "total_tokens": 256, "first_sparse_step": 3}}, "savings=unavailable"),
        ({"maskpool": {"active_tokens": 120, "total_tokens": 256, "first_sparse_step": 3, "savings_pct": None}}, "savings=unavailable"),
        ({"maskpool": {"active_tokens": 256, "total_tokens": 256, "first_sparse_step": None, "savings_pct": 0.0}}, "savings=0.0%"),
        ({"maskpool": {"active_tokens": 100, "total_tokens": 256, "first_sparse_step": 2, "savings_pct": 60.5}}, "savings=60.5%"),
    ]
    idx = [0]

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            extra = cases[idx[0]][0]
            idx[0] += 1
            payload = {"images": [sprite_b64], **extra}
            resp = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        node = MaskPoolRemoteGenerate()
        for _, expected_substr in cases:
            _, _, _, stats = node.generate(
                server_preset="colab_custom",
                server_url=f"http://127.0.0.1:{port}",
                backend_api="sd_server_txt2img",
                prompt="test",
                width=32,
                height=32,
                steps=4,
                cfg_scale=1.0,
                seed=1,
                show_mask=False,
            )
            assert expected_substr in stats
    finally:
        server.shutdown()
        server.server_close()
