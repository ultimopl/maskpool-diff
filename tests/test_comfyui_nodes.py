"""Offline unit tests for comfyui_maskpool custom nodes (no live ComfyUI server required)."""

from __future__ import annotations

import base64
import io
import json
import threading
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
)
from comfyui_maskpool.preview import discover_bw_models
from silhouette_net import train_predictor


def test_node_mappings_and_default_bw_model_is_none():
    assert set(NODE_CLASS_MAPPINGS.keys()) == {
        "MaskPoolPatch",
        "MaskPoolInspectMask",
        "MaskPoolPredictMask",
        "MaskPoolRemoteGenerate",
    }
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == set(NODE_CLASS_MAPPINGS.keys())

    for cls in (MaskPoolPatch, MaskPoolPredictMask, MaskPoolRemoteGenerate):
        spec = cls.INPUT_TYPES()["required"]["bw_model"]
        choices, opts = spec
        assert choices[0] == "none"
        assert opts["default"] == "none"


def test_discover_bw_models_lists_none_first_and_finds_checkpoints(tmp_path: Path):
    ckpt_a = tmp_path / "a_model.pt"
    ckpt_b = tmp_path / "b_model.pt"
    ckpt_a.write_bytes(b"placeholder")
    ckpt_b.write_bytes(b"placeholder")
    found = discover_bw_models(extra_dirs=[tmp_path])
    assert found[0] == "none"
    assert str(ckpt_a) in found
    assert str(ckpt_b) in found


def test_maskpool_patch_show_mask_toggle_and_manual_mask(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MASKPOOL_PREVIEW_DIR", str(tmp_path))

    class _DummyModel:
        def __init__(self):
            self.cfg = SimpleNamespace(
                attrs=False, bg_mode=False, self_cond=False, text_adapter=False,
                palette_tokens=False, n_registers=1, head_dim=4, rope_theta=10000, dc=4,
            )
            self.core = [lambda h, mod, attend: h]

        def forward(self, *args, **kwargs):
            return None

    manual = torch.zeros((1, 64, 64), dtype=torch.float32)
    manual[:, 16:48, 16:48] = 1.0

    node = MaskPoolPatch()
    # show_mask=False returns plain tuple (no UI preview payload)
    out_plain = node.apply(_DummyModel(), bw_model="none", show_mask=False, manual_mask=manual)
    assert isinstance(out_plain, tuple)
    patched, state, pre_img = out_plain
    assert state["bw_model"] == "none"
    assert state["mask16"] is not None
    assert pre_img.shape == (1, 256, 256, 3)

    # show_mask=True returns dict with UI preview images
    out_ui = node.apply(_DummyModel(), bw_model="none", show_mask=True, manual_mask=manual)
    assert isinstance(out_ui, dict)
    assert "ui" in out_ui and len(out_ui["ui"]["images"]) == 1
    assert (tmp_path / out_ui["ui"]["images"][0]["filename"]).is_file()


def test_maskpool_predict_mask_none_and_trained_ckpt(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MASKPOOL_PREVIEW_DIR", str(tmp_path))
    cond = [[torch.tensor([[[1.0, -1.0, 0.5, 0.25]]]), {}]]

    node = MaskPoolPredictMask()
    # bw_model='none' -> full dense mask without loading any weights
    res_none = node.predict(cond, bw_model="none", width=128, height=128, show_mask=False)
    assert isinstance(res_none, tuple)
    m_none, prev_none, stats_none = res_none
    assert m_none.shape == (1, 128, 128)
    assert float(m_none.min()) == 1.0
    assert "bw_model=none" in stats_none

    # Train tiny predictor and verify provenance + sparse mask output
    torch.manual_seed(0)
    emb = torch.tensor([[1.0, -1.0, 0.5, 0.25]])
    target = torch.zeros(1, 16, 16)
    target[0, 4:8, 4:8] = 1.0
    pred = train_predictor(emb, target, hidden_dim=32, epochs=120, lr=1e-2)
    ckpt = tmp_path / "sil_test.pt"
    pred.save(ckpt, metadata={"rights": ["apache-2.0"]})

    res_ckpt = node.predict(cond, bw_model=str(ckpt), thresh=0.5, dilation=0, width=128, height=128, show_mask=True)
    assert isinstance(res_ckpt, dict)
    m_pred, prev_pred, stats_pred = res_ckpt["result"]
    assert m_pred.shape == (1, 128, 128)
    assert 0.0 < float(m_pred.mean()) < 0.5
    assert "sil_test.pt" in stats_pred
    assert "apache-2.0" in stats_pred


def test_maskpool_inspect_mask_modes_and_dense_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MASKPOOL_PREVIEW_DIR", str(tmp_path))
    img = torch.ones((1, 128, 128, 3), dtype=torch.float32) * 0.5

    node = MaskPoolInspectMask()
    # Sparse auto state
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

    # Dense fallback state -> all-ones mask and fallback reason in stats
    state_fb = {
        "total_tokens": 256,
        "mask_source": "auto",
        "first_sparse_step": None,
        "fallback_reason": "low_savings",
        "bw_model": "none",
    }
    prev_fb, used_fb, stats_fb = node.inspect(state_fb, img, show_mask=False)
    assert float(used_fb.min()) == 1.0
    assert "fallback=low_savings" in stats_fb


def test_remote_generate_url_validation():
    assert _validate_server_url("local", "") == "http://127.0.0.1:1234"
    assert _validate_server_url("bc250", "") == "http://bc250:1234"
    assert _validate_server_url("colab_custom", "https://demo.trycloudflare.com/") == "https://demo.trycloudflare.com"
    with pytest.raises(ValueError, match="server_url is required"):
        _validate_server_url("colab_custom", "")
    with pytest.raises(ValueError, match="Invalid server_url"):
        _validate_server_url("colab_custom", "file:///etc/passwd")


def test_remote_generate_mock_sd_server_roundtrip(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MASKPOOL_PREVIEW_DIR", str(tmp_path))

    # Create a 64x64 solid-white sprite with a centered red square
    sprite = Image.new("RGB", (64, 64), (255, 255, 255))
    for y in range(16, 48):
        for x in range(16, 48):
            sprite.putpixel((x, y), (220, 40, 40))
    buf = io.BytesIO()
    sprite.save(buf, format="PNG")
    sprite_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    received: dict[str, object] = {}

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            received["path"] = self.path
            received["auth"] = self.headers.get("Authorization")
            received["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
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
        out = node.generate(
            server_preset="colab_custom",
            server_url=f"http://127.0.0.1:{port}",
            backend_api="sd_server_txt2img",
            prompt="pixel art red square",
            width=64,
            height=64,
            steps=4,
            cfg_scale=1.0,
            seed=42,
            bw_model="none",
            show_mask=True,
            preview_mode="side_by_side",
            api_key="super-secret-token",
        )
        assert isinstance(out, dict)
        img_t, used_mask, preview_t, stats = out["result"]
        assert received["path"] == "/sdapi/v1/txt2img"
        assert received["auth"] == "Bearer super-secret-token"
        assert img_t.shape == (1, 64, 64, 3)
        assert used_mask.shape == (1, 64, 64)
        assert abs(float(used_mask.mean()) - 0.25) < 0.02
        assert "colab_custom" in stats
        assert "bw_model=none" in stats
        # Never leak api_key into stats
        assert "super-secret-token" not in stats
    finally:
        server.shutdown()
        server.server_close()
