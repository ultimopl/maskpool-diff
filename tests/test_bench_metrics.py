from types import SimpleNamespace
import subprocess

import numpy as np
import pytest
from PIL import Image

from benchmarks.run_bench import _run_sd_cpp_rdflow, compute_pair_metrics, summarize_results


def test_compute_pair_metrics_identical_rgba():
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    arr[16:48, 20:44] = [200, 150, 50, 255]
    img = Image.fromarray(arr, mode="RGBA")
    m = compute_pair_metrics(img, img)
    assert m == {
        "fg_ssim": 1.0,
        "alpha_iou": 1.0,
        "fg_rgb_mae": 0.0,
        "bg_artifact_px": 0,
        "blank_output": False,
        "exact_match": True,
    }


def test_compute_pair_metrics_empty_transparent_masks():
    blank = Image.fromarray(np.zeros((64, 64, 4), dtype=np.uint8), mode="RGBA")
    m = compute_pair_metrics(blank, blank)
    assert m["blank_output"] is True
    assert m["alpha_iou"] is None
    assert m["fg_ssim"] == 1.0
    assert m["exact_match"] is True

    # Excluded from median_alpha_iou aggregate when alpha_iou is None
    s = summarize_results([
        {"used_pooling": True, "dense_s": 10.0, "pooled_s": 8.0, "speedup": 1.25, "metrics": m},
    ])
    assert "median_alpha_iou" not in s


def test_compute_pair_metrics_detects_bg_artifacts_and_shift():
    a = np.zeros((64, 64, 4), dtype=np.uint8)
    a[16:32, 16:32] = [200, 100, 50, 255]
    b = a.copy()
    b[0:2, 0:2] = [255, 255, 255, 255]  # 4 background artifact pixels
    b[16:32, 16:32, 0] = 180  # slight RGB shift

    m = compute_pair_metrics(Image.fromarray(a, "RGBA"), Image.fromarray(b, "RGBA"))
    assert m["exact_match"] is False
    assert m["bg_artifact_px"] == 4
    assert 0.9 < m["alpha_iou"] < 1.0
    assert m["fg_rgb_mae"] > 0.0
    assert m["fg_ssim"] < 1.0


def test_compute_pair_metrics_opaque_rgb_sets_alpha_iou_none():
    a = np.full((32, 32, 3), 120, dtype=np.uint8)
    b = a.copy()
    b[0:4, 0:4] = 130
    m = compute_pair_metrics(Image.fromarray(a, "RGB"), Image.fromarray(b, "RGB"))
    assert m["alpha_iou"] is None
    assert m["bg_artifact_px"] == 0
    assert m["fg_ssim"] > 0.9


def test_summarize_results_separates_pooled_and_fallback():
    records = [
        {
            "used_pooling": True,
            "dense_s": 20.0,
            "pooled_s": 10.0,
            "speedup": 2.0,
            "metrics": {"fg_ssim": 0.97, "alpha_iou": 0.96, "fg_rgb_mae": 8.0, "exact_match": False},
        },
        {
            "used_pooling": True,
            "dense_s": 20.0,
            "pooled_s": 16.0,
            "speedup": 1.25,
            "metrics": {"fg_ssim": 0.95, "alpha_iou": 0.94, "fg_rgb_mae": 12.0, "exact_match": False},
        },
        {
            "used_pooling": False,
            "dense_s": 20.0,
            "pooled_s": 20.2,
            "speedup": 0.99,
            "metrics": {"fg_ssim": 1.0, "alpha_iou": 1.0, "fg_rgb_mae": 0.0, "exact_match": True},
        },
    ]
    s = summarize_results(records)
    assert s["total_cases"] == 3
    assert s["pooled_cases"] == 2
    assert s["fallback_cases"] == 1
    assert s["median_speedup_pooled"] == 1.625
    assert s["median_fg_ssim"] == 0.96
    assert s["median_alpha_iou"] == 0.95
    assert s["mean_fg_rgb_mae"] == 10.0
    assert s["median_fallback_overhead_pct"] == 1.0
    assert s["fallback_all_exact"] is True


@pytest.mark.parametrize("inherited_mp", [None, "1"])
def test_sd_cpp_rdflow_env_isolation_and_schedule(monkeypatch, tmp_path, inherited_mp):
    if inherited_mp is None:
        monkeypatch.delenv("RD_FLOW_MASKPOOL", raising=False)
    else:
        monkeypatch.setenv("RD_FLOW_MASKPOOL", inherited_mp)
    monkeypatch.setenv("RD_FLOW_MASKPOOL_WARMUP", "99")

    seen_envs = []

    def fake_run(cmd, capture_output=True, text=True, check=True, env=None):
        seen_envs.append(dict(env or {}))
        out_path = cmd[cmd.index("-o") + 1]
        arr = np.zeros((64, 64, 4), dtype=np.uint8)
        arr[16:32, 16:32] = [200, 150, 50, 255]
        Image.fromarray(arr, mode="RGBA").save(out_path)
        if (env or {}).get("RD_FLOW_MASKPOOL") == "1":
            stderr = "[MaskPool-Diff] step 3: active core tokens 75 + 1 / 256\n" + " 10.00it/s\n" * 16
        else:
            stderr = " 8.00it/s\n" * 16
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=stderr)

    monkeypatch.setattr(subprocess, "run", fake_run)
    args = SimpleNamespace(
        sd_cli="/fake/sd-cli",
        model_dir="/fake/models",
        steps=16,
        warmup=2,
        tail=3,
        dilation=0,
    )
    cases = [{"slug": "sword", "prompt": "sword", "seed": 42, "category": "compact"}]
    _, records = _run_sd_cpp_rdflow(args, cases, tmp_path)

    assert len(seen_envs) == 2
    assert seen_envs[0]["RD_FLOW_MASKPOOL"] == "0"
    assert "RD_FLOW_MASKPOOL_WARMUP" not in seen_envs[0]
    assert seen_envs[1]["RD_FLOW_MASKPOOL"] == "1"
    assert seen_envs[1]["RD_FLOW_MASKPOOL_WARMUP"] == "2"
    assert seen_envs[1]["RD_FLOW_MASKPOOL_TAIL"] == "3"
    assert seen_envs[1]["RD_FLOW_MASKPOOL_DIL"] == "0"

    rec = records[0]
    assert rec["used_pooling"] is True
    assert rec["active_tokens"] == 76
    assert rec["first_sparse_step"] == 3
    assert rec["speedup"] == 1.25
    assert rec["fallback_reason"] is None


def test_sd_cpp_rdflow_missing_log_reports_no_maskpool_log(monkeypatch, tmp_path):
    def fake_run(cmd, capture_output=True, text=True, check=True, env=None):
        out_path = cmd[cmd.index("-o") + 1]
        arr = np.zeros((64, 64, 4), dtype=np.uint8)
        arr[16:32, 16:32] = [200, 150, 50, 255]
        Image.fromarray(arr, mode="RGBA").save(out_path)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=" 8.00it/s\n" * 16)

    monkeypatch.setattr(subprocess, "run", fake_run)
    args = SimpleNamespace(
        sd_cli="/fake/sd-cli",
        model_dir="/fake/models",
        steps=16,
        warmup=4,
        tail=2,
        dilation=1,
    )
    _, records = _run_sd_cpp_rdflow(args, [{"slug": "x", "prompt": "x", "seed": 1}], tmp_path)
    rec = records[0]
    assert rec["used_pooling"] is False
    assert rec["active_tokens"] == 256
    assert rec["first_sparse_step"] is None
    assert rec["fallback_reason"] == "no_maskpool_log"


def test_sd_cpp_rdflow_single_dropped_token_reports_pooling_with_zero_savings(monkeypatch, tmp_path):
    def fake_run(cmd, capture_output=True, text=True, check=True, env=None):
        out_path = cmd[cmd.index("-o") + 1]
        arr = np.zeros((64, 64, 4), dtype=np.uint8)
        arr[16:32, 16:32] = [200, 150, 50, 255]
        Image.fromarray(arr, mode="RGBA").save(out_path)
        if (env or {}).get("RD_FLOW_MASKPOOL") == "1":
            stderr = "[MaskPool-Diff] step 5: active core tokens 255 + 1 / 256\n" + " 8.00it/s\n" * 16
        else:
            stderr = " 8.00it/s\n" * 16
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=stderr)

    monkeypatch.setattr(subprocess, "run", fake_run)
    args = SimpleNamespace(
        sd_cli="/fake/sd-cli",
        model_dir="/fake/models",
        steps=16,
        warmup=4,
        tail=2,
        dilation=1,
    )
    _, records = _run_sd_cpp_rdflow(args, [{"slug": "edge", "prompt": "edge", "seed": 1}], tmp_path)
    rec = records[0]
    assert rec["used_pooling"] is True
    assert rec["active_tokens"] == 256
    assert rec["token_savings"] == 0.0
    assert rec["first_sparse_step"] == 5
    assert rec["fallback_reason"] is None
