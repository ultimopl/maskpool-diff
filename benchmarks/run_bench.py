#!/usr/bin/env python3
"""
Reproducible paired benchmark harness for MaskPool-Diff.

Runs paired Dense vs MaskPool generations with identical seeds/settings,
records hardware/backend/token/fallback metadata, and computes automated
foreground quality metrics (SSIM, Alpha IoU, fg RGB MAE, bg artifact px,
and dense-fallback overhead).

Examples:
    # PyTorch RD-Flow-64 (CPU or CUDA)
    python benchmarks/run_bench.py --backend pytorch-rdflow --rdflow-dir ~/rd-flow-64 --device cpu --out-dir out/bench_cpu

    # Vulkan/CUDA C++ sd-cli RD-Flow-64
    python benchmarks/run_bench.py --backend sd-cpp-rdflow --sd-cli ~/src/sd-cpp-rdflow/build/bin/sd-cli --out-dir out/bench_vk
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import resource
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_CASES: list[dict[str, Any]] = [
    {
        "slug": "golden_sword",
        "category": "compact_object",
        "prompt": "pixel art game asset, ornate golden fantasy longsword with glowing blue gem, vertical, dark crisp outlines, transparent background",
        "seed": 42,
    },
    {
        "slug": "crimson_knight",
        "category": "character",
        "prompt": "pixel art game character, female knight in crimson and gold armor, idle pose, dark crisp outlines, transparent background",
        "seed": 42,
    },
    {
        "slug": "dragon_paladin",
        "category": "wide_silhouette",
        "prompt": "pixel art game character, massive dragon paladin with huge spread wings and giant greatsword, dark crisp outlines, transparent background",
        "seed": 88,
    },
]


def _ssim_2d(x: np.ndarray, y: np.ndarray, data_range: float = 255.0) -> float:
    """Compute SSIM between two 2D float arrays (luminance or channel)."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    mu_x = x.mean()
    mu_y = y.mean()
    var_x = ((x - mu_x) ** 2).mean()
    var_y = ((y - mu_y) ** 2).mean()
    cov_xy = ((x - mu_x) * (y - mu_y)).mean()
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    return float(num / max(den, 1e-12))


def compute_pair_metrics(img_dense: Image.Image, img_pooled: Image.Image) -> dict[str, Any]:
    """Compute foreground SSIM, Alpha IoU, fg RGB MAE, and bg artifact pixels."""
    has_alpha = "A" in img_dense.getbands() and "A" in img_pooled.getbands()
    a = np.asarray(img_dense.convert("RGBA"), dtype=np.float32)
    b = np.asarray(img_pooled.convert("RGBA"), dtype=np.float32)
    exact_match = bool(np.array_equal(a, b))

    lum_a = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    lum_b = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]

    alpha_a = a[..., 3]
    alpha_b = b[..., 3]
    uses_transparency = has_alpha and (bool((alpha_a < 250).any()) or bool((alpha_b < 250).any()))

    blank_output = False
    if uses_transparency:
        fg_a = alpha_a > 127
        fg_b = alpha_b > 127
        union = fg_a | fg_b
        inter = fg_a & fg_b
        bg_artifact_px = int((~fg_a & fg_b).sum())
        if not union.any():
            blank_output = True
            alpha_iou: float | None = None
            fg_rgb_mae = 0.0
            fg_ssim = 1.0 if exact_match else round(_ssim_2d(lum_a, lum_b), 4)
        else:
            alpha_iou = round(float(inter.sum() / int(union.sum())), 4)
            if fg_a.any():
                fg_rgb_mae = round(float(np.abs(a[fg_a, :3] - b[fg_a, :3]).mean()), 2)
            else:
                fg_rgb_mae = round(float(np.abs(a[union, :3] - b[union, :3]).mean()), 2)
            ys, xs = np.where(union)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            fg_ssim = round(_ssim_2d(lum_a[y0:y1, x0:x1], lum_b[y0:y1, x0:x1]), 4)
    else:
        alpha_iou = None
        bg_artifact_px = 0
        fg_rgb_mae = round(float(np.abs(a[..., :3] - b[..., :3]).mean()), 2)
        fg_ssim = round(_ssim_2d(lum_a, lum_b), 4)

    return {
        "fg_ssim": fg_ssim,
        "alpha_iou": alpha_iou,
        "fg_rgb_mae": fg_rgb_mae,
        "bg_artifact_px": bg_artifact_px,
        "blank_output": blank_output,
        "exact_match": exact_match,
    }


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate median speedup, quality metrics, and dense-fallback overhead."""
    pooled = [r for r in records if r.get("used_pooling")]
    fallbacks = [r for r in records if not r.get("used_pooling")]

    summary: dict[str, Any] = {
        "total_cases": len(records),
        "pooled_cases": len(pooled),
        "fallback_cases": len(fallbacks),
    }
    if pooled:
        summary["median_speedup_pooled"] = round(statistics.median(r["speedup"] for r in pooled), 3)
        summary["median_fg_ssim"] = round(statistics.median(r["metrics"]["fg_ssim"] for r in pooled), 4)
        summary["mean_fg_rgb_mae"] = round(statistics.mean(r["metrics"]["fg_rgb_mae"] for r in pooled), 2)
        ious = [r["metrics"]["alpha_iou"] for r in pooled if r["metrics"]["alpha_iou"] is not None]
        if ious:
            summary["median_alpha_iou"] = round(statistics.median(ious), 4)
    if fallbacks:
        overheads = [(r["pooled_s"] / max(r["dense_s"], 1e-9) - 1.0) * 100.0 for r in fallbacks]
        summary["median_fallback_overhead_pct"] = round(statistics.median(overheads), 2)
        summary["fallback_all_exact"] = all(r["metrics"]["exact_match"] for r in fallbacks)
    return summary


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _run_pytorch_rdflow(args: argparse.Namespace, cases: list[dict[str, Any]], out_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import torch
    from maskpool_diff import MaskPool, MaskPoolConfig

    sys.path.insert(0, os.path.expanduser(args.rdflow_dir))
    from rdflow.pipeline import Pipeline

    device = args.device
    prec = "fp32"
    if device == "cuda" and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        prec = "bf16" if major >= 8 else "fp32"
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        text_dev = "cuda" if vram_gb >= 20 else "cpu"
        hw = f"{torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM, {prec})"
    else:
        device = "cpu"
        text_dev = "cpu"
        hw = f"CPU ({platform.processor() or platform.machine()})"

    pipe = Pipeline.load(text_device=text_dev, model_device=device, precision=prec)

    # Warmup once before timing
    pipe.read(cases[0]["prompt"])
    _ = pipe(cases[0]["prompt"], n=1, seed=cases[0]["seed"], transparent=True, steps=2)

    records: list[dict[str, Any]] = []
    # Include an explicit dense-fallback verification case alongside the prompt suite
    all_runs = list(cases) + [
        {
            "slug": f"{cases[0]['slug']}_fallback_oor",
            "category": "deliberate_fallback",
            "prompt": cases[0]["prompt"],
            "seed": cases[0]["seed"],
            "layer_start": 16,
            "layer_end": 17,
            "sparse_windows": False,
        }
    ]

    for case in all_runs:
        prompt = case["prompt"]
        seed = int(case["seed"])
        pipe.read(prompt)

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        img_d = pipe(prompt, n=1, seed=seed, transparent=True, steps=args.steps)[0]
        if device == "cuda":
            torch.cuda.synchronize()
        t_dense = time.perf_counter() - t0

        cfg = MaskPoolConfig(
            mode="auto",
            steps=args.steps,
            warmup_steps=args.warmup,
            tail_steps=args.tail,
            layer_start=int(case.get("layer_start", args.layer_start)),
            layer_end=int(case.get("layer_end", args.layer_end)),
            dilation=args.dilation,
            sparse_windows=bool(case.get("sparse_windows", not args.no_sparse_windows)),
            min_savings=args.min_savings,
        )
        if device == "cuda":
            torch.cuda.synchronize()
        with MaskPool(pipe.model, cfg) as pool:
            img_s = pipe(prompt, n=1, seed=seed, transparent=True, steps=args.steps)[0]
            if device == "cuda":
                torch.cuda.synchronize()
        st = pool.stats
        t_pooled = st.elapsed_s

        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
            if device == "cuda"
            else 0.0
        )

        img_d.save(out_dir / f"{case['slug']}_seed{seed}_dense.png")
        img_s.save(out_dir / f"{case['slug']}_seed{seed}_pooled.png")
        metrics = compute_pair_metrics(img_d, img_s)

        rec = {
            "slug": case["slug"],
            "category": case.get("category", "general"),
            "prompt": prompt,
            "seed": seed,
            "dense_s": round(t_dense, 3),
            "pooled_s": round(t_pooled, 3),
            "speedup": round(t_dense / max(t_pooled, 1e-6), 3),
            "used_pooling": st.used_pooling,
            "active_tokens": st.active_tokens,
            "total_tokens": st.total_tokens,
            "token_savings": st.token_savings,
            "first_sparse_step": st.first_sparse_step,
            "fallback_reason": st.fallback_reason,
            "peak_rss_mb": _peak_rss_mb(),
            "peak_vram_mb": peak_vram_mb,
            "metrics": metrics,
        }
        records.append(rec)
        tag = f"{st.active_tokens}/{st.total_tokens} from step {st.first_sparse_step}" if st.used_pooling else f"fallback={st.fallback_reason}"
        print(
            f"[{case['slug']:22s}] {t_dense:5.2f}s -> {t_pooled:5.2f}s ({rec['speedup']:.2f}x) | "
            f"{tag:26s} | SSIM={metrics['fg_ssim']:.4f} IoU={metrics['alpha_iou']} MAE={metrics['fg_rgb_mae']:.2f}",
            flush=True,
        )

    env_meta = {
        "backend": f"pytorch-rdflow ({device})",
        "hardware": hw,
        "torch": torch.__version__,
    }
    return env_meta, records


def _parse_sd_cli_step_speed(
    log: str,
    warmup: int = 4,
    tail: int = 2,
    steps: int = 16,
) -> tuple[float | None, int | None, int | None, int | None]:
    """Parse average sparse-window it/s, active tokens, total tokens, and first sparse step."""
    m_tok = re.search(r"step\s+(\d+):\s+active core tokens (\d+)\s*\+\s*1\s*/\s*(\d+)", log)
    first_step = int(m_tok.group(1)) if m_tok else None
    active = (int(m_tok.group(2)) + 1) if m_tok else None
    total = int(m_tok.group(3)) if m_tok else None
    rates = [float(x) for x in re.findall(r"(\d+\.\d+)it/s", log)]
    lo = max(0, warmup)
    hi = max(lo, steps - max(0, tail))
    if len(rates) >= hi and hi > lo:
        return statistics.mean(rates[lo:hi]), active, total, first_step
    if rates:
        return statistics.mean(rates), active, total, first_step
    return None, active, total, first_step


def _build_sd_cpp_rdflow_env(base_env: dict[str, str], enabled: bool, args: argparse.Namespace) -> dict[str, str]:
    env = dict(base_env)
    for k in (
        "RD_FLOW_MASKPOOL",
        "RD_FLOW_MASKPOOL_WARMUP",
        "RD_FLOW_MASKPOOL_TAIL",
        "RD_FLOW_MASKPOOL_DIL",
        "RD_FLOW_MASKPOOL_THRESH",
    ):
        env.pop(k, None)
    if enabled:
        env["RD_FLOW_MASKPOOL"] = "1"
        env["RD_FLOW_MASKPOOL_WARMUP"] = str(args.warmup)
        env["RD_FLOW_MASKPOOL_TAIL"] = str(args.tail)
        env["RD_FLOW_MASKPOOL_DIL"] = str(args.dilation)
    else:
        env["RD_FLOW_MASKPOOL"] = "0"
    return env


def _run_sd_cpp_rdflow(args: argparse.Namespace, cases: list[dict[str, Any]], out_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sd_cli = os.path.expanduser(args.sd_cli)
    model_dir = os.path.expanduser(args.model_dir)
    records: list[dict[str, Any]] = []

    dense_env = _build_sd_cpp_rdflow_env(os.environ, enabled=False, args=args)
    pooled_env = _build_sd_cpp_rdflow_env(os.environ, enabled=True, args=args)

    for case in cases:
        seed = int(case["seed"])
        dense_png = out_dir / f"{case['slug']}_seed{seed}_dense.png"
        pooled_png = out_dir / f"{case['slug']}_seed{seed}_pooled.png"
        base_cmd = [
            sd_cli,
            "--diffusion-model", f"{model_dir}/rd-flow-64-f16.gguf",
            "--llm", f"{model_dir}/qwen3-4b-q4_k_m.gguf",
            "-p", case["prompt"],
            "-s", str(seed),
            "--steps", str(args.steps),
            "-W", "64", "-H", "64",
            "--transparent",
        ]

        t0 = time.perf_counter()
        p_d = subprocess.run(base_cmd + ["-o", str(dense_png)], capture_output=True, text=True, check=True, env=dense_env)
        t_dense = time.perf_counter() - t0
        dense_its, _, _, _ = _parse_sd_cli_step_speed(p_d.stdout + p_d.stderr, args.warmup, args.tail, args.steps)

        t0 = time.perf_counter()
        p_s = subprocess.run(base_cmd + ["-o", str(pooled_png)], capture_output=True, text=True, check=True, env=pooled_env)
        t_pooled = time.perf_counter() - t0
        mp_its, active_tok, total_tok, first_step = _parse_sd_cli_step_speed(p_s.stdout + p_s.stderr, args.warmup, args.tail, args.steps)

        total_tokens = total_tok or 256
        used_pooling = active_tok is not None
        img_d = Image.open(dense_png)
        img_s = Image.open(pooled_png)
        metrics = compute_pair_metrics(img_d, img_s)
        step_speedup = round(mp_its / dense_its, 3) if (dense_its and mp_its) else round(t_dense / max(t_pooled, 1e-6), 3)

        rec = {
            "slug": case["slug"],
            "category": case.get("category", "general"),
            "prompt": case["prompt"],
            "seed": seed,
            "dense_s": round(t_dense, 3),
            "pooled_s": round(t_pooled, 3),
            "dense_its": round(dense_its, 2) if dense_its else None,
            "pooled_its": round(mp_its, 2) if mp_its else None,
            "speedup": step_speedup,
            "used_pooling": used_pooling,
            "active_tokens": active_tok if used_pooling else total_tokens,
            "total_tokens": total_tokens,
            "token_savings": round(1.0 - active_tok / total_tokens, 4) if used_pooling else 0.0,
            "first_sparse_step": first_step if used_pooling else None,
            "fallback_reason": None if used_pooling else "no_maskpool_log",
            "metrics": metrics,
        }
        records.append(rec)
        print(
            f"[{case['slug']:22s}] {dense_its} -> {mp_its} it/s ({step_speedup:.2f}x) | "
            f"{rec['active_tokens']}/{total_tokens} | SSIM={metrics['fg_ssim']:.4f} IoU={metrics['alpha_iou']} MAE={metrics['fg_rgb_mae']:.2f}",
            flush=True,
        )

    return {"backend": "sd-cpp-rdflow", "sd_cli": sd_cli}, records


def main() -> None:
    ap = argparse.ArgumentParser(description="MaskPool-Diff reproducible paired benchmark harness")
    ap.add_argument("--backend", choices=["pytorch-rdflow", "sd-cpp-rdflow"], default="pytorch-rdflow")
    ap.add_argument("--rdflow-dir", default="~/rd-flow-64")
    ap.add_argument("--sd-cli", default="~/src/sd-cpp-rdflow/build/bin/sd-cli")
    ap.add_argument("--model-dir", default="~/rd-flow-64/models")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--prompts", default="", help="Optional path to JSON list of {slug, prompt, seed, category}")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--tail", type=int, default=2)
    ap.add_argument("--layer-start", type=int, default=0)
    ap.add_argument("--layer-end", type=int, default=16)
    ap.add_argument("--dilation", type=int, default=1)
    ap.add_argument("--min-savings", type=float, default=0.15)
    ap.add_argument("--no-sparse-windows", action="store_true")
    ap.add_argument("--out-dir", default="out/bench_run")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = json.loads(Path(args.prompts).read_text()) if args.prompts else DEFAULT_CASES

    if args.backend == "pytorch-rdflow":
        env_meta, records = _run_pytorch_rdflow(args, cases, out_dir)
    else:
        env_meta, records = _run_sd_cpp_rdflow(args, cases, out_dir)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "environment": env_meta,
        "config": {
            "steps": args.steps,
            "warmup": args.warmup,
            "tail": args.tail,
            "layer_start": args.layer_start,
            "layer_end": args.layer_end,
            "dilation": args.dilation,
            "min_savings": args.min_savings,
            "sparse_windows": not args.no_sparse_windows,
        },
        "summary": summarize_results(records),
        "records": records,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print("\nSummary:", json.dumps(report["summary"], indent=2))
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()
