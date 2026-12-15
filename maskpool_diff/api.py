"""Stable public Python API for MaskPool-Diff."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any, Literal

import torch

from experiments.rdflow_sparse_bench import active_token_count, make_auto_sparse_forward

MaskMode = Literal["auto", "bw", "predict"]


def make_seed_cache_key(
    seed: int,
    width: int = 64,
    height: int = 64,
    prompt: str | None = None,
    *,
    strict_prompt: bool = True,
    workflow_id: str | None = None,
    model_id: str | None = None,
    mask_source: str | None = None,
    bw_model: str | None = None,
    thresh: float | None = None,
    dilation: int | None = None,
) -> tuple[Any, ...]:
    """Build a hashable key for SeedMaskCache.

    With ``strict_prompt=True`` (default), includes normalized prompt text so only
    identical prompts reuse the cached mask. With ``strict_prompt=False``, omits the
    prompt for deliberate same-seed prompt editing (note: changing the subject, pose,
    or composition can move foreground outside the cached silhouette).

    Optional scope fields (``workflow_id``, ``model_id``, ``mask_source``,
    ``bw_model``, ``thresh``, ``dilation``) isolate entries across unrelated models,
    workflows, or mask-building settings.
    """
    base: list[Any] = [int(seed), int(width), int(height)]
    if strict_prompt and prompt is not None:
        base.append(" ".join(prompt.strip().split()))
    scope_fields = (
        ("workflow_id", workflow_id),
        ("model_id", model_id),
        ("mask_source", mask_source),
        ("bw_model", bw_model),
        ("thresh", round(float(thresh), 4) if thresh is not None else None),
        ("dilation", int(dilation) if dilation is not None else None),
    )
    if any(v is not None for _, v in scope_fields):
        base.extend(v for _, v in scope_fields)
    return tuple(base)


class SeedMaskCache:
    """In-memory LRU cache of 16x16 boolean silhouette masks keyed by seed/resolution."""

    def __init__(self, max_entries: int = 128) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self.max_entries = int(max_entries)
        self._store: OrderedDict[Hashable, torch.Tensor] = OrderedDict()

    def get(self, key: Hashable) -> torch.Tensor | None:
        mask = self._store.get(key)
        if mask is None:
            return None
        self._store.move_to_end(key)
        return mask.clone()

    def put(self, key: Hashable, mask16: torch.Tensor) -> None:
        val = mask16.detach().to(device="cpu", dtype=torch.bool).clone()
        self._store[key] = val
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._store


@dataclass
class MaskPoolConfig:
    """Validated configuration for MaskPool-Diff inference."""

    mode: MaskMode = "auto"
    steps: int = 16
    warmup_steps: int = 4
    tail_steps: int = 2
    layer_start: int = 0
    layer_end: int = 16
    alpha_thresh: float = -0.6
    dilation: int = 1
    sparse_windows: bool = True
    min_savings: float = 0.0
    init_mask: Any = None
    silhouette_predictor: Any = None
    predictor_thresh: float = 0.5
    mask_cache: SeedMaskCache | None = None
    cache_key: Hashable | None = None
    cache_dilation: int = 0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.mode not in ("auto", "bw", "predict"):
            raise ValueError(f"mode must be 'auto', 'bw', or 'predict', got {self.mode!r}")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.tail_steps < 0:
            raise ValueError(f"tail_steps must be >= 0, got {self.tail_steps}")
        if self.layer_start < 0 or self.layer_end < 0:
            raise ValueError(
                f"layer_start and layer_end must be >= 0, got [{self.layer_start}, {self.layer_end})"
            )
        if self.dilation < 0:
            raise ValueError(f"dilation must be >= 0, got {self.dilation}")
        if self.cache_dilation < 0:
            raise ValueError(f"cache_dilation must be >= 0, got {self.cache_dilation}")
        if not (0.0 <= self.min_savings < 1.0):
            raise ValueError(f"min_savings must be in [0.0, 1.0), got {self.min_savings}")
        if not (0.0 <= self.predictor_thresh <= 1.0):
            raise ValueError(f"predictor_thresh must be in [0.0, 1.0], got {self.predictor_thresh}")
        if self.mode == "bw" and self.init_mask is None:
            raise ValueError("mode='bw' requires init_mask")
        if self.mode == "predict" and self.silhouette_predictor is None:
            raise ValueError("mode='predict' requires silhouette_predictor")
        if self.mode == "auto" and (self.init_mask is not None or self.silhouette_predictor is not None):
            raise ValueError("mode='auto' does not accept init_mask or silhouette_predictor; use mode='bw' or mode='predict'")


@dataclass(frozen=True)
class MaskPoolStats:
    """Reproducible summary of a MaskPool context run."""

    steps_run: int
    sparse_steps: int
    total_tokens: int
    active_tokens: int
    kept_tokens: int
    dropped_tokens: int
    token_savings: float
    first_sparse_step: int | None
    mask_source: str
    fallback_reason: str | None
    elapsed_s: float

    @property
    def used_pooling(self) -> bool:
        return self.sparse_steps > 0


class MaskPool:
    """Context manager that attaches MaskPool-Diff to a model and always restores it on exit."""

    def __init__(self, model: Any, config: MaskPoolConfig | None = None) -> None:
        self.model = model
        self.config = config if config is not None else MaskPoolConfig()
        self.config.validate()
        self._orig_forward: Any = None
        self._state: dict[str, Any] = {}
        self._t0: float | None = None
        self._elapsed_s: float = 0.0
        self._active: bool = False

    def __enter__(self) -> "MaskPool":
        if self._active:
            raise RuntimeError("MaskPool context is already active")
        cfg = self.config
        self._orig_forward = self.model.forward

        use_cache = cfg.mask_cache is not None and cfg.cache_key is not None and cfg.mode != "bw"
        mask_lookup = (
            (lambda: cfg.mask_cache.get(cfg.cache_key))
            if use_cache and cfg.mask_cache is not None and cfg.cache_key is not None
            else None
        )
        on_mask_ready = (
            (lambda m: cfg.mask_cache.put(cfg.cache_key, m))
            if use_cache and cfg.mask_cache is not None and cfg.cache_key is not None
            else None
        )

        sparse_fn, state = make_auto_sparse_forward(
            self.model,
            self._orig_forward,
            steps=cfg.steps,
            warmup_steps=cfg.warmup_steps,
            tail_steps=cfg.tail_steps,
            layer_start=cfg.layer_start,
            layer_end=cfg.layer_end,
            alpha_thresh=cfg.alpha_thresh,
            dilation=cfg.dilation,
            sparse_windows=cfg.sparse_windows,
            init_mask=cfg.init_mask if cfg.mode == "bw" else None,
            silhouette_predictor=cfg.silhouette_predictor if cfg.mode == "predict" else None,
            predictor_thresh=cfg.predictor_thresh,
            min_savings=cfg.min_savings,
            init_mask_source="bw_mask",
            on_mask_ready=on_mask_ready,
            mask_lookup=mask_lookup,
            cache_dilation=cfg.cache_dilation,
        )
        self._state = state
        self.model.forward = sparse_fn
        self._t0 = time.perf_counter()
        self._elapsed_s = 0.0
        self._active = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> Literal[False]:
        try:
            if self._orig_forward is not None:
                self.model.forward = self._orig_forward
        finally:
            if self._t0 is not None:
                self._elapsed_s = time.perf_counter() - self._t0
            self._active = False
        return False

    @property
    def stats(self) -> MaskPoolStats:
        st = self._state
        total = int(st.get("total_tokens", 256))
        steps_run = int(st.get("step", 0))
        sparse_steps = int(st.get("sparse_steps", 0))
        first_step = st.get("first_sparse_step")
        active = active_token_count(st, total_tokens=total)
        keep_idx = st.get("keep_idx")
        drop_idx = st.get("drop_idx")
        if first_step is not None and keep_idx is not None and drop_idx is not None:
            kept = int(len(keep_idx))
            dropped = int(len(drop_idx))
        else:
            kept = total
            dropped = 0
        savings = round(1.0 - active / max(total, 1), 4) if first_step is not None else 0.0
        reason = st.get("fallback_reason")
        if first_step is None and reason is None and steps_run > 0:
            reason = "no_sparse_window"
        elapsed = (time.perf_counter() - self._t0) if (self._active and self._t0 is not None) else self._elapsed_s
        return MaskPoolStats(
            steps_run=steps_run,
            sparse_steps=sparse_steps,
            total_tokens=total,
            active_tokens=active,
            kept_tokens=kept,
            dropped_tokens=dropped,
            token_savings=savings,
            first_sparse_step=first_step,
            mask_source=str(st.get("mask_source", self.config.mode)),
            fallback_reason=reason,
            elapsed_s=elapsed,
        )
