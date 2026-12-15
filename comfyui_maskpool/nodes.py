"""ComfyUI custom nodes for interactive MaskPool-Diff workflows.

Includes:
  - MaskPoolPatch: apply MaskPool-Diff to a local RD-Flow model without mutating shared branches
  - MaskPoolInspectMask: inspect/output the exact mask used or generated after sampling
  - MaskPoolPredictMask: <1 ms Stage-1 B/W silhouette predictor for pre-sampling edits
  - MaskPoolRemoteGenerate: call a local, BC-250 LAN, or Google Colab sd-server endpoint
"""

from __future__ import annotations

import base64
import copy
import io
import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from maskpool_diff import (
    MaskPoolConfig,
    SeedMaskCache,
    make_auto_sparse_forward,
    make_seed_cache_key,
)
from silhouette_net import MicroSilhouettePredictor, load_bw_mask16

from .preview import (
    discover_bw_models,
    extract_bw_mask_from_rgb,
    format_stats,
    mask16_to_comfy_mask,
    pil_to_comfy_image,
    render_mask_preview,
    save_temp_ui_preview,
)

SERVER_PRESETS: dict[str, str] = {
    "local": "http://127.0.0.1:1234",
    "bc250": "http://bc250:1234",
    "colab_custom": "",
}

_SEED_MASK_CACHE = SeedMaskCache(max_entries=128)


def clear_seed_mask_cache() -> None:
    """Clear the module-level ComfyUI seed mask cache."""
    _SEED_MASK_CACHE.clear()


class _MaskPoolModelProxy:
    """Branch-local model proxy that overrides forward() without mutating the shared model."""

    def __init__(self, wrapped: Any, sparse_forward: Any, state: dict[str, Any] | None = None):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_sparse_forward", sparse_forward)
        object.__setattr__(self, "_maskpool_state", state)

    def begin_generation(self, seed: int | None = None) -> None:
        st = object.__getattribute__(self, "_maskpool_state")
        if isinstance(st, dict):
            if seed is not None and callable(st.get("set_seed")):
                st["set_seed"](seed)
            if callable(st.get("begin_generation")):
                st["begin_generation"]()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return object.__getattribute__(self, "_sparse_forward")(*args, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_wrapped"), name)


def _is_rdflow_compatible(target: Any) -> bool:
    """Check whether a model object matches the RD-Flow-64 Hourglass-DiT interface."""
    return all(
        hasattr(target, attr)
        for attr in ("forward", "core", "cfg", "down0", "down1", "up1", "up0", "inp", "x_head")
    )


def _extract_pooled_text_from_conditioning(conditioning: Any) -> torch.Tensor | None:
    """Best-effort extraction of [B, D] pooled text embedding from ComfyUI CONDITIONING."""
    if conditioning is None:
        return None
    if isinstance(conditioning, torch.Tensor):
        t = conditioning.detach().float()
        if t.ndim == 3:
            return t.mean(dim=1)
        if t.ndim == 2:
            return t
        if t.ndim == 1:
            return t.unsqueeze(0)
        return None
    if isinstance(conditioning, (list, tuple)) and len(conditioning) > 0:
        first = conditioning[0]
        if isinstance(first, (list, tuple)) and len(first) > 0 and isinstance(first[0], torch.Tensor):
            t = first[0].detach().float()
            if t.ndim == 3:
                return t.mean(dim=1)
            if t.ndim == 2:
                return t
        if isinstance(first, torch.Tensor):
            t = first.detach().float()
            return t.mean(dim=1) if t.ndim == 3 else t
    return None


def _load_predictor_with_meta(bw_model: str) -> tuple[MicroSilhouettePredictor | None, dict[str, Any]]:
    if not bw_model or bw_model == "none":
        return None, {}
    pred = MicroSilhouettePredictor.load(bw_model, map_location="cpu")
    return pred, dict(pred.metadata or {})


def _validate_server_url(server_preset: str, server_url: str) -> str:
    """Resolve and validate the target server URL.

    Preset 'local' and 'bc250' always resolve to their fixed endpoints so switching
    presets never accidentally routes requests or credentials to a stale custom URL.
    'colab_custom' requires an explicit http:// or https:// server_url.
    """
    if server_preset not in SERVER_PRESETS:
        raise ValueError(f"Unknown server_preset '{server_preset}'; expected one of {sorted(SERVER_PRESETS)}")

    if server_preset == "colab_custom":
        url = (server_url or "").strip()
        if not url:
            raise ValueError(
                "server_url is required when server_preset='colab_custom' (e.g. your Colab tunnel https://... URL)"
            )
    else:
        url = SERVER_PRESETS[server_preset]

    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid server_url '{url}': expected http:// or https:// URL with host")
    return url.rstrip("/")


class MaskPoolPatch:
    """Apply MaskPool-Diff to a loaded RD-Flow model with optional B/W model or manual mask."""

    CATEGORY = "MaskPool-Diff"
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL", "MASKPOOL_STATE", "IMAGE")
    RETURN_NAMES = ("model", "maskpool_state", "pre_mask_preview")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        bw_choices = discover_bw_models()
        return {
            "required": {
                "model": ("MODEL",),
                "bw_model": (bw_choices, {"default": "none"}),
                "steps": ("INT", {"default": 16, "min": 1, "max": 200}),
                "warmup_steps": ("INT", {"default": 4, "min": 0, "max": 64}),
                "tail_steps": ("INT", {"default": 2, "min": 0, "max": 32}),
                "layer_start": ("INT", {"default": 0, "min": 0, "max": 60}),
                "layer_end": ("INT", {"default": 16, "min": 1, "max": 60}),
                "dilation": ("INT", {"default": 1, "min": 0, "max": 4}),
                "thresh": ("FLOAT", {"default": 0.50, "min": 0.05, "max": 0.95, "step": 0.05}),
                "min_savings": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 0.90, "step": 0.05}),
                "show_mask": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "manual_mask": ("MASK",),
                "dilate_manual_mask": ("BOOLEAN", {"default": False}),
                "conditioning": ("CONDITIONING",),
                "reuse_seed_mask": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 0xFFFFFFFFFFFFFFFF}),
                "cache_extra_dilation": ("INT", {"default": 0, "min": 0, "max": 2}),
                "workflow_id": ("STRING", {"default": "default"}),
            },
        }

    def apply(
        self,
        model: Any,
        bw_model: str = "none",
        steps: int = 16,
        warmup_steps: int = 4,
        tail_steps: int = 2,
        layer_start: int = 0,
        layer_end: int = 16,
        dilation: int = 1,
        thresh: float = 0.50,
        min_savings: float = 0.15,
        show_mask: bool = False,
        manual_mask: torch.Tensor | None = None,
        dilate_manual_mask: bool = False,
        conditioning: Any = None,
        reuse_seed_mask: bool = False,
        seed: int = -1,
        cache_extra_dilation: int = 0,
        workflow_id: str = "default",
    ) -> dict[str, Any] | tuple[Any, dict[str, Any], torch.Tensor]:
        predictor: MicroSilhouettePredictor | None = None
        pred_meta: dict[str, Any] = {}
        pre_mask16: torch.Tensor | None = None
        init_mask = None
        init_mask_source = "bw_mask"
        on_mask_ready = None
        mask_lookup = None
        cache_hit = False

        # Isolate the patched branch without mutating the shared underlying model's forward().
        is_wrapper = hasattr(model, "model")
        orig_target = getattr(model, "model", model)
        patched_model = model.clone() if hasattr(model, "clone") else copy.copy(model)
        target = getattr(patched_model, "model", patched_model)

        # Avoid double-dilating masks that arrive from MaskPoolPredictMask or MaskEditor
        # unless the user explicitly enables dilate_manual_mask.
        eff_dilation = dilation if (manual_mask is None or dilate_manual_mask) else 0
        seed_holder = [int(seed)]
        model_id = f"{type(orig_target).__qualname__}:{id(orig_target)}"
        res_dim = int(getattr(orig_target, "n0", 64))

        def _current_cache_key() -> tuple[Any, ...] | None:
            cur_seed = seed_holder[0]
            if not reuse_seed_mask or cur_seed < 0:
                return None
            src_kind = "predicted_bw" if (bw_model and bw_model != "none") else "auto"
            return make_seed_cache_key(
                cur_seed,
                width=res_dim,
                height=res_dim,
                strict_prompt=False,
                workflow_id=workflow_id or "default",
                model_id=model_id,
                mask_source=src_kind,
                bw_model=bw_model or "none",
                thresh=thresh,
                dilation=eff_dilation,
            )

        if manual_mask is not None:
            init_mask = manual_mask
            pre_mask16 = load_bw_mask16(manual_mask, thresh=0.5, dilation=eff_dilation)
        else:
            if reuse_seed_mask:
                def _lookup() -> torch.Tensor | None:
                    k = _current_cache_key()
                    return _SEED_MASK_CACHE.get(k) if k is not None else None

                def _store(mask16: torch.Tensor) -> None:
                    k = _current_cache_key()
                    if k is not None:
                        _SEED_MASK_CACHE.put(k, mask16)

                mask_lookup = _lookup
                on_mask_ready = _store
                cached_preview = _lookup()
                if cached_preview is not None:
                    pre_mask16 = load_bw_mask16(
                        cached_preview, thresh=0.5, dilation=max(0, int(cache_extra_dilation))
                    )
                    cache_hit = True

            if bw_model and bw_model != "none":
                predictor, pred_meta = _load_predictor_with_meta(bw_model)
                if pre_mask16 is None:
                    pooled = _extract_pooled_text_from_conditioning(conditioning)
                    if pooled is not None and predictor is not None and pooled.shape[-1] == predictor.text_dim:
                        pre_mask16 = predictor.predict_mask16(pooled, thresh=thresh, dilation=eff_dilation)

        mode = "bw" if init_mask is not None else ("predict" if predictor is not None else "auto")
        cfg = MaskPoolConfig(
            mode=mode,
            steps=steps,
            warmup_steps=warmup_steps,
            tail_steps=tail_steps,
            alpha_thresh=thresh,
            dilation=eff_dilation,
            layer_start=layer_start,
            layer_end=layer_end,
            init_mask=init_mask,
            silhouette_predictor=predictor,
            predictor_thresh=thresh,
            min_savings=min_savings,
        )

        if _is_rdflow_compatible(target):
            try:
                sparse_fwd, state = make_auto_sparse_forward(
                    target,
                    target.forward,
                    steps=cfg.steps,
                    warmup_steps=cfg.warmup_steps,
                    tail_steps=cfg.tail_steps,
                    alpha_thresh=cfg.alpha_thresh,
                    dilation=cfg.dilation,
                    layer_start=cfg.layer_start,
                    layer_end=cfg.layer_end,
                    sparse_windows=cfg.sparse_windows,
                    init_mask=cfg.init_mask,
                    silhouette_predictor=cfg.silhouette_predictor,
                    predictor_thresh=cfg.predictor_thresh,
                    min_savings=cfg.min_savings,
                    init_mask_source=init_mask_source,
                    on_mask_ready=on_mask_ready,
                    mask_lookup=mask_lookup,
                    cache_dilation=max(0, int(cache_extra_dilation)),
                )
                state["set_seed"] = lambda new_seed: seed_holder.__setitem__(0, int(new_seed))
                proxy = _MaskPoolModelProxy(target, sparse_fwd, state=state)
                if is_wrapper:
                    patched_model.model = proxy
                else:
                    patched_model = proxy
            except ModuleNotFoundError as exc:
                state = {
                    "mask_source": "seed_cache" if cache_hit else (init_mask_source if init_mask is not None else ("predicted_bw" if predictor else "auto")),
                    "mask16": pre_mask16,
                    "total_tokens": 256,
                    "first_sparse_step": None,
                    "fallback_reason": f"missing_dependency:{exc.name}",
                }
        else:
            state = {
                "mask_source": "seed_cache" if cache_hit else (init_mask_source if init_mask is not None else ("predicted_bw" if predictor else "auto")),
                "mask16": pre_mask16,
                "total_tokens": 256,
                "first_sparse_step": None,
                "fallback_reason": "unsupported_model_type",
            }

        state["bw_model"] = bw_model
        state["cache_hit"] = cache_hit
        if pred_meta.get("rights"):
            rights = pred_meta["rights"]
            state["bw_model_rights"] = ", ".join(rights) if isinstance(rights, list) else str(rights)
        if pre_mask16 is not None and state.get("mask16") is None:
            state["mask16"] = pre_mask16

        preview_tensor, preview_pil = render_mask_preview(pre_mask16, mode="bw_mask", show_grid=True)
        result_tuple = (patched_model, state, preview_tensor)

        if show_mask and pre_mask16 is not None:
            return {
                "ui": {"images": save_temp_ui_preview(preview_pil, prefix="maskpool_pre")},
                "result": result_tuple,
            }
        return result_tuple


class MaskPoolInspectMask:
    """Post-sample node that exposes the exact mask used or generated during sampling."""

    CATEGORY = "MaskPool-Diff"
    FUNCTION = "inspect"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("mask_preview", "used_mask", "stats")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "maskpool_state": ("MASKPOOL_STATE",),
                "image": ("IMAGE",),
                "show_mask": ("BOOLEAN", {"default": True}),
                "preview_mode": (["bw_mask", "overlay", "side_by_side"], {"default": "bw_mask"}),
                "show_grid": ("BOOLEAN", {"default": True}),
            }
        }

    def inspect(
        self,
        maskpool_state: dict[str, Any],
        image: torch.Tensor,
        show_mask: bool = True,
        preview_mode: str = "bw_mask",
        show_grid: bool = True,
    ) -> dict[str, Any] | tuple[torch.Tensor, torch.Tensor, str]:
        h = int(image.shape[1]) if image.ndim == 4 else int(image.shape[0])
        w = int(image.shape[2]) if image.ndim == 4 else int(image.shape[1])

        mask16: torch.Tensor | None = None
        if maskpool_state.get("first_sparse_step") is not None:
            mask16 = maskpool_state.get("mask16")
            if mask16 is None and maskpool_state.get("keep_idx") is not None:
                m = torch.zeros(256, dtype=torch.bool)
                m[maskpool_state["keep_idx"]] = True
                mask16 = m.view(16, 16)
        elif maskpool_state.get("fallback_reason") is None and maskpool_state.get("mask16") is not None:
            mask16 = maskpool_state["mask16"]

        used_mask = mask16_to_comfy_mask(mask16, height=h, width=w)
        preview_tensor, preview_pil = render_mask_preview(
            mask16,
            image=image,
            mode=preview_mode,
            show_grid=show_grid,
            size=max(256, min(h, w)),
        )
        stats = format_stats(
            maskpool_state,
            bw_model=str(maskpool_state.get("bw_model", "none")),
            server_label=str(maskpool_state.get("server_label", "local")),
        )
        result_tuple = (preview_tensor, used_mask, stats)

        if show_mask:
            return {
                "ui": {"images": save_temp_ui_preview(preview_pil, prefix="maskpool_used")},
                "result": result_tuple,
            }
        return result_tuple


class MaskPoolPredictMask:
    """Lightweight <1 ms Stage-1 B/W silhouette predictor for pre-sampling inspection/editing."""

    CATEGORY = "MaskPool-Diff"
    FUNCTION = "predict"
    RETURN_TYPES = ("MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("predicted_mask", "mask_preview", "stats")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        bw_choices = discover_bw_models()
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "bw_model": (bw_choices, {"default": "none"}),
                "thresh": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 0.95, "step": 0.05}),
                "dilation": ("INT", {"default": 1, "min": 0, "max": 4}),
                "width": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 64}),
                "show_mask": ("BOOLEAN", {"default": True}),
            }
        }

    def predict(
        self,
        conditioning: Any,
        bw_model: str = "none",
        thresh: float = 0.35,
        dilation: int = 1,
        width: int = 512,
        height: int = 512,
        show_mask: bool = True,
    ) -> dict[str, Any] | tuple[torch.Tensor, torch.Tensor, str]:
        if not bw_model or bw_model == "none":
            full_mask = mask16_to_comfy_mask(None, height=height, width=width)
            preview_tensor, preview_pil = render_mask_preview(None, mode="bw_mask", show_grid=True)
            stats = "bw_model=none | active=256/256 (0.0% saved) | dense"
            res = (full_mask, preview_tensor, stats)
            if show_mask:
                return {"ui": {"images": save_temp_ui_preview(preview_pil, prefix="maskpool_pred")}, "result": res}
            return res

        pred, meta = _load_predictor_with_meta(bw_model)
        assert pred is not None
        pooled = _extract_pooled_text_from_conditioning(conditioning)
        if pooled is None:
            raise ValueError("Could not extract pooled text embedding tensor from conditioning")
        mask16 = pred.predict_mask16(pooled, thresh=thresh, dilation=dilation)
        active = int(mask16.sum().item())
        dropped = 256 - active
        saved_pct = 100.0 * max(0, dropped - 1) / 256.0
        rights = meta.get("rights", "")
        rights_str = ", ".join(rights) if isinstance(rights, list) else str(rights)
        stats = f"bw_model={Path(bw_model).name} | active={active}/256 ({saved_pct:.1f}% saved)"
        if rights_str:
            stats += f" | rights={rights_str}"

        out_mask = mask16_to_comfy_mask(mask16, height=height, width=width)
        preview_tensor, preview_pil = render_mask_preview(mask16, mode="bw_mask", show_grid=True)
        res = (out_mask, preview_tensor, stats)
        if show_mask:
            return {"ui": {"images": save_temp_ui_preview(preview_pil, prefix="maskpool_pred")}, "result": res}
        return res


class MaskPoolRemoteGenerate:
    """Generate via a local, BC-250 LAN, or Google Colab sd-server endpoint.

    Only exposes controls that are sent to sd-server. Any B/W mask extracted from
    the returned RGB image is explicitly labeled as a preview estimate unless the
    server returns MaskPool telemetry.
    """

    CATEGORY = "MaskPool-Diff"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("image", "preview_mask_estimate", "mask_preview", "stats")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "server_preset": (["local", "bc250", "colab_custom"], {"default": "bc250"}),
                "server_url": ("STRING", {"default": "", "multiline": False}),
                "backend_api": (["sd_server_txt2img", "sd_server_openai"], {"default": "sd_server_txt2img"}),
                "prompt": ("STRING", {"default": "pixel art sprite, a golden sword, game asset, solid white background", "multiline": True}),
                "width": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 64}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100}),
                "cfg_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.5}),
                "seed": ("INT", {"default": 42, "min": -1, "max": 2**31 - 1}),
                "show_mask": ("BOOLEAN", {"default": True}),
                "preview_mode": (["bw_mask", "overlay", "side_by_side"], {"default": "side_by_side"}),
                "timeout_sec": ("INT", {"default": 180, "min": 5, "max": 1200}),
            },
            "optional": {
                "api_key": ("STRING", {"default": "", "multiline": False}),
            },
        }

    def generate(
        self,
        server_preset: str = "bc250",
        server_url: str = "",
        backend_api: str = "sd_server_txt2img",
        prompt: str = "",
        width: int = 512,
        height: int = 512,
        steps: int = 4,
        cfg_scale: float = 1.0,
        seed: int = 42,
        show_mask: bool = True,
        preview_mode: str = "side_by_side",
        timeout_sec: int = 180,
        api_key: str = "",
    ) -> dict[str, Any] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        base_url = _validate_server_url(server_preset, server_url)
        headers = {"Content-Type": "application/json"}
        if api_key and api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"

        if backend_api == "sd_server_openai":
            endpoint = f"{base_url}/v1/images/generations"
            extra_obj = {
                "seed": int(seed),
                "sample_params": {
                    "sample_steps": int(steps),
                    "guidance": {"txt_cfg": float(cfg_scale)},
                },
            }
            extra = json.dumps(extra_obj, separators=(",", ":"))
            payload = {
                "prompt": f"{prompt} <sd_cpp_extra_args>{extra}</sd_cpp_extra_args>",
                "size": f"{int(width)}x{int(height)}",
                "response_format": "b64_json",
            }
        else:
            endpoint = f"{base_url}/sdapi/v1/txt2img"
            payload = {
                "prompt": prompt,
                "width": int(width),
                "height": int(height),
                "steps": int(steps),
                "cfg_scale": float(cfg_scale),
                "seed": int(seed),
                "batch_size": 1,
            }

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=int(timeout_sec)) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        if backend_api == "sd_server_openai":
            img_b64 = body["data"][0]["b64_json"]
        else:
            img_b64 = body["images"][0]

        pil_img = Image.open(io.BytesIO(base64.b64decode(img_b64))).convert("RGB")
        img_tensor = pil_to_comfy_image(pil_img)

        preview_mask_hw, preview_mask16 = extract_bw_mask_from_rgb(pil_img)
        fg_pct = 100.0 * float(preview_mask_hw.mean().item())
        host_label = f"{server_preset}({urllib.parse.urlparse(base_url).netloc})"

        telemetry = body.get("maskpool") if isinstance(body, dict) else None
        if isinstance(telemetry, dict) and "active_tokens" in telemetry and "total_tokens" in telemetry:
            raw_savings = telemetry.get("savings_pct")
            savings_str = "unavailable" if raw_savings is None else f"{float(raw_savings):.1f}%"
            stats = (
                f"server={host_label} | api={backend_api} | "
                f"active={telemetry['active_tokens']}/{telemetry['total_tokens']} | "
                f"first_sparse_step={telemetry.get('first_sparse_step')} | "
                f"savings={savings_str} | "
                f"preview_fg_estimate={fg_pct:.1f}%"
            )
        else:
            stats = (
                f"server={host_label} | api={backend_api} | "
                f"server_telemetry=unavailable (measured savings/sparse step not reported by server) | "
                f"preview_fg_estimate={fg_pct:.1f}%"
            )

        preview_tensor, preview_pil = render_mask_preview(
            preview_mask16,
            image=img_tensor,
            mode=preview_mode,
            show_grid=True,
            size=max(256, min(pil_img.width, pil_img.height)),
        )
        res = (img_tensor, preview_mask_hw, preview_tensor, stats)

        if show_mask:
            return {
                "ui": {"images": save_temp_ui_preview(preview_pil, prefix="maskpool_remote")},
                "result": res,
            }
        return res


NODE_CLASS_MAPPINGS = {
    "MaskPoolPatch": MaskPoolPatch,
    "MaskPoolInspectMask": MaskPoolInspectMask,
    "MaskPoolPredictMask": MaskPoolPredictMask,
    "MaskPoolRemoteGenerate": MaskPoolRemoteGenerate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MaskPoolPatch": "Apply MaskPool-Diff",
    "MaskPoolInspectMask": "Inspect MaskPool Mask",
    "MaskPoolPredictMask": "Predict B/W Silhouette (MaskPool)",
    "MaskPoolRemoteGenerate": "MaskPool Remote Generate (BC250 / Colab)",
}
