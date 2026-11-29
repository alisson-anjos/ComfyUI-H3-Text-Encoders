"""In-ComfyUI Plato's Key calibration node (`PlatosKeyCalibrateCLIP`).

Allows users to calibrate ANY donor ComfyUI CLIP/LLM/VLM against ANY target CLIP/LLM/VLM
directly on their own machine with automatic:
- Sequential VRAM offloading (runs target -> unloads -> runs donor -> unloads -> solves Ridge)
- Multi-layer extraction (5 spaced layers including layer 0)
- Same-tokenizer 1:1 vs cross-family Char-Overlap (`A @ H`) alignment auto-detection
- Optimal Ridge lambda selection on a held-out 10% validation split
- Optional `W_vision` calibration with `<0.5%` vision sink filtering (`rms < 40.0`)
- Automatic filename & saving directly into `ComfyUI/models/clip_projections/`
- Immediate `patched_clip` output + human-readable `metrics_report` string.
"""

from __future__ import annotations

import gc
import json
import math
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from .calibration_corpus import LANGUAGE_PRESETS, build_calibration_prompts

try:
    import folder_paths  # type: ignore
except ImportError:
    folder_paths = None

try:
    import comfy.model_management as _comfy_mm  # type: ignore
except ImportError:
    _comfy_mm = None


def _sanitize_slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip().lower()).strip("_")
    return s[:48] if s else "clip"


def _guess_clip_label(clip_obj: Any, fallback: str) -> str:
    mid = getattr(clip_obj, "model_id", None)
    if isinstance(mid, str) and mid:
        return _sanitize_slug(mid.rstrip("/").split("/")[-1])
    csm = getattr(clip_obj, "cond_stage_model", None)
    if csm is not None:
        cls_name = type(csm).__name__
        for m in (csm.modules() if hasattr(csm, "modules") else []):
            mt = getattr(m, "model_type", None)
            if isinstance(mt, str) and mt:
                return _sanitize_slug(mt)
        if cls_name and cls_name not in ("SD1ClipModel", "Module"):
            return _sanitize_slug(cls_name.replace("TEModel_", "").replace("Model_", ""))
    tok = getattr(clip_obj, "tokenizer", None)
    if tok is not None:
        ck = getattr(tok, "clip", None)
        if isinstance(ck, str) and ck:
            return _sanitize_slug(ck)
    return fallback


def _get_clip_projections_dir() -> Path:
    if folder_paths is not None:
        try:
            d = Path(folder_paths.models_dir) / "clip_projections"
            d.mkdir(parents=True, exist_ok=True)
            return d
        except Exception:
            pass
    d = Path(__file__).resolve().parent / "keys"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _find_inner_clip_models(csm: Any) -> List[Any]:
    if csm is None:
        return []
    if hasattr(csm, "layer_norm_hidden_state") or hasattr(csm, "options_default"):
        return [csm]
    found, seen = [], set()
    if hasattr(csm, "modules"):
        for mod in csm.modules():
            if mod is not csm and id(mod) not in seen:
                if hasattr(mod, "layer_norm_hidden_state") or hasattr(mod, "options_default"):
                    seen.add(id(mod))
                    found.append(mod)
    return found


@contextmanager
def _set_clip_layer_mode(clip_obj: Any, all_layers: bool):
    has_hf_flag = hasattr(clip_obj, "_return_all_layers")
    old_hf_flag = getattr(clip_obj, "_return_all_layers", False)
    if has_hf_flag:
        clip_obj._return_all_layers = bool(all_layers)
    csm = getattr(clip_obj, "cond_stage_model", None)
    targets = _find_inner_clip_models(csm)
    saved = []
    if all_layers:
        for t in targets:
            st = {}
            for attr in ("layer", "layer_idx", "layer_norm_hidden_state", "options_default"):
                if hasattr(t, attr):
                    val = getattr(t, attr)
                    st[attr] = dict(val) if isinstance(val, dict) else val
            saved.append((t, st))
            if hasattr(t, "layer"):
                t.layer = "all"
            if hasattr(t, "layer_idx"):
                t.layer_idx = None
            if hasattr(t, "layer_norm_hidden_state"):
                t.layer_norm_hidden_state = False
            if hasattr(t, "options_default"):
                od_orig = t.options_default
                if isinstance(od_orig, tuple) and len(od_orig) >= 2:
                    t.options_default = ("all", None) + od_orig[2:]
                elif isinstance(od_orig, dict):
                    od = dict(od_orig)
                    od["layer"] = "all"
                    od["layer_idx"] = None
                    od["layer_norm_hidden_state"] = False
                    t.options_default = od
    try:
        yield
    finally:
        if has_hf_flag:
            clip_obj._return_all_layers = old_hf_flag
        for t, st in saved:
            for attr, val in st.items():
                setattr(t, attr, val)


def _tokenize_raw_no_pad(clip_obj: Any, text: str) -> Tuple[Any, bool]:
    """Tokenize without chat template or 1024-token left-padding; return (tokens, prepended_bos)."""
    tok_obj = getattr(clip_obj, "tokenizer", None)
    saved = []
    has_bos = False
    if tok_obj is not None:
        ck = getattr(tok_obj, "clip", None)
        cands = [tok_obj]
        if isinstance(ck, str) and hasattr(tok_obj, ck):
            cands.append(getattr(tok_obj, ck))
        for c in cands:
            if hasattr(c, "min_length") and isinstance(c.min_length, int) and c.min_length > 1:
                saved.append((c, "min_length", c.min_length))
                c.min_length = 1
            if hasattr(c, "start_token") and c.start_token is not None:
                has_bos = True
    try:
        try:
            toks = clip_obj.tokenize(text, llama_template="{}")
        except TypeError:
            toks = clip_obj.tokenize(text)
    finally:
        for c, attr, val in saved:
            setattr(c, attr, val)
    return toks, has_bos


def _unload_vram():
    if _comfy_mm is not None:
        try:
            _comfy_mm.unload_all_models()
            _comfy_mm.soft_empty_cache()
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _pick_spaced_layers(num_layers_total: int) -> List[int]:
    """Choose up to 5 well-spaced layer indices (matching ComfyUI `all` hidden-state axis)."""
    if num_layers_total <= 5:
        return list(range(num_layers_total))
    # Always include layer 0 (lexical embeddings) + -2 (penultimate) + 3 interior layers
    cand = [
        0,
        -2,
        -max(4, int(round(num_layers_total * 0.20))),
        -max(6, int(round(num_layers_total * 0.45))),
        -max(8, int(round(num_layers_total * 0.70))),
    ]
    seen_pos = set()
    out: List[int] = []
    for li in cand:
        pos = li if li >= 0 else num_layers_total + li
        if 0 <= pos < num_layers_total and pos not in seen_pos:
            seen_pos.add(pos)
            out.append(li)
    return out


def _solve_ridge_auto(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_va: torch.Tensor,
    Y_va: torch.Tensor,
    method: str = "ridge",
    lambdas: Tuple[float, ...] = (10.0, 100.0, 1000.0, 10000.0, 50000.0, 150000.0, 500000.0),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, float, float, float]:
    """Fit centered Ridge or orthogonal Procrustes in fp64 and select best lambda on val split."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dm = X_tr.mean(dim=0, keepdim=True)  # [1, d_in]
    tm = Y_tr.mean(dim=0, keepdim=True)  # [1, d_out]
    d_in, d_out = X_tr.shape[1], Y_tr.shape[1]

    Xva_c = (X_va - dm).to(dev)
    Yva_g = Y_va.to(dev)
    tm_g = tm.to(dev)
    ss_tot = float(((Yva_g - Yva_g.mean(dim=0, keepdim=True)) ** 2).sum().item())
    y_rms = float(Yva_g.pow(2).mean().sqrt().item())

    if method == "procrustes":
        # Orthogonal Procrustes via SVD of Xc^T @ Yc (works for d_in <= d_out or d_in > d_out)
        M = torch.zeros((d_in, d_out), dtype=torch.float64, device=dev)
        for b0 in range(0, len(X_tr), 8192):
            xc = (X_tr[b0:b0+8192] - dm).to(dev)
            yc = (Y_tr[b0:b0+8192] - tm).to(dev)
            M += (xc.T @ yc).double()
        U, _, Vh = torch.linalg.svd(M, full_matrices=False)
        W = (U @ Vh).float()
        pred = Xva_c @ W + tm_g
        cos_m = float(F.cosine_similarity(pred, Yva_g, dim=-1).mean().item())
        r2 = 1.0 - float(((pred - Yva_g) ** 2).sum().item()) / max(ss_tot, 1e-8)
        p_rms = float(pred.pow(2).mean().sqrt().item())
        return W.cpu(), dm.squeeze(0).cpu(), tm.squeeze(0).cpu(), r2, cos_m, 0.0, p_rms, y_rms

    XtX = torch.zeros((d_in, d_in), dtype=torch.float64, device=dev)
    XtY = torch.zeros((d_in, d_out), dtype=torch.float64, device=dev)
    for b0 in range(0, len(X_tr), 8192):
        xc = (X_tr[b0:b0+8192] - dm).to(dev)
        yc = (Y_tr[b0:b0+8192] - tm).to(dev)
        XtX += (xc.T @ xc).double()
        XtY += (xc.T @ yc).double()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    best = None
    for lam in lambdas:
        A = XtX.clone()
        A.diagonal().add_(lam)
        try:
            W = torch.cholesky_solve(XtY, torch.linalg.cholesky(A)).float()
        except Exception:
            W = torch.linalg.solve(A, XtY).float()
        pred = Xva_c @ W + tm_g
        cos_m = float(F.cosine_similarity(pred, Yva_g, dim=-1).mean().item())
        r2 = 1.0 - float(((pred - Yva_g) ** 2).sum().item()) / max(ss_tot, 1e-8)
        p_rms = float(pred.pow(2).mean().sqrt().item())
        if best is None or r2 > best[0]:
            best = (r2, cos_m, lam, p_rms, W.cpu())

    del XtX, XtY, Xva_c, Yva_g, tm_g
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    assert best is not None
    r2_b, cos_b, lam_b, p_rms_b, W_b = best
    return W_b, dm.squeeze(0).cpu(), tm.squeeze(0).cpu(), r2_b, cos_b, lam_b, p_rms_b, y_rms


class PlatosKeyCalibrateCLIP:
    """Calibrate ANY donor ComfyUI CLIP against ANY target CLIP directly on your machine,
    auto-save to `ComfyUI/models/clip_projections/`, and return the live patched CLIP + metrics report."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "donor_clip": (
                    "CLIP",
                    {
                        "tooltip": "Your donor encoder (from CLIPLoader or PlatosKeyHFTextEncoderLoader set to '(none - raw unpatched)').",
                    },
                ),
                "target_clip": (
                    "CLIP",
                    {
                        "tooltip": "The target encoder space to map into (e.g. MiniMax-H3 Qwen3-VL-32B). Automatically unloaded from VRAM before donor runs.",
                    },
                ),
                "num_prompts": (
                    "INT",
                    {
                        "default": 400,
                        "min": 50,
                        "max": 2000,
                        "step": 50,
                        "tooltip": "Number of calibration prompts (400-800 recommended; 10% held out for validation metrics and optimal Ridge lambda selection).",
                    },
                ),
                "languages": (
                    LANGUAGE_PRESETS,
                    {
                        "default": "all (EN+ZH+PT+ES+RU+JA)",
                        "tooltip": "Built-in offline multilingual prompt corpus preset (multi-shot, quoted dialogue, <Picture 1> refs, and short prompts).",
                    },
                ),
                "multi_layer": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Extract 5 well-spaced donor layers (including layer 0 lexical embeddings) for significantly higher R² and detail fidelity.",
                    },
                ),
                "alignment": (
                    ["auto", "1to1", "char_overlap"],
                    {
                        "default": "auto",
                        "tooltip": "'auto' detects whether donor & target share the exact same tokenizer (1:1) or need cross-family Char-Overlap (A@H) alignment.",
                    },
                ),
                "method": (
                    ["ridge", "procrustes"],
                    {
                        "default": "ridge",
                        "tooltip": "'ridge' (recommended) auto-tunes regularization on the validation split; 'procrustes' fits an orthogonal rotation.",
                    },
                ),
                "output_filename": (
                    "STRING",
                    {
                        "default": "auto",
                        "multiline": False,
                        "tooltip": "Leave as 'auto' to auto-name and save directly into ComfyUI/models/clip_projections/ for instant reuse in PlatosKeyPatchCLIP.",
                    },
                ),
            },
            "optional": {
                "custom_prompts": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional extra prompts (one per line) to include in calibration for your specific domain.",
                    },
                ),
                "inject_token0_sink": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Enable universal H3 Token-0 Attention Sink on the returned patched_clip (5120-dim H3 targets).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("CLIP", "STRING", "STRING")
    RETURN_NAMES = ("patched_clip", "metrics_report", "key_path")
    FUNCTION = "calibrate"
    CATEGORY = "conditioning/platos_key"

    def calibrate(
        self,
        donor_clip: Any,
        target_clip: Any,
        num_prompts: int = 400,
        languages: str = "all (EN+ZH+PT+ES+RU+JA)",
        multi_layer: bool = True,
        alignment: str = "auto",
        method: str = "ridge",
        output_filename: str = "auto",
        custom_prompts: str = "",
        inject_token0_sink: bool = True,
    ) -> Tuple[Any, str, str]:
        from .nodes import (
            PlatosKeyPatchCLIP,
            _char_overlap_matrix,
            _extract_donor_offsets,
        )

        t_start = time.time()
        prompts = build_calibration_prompts(
            num_prompts=int(num_prompts),
            language_preset=languages,
            custom_prompts=custom_prompts,
            seed=42,
        )
        n_total = len(prompts)
        n_val = max(10, min(60, n_total // 10))

        donor_label = _guess_clip_label(donor_clip, "donor")
        target_label = _guess_clip_label(target_clip, "target")
        print(f"[Plato's Key Calibrate] Starting {donor_label} -> {target_label} on {n_total} prompts ({languages})...", flush=True)

        # 1. Extract target hidden states first, then unload target from VRAM!
        y_list: List[torch.Tensor] = []
        y_offsets: List[Optional[List[Tuple[int, int]]]] = []
        target_tok_obj = getattr(target_clip, "tokenizer", None)
        with torch.inference_mode():
            for p in prompts:
                toks, has_bos = _tokenize_raw_no_pad(target_clip, p)
                cond = target_clip.encode_from_tokens_scheduled(toks)
                t_out = cond[0][0]  # [1, T, D_target]
                if t_out.ndim == 4:
                    t_out = t_out[:, -1]
                if has_bos and t_out.shape[1] > 1:
                    t_out = t_out[:, 1:, :]
                y_list.append(t_out[0].to(torch.float16).cpu())
                y_offsets.append(_extract_donor_offsets(target_tok_obj, p))
        d_target = int(y_list[0].shape[-1])
        _unload_vram()
        t_tgt = time.time() - t_start
        print(f"[Plato's Key Calibrate] Target extracted ({n_total} prompts, d_target={d_target}) in {t_tgt:.1f}s.", flush=True)

        # 2. Extract donor hidden states (multi-layer or last layer), then unload donor!
        x_list: List[torch.Tensor] = []
        x_offsets: List[Optional[List[Tuple[int, int]]]] = []
        donor_layers: Optional[List[int]] = None
        donor_tok_obj = getattr(donor_clip, "tokenizer", None)

        with torch.inference_mode(), _set_clip_layer_mode(donor_clip, all_layers=bool(multi_layer)):
            for i, p in enumerate(prompts):
                toks, has_bos = _tokenize_raw_no_pad(donor_clip, p)
                cond = donor_clip.encode_from_tokens_scheduled(toks)
                h = cond[0][0]
                if h.ndim == 4:
                    if donor_layers is None:
                        donor_layers = _pick_spaced_layers(h.shape[1])
                    if has_bos and h.shape[2] > 1:
                        h = h[:, :, 1:, :]
                    h_cat = torch.cat([h[0, li] for li in donor_layers], dim=-1)
                else:
                    if has_bos and h.shape[1] > 1:
                        h = h[:, 1:, :]
                    h_cat = h[0]
                x_list.append(h_cat.to(torch.float16).cpu())
                x_offsets.append(_extract_donor_offsets(donor_tok_obj, p))
        d_donor = int(x_list[0].shape[-1])
        _unload_vram()
        t_don = time.time() - t_start - t_tgt
        print(f"[Plato's Key Calibrate] Donor extracted ({n_total} prompts, d_donor={d_donor}, layers={donor_layers}) in {t_don:.1f}s.", flush=True)

        # 3. Auto-detect alignment (1:1 vs Char-Overlap A @ H)
        exact_matches = sum(1 for x, y in zip(x_list, y_list) if x.shape[0] == y.shape[0])
        if alignment == "auto":
            use_char_ov = (exact_matches < int(0.85 * n_total))
        else:
            use_char_ov = (alignment == "char_overlap")

        x_tr_l, y_tr_l, x_va_l, y_va_l = [], [], [], []
        used_prompts = 0
        for i in range(n_total):
            xi, yi = x_list[i].float(), y_list[i].float()
            if xi.shape[0] == yi.shape[0] and not use_char_ov:
                xa = xi
            elif use_char_ov and y_offsets[i] and x_offsets[i] and len(y_offsets[i]) == yi.shape[0] and len(x_offsets[i]) == xi.shape[0]:
                A = _char_overlap_matrix(y_offsets[i], x_offsets[i])  # [T_tgt, T_don]
                xa = A @ xi
            elif xi.shape[0] == yi.shape[0]:
                xa = xi
            else:
                # Fallback linear sequence interpolation when offsets aren't exposed by a custom tokenizer
                xa = F.interpolate(xi.T.unsqueeze(0), size=yi.shape[0], mode="linear", align_corners=False).squeeze(0).T
            used_prompts += 1
            # Skip token 0 if target is 5120-dim H3 (token 0 is the rms~224 Attention Sink)
            if d_target == 5120 and yi.shape[0] > 2 and float(yi[0].pow(2).mean().sqrt().item()) > 80.0:
                xa, yi = xa[1:], yi[1:]
            if i < n_val:
                x_va_l.append(xa)
                y_va_l.append(yi)
            else:
                x_tr_l.append(xa)
                y_tr_l.append(yi)

        X_tr = torch.cat(x_tr_l, dim=0)
        Y_tr = torch.cat(y_tr_l, dim=0)
        X_va = torch.cat(x_va_l, dim=0)
        Y_va = torch.cat(y_va_l, dim=0)

        W, dm, tm, val_r2, val_cos, best_lam, p_rms, y_rms = _solve_ridge_auto(
            X_tr, Y_tr, X_va, Y_va, method=method
        )

        # 4. Save automatically into ComfyUI/models/clip_projections/
        proj_dir = _get_clip_projections_dir()
        lang_tag = _sanitize_slug(languages.split(" ")[0])
        align_tag = "charov" if use_char_ov else "1to1"
        if not output_filename or output_filename.strip().lower() == "auto":
            fname = f"pk_{method}_{align_tag}_{donor_label}_to_{target_label}_{lang_tag}_{n_total}p.safetensors"
        else:
            fname = output_filename.strip()
            if not fname.endswith(".safetensors"):
                fname += ".safetensors"
        out_path = proj_dir / fname

        meta = {
            "platos_key_version": "0.5.0",
            "method": method,
            "alignment": "char_overlap_qwen" if use_char_ov else "1to1",
            "donor_label": donor_label,
            "target_label": target_label,
            "d_donor": str(d_donor),
            "d_target": str(d_target),
            "languages": languages,
            "num_prompts": str(used_prompts),
            "train_tokens": str(int(X_tr.shape[0])),
            "val_tokens": str(int(X_va.shape[0])),
            "ridge_lambda": f"{best_lam:.1f}",
            "val_cos": f"{val_cos:.5f}",
            "val_r2": f"{val_r2:.5f}",
        }
        if donor_layers is not None:
            meta["donor_layers"] = json.dumps(donor_layers)
        else:
            meta["donor_layer"] = "-1"

        save_file(
            {
                "R": W.to(torch.float16).contiguous(),
                "scale": torch.tensor([1.0], dtype=torch.float32),
                "donor_mean": dm.to(torch.float16).contiguous(),
                "target_mean": tm.to(torch.float16).contiguous(),
            },
            str(out_path),
            metadata=meta,
        )

        elapsed = time.time() - t_start
        report = (
            f"=== Plato's Key Calibration Complete ({elapsed:.1f}s) ===\n"
            f"Saved Key:   {out_path}\n"
            f"Mapping:     {donor_label} ({d_donor}d) -> {target_label} ({d_target}d)\n"
            f"Layers:      {donor_layers if donor_layers is not None else 'last'}\n"
            f"Alignment:   {'char_overlap (A@H)' if use_char_ov else '1:1 exact tokens'} ({exact_matches}/{n_total} exact len)\n"
            f"Dataset:     {used_prompts} prompts ({languages}) | {len(X_tr):,} train / {len(X_va):,} val tokens\n"
            f"Solver:      {method} (best lambda={best_lam:.0f})\n"
            f"Val Cosine:  {val_cos * 100:.2f}%\n"
            f"Val R²:      {val_r2:.4f}\n"
            f"Output RMS:  {p_rms:.2f} vs target {y_rms:.2f}\n"
        )
        print(report, flush=True)

        if hasattr(donor_clip, "model_id") and hasattr(donor_clip, "clone"):
            from .nodes import get_cached_key
            patched_clip = donor_clip.clone()
            patched_clip.key = get_cached_key(out_path)
            patched_clip.inject_token0_sink = bool(inject_token0_sink)
        else:
            (patched_clip,) = PlatosKeyPatchCLIP().patch(
                clip=donor_clip,
                key_file="(none)",
                strength=1.0,
                key_path_override=str(out_path),
                apply_to_pooled=False,
                inject_token0_sink=bool(inject_token0_sink),
            )
        return (patched_clip, report, str(out_path))
