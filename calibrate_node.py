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


def _get_input_dir() -> Path:
    if folder_paths is not None:
        try:
            return Path(folder_paths.get_input_directory())
        except Exception:
            pass
    return Path.cwd() / "input"


def discover_input_image_folders() -> List[str]:
    """List 'none (text-only)', ComfyUI's input root, and any subfolders inside ComfyUI/input/ containing images."""
    out = ["none (text-only)"]
    inp = _get_input_dir()
    if inp.is_dir():
        out.append("input (root)")
        try:
            for sub in sorted(inp.iterdir()):
                if sub.is_dir() and not sub.name.startswith("."):
                    out.append(sub.name)
        except Exception:
            pass
    return out


def _gemma4_grid_size(height: int, width: int, patch_size: int = 16, max_patches: int = 280 * 9, pooling_k: int = 3) -> Tuple[int, int]:
    target_px = max_patches * patch_size ** 2
    factor = math.sqrt(target_px / max(height * width, 1))
    side_mult = pooling_k * patch_size
    th = math.floor(factor * height / side_mult) * side_mult
    tw = math.floor(factor * width / side_mult) * side_mult
    max_side = (max_patches // pooling_k ** 2) * side_mult
    if th == 0:
        th, tw = side_mult, min(math.floor(width / max(height, 1)) * side_mult, max_side)
    elif tw == 0:
        tw, th = side_mult, min(math.floor(height / max(width, 1)) * side_mult, max_side)
    return max(1, th // side_mult), max(1, tw // side_mult)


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
                "vision_image_folder": (
                    discover_input_image_folders(),
                    {
                        "default": "none (text-only)",
                        "tooltip": "Optional: pick a subfolder inside ComfyUI/input/ (or 'input (root)') to also calibrate & bundle W_vision (VLM Vision) into the same .safetensors file!",
                    },
                ),
                "max_vision_images": (
                    "INT",
                    {
                        "default": 80,
                        "min": 16,
                        "max": 300,
                        "step": 16,
                        "tooltip": "Maximum number of images to load from vision_image_folder when calibrating W_vision.",
                    },
                ),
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
        vision_image_folder: str = "none (text-only)",
        max_vision_images: int = 80,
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

        # 4. Optional W_vision calibration from a folder inside ComfyUI/input/
        vis_tensors: Dict[str, torch.Tensor] = {}
        vis_report_line = ""
        vis_arch = ""
        if vision_image_folder and vision_image_folder != "none (text-only)":
            from PIL import Image as _PILImage
            import numpy as _np

            inp_root = _get_input_dir()
            img_folder = inp_root if vision_image_folder == "input (root)" else (inp_root / vision_image_folder)
            exts = {".jpg", ".jpeg", ".png", ".webp"}
            img_paths = sorted([p for p in img_folder.iterdir() if p.is_file() and p.suffix.lower() in exts])[: int(max_vision_images)] if img_folder.is_dir() else []
            if len(img_paths) >= 8:
                print(f"[Plato's Key Calibrate] Calibrating W_vision on {len(img_paths)} images from {img_folder}...", flush=True)
                pil_imgs, t_imgs = [], []
                for ip in img_paths:
                    try:
                        im = _PILImage.open(ip).convert("RGB")
                        w, h = im.size
                        sc = min(512.0 / max(w, h), 1.0)
                        nw, nh = max(64, int(round(w * sc / 32.0)) * 32), max(64, int(round(h * sc / 32.0)) * 32)
                        if (nw, nh) != (w, h):
                            im = im.resize((nw, nh), _PILImage.Resampling.BICUBIC)
                        pil_imgs.append(im)
                        t_imgs.append(torch.from_numpy(_np.array(im, dtype=_np.float32) / 255.0).unsqueeze(0))
                    except Exception:
                        continue

                if len(t_imgs) >= 8:
                    # Extract target vision tokens
                    def _hook_ei(csm_obj):
                        cap_ei = [[]]
                        hs = []
                        if csm_obj is not None and hasattr(csm_obj, "modules"):
                            for m in csm_obj.modules():
                                if (hasattr(m, "visual") or hasattr(m, "vision_model")) and hasattr(m, "forward"):
                                    def _pre(_m, _a, _kw):
                                        ei = _kw.get("embeds_info")
                                        if isinstance(ei, list) and ei:
                                            cap_ei[0] = list(ei)
                                    hs.append(m.register_forward_pre_hook(_pre, with_kwargs=True))
                        return cap_ei, hs

                    y_vis_blocks = []
                    cap_t, hs_t = _hook_ei(getattr(target_clip, "cond_stage_model", None))
                    with torch.inference_mode():
                        for idx_i, im_t in enumerate(t_imgs):
                            cap_t[0] = []
                            toks_v = target_clip.tokenize("A cinematic scene of <Picture 1>.", llama_template="<Picture 1>: <|vision_start|><|image_pad|><|vision_end|>{}", images=[im_t])
                            c_v = target_clip.encode_from_tokens_scheduled(toks_v)[0][0]
                            if c_v.ndim == 4:
                                c_v = c_v[:, -1]
                            ei_v = [e for e in cap_t[0] if e.get("type") == "image"]
                            if ei_v:
                                s_v, sz_v = ei_v[0]["index"], ei_v[0]["size"]
                                y_vis_blocks.append(c_v[0, max(0, s_v - 1) : s_v + sz_v + 1].to(torch.float16).cpu())
                            else:
                                y_vis_blocks.append(None)
                    for hk in hs_t:
                        hk.remove()
                    _unload_vram()

                    # Detect Gemma 4 vs Qwen vision on donor
                    d_csm = getattr(donor_clip, "cond_stage_model", None)
                    is_gemma4_v = d_csm is not None and hasattr(d_csm, "modules") and any(hasattr(m, "vision_model") for m in d_csm.modules())
                    vis_arch = "gemma4" if is_gemma4_v else "qwen"
                    d_tpl = "<Picture 1>: <|image><|image|><image|>{}" if is_gemma4_v else "<Picture 1>: <|vision_start|><|image_pad|><|vision_end|>{}"

                    x_vis_tr, y_vis_tr, x_vis_va, y_vis_va = [], [], [], []
                    n_vval = max(2, len(t_imgs) // 8)
                    cap_d, hs_d = _hook_ei(d_csm)
                    with torch.inference_mode(), _set_clip_layer_mode(donor_clip, all_layers=bool(multi_layer)):
                        for idx_i, (im_p, im_t) in enumerate(zip(pil_imgs, t_imgs)):
                            yb = y_vis_blocks[idx_i]
                            if yb is None:
                                continue
                            cap_d[0] = []
                            kw_d = {"llama_template": d_tpl, "images": [im_t]}
                            if is_gemma4_v:
                                kw_d["skip_template"] = False
                            toks_d = donor_clip.tokenize("A cinematic scene of <Picture 1>.", **kw_d)
                            h_d = donor_clip.encode_from_tokens_scheduled(toks_d)[0][0]
                            ei_d = [e for e in cap_d[0] if e.get("type") == "image"]
                            if not ei_d:
                                continue
                            s_d, sz_d = ei_d[0]["index"], ei_d[0]["size"]
                            h_cat_d = torch.cat([h_d[0, li] for li in donor_layers], dim=-1).float() if (h_d.ndim == 4 and donor_layers) else h_d[0].float()
                            if not is_gemma4_v and (sz_d + 2) == yb.shape[0]:
                                xb = h_cat_d[max(0, s_d - 1) : s_d + sz_d + 1]
                            else:
                                w, h = im_p.size
                                hg, wg = _gemma4_grid_size(h, w)
                                hq, wq = h // 32, w // 32
                                if hg * wg != sz_d:
                                    hg = max(1, int(round(math.sqrt(sz_d * h / max(w, 1)))))
                                    while sz_d % hg != 0 and hg > 1:
                                        hg -= 1
                                    wg = sz_d // hg
                                if hq * wq + 2 != yb.shape[0]:
                                    continue
                                hs_tok = h_cat_d[max(0, s_d - 1) : s_d]
                                hg_tok = h_cat_d[s_d : s_d + sz_d].reshape(hg, wg, -1).permute(2, 0, 1).unsqueeze(0)
                                hr_tok = F.interpolate(hg_tok, size=(hq, wq), mode="bilinear", align_corners=False).squeeze(0).permute(1, 2, 0).reshape(hq * wq, -1)
                                he_tok = h_cat_d[s_d + sz_d : s_d + sz_d + 1]
                                xb = torch.cat([hs_tok, hr_tok, he_tok], dim=0)
                            if xb.shape[0] != yb.shape[0]:
                                continue
                            yb_f = yb.float()
                            ok_v = yb_f.pow(2).mean(-1).sqrt() < 40.0
                            xb, yb_f = xb[ok_v].cpu(), yb_f[ok_v].cpu()
                            if idx_i < n_vval:
                                x_vis_va.append(xb); y_vis_va.append(yb_f)
                            else:
                                x_vis_tr.append(xb); y_vis_tr.append(yb_f)
                    for hk in hs_d:
                        hk.remove()
                    _unload_vram()

                    if x_vis_tr and x_vis_va:
                        Xv_tr, Yv_tr = torch.cat(x_vis_tr, 0), torch.cat(y_vis_tr, 0)
                        Xv_va, Yv_va = torch.cat(x_vis_va, 0), torch.cat(y_vis_va, 0)
                        Wv, dmv, tmv, vr2, vcos, vlam, _, _ = _solve_ridge_auto(
                            Xv_tr, Yv_tr, Xv_va, Yv_va, method="ridge",
                            lambdas=(10000.0, 50000.0, 150000.0, 400000.0, 1000000.0),
                        )
                        vis_tensors = {
                            "vision_R": Wv.to(torch.float16).contiguous(),
                            "vision_donor_mean": dmv.to(torch.float16).contiguous(),
                            "vision_target_mean": tmv.to(torch.float16).contiguous(),
                        }
                        vis_report_line = f"Vision Key:  W_vision ({vis_arch}, {len(t_imgs)} imgs) | Val Vision Cos={vcos*100:.2f}% | R²={vr2:.4f}\n"
            else:
                vis_report_line = f"Vision Key:  skipped (found {len(img_paths)} images in '{vision_image_folder}'; need >= 8)\n"

        # 5. Save automatically into ComfyUI/models/clip_projections/
        proj_dir = _get_clip_projections_dir()
        lang_tag = _sanitize_slug(languages.split(" ")[0])
        align_tag = "charov" if use_char_ov else "1to1"
        vis_tag = "_vision" if vis_tensors else ""
        if not output_filename or output_filename.strip().lower() == "auto":
            fname = f"pk_{method}_{align_tag}{vis_tag}_{donor_label}_to_{target_label}_{lang_tag}_{n_total}p.safetensors"
        else:
            fname = output_filename.strip()
            if not fname.endswith(".safetensors"):
                fname += ".safetensors"
        out_path = proj_dir / fname

        meta = {
            "platos_key_version": "0.5.3",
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
        if vis_tensors:
            meta["has_vision_proj"] = "true"
            meta["vision_arch"] = vis_arch
        if donor_layers is not None:
            meta["donor_layers"] = json.dumps(donor_layers)
        else:
            meta["donor_layer"] = "-1"

        all_save_tensors = {
            "R": W.to(torch.float16).contiguous(),
            "scale": torch.tensor([1.0], dtype=torch.float32),
            "donor_mean": dm.to(torch.float16).contiguous(),
            "target_mean": tm.to(torch.float16).contiguous(),
        }
        all_save_tensors.update(vis_tensors)
        save_file(all_save_tensors, str(out_path), metadata=meta)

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
            f"{vis_report_line}"
        )
        print(report, flush=True)

        if hasattr(donor_clip, "model_id") and hasattr(donor_clip, "clone"):
            from .nodes import _load_vision_proj, get_cached_key
            patched_clip = donor_clip.clone()
            patched_clip.key = get_cached_key(out_path)
            patched_clip.vision_proj = _load_vision_proj(out_path)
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
