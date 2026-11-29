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

from .calibration_corpus import HF_ALL_25_LANGS, HF_CALIBRATION_DATASET, LANGUAGE_PRESETS, build_calibration_prompts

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


def _get_calibration_cache_dir() -> Path:
    d = _get_clip_projections_dir() / "calibration_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _download_hf_vision_refs(dataset_repo: str = HF_CALIBRATION_DATASET) -> Path:
    """Download and extract `vision_refs_600.zip` from HF calibration dataset once."""
    import zipfile
    from huggingface_hub import hf_hub_download

    repo = (dataset_repo or HF_CALIBRATION_DATASET).strip()
    slug = _sanitize_slug(repo.replace("/", "_"))
    dest = _get_calibration_cache_dir() / f"vision_refs_{slug}"
    if dest.is_dir() and len(list(dest.glob("*.jpg"))) >= 16:
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[Plato's Key Calibrate] Downloading vision_refs_600.zip from {repo}...", flush=True)
    zp = hf_hub_download(
        repo_id=repo,
        filename="vision_refs_600.zip",
        repo_type="dataset",
    )
    with zipfile.ZipFile(zp, "r") as zf:
        zf.extractall(dest)
    return dest


def _resolve_precached_lang_codes(languages: str, hf_languages: str) -> List[str]:
    if hf_languages and hf_languages.strip():
        raw = hf_languages.strip().lower()
        if raw == "all":
            return list(HF_ALL_25_LANGS)
        # "ref2va" = pre-cached SMD Ref2VA instruction prompts (precached_h3_32b/text_ref2va.*)
        codes = [c.strip() for c in raw.replace(";", ",").split(",") if c.strip() in HF_ALL_25_LANGS or c.strip() == "ref2va"]
        if codes:
            return codes
    if languages == "hf:all_25_languages (50k)":
        return list(HF_ALL_25_LANGS)
    preset_map = {
        "all (EN+ZH+PT+ES+RU+JA)": ["en", "zh", "pt", "es", "ru", "ja"],
        "en_zh (English + Chinese)": ["en", "zh"],
        "en_only": ["en"],
        "zh_only": ["zh"],
        "pt_en (Portuguese + English)": ["pt", "en"],
        "es_en (Spanish + English)": ["es", "en"],
        "ru_en (Russian + English)": ["ru", "en"],
        "ja_en (Japanese + English)": ["ja", "en"],
    }
    return preset_map.get(languages, ["en", "zh", "pt", "es", "ru", "ja"])


def _load_hf_multilang_precached_targets(
    num_prompts: int,
    languages: str,
    hf_languages: str = "",
    dataset_repo: str = HF_CALIBRATION_DATASET,
) -> Tuple[List[str], List[torch.Tensor], Dict[str, int], List[str]]:
    """Returns (prompts, targets, prompts_per_language, skipped_languages).

    Load pre-computed Qwen3-VL-32B Layer-50 (5120d) targets for ANY of the 25 languages (zero 32B VRAM!)."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    repo = (dataset_repo or HF_CALIBRATION_DATASET).strip()
    codes = _resolve_precached_lang_codes(languages, hf_languages)
    per_lang_cap = max(20, (int(num_prompts) + len(codes) - 1) // len(codes))
    per_lang_items: List[List[Tuple[str, torch.Tensor]]] = []
    used_codes: List[str] = []
    print(
        f"[Plato's Key Calibrate] target_clip not connected -> downloading pre-cached H3 32B targets for "
        f"{len(codes)} language(s) ({','.join(codes)}) from {repo} (zero 32B VRAM!)...",
        flush=True,
    )
    for code in codes:
        try:
            rec_p = hf_hub_download(repo, f"precached_h3_32b/text_{code}.jsonl", repo_type="dataset")
            emb_p = hf_hub_download(repo, f"precached_h3_32b/text_{code}.safetensors", repo_type="dataset")
            sd = load_file(emb_p)
            embeds = sd["prompt_embeds"]
            items: List[Tuple[str, torch.Tensor]] = []
            with open(rec_p, encoding="utf-8") as f:
                for line in f:
                    if len(items) >= per_lang_cap:
                        break
                    rec = json.loads(line)
                    ptxt = (rec.get("prompt") or "").strip()
                    ts, te = int(rec["token_start"]), int(rec["token_end"])
                    if ptxt and te > ts:
                        items.append((ptxt, embeds[ts:te].to(torch.float16).cpu()))
            del sd, embeds
            gc.collect()
            if items:
                per_lang_items.append(items)
                used_codes.append(code)
        except Exception as e:
            print(f"[Plato's Key Calibrate] Pre-cached '{code}' unavailable ({e}), skipping.", flush=True)

    prompts: List[str] = []
    y_list: List[torch.Tensor] = []
    counts: Dict[str, int] = {c: 0 for c in used_codes}
    if per_lang_items:
        max_len = max(len(lst) for lst in per_lang_items)
        for i in range(max_len):
            for code, lst in zip(used_codes, per_lang_items):
                if i < len(lst) and len(prompts) < num_prompts:
                    prompts.append(lst[i][0])
                    y_list.append(lst[i][1])
                    counts[code] += 1
    skipped = [c for c in codes if c not in used_codes]
    return prompts, y_list, counts, skipped


def _load_hf_precached_vision_targets(max_images: int, dataset_repo: str = HF_CALIBRATION_DATASET) -> Tuple[List[Dict[str, Any]], List[List[torch.Tensor]]]:
    """Load pre-computed Qwen3-VL-32B Layer-50 vision blocks + matching images from HF calibration dataset."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from PIL import Image as _PILImage
    import numpy as _np

    repo = (dataset_repo or HF_CALIBRATION_DATASET).strip()
    vis_dir = _download_hf_vision_refs(repo)
    rec_p = hf_hub_download(repo, "precached_h3_32b/vision_refs_250.jsonl", repo_type="dataset")
    emb_p = hf_hub_download(repo, "precached_h3_32b/vision_refs_250.safetensors", repo_type="dataset")
    sd = load_file(emb_p)
    v_emb = sd["vision_embeds"]

    samples: List[Dict[str, Any]] = []
    y_blocks_list: List[List[torch.Tensor]] = []
    img_count = 0
    with open(rec_p, encoding="utf-8") as f:
        for line in f:
            if img_count >= max_images:
                break
            rec = json.loads(line)
            img_names = rec.get("images") or []
            spans = rec.get("spans") or []
            if len(img_names) != len(spans) or not img_names:
                continue
            pils, tensors, yblks = [], [], []
            ok = True
            for fn, (ts, te) in zip(img_names, spans):
                ip = vis_dir / fn
                if not ip.is_file():
                    ok = False
                    break
                im = _PILImage.open(ip).convert("RGB")
                w, h = im.size
                sc = min(512.0 / max(w, h), 1.0)
                nw, nh = max(64, int(round(w * sc / 32.0)) * 32), max(64, int(round(h * sc / 32.0)) * 32)
                if (nw, nh) != (w, h):
                    im = im.resize((nw, nh), _PILImage.Resampling.BICUBIC)
                pils.append(im)
                tensors.append(torch.from_numpy(_np.array(im, dtype=_np.float32) / 255.0).unsqueeze(0))
                yblks.append(v_emb[int(ts) : int(te)].to(torch.float16).cpu())
            if ok and pils:
                samples.append({"prompt": rec["prompt"], "pils": pils, "tensors": tensors, "has_txt": True})
                y_blocks_list.append(yblks)
                img_count += len(pils)
    del sd, v_emb
    gc.collect()
    return samples, y_blocks_list


def _load_smd_h3_precached_targets(num_prompts: int) -> Tuple[List[str], List[torch.Tensor]]:
    """Load pre-computed Qwen3-VL-32B Layer 50 (5120d) targets from zjwfufu/SMD-H3-T2VA-100K (no 32B GPU needed!)."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    n_parts = max(1, min(8, (int(num_prompts) + 255) // 256))
    prompts: List[str] = []
    y_list: List[torch.Tensor] = []
    print(
        f"[Plato's Key Calibrate] target_clip not connected -> downloading {n_parts} pre-cached H3 32B part(s) "
        f"from zjwfufu/SMD-H3-T2VA-100K (zero 32B VRAM needed!)...",
        flush=True,
    )
    for pi in range(n_parts):
        part_id = f"{pi:05d}"
        rec_p = hf_hub_download(
            repo_id="zjwfufu/SMD-H3-T2VA-100K",
            filename=f"parts/{part_id}/records.jsonl",
            repo_type="dataset",
        )
        emb_p = hf_hub_download(
            repo_id="zjwfufu/SMD-H3-T2VA-100K",
            filename=f"parts/{part_id}/conditions.safetensors",
            repo_type="dataset",
        )
        sd = load_file(emb_p)
        embeds = sd["prompt_embeds"]  # [N_tok, 5120] bf16
        with open(rec_p, encoding="utf-8") as f:
            for line in f:
                if len(prompts) >= num_prompts:
                    break
                rec = json.loads(line)
                p_txt = (rec.get("prompt") or "").strip()
                ts, te = int(rec["token_start"]), int(rec["token_end"])
                if p_txt and te > ts:
                    prompts.append(p_txt)
                    y_list.append(embeds[ts:te].to(torch.float16).cpu())
        del sd, embeds
        gc.collect()
        if len(prompts) >= num_prompts:
            break
    return prompts, y_list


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


_VISION_FALLBACK_PROMPTS: Tuple[str, ...] = (
    "A cinematic wide shot featuring <Picture 1> in warm golden-hour sunlight, natural motion and realistic depth of field.",
    "Close-up studio portrait of <Picture 1> looking toward the camera with subtle rim lighting and crisp texture.",
    "<Picture 1> moves smoothly through a rain-soaked neon street at night, reflections shimmering on wet asphalt.",
    "Medium tracking shot of <Picture 1> inside a sunlit wooden workshop, dust motes floating in the air.",
    "电影级镜头，<Picture 1>站在微风拂过的海岸边，柔和的夕阳光线照亮画面，景深自然。",
    "特写镜头，柔和室内光下的<Picture 1>，细节清晰，色彩真实自然。",
    "Plano cinematográfico de <Picture 1> em um café iluminado pelo sol da manhã, movimento suave de câmera.",
    "Plano médio de <Picture 1> caminhando por uma praça histórica ao entardecer, luz quente e realista.",
    "Toma cinematográfica de <Picture 1> en una terraza al atardecer con iluminación cálida y enfoque nítido.",
    "Кинематографичный средний план с <Picture 1> при мягком дневном свете, естественная глубина резкости.",
    "柔らかな自然光の中で<Picture 1>を捉えたシネマティックなショット、繊細な質感と自然なボケ味。",
    "Handheld documentary shot of <Picture 1> outdoors on an overcast afternoon, authentic colors and crisp detail.",
)


def _load_vision_samples(img_folder: Path, max_images: int) -> Tuple[List[Dict[str, Any]], int, int]:
    """Load (prompt, images) samples from a folder inside ComfyUI/input/.

    Supports three layouts automatically:
    1. Multi-ref paired `.txt`: `scene.txt` + `scene_1.jpg`, `scene_2.jpg`, ... (`<Picture 1>`, `<Picture 2>`, ...)
    2. 1:1 paired `.txt` (standard Kohya/ComfyUI format): `photo.jpg` + `photo.txt`
    3. Image-only fallback: rotates across diverse multilingual `<Picture 1>` prompts.
    """
    from PIL import Image as _PILImage
    import numpy as _np

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    if not img_folder.is_dir():
        return [], 0, 0

    all_imgs = sorted([p for p in img_folder.iterdir() if p.is_file() and p.suffix.lower() in exts])
    img_by_stem: Dict[str, Path] = {}
    for p in all_imgs:
        img_by_stem.setdefault(p.stem, p)

    used_imgs = set()
    samples_raw: List[Tuple[str, List[Path], bool]] = []
    img_count = 0

    # 1. Multi-ref `.txt` groups: `foo.txt` with `foo_1.<ext>`, `foo_2.<ext>`, ... (and no `foo.<ext>`)
    for txt_p in sorted(img_folder.glob("*.txt")):
        if img_count >= max_images:
            break
        stem = txt_p.stem
        if stem in img_by_stem:
            continue
        group_imgs: List[Path] = []
        for idx in range(1, 10):
            cand = img_by_stem.get(f"{stem}_{idx}")
            if cand is not None and cand not in used_imgs:
                group_imgs.append(cand)
            else:
                break
        if group_imgs and img_count + len(group_imgs) <= max_images:
            try:
                caption = txt_p.read_text(encoding="utf-8", errors="ignore").strip()
            except Exception:
                caption = ""
            if caption:
                if "<Picture 1>" not in caption:
                    refs = " ".join(f"<Picture {k+1}>" for k in range(len(group_imgs)))
                    caption = f"{refs}. {caption}"
                samples_raw.append((caption, group_imgs, True))
                used_imgs.update(group_imgs)
                img_count += len(group_imgs)

    # 2. Single images (1:1 paired `.txt` if present, else diverse multilingual fallback)
    fb_idx = 0
    for ip in all_imgs:
        if img_count >= max_images:
            break
        if ip in used_imgs:
            continue
        txt_p = ip.with_suffix(".txt")
        caption = ""
        has_txt = False
        if txt_p.is_file():
            try:
                caption = txt_p.read_text(encoding="utf-8", errors="ignore").strip()
            except Exception:
                caption = ""
            if caption:
                has_txt = True
                if "<Picture 1>" not in caption:
                    caption = f"<Picture 1>. {caption}"
        if not caption:
            caption = _VISION_FALLBACK_PROMPTS[fb_idx % len(_VISION_FALLBACK_PROMPTS)]
            fb_idx += 1
        samples_raw.append((caption, [ip], has_txt))
        used_imgs.add(ip)
        img_count += 1

    loaded: List[Dict[str, Any]] = []
    n_paired, n_total_imgs = 0, 0
    for caption, paths, has_txt in samples_raw:
        pils, tensors = [], []
        for ip in paths:
            try:
                im = _PILImage.open(ip).convert("RGB")
                w, h = im.size
                sc = min(512.0 / max(w, h), 1.0)
                nw, nh = max(64, int(round(w * sc / 32.0)) * 32), max(64, int(round(h * sc / 32.0)) * 32)
                if (nw, nh) != (w, h):
                    im = im.resize((nw, nh), _PILImage.Resampling.BICUBIC)
                pils.append(im)
                tensors.append(torch.from_numpy(_np.array(im, dtype=_np.float32) / 255.0).unsqueeze(0))
            except Exception:
                continue
        if pils:
            loaded.append({"prompt": caption, "pils": pils, "tensors": tensors, "has_txt": has_txt})
            if has_txt:
                n_paired += len(pils)
            n_total_imgs += len(pils)
    return loaded, n_paired, n_total_imgs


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
        # Closed-form optimal global scale s = <Xc R, Yc> / ||Xc R||^2 (original Plato's Key formulation),
        # folded into W so the saved key format (scale tensor = 1) stays unchanged.
        num, den = 0.0, 0.0
        for b0 in range(0, len(X_tr), 8192):
            xr = (X_tr[b0:b0+8192] - dm).to(dev) @ W
            yc = (Y_tr[b0:b0+8192] - tm).to(dev)
            num += float((xr * yc).sum().item())
            den += float(xr.pow(2).sum().item())
        W = W * (num / max(den, 1e-12))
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
    """Build a Plato's Key for any text encoder so it can drive MiniMax-H3 (or another target encoder)."""

    DESCRIPTION = (
        "Builds a Plato's Key: a small .safetensors file that lets ANY text encoder (Gemma, Qwen, Mistral, ...) "
        "stand in for MiniMax-H3's Qwen3-VL-32B.\n\n"
        "Quick start:\n"
        "1. Connect your encoder to 'donor_clip'. Leave 'target_clip' EMPTY (recommended): the node then uses "
        "pre-computed Qwen3-VL-32B targets from our HuggingFace dataset, so the 32B model is never downloaded or run.\n"
        "2. Pick your languages (preset or 'hf_languages').\n"
        "3. Click 'Generate Plato's Key'. The key is saved to models/clip_projections/ and the report shows what was used.\n\n"
        "Technical options (layers, alignment, solver, dataset repo, custom prompts) are under the node's advanced inputs."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        # NOTE: keep input names, types and ORDER stable: saved workflows store widget values by position.
        return {
            "required": {
                "donor_clip": (
                    "CLIP",
                    {
                        "tooltip": "The encoder you want to use with H3. Load it with CLIPLoader, or with "
                        "'Plato's Key Load Any HF Text Encoder' set to '(none - raw unpatched)'.",
                    },
                ),
                "num_prompts": (
                    "INT",
                    {
                        "default": 1000,
                        "min": 50,
                        "max": 6250,
                        "step": 50,
                        "tooltip": "How many prompts to calibrate on, split evenly across the selected languages "
                        "(10% held out to measure quality). 1000 (default) gives a key worth using; 250 is a quick "
                        "test that runs in ~2-3 minutes but noticeably hurts speech. Each pre-computed language has "
                        "250 prompts, so pick at least num_prompts / 250 languages.",
                    },
                ),
                "languages": (
                    LANGUAGE_PRESETS,
                    {
                        "default": "all (EN+ZH+PT+ES+RU+JA)",
                        "tooltip": "Which languages to calibrate on (quick preset). Calibrate on the languages you "
                        "will actually prompt in. Ignored when 'hf_languages' is filled.",
                    },
                ),
                "multi_layer": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": "Read 5 layers of the encoder instead of only the last one. Keep ON: it gives a "
                        "clearly better key.",
                    },
                ),
                "alignment": (
                    ["auto", "1to1", "char_overlap"],
                    {
                        "default": "auto",
                        "advanced": True,
                        "tooltip": "How encoder tokens are matched to H3 tokens. 'auto' (recommended) uses 1:1 when "
                        "both share the same tokenizer (Qwen family) and character overlap otherwise (Gemma, Mistral, ...).",
                    },
                ),
                "method": (
                    ["ridge", "procrustes"],
                    {
                        "default": "ridge",
                        "advanced": True,
                        "tooltip": "'ridge' (recommended): flexible linear map, works best for H3. 'procrustes': "
                        "rotation + one global scale (the original Plato's Key formulation); usually much worse "
                        "on H3 because its conditioning space is very anisotropic.",
                    },
                ),
                "output_filename": (
                    "STRING",
                    {
                        "default": "auto",
                        "multiline": False,
                        "tooltip": "File name for the key. 'auto' picks a descriptive name. Saved to "
                        "ComfyUI/models/clip_projections/, ready for 'Plato's Key Patch CLIP'.",
                    },
                ),
            },
            "optional": {
                "target_clip": (
                    "CLIP",
                    {
                        "tooltip": "Leave EMPTY (recommended for H3): pre-computed Qwen3-VL-32B targets are "
                        "downloaded instead, no 32B model needed. Connect an encoder only to calibrate against a "
                        "different target, or to use your own prompts/images.",
                    },
                ),
                "vision_image_folder": (
                    "STRING",
                    {
                        "default": "hf:vision_refs",
                        "multiline": False,
                        "tooltip": "Reference-image support (Ref2VA / keyframes), experimental. "
                        "'hf:vision_refs' = use our pre-computed image set (works without target_clip). "
                        "Empty = text-only key. A local folder path (photo.jpg + photo.txt, or scene_1.jpg + "
                        "scene_2.jpg + scene.txt) requires target_clip.",
                    },
                ),
                "max_vision_images": (
                    "INT",
                    {
                        "default": 80,
                        "min": 16,
                        "max": 300,
                        "step": 16,
                        "advanced": True,
                        "tooltip": "Maximum number of reference images used for the vision part.",
                    },
                ),
                "hf_dataset_repo": (
                    "STRING",
                    {
                        "default": HF_CALIBRATION_DATASET,
                        "multiline": False,
                        "advanced": True,
                        "tooltip": "HuggingFace dataset with prompts and pre-computed targets. Keep the default "
                        "unless you have your own compatible dataset.",
                    },
                ),
                "hf_languages": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Exact language codes, comma-separated (overrides the preset), e.g. 'en, pt, ko' "
                        "or 'all'. Available: en, zh, es, pt, fr, de, ja, ko, ru, ar, hi, it, tr, pl, vi, th, id, nl, "
                        "uk, sv, fa, he, cs, ro, ms. Add 'ref2va' for real Ref2VA instruction prompts.",
                    },
                ),
                "custom_prompts_file": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "advanced": True,
                        "tooltip": "Optional: path to your own prompts (.txt one per line, .jsonl, or a folder of "
                        ".txt). Requires target_clip.",
                    },
                ),
                "custom_prompts": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "advanced": True,
                        "tooltip": "Optional: extra prompts typed here, one per line. Requires target_clip.",
                    },
                ),
                "inject_token0_sink": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "advanced": True,
                        "tooltip": "Restore H3's fixed first-token vector on the returned CLIP. Keep ON: it prevents "
                        "clipped first words in speech.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("CLIP", "STRING", "STRING")
    RETURN_NAMES = ("patched_clip", "metrics_report", "key_path")
    FUNCTION = "calibrate"
    OUTPUT_NODE = True
    CATEGORY = "conditioning/platos_key"

    def calibrate(
        self,
        donor_clip: Any,
        num_prompts: int = 1000,
        languages: str = "all (EN+ZH+PT+ES+RU+JA)",
        multi_layer: bool = True,
        alignment: str = "auto",
        method: str = "ridge",
        output_filename: str = "auto",
        target_clip: Any = None,
        vision_image_folder: str = "hf:vision_refs",
        max_vision_images: int = 80,
        hf_dataset_repo: str = HF_CALIBRATION_DATASET,
        hf_languages: str = "",
        custom_prompts_file: str = "",
        custom_prompts: str = "",
        inject_token0_sink: bool = True,
    ) -> Tuple[Any, str, str]:
        from .nodes import (
            PlatosKeyPatchCLIP,
            _char_overlap_matrix,
            _extract_donor_offsets,
        )

        t_start = time.time()
        donor_label = _guess_clip_label(donor_clip, "donor")
        ds_repo = (hf_dataset_repo or HF_CALIBRATION_DATASET).strip()

        # 1. Extract target hidden states (live target_clip OR pre-cached H3 32B targets from hf_dataset_repo!)
        y_list: List[torch.Tensor] = []
        y_offsets: List[Optional[List[Tuple[int, int]]]] = []
        notes: List[str] = []
        lang_counts: Dict[str, int] = {}
        if target_clip is None:
            data_source = f"pre-computed Qwen3-VL-32B targets from {ds_repo} (no 32B model loaded)"
            if (custom_prompts or "").strip() or (custom_prompts_file or "").strip():
                notes.append("custom_prompts / custom_prompts_file were IGNORED: they need a connected target_clip.")
            if ds_repo.lower() == "zjwfufu/smd-h3-t2va-100k":
                prompts, y_list = _load_smd_h3_precached_targets(int(num_prompts))
                target_label = "minimax_h3_32b_smd"
                languages = "smd_h3_precached"
            else:
                prompts, y_list, lang_counts, skipped_codes = _load_hf_multilang_precached_targets(
                    int(num_prompts), languages=languages, hf_languages=hf_languages, dataset_repo=ds_repo
                )
                used_codes = list(lang_counts.keys())
                if skipped_codes:
                    notes.append(f"Languages requested but unavailable (skipped): {', '.join(skipped_codes)}.")
                if len(prompts) < 20:
                    notes.append("Too few pre-computed prompts found; fell back to the SMD T2VA (English) set.")
                    lang_counts = {}
                    prompts, y_list = _load_smd_h3_precached_targets(int(num_prompts))
                    target_label = "minimax_h3_32b_smd"
                    languages = "smd_h3_precached"
                else:
                    target_label = "minimax_h3_32b"
                    languages = f"precached({','.join(used_codes[:6])}{'...' if len(used_codes) > 6 else ''})"
            # Compute Qwen3 target char offsets when available so cross-family donors (Gemma 4, etc.) use exact Char-Overlap A@H!
            from .nodes import _get_qwen_target_tokenizer as _get_qwen3_tokenizer
            q3_tok = _get_qwen3_tokenizer()
            if q3_tok is not None:
                y_offsets = []
                for p in prompts:
                    try:
                        enc_q = q3_tok(p, return_offsets_mapping=True, add_special_tokens=False)
                        y_offsets.append([(int(s), int(e)) for s, e in enc_q["offset_mapping"]])
                    except Exception:
                        y_offsets.append(None)
            else:
                y_offsets = [None] * len(prompts)
        else:
            data_source = "live target_clip (prompts encoded by the connected target encoder)"
            prompts = build_calibration_prompts(
                num_prompts=int(num_prompts),
                language_preset=languages,
                custom_prompts=custom_prompts,
                seed=42,
                hf_languages=hf_languages,
                custom_prompts_file=custom_prompts_file,
                hf_dataset_repo=ds_repo,
            )
            target_label = _guess_clip_label(target_clip, "target")
            print(f"[Plato's Key Calibrate] Starting {donor_label} -> {target_label} on {len(prompts)} prompts ({languages})...", flush=True)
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
            _unload_vram()

        n_total = len(prompts)
        n_val = max(10, min(60, n_total // 10))
        # Validation = a fixed-seed random subset, so grouped prompt files (by language/topic/source)
        # don't end up entirely in validation.
        _g = torch.Generator().manual_seed(1234)
        val_idx = set(torch.randperm(n_total, generator=_g)[:n_val].tolist())
        d_target = int(y_list[0].shape[-1])
        t_tgt = time.time() - t_start
        print(f"[Plato's Key Calibrate] Target ready ({n_total} prompts, d_target={d_target}) in {t_tgt:.1f}s.", flush=True)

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
        n_interp = 0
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
                n_interp += 1
                xa = F.interpolate(xi.T.unsqueeze(0), size=yi.shape[0], mode="linear", align_corners=False).squeeze(0).T
            used_prompts += 1
            # Skip token 0 if target is 5120-dim H3 (token 0 is the rms~224 Attention Sink)
            if d_target == 5120 and yi.shape[0] > 2 and float(yi[0].pow(2).mean().sqrt().item()) > 80.0:
                xa, yi = xa[1:], yi[1:]
            if i in val_idx:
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

        # 4. Optional W_vision calibration from a folder path (absolute, ComfyUI/input/ subfolder, or 'hf:vision_refs')
        vis_tensors: Dict[str, torch.Tensor] = {}
        vis_report_line = ""
        vis_arch = ""
        vis_folder_str = (vision_image_folder or "").strip().strip('"').strip("'")
        use_precached_vis = (target_clip is None) and (vis_folder_str.lower() in ("hf:vision_refs", "hf:vision_refs_600"))
        if vis_folder_str and vis_folder_str.lower() not in ("none", "none (text-only)") and target_clip is None and not use_precached_vis:
            vis_report_line = "Vision Key:  skipped (connect target_clip for custom local image folders, or set vision_image_folder='hf:vision_refs' for zero-32B pre-cached vision!)\n"
        elif vis_folder_str and vis_folder_str.lower() not in ("none", "none (text-only)"):
            if use_precached_vis:
                vis_samples, y_vis_blocks = _load_hf_precached_vision_targets(int(max_vision_images), dataset_repo=ds_repo)
                n_vis_imgs = sum(len(s["tensors"]) for s in vis_samples)
                n_paired_txt = n_vis_imgs
                img_folder = _download_hf_vision_refs(ds_repo)
            else:
                inp_root = _get_input_dir()
                if vis_folder_str.lower() in ("hf:vision_refs", "hf:vision_refs_600"):
                    img_folder = _download_hf_vision_refs(ds_repo)
                elif vis_folder_str.lower() in ("input", "input (root)"):
                    img_folder = inp_root
                else:
                    cand_abs = Path(vis_folder_str).expanduser()
                    img_folder = cand_abs if cand_abs.is_dir() else (inp_root / vis_folder_str)
                vis_samples, n_paired_txt, n_vis_imgs = _load_vision_samples(img_folder, int(max_vision_images))
                y_vis_blocks = []
            if n_vis_imgs >= 8 and len(vis_samples) >= 4:
                print(
                    f"[Plato's Key Calibrate] Calibrating W_vision on {n_vis_imgs} images "
                    f"({len(vis_samples)} samples, {n_paired_txt} paired .txt / {n_vis_imgs - n_paired_txt} fallback, "
                    f"{'pre-cached 32B' if use_precached_vis else 'live target'}) from {img_folder}...",
                    flush=True,
                )

                # Extract target vision tokens (skip if already loaded from pre-cached 32B!)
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

                if not use_precached_vis:
                    y_vis_blocks = []
                    cap_t, hs_t = _hook_ei(getattr(target_clip, "cond_stage_model", None))
                    with torch.inference_mode():
                        for sample in vis_samples:
                            cap_t[0] = []
                            t_list = sample["tensors"]
                            t_tpl = "".join(
                                f"<Picture {k+1}>: <|vision_start|><|image_pad|><|vision_end|>"
                                for k in range(len(t_list))
                            ) + "{}"
                            toks_v = target_clip.tokenize(sample["prompt"], llama_template=t_tpl, images=t_list)
                            c_v = target_clip.encode_from_tokens_scheduled(toks_v)[0][0]
                            if c_v.ndim == 4:
                                c_v = c_v[:, -1]
                            ei_v = [e for e in cap_t[0] if e.get("type") == "image"]
                            if len(ei_v) == len(t_list):
                                blocks = [
                                    c_v[0, max(0, e["index"] - 1) : e["index"] + e["size"] + 1].to(torch.float16).cpu()
                                    for e in ei_v
                                ]
                                y_vis_blocks.append(blocks)
                            else:
                                y_vis_blocks.append(None)
                    for hk in hs_t:
                        hk.remove()
                    _unload_vram()

                # Detect Gemma 4 vs Qwen vision on donor
                d_csm = getattr(donor_clip, "cond_stage_model", None)
                is_gemma4_v = d_csm is not None and hasattr(d_csm, "modules") and any(hasattr(m, "vision_model") for m in d_csm.modules())
                vis_arch = "gemma4" if is_gemma4_v else "qwen"

                x_vis_tr, y_vis_tr, x_vis_va, y_vis_va = [], [], [], []
                vis_start_sinks: List[torch.Tensor] = []
                n_vval = max(2, len(vis_samples) // 8)
                cap_d, hs_d = _hook_ei(d_csm)
                with torch.inference_mode(), _set_clip_layer_mode(donor_clip, all_layers=bool(multi_layer)):
                    for idx_s, sample in enumerate(vis_samples):
                        y_blocks = y_vis_blocks[idx_s]
                        if not y_blocks:
                            continue
                        cap_d[0] = []
                        t_list = sample["tensors"]
                        p_list = sample["pils"]
                        if is_gemma4_v:
                            d_tpl = "".join(f"<Picture {k+1}>: <|image><|image|><image|>" for k in range(len(t_list))) + "{}"
                        else:
                            d_tpl = "".join(f"<Picture {k+1}>: <|vision_start|><|image_pad|><|vision_end|>" for k in range(len(t_list))) + "{}"
                        kw_d = {"llama_template": d_tpl, "images": t_list}
                        if is_gemma4_v:
                            kw_d["skip_template"] = False
                        toks_d = donor_clip.tokenize(sample["prompt"], **kw_d)
                        h_d = donor_clip.encode_from_tokens_scheduled(toks_d)[0][0]
                        ei_d = [e for e in cap_d[0] if e.get("type") == "image"]
                        if len(ei_d) != len(y_blocks):
                            continue
                        h_cat_d = torch.cat([h_d[0, li] for li in donor_layers], dim=-1).float() if (h_d.ndim == 4 and donor_layers) else h_d[0].float()
                        for im_p, ed, yb in zip(p_list, ei_d, y_blocks):
                            s_d, sz_d = ed["index"], ed["size"]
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
                            if yb_f.shape[0] > 0 and float(yb_f[0].pow(2).mean().sqrt().item()) >= 40.0:
                                vis_start_sinks.append(yb_f[0].cpu())
                            ok_v = yb_f.pow(2).mean(-1).sqrt() < 40.0
                            xb, yb_f = xb[ok_v].cpu(), yb_f[ok_v].cpu()
                            if idx_s < n_vval:
                                x_vis_va.append(xb)
                                y_vis_va.append(yb_f)
                            else:
                                x_vis_tr.append(xb)
                                y_vis_tr.append(yb_f)
                for hk in hs_d:
                    hk.remove()
                _unload_vram()

                if x_vis_tr and x_vis_va:
                    Xv_tr, Yv_tr = torch.cat(x_vis_tr, 0), torch.cat(y_vis_tr, 0)
                    Xv_va, Yv_va = torch.cat(x_vis_va, 0), torch.cat(y_vis_va, 0)
                    Wv, dmv, tmv, vr2, vcos, vlam, _, _ = _solve_ridge_auto(
                        Xv_tr, Yv_tr, Xv_va, Yv_va, method="ridge",
                        lambdas=(10.0, 100.0, 1000.0, 10000.0, 50000.0, 150000.0, 500000.0),
                    )
                    v_mean_cos = float(F.cosine_similarity(tmv.float().expand_as(Yv_va.float()), Yv_va.float(), dim=-1).mean().item())
                    vis_tensors = {
                        "vision_R": Wv.to(torch.float16).contiguous(),
                        "vision_donor_mean": dmv.to(torch.float16).contiguous(),
                        "vision_target_mean": tmv.to(torch.float16).contiguous(),
                    }
                    if vis_start_sinks:
                        vis_tensors["vision_start_sink"] = torch.stack(vis_start_sinks, dim=0).mean(dim=0).to(torch.float16).contiguous()
                    vis_report_line = (
                        f"Vision Key:  W_vision ({vis_arch}, {n_vis_imgs} imgs: {n_paired_txt} paired .txt / {n_vis_imgs - n_paired_txt} fallback) "
                        f"| Val Vision Cos={vcos*100:.2f}% (mean baseline={v_mean_cos*100:.2f}%) | R²={vr2:.4f}\n"
                    )
            else:
                vis_report_line = f"Vision Key:  skipped (found {n_vis_imgs} images in '{vision_image_folder}'; need >= 8)\n"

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
            "platos_key_version": "0.5.9",
            "data_source": "precached" if target_clip is None else "live_target",
            "languages_used": json.dumps(lang_counts) if lang_counts else languages,
            "val_split": "random_seed1234",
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
        if n_interp:
            notes.append(
                f"{n_interp}/{used_prompts} prompts had no token offsets and used rough sequence interpolation; "
                "the key may be less precise for this encoder."
            )
        if use_char_ov:
            notes.append("Different tokenizer than the target: character-overlap alignment was used (normal for Gemma, Mistral, ...).")
        if lang_counts:
            lang_line = ", ".join(f"{c}={n}" for c, n in lang_counts.items())
        else:
            lang_line = str(languages)
        vis_line = vis_report_line.strip().replace("Vision Key:", "").strip() or "not calibrated (text-only key)"
        sep = "-" * 52
        report = (
            f"=== Plato's Key ready ({elapsed:.0f}s) ===\n"
            f"File:        {out_path.name}\n"
            f"Folder:      {out_path.parent}\n"
            f"Use it with: Plato's Key Patch CLIP (pick this file in key_file)\n"
            f"{sep}\n"
            f"DATA USED\n"
            f"Source:      {data_source}\n"
            f"Prompts:     {used_prompts} total ({len(X_tr):,} train / {len(X_va):,} validation tokens)\n"
            f"Per lang:    {lang_line}\n"
            f"{sep}\n"
            f"TEXT KEY\n"
            f"Encoder:     {donor_label} ({d_donor}d, layers {donor_layers if donor_layers is not None else 'last'})\n"
            f"Target:      {target_label} ({d_target}d)\n"
            f"Alignment:   {'character overlap' if use_char_ov else '1:1 tokens'} ({exact_matches}/{n_total} prompts with identical length)\n"
            f"Solver:      {method}{f' (lambda={best_lam:.0f})' if method == 'ridge' else ''}\n"
            f"Fit (val):   cosine {val_cos * 100:.2f}% | R² {val_r2:.4f} | RMS {p_rms:.2f} vs {y_rms:.2f}\n"
            f"{sep}\n"
            f"VISION KEY (experimental)\n"
            f"Status:      {vis_line}\n"
            f"{sep}\n"
            + ("NOTES\n" + "".join(f"- {n}\n" for n in notes) + f"{sep}\n" if notes else "")
            + "Fit numbers measure how close the embeddings are, not video/speech quality.\n"
            "Always check with a real generation (e.g. a prompt with quoted dialogue).\n"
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
        return {
            "ui": {"report": [report], "key_path": [str(out_path)]},
            "result": (patched_clip, report, str(out_path)),
        }
