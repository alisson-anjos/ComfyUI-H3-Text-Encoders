import gc, json, os, shutil, sys, time
from pathlib import Path
import torch, torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModelForImageTextToText, AutoProcessor

os.environ["HF_HOME"] = "/workspace/hf_cache"
import importlib.util
_spec = importlib.util.spec_from_file_location("pk_pkg", "/workspace/ComfyUI-H3-Text-Encoders/__init__.py", submodule_search_locations=["/workspace/ComfyUI-H3-Text-Encoders"])
_pkg = importlib.util.module_from_spec(_spec); sys.modules["pk_pkg"] = _pkg; _spec.loader.exec_module(_pkg)
from pk_pkg.nodes import _load_te_lora_pairs, _apply_te_lora_hooks, get_cached_key

OUT = Path("/workspace/vision_calib")
IMG_DIR = OUT / "imgs"
manifest = json.loads((OUT / "manifest.json").read_text())
targets = torch.load(OUT / "targets_32b.pt", map_location="cpu", weights_only=False)
api = HfApi()

# Remaining 2 Qwen models (3.8 27B, 3.5 4B, 3.5 9B already LIVE on HF!)
QWEN_MODELS = [
    ("qwen3.5_2b",   "Qwen/Qwen3.5-2B",   "qwen3.5/minimax_h3_32b_pk_lora_qwen3.5_2b.safetensors",   "qwen3.5/minimax_h3_32b_pk_lora_vision_qwen3.5_2b.safetensors"),
    ("qwen3.5_0.8b", "Qwen/Qwen3.5-0.8B", "qwen3.5/minimax_h3_32b_pk_lora_qwen3.5_0.8b.safetensors", "qwen3.5/minimax_h3_32b_pk_lora_vision_qwen3.5_0.8b.safetensors"),
]

def run_ridge_and_upload(tag, hf_key, hf_out, x_tr_list, y_tr_list, x_va_list, y_va_list, key_p, vision_arch="qwen"):
    X_tr = torch.cat(x_tr_list, 0).float()
    Y_tr = torch.cat(y_tr_list, 0).float()
    X_va = torch.cat(x_va_list, 0).float()
    Y_va = torch.cat(y_va_list, 0).float()
    tr_ok = Y_tr.pow(2).mean(-1).sqrt() < 40.0
    va_ok = Y_va.pow(2).mean(-1).sqrt() < 40.0
    X_tr, Y_tr = X_tr[tr_ok], Y_tr[tr_ok]
    X_va, Y_va = X_va[va_ok], Y_va[va_ok]
    print(f"  [{tag}] Fitting Ridge on {len(X_tr):,} train / {len(X_va):,} val tokens (d_in={X_tr.shape[1]})...", flush=True)

    dev = torch.device("cuda")
    dm, tm = X_tr.mean(0, keepdim=True), Y_tr.mean(0, keepdim=True)
    d_in = X_tr.shape[1]
    XtX = torch.zeros((d_in, d_in), dtype=torch.float64, device=dev)
    XtY = torch.zeros((d_in, 5120), dtype=torch.float64, device=dev)
    for b0 in range(0, len(X_tr), 16384):
        xc = (X_tr[b0:b0+16384] - dm).to(dev)
        yc = (Y_tr[b0:b0+16384] - tm).to(dev)
        XtX += (xc.T @ xc).double()
        XtY += (xc.T @ yc).double()
    torch.cuda.empty_cache()

    Xva_c, Yva_g, tm_g = (X_va - dm).to(dev), Y_va.to(dev), tm.to(dev)
    ss_tot = ((Yva_g - Yva_g.mean(0, keepdim=True)) ** 2).sum().item()

    best = None
    for lam in (10000.0, 50000.0, 150000.0, 400000.0, 1000000.0, 3000000.0):
        A = XtX.clone(); A.diagonal().add_(lam)
        W = torch.cholesky_solve(XtY, torch.linalg.cholesky(A)).float()
        pred = Xva_c @ W + tm_g
        cos = F.cosine_similarity(pred, Yva_g, dim=-1)
        r2 = 1.0 - ((pred - Yva_g) ** 2).sum().item() / ss_tot
        print(f"  [{tag}] lam={lam:9.0f} | Val Vision Cos={cos.mean():.4f} (p10={cos.quantile(0.1):.4f}) | R2={r2:.4f} | rms={pred.pow(2).mean().sqrt():.2f} vs {Yva_g.pow(2).mean().sqrt():.2f}", flush=True)
        if best is None or r2 > best[0]:
            best = (r2, cos.mean().item(), lam, W.cpu())

    r2, cos_m, lam, W_best = best
    tensors, meta = {}, {}
    with safe_open(str(key_p), framework="pt", device="cpu") as sf:
        meta.update(sf.metadata() or {})
        for k in sf.keys():
            tensors[k] = sf.get_tensor(k).contiguous()
    tensors["vision_R"] = W_best.to(torch.float16).contiguous()
    tensors["vision_donor_mean"] = dm.squeeze(0).to(torch.float16).contiguous()
    tensors["vision_target_mean"] = tm.squeeze(0).to(torch.float16).contiguous()
    meta["has_vision_proj"] = "true"
    meta["vision_arch"] = vision_arch
    meta["vision_calib_prompts"] = str(len(manifest))
    meta["vision_calib_tokens"] = str(len(X_tr))
    meta["val_vision_r2"] = f"{r2:.5f}"
    meta["val_vision_cos"] = f"{cos_m:.5f}"

    out_p = OUT / Path(hf_out).name
    save_file(tensors, str(out_p), metadata=meta)
    print(f"  Uploading {hf_out} ({out_p.stat().st_size/1e6:.1f} MB) to HF...", flush=True)
    info = api.upload_file(
        path_or_fileobj=str(out_p),
        path_in_repo=hf_out,
        repo_id="Alissonerdx/TE-PK-Minimax-H3",
        repo_type="model",
        commit_message=f"v0.4.2: Multi-image (1-9) multilingual W_vision for {tag} (Val Cos={cos_m:.4f}, R2={r2:.4f})",
    )
    print(f"  LIVE ON HF: {hf_out} | Best R2={r2:.4f}, Cos={cos_m:.4f}", flush=True)
    del XtX, XtY, Xva_c, Yva_g; torch.cuda.empty_cache()

for tag, model_id, hf_key, hf_out in QWEN_MODELS:
    print(f"\n==================== {tag} ({model_id}) ====================", flush=True)
    t0 = time.time()
    key_p = Path(hf_hub_download("Alissonerdx/TE-PK-Minimax-H3", hf_key))
    key = get_cached_key(key_p)
    lora_pairs, lora_scale = _load_te_lora_pairs(key_p)
    layers = [int(v) for v in json.loads(key.metadata["donor_layers"])]
    print(f"  donor_layers={layers}, te_lora={len(lora_pairs)} pairs", flush=True)

    proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    tok = proc.tokenizer
    VS_ID = tok.convert_tokens_to_ids("<|vision_start|>")
    VE_ID = tok.convert_tokens_to_ids("<|vision_end|>")
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", low_cpu_mem_usage=True, trust_remote_code=True
    )
    model.eval()
    lm = model.model.language_model

    # Capture exact unnormalized hidden states matching ComfyUI's layer indexing:
    # index 0 = embeddings (input to layer 0), index k (k>0) = output of layer k-1, negative idx = len+1+idx
    n_lm = len(lm.layers)
    norm_idx = [(li if li >= 0 else n_lm + 1 + li) for li in layers]
    need_emb = (0 in norm_idx)
    layer_hooks_map = {}
    cap = {}
    handles = []
    if need_emb:
        def _l0_pre(_m, inp):
            cap[0] = inp[0]
        handles.append(lm.layers[0].register_forward_pre_hook(_l0_pre))
    for ni in set(norm_idx):
        if ni > 0:
            l_i = ni - 1
            def _mk(k_id):
                def _hk(_m, _in, out):
                    cap[k_id] = out[0] if isinstance(out, tuple) else out
                return _hk
            handles.append(lm.layers[l_i].register_forward_hook(_mk(ni)))

    lora_pairs_gpu = {k: (a.to("cuda", dtype=torch.bfloat16), b.to("cuda", dtype=torch.bfloat16)) for k, (a, b) in lora_pairs.items()}
    x_tr, y_tr, x_va, y_va = [], [], [], []
    with torch.inference_mode(), _apply_te_lora_hooks(lm, lora_pairs_gpu, lora_scale):
        for i, item in enumerate(manifest):
            pil_imgs = [Image.open(IMG_DIR / fn).convert("RGB") for fn in item["images"]]
            prefix = "".join(f"<Picture {k+1}>: <|vision_start|><|image_pad|><|vision_end|>" for k in range(len(pil_imgs)))
            full_text = prefix + item["prompt"]
            inputs = proc(text=[full_text], images=pil_imgs, return_tensors="pt", padding=False, do_resize=False)
            ids = inputs["input_ids"][0].tolist()
            vs_pos = [idx for idx, tid in enumerate(ids) if tid == VS_ID]
            ve_pos = [idx for idx, tid in enumerate(ids) if tid == VE_ID]
            assert len(vs_pos) == len(pil_imgs), f"{tag} prompt {i}: vs={vs_pos}"

            inputs_gpu = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            cap.clear()
            _ = model.model(**inputs_gpu, use_cache=False)

            h_cat = torch.cat([cap[ni][0] for ni in norm_idx], dim=-1)  # [T, D_in]
            tgt_blocks = targets[i]["blocks"]
            for k, (s, e) in enumerate(zip(vs_pos, ve_pos)):
                blk_x = h_cat[s : e + 1].to(torch.float16).cpu()
                blk_y = tgt_blocks[k]
                assert blk_x.shape[0] == blk_y.shape[0], f"{tag} prompt {i} img {k}: {blk_x.shape[0]} vs {blk_y.shape[0]}"
                if item["split"] == "val":
                    x_va.append(blk_x); y_va.append(blk_y)
                else:
                    x_tr.append(blk_x); y_tr.append(blk_y)
            if (i + 1) % 100 == 0 or (i + 1) == len(manifest):
                print(f"  [{tag}] extracted {i+1}/{len(manifest)} ({time.time()-t0:.1f}s)", flush=True)

    for h in handles:
        h.remove()
    del model, proc; gc.collect(); torch.cuda.empty_cache()
    run_ridge_and_upload(tag, hf_key, hf_out, x_tr, y_tr, x_va, y_va, key_p, vision_arch="qwen")
    # Clean base model + xet cache to keep disk free
    slug = model_id.replace("/", "--")
    for p in Path("/workspace/hf_cache/hub").glob(f"models--{slug}*"):
        shutil.rmtree(p, ignore_errors=True)
    shutil.rmtree("/workspace/hf_cache/xet", ignore_errors=True)
    shutil.rmtree("/workspace/hf_cache/hub/.xet", ignore_errors=True)
    print(f"  Finished {tag} in {time.time()-t0:.1f}s!", flush=True)
