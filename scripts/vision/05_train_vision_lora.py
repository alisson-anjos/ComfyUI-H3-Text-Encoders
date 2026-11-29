import gc, json, math, os, random, shutil, sys, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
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

def _get_aspect_ratio_preserving_size(height, width, patch_size, max_patches, pooling_kernel_size):
    target_px = max_patches * patch_size ** 2
    factor = math.sqrt(target_px / (height * width))
    side_mult = pooling_kernel_size * patch_size
    th = math.floor(factor * height / side_mult) * side_mult
    tw = math.floor(factor * width / side_mult) * side_mult
    max_side = (max_patches // pooling_kernel_size ** 2) * side_mult
    if th == 0:
        th, tw = side_mult, min(math.floor(width / height) * side_mult, max_side)
    elif tw == 0:
        tw, th = side_mult, min(math.floor(height / width) * side_mult, max_side)
    return th, tw

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        in_f, out_f = base.in_features, base.out_features
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((rank, in_f), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(dtype=out.dtype)

def inject_vision_lora(model, family: str, rank: int = 16, alpha: float = 16.0):
    """Wrap Vision Tower linear layers with Rank-16 LoRA and return dict {canonical_suffix: LoRALinear}."""
    wrapped = {}
    if family == "qwen":
        vis_root = model.model.visual
        for name, mod in list(vis_root.named_modules()):
            if isinstance(mod, nn.Linear) and any(k in name for k in ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2", "merger.linear_fc1", "merger.linear_fc2")):
                parent_name, attr = name.rsplit(".", 1) if "." in name else ("", name)
                parent = vis_root.get_submodule(parent_name) if parent_name else vis_root
                lmod = LoRALinear(mod, rank=rank, alpha=alpha)
                setattr(parent, attr, lmod)
                wrapped[f"visual.{name}"] = lmod
    elif family == "gemma4":
        vis_root = model.model.vision_tower
        for name, mod in list(vis_root.named_modules()):
            if isinstance(mod, nn.Linear) and "encoder.layers." in name and any(k in name for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
                parent_name, attr = name.rsplit(".", 1)
                parent = vis_root.get_submodule(parent_name)
                lmod = LoRALinear(mod, rank=rank, alpha=alpha)
                setattr(parent, attr, lmod)
                # Canonical suffix starting at encoder.layers.* matches both vision_tower.* (HF) and vision_model.* (ComfyUI)!
                suf = name[name.index("encoder.layers."):]
                wrapped[suf] = lmod
        mmp = getattr(model.model, "multi_modal_projector", None)
        if mmp is not None:
            for name, mod in list(mmp.named_modules()):
                if isinstance(mod, nn.Linear):
                    parent_name, attr = name.rsplit(".", 1) if "." in name else ("", name)
                    parent = mmp.get_submodule(parent_name) if parent_name else mmp
                    lmod = LoRALinear(mod, rank=rank, alpha=alpha)
                    setattr(parent, attr, lmod)
                    wrapped[f"multi_modal_projector.{name}"] = lmod
    return wrapped

# Remaining 3 large models (all 6 others already LIVE on HF!)
MODELS = [
    ("qwen3.8_27b",    "qwen",   "Qwen/Qwen3.8-27B",         "qwen3.8/minimax_h3_32b_pk_lora_vision_qwen3.8_27b.safetensors"),
    ("gemma4_31b",     "gemma4", "google/gemma-4-31B-it",    "gemma4/minimax_h3_32b_pk_lora_vision_gemma4_31b.safetensors"),
    ("gemma4_26b_a4b", "gemma4", "google/gemma-4-26B-A4B-it","gemma4/minimax_h3_32b_pk_lora_vision_gemma4_26b_a4b.safetensors"),
]

RANK = 16
ALPHA = 16.0
EPOCHS = 3
GRAD_ACCUM = 4
train_idxs = [i for i, x in enumerate(manifest) if x["split"] == "train"]
val_idxs = [i for i, x in enumerate(manifest) if x["split"] == "val"]

# Preload PIL images into RAM (251 GB RAM -> instant!)
pil_cache = {}
for item in manifest:
    for fn in item["images"]:
        if fn not in pil_cache:
            pil_cache[fn] = Image.open(IMG_DIR / fn).convert("RGB")
print(f"Preloaded {len(pil_cache)} images into RAM.", flush=True)

for tag, family, model_id, hf_path in MODELS:
    print(f"\n==================== VIS-LORA: {tag} ({model_id}) ====================", flush=True)
    t0 = time.time()
    key_p = Path(hf_hub_download("Alissonerdx/TE-PK-Minimax-H3", hf_path, force_download=True))
    key = get_cached_key(key_p)
    lora_pairs, lora_scale = _load_te_lora_pairs(key_p)
    layers = [int(v) for v in json.loads(key.metadata["donor_layers"])]
    with safe_open(str(key_p), framework="pt", device="cpu") as sf:
        v_R_init = sf.get_tensor("vision_R").float()
        v_dm = sf.get_tensor("vision_donor_mean").float().to("cuda")
        v_tm_init = sf.get_tensor("vision_target_mean").float()
        orig_meta = dict(sf.metadata() or {})
        orig_tensors = {k: sf.get_tensor(k).contiguous() for k in sf.keys() if not k.startswith("vis_lora.")}
    print(f"  Ridge baseline: R2={orig_meta.get('val_vision_r2')} Cos={orig_meta.get('val_vision_cos')} | layers={layers}", flush=True)

    proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    tok = proc.tokenizer
    if family == "qwen":
        START_ID = tok.convert_tokens_to_ids("<|vision_start|>")
        END_ID = tok.convert_tokens_to_ids("<|vision_end|>")
    else:
        START_ID = tok.convert_tokens_to_ids("<|image>")
        END_ID = tok.convert_tokens_to_ids("<image|>")

    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", low_cpu_mem_usage=True, trust_remote_code=True
    )
    model.eval()
    model.requires_grad_(False)
    lm = model.model.language_model
    # Enable gradient checkpointing on LM so backprop from layer -2 to vision tower uses minimal VRAM!
    if hasattr(lm, "gradient_checkpointing_enable"):
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})

    vis_lora = inject_vision_lora(model, family, rank=RANK, alpha=ALPHA)
    print(f"  Injected Rank-{RANK} Vision LoRA on {len(vis_lora)} linear layers", flush=True)

    W_vis = nn.Parameter(v_R_init.to("cuda"))
    tm_vis = nn.Parameter(v_tm_init.to("cuda"))

    n_lm = len(lm.layers)
    norm_idx = [(li if li >= 0 else n_lm + 1 + li) for li in layers]
    cap = {}
    handles = []
    if 0 in norm_idx:
        handles.append(lm.layers[0].register_forward_pre_hook(lambda _m, inp: cap.__setitem__(0, inp[0])))
    for ni in set(norm_idx):
        if ni > 0:
            def _mk(k_id):
                return lambda _m, _in, out: cap.__setitem__(k_id, out[0] if isinstance(out, tuple) else out)
            handles.append(lm.layers[ni - 1].register_forward_hook(_mk(ni)))

    lora_pairs_gpu = {k: (a.to("cuda", dtype=torch.bfloat16), b.to("cuda", dtype=torch.bfloat16)) for k, (a, b) in lora_pairs.items()}

    def forward_prompt(i: int):
        item = manifest[i]
        pil_imgs = [pil_cache[fn] for fn in item["images"]]
        if family == "qwen":
            prefix = "".join(f"<Picture {k+1}>: <|vision_start|><|image_pad|><|vision_end|>" for k in range(len(pil_imgs)))
            inputs = proc(text=[prefix + item["prompt"]], images=pil_imgs, return_tensors="pt", padding=False, do_resize=False)
        else:
            prefix = "".join(f"<Picture {k+1}>: <|image|>" for k in range(len(pil_imgs)))
            inputs = proc(text=prefix + item["prompt"], images=pil_imgs, return_tensors="pt")
        ids = inputs["input_ids"][0].tolist()
        s_pos = [idx for idx, tid in enumerate(ids) if tid == START_ID]
        e_pos = [idx for idx, tid in enumerate(ids) if tid == END_ID]
        inputs_gpu = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        cap.clear()
        _ = model.model(**inputs_gpu, use_cache=False)
        h_cat = torch.cat([cap[ni][0] for ni in norm_idx], dim=-1).float()  # [T, D_in]

        tgt_blocks = targets[i]["blocks"]
        tgt_grids = targets[i]["grids"]
        xs, ys = [], []
        for k, (s, e) in enumerate(zip(s_pos, e_pos)):
            if family == "qwen":
                xs.append(h_cat[s : e + 1])
            else:
                w, h = pil_imgs[k].size
                th, tw = _get_aspect_ratio_preserving_size(h, w, 16, 280 * 9, 3)
                hg, wg = th // 48, tw // 48
                hq, wq = tgt_grids[k]
                sz = e - s - 1
                if hg * wg != sz:
                    ar = h / max(w, 1)
                    hg = max(1, int(round(math.sqrt(sz * ar))))
                    while sz % hg != 0 and hg > 1:
                        hg -= 1
                    wg = sz // hg
                h_start = h_cat[s : s + 1]
                h_grid = h_cat[s + 1 : e].reshape(hg, wg, -1).permute(2, 0, 1).unsqueeze(0)
                h_res = F.interpolate(h_grid, size=(hq, wq), mode="bilinear", align_corners=False)
                h_res = h_res.squeeze(0).permute(1, 2, 0).reshape(hq * wq, -1)
                h_end = h_cat[e : e + 1]
                xs.append(torch.cat([h_start, h_res, h_end], dim=0))
            ys.append(tgt_blocks[k].to("cuda", dtype=torch.float32))
        X = torch.cat(xs, dim=0)
        Y = torch.cat(ys, dim=0)
        ok = Y.pow(2).mean(-1).sqrt() < 40.0
        X, Y = X[ok], Y[ok]
        pred = (X - v_dm) @ W_vis + tm_vis
        return pred, Y

    @torch.no_grad()
    def eval_val():
        lm.eval()
        preds, ys = [], []
        for i in val_idxs:
            p, y = forward_prompt(i)
            preds.append(p.cpu()); ys.append(y.cpu())
        P = torch.cat(preds, 0); Y = torch.cat(ys, 0)
        cos = F.cosine_similarity(P, Y, dim=-1)
        ss_tot = ((Y - Y.mean(0, keepdim=True)) ** 2).sum().item()
        r2 = 1.0 - ((P - Y) ** 2).sum().item() / ss_tot
        return r2, cos.mean().item(), cos.quantile(0.1).item(), P.pow(2).mean().sqrt().item(), Y.pow(2).mean().sqrt().item()

    vis_params = [p for m in vis_lora.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW([
        {"params": vis_params, "lr": 3e-4, "weight_decay": 1e-2},
        {"params": [W_vis, tm_vis], "lr": 1e-4, "weight_decay": 1e-4},
    ])
    total_steps = (len(train_idxs) * EPOCHS + GRAD_ACCUM - 1) // GRAD_ACCUM
    warmup = max(1, total_steps // 10)
    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_state = None
    with _apply_te_lora_hooks(lm, lora_pairs_gpu, lora_scale):
        r2_0, cos_0, p10_0, prms_0, yrms_0 = eval_val()
        print(f"  [Epoch 0 / Ridge] Val Cos={cos_0:.4f} (p10={p10_0:.4f}) | R2={r2_0:.4f} | rms={prms_0:.2f} vs {yrms_0:.2f}", flush=True)
        best_r2 = r2_0
        for ep in range(1, EPOCHS + 1):
            lm.train()
            random.Random(42 + ep).shuffle(train_idxs)
            opt.zero_grad(set_to_none=True)
            ep_loss = 0.0
            for step_i, idx in enumerate(train_idxs, 1):
                pred, Y = forward_prompt(idx)
                mse = F.mse_loss(pred, Y)
                cos_l = (1.0 - F.cosine_similarity(pred, Y, dim=-1)).mean()
                loss = (0.5 * mse + 2.0 * cos_l) / GRAD_ACCUM
                loss.backward()
                ep_loss += loss.item() * GRAD_ACCUM
                if step_i % GRAD_ACCUM == 0 or step_i == len(train_idxs):
                    torch.nn.utils.clip_grad_norm_(vis_params + [W_vis, tm_vis], 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                if step_i % 50 == 0:
                    torch.cuda.empty_cache()
            r2_e, cos_e, p10_e, prms_e, yrms_e = eval_val()
            print(f"  [Epoch {ep}/{EPOCHS}] loss={ep_loss/len(train_idxs):.4f} | Val Cos={cos_e:.4f} (p10={p10_e:.4f}) | R2={r2_e:.4f} | rms={prms_e:.2f} vs {yrms_e:.2f} ({time.time()-t0:.0f}s)", flush=True)
            if r2_e > best_r2:
                best_r2 = r2_e
                best_state = (
                    r2_e, cos_e,
                    W_vis.detach().to(torch.float16).cpu().clone(),
                    tm_vis.detach().to(torch.float16).cpu().clone(),
                    {k: (m.lora_A.detach().to(torch.float16).cpu().clone(), m.lora_B.detach().to(torch.float16).cpu().clone()) for k, m in vis_lora.items()},
                )

    for h in handles:
        h.remove()
    cap.clear()
    del model, lm, proc, vis_lora, lora_pairs_gpu, opt, sched, W_vis, tm_vis, v_dm
    gc.collect(); torch.cuda.empty_cache()

    if best_state is not None:
        r2_b, cos_b, W_b, tm_b, vl_b = best_state
        tensors = dict(orig_tensors)
        tensors["vision_R"] = W_b.contiguous()
        tensors["vision_target_mean"] = tm_b.contiguous()
        for suf, (a_t, b_t) in vl_b.items():
            tensors[f"vis_lora.{suf}.lora_A"] = a_t.contiguous()
            tensors[f"vis_lora.{suf}.lora_B"] = b_t.contiguous()
        meta = dict(orig_meta)
        meta["has_vis_lora"] = "true"
        meta["vis_lora_rank"] = str(RANK)
        meta["vis_lora_alpha"] = str(int(ALPHA))
        meta["val_vision_r2"] = f"{r2_b:.5f}"
        meta["val_vision_cos"] = f"{cos_b:.5f}"
        out_p = OUT / Path(hf_path).name
        save_file(tensors, str(out_p), metadata=meta)
        print(f"  Uploading VIS-LORA {hf_path} ({out_p.stat().st_size/1e6:.1f} MB) | R2 {r2_0:.4f} -> {r2_b:.4f}, Cos {cos_0:.4f} -> {cos_b:.4f}...", flush=True)
        api.upload_file(
            path_or_fileobj=str(out_p),
            path_in_repo=hf_path,
            repo_id="Alissonerdx/TE-PK-Minimax-H3",
            repo_type="model",
            commit_message=f"v0.4.3: Vision Tower LoRA (r={RANK}) + W_vision for {tag} (Val Cos={cos_b:.4f}, R2={r2_b:.4f})",
        )
        out_p.unlink(missing_ok=True)
        print(f"  LIVE ON HF: {hf_path} | R2={r2_b:.4f}, Cos={cos_b:.4f} ({time.time()-t0:.1f}s)", flush=True)
    else:
        print(f"  WARN {tag}: no improvement over Ridge ({r2_0:.4f}), skipping upload.", flush=True)

    slug = model_id.replace("/", "--")
    for p in Path("/workspace/hf_cache/hub").glob(f"models--{slug}*"):
        shutil.rmtree(p, ignore_errors=True)
    shutil.rmtree("/workspace/hf_cache/xet", ignore_errors=True)
    shutil.rmtree("/workspace/hf_cache/hub/.xet", ignore_errors=True)
