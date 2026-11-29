import gc, json, os, time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

os.environ["HF_HOME"] = "/workspace/hf_cache"
OUT = Path("/workspace/vision_calib")
IMG_DIR = OUT / "imgs"
manifest = json.loads((OUT / "manifest.json").read_text())

MODEL_ID = "Qwen/Qwen3-VL-32B-Instruct"
print(f"Loading {MODEL_ID} in bf16 on A100-80GB...", flush=True)
t0 = time.time()
proc = AutoProcessor.from_pretrained(MODEL_ID)
tok = proc.tokenizer
VS_ID = tok.convert_tokens_to_ids("<|vision_start|>")
VE_ID = tok.convert_tokens_to_ids("<|vision_end|>")
print(f"  VS_ID={VS_ID}, VE_ID={VE_ID}", flush=True)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map="cuda",
    low_cpu_mem_usage=True,
)
model.eval()
# Truncate LM to 50 layers (matching MiniMax-H3 exact conditioning layer 50!)
lm = model.model.language_model
if len(lm.layers) > 50:
    lm.layers = lm.layers[:50]
    torch.cuda.empty_cache()
print(f"  Loaded & truncated to {len(lm.layers)} LM layers in {time.time()-t0:.1f}s", flush=True)

targets = []
total_vis_toks = 0
t1 = time.time()

with torch.inference_mode():
    for i, item in enumerate(manifest):
        pil_imgs = [Image.open(IMG_DIR / fn).convert("RGB") for fn in item["images"]]
        prefix = "".join(f"<Picture {k+1}>: <|vision_start|><|image_pad|><|vision_end|>" for k in range(len(pil_imgs)))
        full_text = prefix + item["prompt"]

        inputs = proc(
            text=[full_text],
            images=pil_imgs,
            return_tensors="pt",
            padding=False,
            do_resize=False,
        )
        inputs = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        out = model(**inputs, output_hidden_states=True, use_cache=False)
        # hidden_states[50] is the output after layer 49 (50th LM block), BEFORE final norm!
        # Wait: since we truncated lm.layers to 50, out.hidden_states[-2] or out.hidden_states[50]?
        # In Qwen3VLModel, model.norm is applied after lm.layers[-1] BEFORE appending to hidden_states[-1].
        # So we hook lm.layers[49] output directly to be 100% certain it is UNNORMALIZED!
        del out
        break

# Use a forward hook on lm.layers[49] so we capture the EXACT unnormalized output after LM layer 50
# and never even allocate all 51 hidden states!
cap_h = [None]
def _hook_l49(_mod, _inp, out):
    cap_h[0] = out[0] if isinstance(out, tuple) else out
hk = lm.layers[49].register_forward_hook(_hook_l49)

with torch.inference_mode():
    for i, item in enumerate(manifest):
        pil_imgs = [Image.open(IMG_DIR / fn).convert("RGB") for fn in item["images"]]
        grids = [(im.size[1] // 32, im.size[0] // 32) for im in pil_imgs]  # (H_q, W_q)
        prefix = "".join(f"<Picture {k+1}>: <|vision_start|><|image_pad|><|vision_end|>" for k in range(len(pil_imgs)))
        full_text = prefix + item["prompt"]

        inputs = proc(
            text=[full_text],
            images=pil_imgs,
            return_tensors="pt",
            padding=False,
            do_resize=False,
        )
        ids = inputs["input_ids"][0].tolist()
        vs_pos = [idx for idx, tid in enumerate(ids) if tid == VS_ID]
        ve_pos = [idx for idx, tid in enumerate(ids) if tid == VE_ID]
        assert len(vs_pos) == len(pil_imgs) and len(ve_pos) == len(pil_imgs), f"prompt {i}: vs={vs_pos} ve={ve_pos}"

        inputs_gpu = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        cap_h[0] = None
        _ = model.model(**inputs_gpu, use_cache=False)
        h50 = cap_h[0][0]  # [T, 5120]

        blocks = []
        for k, (s, e) in enumerate(zip(vs_pos, ve_pos)):
            blk = h50[s : e + 1].to(torch.float16).cpu()
            hq, wq = grids[k]
            assert blk.shape[0] == hq * wq + 2, f"prompt {i} img {k}: {blk.shape[0]} != {hq*wq+2}"
            blocks.append(blk)
            total_vis_toks += blk.shape[0]

        targets.append({"blocks": blocks, "grids": grids, "split": item["split"], "cat": item["cat"], "lang": item["lang"]})
        if i == 0:
            b0 = blocks[0].float()
            rms_ok = b0[b0.pow(2).mean(-1).sqrt() < 40.0].pow(2).mean().sqrt().item()
            print(f"  [Sanity prompt 0] n_imgs={len(blocks)}, blk0={tuple(b0.shape)}, non-sink rms={rms_ok:.2f} (expected ~4.0)", flush=True)
        if (i + 1) % 50 == 0 or (i + 1) == len(manifest):
            print(f"  [{i+1}/{len(manifest)}] total_vis_toks={total_vis_toks:,} ({time.time()-t1:.1f}s)", flush=True)

hk.remove()
torch.save(targets, OUT / "targets_32b.pt")
print(f"SAVED {OUT/'targets_32b.pt'} ({(OUT/'targets_32b.pt').stat().st_size/1e6:.1f} MB) | {total_vis_toks:,} vision tokens!", flush=True)
del model; gc.collect(); torch.cuda.empty_cache()
# Clean Qwen3-VL-32B from HF cache to keep disk free for donor models
import shutil
for p in Path("/workspace/hf_cache/hub").glob("models--Qwen--Qwen3-VL-32B-Instruct*"):
    shutil.rmtree(p, ignore_errors=True)
print("Cleaned Qwen3-VL-32B cache.", flush=True)
