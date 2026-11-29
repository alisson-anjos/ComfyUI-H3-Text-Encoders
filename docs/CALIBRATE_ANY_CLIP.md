# Calibrate Your Own Plato's Key for ANY LLM / VLM (`v0.5.0+`)

You can calibrate a drop-in **Plato's Key (`.safetensors`)** for **any** text encoder — native ComfyUI checkpoints (`CLIPLoader`) or **any HuggingFace `transformers` LLM / VLM** — directly inside ComfyUI, 100% offline after the model is downloaded.

---

## Option A — Calibrate a Native ComfyUI Encoder (`CLIPLoader`)

1. Load your **donor** encoder with `Load CLIP` (e.g. a fine-tuned Qwen, Gemma, Llama, Mistral, etc.).
2. Load your **target** encoder with `Load CLIP` (e.g. MiniMax-H3 `qwen3vl_32b_minimax_h3`, Qwen-Image, LTX-2, etc.).
3. Connect both to **`Plato's Key Calibrate Any CLIP (Auto)`**:
   - `donor_clip` ← your custom / lightweight encoder
   - `target_clip` ← the model's native target encoder
4. Connect **`patched_clip`** straight into your video/image conditioning node (e.g. `MiniMax H3 Reference to Video` or `CLIPTextEncode`) and optionally connect **`metrics_report`** to any `ShowText` / `PreviewAny` node.
5. Hit **Queue Prompt**!
   - The node encodes the target prompts → **unloads target from VRAM** → encodes the donor prompts → **unloads donor from VRAM** → fits optimal Ridge in `fp64` → **auto-saves** the `.safetensors` key into `ComfyUI/models/clip_projections/` → outputs a live **`patched_clip`** immediately.
6. **Next time you open ComfyUI:** You no longer need `target_clip` or the calibrate node — just select the saved `.safetensors` key in **`Plato's Key Patch CLIP (H3 Plug & Play)`**!

---

## Option B — Download & Calibrate ANY HuggingFace LLM / VLM

1. Add **`Plato's Key Load Any HF Text Encoder (H3)`**:
   - Set **`key_file`** to **`(none - raw unpatched)`**.
   - Either select a local folder from the **`text_encoder`** dropdown, **or** type any HuggingFace repo ID into **`hf_download_repo`** (e.g. `Qwen/Qwen3-8B`, `google/gemma-4-E4B-it`, `mistralai/Mistral-Small-3.1-24B-Instruct`).
   - Before downloading, the node automatically validates that the repo is accessible and contains `config.json`, a tokenizer, and `.safetensors`/`.bin` weights, then saves it cleanly into **`ComfyUI/models/text_encoders/<org>/<model>/`** so it appears in your dropdown automatically next time.
2. Connect its `clip` output to **`donor_clip`** on **`Plato's Key Calibrate Any CLIP (Auto)`**, and connect your target encoder to **`target_clip`**.
3. Run once — your new `.safetensors` key is auto-saved to `ComfyUI/models/clip_projections/` and **`patched_clip`** works immediately!
4. Next time, just pick your downloaded model in **`text_encoder`** and your newly saved key in **`key_file`** inside **`Plato's Key Load Any HF Text Encoder (H3)`**.

---

## Node Parameters & Tips

| Parameter | Recommended | What It Does |
|---|---|---|
| `num_prompts` | `400`–`800` | Number of calibration prompts (`50`–`2000`). `400` takes ~1–2 min on consumer GPUs and already yields `93–98%+` cosine on same-tokenizer models. |
| `languages` | `all (EN+ZH+PT+ES+RU+JA)` or `en_zh` | Selects which languages are sampled from the built-in offline multilingual corpus (multi-shot, quoted dialogue, `<Picture 1>` refs, and short prompts). |
| `multi_layer` | `True` | Extracts 5 well-spaced donor layers (including `layer 0` lexical embeddings) instead of only the final layer — significantly higher `R²` and sharper details. |
| `alignment` | `auto` | Automatically detects whether donor & target share the same tokenizer (`1:1`) or differ (`Char-Overlap A@H` resampling). |
| `method` | `ridge` | Closed-form Ridge regression with automatic lambda sweep on a held-out 10% validation split (recommended over orthogonal `procrustes` for cross-dim mapping). |
| `output_filename` | `auto` | Auto-names the key (e.g. `pk_ridge_1to1_qwen35_9b_to_qwen3vl_32b_all_400p.safetensors`) and saves straight into `ComfyUI/models/clip_projections/`. |
| `custom_prompts` | *(optional)* | Paste domain-specific prompts (one per line — anime, product ads, specific languages, character dialogue) to blend into the calibration set. |
| `inject_token0_sink` | `True` | Restores MiniMax-H3's 20 KB Token-0 Attention Sink on 5,120-dim targets to prevent clipped opening words in generated audio. |

---

## Reading `metrics_report`

```text
=== Plato's Key Calibration Complete (48.2s) ===
Saved Key:   .../ComfyUI/models/clip_projections/pk_ridge_1to1_qwen35_4b_to_qwen3vl_32b_all_400p.safetensors
Mapping:     qwen35_4b (12800d) -> qwen3vl_32b (5120d)
Layers:      [0, -2, -7, -16, -25]
Alignment:   1:1 exact tokens (400/400 exact len)
Dataset:     400 prompts (all (EN+ZH+PT+ES+RU+JA)) | 22,410 train / 2,480 val tokens
Solver:      ridge (best lambda=1000)
Val Cosine:  95.80%
Val R²:      0.9120
Output RMS:  3.82 vs target 4.01
```

- **Val Cosine (`>92%`) & Val R² (`>0.85`):** Excellent visual fidelity and prompt adherence.
- **Output RMS vs Target RMS:** Should be within ~10–15% of the target RMS.
- **Need even stronger spoken audio / multi-shot or VLM vision?** See [`docs/PK_LORA.md`](PK_LORA.md) and [`scripts/vision/`](../scripts/vision/) for our bundled Text Encoder LoRA (`pk_lora`) and Vision Tower LoRA (`vis_lora`) training pipeline.
