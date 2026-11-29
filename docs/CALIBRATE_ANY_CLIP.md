# Calibrate Your Own Plato's Key for ANY LLM / VLM (`v0.5.0+`)

You can calibrate a drop-in **Plato's Key (`.safetensors`)** — including optional **VLM Vision (`W_vision`)** — for **any** text encoder (native ComfyUI checkpoints via `CLIPLoader` or **any HuggingFace `transformers` LLM / VLM**) directly inside ComfyUI, 100% offline after the model is downloaded.

## Ready-to-Use Example Workflows (Drag & Drop into ComfyUI)

| Workflow | Use Case |
|---|---|
| [`workflows/calibrate_zero_32b_one_click.json`](../workflows/calibrate_zero_32b_one_click.json) | **Recommended — Zero-32B One-Click (8 GB VRAM!):** Load ANY local donor CLIP (`target_clip` unconnected) and click **`⚡ Generate Plato's Key`** — uses pre-cached 32B targets (25 languages + 250 vision scenes) from [`Alissonerdx/PlatosKey-H3-Calibration-Dataset`](https://huggingface.co/datasets/Alissonerdx/PlatosKey-H3-Calibration-Dataset) so you never need to load `Qwen3-VL-32B`! |
| [`workflows/calibrate_any_hf_vlm_zero_32b.json`](../workflows/calibrate_any_hf_vlm_zero_32b.json) | **Recommended — Download ANY HuggingFace VLM/LLM + Zero-32B:** Auto-validate & download any HF model (`hf_download_repo`) and calibrate Text + `W_vision` against pre-cached 32B targets with **zero 32B VRAM**! |
| [`workflows/calibrate_native_text_encoder.json`](../workflows/calibrate_native_text_encoder.json) | Load a donor encoder + live `target_clip` from `ComfyUI/models/text_encoders/` (`CLIPLoader`) — useful when calibrating for non-H3 targets (Qwen-Image, LTX-2, etc.). |
| [`workflows/calibrate_hf_download_vlm.json`](../workflows/calibrate_hf_download_vlm.json) | Auto-validate & download **any** HuggingFace VLM/LLM (`hf_download_repo`) → calibrate directly in ComfyUI. |
| [`workflows/calibrate_with_image_folder_vision.json`](../workflows/calibrate_with_image_folder_vision.json) | Pick an image folder from `ComfyUI/input/` (`vision_image_folder` dropdown) → calibrate **both Text (`W_text`) + VLM Vision (`W_vision`)** into 1 `.safetensors` key! |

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

## Option C — Also Calibrate VLM Vision (`W_vision`) from an Image Folder

If both your donor and target are VLMs (e.g. Qwen 3.5 / 3.8 or Gemma 4 → MiniMax-H3 `Qwen3-VL-32B`):

1. Point **`vision_image_folder`** to:
   - **`hf:vision_refs`** — auto-downloads & caches **600 real H3 vision ref scenes (750 images, 26 MB)** from [**`Alissonerdx/PlatosKey-H3-Calibration-Dataset`**](https://huggingface.co/datasets/Alissonerdx/PlatosKey-H3-Calibration-Dataset), **OR**
   - **Any local folder path on your PC** (e.g. `D:\datasets\my_refs` or `/home/user/refs`), **OR** a subfolder inside `ComfyUI/input/` (e.g. `input` or `my_vision_refs`), and set **`max_vision_images`** (default `80`).
2. **Three folder layouts are supported automatically** (and can even be mixed in the same folder):
   ```text
   my_vision_refs/
   ├── photo_01.jpg          # 1:1 paired caption (standard Kohya / ComfyUI format)
   ├── photo_01.txt          # "Close-up portrait of <Picture 1> in warm studio light."
   ├── scene_a_1.jpg         # Multi-reference group (up to 9 refs per .txt!)
   ├── scene_a_2.jpg
   ├── scene_a.txt           # "<Picture 1> meets <Picture 2> inside a sunlit gallery."
   └── standalone_03.png     # Image only (auto-rotates diverse multilingual <Picture 1> prompts)
   ```
3. Run once — the node calibrates **`W_text`** on the multilingual prompt corpus **and** **`W_vision`** on your images + paired captions (filtering `<0.5%` vision sinks `rms < 40.0` and handling both Qwen 1:1 32 px grids and Gemma 4 2D bilinear spatial alignment), bundling both into **1 single `.safetensors` key**!

---

## Node Parameters & Tips

The node shows only the inputs most people need. Technical options are under the node's **advanced inputs** (collapsed by default); the defaults are the recommended values. Hover any input for a short explanation.

**Main inputs**

| Parameter | Recommended | What It Does |
|---|---|---|
| `donor_clip` | — | The encoder you want to use with H3 (`CLIPLoader`, or `Plato's Key Load Any HF Text Encoder` set to `(none - raw unpatched)`). |
| `target_clip` | **leave empty** | Empty = use pre-computed `Qwen3-VL-32B` Layer-50 targets from [`Alissonerdx/PlatosKey-H3-Calibration-Dataset`](https://huggingface.co/datasets/Alissonerdx/PlatosKey-H3-Calibration-Dataset): no 32B download or VRAM. Connect an encoder only to calibrate against another target or to use your own prompts/images. |
| `num_prompts` | `1000` | Prompts used for calibration, split evenly across the selected languages (each pre-computed language has 250, so pick at least `num_prompts / 250` languages). 10% (a fixed-seed random subset) is held out for validation. 250 is only a quick test: on Gemma 4 E4B, going from 250 to 1500 prompts cut the speech word error rate from 38% to 23% (T2VA) and from 50% to 17% (Ref2VA). |
| `languages` | `all (EN+ZH+PT+ES+RU+JA)` | Quick language preset. Ignored when `hf_languages` is filled. |
| `hf_languages` | e.g. `en, pt, ref2va` | Exact codes (overrides the preset): `en,zh,es,pt,fr,de,ja,ko,ru,ar,hi,it,tr,pl,vi,th,id,nl,uk,sv,fa,he,cs,ro,ms`, `all`, plus `ref2va` for real Ref2VA instruction prompts. |
| `vision_image_folder` | `hf:vision_refs` | Reference-image support (experimental). `hf:vision_refs` = pre-computed image set (no target needed). Empty = text-only key. A local folder (`photo.jpg + photo.txt`, or `scene_1.jpg + scene_2.jpg + scene.txt`) requires `target_clip`. |
| `output_filename` | `auto` | Saved to `ComfyUI/models/clip_projections/`, ready for `Plato's Key Patch CLIP`. |

**Advanced inputs**

| Parameter | Default | What It Does |
|---|---|---|
| `multi_layer` | `True` | Reads 5 encoder layers (including layer 0) instead of only the last one. Keep on. |
| `alignment` | `auto` | 1:1 tokens for same-tokenizer encoders (Qwen family), character overlap otherwise (Gemma, Mistral, ...). |
| `method` | `ridge` | `ridge` works best on H3. `procrustes` = rotation + one closed-form global scale (the original Plato's Key formulation); usually much worse on H3 because its conditioning space is very anisotropic. |
| `max_vision_images` | `80` | Maximum reference images for the vision part. |
| `hf_dataset_repo` | our dataset | Change only if you have your own compatible dataset. |
| `custom_prompts_file` / `custom_prompts` | empty | Your own prompts. **Require `target_clip`** (ignored in pre-computed mode; the report says so). |
| `inject_token0_sink` | `True` | Restores H3's fixed first-token vector to prevent clipped first words in speech. |

---

## Reading `metrics_report`

```text
=== Plato's Key ready (61s) ===
File:        pk_ridge_charov_gemma4_to_minimax_h3_32b_precached_en_250p.safetensors
Folder:      .../ComfyUI/models/clip_projections
Use it with: Plato's Key Patch CLIP (pick this file in key_file)
----------------------------------------------------
DATA USED
Source:      pre-computed Qwen3-VL-32B targets from Alissonerdx/PlatosKey-H3-Calibration-Dataset (no 32B model loaded)
Prompts:     250 total (61,204 train / 6,880 validation tokens)
Per lang:    en=84, pt=83, ref2va=83
----------------------------------------------------
TEXT KEY
Encoder:     gemma4 (12800d, layers [0, -2, -8, -16, -24])
Target:      minimax_h3_32b (5120d)
Alignment:   character overlap (0/250 prompts with identical length)
Solver:      ridge (lambda=50000)
Fit (val):   cosine 95.10% | R² 0.8010 | RMS 3.90 vs 4.01
----------------------------------------------------
VISION KEY (experimental)
Status:      W_vision (gemma4, 80 imgs: ...) | Val Vision Cos=84.40% (mean baseline=80.00%) | R²=0.2018
----------------------------------------------------
NOTES
- Different tokenizer than the target: character-overlap alignment was used (normal for Gemma, Mistral, ...).
----------------------------------------------------
```

(Illustrative values.)

- **DATA USED / Per lang:** what actually went into the key. Requested languages that could not be downloaded are listed under NOTES.
- **Fit (val):** how close the mapped embeddings are to H3's on held-out prompts. Higher is better, and Output RMS should be within ~10–15% of the target. These numbers do **not** measure video or speech quality: always check a real generation (e.g. a prompt with quoted dialogue).
- **Vision:** compare `Val Vision Cos` with the `mean baseline`. If they are close, the vision projection adds little over a constant vector.
- **NOTES:** warnings worth reading, e.g. ignored custom prompts or encoders without token offsets (rough interpolation, less precise key).
- **Need even stronger spoken audio / multi-shot or VLM vision?** See [`docs/PK_LORA.md`](PK_LORA.md) and [`scripts/vision/`](../scripts/vision/) for our bundled Text Encoder LoRA (`pk_lora`) and Vision Tower LoRA (`vis_lora`) training pipeline.
