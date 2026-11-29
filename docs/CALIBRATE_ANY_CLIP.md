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

| Parameter | Recommended | What It Does |
|---|---|---|
| `target_clip` | *(optional)* | Target encoder (`CLIPLoader`). **Leave unconnected** to calibrate MiniMax-H3 directly from pre-cached `BF16` Layer-50 (`5120d`) targets in [**`zjwfufu/SMD-H3-T2VA-100K`**](https://huggingface.co/datasets/zjwfufu/SMD-H3-T2VA-100K) — **zero 32B VRAM needed!** |
| `num_prompts` | `400`–`800` | Number of calibration prompts (`50`–`2000`). `400` takes ~1–2 min on consumer GPUs and already yields `93–98%+` cosine on same-tokenizer models. |
| `languages` | `all (EN+ZH+PT+ES+RU+JA)` or `hf:all_25_languages (50k)` | Selects built-in 6-lang offline corpus, the 51.5K 25-language HF dataset ([`Alissonerdx/PlatosKey-H3-Calibration-Dataset`](https://huggingface.co/datasets/Alissonerdx/PlatosKey-H3-Calibration-Dataset)), or `custom_only`. |
| `hf_languages` | `""` or e.g. `ko, en, fr` | Comma-separated codes from 25 languages (`en,zh,es,pt,fr,de,ja,ko,ru,ar,hi,it,tr,pl,vi,th,id,nl,uk,sv,fa,he,cs,ro,ms` or `all`) downloaded on-demand (~300 KB/lang). |
| `custom_prompts_file` | *(optional)* | Path to a `.txt` (1 prompt/line), `.jsonl`, or folder of `.txt` files in **any language or domain**. |
| `multi_layer` | `True` | Extracts 5 well-spaced donor layers (including `layer 0` lexical embeddings) instead of only the final layer — significantly higher `R²` and sharper details. |
| `alignment` | `auto` | Automatically detects whether donor & target share the same tokenizer (`1:1`) or differ (`Char-Overlap A@H` resampling). |
| `method` | `ridge` | Closed-form Ridge regression with automatic lambda sweep on a held-out 10% validation split (recommended over orthogonal `procrustes` for cross-dim mapping). |
| `output_filename` | `auto` | Auto-names the key (e.g. `pk_ridge_1to1_qwen35_9b_to_qwen3vl_32b_all_400p.safetensors`) and saves straight into `ComfyUI/models/clip_projections/`. |
| `vision_image_folder` | `""` *(empty)* or folder path | Optional folder path (e.g. `D:\datasets\my_refs` or a subfolder of `ComfyUI/input/`): when set (≥ 8 images), also calibrates & bundles `W_vision` into the same `.safetensors` key. Supports `photo.jpg + photo.txt`, multi-ref `scene_1.jpg + scene_2.jpg + scene.txt`, or image-only fallback. |
| `max_vision_images` | `80` | Maximum number of images (`16`–`300`) sampled from `vision_image_folder` for `W_vision` calibration. |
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
