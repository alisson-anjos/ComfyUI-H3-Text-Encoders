# ComfyUI-H3-Text-Encoders

> [!IMPORTANT]
> **NEW (`v0.5.7` — One-Click Zero-32B Calibration for ANY LLM/VLM + Unified 25-Language & Vision Pre-Cached Dataset + ALL 11/11 `pk_lora_vision` Vision Tower Models Recommended!):**
> - **Calibrate ANY LLM / VLM on an 8 GB GPU — NO `Qwen3-VL-32B` Required! (`PlatosKeyCalibrateCLIP` + [`Alissonerdx/PlatosKey-H3-Calibration-Dataset`](https://huggingface.co/datasets/Alissonerdx/PlatosKey-H3-Calibration-Dataset)):** Connect ONLY your `donor_clip` (from ComfyUI `CLIPLoader` or **`Plato's Key Load Any HF Text Encoder (H3)`** with `hf_download_repo`) and **leave `target_clip` unconnected**! Using our **pre-cached `Qwen3-VL-32B` Layer-50 targets** (**25 languages × 250 prompts + 250 real H3 vision scenes + 1,024 SMD T2VA samples**) is **much faster and lighter** because you never need to download or run the 32B model. Click **`⚡ Generate Plato's Key`** right inside the node (no downstream nodes needed!), auto-save into `ComfyUI/models/clip_projections/`, or wire `patched_clip` immediately! See our 5 drag-and-drop [**`workflows/`**](workflows/) and [`docs/CALIBRATE_ANY_CLIP.md`](docs/CALIBRATE_ANY_CLIP.md).
> - **⭐ Recommended — VLM Vision Tower Variant (`*_pk_lora_vision_*.safetensors` — ALL 11/11 Models: Qwen 3.5/3.8, Gemma 4 & Inkling-2-Mini):**
>   - **What it does:** Includes the full `pk_lora` text adapter **plus** a calibrated **`W_vision`** projection matrix (and a bundled Rank-16 **Vision Tower LoRA `vis_lora.*`** on all Qwen 3.5/3.8 & Gemma 4 E4B/E2B models, calibrated on **420 prompts / 1,002 images** covering **1–9 multi-image RefPacks**, multi-shot prompts, and **5 languages: EN, ZH, PT, ES, RU**). When you pass reference images (`minimax_ref_items`, Ref2VA / RefPacks) or keyframes (`images`, FL2VA / FLF2V / H3-Image), the node automatically routes them through the donor's native Vision Tower (both `PlatosKeyPatchCLIP` and `PlatosKeyHFTextEncoderLoader`), applies `vis_lora` only to vision modules, projects visual tokens (`tag = 0`) with `W_vision` and text tokens (`tag = 1`) with `pk_lora`, and emits exact `minimax_token_tags` — **zero workflow changes** and **zero impact on text-only prompts**.
>   - **Why it is recommended (and why text-only `pk_lora` stays available):** `*_pk_lora_vision_*.safetensors` is the **recommended default** for all MiniMax-H3 workflows (T2VA, FL2VA, Ref2VA / RefPacks), providing full native Vision Tower conditioning alongside the exact same `pk_lora` text/audio quality with zero overhead on text-only prompts. The lighter text-only `*_pk_lora_*.safetensors` remains available side-by-side if you prefer a smaller file size or only run text-only prompts.
> - **Where we started → Why `pk_lora`:** This project began with **pure zero-training Plato's Key** (closed-form linear Ridge). To achieve crisp **spoken audio & multi-shot quality** (especially on cross-family tokenizers like Gemma 4), we combined **Plato's Key** with **Forced Qwen-Token Segmentation** and a **lightweight trained Projection + Rank-32 Text Encoder LoRA** — all bundled inside **1 single `.safetensors` file** (`*_pk_lora_vision_*.safetensors` / `*_pk_lora_*.safetensors`, works on `bf16` / `fp8` / `int8` / `nvfp4`, **zero DiT changes**).
> - **Automatic Start-of-Video Speech Fix (`inject_token0_sink = True` in `v0.3.3+`):** Restores `Qwen3-VL-32B`'s universal 20 KB Token-0 Attention Sink vector in `<0.01 ms` to eliminate clipped opening words across all keys.
> - **All Variants Stay Available Side-by-Side:**
>   - **Qwen 3.5 / Qwen 3.8:** **`*_pk_lora_vision_*.safetensors`** *(⭐ Recommended — full `pk_lora` + VLM Vision Tower + `vis_lora` on ALL 5/5 models, up to `cos 98.0%` / `vis cos 89.5%`, `v0.4.2+`)* · **`*_pk_lora_*.safetensors`** *(text-only, lighter — up to `cos 98.0%` / `quotes 96.4%`)* · **`*_pk_ridge_*.safetensors`** *(pure zero-training Plato's Key, `R² 0.985–0.992`)*.
>   - **Gemma 4 / Inkling-2-Mini:** **`*_pk_lora_vision_*.safetensors`** *(⭐ Recommended — full `pk_lora` Speech + Multi-Shot + VLM Vision Tower on ALL 6/6 models, up to `vis cos 86.8%`, `v0.4.2+`)* · **`*_pk_lora_*.safetensors`** *(text-only, lighter — Speech + Multi-Shot)* · **`*_pk_ridge_charov_*.safetensors`** *(pure zero-training linear, `v0.2.0+`)* · **`*_pk_ridge_4layer_*.safetensors`** *(legacy word-span, `v0.1.8+`)*.

> [!WARNING]
> **Update your custom node (`v0.4.2+` required for `vis_lora` & HF loader vision!)** Run `cd ComfyUI/custom_nodes/ComfyUI-H3-Text-Encoders && git pull` (or update via ComfyUI Manager) and restart ComfyUI.

Drop-in **Plato's Key** text encoder adapters to run modern LLMs/VLMs (**Qwen 3.5**, **Qwen 3.8**, **Google Gemma 4**, **Inkling-2-Mini**, or any HuggingFace `transformers` model) as a conditioning encoder for **MiniMax-H3** (**T2VA**, **FL2VA**, **Ref2VA**) in ComfyUI — **1 single Text Encoder, 1 `.safetensors` key, zero DiT changes**.

All pre-calibrated `.safetensors` keys live on HuggingFace: [**`Alissonerdx/TE-PK-Minimax-H3`**](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3).

![Plato's Key + Forced Qwen Segmentation + Bundled TE LoRA Architecture](showcase/H3_PlatosKey_v030_PK_LoRA_Diagram.png)

> **Deep-Dive Docs, Unified Dataset & Example Workflows:** [`docs/CALIBRATE_ANY_CLIP.md`](docs/CALIBRATE_ANY_CLIP.md) (calibrate ANY local or HuggingFace LLM/VLM + `W_vision` in ComfyUI — even without 32B VRAM!) · [**`Alissonerdx/PlatosKey-H3-Calibration-Dataset`**](https://huggingface.co/datasets/Alissonerdx/PlatosKey-H3-Calibration-Dataset) (51.5K 25-language prompts + 600 real H3 vision ref scenes) · [**`workflows/`**](workflows/) (3 drag-and-drop calibration workflows) · [`docs/PK_LORA.md`](docs/PK_LORA.md) (how `pk_lora`, `W_vision` & `vis_lora` work) · [`CHAR_OVERLAP_V6.md`](CHAR_OVERLAP_V6.md) (how `charov` `A @ H` works) · [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md).

---

## Pre-Calibrated Weights & Direct Download Links

### Same-Tokenizer Encoders (Qwen 3.5 / Qwen 3.8 — 1:1 Token Ridge & `pk_lora`)

| Encoder | ComfyUI Loader | Text Encoder Download | **`pk_lora_vision` (⭐ Recommended, Vision Tower + Audio) / `pk_lora` (Text-Only)** | **`pk_ridge` Zero-Train (`Cos` / `R²`)** |
|---|---|---|---|---|
| **Qwen 3.5 9B** 🏆⭐ | `CLIPLoader` + `PlatosKeyPatchCLIP` | [**`Comfy-Org/Qwen3.5`**](https://huggingface.co/Comfy-Org/Qwen3.5/tree/main/text_encoders) (`int8` `9.8 GB` / `bf16` `19.3 GB`) | ⭐ [**`pk_lora_vision_qwen3.5_9b`**](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.5/minimax_h3_32b_pk_lora_vision_qwen3.5_9b.safetensors) *(+VLM `vis_lora`, **vis 89.5%**, `R² 0.493`)* · [`pk_lora_qwen3.5_9b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.5/minimax_h3_32b_pk_lora_qwen3.5_9b.safetensors) *(text-only, **cos 97.9%**, `H3 R² 0.912`)* | [`pk_ridge_qwen3.5_9b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.5/minimax_h3_32b_pk_ridge_qwen3.5_9b.safetensors) (**93.05%** / `R² 0.9905`) |
| **Qwen 3.5 2B** | `CLIPLoader` + `PlatosKeyPatchCLIP` | [**`Comfy-Org/Qwen3.5`**](https://huggingface.co/Comfy-Org/Qwen3.5/tree/main/text_encoders) (`bf16` `4.6 GB`) | ⭐ [**`pk_lora_vision_qwen3.5_2b`**](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.5/minimax_h3_32b_pk_lora_vision_qwen3.5_2b.safetensors) *(+VLM `vis_lora`, **vis 88.5%**, `R² 0.443`)* · [`pk_lora_qwen3.5_2b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.5/minimax_h3_32b_pk_lora_qwen3.5_2b.safetensors) *(text-only, `cos 97.1%`, `H3 R² 0.874`)* | [`pk_ridge_qwen3.5_2b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.5/minimax_h3_32b_pk_ridge_qwen3.5_2b.safetensors) (**92.57%** / `R² 0.9916`) |
| **Qwen 3.5 4B** | `CLIPLoader` + `PlatosKeyPatchCLIP` | [**`Comfy-Org/Qwen3.5`**](https://huggingface.co/Comfy-Org/Qwen3.5/tree/main/text_encoders) (`bf16` `9.3 GB`) | ⭐ [**`pk_lora_vision_qwen3.5_4b`**](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.5/minimax_h3_32b_pk_lora_vision_qwen3.5_4b.safetensors) *(+VLM `vis_lora`, **vis 88.9%**, `R² 0.463`)* · [`pk_lora_qwen3.5_4b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.5/minimax_h3_32b_pk_lora_qwen3.5_4b.safetensors) *(text-only, `cos 97.6%`, `H3 R² 0.899`)* | [`pk_ridge_qwen3.5_4b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.5/minimax_h3_32b_pk_ridge_qwen3.5_4b.safetensors) (**91.82%** / `R² 0.9902`) |
| **Qwen 3.5 0.8B** | `PlatosKeyHFTextEncoderLoader` | [**`Qwen/Qwen3.5-0.8B`**](https://huggingface.co/Qwen/Qwen3.5-0.8B) | ⭐ [**`pk_lora_vision_qwen3.5_0.8b`**](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.5/minimax_h3_32b_pk_lora_vision_qwen3.5_0.8b.safetensors) *(+VLM `vis_lora`, **vis 87.4%**, `R² 0.389`)* · [`pk_lora_qwen3.5_0.8b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.5/minimax_h3_32b_pk_lora_qwen3.5_0.8b.safetensors) *(text-only, `cos 96.2%`, `H3 R² 0.835`)* | [`pk_ridge_qwen3.5_0.8b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.5/minimax_h3_32b_pk_ridge_qwen3.5_0.8b.safetensors) (**91.11%** / `R² 0.9901`) |
| **Qwen 3.8 27B** 🏆 | `CLIPLoader` + `PlatosKeyPatchCLIP` | [**`Comfy-Org/Qwen3.8-27B`**](https://huggingface.co/Comfy-Org/Qwen3.8-27B/tree/main/text_encoders) (`w4a8` `17.3 GB`) | ⭐ [**`pk_lora_vision_qwen3.8_27b`**](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.8/minimax_h3_32b_pk_lora_vision_qwen3.8_27b.safetensors) *(+VLM `vis_lora`, **vis 89.3%**, `R² 0.484`)* · [`pk_lora_qwen3.8_27b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.8/minimax_h3_32b_pk_lora_qwen3.8_27b.safetensors) *(text-only, **cos 98.0%**, `H3 R² 0.917`)* | [`pk_ridge_qwen3.8_27b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/qwen3.8/minimax_h3_32b_pk_ridge_qwen3.8_27b.safetensors) (**89.94%** / `R² 0.9846`) |

### Cross-Family Encoders (`pk_lora` Unified vs `charov` Zero-Training vs `4layer` Legacy)

> **Why Cross-Family Encoders Need `pk_lora` for Audio & Spoken Dialogue:** Unlike `Qwen 3.5 / 3.8` (which share `Qwen3-VL-32B`'s exact BPE tokenizer 1:1), **Gemma 4** and **Inkling-2-Mini** use completely different tokenizers and internal hidden-state geometry. Purely linear keys (**`4layer`** / **`charov`**) transfer visuals well, but struggle with crisp spoken dialogue and multi-shot choreography. **`pk_lora`** bundles **Forced Qwen-Segmentation + Multi-Layer Plato's Key + a lightweight Rank-32 Text Encoder LoRA** in 1 single `.safetensors` file to fix spoken audio & multi-shot alignment (zero DiT changes).

| Encoder | ComfyUI Loader | **`pk_lora_vision` (⭐ Recommended · ✅ Vision Tower + Speech) / `pk_lora` (Text-Only)** | **`charov` Zero-Train (`v0.2.0+` · ⚠️ Visuals OK, Speech Limited)** | **`4layer` Legacy (`v0.1.8+` · ❌ Visuals Only, Garbled Speech)** |
|---|---|---|---|---|
| **Gemma 4 E4B** 🏆 | `CLIPLoader` + `PlatosKeyPatchCLIP` ([`Comfy-Org/gemma-4`](https://huggingface.co/Comfy-Org/gemma-4/tree/main/text_encoders)) | ⭐ [**`pk_lora_vision_gemma4_e4b`**](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_lora_vision_gemma4_e4b.safetensors) *(+VLM `vis_lora`, `vis 86.4%`)* · [`pk_lora_gemma4_e4b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_lora_gemma4_e4b.safetensors) *(text-only, **cos 97.6%**, `H3 R² 0.894`)* | [`charov_gemma4_e4b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_ridge_charov_gemma4_e4b.safetensors) (`95.59%`) | [`4layer_gemma4_e4b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_ridge_4layer_gemma4_e4b.safetensors) (`94.86%`) |
| **Gemma 4 E2B** ⭐ | `CLIPLoader` + `PlatosKeyPatchCLIP` ([`Comfy-Org/gemma-4`](https://huggingface.co/Comfy-Org/gemma-4/tree/main/text_encoders)) | ⭐ [**`pk_lora_vision_gemma4_e2b`**](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_lora_vision_gemma4_e2b.safetensors) *(+VLM `vis_lora`, `vis 86.3%`)* · [`pk_lora_gemma4_e2b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_lora_gemma4_e2b.safetensors) *(text-only, `cos 96.8%`, `H3 R² 0.864`)* | [`charov_gemma4_e2b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_ridge_charov_gemma4_e2b.safetensors) (`94.77%`) | [`4layer_gemma4_e2b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_ridge_4layer_gemma4_e2b.safetensors) (`94.46%`) |
| **Gemma 4 12B** | `CLIPLoader` + `PlatosKeyPatchCLIP` ([`Comfy-Org/gemma-4`](https://huggingface.co/Comfy-Org/gemma-4/tree/main/text_encoders)) | ⭐ [**`pk_lora_vision_gemma4_12b`**](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_lora_vision_gemma4_12b.safetensors) *(+VLM Vision, `vis 86.6%`)* · [`pk_lora_gemma4_12b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_lora_gemma4_12b.safetensors) *(text-only, `cos 97.3%`, `H3 R² 0.889`)* | [`charov_gemma4_12b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_ridge_charov_gemma4_12b.safetensors) (`95.26%`) | [`4layer_gemma4_12b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_ridge_4layer_gemma4_12b.safetensors) (`93.67%`) |
| **Inkling-2-Mini** | `PlatosKeyHFTextEncoderLoader` ([`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) | ⭐ [**`pk_lora_vision_inkling2_mini`**](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/inkling2/minimax_h3_32b_pk_lora_vision_inkling2_mini.safetensors) *(+VLM Vision, `vis 85.9%`)* · [`pk_lora_inkling2_mini`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/inkling2/minimax_h3_32b_pk_lora_inkling2_mini.safetensors) *(text-only, `cos 96.8%`, `H3 R² 0.863`)* | [`charov_inkling2_mini`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/inkling2/minimax_h3_32b_pk_ridge_charov_inkling2_mini.safetensors) (`93.52%`) | [`4layer_inkling2_mini`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/inkling2/minimax_h3_32b_pk_ridge_4layer_inkling2_mini.safetensors) (`96.23%`) |
| **Gemma 4 26B-A4B** | `PlatosKeyHFTextEncoderLoader` ([`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it)) | ⭐ [**`pk_lora_vision_gemma4_26b_a4b`**](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_lora_vision_gemma4_26b_a4b.safetensors) *(+VLM Vision, `vis 86.6%`)* · [`pk_lora_gemma4_26b_a4b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_lora_gemma4_26b_a4b.safetensors) *(text-only, `cos 97.4%`, `H3 R² 0.892`)* | [`charov_gemma4_26b_a4b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_ridge_charov_gemma4_26b_a4b.safetensors) (`95.32%`) | [`4layer_gemma4_26b_a4b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_ridge_4layer_gemma4_26b_a4b.safetensors) (`95.43%`) |
| **Gemma 4 31B** 🏆 | `CLIPLoader` + `PlatosKeyPatchCLIP` ([`text_encoders/`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/tree/main/text_encoders)) | ⭐ [**`pk_lora_vision_gemma4_31b`**](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_lora_vision_gemma4_31b.safetensors) *(+VLM Vision, `vis 86.8%`)* · [`pk_lora_gemma4_31b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_lora_gemma4_31b.safetensors) *(text-only, **cos 97.9%**, `H3 R² 0.912`)* | [`charov_gemma4_31b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_ridge_charov_gemma4_31b.safetensors) (`95.90%`) | [`4layer_gemma4_31b`](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/gemma4/minimax_h3_32b_pk_ridge_4layer_gemma4_31b.safetensors) (`95.97%`) |

---

## Quick Setup

1. **Install or update (`v0.4.2+` for Vision Tower / `v0.5.7+` for local calibration):**
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders.git
cd ComfyUI-H3-Text-Encoders && pip install -r requirements.txt
```
*(Already installed? Run `git pull` inside `ComfyUI-H3-Text-Encoders` and restart ComfyUI.)*

2. **Place files:**
```text
ComfyUI/models/
├── text_encoders/
│   ├── qwen3.5_9b_int8_convrot.safetensors
│   └── gemma4_e4b_it_fp8_scaled.safetensors
└── clip_projections/
    ├── minimax_h3_32b_pk_lora_vision_qwen3.5_9b.safetensors
    └── minimax_h3_32b_pk_lora_vision_gemma4_e4b.safetensors
```
Create `clip_projections/` if it does not exist, then press `R` in ComfyUI (or restart) to refresh the key list. Shared model folders also work: keys are found in a `clip_projections/` next to any `text_encoders/`, `diffusion_models/`, `checkpoints/` or `loras/` folder registered in ComfyUI (ComfyUI Desktop, `extra_model_paths.yaml` on another drive), or in any path you list under a `clip_projections:` entry in `extra_model_paths.yaml`.

3. **Wire in ComfyUI (`strength = 1.00`, `apply_to_pooled = False`):**
   - **Native ComfyUI encoders:** `Load CLIP` → **`Plato's Key Patch CLIP (H3 Plug & Play)`** → `MiniMax H3 Reference to Video` / `MiniMax H3 Image to Video`.
   - **Any HuggingFace model:** **`Plato's Key Load Any HF Text Encoder (H3)`** (`offload_to_cpu = True`) → `MiniMax H3 Reference to Video` / `MiniMax H3 Image to Video`.
   - Single-file `.safetensors` encoders in `text_encoders/` (e.g. `qwen3.5_9b_int8_convrot.safetensors`, `gemma4_e4b_it_fp8_scaled.safetensors`) always use `Load CLIP` + `Plato's Key Patch CLIP`; the HF loader only reads HuggingFace model folders or `hf:` repos.
   - **Calibrate ANY CLIP on your own machine (`v0.5.0+`):** Load any `donor_clip` + `target_clip` → **`Plato's Key Calibrate Any CLIP (Auto)`** (built-in offline multilingual corpus across EN/ZH/PT/ES/RU/JA + custom prompts, auto multi-layer, auto `1:1` vs `Char-Overlap` detection, sequential VRAM offload, auto-saves to `models/clip_projections/`, outputs live `patched_clip` + `metrics_report` + `key_path`).

---


### Projection and adapter strength

**Plato’s Key Patch CLIP** and **Plato’s Key HF Text Encoder Loader** expose three independent controls:

| Control | Effect |
| --- | --- |
| `strength` | Calibrated projection for text and visual tokens. Cross-dimension keys still emit the target width at zero strength. |
| `text_lora_strength` | Multiplier for the bundled text encoder LoRA. |
| `vision_lora_strength` | Multiplier for the bundled vision tower LoRA when encoding image references. |

> **Adapter controls only affect keys with the matching bundled LoRA.** A projection-only key
> ignores both controls. A key with only a text LoRA responds to `text_lora_strength` only.
> `vision_lora_strength` requires a bundled vision LoRA and image references. A vision projection
> (`W_vision`) alone does not include that LoRA.

The default is `1.0` for all three. Adapter strength `0.0` disables the corresponding LoRA while
keeping the projection active. Existing `.safetensors` keys work with these controls.

## Visual Showcases

### Explainer & 3-Way Comparison
[![MiniMax-H3 Plato's Key Explainer & 3-Way Comparison](showcase/H3_PlatosKey_X_Demo_Final_thumb.jpg)](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/showcase/H3_PlatosKey_X_Demo_Final.mp4)

### 4-Way Ref2VA & Pure T2VA Comparison
[![Multi-Layer 4-Way Showcase Video](showcase/H3_PlatosKey_MultiLayer_4Way_Showcase_thumb.jpg)](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/showcase/H3_PlatosKey_MultiLayer_4Way_Showcase.mp4)

### 10-Second 6-Way Action Stress Test (Qwen + Gemma 4 + Inkling-2-Mini)
[![10s 6-Way Action Showcase Video](showcase/H3_PlatosKey_10s_6Way_Action_Showcase_thumb.jpg)](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/showcase/H3_PlatosKey_10s_6Way_Action_Showcase.mp4)

---

## License

Apache 2.0 — see [LICENSE](LICENSE). Inspired by Stanford Hazy Research's [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key).


## Single quantized files (LatentFlow)

`Load Text Encoder .safetensors (transformers)` (category loaders) lists every `.safetensors` in `models/text_encoders/` and loads it through transformers (`Plato's Key Load Any HF Text Encoder` lists the quantized ones that name their base model too). It reads one quantized `.safetensors` in ComfyUI's layout, such as
`qwen4_35b_a3b_w4a8_gptq_ngram_bf16.safetensors` from
[TE-PK-Minimax-H3](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3) (written by
[LatentFlow](https://github.com/alisson-anjos/LatentFlow)). Put it in `models/text_encoders/`: it appears in the
dropdown when its metadata names the model it came from; otherwise set `base_model_repo`.

- The configuration and tokenizer of that model are downloaded once (no weights) into a hidden folder next to the file.
- Quantized matrices stay packed and are expanded layer by layer while encoding; in a mixture of experts only the
  experts the router picks. Qwen4-35B-A3B W4A8 encodes in about 21 GB of VRAM; tables over 1 GB (its n-gram table)
  stay on the CPU. Sharded int8 and floating-point tables serve the requested rows directly without concatenating
  the full table into a second allocation.
- Set `encoder_device` to `cpu` to run text and reference-image encoding in system RAM without using GPU VRAM for
  the encoder. This can take considerably longer than CUDA. The H3 sampler still uses its own device.
  With `encoder_device = auto`, `offload_to_cpu` moves the encoder back to RAM after encoding on CUDA.
- Enable `packed_experts` to try direct W4A8 expert matmuls on CUDA with compatible Qwen4 single-file
  checkpoints. This experimental option is off by default. It leaves the Plato’s Key projection and adapter strengths
  in place. The encoder uses the standard expert path on CPU or when the quantized kernel is unavailable.
- On Windows, the single-file loader uses direct reads with safetensors 0.8.0 or later. This avoids
  mapping the entire checkpoint into the system commit limit. The n-gram lookup still reads only the needed rows.
- Decoding uses comfy-kitchen (installed with ComfyUI).
- Qwen4 needs transformers from source until a release supports it:
  `pip install -U git+https://github.com/huggingface/transformers` (and `flash-linear-attention` for speed).
