# `pk_lora` Architecture — Forced Qwen-Segmentation + Multi-Layer Plato's Key + Bundled TE LoRA

Cross-family text encoders (such as **Google Gemma 4** SentencePiece or **Inkling-2-Mini**) tokenize prompts differently from MiniMax-H3's native **`Qwen3-VL-32B`** BPE tokenizer. Purely linear cross-tokenizer projections (`charov` / `4layer`) work well for single-shot visuals, but hit a ceiling (`cos ≈ 0.90`) on complex multi-shot prompts and spoken dialogue.

`*_pk_lora_*.safetensors` solves this inside **1 single `.safetensors` file**, using **1 single Text Encoder** and **zero DiT changes**.

![Plato's Key + Forced Qwen Segmentation + Bundled TE LoRA Architecture](../showcase/H3_PlatosKey_v030_PK_LoRA_Diagram.png)

## How It Works

1. **Forced Qwen-Token Segmentation (`94.74%` exact 1:1 match on Gemma 4):**
   - The prompt is first tokenized with Qwen3's BPE tokenizer (`<1 ms` CPU, `0 VRAM`).
   - Each Qwen subword piece is encoded independently with the donor tokenizer so every Qwen token boundary is an exact donor token boundary (eliminating cross-boundary subword bleed).
   - After the forward pass, the hidden state at the last donor sub-token of each Qwen piece is selected, yielding an exact `[B, T_qwen, D]` grid.

2. **Bundled Rank-32 Text Encoder LoRA (`te_lora.*`):**
   - A lightweight Rank-32 LoRA is stored inside the same `.safetensors` file alongside the Plato's Key weights (`has_te_lora = "true"`).
   - At inference time, ComfyUI applies the LoRA via temporary PyTorch forward hooks on the language-model linear layers (skipping vision/audio towers) and removes them immediately after encoding.
   - Because hooks operate on activations rather than merging into base weights, the **same single `.safetensors` file** works identically on **`bf16`**, **`fp8_scaled`**, **`int8_convrot`**, **`w4a8`**, and **`nvfp4`** with **zero permanent VRAM overhead**.

3. **Multi-Layer Plato's Key Projection:**
   - Hidden states from 5–6 intermediate layers (including `layer 0` lexical embeddings) are concatenated and projected into MiniMax-H3's native **5,120-dim `Qwen3-VL-32B` (layer 49)** space.
   - Stage 1 initializes the projection with exact closed-form ForcedSeg-20k Ridge; Stage 2 jointly optimizes the LoRA + projection with MiniMax-H3's `condition_proj` functional loss and `5×` weighting on quoted spoken dialogue.

## Automatic `inject_token0_sink` Toggle (`v0.3.3+`, ON by default)

Both `PlatosKeyPatchCLIP` and `PlatosKeyHFTextEncoderLoader` include **`inject_token0_sink`** (default **`True`**):
- Native `Qwen3-VL-32B` layer 49 places a large, near-constant Attention Sink vector on Token 0 (`rms ≈ 224`, `cos = 0.99998` across 8,000 prompts).
- Restoring this 20 KB vector in `<0.01 ms` (matching MiniMax's own `TextConnector.sink_embedding`) eliminates clipped/unfinished opening words at the start of generated videos across **all** H3 keys (`Qwen 3.5`, `Qwen 3.8`, `Gemma 4`, `Inkling-2-Mini`).
- Can be toggled **`False`** anytime if you prefer legacy un-injected behavior.

---

## Experimental VLM Vision Architecture (`*_pk_lora_vision_*.safetensors`, `v0.4.0–v0.4.2`)

MiniMax-H3's native `Qwen3-VL-32B` encoder processes both text tokens (`minimax_token_tags = 1`) and reference/keyframe visual tokens (`minimax_token_tags = 0`) in a single prefill pass (truncated at LM layer 50, no `lm_head`, no autoregressive generation). Standard text-only `*_pk_lora_*.safetensors` keys skip VLM vision tokens (relying on the DiT's Video VAE reference latents), which works great for T2VA and simple single-ref prompts, while **`*_pk_lora_vision_*.safetensors`** adds native VLM vision routing inside the same single `.safetensors` file:

1. **Dedicated Vision Projection (`W_vision`) + Outlier Sink Filtering:**
   - Visual hidden states occupy a distinct subspace from text tokens (`rms ≈ 4.0` vs text).
   - **Critical detail:** `<0.5%` of `Qwen3-VL-32B` visual tokens are extreme attention-sink outliers (`rms > 40`, up to `~320`). Filtering `tok_rms < 40.0` before fitting closed-form Ridge `W_vision` (`vision_R`, `vision_donor_mean`, `vision_target_mean`) prevents regression collapse (`R² = -0.01` → `R² = 0.35–0.46`).
   - Calibrated on **420 diverse prompts / 1,002 image slots** covering single-ref, **multi-image RefPacks (2 to 9 images in the same prompt)**, multi-shot scenes, and **5 languages (EN, ZH, PT, ES, RU)**.

2. **Cross-Family 2D Spatial Grid Alignment (Gemma 4 & Inkling-2-Mini):**
   - `Qwen 3.5 / 3.8` share `Qwen3-VL-32B`'s exact `32 px` patch-merge grid (`1:1` token match).
   - `Google Gemma 4` (`48 px` aspect-ratio-preserving grid, up to 280 tokens) and `Inkling-2-Mini` (`40 px` grid) are aligned onto `Qwen3-VL-32B`'s exact `(H_q, W_q)` 2D spatial grid via **2D bilinear interpolation** during calibration. Because `W_vision` is linear, at inference time each donor simply projects its native 2D vision tokens directly with zero resampling overhead.

3. **Bundled Rank-16 Vision Tower LoRA (`vis_lora.*`, `v0.4.2+`):**
   - On all `Qwen 3.5 / 3.8` models (and `Gemma 4 E4B / E2B`), a lightweight Rank-16 LoRA (`vis_lora.<module>.lora_{A,B}`, `~10–20 MB`) is jointly fine-tuned with `W_vision` using `0.5 * MSE + 2.0 * (1 - cos)` while keeping the entire `language_model` + `te_lora` **100% frozen**.
   - At inference time, ComfyUI activates `vis_lora` forward hooks **only on vision tower modules** (`visual`, `vision_model`, `vision_tower`, `multi_modal_projector`) and **only when images are present** — guaranteeing **zero impact on text-only prompts** and full compatibility across `bf16`, `fp8`, `int8`, `w4a8`, and `nvfp4`.
   - Supported automatically in both `PlatosKeyPatchCLIP` (native ComfyUI loaders) and `PlatosKeyHFTextEncoderLoader` (`transformers` loaders).

4. **Automatic Routing & `minimax_token_tags`:**
   - When `minimax_ref_items` (Ref2VA / RefPacks) or `images` (FL2VA / FLF2V / H3-Image) are passed, the node routes images through the donor's native Vision Tower (`<|vision_start|><|image_pad|><|vision_end|>` for Qwen, `<|image><|image|><image|>` for Gemma 4, native image token for Inkling-2-Mini), projects `tag = 0` spans with `W_vision` and `tag = 1` spans with `pk_lora`, and emits exact `minimax_token_tags`.

### All 11/11 `pk_lora_vision` Validation Metrics (420 Prompts / 1–9 Images / 5 Languages)

| Model | Vision Components Bundled | Val Vision Cos | Val Vision `R²` |
|---|---|---|---|
| **Qwen 3.5 9B** 🏆 | `W_vision` + `vis_lora` (r=16) | **89.50%** | **0.4925** |
| **Qwen 3.8 27B** 🏆 | `W_vision` + `vis_lora` (r=16) | **89.30%** | **0.4842** |
| **Qwen 3.5 4B** | `W_vision` + `vis_lora` (r=16) | **88.90%** | **0.4627** |
| **Qwen 3.5 2B** | `W_vision` + `vis_lora` (r=16) | **88.52%** | **0.4430** |
| **Qwen 3.5 0.8B** | `W_vision` + `vis_lora` (r=16) | **87.44%** | **0.3893** |
| **Gemma 4 31B** | `W_vision` (2D Bilinear Ridge) | **86.79%** | **0.3550** |
| **Gemma 4 12B** | `W_vision` (2D Bilinear Ridge, Unified) | **86.60%** | **0.3455** |
| **Gemma 4 26B-A4B** | `W_vision` (2D Bilinear Ridge) | **86.56%** | **0.3445** |
| **Gemma 4 E4B** | `W_vision` + `vis_lora` (r=16) | **86.43%** | **0.3371** |
| **Gemma 4 E2B** | `W_vision` + `vis_lora` (r=16) | **86.34%** | **0.3330** |
| **Inkling-2-Mini** | `W_vision` (2D Bilinear Ridge) | **85.93%** | **0.3129** |

> **Why `pk_lora_vision` is kept separate from `pk_lora`:** Both variants are published side-by-side so users who prefer smaller files or pure Video-VAE reference conditioning can keep using standard `*_pk_lora_*.safetensors`, while users testing multi-ref / RefPacks / FL2VA can opt into `*_pk_lora_vision_*.safetensors`.
