# Vision Calibration & Vision Tower LoRA (`W_vision` + `vis_lora`) Scripts

Reproducible scripts for calibrating dedicated `W_vision` projections and Rank-16 Vision Tower LoRAs (`vis_lora`) for MiniMax-H3 (`Qwen3-VL-32B` Layer-50 space):

1. **`01_build_dataset.py`** — Builds a balanced 410-prompt dataset from public `lmms-lab/flickr30k` covering single-image, multi-shot scenes in 5 languages (`EN / ZH / PT / ES / RU`), and multi-image RefPacks (`2–9` images per prompt).
2. **`02_extract_32b_targets.py`** — Runs `Qwen/Qwen3-VL-32B-Instruct` truncated at LM Layer 50 (matching MiniMax-H3's exact conditioning space) to cache ground-truth 5,120-dim vision target tokens.
3. **`03_calibrate_qwen_vision.py`** / **`04_calibrate_gemma4_vision.py`** — Fits closed-form Ridge `W_vision` with `<0.5%` vision sink outlier filtering (`rms < 40.0`) and 2D bilinear grid alignment (for cross-family vision towers like Gemma 4).
4. **`05_train_vision_lora.py`** — Jointly fine-tunes a lightweight Rank-16 Vision Tower LoRA (`vis_lora.*`) + `W_vision` with Cosine + MSE loss while keeping the entire `language_model` + `te_lora` 100% frozen, then bundles everything into a single `*_pk_lora_vision_*.safetensors` file.
