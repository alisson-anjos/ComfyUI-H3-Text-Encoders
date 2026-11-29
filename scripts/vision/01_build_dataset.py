"""Build a diverse multi-image (1-9 images/prompt) & 5-language (EN/ZH/PT/ES/RU) vision calibration dataset
from public `lmms-lab/flickr30k` images for Plato's Key `W_vision` & `vis_lora` calibration."""

import json, random
from pathlib import Path
from PIL import Image
from datasets import load_dataset

OUT = Path("./vision_calib")
IMG_DIR = OUT / "imgs"
IMG_DIR.mkdir(parents=True, exist_ok=True)
random.seed(42)


def resize_mult32(im: Image.Image, max_side: int) -> Image.Image:
    w, h = im.size
    scale = min(max_side / max(w, h), 1.0)
    nw = max(64, int(round(w * scale / 32.0)) * 32)
    nh = max(64, int(round(h * scale / 32.0)) * 32)
    return im.resize((nw, nh), Image.Resampling.BICUBIC) if (nw, nh) != (w, h) else im


MULTISHOT_TEMPLATES = {
    "en": [
        'Shot 1 (0-3s): Medium close-up of the subject from <Picture 1> in natural daylight, looking at the camera and saying: "Watch closely, here we go!" Shot 2 (3-6s): Cut to a smooth tracking shot as they turn and walk across the scene.',
        'Shot 1: <Picture 1> enters the frame from the left and pauses in front of <Picture 2>. Shot 2: Cut to an over-the-shoulder angle as the lighting shifts to golden hour.',
    ],
    "zh": [
        '镜头1（0-3秒）：来自<Picture 1>的人物在温暖的阳光下微笑着看向镜头，清晰地说道：“大家好，欢迎来到这里，快看看这个！” 镜头2（3-6秒）：切换为侧面跟拍镜头，人物转身迈步走向窗边。',
        '镜头1：<Picture 1>中的人物走向<Picture 2>的场景，神情自然。镜头2：切换到广角运动镜头，光影层次丰富，动作流畅自然。',
    ],
    "pt": [
        'Cena 1 (0-3s): Plano médio fechado da pessoa de <Picture 1> sob luz natural, olhando para a câmera e dizendo: "Bem-vindos, olha só isso aqui!" Cena 2 (3-6s): Corte para um plano lateral acompanhando o movimento.',
        'Cena 1: O personagem de <Picture 1> interage com o ambiente de <Picture 2> sob luz dourada. Cena 2: Corte para um ângulo dinâmico em movimento cinematográfico.',
    ],
    "es": [
        'Toma 1 (0-3s): Plano medio corto del personaje de <Picture 1> bajo luz natural, mirando a la cámara y diciendo: "¡Hola a todos, miren esto!" Toma 2 (3-6s): Corte a un seguimiento lateral mientras camina.',
        'Toma 1: El sujeto de <Picture 1> aparece junto al entorno de <Picture 2> con iluminación cálida. Toma 2: Corte dinámico en ángulo amplio con atmósfera realista.',
    ],
    "ru": [
        'Кадр 1 (0-3с): Средний крупный план персонажа из <Picture 1> в тёплом дневном свете, он смотрит в камеру и чётко говорит: «Добро пожаловать, посмотрите на это!» Кадр 2 (3-6с): Переход на плавный боковой трекинг.',
        'Кадр 1: Персонаж из <Picture 1> появляется в обстановке из <Picture 2> при золотом закатном свете. Кадр 2: Динамичный кинематографичный переход с естественным движением.',
    ],
}

MULTIREF_PROMPTS = {
    "en": lambda n: f"Shot 1: A cinematic multi-reference scene combining {', '.join(f'<Picture {i}>' for i in range(1, n+1))} with coherent lighting and natural motion. Shot 2: Smooth camera pan connecting <Picture 1> and <Picture {n}>.",
    "zh": lambda n: f"镜头1：融合{'、'.join(f'<Picture {i}>' for i in range(1, n+1))}的多参考电影级画面，光影自然统一。镜头2：流畅的运镜将<Picture 1>与<Picture {n}>自然衔接在一起。",
    "pt": lambda n: f"Cena 1: Uma cena cinematográfica combinando {', '.join(f'<Picture {i}>' for i in range(1, n+1))} com iluminação coerente e movimento natural. Cena 2: Movimento suave conectando <Picture 1> e <Picture {n}>.",
    "es": lambda n: f"Toma 1: Escena cinematográfica que combina {', '.join(f'<Picture {i}>' for i in range(1, n+1))} con iluminación coherente y movimiento fluido. Toma 2: Paneo suave conectando <Picture 1> con <Picture {n}>.",
    "ru": lambda n: f"Кадр 1: Кинематографичная сцена, объединяющая {', '.join(f'<Picture {i}>' for i in range(1, n+1))} с единым освещением и плавным движением. Кадр 2: Плавный переход от <Picture 1> к <Picture {n}>.",
}


def main(n_images: int = 400):
    ds = load_dataset("lmms-lab/flickr30k", split="test", streaming=True)
    single_pool, multi_pool = [], []
    for idx, row in enumerate(ds):
        if len(single_pool) >= n_images:
            break
        im = row["image"].convert("RGB")
        cap = row["caption"][0] if isinstance(row["caption"], list) else str(row["caption"])
        fn_s, fn_m = f"img_{idx:04d}_s.jpg", f"img_{idx:04d}_m.jpg"
        resize_mult32(im, 512).save(IMG_DIR / fn_s, quality=92)
        resize_mult32(im, 352).save(IMG_DIR / fn_m, quality=90)
        single_pool.append((fn_s, cap.strip()))
        multi_pool.append(fn_m)

    langs = ["en", "zh", "pt", "es", "ru"]
    manifest = []
    # 1. Single-image descriptive prompts
    for fn_s, cap in single_pool[:200]:
        manifest.append({"images": [fn_s], "prompt": f"A cinematic video of <Picture 1>: {cap}", "cat": "single", "lang": "en"})
    # 2. Multilingual multi-shot prompts (20 per language)
    ptr = 200
    for lang in langs:
        for j in range(20):
            tpl = MULTISHOT_TEMPLATES[lang][j % len(MULTISHOT_TEMPLATES[lang])]
            if "<Picture 2>" in tpl:
                ims = [single_pool[ptr % len(single_pool)][0], single_pool[(ptr + 1) % len(single_pool)][0]]
                ptr += 2
            else:
                ims = [single_pool[ptr % len(single_pool)][0]]
                ptr += 1
            manifest.append({"images": ims, "prompt": tpl, "cat": "multishot", "lang": lang})
    # 3. Multi-image RefPack prompts (2 to 9 images in one prompt!)
    n_counts = [2]*20 + [3]*20 + [4]*13 + [5]*12 + [6]*13 + [7]*12 + [8]*10 + [9]*10
    random.shuffle(n_counts)
    for k, n_im in enumerate(n_counts):
        lang = langs[k % len(langs)]
        manifest.append({"images": random.sample(multi_pool, n_im), "prompt": MULTIREF_PROMPTS[lang](n_im), "cat": f"multiref_{n_im}", "lang": lang})

    random.shuffle(manifest)
    for i, item in enumerate(manifest):
        item["split"] = "val" if i < 40 else "train"
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Saved {len(manifest)} prompts to {OUT / 'manifest.json'}")


if __name__ == "__main__":
    main()
