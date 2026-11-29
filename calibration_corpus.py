"""Compact, zero-dependency multilingual calibration prompt generator for Plato's Key.

Generates 1,200+ diverse, high-entropy prompts across EN, ZH, PT, ES, RU, and JA covering:
- Cinematic multi-shot choreography (Shot 1 / Shot 2 / Shot 3)
- Quoted spoken dialogue (crucial for MiniMax-H3 audio/speech alignment)
- Ref2VA / subject descriptions, camera movement, physics, lighting, and visual styles.
"""

from __future__ import annotations

import random
from typing import List

HF_CALIBRATION_DATASET = "Alissonerdx/PlatosKey-H3-Calibration-Dataset"
HF_ALL_25_LANGS = [
    "en", "zh", "es", "pt", "fr", "de", "ja", "ko", "ru", "ar",
    "hi", "it", "tr", "pl", "vi", "th", "id", "nl", "uk", "sv",
    "fa", "he", "cs", "ro", "ms",
]

LANGUAGE_PRESETS = [
    "all (EN+ZH+PT+ES+RU+JA)",
    "hf:all_25_languages (50k)",
    "en_zh (English + Chinese)",
    "en_only",
    "zh_only",
    "pt_en (Portuguese + English)",
    "es_en (Spanish + English)",
    "ru_en (Russian + English)",
    "ja_en (Japanese + English)",
    "custom_only",
]

_PRESET_MAP = {
    "all (EN+ZH+PT+ES+RU+JA)": ["en", "zh", "pt", "es", "ru", "ja"],
    "en_zh (English + Chinese)": ["en", "zh"],
    "en_only": ["en"],
    "zh_only": ["zh"],
    "pt_en (Portuguese + English)": ["pt", "en"],
    "es_en (Spanish + English)": ["es", "en"],
    "ru_en (Russian + English)": ["ru", "en"],
    "ja_en (Japanese + English)": ["ja", "en"],
}

_BANK = {
    "en": {
        "subjects": [
            "a red-haired woman in a black leather jacket",
            "an elderly watchmaker with round brass spectacles",
            "a young street skateboarder wearing a faded denim vest",
            "a chef in a crisp white apron plating sizzling ramen",
            "a cybernetic courier carrying a glowing neon satchel",
            "a violinist in a velvet coat on a rainy cobblestone plaza",
            "a golden retriever leaping through autumn leaves",
            "a firefighter walking out of drifting amber smoke",
            "an astronaut floating inside a sunlit orbital cupola",
            "a ceramic potter shaping wet clay on a spinning wheel",
            "a jazz saxophonist leaning against a brick alleyway",
            "a mountain climber pausing on a wind-swept snowy ridge",
            "a barista pouring latte art into a stoneware cup",
            "a martial artist practicing fluid sword forms at dawn",
            "a vintage race car driver fastening leather gloves",
            "a botanist examining glowing bioluminescent ferns",
        ],
        "settings": [
            "inside a warm sunlit Parisian cafe",
            "on a rain-slicked neon Tokyo alleyway at midnight",
            "along a windy coastal cliff overlooking crashing waves",
            "in a bustling open-air Mediterranean spice market",
            "inside a quiet wood-paneled library with dust motes",
            "on a foggy wooden pier at golden sunrise",
            "in a futuristic glass atrium filled with hanging gardens",
            "on a crowded subway platform as a train rushes past",
            "in an ancient stone courtyard lit by flickering lanterns",
            "across a sunlit desert highway shimmering with heat",
            "inside an analog recording studio with glowing VU meters",
            "on a snowy rooftop overlooking city fireworks",
        ],
        "actions": [
            "pauses, looks straight into the lens, and speaks clearly",
            "picks up a warm ceramic mug, takes a slow sip, and smiles",
            "turns abruptly toward the doorway as shadows shift",
            "reaches forward to open a heavy wooden door",
            "laughs softly while adjusting a weathered canvas bag",
            "steps briskly forward as the camera tracks sideways",
            "glances over their shoulder with a determined expression",
            "lifts a hand to shield their eyes from golden sunlight",
        ],
        "quotes": [
            '"Welcome back, watch closely what happens next!"',
            '"Did you hear that? We need to move right now."',
            '"Take a look at this—every single detail is crystal clear."',
            '"Hold steady, the light is finally turning golden."',
            '"Wait a second, I think we found exactly what we came for."',
            '"Ready? Three, two, one, let us go!"',
            '"Nothing beats the sound of rain on an old city street."',
            '"Look right here and tell me what you see."',
        ],
        "cameras": [
            "Smooth 35mm handheld dolly-in, shallow depth of field, natural film grain.",
            "Dynamic side-angle tracking shot, anamorphic lens flare, crisp natural audio.",
            "Slow crane pull-back revealing the wide landscape, golden hour rim lighting.",
            "Steady Steadicam orbit, high-contrast chiaroscuro lighting, rich ambient sound.",
            "Close-up macro focus rack, soft bokeh background, cinematic color grading.",
        ],
        "shot2": [
            "Shot 2 (2.5-5s): Smooth cut to a wide exterior angle as they walk confidently down the sunlit street.",
            "Shot 2 (2.5-5s): Cut to an over-the-shoulder tracking shot as the environment comes alive with motion.",
            "Shot 2 (2.5-5s): Quick cut to a dramatic low-angle view capturing crisp reflections and flowing fabric.",
            "Shot 2 (2.5-5s): Cut to a gentle pull-back wide shot showing the full bustling scene at twilight.",
        ],
    },
    "zh": {
        "subjects": [
            "身穿黑色皮夹克的红发女子",
            "戴着圆框眼镜的老钟表匠",
            "在雨夜霓虹街头滑滑板的年轻人",
            "系着白色围裙正在拉面的厨师",
            "在古镇石板路上拉小提琴的音乐家",
            "身穿宇航服悬浮在空间站舷窗旁的宇航员",
            "在清晨竹林中练剑的武者",
            "正在手冲咖啡的咖啡师",
            "怀抱橘猫站在阳台上的女孩",
            "在传统茶馆里泡功夫茶的老人",
            "身穿汉服提着红灯笼的舞者",
            "在霓虹夜市摊位前拍照的旅行者",
        ],
        "settings": [
            "在阳光温暖的街角咖啡馆里",
            "在雨后反光的红灯笼夜市古街上",
            "在雾气缭绕的江南水乡木桥边",
            "在人声鼎沸的现代地铁站台上",
            "在夕阳余晖洒满的海岸悬崖上",
            "在灯光柔和的复古木质书店里",
            "在雪花飘落的北京胡同深处",
            "在赛博朋克风格的未来感高架桥下",
        ],
        "actions": [
            "停下脚步，微笑着看向镜头，清晰地说道",
            "端起温热的陶瓷杯轻抿一口，随后抬头说道",
            "转身推开玻璃门，迎着金色阳光走去",
            "从容地整理衣领，目光坚定地望向前方",
            "轻轻挥手示意，在人群中稳步穿行",
            "低头端详手中的物件，露出惊喜的神情",
        ],
        "quotes": [
            "“欢迎来到这里，快看看这个！”",
            "“今天的阳光真好，我们出发吧！”",
            "“注意看细节，每一个动作都非常流畅。”",
            "“你听到了吗？外面的雨刚刚停了。”",
            "“准备好了吗？三、二、一，开始！”",
            "“这条老街的夜景真是太美了。”",
        ],
        "cameras": [
            "电影级35毫米胶片质感，浅景深，自然环境音与清晰人声。",
            "流畅侧面跟拍运镜，柔和逆光勾勒轮廓，色彩层次丰富。",
            "广角缓推镜头，雨夜水面倒影清晰，动态自然真实。",
            "特写焦段平滑切换，温暖色调，电影感十足。",
        ],
        "shot2": [
            "镜头2（2.5-5秒）：平滑切换到电影级广角镜头，人物迈步走向灯火通明的街道。",
            "镜头2（2.5-5秒）：切到过肩跟拍视角，周围人群与光影自然流动。",
            "镜头2（2.5-5秒）：镜头缓缓拉远，展现完整的黄昏城市全景。",
        ],
    },
    "pt": {
        "subjects": [
            "uma mulher ruiva de jaqueta de couro preta",
            "um músico tocando violão em uma praça histórica",
            "um barista preparando café artesanal no balcão",
            "um skatista descendo uma ladeira ao pôr do sol",
            "uma pintora trabalhando em uma tela colorida no ateliê",
            "um pescador puxando redes em um píer de madeira",
            "uma corredora passando por uma avenida arborizada",
            "um chef finalizando um prato fumegante na cozinha",
        ],
        "settings": [
            "em um café aconchegante iluminado pelo sol da tarde",
            "em uma rua de paralelepípedos após a chuva",
            "em uma praia dourada com ondas quebrando ao fundo",
            "em um mercado aberto vibrante cheio de cores",
            "em uma biblioteca antiga com janelas altas",
            "em um mirante urbano durante o crepúsculo",
        ],
        "actions": [
            "olha diretamente para a câmera, sorri e diz com clareza",
            "segura uma xícara quente, dá um gole e comenta",
            "vira-se em direção à porta e caminha com confiança",
            "observa o horizonte enquanto o vento balança o cabelo",
        ],
        "quotes": [
            '"Bem-vindos, olha só o que acontece agora!"',
            '"Você viu isso? Cada detalhe ficou super nítido."',
            '"Vamos lá, a luz dourada está perfeita hoje!"',
            '"Escuta só o som da rua nesse fim de tarde."',
        ],
        "cameras": [
            "Estética de cinema 35mm, profundidade de campo rasa, áudio natural cristalino.",
            "Travelling lateral suave, luz dourada de fim de tarde, movimento fluido.",
            "Plano aberto cinematográfico com câmera na mão estável e cores ricas.",
        ],
        "shot2": [
            "Cena 2 (2.5-5s): Corte suave para um plano geral enquanto ela caminha pela calçada ensolarada.",
            "Cena 2 (2.5-5s): Corte dinâmico acompanhando o movimento com reflexos naturais na rua.",
        ],
    },
    "es": {
        "subjects": [
            "una mujer pelirroja con chaqueta de cuero negra",
            "un guitarrista tocando en una plaza empedrada",
            "un cocinero preparando tapas en una cocina abierta",
            "un ciclista avanzando por un bulevar arbolado",
            "una fotógrafa ajustando una cámara analógica antigua",
            "un bailarín ensayando bajo luces cálidas de escenario",
        ],
        "settings": [
            "en una cafetería soleada al aire libre",
            "en un callejón histórico iluminado por faroles",
            "frente a un acantilado costero al atardecer",
            "en un mercado tradicional lleno de vida",
            "en una estación de tren con vapor y luz dorada",
        ],
        "actions": [
            "mira a la cámara con una sonrisa cálida y dice claramente",
            "toma una taza de café humeante y habla con naturalidad",
            "gira hacia la salida y camina con paso firme",
            "observa el entorno mientras la cámara orbita suavemente",
        ],
        "quotes": [
            '"¡Hola a todos, miren lo que viene ahora!"',
            '"¿Escuchaste eso? La luz está increíble hoy."',
            '"Listos, tres, dos, uno, ¡vamos allá!"',
            '"Cada detalle se ve súper limpio y cinematográfico."',
        ],
        "cameras": [
            "Estilo cinematográfico en 35mm, enfoque suave, diálogo nítido y ambiente realista.",
            "Seguimiento lateral fluido, iluminación dorada de atardecer, grano sutil de película.",
        ],
        "shot2": [
            "Toma 2 (2.5-5s): Corte fluido a un plano general abierto caminando por la calle iluminada.",
            "Toma 2 (2.5-5s): Plano dinámico en ángulo bajo capturando el movimiento y los reflejos.",
        ],
    },
    "ru": {
        "subjects": [
            "рыжеволосая женщина в чёрной кожаной куртке",
            "уличный скрипач в тёплом шерстяном пальто",
            "бариста, наливающий кофе в керамическую чашку",
            "фотограф с плёночной камерой на заснеженной улице",
            "молодой архитектор с чертежами у большого окна",
            "путешественник с рюкзаком на горной тропе",
        ],
        "settings": [
            "в уютном солнечном кафе у окна",
            "на мокрой от дождя улице с тёплыми фонарями",
            "на оживлённой набережной в золотой час",
            "в старой библиотеке с мягким дневным светом",
            "на заснеженной площади вечернего города",
        ],
        "actions": [
            "смотрит прямо в камеру, улыбается и чётко говорит",
            "поднимает тёплую чашку, делает глоток и произносит",
            "поворачивается к выходу и уверенно идёт вперёд",
            "оглядывается через плечо под мягким закатным светом",
        ],
        "quotes": [
            "«Добро пожаловать, посмотрите на это!»",
            "«Вы это видели? Каждая деталь выглядит потрясающе.»",
            "«Поехали, свет сегодня просто идеальный!»",
            "«Прислушайтесь к звукам вечернего города.»",
        ],
        "cameras": [
            "Кинематографичная съёмка на 35мм, малая глубина резкости, чистый живой звук.",
            "Плавный боковой трекинг, тёплый закатный контровой свет, естественное движение.",
        ],
        "shot2": [
            "Кадр 2 (2.5-5с): Плавный переход на широкий план, персонаж идёт по освещённой улице.",
            "Кадр 2 (2.5-5с): Динамичный ракурс с мягким движением камеры и живой атмосферой.",
        ],
    },
    "ja": {
        "subjects": [
            "黒いレザージャケットを着た赤髪の女性",
            "雨上がりの路地で傘をさす若い写真家",
            "カウンターで丁寧にコーヒーを淹れるバリスタ",
            "夕暮れのホームで電車を待つ学生",
            "古い工房で陶器を作る職人",
            "ネオン街を歩くストリートダンサー",
        ],
        "settings": [
            "暖かい午後の光が差し込むカフェの中で",
            "提灯が揺れる雨上がりの古い商店街で",
            "海風が吹く夕暮れの展望台で",
            "桜並木が続く静かな川沿いで",
            "ネオンが反射する夜の渋谷の路地裏で",
        ],
        "actions": [
            "カメラをまっすぐ見つめて微笑み、はっきりと話す",
            "温かいカップを手に取り、穏やかに語りかける",
            "振り返ってドアを開け、光の中へ歩き出す",
        ],
        "quotes": [
            "「ようこそ、これから起きることをよく見ていてください！」",
            "「すごく綺麗ですね、さあ行きましょう。」",
            "「準備はいいですか？三、二、一、スタート！」",
        ],
        "cameras": [
            "シネマティックな35mmフィルム質感、浅い被写界深度、クリアな音声と環境音。",
            "滑らかなトラッキングショット、黄金色の逆光、自然な動き。",
        ],
        "shot2": [
            "カット2（2.5-5秒）：広角ショットへ滑らかに切り替わり、夕日の通りを歩いていく。",
            "カット2（2.5-5秒）：カメラがゆっくり引き、街全体の活気ある風景を映し出す。",
        ],
    },
}


def _load_prompts_from_file(path_str: str) -> List[str]:
    """Load prompts from a .txt (one per line), .jsonl ('prompt'/'text' key), or folder of .txt files."""
    import json
    from pathlib import Path

    raw = (path_str or "").strip().strip('"').strip("'")
    if not raw:
        return []
    p = Path(raw).expanduser()
    if not p.exists():
        return []
    out: List[str] = []
    if p.is_dir():
        for tp in sorted(p.glob("*.txt")):
            try:
                t = " ".join(tp.read_text(encoding="utf-8", errors="ignore").split())
                if t:
                    out.append(t)
            except Exception:
                continue
    elif p.suffix.lower() == ".jsonl":
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                t = rec.get("prompt") or rec.get("text") or rec.get("caption") or ""
                if isinstance(t, str) and t.strip():
                    out.append(" ".join(t.split()))
            except Exception:
                continue
    else:
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s:
                out.append(s)
    return out


def _fetch_hf_language_prompts(lang_codes: List[str], dataset_repo: str = HF_CALIBRATION_DATASET) -> List[str]:
    """Download per-language .txt files (~300 KB each) on demand from a HuggingFace calibration dataset."""
    from huggingface_hub import hf_hub_download

    repo = (dataset_repo or HF_CALIBRATION_DATASET).strip()
    valid_codes = [c.strip().lower() for c in lang_codes if c.strip().lower() in HF_ALL_25_LANGS]
    if not valid_codes:
        return []
    per_lang: List[List[str]] = []
    for code in valid_codes:
        try:
            fp = hf_hub_download(
                repo_id=repo,
                filename=f"text_multilingual/prompts_{code}.txt",
                repo_type="dataset",
            )
            with open(fp, encoding="utf-8", errors="ignore") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            if lines:
                per_lang.append(lines)
        except Exception as e:
            print(f"[Plato's Key] Could not fetch HF prompts for '{code}' from {repo}: {e}", flush=True)
    if not per_lang:
        return []
    # Interleave evenly across requested languages
    out: List[str] = []
    max_len = max(len(lst) for lst in per_lang)
    for i in range(max_len):
        for lst in per_lang:
            if i < len(lst):
                out.append(lst[i])
    return out


def build_calibration_prompts(
    num_prompts: int = 400,
    language_preset: str = "all (EN+ZH+PT+ES+RU+JA)",
    custom_prompts: str = "",
    seed: int = 42,
    hf_languages: str = "",
    custom_prompts_file: str = "",
    hf_dataset_repo: str = HF_CALIBRATION_DATASET,
) -> List[str]:
    """Return `num_prompts` diverse multilingual calibration prompts (deterministic by seed)."""
    rng = random.Random(seed)
    prompts: List[str] = []

    # 1. Include user-supplied custom prompts (inline + optional file/folder)
    if custom_prompts and custom_prompts.strip():
        for line in custom_prompts.splitlines():
            s = line.strip()
            if s:
                prompts.append(s)
    if custom_prompts_file and custom_prompts_file.strip():
        prompts.extend(_load_prompts_from_file(custom_prompts_file))

    if language_preset == "custom_only":
        seen_c = set()
        dedup = [p for p in prompts if not (p in seen_c or seen_c.add(p))]
        if dedup:
            return dedup[:num_prompts]
        # Fallback if user selected custom_only without supplying any custom prompts
        language_preset = "all (EN+ZH+PT+ES+RU+JA)"

    # 2. Optional on-demand HF 25-language corpus (`hf_languages` or `hf:all_25_languages (50k)`)
    hf_codes: List[str] = []
    if hf_languages and hf_languages.strip():
        raw_c = hf_languages.strip().lower()
        if raw_c == "all":
            hf_codes = list(HF_ALL_25_LANGS)
        else:
            hf_codes = [c.strip() for c in raw_c.replace(";", ",").split(",") if c.strip()]
    elif language_preset == "hf:all_25_languages (50k)":
        hf_codes = list(HF_ALL_25_LANGS)

    if hf_codes:
        hf_pool = _fetch_hf_language_prompts(hf_codes, dataset_repo=hf_dataset_repo)
        if hf_pool:
            rng.shuffle(hf_pool)
            seen_h = set(prompts)
            for p in hf_pool:
                if len(prompts) >= num_prompts:
                    break
                if p not in seen_h:
                    seen_h.add(p)
                    prompts.append(p)
            if len(prompts) >= num_prompts:
                return prompts[:num_prompts]

    langs = _PRESET_MAP.get(language_preset, ["en", "zh", "pt", "es", "ru", "ja"])
    seen = set(prompts)
    # 2. Generate balanced multi-shot, dialogue, and descriptive prompts across chosen languages
    idx = 0
    max_tries = max(num_prompts * 10, 2000)
    tries = 0
    while len(prompts) < num_prompts and tries < max_tries:
        tries += 1
        lang = langs[idx % len(langs)]
        idx += 1
        b = _BANK[lang]
        subj = rng.choice(b["subjects"])
        sett = rng.choice(b["settings"])
        act = rng.choice(b["actions"])
        quote = rng.choice(b["quotes"])
        cam = rng.choice(b["cameras"])
        s2 = rng.choice(b["shot2"])

        mode = tries % 4
        if mode == 0:
            # Multi-shot + spoken dialogue
            if lang == "zh":
                p = f"镜头1（0-2.5秒）：{subj}{sett}，{act}：{quote} {s2} {cam}"
            elif lang == "pt":
                p = f"Cena 1 (0-2.5s): {subj.capitalize()} {sett}, {act}: {quote} {s2} {cam}"
            elif lang == "es":
                p = f"Toma 1 (0-2.5s): {subj.capitalize()} {sett}, {act}: {quote} {s2} {cam}"
            elif lang == "ru":
                p = f"Кадр 1 (0-2.5с): {subj.capitalize()} {sett}, {act}: {quote} {s2} {cam}"
            elif lang == "ja":
                p = f"カット1（0-2.5秒）：{sett}{subj}が{act}。{quote} {s2} {cam}"
            else:
                p = f"Shot 1 (0-2.5s): Medium close-up of {subj} {sett}, who {act}: {quote} {s2} {cam}"
        elif mode == 1:
            # Pure descriptive single-shot
            if lang in ("zh", "ja"):
                p = f"{sett}{subj}，{act}。{cam}"
            else:
                p = f"{subj.capitalize()} {sett}, {act}. {cam}"
        elif mode == 2:
            # Reference-style <Picture 1> prompt
            if lang == "zh":
                p = f"来自<Picture 1>的{subj}{sett}，{act}：{quote} {cam}"
            elif lang == "ja":
                p = f"<Picture 1>の{subj}が{sett}{act}。{quote} {cam}"
            elif lang == "pt":
                p = f"Retrato de <Picture 1>, {subj} {sett}, que {act}: {quote} {cam}"
            elif lang == "es":
                p = f"Retrato de <Picture 1>, {subj} {sett}, que {act}: {quote} {cam}"
            elif lang == "ru":
                p = f"Персонаж из <Picture 1>, {subj} {sett}, {act}: {quote} {cam}"
            else:
                p = f"The subject from <Picture 1>, {subj} {sett}, {act}: {quote} {cam}"
        else:
            # Concise short prompt (for implicit-nuance alignment)
            if lang in ("zh", "ja"):
                p = f"{subj}{sett}。{quote}"
            else:
                p = f"{subj.capitalize()} {sett}. {quote}"

        if p not in seen:
            seen.add(p)
            prompts.append(p)

    return prompts[:num_prompts]
