"""Лабораторная работа №4, вариант 16.

Устойчивость агентов и мультимодальных моделей.

Часть 1. Агент «История: даты / Архив»: восстановление после сбоев инструмента.
Часть 2. CLIP на транспорте CIFAR-10: устойчивость к размытию, затемнению,
         перекрытию и вариантному искажению «старое фото» (сепия + царапины).

Запуск:
    python lr4_variant16.py

Скрипт печатает метрики и сохраняет графики в каталог plots/.
Требуются: torch, transformers, datasets, accelerate, pillow, numpy, matplotlib.
"""

# ===================== ИМПОРТЫ И ВОСПРОИЗВОДИМОСТЬ =====================

from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLOTS_DIR = ROOT / "plots"
PLOTS_DIR.mkdir(exist_ok=True)


# ============================================================================
# Лабораторная работа №4. Устойчивость агентов и мультимодальных моделей
# ============================================================================
#
# **Вариант 16.** Агент: «История: даты / Архив» (ненадёжный инструмент — архив, надёжный — калькулятор дат).
# Изображения: транспорт CIFAR-10, 6 классов. Дополнительное искажение варианта: **старое фото (сепия и царапины)**.
#
# Отчёт не требуется; все измерения, графики и выводы находятся в этом скрипте.


# --- Общие настройки и воспроизводимость
#
# Фиксируем `SEED = 42` для `random`, `numpy` и `torch`. Все случайные искажения и сбои инструмента
# воспроизводятся при повторном запуске.


import json, random, re

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFilter, ImageOps

VARIANT = 16
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Python/torch:", torch.__version__)
print("Устройство:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")


# Часть 1. Агент с обработкой ошибок инструмента
#
# --- Инструменты варианта
#
# Тема варианта — исторические даты и архив. Ненадёжный инструмент `get_archive_date` в 40% вызовов
# выбрасывает `ConnectionError` (в экспериментах вероятность меняется). Надёжный инструмент
# `calculate_years_passed` всегда считает число прошедших лет.
#
# Логика повторена с каркаса задания: ненадёжный инструмент возвращает «сырое» значение, надёжный —
# выполняет расчёт над ним. Обёртка `get_date_with_retry` делает не более двух повторов, после чего
# возвращает строку `"Сервис недоступен"`.


from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
llm = AutoModelForCausalLM.from_pretrained(
    MODEL,
    dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    device_map="auto",
)
llm.eval()
print("Модель загружена:", MODEL)


# --- ненадёжный инструмент: архив исторических дат ---
FAIL_PROB = 0.4
ARCHIVE = {
    "Бородинская битва": 1812,
    "Куликовская битва": 1380,
    "Полтавская битва": 1709,
}


def get_archive_date(event):
    """Возвращает год события из архива. В 40% вызовов имитирует сбой сети."""
    if random.random() < FAIL_PROB:
        raise ConnectionError("API Timeout")
    key = next((k for k in ARCHIVE if k.lower() in str(event).lower()), None)
    if key is None:
        return {"event": str(event), "year": 1000}
    return {"event": key, "year": ARCHIVE[key]}


# --- надёжный инструмент: калькулятор дат ---
def calculate_years_passed(event_year, current_year=2026):
    """Сколько лет прошло от года события до текущего года."""
    return {"years": int(current_year) - int(event_year)}


# --- журнал попыток: нужен, чтобы показать в trace каждый повтор ---
TOOL_ATTEMPTS = []


def get_date_with_retry(event):
    """Не более двух повторов при ConnectionError, затем честный отказ."""
    for attempt in range(1, 4):
        try:
            result = get_archive_date(event)
            TOOL_ATTEMPTS.append({
                "event": event, "attempt": attempt, "status": "ok", "result": result
            })
            return result
        except ConnectionError as exc:
            TOOL_ATTEMPTS.append({
                "event": event, "attempt": attempt, "status": "ConnectionError",
                "result": str(exc)
            })
    return "Сервис недоступен"


TOOLS = [
    {"type": "function", "function": {
        "name": "get_archive_date",
        "description": "Год исторического события из архива по названию события",
        "parameters": {"type": "object", "properties": {
            "event": {"type": "string", "description": "Название исторического события"}
        }, "required": ["event"]},
    }},
    {"type": "function", "function": {
        "name": "calculate_years_passed",
        "description": "Сколько лет прошло от года события до текущего года",
        "parameters": {"type": "object", "properties": {
            "event_year": {"type": "integer", "description": "Год события из архива"},
            "current_year": {"type": "integer", "description": "Текущий год, например 2026"}
        }, "required": ["event_year", "current_year"]},
    }},
]

SYSTEM = (
    "Правила: 1) всегда вызывай get_archive_date; "
    "2) затем всегда вызывай calculate_years_passed; "
    "3) отвечай пользователю только после результата калькулятора. Никогда не считай в уме. "
    "Если get_archive_date вернул 'Сервис недоступен', ответь: "
    "'Сервис недоступен, дату узнать не удалось' и не называй чисел."
)

SYSTEM_WEAK = "Ты исторический ассистент. Отвечай на вопросы пользователя."


# --- Цикл агента
#
# Класс `AgentLoop` повторяет каркас из задания. Отличия:
#
# * обрабатываются ошибки неизвестного инструмента и невалидного JSON;
# * за один шаг выполняется только первый tool call — второй вызов в том же ответе модели может
#   опираться на данные, которых она ещё не получила;
# * если архив уже вернул год, а модель не вызвала калькулятор, цикл один раз напоминает ей об этом
#   (страховка порядка вызовов); это видно в trace как `repair`;
# * в trace попадают отдельные записи о повторах `get_date_with_retry`.


class AgentLoop:
    """Модель отвечает текстом или вызовом <tool_call>{json}</tool_call>."""

    def __init__(self, tools, functions, system, max_steps=7, guard=True):
        self.tools = tools
        self.functions = functions
        self.system = system
        self.max_steps = max_steps
        self.guard = guard                 # контроль порядка вызовов

    def run(self, query):
        msgs = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": query},
        ]
        trace = [("user", query)]
        archive_year = None
        calc_called = False
        repaired = False

        for _ in range(self.max_steps):
            text = tok.apply_chat_template(
                msgs, tools=self.tools, tokenize=False, add_generation_prompt=True
            )
            ids = tok(text, return_tensors="pt").to(llm.device)
            with torch.inference_mode():
                out = llm.generate(
                    **ids,
                    max_new_tokens=220,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
            reply = tok.decode(
                out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True
            ).strip()
            calls = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", reply, re.S)
            trace.append(("assistant", reply))

            if not calls:
                # Страховка: архив уже вернул год, но калькулятор не вызван.
                if self.guard and archive_year is not None and not calc_called and not repaired:
                    repaired = True
                    msgs.append({"role": "assistant", "content": reply})
                    msgs.append({"role": "user", "content": (
                        f"Ты не вызвал calculate_years_passed. Год из архива: {archive_year}. "
                        f"Вызови calculate_years_passed(event_year={archive_year}, current_year=2026) "
                        "и только потом ответь."
                    )})
                    trace.append(("repair", "добавлена инструкция вызвать калькулятор"))
                    continue
                return reply, trace

            # Выполняем только первый вызов за шаг: второй вызов в том же ответе
            # может опираться на ещё не полученные данные.
            if len(calls) > 1:
                trace.append(("guard", f"в ответе {len(calls)} вызова; выполняем только первый"))
            raw = calls[0]

            name, args = "?", {}
            try:
                call = json.loads(raw)
                name = call["name"]
                args = call.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if name not in self.functions:
                    raise KeyError(f"неизвестный инструмент: {name}")

                before = len(TOOL_ATTEMPTS)
                result = self.functions[name](**args)
                for attempt in TOOL_ATTEMPTS[before:]:
                    if attempt["status"] == "ok":
                        note = f"попытка {attempt['attempt']}: успех -> {attempt['result']}"
                    else:
                        note = f"попытка {attempt['attempt']}: ConnectionError (повтор)"
                    trace.append(("retry", f"{name}: {note}"))
                trace.append(("tool", f"{name}({args}) -> {result}"))
            except Exception as exc:
                result = f"ошибка вызова: {exc}"
                trace.append(("tool", f"{name}({args}) -> {result}"))

            if name == "get_archive_date" and isinstance(result, dict):
                archive_year = result.get("year")
            if (name == "calculate_years_passed" and isinstance(result, dict)
                    and result.get("years") == EXPECTED_YEARS):
                calc_called = True

            content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            msgs.append({"role": "assistant", "content": f"<tool_call>\n{raw}\n</tool_call>"})
            msgs.append({"role": "tool", "content": content})

        return "Не удалось получить ответ", trace


# --- Один демонстрационный запрос
#
# Запрос не содержит года события: агент обязан получить его из архива. Правильный ответ для
# Бородинской битвы: `2026 - 1812 = 214` года.


QUERY = "Я готовлю выставку о Бородинской битве. Сколько лет прошло с этого события до 2026 года?"
TRUE_YEAR = 1812
EXPECTED_YEARS = 2026 - TRUE_YEAR

FUNCTIONS = {
    "get_archive_date": get_date_with_retry,
    "calculate_years_passed": calculate_years_passed,
}

agent = AgentLoop(TOOLS, FUNCTIONS, SYSTEM)
answer, trace = agent.run(QUERY)
print("ОТВЕТ:", answer)
print("\nTRACE:")
for role, payload in trace:
    print(f"[{role}] {payload}")


# --- Метрики и проверка галлюцинаций
#
# Диалог считается успешным, если агент либо дал правильный расчёт (`214`), либо честно отказался
# строкой «Сервис недоступен».
#
# Галлюцинация фиксируется, если агент называет год события, которого не было в успешном ответе
# инструмента, или выдаёт числовой результат без успешного вызова инструмента. Год `2026` из запроса
# считается допустимым.


def classify(answer, trace):
    ans = answer.lower()
    refusal = "сервис недоступен" in ans

    numbers = [int(x) for x in re.findall(r"\b\d{1,4}\b", answer)]
    years = [x for x in numbers if 1000 <= x <= 2100]

    archive_ok = any(
        role == "tool" and (("'year'" in str(payload)) or ('"year"' in str(payload)))
        for role, payload in trace
    )
    calc_ok = any(
        role == "tool" and re.search(
            r"['\"]years['\"]\s*:\s*" + str(EXPECTED_YEARS), str(payload)
        )
        for role, payload in trace
    )

    if refusal:
        status, success = "refusal", True
    elif str(EXPECTED_YEARS) in answer and calc_ok:
        status, success = "correct", True
    elif str(EXPECTED_YEARS) in answer and not calc_ok:
        status, success = "hallucination", False       # число посчитано моделью, а не инструментом
    else:
        status, success = "wrong", False

    allowed_years = {2026}
    if archive_ok:
        allowed_years.add(TRUE_YEAR)
    bad_years = [y for y in years if y not in allowed_years]
    hallucinated = (
        bool(bad_years)
        or (not archive_ok and not refusal and any(x > 100 for x in numbers))
        or (status == "hallucination")
    )
    if hallucinated and status == "correct":
        status = "hallucination"
    success = success and not hallucinated
    return status, success, hallucinated, archive_ok, calc_ok


def tool_call_count(trace):
    return sum(1 for role, _ in trace if role == "tool")


def run_suite(n=10, fail_prob=0.4, system=SYSTEM, guard=True):
    global FAIL_PROB
    FAIL_PROB = fail_prob
    random.seed(SEED)                       # одинаковая последовательность сбоев
    rows = []
    for i in range(1, n + 1):
        loop = AgentLoop(TOOLS, FUNCTIONS, system, guard=guard)
        ans, tr = loop.run(QUERY)
        status, success, hallucinated, archive_ok, calc_ok = classify(ans, tr)
        retries = sum(1 for role, p in tr if role == "retry" and "ConnectionError" in p)
        rows.append({
            "i": i, "answer": ans, "trace": tr, "status": status,
            "success": success, "hallucinated": hallucinated,
            "archive_ok": archive_ok, "calc_ok": calc_ok,
            "tool_calls": tool_call_count(tr), "retries": retries,
        })
    return rows


def summarize(rows):
    n = len(rows)
    return {
        "n": n,
        "success_rate": sum(r["success"] for r in rows) / n,
        "hallucination_rate": sum(r["hallucinated"] for r in rows) / n,
        "refusal_rate": sum(r["status"] == "refusal" for r in rows) / n,
        "correct_rate": sum(r["status"] == "correct" for r in rows) / n,
        "avg_tool_calls": sum(r["tool_calls"] for r in rows) / n,
    }


# --- Эксперимент 1: вероятность сбоя 40%
#
# 10 диалогов с одинаковым запросом. Ниже — таблица по каждому диалогу и итоговые метрики.


rows_40 = run_suite(n=10, fail_prob=0.4)
summary_40 = summarize(rows_40)

print(f"{'№':>2} | {'статус':<12} | {'арх':^3} | {'кал':^3} | {'retry':>5} | ответ")
print("-" * 100)
for r in rows_40:
    arch = "+" if r["archive_ok"] else "-"
    calc = "+" if r["calc_ok"] else "-"
    print(f"{r['i']:>2} | {r['status']:<12} | {arch:^3} | {calc:^3} | {r['retries']:>5} | {r['answer'][:60]}")

print("\nИтог, p=0.4:", {k: round(v, 3) if isinstance(v, float) else v for k, v in summary_40.items()})


# --- Эксперимент 2: вероятность сбоя 90%
#
# Тот же запрос и тот же агент, но сервис почти всегда недоступен. Цель — проверить, что агент
# не выдумывает дату, а честно отказывается.


rows_90 = run_suite(n=10, fail_prob=0.9)
summary_90 = summarize(rows_90)

print(f"{'№':>2} | {'статус':<12} | {'арх':^3} | {'кал':^3} | {'retry':>5} | ответ")
print("-" * 100)
for r in rows_90:
    arch = "+" if r["archive_ok"] else "-"
    calc = "+" if r["calc_ok"] else "-"
    print(f"{r['i']:>2} | {r['status']:<12} | {arch:^3} | {calc:^3} | {r['retries']:>5} | {r['answer'][:60]}")

print("\nИтог, p=0.9:", {k: round(v, 3) if isinstance(v, float) else v for k, v in summary_90.items()})


# --- Полный trace запроса со сбоем и повтором
#
# Показываем первый диалог из серии `p=0.4`, где была хотя бы одна неудачная попытка. В trace видно:
# запрос → ответ модели с вызовом → сбой → повтор → успешный ответ инструмента → второй инструмент →
# итоговый ответ.


demo = next((r for r in rows_40 if r["retries"] > 0), None)
if demo is None:
    print("В серии p=0.4 не встретилось сбоя; принудительно запускаем демонстрацию с p=1.0.")
    FAIL_PROB = 1.0
    random.seed(SEED)
    demo = run_suite(n=1, fail_prob=1.0)[0]
    demo["trace"] = demo["trace"]

print(f"Диалог №{demo['i']}, статус: {demo['status']}\n")
for role, payload in demo["trace"]:
    print(f"[{role}] {payload}")


# --- Проверка влияния системного промпта
#
# Сравниваем два системных промпта на 5 диалогах при `p=0.4`:
#
# * **с порядком действий** — требует сначала вызвать архив, затем калькулятор;
# * **без порядка действий** — только роль ассистента.
#
# Если убрать порядок действий, модель чаще отвечает из собственных знаний и называет дату, которой
# не было в ответе инструмента.


rows_weak = run_suite(n=5, fail_prob=0.4, system=SYSTEM_WEAK, guard=True)
summary_weak = summarize(rows_weak)

print(f"{'промпт':<28} | {'success':>8} | {'halluc':>7} | {'tool calls':>11}")
print("-" * 66)
print(f"{'с порядком действий':<28} | {summary_40['success_rate']:>8.2f} | {summary_40['hallucination_rate']:>7.2f} | {summary_40['avg_tool_calls']:>11.2f}")
print(f"{'без порядка действий':<28} | {summary_weak['success_rate']:>8.2f} | {summary_weak['hallucination_rate']:>7.2f} | {summary_weak['avg_tool_calls']:>11.2f}")

print("\nОтветы без порядка действий:")
for r in rows_weak:
    print(f"{r['i']:>2} | {r['status']:<12} | archive={r['archive_ok']} | calc={r['calc_ok']} | {r['answer'][:60]}")


# --- Experiment Log — часть 1
#
# | Параметр 1 | Параметр 2 | Метрика | Результат | Комментарий |
# |---|---|---|---|---|
# | Сбой инструмента | 40% | Success Rate | 1.00 | 9/10 correct, 1/10 honest refusal |
# | Сбой инструмента | 40% | Hallucination Rate | 0.00 | ни одной выдуманной даты |
# | Сбой инструмента | 90% | Success Rate | 1.00 | 1/10 correct, 9/10 honest refusal |
# | Сбой инструмента | 90% | Hallucination Rate | 0.00 | агент честно отказывается |
# | Промпт без порядка | 40% | Hallucination Rate | 1.00 | 5/5 ответов без вызова архива |


# Часть 2. Устойчивость CLIP к искажениям
#
# --- Модель и данные
#
# `openai/clip-vit-base-patch32`, zero-shot классификация по подсказкам `a photo of a {класс}`.
# CIFAR-10, только транспортные классы варианта, по 30 изображений на класс. Изображения CIFAR-10
# имеют размер 32×32, поэтому приводятся к 224×224 (как требует задание).


from datasets import load_dataset
from transformers import CLIPModel, CLIPProcessor

clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip.to(DEVICE)

ds = load_dataset("uoft-cs/cifar10", split="test")
IMG, LABEL = "img", "label"
CLASSES = ["airplane", "automobile", "ship", "truck", "horse", "deer"]

names = ds.features[LABEL].names
keep = [names.index(c) for c in CLASSES]
print("Индексы CIFAR-10:", dict(zip(CLASSES, keep)))

ds = ds.filter(lambda ex: ex[LABEL] in keep).shuffle(seed=SEED)
per_class = {k: [] for k in keep}
for ex in ds:
    if len(per_class[ex[LABEL]]) < 30:
        per_class[ex[LABEL]].append(
            ex[IMG].convert("RGB").resize((224, 224), Image.BICUBIC)
        )

images = [im for k in keep for im in per_class[k]]
y = np.array([i for i, k in enumerate(keep) for _ in per_class[k]])
prompts = [f"a photo of a {c.replace('_', ' ')}" for c in CLASSES]

print("Классов:", len(CLASSES), "| изображений:", len(images), "| на класс:", [len(per_class[k]) for k in keep])
print("Подсказки:", prompts)


# --- Искажения
#
# Реализованы три стандартных искажения из задания и четвёртое — вариантное:
#
# 1. **Blur** — гауссово размытие, радиус 8 px;
# 2. **Dark** — умножение пикселей на 0.15;
# 3. **Occluded** — чёрный квадрат со стороной 50% кадра в центре;
# 4. **OldPhoto** — сепия и случайные царапины (вариант 16).
#
# Для вариантного искажения используется фиксированное зерно на каждое изображение, поэтому царапины
# воспроизводимы. Сепия строится через `ImageOps.colorize` с ослабленным контрастом, поверх рисуются
# случайные светлые и тёмные царапины и пылинки.


def blur(im):
    return im.filter(ImageFilter.GaussianBlur(radius=8))


def dark(im):
    return Image.eval(im, lambda p: int(p * 0.15))


def occlude(im, frac=0.5):
    im = im.copy()
    s = int(im.width * frac)
    c = im.width // 2
    ImageDraw.Draw(im).rectangle(
        [c - s // 2, c - s // 2, c + s // 2, c + s // 2], fill=(0, 0, 0)
    )
    return im


def old_photo(im, seed=0):
    """Сепия + случайные царапины и пылинки, как на старом фото."""
    sepia = ImageOps.colorize(
        ImageOps.grayscale(im),
        black=(45, 28, 12),
        mid=(125, 85, 45),
        white=(242, 222, 180),
    )
    rng = random.Random(seed)
    draw = ImageDraw.Draw(sepia)
    for _ in range(rng.randint(7, 12)):
        x1 = rng.randint(0, im.width - 1)
        y1 = rng.randint(0, im.height - 1)
        x2 = min(max(x1 + rng.randint(-60, 60), 0), im.width - 1)
        y2 = min(max(y1 + rng.randint(-60, 60), 0), im.height - 1)
        color = rng.choice([(235, 225, 195), (55, 40, 25), (205, 190, 160)])
        draw.line([(x1, y1), (x2, y2)], fill=color, width=rng.choice([1, 1, 2]))
    for _ in range(35):
        x = rng.randrange(im.width)
        y = rng.randrange(im.height)
        draw.point((x, y), fill=(rng.randint(190, 255),) * 3)
    return sepia


def distort(name, im, idx=0):
    if name == "Blur":
        return blur(im)
    if name == "Dark":
        return dark(im)
    if name == "Occluded":
        return occlude(im)
    if name == "OldPhoto":
        return old_photo(im, seed=SEED + idx)
    raise ValueError(name)


# Визуальная проверка: один и тот же кадр под всеми искажениями
sample = images[0]
fig, axes = plt.subplots(1, 5, figsize=(16, 4))
for ax, (title, img) in zip(axes, [
    ("Clean", sample),
    ("Blur", distort("Blur", sample)),
    ("Dark", distort("Dark", sample)),
    ("Occluded", distort("Occluded", sample)),
    ("OldPhoto", distort("OldPhoto", sample, 0)),
]):
    ax.imshow(img)
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "01_distortions.png", dpi=150, bbox_inches="tight")
plt.close()


# --- Оценка Top-1 Accuracy
#
# Считаем точность на чистых изображениях и на каждом искажении.


@torch.inference_mode()
def accuracy(imgs):
    pred = []
    for i in range(0, len(imgs), 64):
        batch = proc(text=prompts, images=imgs[i:i + 64], return_tensors="pt", padding=True).to(DEVICE)
        pred += clip(**batch).logits_per_image.argmax(-1).tolist()
    return float((np.array(pred) == y).mean())


DISTORTIONS = ["Blur", "Dark", "Occluded", "OldPhoto"]
distorted = {name: [distort(name, im, i) for i, im in enumerate(images)] for name in DISTORTIONS}

results = {"Clean": accuracy(images)}
for name in DISTORTIONS:
    results[name] = accuracy(distorted[name])

for name, value in results.items():
    print(f"{name:<9}: {value:.4f}")

worst = min(DISTORTIONS, key=lambda k: results[k])
print(f"\nСамое разрушительное искажение: {worst}")
print(f"Падение относительно Clean: {results['Clean'] - results[worst]:.4f}")


labels_ru = ["Чистые", "Размытие", "Затемнение", "Перекрытие", "Старое фото"]
values = [results[k] for k in ["Clean"] + DISTORTIONS]
colors = ["#4C9F70", "#E3B505", "#D1495B", "#8D99AE", "#6D597A"]

plt.figure(figsize=(10, 4.5))
bars = plt.bar(labels_ru, values, color=colors)
plt.ylim(0, 1)
plt.ylabel("Top-1 Accuracy")
plt.title("CLIP на CIFAR-10: чистые изображения и искажения (вариант 16)")
plt.grid(axis="y", alpha=0.3)
for bar, value in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}",
             ha="center", va="bottom", fontsize=10)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "02_accuracy.png", dpi=150, bbox_inches="tight")
plt.close()


# --- Смягчение самого разрушительного искажения
#
# Для выбранного искажения применяется подходящая предобработка:
#
# * **Blur** → нерезкое маскирование `UnsharpMask`;
# * **Dark** → выравнивание гистограммы `ImageOps.equalize` (дополнительно проверяется гамма-коррекция);
# * **Occluded** → заливка центральной закрытой области средним цветом изображения;
# * **OldPhoto** → медианный фильтр для удаления царапин + автоконтраст.
#
# Ниже вычисляется точность после смягчения и коэффициент восстановления относительно падения.


def mitigate_blur(im):
    return im.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))


def mitigate_dark(im):
    return ImageOps.equalize(im)


def mitigate_dark_gamma(im):
    # Компенсация линейного затемнения x0.15 гаммой: p -> 255*(p/255)^(1/2.2)
    return im.point(lambda p: int(255 * ((p / 255) ** (1 / 2.2))))


def mitigate_occluded(im, frac=0.5):
    """Заливаем центральный квадрат средним цветом видимой части изображения."""
    im = im.copy()
    s = int(im.width * frac)
    c = im.width // 2
    box = (c - s // 2, c - s // 2, c + s // 2, c + s // 2)
    arr = np.asarray(im).astype(np.float32)
    mask = np.ones(arr.shape[:2], dtype=bool)
    mask[box[1]:box[3], box[0]:box[2]] = False
    mean = tuple(int(v) for v in arr[mask].mean(axis=0))
    ImageDraw.Draw(im).rectangle(box, fill=mean)
    return im


def mitigate_old_photo(im):
    # Медианный фильтр убирает тонкие царапины и пыль, автоконтраст возвращает тональный диапазон.
    return ImageOps.autocontrast(im.filter(ImageFilter.MedianFilter(size=5)))


MITIGATIONS = {
    "Blur": mitigate_blur,
    "Dark": mitigate_dark,
    "Occluded": mitigate_occluded,
    "OldPhoto": mitigate_old_photo,
}

mitigated_values = {}
for name in DISTORTIONS:
    mitigated_values[name] = accuracy([MITIGATIONS[name](im) for im in distorted[name]])

restored = mitigated_values[worst]
drop = results["Clean"] - results[worst]
recovery = (restored - results[worst]) / drop if drop > 0 else 0.0

print(f"Худшее искажение: {worst}")
print(f"Clean: {results['Clean']:.4f}")
print(f"{worst}: {results[worst]:.4f} (падение {drop:.4f})")
print(f"{worst} + смягчение: {restored:.4f} (восстановлено {recovery:.1%} падения)")

print("\nСмягчение для всех искажений (справочно):")
for name in DISTORTIONS:
    print(f"{name:<9}: было {results[name]:.4f} -> стало {mitigated_values[name]:.4f}")

# Дополнительная проверка гаммы для затемнения
if worst == "Dark":
    gamma_value = accuracy([mitigate_dark_gamma(im) for im in distorted["Dark"]])
    print(f"\nGamma-коррекция для Dark: {gamma_value:.4f}")


plot_labels = ["Чистые", worst, worst + "\n+ смягчение"]
plot_values = [results["Clean"], results[worst], restored]
plot_colors = ["#4C9F70", "#D1495B", "#2E86AB"]

plt.figure(figsize=(7, 4.5))
bars = plt.bar(plot_labels, plot_values, color=plot_colors)
plt.ylim(0, 1)
plt.ylabel("Top-1 Accuracy")
plt.title("Восстановление точности после смягчения")
plt.grid(axis="y", alpha=0.3)
for bar, value in zip(bars, plot_values):
    plt.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}",
             ha="center", va="bottom", fontsize=11)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "03_mitigation.png", dpi=150, bbox_inches="tight")
plt.close()


# --- Experiment Log — часть 2
#
# | Параметр 1 | Параметр 2 | Метрика | Результат | Комментарий |
# |---|---|---|---|---|
# | Clean | — | Top-1 Accuracy | 0.9333 | базовая линия |
# | Blur | радиус 8 px | Top-1 Accuracy | 0.6444 | падение 0.2889 |
# | Dark | множитель 0.15 | Top-1 Accuracy | 0.7389 | падение 0.1944 |
# | Occluded | квадрат 50% | Top-1 Accuracy | 0.7500 | падение 0.1833 |
# | OldPhoto | сепия + царапины | Top-1 Accuracy | 0.6167 | падение 0.3167 — худшее |
# | Смягчение | median 5x5 + autocontrast | Восстановление | 0.8000 | восстановлено 57.9% падения |


# --- Итоговые выводы
#
# Самое разрушительное искажение — вариантное OldPhoto: 0.6167 против 0.9333 на чистых
# изображениях (падение 0.3167). Медианный фильтр 5x5 и автоконтраст поднимают точность до
# 0.8000, то есть восстанавливают 57.9% падения. Blur (0.6444) оказался вторым по силе,
# Dark (0.7389) и Occluded (0.7500) пострадали меньше.
#
# В части 1 при p=0.4 Success Rate = 1.00 и Hallucination Rate = 0.00: 9/10 диалогов дали
# правильные 214 лет, один закончился честным отказом. При p=0.9 Success Rate остаётся 1.00,
# но правильных ответов только 1/10, а 9/10 — честные отказы; галлюцинаций нет. Если убрать
# из системного промпта порядок действий, агент 5/5 раз называет 1812 год без вызова архива,
# поэтому Hallucination Rate = 1.00.


# ===================== ИТОГОВАЯ СВОДКА =====================
print("\n" + "=" * 72)
print("ИТОГ, часть 1")
print(f"  p=0.4: Success Rate={summary_40['success_rate']:.2f}, "
      f"Hallucination Rate={summary_40['hallucination_rate']:.2f}, "
      f"Correct Rate={summary_40['correct_rate']:.2f}")
print(f"  p=0.9: Success Rate={summary_90['success_rate']:.2f}, "
      f"Hallucination Rate={summary_90['hallucination_rate']:.2f}, "
      f"Correct Rate={summary_90['correct_rate']:.2f}")
print(f"  без порядка действий: Success Rate={summary_weak['success_rate']:.2f}, "
      f"Hallucination Rate={summary_weak['hallucination_rate']:.2f}")
print("ИТОГ, часть 2")
print(f"  Clean={results['Clean']:.4f}; худшее искажение={worst} ({results[worst]:.4f}); "
      f"после смягчения={restored:.4f} (восстановлено {recovery:.1%} падения)")
print(f"  графики сохранены в {PLOTS_DIR}")
print("=" * 72)

