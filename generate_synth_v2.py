#!/usr/bin/env python3
"""
Генератор обучающих пар v2 для коррекции русской диктовки после ASR (GigaAM).

Что изменилось по сравнению с generate_dictation_synth.py (v1):
  * Объём: по умолчанию 120 000 синтетических пар вместо 8 500, плюс можно
    подмешать сколько угодно чистого текста (книги, Википедия) через --clean-text.
  * Нет точных повторов: v1 повторял одни и те же пары x4 и x10 (самоисправления,
    окончания), из-за чего модель их заучивала. Здесь каждая пара собирается заново,
    а на одну цель приходится не больше --max-per-target разных искажений.
  * Ошибки окончаний делаются через pymorphy3: слово заменяется другой реальной
    формой того же слова (падеж, число, род), как это и бывает у ASR. В v1 суффиксы
    менялись вслепую и часто получались несуществующие слова.
  * Фонетические ошибки ближе к реальным: безударные гласные, оглушение на конце,
    непроизносимые согласные, тся/ться, сделать/зделать, ъ/ь, удвоенные согласные.
  * Самоисправления, списки, бренды и вопросы собираются комбинаторно, тысячи
    разных фраз вместо пары десятков.
  * Единое правило для вопросов: просьба-повеление с косвенным вопросом
    («Проверь, …», «Узнай, …», «Я не знаю, …») -> точка; вопросительная форма
    («Подскажи, …», «Не подскажешь, …», «Ты не знаешь, …», «Можешь узнать, …») -> «?».
    В v1 «Уточни, пожалуйста, …» стояло и с «.», и с «?», а «Скажи, …» и
    «Скажи мне, …» тоже давали разные знаки. Это исправлено и в v1.
  * --exclude: цели из отложенного теста никогда не попадают в обучение.

Пример:
  python3 generate_synth_v2.py --out data/synth_v2.jsonl --n 120000 \
      --clean-text data/clean_sentences.txt --exclude eval/heldout_test.jsonl
"""

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import generate_dictation_synth as v1

PUNCT_RE = re.compile(r"[.,?!:;…—–«»\"()]+")
SPACE_RE = re.compile(r"\s+")
CYR_WORD_RE = re.compile(r"^[а-яё]+$")


def norm_key(text: str) -> str:
    """Ключ для дедупликации и защиты от утечки теста: без регистра, ё, пунктуации."""
    s = unicodedata.normalize("NFC", text).lower().replace("ё", "е")
    s = PUNCT_RE.sub(" ", s)
    s = s.replace("-", " ")
    return SPACE_RE.sub(" ", s).strip()


# ---------------------------------------------------------------------------
# 1. Морфология (pymorphy3). Если пакета нет, откатываемся на суффиксы из v1.
# ---------------------------------------------------------------------------

try:
    import pymorphy3  # type: ignore

    _MORPH = pymorphy3.MorphAnalyzer()
except Exception:  # pragma: no cover - зависит от окружения
    _MORPH = None

_LEXEME_CACHE: Dict[str, List[str]] = {}
# Части речи, у которых ошибка согласования обычно видна из контекста
_MORPH_POS_WEIGHTS = {"ADJF": 0.45, "PRTF": 0.15, "NOUN": 0.25, "VERB": 0.15}


def _wrong_forms(word: str) -> List[str]:
    if word in _LEXEME_CACHE:
        return _LEXEME_CACHE[word]
    forms: List[str] = []
    if _MORPH is not None:
        parses = _MORPH.parse(word)
        if parses:
            p = parses[0]
            pos = p.tag.POS
            if pos in _MORPH_POS_WEIGHTS and p.score >= 0.3:
                stem_len = max(len(word) - 4, 2)
                for f in p.lexeme:
                    w = f.word
                    if w == word or f.tag.POS != pos or "-" in w:
                        continue
                    # только формы с тем же началом: ошибка в окончании, а не другое слово
                    if w[:stem_len] != word[:stem_len]:
                        continue
                    # не превращаем «ё» в «е» и наоборот: это не ошибка окончания
                    if w.replace("ё", "е") == word.replace("ё", "е"):
                        continue
                    forms.append(w)
    _LEXEME_CACHE[word] = sorted(set(forms))
    return _LEXEME_CACHE[word]


def corrupt_morph(text: str, rng: random.Random, n_words: int = 1) -> str:
    """Меняет 1-2 слова на другую реальную форму того же слова."""
    words = text.split()
    idxs = [i for i, w in enumerate(words) if len(w) >= 4 and CYR_WORD_RE.match(w)]
    rng.shuffle(idxs)
    changed = 0
    for i in idxs:
        if changed >= n_words:
            break
        cands = _wrong_forms(words[i])
        if not cands:
            continue
        words[i] = rng.choice(cands)
        changed += 1
    if changed == 0 and _MORPH is None:
        return v1.corrupt_endings(text, rng, n_words=n_words)
    return " ".join(words)


# ---------------------------------------------------------------------------
# 2. Фонетика и опечатки, похожие на ASR
# ---------------------------------------------------------------------------

# (что ищем, на что меняем) внутри слова. Применяется к одному случайному вхождению.
PHONETIC_RULES: List[Tuple[str, str]] = [
    ("о", "а"), ("а", "о"), ("е", "и"), ("и", "е"), ("я", "е"), ("е", "я"),
    ("ться", "тся"), ("тся", "ться"),
    ("здравств", "здраств"), ("чувств", "чуств"), ("солнц", "сонц"), ("поздн", "позн"),
    ("лестн", "лесн"), ("сердц", "серц"), ("праздн", "празн"), ("честн", "чесн"),
    ("счаст", "щаст"), ("сч", "щ"), ("жж", "ж"), ("нн", "н"), ("сс", "с"), ("лл", "л"),
    ("мм", "м"), ("пп", "п"), ("тт", "т"), ("ъ", "ь"), ("ъ", ""), ("ь", ""),
    ("его", "ево"), ("ого", "ово"), ("тс", "ц"), ("дс", "ц"),
    ("ши", "шы"), ("жи", "жы"), ("ча", "чя"), ("ща", "щя"), ("цы", "ци"),
    ("ё", "о"), ("ё", "е"), ("э", "е"),
]
# Начало слова: с/з перед звонкими, вс/фс
PREFIX_RULES: List[Tuple[str, str]] = [
    ("сд", "зд"), ("сб", "зб"), ("сг", "зг"), ("вс", "фс"), ("вз", "фз"),
    ("без", "бес"), ("бес", "без"), ("раз", "рас"), ("рас", "раз"), ("из", "ис"),
]
# Оглушение на конце слова
FINAL_DEVOICE = {"д": "т", "б": "п", "г": "к", "з": "с", "в": "ф", "ж": "ш"}

COMMON_MERGES: List[Tuple[str, str]] = [
    ("потому что", "потомучто"), ("так как", "таккак"), ("то есть", "тоесть"),
    ("как будто", "какбудто"), ("может быть", "можетбыть"), ("всё равно", "всеравно"),
    ("все равно", "всеравно"), ("в общем", "вобщем"), ("в целом", "вцелом"),
    ("на самом деле", "насамомделе"), ("из за", "изза"), ("из-за", "изза"),
    ("кто то", "ктото"), ("что то", "чтото"), ("как то", "както"),
    ("не знаю", "незнаю"), ("не могу", "немогу"), ("не надо", "ненадо"),
    ("не было", "небыло"), ("во время", "вовремя"),
]
COMMON_SPLITS: List[Tuple[str, str]] = [
    ("пожалуйста", "по жалуйста"), ("наверное", "на верное"), ("сначала", "с начала"),
    ("потом", "по том"), ("вообще", "во обще"), ("ничего", "ни чего"),
    ("никогда", "ни когда"), ("почему", "по чему"), ("сегодня", "се годня"),
    ("зачем", "за чем"), ("сейчас", "сей час"), ("вместе", "в месте"),
    ("навстречу", "на встречу"), ("наконец", "на конец"), ("отчего", "от чего"),
]
FILLERS = ["э", "эм", "ээ", "мм", "ммм"]


def _phonetic_word(w: str, rng: random.Random) -> str:
    r = rng.random()
    if r < 0.15 and len(w) >= 4 and w[-1] in FINAL_DEVOICE:
        return w[:-1] + FINAL_DEVOICE[w[-1]]
    if r < 0.25:
        for a, b in rng.sample(PREFIX_RULES, len(PREFIX_RULES)):
            if w.startswith(a) and len(w) > len(a) + 2:
                return b + w[len(a):]
    applicable = [(a, b) for a, b in PHONETIC_RULES if a in w[1:]]
    if not applicable:
        return w
    a, b = rng.choice(applicable)
    starts = [m.start() for m in re.finditer(re.escape(a), w) if m.start() > 0]
    pos = rng.choice(starts)
    return w[:pos] + b + w[pos + len(a):]


def _typo_word(w: str, rng: random.Random) -> str:
    if len(w) < 5:
        return w
    r = rng.random()
    if r < 0.5:
        pos = rng.randint(1, len(w) - 3)
        return w[:pos] + w[pos + 1] + w[pos] + w[pos + 2:]
    pos = rng.randint(1, len(w) - 2)
    return w[:pos] + w[pos + 1:]


def corrupt_words(text: str, rng: random.Random, n_errors: int = 1) -> str:
    """Фонетические ошибки (чаще) и опечатки (реже) в 1-2 словах."""
    words = text.split()
    idxs = [i for i, w in enumerate(words) if len(w) >= 4 and CYR_WORD_RE.match(w)]
    rng.shuffle(idxs)
    for i in idxs[:n_errors]:
        words[i] = _phonetic_word(words[i], rng) if rng.random() < 0.8 else _typo_word(words[i], rng)
    return " ".join(words)


def corrupt_boundaries(text: str, rng: random.Random) -> str:
    """Склейка или разрыв слов (типичные ошибки границ слов у ASR)."""
    pool = [(a, b) for a, b in COMMON_MERGES if f" {a} " in f" {text} "]
    pool += [(a, b) for a, b in COMMON_SPLITS if f" {a} " in f" {text} "]
    if not pool:
        return text
    a, b = rng.choice(pool)
    return f" {text} ".replace(f" {a} ", f" {b} ", 1).strip()


def add_stutter(text: str, rng: random.Random) -> str:
    words = text.split()
    if len(words) < 3:
        return text
    i = rng.randint(0, len(words) - 2)
    if rng.random() < 0.7 or len(words) < 5:
        words.insert(i, words[i])
    else:
        words[i:i] = words[i:i + 2]  # повтор двух слов
    return " ".join(words)


def add_filler(text: str, rng: random.Random) -> str:
    words = text.split()
    i = 0 if rng.random() < 0.5 else rng.randint(0, len(words))
    words.insert(i, rng.choice(FILLERS))
    return " ".join(words)


# ---------------------------------------------------------------------------
# 3. Пунктуация и регистр в стиле GigaAM
# ---------------------------------------------------------------------------

def strip_all(target: str, rng: random.Random) -> str:
    s = target.replace("-", " ") if rng.random() < 0.5 else target
    s = PUNCT_RE.sub(" ", s)
    s = SPACE_RE.sub(" ", s).strip().lower()
    if rng.random() < 0.75:
        s = s.replace("ё", "е")
    return s


def gigaam_partial(target: str, rng: random.Random) -> str:
    """Часть знаков потеряна, часть стоит не там, регистр сбит."""
    s = re.sub(r"[«»\"():;—–]", " ", target)
    s = s.replace("…", "." if rng.random() < 0.5 else "")

    def comma(_m):
        r = rng.random()
        return "" if r < 0.65 else ("." if r < 0.80 else ",")

    s = re.sub(r",", comma, s)

    def end(m):
        ch = m.group(0)
        r = rng.random()
        if ch in "?!" and r < 0.6:
            return "." if rng.random() < 0.5 else ""
        return "" if r < 0.4 else ch

    s = re.sub(r"[.?!]", end, s)
    # Иногда лишняя запятая или точка в случайном месте
    words = SPACE_RE.sub(" ", s).strip().split()
    if len(words) > 4 and rng.random() < 0.25:
        i = rng.randint(1, len(words) - 2)
        words[i] = words[i].rstrip(",.") + rng.choice([",", "."])
    out = []
    for i, w in enumerate(words):
        if rng.random() < 0.6:
            w = w.lower()
        elif i > 0 and rng.random() < 0.08 and len(w) > 2 and w[0].isalpha():
            w = w[0].upper() + w[1:]
        out.append(w)
    s = " ".join(out)
    if rng.random() < 0.6:
        s = s.replace("ё", "е")
    return s


def corrupt_clean(target: str, rng: random.Random) -> Tuple[str, str]:
    """Полная цепочка искажений для чистой фразы. Возвращает (source, mode)."""
    r = rng.random()
    if r < 0.08:
        return target, "identity"
    if rng.random() < 0.62:
        base, mode = strip_all(target, rng), "strip_all"
    else:
        base, mode = gigaam_partial(target, rng), "gigaam_partial"
    s = base
    n_words = len(s.split())
    # Ошибки в словах: каждая независимо, чтобы были и чистые, и сложные примеры
    if rng.random() < 0.30:
        s = corrupt_morph(s, rng, n_words=1 if n_words < 12 else rng.choice([1, 2]))
        mode = "morph"
    if rng.random() < 0.30:
        s = corrupt_words(s, rng, n_errors=1 if n_words < 12 else rng.choice([1, 2]))
        mode = "asr_errors" if mode != "morph" else "mixed"
    if rng.random() < 0.10:
        s = corrupt_boundaries(s, rng)
        mode = "asr_errors" if mode in ("strip_all", "gigaam_partial") else mode
    if rng.random() < 0.07:
        s = add_stutter(s, rng)
        mode = "stutter"
    if rng.random() < 0.04:
        s = add_filler(s, rng)
        mode = "filler"
    return s, mode


# ---------------------------------------------------------------------------
# 4. Комбинаторные шаблоны чистых фраз
# ---------------------------------------------------------------------------

NAMES_NOM = ["Алексей", "Дмитрий", "Елена", "Мария", "Сергей", "Ольга", "Андрей", "Наталья",
             "Ирина", "Павел", "Татьяна", "Михаил", "Анна", "Игорь", "Светлана", "Кирилл",
             "Юлия", "Артём", "Екатерина", "Николай", "Вера", "Максим", "Дарья", "Олег"]
NAMES_DAT = ["Алексею", "Дмитрию", "Елене", "Марии", "Сергею", "Ольге", "Андрею", "Наталье",
             "Ирине", "Павлу", "Татьяне", "Михаилу", "Анне", "Игорю", "Светлане", "Кириллу",
             "Юлии", "Артёму", "Екатерине", "Николаю", "Вере", "Максиму", "Дарье", "Олегу"]
NAMES_INS = ["Алексеем", "Дмитрием", "Еленой", "Марией", "Сергеем", "Ольгой", "Андреем", "Натальей",
             "Ириной", "Павлом", "Татьяной", "Михаилом", "Анной", "Игорем", "Светланой", "Кириллом",
             "Юлией", "Артёмом", "Екатериной", "Николаем", "Верой", "Максимом", "Дарьей", "Олегом"]
NAMES_GEN = ["Алексея", "Дмитрия", "Елены", "Марии", "Сергея", "Ольги", "Андрея", "Натальи",
             "Ирины", "Павла", "Татьяны", "Михаила", "Анны", "Игоря", "Светланы", "Кирилла",
             "Юлии", "Артёма", "Екатерины", "Николая", "Веры", "Максима", "Дарьи", "Олега"]
FEM_NAMES = {"Елена", "Мария", "Ольга", "Наталья", "Ирина", "Татьяна", "Анна", "Светлана", "Юлия",
             "Екатерина", "Вера", "Дарья"}

DAYS_ACC = ["в понедельник", "во вторник", "в среду", "в четверг", "в пятницу", "в субботу", "в воскресенье"]
TIMES_AT = ["в восемь", "в девять", "в десять", "в одиннадцать", "в двенадцать", "в час", "в два",
            "в три", "в четыре", "в пять", "в шесть", "в семь"]
# Какие уточнения естественно звучат после какого часа
TIME_TAILS = {
    "в восемь": ["утра", "вечера"], "в девять": ["утра", "вечера"], "в десять": ["утра", "вечера"],
    "в одиннадцать": ["утра", "вечера"], "в двенадцать": ["дня"], "в час": ["дня"], "в два": ["дня"],
    "в три": ["дня"], "в четыре": ["дня"], "в пять": ["вечера"], "в шесть": ["вечера", "утра"],
    "в семь": ["вечера", "утра"],
}
WHEN = ["сегодня", "завтра", "послезавтра", "на этой неделе", "на следующей неделе", "в выходные",
        "вечером", "утром", "после обеда", "до конца дня", "до пятницы", "к понедельнику"]
PLACES_LOC = ["в офисе", "дома", "в кафе", "у метро", "в парке", "на вокзале", "в торговом центре",
              "у входа", "в переговорке", "на парковке", "в библиотеке", "у подъезда"]

# Предметы в винительном падеже (что сделать)
THINGS_ACC = [
    "отчёт", "договор", "счёт", "презентацию", "таблицу", "смету", "заявку", "макет", "черновик",
    "письмо", "ссылку", "фотографии", "документы", "квитанцию", "расписание", "список гостей",
    "план на неделю", "новую версию", "последние правки", "логи", "скриншот", "резюме", "код",
    "пароль от вайфая", "адрес доставки", "номер заказа", "чек", "билеты", "маршрут",
]
VERBS_IMP = ["отправь", "пришли", "скинь", "проверь", "посмотри", "распечатай", "сохрани",
             "перешли", "подготовь", "исправь", "обнови", "найди", "согласуй", "подпиши"]
# Глаголы, после которых естественно стоит «кому»
VERBS_SEND = ["отправь", "пришли", "скинь", "перешли", "покажи", "передай"]
VERBS_PAST_M = ["отправил", "проверил", "посмотрел", "подготовил", "исправил", "обновил",
                "нашёл", "согласовал", "подписал", "переслал", "сохранил", "распечатал"]
VERBS_PAST_F = ["отправила", "проверила", "посмотрела", "подготовила", "исправила", "обновила",
                "нашла", "согласовала", "подписала", "переслала", "сохранила", "распечатала"]
REASONS = [
    "потому что завтра его ждёт клиент", "чтобы мы успели всё обсудить", "иначе мы не уложимся в срок",
    "так как в старой версии есть ошибки", "пока не начался созвон", "если будет время",
    "когда освободишься", "как только вернёшься", "чтобы не забыть", "пока я в дороге",
]
FEELINGS = ["рад", "очень рад", "немного устал", "не уверен", "в восторге", "в шоке", "спокоен"]
# Вводные, которые естественно звучат перед просьбой
INTROS_IMP = ["", "", "", "Слушай, ", "Кстати, ", "Короче, ", "Если не сложно, ", "Если можно, ",
              "Будь добр, ", "Когда будет время, ", "Если успеешь, ", "В общем, "]
INTROS_V2 = ["", "", "", "Слушай, ", "Кстати, ", "Короче, ", "Если честно, ", "По-моему, ", "Кажется, ",
             "К сожалению, ", "К счастью, ", "Наверное, ", "Пожалуй, ", "Знаешь, ", "В общем, ",
             "Честно говоря, ", "Скорее всего, ", "Вообще-то, ", "Между прочим, ", "Конечно, ",
             "Во-первых, ", "Кроме того, ", "Однако ", "Видимо, ", "Похоже, ", "Например, "]
GREETINGS = ["Привет!", "Добрый день!", "Доброе утро!", "Добрый вечер!", "Здравствуйте!", "Привет, друзья!",
             "Коллеги, привет!", "Всем привет!"]


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def _with_intro(body: str, rng: random.Random, imperative: bool = False) -> str:
    intro = rng.choice(INTROS_IMP if imperative else INTROS_V2)
    return intro + body if intro else _cap(body)


def _time(rng: random.Random) -> str:
    t = rng.choice(TIMES_AT)
    if rng.random() < 0.6:
        return f"{t} {rng.choice(TIME_TAILS[t])}"
    return t


def with_s(word: str) -> str:
    """Предлог «с/со» перед словом: «со Светланой», «со мной», но «с Сергеем»."""
    w = word.lower()
    if len(w) > 1 and w[0] in "сзшжщ" and w[1] not in "аеёиоуыэюя":
        return "со " + word
    if w.startswith(("мн", "вс", "вт")):
        return "со " + word
    return "с " + word


def gen_work(rng: random.Random) -> str:
    k = rng.randrange(10)
    if k == 0:
        return _with_intro(f"{rng.choice(VERBS_IMP)}, пожалуйста, {rng.choice(THINGS_ACC)} {rng.choice(WHEN)}.", rng, True)
    if k == 1:
        name = rng.choice(NAMES_DAT)
        return _with_intro(f"{rng.choice(VERBS_SEND)} {rng.choice(THINGS_ACC)} {name}, {rng.choice(REASONS)}.", rng, True)
    if k == 2:
        v = rng.choice(VERBS_PAST_M + VERBS_PAST_F)
        return _with_intro(f"я уже {v} {rng.choice(THINGS_ACC)}, можно двигаться дальше.", rng)
    if k == 3:
        i = rng.randrange(len(NAMES_NOM))
        verb = rng.choice(VERBS_PAST_F if NAMES_NOM[i] in FEM_NAMES else VERBS_PAST_M)
        return f"{NAMES_NOM[i]} {verb} {rng.choice(THINGS_ACC)} и попросил{'а' if NAMES_NOM[i] in FEM_NAMES else ''} ничего не менять."
    if k == 4:
        return _with_intro(f"давай созвонимся {with_s(rng.choice(NAMES_INS))} {rng.choice(DAYS_ACC)} {_time(rng)}.", rng, True)
    if k == 5:
        return f"{rng.choice(GREETINGS)} {_cap(rng.choice(VERBS_IMP))}, пожалуйста, {rng.choice(THINGS_ACC)} {rng.choice(WHEN)}."
    if k == 6:
        return _with_intro(f"встреча {rng.choice(PLACES_LOC)} переносится {rng.choice(DAYS_ACC).replace('в ', 'на ', 1).replace('во ', 'на ', 1)}, {rng.choice(REASONS)}.", rng)
    if k == 7:
        return _with_intro(f"я {rng.choice(FEELINGS)}, что мы наконец закончили {rng.choice(THINGS_ACC)}.", rng)
    if k == 8:
        return _with_intro(f"если {rng.choice(NAMES_DAT)} будет удобно {rng.choice(WHEN)}, мы быстро всё согласуем.", rng)
    return _with_intro(f"не забудь отправить {rng.choice(THINGS_ACC)} {rng.choice(NAMES_DAT)} {rng.choice(WHEN)}.", rng, True)


HOME_ACTS = [
    "вынести мусор", "погулять с собакой", "забрать детей из школы", "купить продукты",
    "оплатить коммуналку", "записаться к врачу", "позвонить бабушке", "полить цветы",
    "забрать посылку", "заправить машину", "приготовить ужин", "постирать бельё",
    "починить кран на кухне", "заказать такси до аэропорта", "продлить страховку",
    "отнести куртку в химчистку", "купить подарок маме", "сходить в аптеку",
]
WEATHER = ["идёт снег", "очень жарко", "льёт дождь", "сильный ветер", "на улице скользко", "туман"]


def gen_home(rng: random.Random) -> str:
    k = rng.randrange(8)
    a = rng.choice(HOME_ACTS)
    if k == 0:
        return f"Не забудь {rng.choice(WHEN)} {a}."
    if k == 1:
        return _with_intro(f"мне нужно {rng.choice(WHEN)} {a} и {rng.choice([x for x in HOME_ACTS if x != a])}.", rng)
    if k == 2:
        return f"Сегодня {rng.choice(WEATHER)}, так что лучше {rng.choice(['остаться дома', 'взять такси', 'одеться потеплее', 'выйти пораньше'])}."
    if k == 3:
        return f"Напомни мне {_time(rng)} {a}."
    if k == 4:
        return f"Если успеешь, помоги мне {a}, а то я не справляюсь."
    if k == 5:
        return f"{rng.choice(GREETINGS)} Я {rng.choice(PLACES_LOC)}, буду минут через {rng.choice(['пять', 'десять', 'пятнадцать', 'двадцать', 'тридцать'])}."
    if k == 6:
        return _with_intro(f"{rng.choice(DAYS_ACC)} я не смогу {a}, давай поменяемся.", rng)
    return f"Я забыл {a}, сделаю это {rng.choice(WHEN)}."


TECH_THINGS = ["сборка", "приложение", "сервер", "скрипт", "база данных", "страница", "кнопка", "модель", "тест"]
TECH_PROBLEMS_F = {"сборка": "падает", "приложение": "вылетает", "сервер": "не отвечает", "скрипт": "зависает",
                   "база данных": "тормозит", "страница": "не грузится", "кнопка": "не нажимается",
                   "модель": "ошибается", "тест": "не проходит"}


def gen_tech(rng: random.Random) -> str:
    k = rng.randrange(6)
    t = rng.choice(TECH_THINGS)
    if k == 0:
        return _with_intro(f"{t} {TECH_PROBLEMS_F[t]} {rng.choice(['после обновления', 'на проде', 'только ночью', 'у части пользователей', 'на старых телефонах'])}.", rng)
    if k == 1:
        return f"Я посмотрел логи: {t} {TECH_PROBLEMS_F[t]} из-за {rng.choice(['нехватки памяти', 'неверного конфига', 'старой версии библиотеки', 'таймаута сети'])}."
    if k == 2:
        return _with_intro(f"нужно {rng.choice(['обновить зависимости', 'переписать этот модуль', 'добавить тесты', 'включить кэширование', 'почистить логи'])}, иначе {t} так и будет {rng.choice(['падать', 'тормозить', 'ошибаться'])}.", rng, True)
    if k == 3:
        return f"Сделай, пожалуйста, ревью моего пулреквеста {rng.choice(WHEN)}."
    if k == 4:
        return _with_intro(f"после рефакторинга {t} работает {rng.choice(['в два раза быстрее', 'стабильнее', 'намного быстрее', 'без ошибок'])}.", rng)
    return f"Выкатываем релиз {rng.choice(DAYS_ACC)}, если все тесты пройдут."


def gen_question(rng: random.Random) -> Tuple[str, str]:
    """Прямые вопросы (?) и косвенные вопросы или просьбы (.) по одному правилу."""
    clause = rng.choice(QUESTION_CLAUSES)
    r = rng.random()
    if r < 0.30:
        lead = rng.choice(DIRECT_LEADS)
        tgt = f"{lead} {clause}?" if lead else f"{_cap(clause)}?"
        return tgt, "direct_qmark"
    if r < 0.45:
        return f"{rng.choice(GREETINGS)} {rng.choice(DIRECT_LEADS[1:])} {clause}?", "direct_qmark"
    lead = rng.choice(INDIRECT_LEADS)
    return f"{lead} {clause}.", "indirect_dot"


DIRECT_LEADS = ["", "Подскажи,", "Подскажи, пожалуйста,", "Не подскажешь,", "Ты не знаешь,",
                "Ты не помнишь,", "Не знаешь случайно,", "Как думаешь,", "Можешь узнать,",
                "Можешь посмотреть,", "Ты не в курсе,", "Не подскажете,", "Вы не знаете,"]
INDIRECT_LEADS = ["Узнай,", "Узнай, пожалуйста,", "Проверь,", "Проверь, пожалуйста,", "Посмотри,",
                  "Посмотри, пожалуйста,", "Расскажи,", "Объясни,", "Объясни, пожалуйста,", "Напомни,",
                  "Напомни мне,", "Уточни,", "Уточни, пожалуйста,", "Я не знаю,", "Я не помню,",
                  "Я не понимаю,", "Мне интересно,", "Надо понять,", "Нужно выяснить,", "Давай проверим,",
                  "Давай разберёмся,", "Непонятно,", "Никто не знает,", "Он спросил,", "Она спросила,",
                  "Я хочу понять,", "Хотелось бы узнать,", "Запиши,", "Покажи,"]
QUESTION_CLAUSES = list(v1.INDIRECT_CLAUSES) + [
    "где можно оставить машину", "сколько стоит билет на электричку", "когда приедет мастер",
    "почему не работает интернет", "кто забрал мою кружку", "во сколько закрывается магазин",
    "как добраться до аэропорта", "какой пароль от роутера", "куда отправлять документы",
    "можно ли вернуть товар без чека", "нужно ли брать с собой паспорт", "успеем ли мы на поезд",
    "почему так долго не приходит посылка", "когда будет готов отчёт", "кто сегодня дежурит",
    "сколько человек придёт на встречу", "где лучше заказать торт", "как продлить подписку",
    "что нужно для оформления визы", "почему тесты падают на сервере", "когда заканчивается акция",
    "какой размер обуви носит ребёнок", "где лежат запасные ключи", "зачем нужен этот пункт в договоре",
    "как часто нужно менять фильтр", "во сколько начинается сеанс", "работает ли бассейн в праздники",
    "сколько ехать до дачи", "кто будет вести презентацию", "откуда взялась эта ошибка",
]


SELFCORR_MARKERS = ["ой нет", "нет", "то есть", "вернее", "ой", "точнее", "в смысле", "ну то есть",
                    "ой то есть", "извини", "нет нет"]
SELFCORR_SLOTS: Dict[str, List[str]] = {
    "day": DAYS_ACC,
    "time": TIMES_AT,
    "name_dat": NAMES_DAT,
    "name_ins": NAMES_INS,
    "place": PLACES_LOC,
    "count": ["две", "три", "четыре"],
    "count_small": ["два", "три", "четыре"],
    "count_gen": ["пять", "шесть", "семь", "восемь", "десять", "двенадцать"],
    "when": ["сегодня", "завтра", "послезавтра", "вечером", "утром", "после обеда"],
    "color": ["красную", "синюю", "зелёную", "чёрную", "белую", "жёлтую"],
    "floor": ["на втором", "на третьем", "на пятом", "на седьмом", "на десятом"],
}
SELFCORR_TEMPLATES: List[Tuple[str, str]] = [
    ("Давай встретимся {X} вечером.", "day"),
    ("Приходи {X}, я буду дома.", "day"),
    ("Созвон перенесли на завтра {X}.", "time"),
    ("Будильник поставь {X} утра.", "time"),
    ("Напиши {X}, что отчёт готов.", "name_dat"),
    ("Отправь договор {X} на почту.", "name_dat"),
    ("Я сегодня обедаю с {X}.", "name_ins"),
    ("Подожди меня {X}, я скоро.", "place"),
    ("Возьми {X} бутылки воды.", "count"),
    ("Наш офис {X} этаже.", "floor"),
    ("Запиши меня {X} на стрижку.", "day"),
    ("Я позвоню {X} после работы.", "name_dat"),
    ("Закажи столик {X} вечера.", "time"),
    ("Мы договорились с {X} о встрече.", "name_ins"),
    ("Билеты я взял {X}.", "day"),
    ("Отчёт нужно сдать {X}.", "day"),
    ("Курьер приедет {X}.", "day"),
    ("Совещание начнётся {X}.", "time"),
    ("Магазин открывается {X} утра.", "time"),
    ("Забери меня {X}.", "place"),
    ("Ключи я оставил {X}.", "place"),
    ("Передай привет {X} от меня.", "name_dat"),
    ("Позвони {X}, это срочно.", "name_dat"),
    ("Мне нужно {X} яблок.", "count_gen"),
    ("Купи {X} пакета молока.", "count_small"),
    ("Нас будет {X} человек.", "count_gen"),
    ("Принеси {X} ручку.", "color"),
    ("Я живу {X} этаже.", "floor"),
    ("Поставь встречу {X} на утро.", "day"),
    ("Скажи {X}, что всё в силе.", "name_dat"),
    ("Сегодня я ужинаю с {X}.", "name_ins"),
    ("Давай обсудим это {X}.", "when"),
    ("Пришли мне документы {X}.", "when"),
]


def gen_selfcorr(rng: random.Random) -> Tuple[str, str]:
    tpl, slot = rng.choice(SELFCORR_TEMPLATES)
    vals = SELFCORR_SLOTS[slot]
    wrong, right = rng.sample(vals, 2)
    marker = rng.choice(SELFCORR_MARKERS)
    if "с {X}" in tpl:  # «с Сергеем», но «со Светланой»
        tgt = tpl.replace("с {X}", with_s(right))
        src_body = tpl.replace("с {X}", f"{with_s(wrong)} {marker} {with_s(right) if rng.random() < 0.5 else right}")
        return strip_all(src_body, rng), tgt
    tgt = tpl.replace("{X}", right)
    # Иногда человек повторяет предлог: «в пятницу ой нет в субботу», иногда нет
    right_spoken = right
    if slot == "day" and rng.random() < 0.3:
        right_spoken = right.split(" ", 1)[1]
    src_body = tpl.replace("{X}", f"{wrong} {marker} {right_spoken}")
    src = strip_all(src_body, rng)
    return src, tgt


LIST_NOUNS_ACC = [
    "молоко", "хлеб", "яйца", "сыр", "масло", "сметану", "курицу", "рис", "гречку", "яблоки", "бананы",
    "помидоры", "огурцы", "лук", "морковь", "картошку", "кофе", "чай", "сахар", "соль", "печенье",
    "воду", "сок", "зелень", "творог", "макароны", "шоколад", "салфетки", "стиральный порошок",
]
LIST_TRAVEL_ACC = ["паспорт", "билеты", "зарядку", "наушники", "аптечку", "очки", "страховку", "кошелёк",
                   "ключи", "зонт", "свитер", "крем от солнца", "пауэрбанк", "документы на машину"]
LIST_TECH_ACC = ["логи", "метрики", "конфиг", "резервные копии", "права доступа", "сертификаты",
                 "зависимости", "переменные окружения", "документацию", "тесты"]
LIST_FRAMES = [
    ("Купи, пожалуйста, {L}.", LIST_NOUNS_ACC), ("Не забудь купить {L}.", LIST_NOUNS_ACC),
    ("Добавь в список покупок {L}.", LIST_NOUNS_ACC), ("Возьми с собой {L}.", LIST_TRAVEL_ACC),
    ("Я положил в чемодан {L}.", LIST_TRAVEL_ACC), ("Перед релизом проверь {L}.", LIST_TECH_ACC),
    ("Нужно обновить {L}.", LIST_TECH_ACC), ("Проверь, что ты взял {L}.", LIST_TRAVEL_ACC),
]


def gen_list(rng: random.Random) -> str:
    frame, pool = rng.choice(LIST_FRAMES)
    k = rng.choice([3, 3, 4, 4, 5, 6])
    items = rng.sample(pool, min(k, len(pool)))
    joined = ", ".join(items[:-1]) + " и " + items[-1]
    return frame.replace("{L}", joined)


EXTRA_BRANDS: List[Tuple[str, List[str]]] = [
    ("YouTube", ["ютуб", "ютюб", "ю туб", "ютубе"]),
    ("WhatsApp", ["ватсап", "вотсап", "ватсапп", "вацап", "ватсапе"]),
    ("Excel", ["эксель", "ексель", "экселе"]),
    ("Word", ["ворд", "ворде"]),
    ("Windows", ["виндовс", "виндоус", "виндовсе"]),
    ("Linux", ["линукс", "линуксе"]),
    ("Android", ["андроид", "андроиде"]),
    ("iPhone", ["айфон", "айфоне"]),
    ("Figma", ["фигма", "фигме", "фигму"]),
    ("Notion", ["ноушн", "ноушен", "ношн"]),
    ("Slack", ["слак", "слэк", "слаке"]),
    ("Jira", ["джира", "джиру", "джире"]),
    ("Kubernetes", ["кубернетис", "кубернетес"]),
    ("Google", ["гугл", "гугле"]),
    ("Microsoft", ["майкрософт", "микрософт"]),
    ("Wi-Fi", ["вайфай", "вай фай"]),
    ("USB", ["юсб", "ю эс би"]),
    ("SSD", ["эсэсди", "эс эс ди"]),
    ("Git", ["гит"]),
    ("React", ["реакт", "реакте"]),
    ("TypeScript", ["тайпскрипт", "тайп скрипт"]),
    ("JavaScript", ["джаваскрипт", "джава скрипт"]),
    ("Kotlin", ["котлин", "котлине"]),
    ("Swift", ["свифт", "свифте"]),
    ("Xcode", ["икскод", "экскод"]),
    ("Home Assistant", ["хоум ассистент", "хом ассистант"]),
    ("Ollama", ["оллама", "олама"]),
    ("OpenAI", ["опен эй ай", "опенаи", "оупен эй ай"]),
    ("LLM", ["эл эл эм", "элэлэм"]),
    ("SQL", ["эскьюэль", "эс кью эль"]),
]
ALL_BRANDS = list(v1.TECH_BRAND_VARIANTS) + EXTRA_BRANDS
EXTRA_BRAND_TEMPLATES: List[Tuple[str, str]] = [
    ("скинь мне это в {bad}", "Скинь мне это в {good}."),
    ("я давно пользуюсь {bad} и всё устраивает", "Я давно пользуюсь {good}, и всё устраивает."),
    ("после обновления {bad} всё стало работать медленнее", "После обновления {good} всё стало работать медленнее."),
    ("а ты пробовал {bad}", "А ты пробовал {good}?"),
    ("у нас вся документация лежит в {bad}", "У нас вся документация лежит в {good}."),
    ("сравни пожалуйста {bad} и {bad2} по скорости", "Сравни, пожалуйста, {good} и {good2} по скорости."),
    ("мне кажется {bad} для этого не подходит", "Мне кажется, {good} для этого не подходит."),
    ("установи {bad} и перезагрузи компьютер", "Установи {good} и перезагрузи компьютер."),
    ("без {bad} эта функция не заработает", "Без {good} эта функция не заработает."),
    ("я перенёс проект с {bad} на {bad2}", "Я перенёс проект с {good} на {good2}."),
    ("почему {bad} не видит мой микрофон", "Почему {good} не видит мой микрофон?"),
    ("в {bad} есть удобная функция для этого", "В {good} есть удобная функция для этого."),
]
ALL_BRAND_TEMPLATES = list(v1.BRAND_SENTENCE_TEMPLATES) + EXTRA_BRAND_TEMPLATES


def gen_brand(rng: random.Random) -> Tuple[str, str]:
    good, bads = rng.choice(ALL_BRANDS)
    good2, bads2 = rng.choice(ALL_BRANDS)
    while good2 == good:
        good2, bads2 = rng.choice(ALL_BRANDS)
    src_tpl, tgt_tpl = rng.choice(ALL_BRAND_TEMPLATES)
    src = src_tpl.format(bad=rng.choice(bads), bad2=rng.choice(bads2))
    tgt = tgt_tpl.format(good=good, good2=good2)
    if rng.random() < 0.25:
        src = corrupt_words(src, rng, 1)
    if rng.random() < 0.2:
        src = _cap(src) + "."
    return src, tgt


# ---------------------------------------------------------------------------
# 5. Сборка набора
# ---------------------------------------------------------------------------

def _load_clean_text(paths: Sequence[Path]) -> List[str]:
    out: List[str] = []
    for p in paths:
        with p.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("{"):
                    try:
                        line = json.loads(line)["target"]
                    except Exception:
                        continue
                out.append(line)
    return out


def _load_exclude(paths: Sequence[Path]) -> set:
    keys = set()
    for p in paths:
        with p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    keys.add(norm_key(json.loads(line)["target"]))
    return keys


def build(n: int, seed: int, clean_text: Sequence[str], n_clean: int, exclude: set,
          max_per_target: int) -> List[dict]:
    rng = random.Random(seed)
    per_target: Dict[str, int] = {}
    seen_pairs = set()
    rows: List[dict] = []
    rejected = {"excluded": 0, "dup": 0, "cap": 0}

    def add(src: str, tgt: str, mode: str, origin: str, cap: int = max_per_target) -> bool:
        src = SPACE_RE.sub(" ", src).strip()
        tgt = SPACE_RE.sub(" ", tgt).strip()
        if not src or not tgt:
            return False
        k = norm_key(tgt)
        if k in exclude:
            rejected["excluded"] += 1
            return False
        if (src, tgt) in seen_pairs:
            rejected["dup"] += 1
            return False
        if per_target.get(k, 0) >= cap:
            rejected["cap"] += 1
            return False
        seen_pairs.add((src, tgt))
        per_target[k] = per_target.get(k, 0) + 1
        rows.append({"source": src, "target": tgt, "mode": mode, "book": origin})
        return True

    # Доли синтетики (в сумме 1.0)
    plan: List[Tuple[float, str, Callable[[], Tuple[str, str, str]]]] = []

    def clean_from(gen):
        def f():
            tgt = gen(rng)
            src, mode = corrupt_clean(tgt, rng)
            return src, tgt, mode
        return f

    def q():
        tgt, mode = gen_question(rng)
        src = strip_all(tgt, rng)
        if rng.random() < 0.3:
            src += "?" if mode == "indirect_dot" else "."  # ложный знак на входе
        if rng.random() < 0.25:
            src = corrupt_words(src, rng, 1)
        return src, tgt, mode

    def sc():
        src, tgt = gen_selfcorr(rng)
        return src, tgt, "self_correction"

    def br():
        src, tgt = gen_brand(rng)
        return src, tgt, "brand_translit"

    def lst():
        tgt = gen_list(rng)
        src = strip_all(tgt, rng)
        if rng.random() < 0.2:
            src = corrupt_words(src, rng, 1)
        return src, tgt, "lists"

    def curated():
        tgt = rng.choice(v1.CURATED_CLEAN + v1.DIRECT_Q_PAIRS)
        src, mode = corrupt_clean(tgt, rng)
        return src, tgt, mode

    plan = [
        (0.22, "synth_work", clean_from(gen_work)),
        (0.12, "synth_home", clean_from(gen_home)),
        (0.08, "synth_tech", clean_from(gen_tech)),
        (0.16, "synth_qmark", q),
        (0.12, "synth_self_corr", sc),
        (0.18, "synth_brands", br),
        (0.05, "synth_lists", lst),
        (0.06, "synth_curated", curated),
    ]
    weights = [p[0] for p in plan]

    attempts = 0
    while len(rows) < n and attempts < n * 20:
        attempts += 1
        _, origin, fn = rng.choices(plan, weights=weights)[0]
        # У кураторских фраз и самоисправлений мало разных целей, но много разных входов
        cap = max_per_target * 4 if origin in ("synth_curated", "synth_self_corr") else max_per_target
        src, tgt, mode = fn()
        add(src, tgt, mode, origin, cap)

    # Чистый внешний текст (книги, Википедия): каждая фраза один-два раза
    if clean_text and n_clean > 0:
        pool = list(clean_text)
        rng.shuffle(pool)
        added = 0
        for tgt in pool:
            if added >= n_clean:
                break
            src, mode = corrupt_clean(tgt, rng)
            if add(src, tgt, mode, "clean_text", cap=2):
                added += 1

    rng.shuffle(rows)
    print(f"Built {len(rows)} rows (attempts={attempts}) | rejected: {rejected}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=120000, help="сколько синтетических пар")
    ap.add_argument("--clean-text", type=Path, nargs="*", default=[],
                    help="файлы с чистыми фразами: .txt (строка = фраза) или .jsonl с полем target")
    ap.add_argument("--n-clean", type=int, default=0, help="сколько пар сделать из чистого текста")
    ap.add_argument("--exclude", type=Path, nargs="*", default=[], help="jsonl, цели которых нельзя брать в обучение")
    ap.add_argument("--max-per-target", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    if _MORPH is None:
        print("WARNING: pymorphy3 не установлен, ошибки окончаний будут как в v1 (pip install pymorphy3 pymorphy3-dicts-ru)")
    clean = _load_clean_text(args.clean_text)
    exclude = _load_exclude(args.exclude)
    rows = build(args.n, args.seed, clean, args.n_clean, exclude, args.max_per_target)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    modes: Dict[str, int] = {}
    for r in rows:
        modes[r["mode"]] = modes.get(r["mode"], 0) + 1
    print(f"Wrote {args.out} | modes: {dict(sorted(modes.items(), key=lambda x: -x[1]))}")


if __name__ == "__main__":
    main()
