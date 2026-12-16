"""Проверка и исправление формата номера по позициям символов.

Tesseract часто путает похожие буквы и цифры (O/0, B/8, A/4 ...). Если знать,
на каком месте должна стоять буква, а на каком цифра, большинство таких ошибок
исправляется однозначно.

Форматы (L - буква, D - цифра):
    RU: L DDD LL DD(D)   например A123BC77, A123BC777
    TJ: DDDD LL DD       например 1234AB01 (физические лица)
        DDD LL DD        например 700SH03 (юридические лица)

Таджикские номера с 2014 года пишутся латиницей. Википедия перечисляет буквы
A B E K M H O P C T X + D J Z Y, но на реальных номерах (объявления Somon.tj)
встречаются и Q, F, L, N, R, S, U, V, W, поэтому разрешена вся латиница.
"""
from dataclasses import dataclass
from itertools import combinations

# Кириллица на российских номерах: только буквы, совпадающие с латиницей.
RU_LETTERS = "ABEKMHOPCTYX"
TJ_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"

# Что OCR мог прочитать вместо цифры/буквы.
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "U": "0", "C": "0",
            "I": "1", "L": "1", "J": "1", "T": "7", "Z": "2", "S": "5",
            "B": "8", "G": "6", "A": "4", "Y": "4", "E": "8", "H": "4"}
TO_LETTER = {"0": "O", "8": "B", "4": "A", "7": "T", "1": "T", "3": "B", "6": "B", "5": "C",
             "2": "Z"}

CYRILLIC_TO_LATIN = str.maketrans("АВЕКМНОРСТУХ", "ABEKMHOPCTYX")


@dataclass(frozen=True)
class PlateFormat:
    country: str
    patterns: tuple  # шаблоны из L и D
    letters: str


FORMATS = (
    PlateFormat("RU", ("LDDDLLDD", "LDDDLLDDD"), RU_LETTERS),
    PlateFormat("TJ", ("DDDDLLDD", "DDDLLDD"), TJ_LETTERS),
)


@dataclass(frozen=True)
class PlateMatch:
    text: str
    country: str
    corrections: int  # сколько символов пришлось исправить или выбросить


def normalize(text):
    """Верхний регистр, кириллица -> латиница, только буквы и цифры."""
    text = text.upper().translate(CYRILLIC_TO_LATIN)
    return "".join(ch for ch in text if ch.isascii() and ch.isalnum())


def _fit(chars, pattern, letters):
    """Подгоняет строку под шаблон той же длины. Возвращает (текст, число замен) или None."""
    out, fixes = [], 0
    for ch, kind in zip(chars, pattern):
        if kind == "D":
            if ch not in DIGITS:
                ch, fixes = TO_DIGIT.get(ch), fixes + 1
        elif ch not in letters:
            ch, fixes = TO_LETTER.get(ch), fixes + 1
            if ch is not None and ch not in letters:
                ch = None
        if ch is None:
            return None
        out.append(ch)
    return "".join(out), fixes


def region_ok(country, text):
    if country == "RU":
        region = text[6:]
        # Трёхзначные коды регионов начинаются с 1, 7 или 9 (102, 777, 977 ...).
        return region != "00" and (len(region) == 2 or region[0] in "179")
    return text[-2:] != "00"


def match_plate(raw, countries=None, max_drop=2):
    """Лучшая интерпретация строки OCR как номера или None.

    Пробует выбросить до max_drop лишних символов (мусор с рамки, флага, RUS)
    и исправить перепутанные буквы/цифры по позициям.
    """
    chars = normalize(raw)
    best = None
    for fmt in FORMATS:
        if countries and fmt.country not in countries:
            continue
        for pattern in fmt.patterns:
            drop = len(chars) - len(pattern)
            if drop < 0 or drop > max_drop:
                continue
            for removed in combinations(range(len(chars)), drop):
                kept = [c for i, c in enumerate(chars) if i not in removed]
                fitted = _fit(kept, pattern, fmt.letters)
                if fitted is None or not region_ok(fmt.country, fitted[0]):
                    continue
                cand = PlateMatch(fitted[0], fmt.country, fitted[1] + drop)
                if best is None or cand.corrections < best.corrections:
                    best = cand
    return best


def is_valid(text, countries=None):
    m = match_plate(text, countries, max_drop=0)
    return m is not None and m.corrections == 0
