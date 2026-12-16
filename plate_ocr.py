"""Чтение номера нейросетью (свёрточная сеть + CTC) через cv2.dnn.

Сеть выдаёт для каждой из T вертикальных полос номера вероятности символов.
Обычная расшифровка CTC берёт самый вероятный символ в каждой полосе; здесь же
ищется самая вероятная строка, которая точно подходит под шаблон номера
(например L DDD LL DD): на месте буквы рассматриваются только буквы, на месте
цифры только цифры. Так сеть не может выдать «невозможный» номер.

Модель обучается скриптом tools/train_ocr.py.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from plate_format import DIGITS, FORMATS, region_ok

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
INPUT_H, INPUT_W = 32, 128
DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "plate_ocr.onnx"
NEG = -1e9


def prepare(gray):
    """Изображение номера -> тензор 1x1xHxW для сети."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    x = cv2.resize(gray, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    x = (x - x.mean()) / (x.std() + 1e-6)
    return x[None, None]


@dataclass(frozen=True)
class OcrResult:
    text: str
    country: str
    confidence: float  # 0..1: вероятность самого сомнительного символа
    fit: float = 1.0   # 0..1: насколько путь с форматом близок к лучшему пути без формата


@lru_cache(maxsize=None)
def _lattice(pattern, letters):
    """Граф состояний CTC для шаблона: метки состояний и их предшественники."""
    allowed = [[ALPHABET.index(c) + 1 for c in (DIGITS if kind == "D" else letters) if c in ALPHABET]
               for kind in pattern]
    labels, pos, blanks, chars = [], [], [], []
    for k in range(len(pattern) + 1):
        blanks.append(len(labels))
        labels.append(0)
        pos.append(-1)
        if k < len(pattern):
            chars.append([])
            for cls in allowed[k]:
                chars[k].append(len(labels))
                labels.append(cls)
                pos.append(k)
    preds = []
    for s, (lab, k) in enumerate(zip(labels, pos)):
        p = [s]
        if lab == 0:  # blank перед символом k' = номер этого blank
            kb = blanks.index(s)
            if kb > 0:
                p += chars[kb - 1]
        else:
            p.append(blanks[k])
            if k > 0:
                p += [c for c in chars[k - 1] if labels[c] != lab]
        preds.append(p)
    width = max(map(len, preds))
    pred_idx = np.array([p + [p[0]] * (width - len(p)) for p in preds])
    starts = [blanks[0]] + chars[0]
    ends = [blanks[-1]] + chars[-1]
    return np.array(labels), pred_idx, starts, ends, np.array(pos)


def constrained_decode(logp, pattern, letters, return_probs=False):
    """Лучший путь CTC под шаблон. logp: (T, C).

    Возвращает (лог. вероятность пути, строка) или, с return_probs, ещё и
    вероятность каждого символа (максимум по полосам, где он стоит на пути).
    """
    labels, pred_idx, starts, ends, pos = _lattice(pattern, letters)
    T = logp.shape[0]
    emit = logp[:, labels]  # (T, S)
    score = np.full(len(labels), NEG)
    score[starts] = emit[0, starts]
    back = np.zeros((T, len(labels)), dtype=np.int64)
    for t in range(1, T):
        cand = score[pred_idx]  # (S, P)
        arg = cand.argmax(1)
        back[t] = pred_idx[np.arange(len(labels)), arg]
        score = cand[np.arange(len(labels)), arg] + emit[t]
    end = max(ends, key=lambda s: score[s])
    if score[end] <= NEG / 2:
        return (NEG, None, []) if return_probs else (NEG, None)
    best, s = score[end], end
    path = [s]
    for t in range(T - 1, 0, -1):
        s = back[t, s]
        path.append(s)
    text, probs, prev = [], [], None
    for t, s in enumerate(reversed(path)):
        if labels[s]:
            p = float(np.exp(logp[t, labels[s]]))
            if s != prev:
                text.append(ALPHABET[labels[s] - 1])
                probs.append(p)
            else:
                probs[-1] = max(probs[-1], p)
        prev = s
    return (best, "".join(text), probs) if return_probs else (best, "".join(text))


def greedy_decode(logp):
    best = logp.argmax(1)
    out, prev = [], 0
    for k in best:
        if k != prev and k != 0:
            out.append(ALPHABET[k - 1])
        prev = k
    return "".join(out)


class PlateOCR:
    def __init__(self, model_path=DEFAULT_MODEL):
        self.net = cv2.dnn.readNetFromONNX(str(model_path))

    def log_probs(self, image):
        self.net.setInput(prepare(image))
        out = self.net.forward()  # (1, C, 1, T)
        return out[0, :, 0, :].T  # (T, C)

    def read(self, image, countries=None):
        """Лучший номер под один из форматов или None."""
        logp = self.log_probs(image)
        free = logp.max(1).sum()  # лучший путь без ограничений
        best = None
        for fmt in FORMATS:
            if countries and fmt.country not in countries:
                continue
            for pattern in fmt.patterns:
                score, text, probs = constrained_decode(logp, pattern, fmt.letters, True)
                if text is None or not region_ok(fmt.country, text):
                    continue
                if best is None or score > best[0]:
                    best = (score, text, fmt.country, probs)
        if best is None:
            return None
        score, text, country, probs = best
        fit = float(np.exp((score - free) / len(text)))
        return OcrResult(text, country, min(min(probs), fit), fit)
