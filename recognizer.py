"""Поиск номера на фото и чтение символов.

Основной способ чтения - нейросеть (plate_ocr.py, models/plate_ocr.onnx).
Если модели нет, используется Tesseract с проверкой формата.
"""
from collections import Counter
from functools import lru_cache

import cv2
import numpy as np

from plate_format import RU_LETTERS, TJ_LETTERS, match_plate, normalize
from plate_ocr import DEFAULT_MODEL, PlateOCR

WHITELIST = "".join(sorted(set(RU_LETTERS + TJ_LETTERS))) + "0123456789"
PLATE_HEIGHT = 100  # к этой высоте приводится вырезанный номер перед OCR


def load_cascade(path):
    cascade = cv2.CascadeClassifier(str(path))
    if cascade.empty():
        raise FileNotFoundError(f"Не удалось загрузить каскад: {path}")
    return cascade


def detect_plates(image_bgr, cascade, min_neighbors=15):
    """Рамки (x, y, w, h) найденных номеров, от самой уверенной к менее."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    rects, _, weights = cascade.detectMultiScale3(
        gray, scaleFactor=1.1, minNeighbors=min_neighbors, outputRejectLevels=True)
    order = np.argsort(-np.asarray(weights).ravel()) if len(rects) else []
    return [tuple(int(v) for v in rects[i]) for i in order]


def crop_plate(image_bgr, rect):
    """Вырезает номер из рамки каскада.

    Рамка каскада Хаара шире самого номера: срезаем края (фон, болты, рамку),
    иначе OCR читает их как лишние символы. Отступы в долях размера рамки.
    """
    x, y, w, h = rect
    top, bottom = int(h * 0.15), int(h * 0.08)
    left, right = int(w * 0.05), int(w * 0.08)
    return image_bgr[y + top:y + h - bottom, x + left:x + w - right]


def _resize(gray, height=PLATE_HEIGHT):
    scale = height / gray.shape[0]
    return cv2.resize(gray, (max(1, int(gray.shape[1] * scale)), height), interpolation=cv2.INTER_CUBIC)


def preprocess_variants(plate_bgr):
    """Несколько вариантов подготовки: OCR на них ошибается по-разному."""
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY) if plate_bgr.ndim == 3 else plate_bgr
    gray = _resize(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 8)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (3, 3), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 31, 10)
    variants = {"gray": clahe, "otsu": otsu, "adaptive": adaptive}
    # Белая рамка вокруг: Tesseract плохо читает текст, касающийся края.
    return {k: cv2.copyMakeBorder(v, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
            for k, v in variants.items()}


def ocr(image, psm=7, whitelist=WHITELIST):
    import pytesseract  # нужен только для запасного способа

    config = f"--psm {psm} --oem 3 -c tessedit_char_whitelist={whitelist}"
    return normalize(pytesseract.image_to_string(image, config=config))


def _char_boxes(binary_inv):
    """Рамки символов-кандидатов на бинарном изображении (символы белые)."""
    H, W = binary_inv.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary_inv, connectivity=8)
    boxes = []
    for x, y, w, h, area in stats[1:n]:
        touches_edge = x <= 1 or x + w >= W - 1
        if not (0.3 * H < h < 0.9 * H) or touches_edge:
            continue
        if w < 0.12 * h or w > 1.6 * h or area < 0.15 * w * h:
            continue
        if w > 0.85 * h:  # две склеенные цифры: делим пополам
            boxes += [(x, y, w // 2, h), (x + w // 2, y, w - w // 2, h)]
        else:
            boxes.append((x, y, w, h))
    boxes.sort()
    result = []
    for box in boxes:  # вложенные рамки (дырки в 0, 8 ...) выбрасываем
        if result and box[0] < result[-1][0] + result[-1][2] * 0.5:
            continue
        result.append(box)
    return result


def segment_chars(gray):
    """Делит номер на символы. Возвращает (бинарное изображение, рамки) или None."""
    gray = cv2.GaussianBlur(cv2.createCLAHE(2.0, (4, 8)).apply(_resize(gray)), (3, 3), 0)
    best = None
    for block in (25, 41, 61):
        for c in (5, 10, 15):
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY_INV, block, c)
            boxes = _char_boxes(binary)
            if len(boxes) not in (8, 9):
                continue
            # У хорошей нарезки основные символы одной высоты.
            heights = np.array([h for *_, h in boxes[:6]])
            score = heights.std() / heights.mean()
            if best is None or score < best[0]:
                best = (score, binary, boxes)
    return best[1:] if best else None


def ocr_by_chars(gray):
    """Распознаёт каждый символ отдельно (psm 10). Пустая строка, если нарезать не вышло."""
    seg = segment_chars(gray)
    if seg is None:
        return ""
    binary, boxes = seg
    chars = []
    for x, y, w, h in boxes:
        m = max(2, h // 10)
        glyph = 255 - binary[max(0, y - m):y + h + m, max(0, x - m):x + w + m]
        glyph = cv2.copyMakeBorder(glyph, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=255)
        ch = ocr(glyph, psm=10)[:1]
        chars.append(ch or "?")
    return "".join(chars)


@lru_cache(maxsize=None)
def _neural_ocr(path):
    return PlateOCR(path)


# Ниже этого ответ сети считается ненадёжным. На настоящих номерах уверенность ~1.0,
# на ложных срабатываниях каскада (фары, логотипы, вывески) - не выше ~0.8.
MIN_CONFIDENCE = 0.9


def read_plate(plate_bgr, countries=None, engine="auto", model_path=DEFAULT_MODEL,
               min_confidence=MIN_CONFIDENCE):
    """Читает номер с вырезанного изображения.

    engine: "nn" - нейросеть, "tesseract" - Tesseract, "auto" - нейросеть, если есть модель.
    Возвращает (номер или None, список строк для отладки).
    """
    if engine == "nn" or (engine == "auto" and model_path.exists()):
        result = _neural_ocr(str(model_path)).read(plate_bgr, countries)
        if result is None:
            return None, []
        note = [f"{result.text} (уверенность {result.confidence:.0%})"]
        return (result.text if result.confidence >= min_confidence else None), note
    return read_plate_tesseract(plate_bgr, countries)


def read_plate_tesseract(plate_bgr, countries=None):
    """Запасной способ: Tesseract на нескольких вариантах изображения + проверка формата."""
    raw = [ocr(img) for img in preprocess_variants(plate_bgr).values()]
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY) if plate_bgr.ndim == 3 else plate_bgr
    raw.append(ocr_by_chars(gray))
    matches = [m for m in (match_plate(r, countries) for r in raw) if m]
    if not matches:
        return None, raw
    votes = Counter(m.text for m in matches)
    best = min(matches, key=lambda m: (-votes[m.text], m.corrections))
    return best.text, raw
