"""Оценка точности распознавания на размеченном наборе.

Набор: папка с labels.csv (колонки file, plate) и картинками в img/.
    --mode crop   картинки - уже вырезанные номера (проверяется только OCR);
    --mode full   картинки - фото автомобилей (поиск номера + OCR).

Пример:
    python tools/download_plates.py --split test -n 100
    python evaluate.py data/ru_plates/test
"""
import argparse
import csv
import time
from pathlib import Path

import cv2

from plate_format import normalize
from plate_ocr import DEFAULT_MODEL
from recognizer import crop_plate, detect_plates, find_plates, load_cascade, read_plate

ROOT = Path(__file__).resolve().parent
DEFAULT_CASCADE = ROOT / "haar_cascades" / "haarcascade_russian_plate_number.xml"


def char_accuracy(pred, true):
    """Доля верных символов (через расстояние Левенштейна)."""
    prev = list(range(len(true) + 1))
    for i, p in enumerate(pred, 1):
        cur = [i]
        for j, t in enumerate(true, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (p != t)))
        prev = cur
    return max(0.0, 1 - prev[-1] / max(len(true), 1))


_free = {}


def free_ocr(path):
    from plate_ocr import PlateOCR
    if path not in _free:
        _free[path] = PlateOCR(path)
    return _free[path]


def recognize_full(image, cascade, countries, engine="auto", model_path=DEFAULT_MODEL):
    if engine == "nn" or (engine == "auto" and Path(model_path).exists()):
        found = find_plates(image, cascade, countries, model_path)
        return (found[0][0], [f"{t} ({c:.0%})" for t, c, _ in found]) if found else (None, [])
    kw = {"engine": engine, "model_path": model_path}
    for rect in detect_plates(image, cascade):
        text, raw = read_plate(crop_plate(image, rect), countries, **kw)
        if text:
            return text, raw
    return None, []


def main():
    parser = argparse.ArgumentParser(description="Оценка точности распознавания номеров")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--mode", choices=["crop", "full"], default="crop")
    parser.add_argument("--country", action="append", choices=["RU", "TJ"],
                        help="ограничить форматы (можно несколько раз)")
    parser.add_argument("--cascade", default=DEFAULT_CASCADE)
    parser.add_argument("--engine", choices=["auto", "nn", "tesseract"], default="auto")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--any-format", action="store_true",
                        help="читать без шаблона номера (для номеров других стран: KZ, KG ...)")
    parser.add_argument("--labels", default="labels.csv", help="файл разметки внутри папки набора")
    parser.add_argument("--errors", type=Path, help="сохранить ошибки в CSV")
    args = parser.parse_args()

    cascade = load_cascade(args.cascade) if args.mode == "full" else None
    rows = list(csv.DictReader(open(args.dataset / args.labels, encoding="utf-8")))
    exact = chars = 0.0
    errors = []
    start = time.time()
    for row in rows:
        image = cv2.imread(str(args.dataset / "img" / row["file"]))
        true = normalize(row["plate"])
        if args.any_format:
            from plate_ocr import greedy_decode
            pred, raw = greedy_decode(free_ocr(args.model).log_probs(image)), []
        elif args.mode == "crop":
            pred, raw = read_plate(image, args.country, args.engine, args.model)
        else:
            pred, raw = recognize_full(image, cascade, args.country,
                                       engine=args.engine, model_path=args.model)
        pred = pred or ""
        exact += pred == true
        chars += char_accuracy(pred, true)
        if pred != true:
            errors.append((row["file"], true, pred or "-", " | ".join(raw)))

    n = len(rows)
    print(f"Номеров: {n}, время на номер: {(time.time() - start) / max(n, 1):.2f} с")
    print(f"Полностью верно: {exact / n:.1%}   верных символов: {chars / n:.1%}")
    if errors:
        print("\nОшибки (файл / правильно / распознано / сырые строки OCR):")
        for e in errors:
            print("  " + " / ".join(e))
    if args.errors:
        with open(args.errors, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("file", "true", "pred", "raw"), *errors])


if __name__ == "__main__":
    main()
