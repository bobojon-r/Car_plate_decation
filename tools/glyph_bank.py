"""Банк настоящих символов: вырезает отдельные символы с размеченных фото номеров.

Как: номер с известным ответом бинаризуется с разными порогами, символы находятся
как связные компоненты одной высоты. Номер используется, только если число
найденных символов в точности совпало с ответом: тогда k-я компонента - это
k-й символ ответа. Иначе номер пропускается (лучше меньше символов, но чистых).

Из банка tools/synth_tj.py собирает новые таджикские номера из настоящих символов.

    python tools/glyph_bank.py --crops data/kz_plates/train --source kz --per-char 400
    python tools/glyph_bank.py --photos data/somon_tj --labels labels_train.csv --source tj
    python tools/glyph_bank.py --verify tj        # отбраковка неверно вырезанных символов

Результат: data/glyphs/<source>/<символ>/*.png (высота 64) и для фото с флагом
data/glyphs/<source>/_prefix/*.png - левая часть номера (флаг, TJ).
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from plate_ocr import ALPHABET, PlateOCR  # noqa: E402

GLYPH_H = 64


def cut(gray, text):
    """Режет номер на символы. Возвращает (префикс слева от символов, [символы]) или None."""
    from recognizer import _char_boxes

    scale = 100 / gray.shape[0]
    big = cv2.resize(gray, (max(1, int(gray.shape[1] * scale)), 100), interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(cv2.createCLAHE(2.0, (4, 8)).apply(big), (3, 3), 0)
    best = None
    for block in (25, 41, 61, 81):
        for c in (5, 10, 15):
            binary = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY_INV, block, c)
            boxes = _char_boxes(binary, split_wide=False)
            if not boxes:
                continue
            med = np.median([h for *_, h in boxes])
            boxes = [b for b in boxes if 0.75 * med <= b[3] <= 1.25 * med]
            if len(boxes) != len(text):
                continue
            heights = np.array([b[3] for b in boxes], dtype=np.float32)
            spread = heights.std() / heights.mean()
            if best is None or spread < best[0]:
                best = (spread, boxes)
    if best is None:
        return None
    glyphs = []
    for x, y, w, h in best[1]:
        m = max(2, h // 12)
        glyphs.append(big[max(0, y - m):y + h + m, max(0, x - m):x + w + m])
    x0 = best[1][0][0]
    return big[:, :max(0, x0 - 2)], glyphs


def save(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = img.shape
    cv2.imwrite(str(path), cv2.resize(img, (max(2, int(w * GLYPH_H / h)), GLYPH_H), interpolation=cv2.INTER_AREA))


def crops_from_folder(folder, labels):
    for row in csv.DictReader(open(folder / labels, encoding="utf-8")):
        img = cv2.imread(str(folder / "img" / row["file"]), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            yield row["file"], img, row["plate"].upper()


def crops_from_photos(folder, labels, ocr):
    """Для фото автомобилей: кандидат, который сеть прочитала ближе всего к ответу."""
    from evaluate import char_accuracy
    from recognizer import contour_candidates, crop_plate, crop_rotated, detect_plates, load_cascade
    cascade = load_cascade(ROOT / "haar_cascades" / "haarcascade_russian_plate_number.xml")
    for row in csv.DictReader(open(folder / labels, encoding="utf-8")):
        image = cv2.imread(str(folder / "img" / row["file"]))
        cands = [crop_plate(image, r) for r in detect_plates(image, cascade, 3)]
        cands += [crop_rotated(image, r) for r in contour_candidates(image)[:80]]
        best = None
        for crop in cands:
            if crop.size == 0 or min(crop.shape[:2]) < 8:
                continue
            res = ocr.read(crop, ["TJ"])
            acc = char_accuracy(res.text, row["plate"]) if res else 0
            if best is None or acc > best[0]:
                best = (acc, crop)
        if best and best[0] >= 0.75:
            yield row["file"], cv2.cvtColor(best[1], cv2.COLOR_BGR2GRAY), row["plate"]


def hog_features(img):
    hog = cv2.HOGDescriptor((32, 64), (16, 16), (8, 8), (8, 8), 9)
    x = cv2.resize(img, (32, 64), interpolation=cv2.INTER_AREA)
    x = cv2.normalize(x, None, 0, 255, cv2.NORM_MINMAX)
    return hog.compute(x).ravel()


def verify(bank_dir, source, k=7):
    """Отбраковка: символ, у которого среди k ближайших (по HOG) символов всего банка
    большинство - другие символы, перемещается в <source>/_rejected."""
    feats, labels, paths = [], [], []
    for src in sorted(p for p in bank_dir.iterdir() if p.is_dir()):
        for char_dir in src.iterdir():
            if char_dir.name.startswith("_"):
                continue
            for f in char_dir.glob("*.png"):
                img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    feats.append(hog_features(img))
                    labels.append(char_dir.name)
                    paths.append(f)
    feats = np.array(feats, np.float32)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-6
    labels = np.array(labels)
    rejected = 0
    for i, path in enumerate(paths):
        if path.parent.parent.name != source:
            continue
        sims = feats @ feats[i]
        sims[i] = -1
        nearest = labels[np.argsort(-sims)[:k]]
        if (nearest == labels[i]).sum() <= k // 2:
            target = bank_dir / source / "_rejected" / f"{labels[i]}_{path.name}"
            target.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target)
            rejected += 1
    print(f"{source}: отбраковано {rejected} символов из {sum(p.parent.parent.name == source for p in paths)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--verify", metavar="SOURCE", help="проверить символы источника по всему банку")
    src.add_argument("--crops", type=Path, help="папка с вырезанными номерами (img/ + labels)")
    src.add_argument("--photos", type=Path, help="папка с фото автомобилей (img/ + labels)")
    parser.add_argument("--labels", default="labels.csv")
    parser.add_argument("--source", help="имя источника: ru, kz, kg, tj ...")
    parser.add_argument("--per-char", type=int, default=400, help="не больше стольких символов на букву")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "glyphs")
    args = parser.parse_args()

    if args.verify:
        verify(args.out, args.verify)
        return
    if not args.source:
        parser.error("нужен --source")
    ocr = PlateOCR()
    items = (crops_from_folder(args.crops, args.labels) if args.crops
             else crops_from_photos(args.photos, args.labels, ocr))
    counts, used, skipped = defaultdict(int), 0, 0
    out = args.out / args.source
    for name, gray, text in items:
        if any(c not in ALPHABET for c in text) or len(text) < 4:
            continue
        if all(counts[c] >= args.per_char for c in text):
            continue
        res = cut(gray, text)
        if res is None:
            skipped += 1
            continue
        prefix, strips = res
        stem = Path(name).stem
        for k, (ch, strip) in enumerate(zip(text, strips)):
            if counts[ch] < args.per_char:
                save(strip, out / ch / f"{stem}_{k}.png")
                counts[ch] += 1
        if args.photos and prefix.shape[1] >= 4:
            save(prefix, out / "_prefix" / f"{stem}.png")
        used += 1
    print(f"{args.source}: номеров использовано {used}, пропущено {skipped}")
    print("символов:", " ".join(f"{c}:{counts[c]}" for c in sorted(counts)))


if __name__ == "__main__":
    main()
