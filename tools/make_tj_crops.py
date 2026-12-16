"""Вырезки настоящих номеров с размеченных фото автомобилей (для обучения).

С каждого фото берутся до --per-photo кандидатов (каскад + контуры), которые
текущая сеть прочитала близко к правильному ответу (>= 75 % символов): значит,
кандидат действительно содержит номер. Метка - правильный ответ из разметки.

    python tools/make_tj_crops.py data/somon_tj --labels labels_train.csv
Результат: data/somon_tj/train_crops/img/*.png и labels.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluate import char_accuracy  # noqa: E402
from plate_ocr import PlateOCR  # noqa: E402
from recognizer import contour_candidates, crop_plate, crop_rotated, detect_plates, load_cascade  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--labels", default="labels_train.csv")
    parser.add_argument("--per-photo", type=int, default=6)
    parser.add_argument("--out", type=Path, help="по умолчанию <dataset>/train_crops")
    args = parser.parse_args()
    out = args.out or args.dataset / "train_crops"
    (out / "img").mkdir(parents=True, exist_ok=True)

    ocr = PlateOCR()
    cascade = load_cascade(ROOT / "haar_cascades" / "haarcascade_russian_plate_number.xml")
    rows = []
    for row in csv.DictReader(open(args.dataset / args.labels, encoding="utf-8")):
        image = cv2.imread(str(args.dataset / "img" / row["file"]))
        crops = [crop_plate(image, r) for r in detect_plates(image, cascade, 3)]
        for rect in contour_candidates(image)[:80]:
            crops += [crop_rotated(image, rect, pw, ph) for pw, ph in ((0.08, 0.3), (0.2, 0.6))]
        scored = []
        for crop in crops:
            if crop.size == 0 or min(crop.shape[:2]) < 8:
                continue
            res = ocr.read(crop, ["TJ"])
            acc = char_accuracy(res.text, row["plate"]) if res else 0.0
            if acc >= 0.75:
                scored.append((acc, crop))
        scored.sort(key=lambda s: -s[0])
        for k, (_, crop) in enumerate(scored[:args.per_photo]):
            name = f"{Path(row['file']).stem}_{k}.png"
            cv2.imwrite(str(out / "img" / name), cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
            rows.append((name, row["plate"]))
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("file", "plate"), *rows])
    print(f"Вырезок: {len(rows)} в {out}")


if __name__ == "__main__":
    main()
