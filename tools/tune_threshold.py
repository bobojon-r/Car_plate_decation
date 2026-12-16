"""Подбор порога уверенности (MIN_CONFIDENCE в recognizer.py) по данным.

Берёт фото с известными номерами (позитивы) и фото, где номер прочитать нельзя
(негативы: размытые номера, другие страны), прогоняет всех кандидатов через сеть
и показывает, сколько верных ответов и ложных срабатываний даёт каждый порог.
Тестовые фото сюда не передавайте: иначе оценка на них станет нечестной.

    python tools/tune_threshold.py --positive data/somon_tj:labels_train.csv \\
        --negative data/central_asia/tj/img
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from recognizer import find_plates, load_cascade  # noqa: E402

CASCADE = ROOT / "haar_cascades" / "haarcascade_russian_plate_number.xml"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--positive", action="append", default=[],
                        help="папка:файл_разметки с фото и известными номерами")
    parser.add_argument("--negative", action="append", default=[],
                        help="папка с фото без читаемых номеров")
    parser.add_argument("--thresholds", default="0.5,0.6,0.7,0.8,0.85,0.9,0.95")
    args = parser.parse_args()
    cascade = load_cascade(CASCADE)
    thresholds = [float(t) for t in args.thresholds.split(",")]

    positives, negatives = [], []
    for spec in args.positive:
        folder, labels = spec.split(":")
        for row in csv.DictReader(open(Path(folder) / labels, encoding="utf-8")):
            positives.append((row["plate"], cv2.imread(str(Path(folder) / "img" / row["file"]))))
    for folder in args.negative:
        for f in sorted(Path(folder).glob("*")):
            image = cv2.imread(str(f))
            if image is not None:
                negatives.append(image)

    print(f"позитивов: {len(positives)}, негативов: {len(negatives)}")
    print("порог   верно   неверно   «не распознан»   ложных на негативах")
    for th in thresholds:
        ok = wrong = none = 0
        for plate, image in positives:
            found = find_plates(image, cascade, min_confidence=th)
            if not found:
                none += 1
            elif found[0][0] == plate:
                ok += 1
            else:
                wrong += 1
        false = sum(len(find_plates(image, cascade, min_confidence=th)) for image in negatives)
        n = max(len(positives), 1)
        print(f"{th:5.2f}  {ok / n:6.1%}  {wrong / n:8.1%}  {none / n:15.1%}  {false:10d}", flush=True)


if __name__ == "__main__":
    main()
