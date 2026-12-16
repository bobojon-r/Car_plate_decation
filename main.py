"""Распознавание автомобильных номеров (Россия, Таджикистан) на фотографии.

Цепочка: кандидаты в номера (каскад Хаара + поиск по контурам, в том числе
наклонённых) -> нейросеть читает каждого кандидата с учётом формата номера и
отбрасывает то, что номером не является. Без модели: каскад + Tesseract.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

import numpy as np

from plate_ocr import DEFAULT_MODEL
from recognizer import crop_plate, detect_plates, find_plates, load_cascade, read_plate

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGE = BASE_DIR / "Cars" / "1.jpg"
DEFAULT_CASCADE = BASE_DIR / "haar_cascades" / "haarcascade_russian_plate_number.xml"


def open_img(img_path):
    image = cv2.imread(str(img_path))
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {img_path}")
    return image


def parse_args():
    parser = argparse.ArgumentParser(description="Распознавание автомобильных номеров")
    parser.add_argument("image", nargs="?", default=DEFAULT_IMAGE, help="путь к фото автомобиля")
    parser.add_argument("--cascade", default=DEFAULT_CASCADE, help="путь к XML-файлу каскада Хаара")
    parser.add_argument("--neighbors", type=int, default=15,
                        help="строгость детектора (minNeighbors): больше = меньше ложных срабатываний")
    parser.add_argument("--country", action="append", choices=["RU", "TJ"],
                        help="искать только номера этой страны (можно указать несколько раз)")
    parser.add_argument("--engine", choices=["auto", "nn", "tesseract"], default="auto",
                        help="чем читать номер: нейросеть (по умолчанию) или Tesseract")
    parser.add_argument("--no-show", action="store_true", help="не показывать окна с изображениями")
    return parser.parse_args()


def main():
    args = parse_args()
    image = open_img(args.image)
    cascade = load_cascade(args.cascade)

    if args.engine != "tesseract" and DEFAULT_MODEL.exists():
        found = find_plates(image, cascade, args.country)
        if not found:
            print("Номер не найден или не распознан уверенно.")
        for i, (text, confidence, _) in enumerate(found, start=1):
            print(f"Номер авто #{i}: {text}  (уверенность {confidence:.0%})")
        if not args.no_show:
            shown = image.copy()
            for text, _, rect in found:
                box = np.int32(cv2.boxPoints(rect))
                cv2.drawContours(shown, [box], 0, (0, 200, 0), 3)
                cv2.putText(shown, text, tuple(box.min(0)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 2)
            plt.imshow(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB))
            plt.axis("off")
            plt.show()
        return

    # Запасной путь без нейросети: каскад Хаара + Tesseract.
    rects = detect_plates(image, cascade, args.neighbors)
    if not rects:
        print("Номер на изображении не найден.")
        return
    for i, rect in enumerate(rects, start=1):
        text, raw = read_plate(crop_plate(image, rect), args.country, "tesseract")
        details = ", ".join(r for r in raw if r) or "ничего"
        print(f"Номер авто #{i}: {text or 'не распознан'}  [прочитано: {details}]")


if __name__ == "__main__":
    main()
