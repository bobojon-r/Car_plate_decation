"""Распознавание автомобильных номеров (Россия, Таджикистан) на фотографии.

Цепочка: каскад Хаара находит номер -> вырезка -> нейросеть читает номер
с учётом его формата (запасной вариант без модели - Tesseract).
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from recognizer import crop_plate, detect_plates, load_cascade, read_plate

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

    rects = detect_plates(image, cascade, args.neighbors)
    if not rects:
        print("Номер на изображении не найден.")
        return

    for i, rect in enumerate(rects, start=1):
        plate = crop_plate(image, rect)
        text, raw = read_plate(plate, args.country, args.engine)
        details = ", ".join(r for r in raw if r) or "ничего"
        if text:
            print(f"Номер авто #{i}: {text}  [{details}]")
        else:
            print(f"Номер авто #{i}: не распознан  [прочитано: {details}]")

        if not args.no_show:
            plt.figure(figsize=(5, 1.8))
            plt.imshow(cv2.cvtColor(plate, cv2.COLOR_BGR2RGB))
            plt.axis("off")
            plt.title(f"#{i}: {text or 'не распознан'}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
