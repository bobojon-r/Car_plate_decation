"""Распознавание автомобильных номеров (Россия, Таджикистан) на фотографии.

Цепочка: каскад Хаара находит номер -> вырезка -> несколько вариантов
подготовки изображения -> Tesseract -> проверка и исправление формата номера.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from recognizer import crop_plate, detect_plates, load_cascade, preprocess_variants, read_plate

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
        text, raw = read_plate(plate, args.country)
        if text:
            print(f"Номер авто #{i}: {text}")
        else:
            print(f"Номер авто #{i}: не распознан (OCR прочитал: {', '.join(r for r in raw if r) or 'ничего'})")

        if not args.no_show:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 2.5))
            ax1.imshow(cv2.cvtColor(plate, cv2.COLOR_BGR2RGB))
            ax2.imshow(preprocess_variants(plate)["otsu"], cmap="gray")
            for ax in (ax1, ax2):
                ax.axis("off")
            fig.suptitle(f"#{i}: {text or '?'}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
