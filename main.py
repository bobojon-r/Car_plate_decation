"""Распознавание российских автомобильных номеров на фотографии.

Цепочка: каскад Хаара находит номер -> вырезка -> увеличение ->
оттенки серого -> бинаризация -> Tesseract.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pytesseract

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGE = BASE_DIR / "Cars" / "1.jpg"
DEFAULT_CASCADE = BASE_DIR / "haar_cascades" / "haarcascade_russian_plate_number.xml"

# На российских номерах только 12 букв, совпадающих по виду с латиницей.
PLATE_CHARS = "ABEKMHOPCTYX0123456789"
# --psm 7: изображение содержит одну строку текста.
TESSERACT_CONFIG = f"--psm 7 --oem 3 -c tessedit_char_whitelist={PLATE_CHARS}"


def open_img(img_path):
    image = cv2.imread(str(img_path))
    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {img_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_cascade(cascade_path):
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        raise FileNotFoundError(f"Не удалось загрузить каскад: {cascade_path}")
    return cascade


def carplate_extract(image, carplate_haar_cascade, min_neighbors=15):
    """Возвращает список вырезанных номеров (может быть пустым)."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    carplate_rects = carplate_haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=min_neighbors)

    plates = []
    for x, y, w, h in carplate_rects:
        # Отступы в процентах от рамки, чтобы срезать край номера и флаг,
        # не обрезая символы на маленьких номерах.
        top, bottom = int(h * 0.15), int(h * 0.08)
        left, right = int(w * 0.05), int(w * 0.08)
        plate = image[y + top:y + h - bottom, x + left:x + w - right]
        if plate.size:
            plates.append(plate)
    return plates


def enlarge_img(image, scale_percent):
    width = int(image.shape[1] * scale_percent / 100)
    height = int(image.shape[0] * scale_percent / 100)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC)


def preprocess(plate_rgb):
    """Серый цвет + лёгкое размытие + порог Оцу: так Tesseract читает надёжнее."""
    gray = cv2.cvtColor(plate_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def recognize(plate_binary):
    text = pytesseract.image_to_string(plate_binary, config=TESSERACT_CONFIG)
    return "".join(ch for ch in text if ch in PLATE_CHARS)


def parse_args():
    parser = argparse.ArgumentParser(description="Распознавание автомобильных номеров")
    parser.add_argument("image", nargs="?", default=DEFAULT_IMAGE, help="путь к фото автомобиля")
    parser.add_argument("--cascade", default=DEFAULT_CASCADE, help="путь к XML-файлу каскада Хаара")
    parser.add_argument("--neighbors", type=int, default=15,
                        help="строгость детектора (minNeighbors): больше = меньше ложных срабатываний")
    parser.add_argument("--scale", type=int, default=150, help="увеличение номера в процентах")
    parser.add_argument("--no-show", action="store_true", help="не показывать окна с изображениями")
    return parser.parse_args()


def main():
    args = parse_args()
    image = open_img(args.image)
    cascade = load_cascade(args.cascade)

    plates = carplate_extract(image, cascade, args.neighbors)
    if not plates:
        print("Номер на изображении не найден.")
        return

    for i, plate in enumerate(plates, start=1):
        plate = enlarge_img(plate, args.scale)
        binary = preprocess(plate)
        print(f"Номер авто #{i}: {recognize(binary) or '(не распознан)'}")

        if not args.no_show:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 2.5))
            ax1.imshow(plate)
            ax2.imshow(binary, cmap="gray")
            for ax in (ax1, ax2):
                ax.axis("off")
            fig.suptitle(f"Номер #{i}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
