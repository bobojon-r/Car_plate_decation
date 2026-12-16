# Car plate detection

Распознавание российских автомобильных номеров на фотографиях автомобилей.

Как это работает:

1. Каскад Хаара (`haar_cascades/haarcascade_russian_plate_number.xml`) находит номер на фото.
2. Номер вырезается и увеличивается.
3. Изображение переводится в оттенки серого и бинаризуется (порог Оцу).
4. Tesseract OCR читает символы.

## Установка

Нужен установленный в системе **Tesseract OCR** (одного пакета `pytesseract` недостаточно):

- Ubuntu/Debian: `sudo apt install tesseract-ocr`
- macOS: `brew install tesseract`
- Windows: установщик с https://github.com/UB-Mannheim/tesseract/wiki

Затем зависимости Python:

```bash
pip install -r requirements.txt
```

## Запуск

```bash
python main.py                 # по умолчанию Cars/1.jpg
python main.py Cars/3.jpg      # своё фото
python main.py Cars/2.jpg --no-show --scale 200
```

Параметры:

- `image`: путь к фото (по умолчанию `Cars/1.jpg`);
- `--cascade`: путь к другому XML-файлу каскада;
- `--neighbors`: строгость детектора (по умолчанию 15). Если номер не находится, уменьшите; если находится лишнее, увеличьте;
- `--scale`: увеличение номера в процентах (по умолчанию 150);
- `--no-show`: не открывать окна с изображениями, только вывести текст.
