"""Генератор синтетических таджикских номеров для обучения сети.

Открытых размеченных фото таджикских номеров с читаемыми символами почти нет,
а сеть должна знать буквы, которых нет на российских номерах (D, F, Q, S, Z ...).
Поэтому номера рисуются: белый номер с рамкой, флаг Таджикистана и «TJ» слева,
затем DDDD LL DD (или DDD LL DD) узким гротеском, похожим на номерной шрифт.
Реализм добавляют аугментации при обучении (tools/train_ocr.py).

Второй генератор, GlyphTJ, собирает номер из настоящих символов, вырезанных
с фото (tools/glyph_bank.py), и настоящего флага с «TJ» с таджикских номеров.

Нужен Pillow (requirements-train.txt). Просмотр образцов:
    python tools/synth_tj.py --preview synth.png
    python tools/synth_tj.py --preview glyphs.png --glyphs
"""
import argparse
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DIGITS = "0123456789"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# Реальные коды регионов (Википедия + объявления Somon.tj) чаще, остальные изредка.
REGIONS = ["01", "02", "03", "04", "05", "06", "07", "08", "10", "20", "30"]
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
    "/usr/share/fonts/opentype/urw-base35/NimbusSansNarrow-Regular.otf",
    "/usr/share/fonts/opentype/urw-base35/NimbusSansNarrow-Bold.otf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
]


@lru_cache(maxsize=256)
def _font(path, size):
    return ImageFont.truetype(path, size=size)


def available_fonts():
    fonts = [f for f in FONT_CANDIDATES if Path(f).exists()]
    if not fonts:
        raise FileNotFoundError("Не найден ни один узкий шрифт из FONT_CANDIDATES")
    return fonts


def random_plate_text(rng):
    digits = 4 if rng.random() < 0.85 else 3
    region = rng.choice(REGIONS) if rng.random() < 0.8 else f"{rng.randint(1, 99):02d}"
    # Часто «красивые» номера: повторы букв и цифр.
    if rng.random() < 0.3:
        letter = rng.choice(LETTERS)
        letters = letter * 2
    else:
        letters = "".join(rng.choice(LETTERS) for _ in range(2))
    if rng.random() < 0.3:
        d = rng.choice(DIGITS)
        number = "".join(rng.choice([d, "0"]) for _ in range(digits))
    else:
        number = "".join(rng.choice(DIGITS) for _ in range(digits))
    return number + letters + region


def _draw_text(text, font_path, height, rng):
    """Строка текста, сжатая по ширине как номерной шрифт. Возвращает L-изображение (0 - чернила)."""
    font = _font(font_path, int(height * 1.3))
    gap = int(height * rng.uniform(0.0, 0.06))
    glyphs = []
    for ch in text:
        box = font.getbbox(ch)
        img = Image.new("L", (box[2] - box[0] + 4, box[3] - box[1] + 4), 255)
        ImageDraw.Draw(img).text((2 - box[0], 2 - box[1]), ch, font=font, fill=0)
        squeeze = rng.uniform(0.55, 0.8)
        glyphs.append(img.resize((max(1, int(img.width * squeeze * height / img.height * 1.0)), height)))
    width = sum(g.width for g in glyphs) + gap * (len(glyphs) - 1)
    line = Image.new("L", (width, height), 255)
    x = 0
    for g in glyphs:
        line.paste(g, (x, 0))
        x += g.width + gap
    return line


def render_plate(text, rng, fonts):
    """Рисует номер, возвращает изображение в оттенках серого (numpy uint8)."""
    W, H = 520, 112
    bg = int(rng.uniform(200, 255))
    plate = Image.new("RGB", (W, H), (bg, bg, bg))
    d = ImageDraw.Draw(plate)
    border = rng.randint(2, 6)
    d.rounded_rectangle([1, 1, W - 2, H - 2], radius=10, outline=(20, 20, 20), width=border)

    # Флаг: красная, белая, зелёная полосы, под ним «TJ».
    fx, fy, fw, fh = 14, 14, rng.randint(46, 58), rng.randint(28, 36)
    stripe = fh // 3
    d.rectangle([fx, fy, fx + fw, fy + stripe], fill=(200, 30, 40))
    d.rectangle([fx, fy + stripe, fx + fw, fy + 2 * stripe], fill=(250, 250, 250))
    d.rectangle([fx, fy + 2 * stripe, fx + fw, fy + fh], fill=(20, 140, 60))
    d.rectangle([fx, fy, fx + fw, fy + fh], outline=(120, 120, 120))
    tj_font = _font(rng.choice(fonts), rng.randint(26, 34))
    d.text((fx + 6, fy + fh + 6), "TJ", font=tj_font, fill=(20, 20, 20))
    left = fx + fw + rng.randint(8, 16)

    font = rng.choice(fonts)
    text_h = int(H * rng.uniform(0.66, 0.8))
    line = _draw_text(text, font, text_h, rng)
    max_w = W - left - 14
    # Символы на номере заполняют почти всю ширину справа от флага.
    line = line.resize((int(max_w * rng.uniform(0.85, 1.0)), text_h))
    x = left + max(0, (max_w - line.width) // 2 + rng.randint(-6, 6))
    y = (H - text_h) // 2 + rng.randint(-4, 4)
    ink = rng.randint(0, 50)
    plate.paste(Image.new("RGB", line.size, (ink, ink, ink)), (x, y), Image.eval(line, lambda v: 255 - v))

    gray = np.asarray(plate.convert("L"))
    # Фон вокруг номера (кузов): номер не всегда вырезан точно.
    pad_v, pad_h = rng.randint(0, 25), rng.randint(0, 40)
    body = rng.randint(0, 255)
    canvas = np.full((H + 2 * pad_v, W + 2 * pad_h), body, np.uint8)
    canvas[pad_v:pad_v + H, pad_h:pad_h + W] = gray
    return canvas


class SyntheticTJ:
    """Бесконечный источник (изображение, текст) для обучения."""

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.fonts = available_fonts()

    def sample(self):
        text = random_plate_text(self.rng)
        return render_plate(text, self.rng, self.fonts), text


GLYPH_DIR = Path(__file__).resolve().parent.parent / "data" / "glyphs"


class GlyphTJ:
    """Таджикские номера из настоящих символов (банк data/glyphs/<источник>/<символ>/)."""

    def __init__(self, glyph_dir=GLYPH_DIR, seed=None, tj_share=0.5):
        import cv2
        self.cv2 = cv2
        self.rng = random.Random(seed)
        self.tj_share = tj_share  # как часто брать символ с таджикских фото, если он есть
        self.bank = {}            # источник -> символ -> [изображения]
        self.prefixes = []
        for source in sorted(p for p in Path(glyph_dir).iterdir() if p.is_dir()):
            for char_dir in source.iterdir():
                imgs = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in sorted(char_dir.glob("*.png"))]
                imgs = [i for i in imgs if i is not None]
                if char_dir.name == "_prefix":
                    self.prefixes += imgs
                elif imgs:
                    self.bank.setdefault(source.name, {})[char_dir.name] = imgs
        if not self.bank:
            raise FileNotFoundError(f"Пустой банк символов: {glyph_dir}")
        self.chars = {c for b in self.bank.values() for c in b}
        self.fonts = available_fonts()

    def _glyph(self, ch):
        rng = self.rng
        if "tj" in self.bank and ch in self.bank["tj"] and rng.random() < self.tj_share:
            return rng.choice(self.bank["tj"][ch])
        sources = [b for b in self.bank.values() if ch in b]
        return rng.choice(rng.choice(sources)[ch])

    def _normalize(self, img, bg, ink, height):
        """Растягивает контраст символа к общим для номера цветам фона и чернил."""
        cv2 = self.cv2
        img = cv2.resize(img, (max(2, int(img.shape[1] * height / img.shape[0])), height))
        lo, hi = np.percentile(img, 3), np.percentile(img, 97)
        x = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)
        return (ink + x * (bg - ink)).astype(np.uint8)

    def sample(self):
        rng, cv2 = self.rng, self.cv2
        text = random_plate_text(rng)
        while any(c not in self.chars for c in text):
            text = random_plate_text(rng)
        H = 96
        bg, ink = rng.randint(170, 250), rng.randint(0, 70)
        parts = []
        if self.prefixes and rng.random() < 0.85:
            parts.append(self._normalize(rng.choice(self.prefixes), bg, ink, H))
        else:  # флаг нарисованный
            flag = np.full((H, int(H * 0.7)), bg, np.uint8)
            fh = int(H * 0.3)
            flag[int(H * 0.15):int(H * 0.15) + fh // 3, 8:-8] = int(bg * 0.45)
            flag[int(H * 0.15) + 2 * fh // 3:int(H * 0.15) + fh, 8:-8] = int(bg * 0.55)
            cv2.putText(flag, "TJ", (8, int(H * 0.8)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, ink, 2)
            parts.append(flag)
        for ch in text:
            g = self._normalize(self._glyph(ch), bg, ink, int(H * rng.uniform(0.92, 1.0)))
            pad_top = (H - g.shape[0]) // 2
            g = cv2.copyMakeBorder(g, pad_top, H - g.shape[0] - pad_top, 0, 0, cv2.BORDER_CONSTANT, value=bg)
            gap = np.full((H, rng.randint(0, 6)), bg, np.uint8)
            parts += [g, gap]
        plate = np.hstack(parts + [np.full((H, rng.randint(4, 14)), bg, np.uint8)])
        border = rng.randint(2, 5)
        plate = cv2.copyMakeBorder(plate, 8, 8, 6, 2, cv2.BORDER_CONSTANT, value=bg)
        plate = cv2.copyMakeBorder(plate, border, border, border, border, cv2.BORDER_CONSTANT, value=ink + 20)
        # Фон вокруг номера.
        pv, ph = rng.randint(0, 20), rng.randint(0, 35)
        plate = cv2.copyMakeBorder(plate, pv, pv, ph, ph, cv2.BORDER_CONSTANT, value=rng.randint(0, 255))
        return plate, text


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", type=Path, default=Path("synth_tj_preview.png"))
    parser.add_argument("-n", type=int, default=12)
    parser.add_argument("--glyphs", action="store_true", help="номера из настоящих символов")
    args = parser.parse_args()
    import cv2

    gen = GlyphTJ(seed=0) if args.glyphs else SyntheticTJ(seed=0)
    tiles = []
    for _ in range(args.n):
        img, text = gen.sample()
        tile = cv2.resize(img, (420, 100))
        tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        cv2.putText(tile, text, (5, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        tiles.append(tile)
    cv2.imwrite(str(args.preview), np.vstack(tiles))
    print(f"Образцы: {args.preview}")


if __name__ == "__main__":
    main()
