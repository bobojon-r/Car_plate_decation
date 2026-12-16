"""Тесты проверки формата и декодера. Запуск: python -m unittest -v"""
import unittest

import numpy as np

from plate_format import is_valid, match_plate, normalize
from plate_ocr import ALPHABET, constrained_decode, greedy_decode


def fake_log_probs(text, frames=32):
    """Выход сети, который «видит» строку text: каждый символ, затем пустой символ."""
    probs = np.full((frames, len(ALPHABET) + 1), 0.01)
    per = frames // len(text)
    for i, ch in enumerate(text):
        probs[i * per:i * per + per - 1, ALPHABET.index(ch) + 1] = 1.0
        probs[i * per + per - 1, 0] = 1.0
    probs[len(text) * per:, 0] = 1.0
    return np.log(probs / probs.sum(1, keepdims=True))


class PlateFormatTest(unittest.TestCase):
    def test_normalize_cyrillic(self):
        self.assertEqual(normalize("а123вс 77"), "A123BC77")

    def test_valid_formats(self):
        self.assertTrue(is_valid("A123BC77"))
        self.assertTrue(is_valid("A123BC777"))
        self.assertTrue(is_valid("1234AB01"))
        self.assertFalse(is_valid("A123BC"))
        self.assertFalse(is_valid("A123BC00"))

    def test_position_corrections(self):
        self.assertEqual(match_plate("A12OBC77").text, "A120BC77")  # O на месте цифры
        self.assertEqual(match_plate("0123BC77", ["RU"]).text, "O123BC77")  # 0 на месте буквы
        self.assertEqual(match_plate("I234AB0I").text, "1234AB01")

    def test_drops_junk(self):
        self.assertEqual(match_plate("FX003YA78").text, "X003YA78")

    def test_country_filter(self):
        self.assertEqual(match_plate("1234AB01", ["RU"]).country, "RU")
        self.assertEqual(match_plate("1234AB01", ["TJ"]).country, "TJ")


class DecoderTest(unittest.TestCase):
    def test_greedy(self):
        self.assertEqual(greedy_decode(fake_log_probs("A100BC77")), "A100BC77")

    def test_constrained_picks_right_length(self):
        letters = "ABEKMHOPCTYX"
        logp = fake_log_probs("A123BC777")
        s8, t8 = constrained_decode(logp, "LDDDLLDD", letters)
        s9, t9 = constrained_decode(logp, "LDDDLLDDD", letters)
        self.assertEqual(t9, "A123BC777")
        self.assertGreater(s9, s8)

    def test_constrained_repeated_chars(self):
        logp = fake_log_probs("A100BB77")
        self.assertEqual(constrained_decode(logp, "LDDDLLDD", "ABEKMHOPCTYX")[1], "A100BB77")


if __name__ == "__main__":
    unittest.main()


class PipelineTest(unittest.TestCase):
    """Вся цепочка на фото из Cars/ (нужна модель models/plate_ocr.onnx)."""

    @classmethod
    def setUpClass(cls):
        from pathlib import Path

        from plate_ocr import DEFAULT_MODEL
        if not DEFAULT_MODEL.exists():
            raise unittest.SkipTest("нет модели")
        import cv2

        from recognizer import find_plates, load_cascade
        root = Path(__file__).resolve().parent.parent
        cascade = load_cascade(root / "haar_cascades" / "haarcascade_russian_plate_number.xml")
        cls.read = staticmethod(lambda name: [t for t, _, _ in find_plates(cv2.imread(str(root / "Cars" / name)), cascade)])

    def test_modern_plates(self):
        self.assertEqual(self.read("1.jpg"), ["X003YA78"])
        self.assertEqual(self.read("4.jpg"), ["T064AH124"])

    def test_soviet_plate_is_rejected(self):
        # Буквы Б и Д не бывают на современных номерах: лучше «не распознан», чем мусор.
        self.assertEqual(self.read("3.jpg"), [])
