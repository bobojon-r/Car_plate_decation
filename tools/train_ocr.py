"""Обучение нейросети для чтения номера (свёрточная сеть + CTC) и экспорт в ONNX.

Нужен PyTorch (только для обучения): pip install -r requirements-train.txt

Данные (настоящие фото, Nomeroff Net, CC BY 4.0):
    python tools/download_plates.py --dataset ru --split train -n 0 --full
    python tools/download_plates.py --dataset ru --split val -n 2000
    python tools/download_plates.py --dataset kz --split train -n 0 --full   (и val)
    python tools/download_plates.py --dataset kg --split train -n 0 --full   (и val)
Банк настоящих символов для таджикских номеров: tools/glyph_bank.py.

Каждая эпоха - выборка из источников с весами (--sources):
    ru, kz, kg    - настоящие номера России, Казахстана, Кыргызстана;
    tj_real       - настоящие таджикские номера из обучающей части (вырезки);
    tj_font       - таджикские номера, нарисованные шрифтом (tools/synth_tj.py);
    tj_glyph      - таджикские номера, собранные из настоящих символов.

    python tools/train_ocr.py --init models/plate_ocr.pt --epochs 20

Результат: models/plate_ocr.onnx (+ .pt). Для работы программы PyTorch не нужен,
модель запускается через cv2.dnn (см. plate_ocr.py).
"""
import argparse
import csv
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from plate_ocr import ALPHABET, INPUT_H, INPUT_W, prepare  # noqa: E402
from synth_tj import GlyphTJ, SyntheticTJ  # noqa: E402

CHAR_TO_ID = {c: i + 1 for i, c in enumerate(ALPHABET)}  # 0 - пустой символ CTC
DATA = ROOT / "data"
# Приоритет - таджикские номера: на них приходится больше половины каждой эпохи.
DEFAULT_SOURCES = "ru=0.22,kg=0.15,kz=0.10,tj_real=0.10,tj_font=0.18,tj_glyph=0.25"
REAL_DIRS = {"ru": DATA / "ru_plates", "kz": DATA / "kz_plates", "kg": DATA / "kg_plates"}
# Вырезки настоящих таджикских номеров (tools/make_tj_crops.py) из обучающих частей наборов фото.
TJ_CROP_DIRS = [DATA / "somon_tj" / "train_crops", DATA / "tj_photos" / "train_crops"]


def load_split(folder):
    """Список (путь к картинке, номер) из папки с img/ и labels.csv."""
    items = []
    if not (folder / "labels.csv").exists():
        return items
    for row in csv.DictReader(open(folder / "labels.csv", encoding="utf-8")):
        plate = row["plate"].upper().replace(" ", "")
        if plate and all(c in CHAR_TO_ID for c in plate):
            items.append((str(folder / "img" / row["file"]), plate))
    return items


def augment(img, rng):
    """Искажения, похожие на реальные: неточная вырезка, наклон, размытие, шум, свет."""
    h, w = img.shape
    # Неточная вырезка: края гуляют в обе стороны (как у рамки каскада Хаара).
    pad = cv2.copyMakeBorder(img, h // 4, h // 4, w // 10, w // 10, cv2.BORDER_REPLICATE)
    t = h // 4 + int(rng.uniform(-0.12, 0.15) * h)
    b = h // 4 + h + int(rng.uniform(-0.12, 0.12) * h)
    l = w // 10 + int(rng.uniform(-0.05, 0.05) * w)
    r = w // 10 + w + int(rng.uniform(-0.05, 0.05) * w)
    img = pad[max(0, t):b, max(0, l):r]
    h, w = img.shape
    # Поворот и наклон.
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-5, 5), rng.uniform(0.93, 1.05))
    m[0, 1] += rng.uniform(-0.2, 0.2)
    img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    # Размытие (в том числе движение), яркость, контраст, шум, сжатие JPEG.
    if rng.random() < 0.4:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.15:
        k = int(rng.integers(3, 9))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        img = cv2.filter2D(img, -1, kernel)
    img = img.astype(np.float32) * rng.uniform(0.6, 1.4) + rng.uniform(-40, 40)
    if rng.random() < 0.4:
        img += rng.normal(0, rng.uniform(3, 12), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(20, 70))])[1], 0)
    return img


class MixedDataset(Dataset):
    """Индекс = (источник, номер элемента). Синтетика генерируется на лету."""

    def __init__(self, real, synthetic, train):
        self.real, self.synthetic, self.train = real, synthetic, train
        self.index = [(name, i) for name, items in real.items() for i in range(len(items))]
        self.index += [(name, i) for name, n in synthetic.items() for i in range(n)]
        self.generators = {}

    def __len__(self):
        return len(self.index)

    def _generator(self, name):
        if name not in self.generators:  # свой генератор в каждом процессе загрузчика
            seed = None if self.train else 12345
            self.generators[name] = SyntheticTJ(seed) if name == "tj_font" else GlyphTJ(seed=seed)
        return self.generators[name]

    def __getitem__(self, k):
        name, i = self.index[k]
        if name in self.real:
            path, plate = self.real[name][i]
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                img, plate = np.full((32, 128), 255, np.uint8), ""
        else:
            img, plate = self._generator(name).sample()
        if self.train:
            img = augment(img, np.random.default_rng())
        x = torch.from_numpy(prepare(img))[0]
        y = torch.tensor([CHAR_TO_ID[c] for c in plate], dtype=torch.long)
        return x, y, plate, name


def collate(batch):
    xs, ys, plates, names = zip(*batch)
    return torch.stack(xs), torch.cat(ys), torch.tensor([len(y) for y in ys]), plates, names


def conv(cin, cout, k=3, p=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=p, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class PlateNet(nn.Module):
    """Вход 1x32x128, выход (классы, 1, 32): вероятности символа для 32 вертикальных полос."""

    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            conv(1, 32), nn.MaxPool2d(2),                     # 16x64
            conv(32, 64), nn.MaxPool2d(2),                    # 8x32
            conv(64, 128), conv(128, 128), nn.MaxPool2d((2, 1)),   # 4x32
            conv(128, 192), conv(192, 192), nn.MaxPool2d((2, 1)),  # 2x32
            conv(192, 256, k=(2, 1), p=0),                    # 1x32
            conv(256, 256, k=(1, 3), p=(0, 1)),               # контекст соседних полос
            conv(256, 256, k=(1, 3), p=(0, 1)),
            nn.Dropout(0.2),
            nn.Conv2d(256, n_classes, 1),
        )

    def forward(self, x):
        return torch.log_softmax(self.features(x), dim=1)


def greedy(logp):
    """logp: (N, C, 1, T) -> список строк."""
    best = logp[:, :, 0, :].argmax(1).cpu().numpy()
    out = []
    for seq in best:
        chars, prev = [], 0
        for k in seq:
            if k != prev and k != 0:
                chars.append(ALPHABET[k - 1])
            prev = k
        out.append("".join(chars))
    return out


def evaluate(model, loader):
    """Точность по каждому источнику."""
    model.eval()
    ok, n = {}, {}
    with torch.no_grad():
        for x, _, _, plates, names in loader:
            for p, t, name in zip(greedy(model(x)), plates, names):
                ok[name] = ok.get(name, 0) + (p == t)
                n[name] = n.get(name, 0) + 1
    return {name: ok[name] / n[name] for name in n}


def load_weights(model, path, old_alphabet="0123456789ABEKMHOPCTYX"):
    """Загружает веса. Если они обучены со старым алфавитом, строки выходного слоя
    переносятся по символам, а для новых символов остаются случайными."""
    state = torch.load(path)
    head_w, head_b = "features.14.weight", "features.14.bias"
    if state[head_w].shape[0] == len(ALPHABET) + 1:
        model.load_state_dict(state)
        print(f"Веса загружены из {path}", flush=True)
        return
    new_w, new_b = model.state_dict()[head_w].clone(), model.state_dict()[head_b].clone()
    old = ["<blank>"] + list(old_alphabet)
    new = ["<blank>"] + list(ALPHABET)
    if state[head_w].shape[0] != len(old):
        raise ValueError("Число классов в весах не совпадает ни с одним алфавитом")
    for i, ch in enumerate(old):
        j = new.index(ch)
        new_w[j], new_b[j] = state[head_w][i], state[head_b][i]
    state[head_w], state[head_b] = new_w, new_b
    model.load_state_dict(state)
    print(f"Веса загружены из {path}, новых символов: {len(new) - len(old)}", flush=True)


def parse_sources(text):
    out = {}
    for part in text.split(","):
        name, weight = part.split("=")
        out[name.strip()] = float(weight)
    return out


def main():
    parser = argparse.ArgumentParser(description="Обучение OCR номеров")
    parser.add_argument("--sources", default=DEFAULT_SOURCES, help="источники и их доли в эпохе")
    parser.add_argument("--epoch-size", type=int, default=60000, help="примеров за эпоху")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--init", type=Path, help="начальные веса (.pt)")
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "plate_ocr.onnx")
    args = parser.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    sources = parse_sources(args.sources)
    real_train = {n: load_split(REAL_DIRS[n] / "train") for n in sources if n in REAL_DIRS}
    if "tj_real" in sources:
        real_train["tj_real"] = [item for d in TJ_CROP_DIRS for item in load_split(d)]
    real_train = {n: items for n, items in real_train.items() if items}
    synth = {n: 1 for n in sources if n.startswith("tj_") and n != "tj_real"}
    for n in sources:
        if n not in real_train and n not in synth:
            print(f"ВНИМАНИЕ: источник {n} пуст и пропущен", flush=True)
    train_set = MixedDataset(real_train, synth, train=True)
    # Вес каждого элемента = доля источника / размер источника.
    sizes = {n: len(v) for n, v in real_train.items()} | synth
    weights = [sources[name] / sizes[name] for name, _ in train_set.index]
    sampler = WeightedRandomSampler(weights, args.epoch_size, replacement=True)
    train_loader = DataLoader(train_set, args.batch, sampler=sampler, num_workers=args.workers,
                              collate_fn=collate, drop_last=True, persistent_workers=True)

    real_val = {n: load_split(REAL_DIRS[n] / "val")[:2000] for n in ("ru", "kz", "kg") if n in real_train}
    real_val = {n: v for n, v in real_val.items() if v}
    val_set = MixedDataset(real_val, {n: 1000 for n in synth}, train=False)
    val_loader = DataLoader(val_set, 256, num_workers=2, collate_fn=collate)
    print("train:", {n: len(v) for n, v in real_train.items()}, "+ синтетика", list(synth),
          "| val:", {n: len(v) for n, v in real_val.items()}, flush=True)

    model = PlateNet(len(ALPHABET) + 1)
    if args.init:
        load_weights(model, args.init)
    print(f"параметров: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(train_loader))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    best_acc, ckpt = -1.0, args.out.with_suffix(".pt")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for x, y, lengths, _, _ in train_loader:
            logp = model(x)[:, :, 0, :].permute(2, 0, 1)  # (T, N, C)
            t_len = torch.full((x.shape[0],), logp.shape[0], dtype=torch.long)
            loss = ctc(logp, y, t_len, lengths)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            total += loss.item()
        accs = evaluate(model, val_loader)
        acc = float(np.mean(list(accs.values())))
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), ckpt)
        report = "  ".join(f"{n} {a:.1%}" for n, a in sorted(accs.items()))
        print(f"эпоха {epoch:2d}  loss {total / len(train_loader):.3f}  val: {report}  "
              f"({time.time() - start:.0f} с)", flush=True)

    model.load_state_dict(torch.load(ckpt))
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 1, INPUT_H, INPUT_W), str(args.out),
                      input_names=["image"], output_names=["logp"], opset_version=13, dynamo=False)
    print(f"Лучшая средняя точность на val: {best_acc:.1%}. Модель: {args.out}")


if __name__ == "__main__":
    main()
