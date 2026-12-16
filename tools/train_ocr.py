"""Обучение нейросети для чтения номера (свёрточная сеть + CTC) и экспорт в ONNX.

Нужен PyTorch (только для обучения): pip install -r requirements-train.txt
Данные: python tools/download_ru_plates.py --split train -n 20000
        python tools/download_ru_plates.py --split val -n 2000

Обучение на настоящих российских номерах + синтетических таджикских
(tools/synth_tj.py), которые генерируются на лету:

    python tools/train_ocr.py --epochs 30 --synthetic 15000

Дообучение с готовых весов (классы символов переносятся по алфавиту):

    python tools/train_ocr.py --init models/plate_ocr.pt --epochs 12 --synthetic 15000

Результат: models/plate_ocr.onnx. Для работы программы PyTorch не нужен,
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
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from plate_ocr import ALPHABET, INPUT_H, INPUT_W, prepare  # noqa: E402
from synth_tj import SyntheticTJ  # noqa: E402

CHAR_TO_ID = {c: i + 1 for i, c in enumerate(ALPHABET)}  # 0 - пустой символ CTC


def load_split(folder):
    rows = list(csv.DictReader(open(folder / "labels.csv", encoding="utf-8")))
    data = []
    for row in rows:
        plate = row["plate"].upper()
        if not plate or any(c not in CHAR_TO_ID for c in plate):
            continue
        img = cv2.imread(str(folder / "img" / row["file"]), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            data.append((img, plate))
    return data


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
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-4, 4), rng.uniform(0.93, 1.05))
    m[0, 1] += rng.uniform(-0.15, 0.15)
    img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    # Размытие, яркость, контраст, шум, инверсия иногда (тёмные номера).
    if rng.random() < 0.4:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    img = img.astype(np.float32) * rng.uniform(0.6, 1.4) + rng.uniform(-40, 40)
    if rng.random() < 0.4:
        img += rng.normal(0, rng.uniform(3, 12), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:  # сжатие JPEG
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(20, 70))])[1], 0)
    return img


class PlateDataset(Dataset):
    """Настоящие номера + n_synthetic синтетических таджикских (новые на каждой эпохе)."""

    def __init__(self, data, train, n_synthetic=0):
        self.data, self.train, self.n_synthetic = data, train, n_synthetic
        self.synth = None

    def __len__(self):
        return len(self.data) + self.n_synthetic

    def __getitem__(self, i):
        if i < len(self.data):
            img, plate = self.data[i]
        else:
            if self.synth is None:  # свой генератор в каждом процессе загрузчика
                self.synth = SyntheticTJ()
            img, plate = self.synth.sample()
        if self.train:
            img = augment(img, np.random.default_rng())
        x = torch.from_numpy(prepare(img))[0]
        y = torch.tensor([CHAR_TO_ID[c] for c in plate], dtype=torch.long)
        return x, y, plate


def collate(batch):
    xs, ys, plates = zip(*batch)
    return torch.stack(xs), torch.cat(ys), torch.tensor([len(y) for y in ys]), plates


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
    model.eval()
    ok = n = 0
    with torch.no_grad():
        for x, _, _, plates in loader:
            for p, t in zip(greedy(model(x)), plates):
                ok += p == t
                n += 1
    return ok / max(n, 1)


def load_with_alphabet(model, path, old_alphabet="0123456789ABEKMHOPCTYX"):
    """Загружает веса, обученные со старым алфавитом: строки выходного слоя
    переносятся по символам, для новых символов остаются случайными."""
    state = torch.load(path)
    head_w, head_b = "features.14.weight", "features.14.bias"
    new_w, new_b = model.state_dict()[head_w].clone(), model.state_dict()[head_b].clone()
    old = ["<blank>"] + list(old_alphabet)
    new = ["<blank>"] + list(ALPHABET)
    if state[head_w].shape[0] != len(old):
        raise ValueError("Число классов в весах не совпадает со старым алфавитом")
    for i, ch in enumerate(old):
        j = new.index(ch)
        new_w[j], new_b[j] = state[head_w][i], state[head_b][i]
    state[head_w], state[head_b] = new_w, new_b
    model.load_state_dict(state)
    print(f"Веса загружены из {path}, новых символов: {len(new) - len(old)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Обучение OCR номеров")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "ru_plates")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--synthetic", type=int, default=15000,
                        help="синтетических таджикских номеров на эпоху")
    parser.add_argument("--init", type=Path, help="начальные веса (.pt)")
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "plate_ocr.onnx")
    args = parser.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    train_data, val_data = load_split(args.data / "train"), load_split(args.data / "val")
    synth_val = [SyntheticTJ(seed=12345).sample() for _ in range(1000)]
    print(f"train: {len(train_data)} + {args.synthetic} синт., val: {len(val_data)} + "
          f"{len(synth_val)} синт.", flush=True)
    train_loader = DataLoader(PlateDataset(train_data, True, args.synthetic), args.batch,
                              shuffle=True, num_workers=args.workers, collate_fn=collate,
                              drop_last=True, persistent_workers=True)
    val_loader = DataLoader(PlateDataset(val_data, False), 256, num_workers=2, collate_fn=collate)
    synth_loader = DataLoader(PlateDataset(synth_val, False), 256, collate_fn=collate)

    model = PlateNet(len(ALPHABET) + 1)
    if args.init:
        load_with_alphabet(model, args.init)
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
        for x, y, lengths, _ in train_loader:
            logp = model(x)[:, :, 0, :].permute(2, 0, 1)  # (T, N, C)
            t_len = torch.full((x.shape[0],), logp.shape[0], dtype=torch.long)
            loss = ctc(logp, y, t_len, lengths)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            total += loss.item()
        acc_ru, acc_tj = evaluate(model, val_loader), evaluate(model, synth_loader)
        acc = (acc_ru + acc_tj) / 2
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), ckpt)
        print(f"эпоха {epoch:2d}  loss {total / len(train_loader):.3f}  "
              f"val RU {acc_ru:.1%}  синт. TJ {acc_tj:.1%}  ({time.time() - start:.0f} с)", flush=True)

    model.load_state_dict(torch.load(ckpt))
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 1, INPUT_H, INPUT_W), str(args.out),
                      input_names=["image"], output_names=["logp"], opset_version=13, dynamo=False)
    print(f"Лучшая средняя точность на val: {best_acc:.1%}. Модель: {args.out}")


if __name__ == "__main__":
    main()
