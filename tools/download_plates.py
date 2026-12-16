"""Скачивает размеченные номера из открытых наборов Nomeroff Net.

Источник: AUTO.RIA Numberplate OCR datasets (https://nomeroff.net.ua/datasets/),
лицензия CC BY 4.0. Архивы весят гигабайты, поэтому скрипт читает по HTTP Range
только оглавление архива и нужные файлы, параллельно.

Наборы: ru - Россия, kz - Казахстан, kg - Кыргызстан (латиница: в них есть буквы
D, F, Q, R, S, Z ... на настоящих фото, которых нет на российских номерах).

Результат: data/<набор>_plates/<split>/img/* и labels.csv (file, plate).

Примеры:
    python tools/download_plates.py --split test -n 100              # проверка (ru)
    python tools/download_plates.py --split train -n 0               # весь train (ru)
    python tools/download_plates.py --dataset kz --split train -n 0 --full

--full скачивает архив целиком в data/archives/ (с докачкой) и распаковывает
нужное локально: для десятков тысяч файлов это намного быстрее, чем по одному.
"""
import argparse
import csv
import io
import json
import random
import struct
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_URL = "https://nomeroff.net.ua/datasets/"
DATASETS = {
    "ru": "autoriaNumberplateOcrRu-2021-09-01",
    "kz": "autoriaNumberplateOcrKz-2022-11-29",
    "kg": "autoriaNumberplateOcrKg-2022-11-30",
}
ROOT = Path(__file__).resolve().parent.parent


def http_range(url, start, end, retries=3):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except OSError:
            if attempt == retries - 1:
                raise
    return b""


class HttpRangeFile(io.RawIOBase):
    """Файл только для чтения поверх HTTP Range-запросов (чтобы zipfile прочитал оглавление)."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size or not len(buf):
            return 0
        data = http_range(self.url, self.pos, min(self.pos + len(buf), self.size) - 1)
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch_member(url, info):
    """Скачивает и распаковывает один файл архива одним Range-запросом."""
    slack = 30 + len(info.orig_filename.encode()) + 1024
    blob = http_range(url, info.header_offset, info.header_offset + slack + info.compress_size)
    name_len, extra_len = struct.unpack("<HH", blob[26:30])
    data = blob[30 + name_len + extra_len:][:info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"Неподдерживаемое сжатие: {info.compress_type}")
    return data


def download_archive(url, target):
    """Скачивает архив целиком, с докачкой после обрыва."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        size = int(r.headers["Content-Length"])
    while not target.exists() or target.stat().st_size < size:
        done = target.stat().st_size if target.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(target, "ab") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except OSError as e:
            print(f"обрыв ({e}), докачиваю...", flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="ru")
    parser.add_argument("-n", type=int, default=100, help="сколько номеров скачать (0 = все)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, help="по умолчанию data/<набор>_plates")
    parser.add_argument("--full", action="store_true", help="скачать архив целиком и распаковать локально")
    args = parser.parse_args()
    url = BASE_URL + DATASETS[args.dataset] + ".zip"
    args.out = args.out or ROOT / "data" / f"{args.dataset}_plates"

    if args.full:
        local = download_archive(url, ROOT / "data" / "archives" / (DATASETS[args.dataset] + ".zip"))
        archive = zipfile.ZipFile(local)
        args.workers = 1  # zipfile не потокобезопасен на одном файле
        def fetch(info):
            return archive.read(info)
    else:
        archive = zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=1 << 20))
        def fetch(info):
            return fetch_member(url, info)
    names = [i.filename for i in archive.infolist()]
    # Корневая папка в архиве не всегда совпадает с именем архива.
    PREFIX = names[0].split("/")[0] + "/"
    infos = {i.filename: i for i in archive.infolist()}
    img_dir_name = f"{PREFIX}{args.split}/img/"
    pairs = []
    for name in sorted(infos):
        if name.startswith(f"{PREFIX}{args.split}/ann/") and name.endswith(".json"):
            stem = Path(name).stem
            img = next((img_dir_name + stem + ext for ext in (".png", ".jpg", ".jpeg")
                        if img_dir_name + stem + ext in infos), None)
            if img:
                pairs.append((infos[name], infos[img]))
    random.Random(args.seed).shuffle(pairs)
    if args.n:
        pairs = pairs[:args.n]

    out = args.out / args.split
    (out / "img").mkdir(parents=True, exist_ok=True)

    def work(pair):
        ann_info, img_info = pair
        target = out / "img" / Path(img_info.filename).name
        if not target.exists():
            target.write_bytes(fetch(img_info))
        plate = json.loads(fetch(ann_info))["description"]
        return target.name, plate

    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(work, pairs), 1):
            rows.append(row)
            if i % 500 == 0 or i == len(pairs):
                print(f"[{i}/{len(pairs)}]", flush=True)

    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "plate"])
        writer.writerows(rows)
    license_name = next((n for n in infos if n.endswith("license.txt")), None)
    if license_name:
        (args.out / "LICENSE.txt").write_bytes(fetch(infos[license_name]))
    print(f"Готово: {len(rows)} номеров в {out}")


if __name__ == "__main__":
    main()
