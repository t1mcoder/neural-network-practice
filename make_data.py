"""Создание двух классов фигур и таблицы признаков для трёх заданий."""

import argparse
import csv
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw


def generate(folder, count=240, seed=42):
    """Записать count фигур в folder с числом seed. Вернуть путь CSV."""
    rng = Random(seed)
    folder.mkdir(parents=True, exist_ok=True)
    table = folder / "figures.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["box_area", "white_pixels", "square"])
        for index in range(count):
            label = index % 2
            target = folder / "images" / ("square" if label else "circle")
            target.mkdir(parents=True, exist_ok=True)
            side = rng.randint(36, 110)
            left, top = (rng.randint(2, 126 - side) for _ in range(2))
            box = (left, top, left + side - 1, top + side - 1)
            picture = Image.new("L", (128, 128))
            draw = ImageDraw.Draw(picture)
            shape = draw.rectangle if label else draw.ellipse
            shape(box, fill=255)
            picture.save(target / f"{index:04}.png")
            writer.writerow([side**2, picture.histogram()[255], label])
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=Path("data/input"))
    parser.add_argument("--count", type=int, default=240)
    options = parser.parse_args()
    if options.count < 2:
        parser.error("Нужно не менее двух фигур")
    print(generate(options.path, options.count))
