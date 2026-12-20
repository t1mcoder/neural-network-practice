"""Поиск, чтение и нормализация данных."""

import csv
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def extensions(items):
    """Вернуть множество расширений из строк items с запятыми или без."""
    suffixes = {
        "." + part.strip().lower().lstrip(".")
        for item in items
        for part in item.split(",")
        if part.strip()
    }
    if not suffixes or (suffixes != {".csv"} and not suffixes <= IMAGES):
        raise ValueError("Выберите только CSV или только форматы изображений.")
    return suffixes


def scan(folder, suffixes):
    """Выдать пути из folder с расширениями suffixes в стабильном порядке."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Нет каталога {folder}")
    for entry in sorted(folder.iterdir()):
        if entry.is_symlink():
            continue
        if entry.is_dir():
            yield from scan(entry, suffixes)
        elif entry.is_file() and entry.suffix.lower() in suffixes:
            logging.debug("Чтение %s", entry)
            yield entry


def read_image(path, size):
    """Вернуть изображение path в полутонах размера size в диапазоне [0,1]."""
    try:
        with Image.open(path) as image:
            gray = ImageOps.exif_transpose(image).convert("L")
            frame = ImageOps.pad(gray, (size, size), color=0)
            return np.asarray(frame, dtype=np.float32) / 255
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise OSError(f"Не удалось прочитать изображение {path}.") from error


def tables(paths):
    """Объединить CSV из paths и вернуть нормированные столбцы."""
    blocks = []
    header = None
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            fields = next(reader, [])
            if not fields or not all(field.strip() for field in fields):
                raise ValueError(f"В таблице нет заголовков: {path}")
            if header is not None and fields != header:
                raise ValueError(f"Не совпадают заголовки: {path}")
            header = fields
            try:
                block = np.array(list(reader), dtype=np.float64)
            except (ValueError, csv.Error) as error:
                raise ValueError(f"Проверьте строки {path}") from error
            if (
                block.ndim != 2
                or block.shape[1] != len(header)
                or not np.isfinite(block).all()
            ):
                raise ValueError(f"Проверьте строки {path}")
            blocks.append(block)
    merged = np.concatenate(blocks)
    try:
        with np.errstate(over="raise", invalid="raise"):
            span = np.ptp(merged, axis=0)
            span[span == 0] = 1
            scaled = (merged - merged.min(axis=0)) / span
    except FloatingPointError as error:
        raise ValueError("Слишком большой разброс чисел в CSV.") from error
    return scaled.astype(np.float32)


def prepare(folder, items, size):
    """По folder, items и size вернуть массив и число файлов."""
    suffixes = extensions(items)
    paths = list(scan(folder, suffixes))
    if not paths:
        raise ValueError("Подходящие файлы не найдены.")
    if suffixes == {".csv"}:
        return tables(paths), len(paths)
    result = np.empty((len(paths), size, size), dtype=np.float32)
    for index, path in enumerate(paths):
        result[index] = read_image(path, size)
    return result, len(paths)


def save(path, array):
    """Сохранить array как NumPy в path и вернуть размер файла в байтах."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    return path.stat().st_size
