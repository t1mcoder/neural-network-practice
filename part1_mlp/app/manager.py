"""Чтение таблицы и разделение выборки без утечки данных."""

import csv
from pathlib import Path

import numpy as np

from .exceptions import InvalidInputError, MismatchedDataError, StorageError


class DatasetManager:
    """Читает CSV и разделяет строки без повторов между выборками."""

    def __init__(self, path, test=0.2, seed=42) -> None:
        """Из файла path отложить долю test, перемешав группы с ключом seed."""
        if not 0 < test < 1:
            raise InvalidInputError("Доля теста должна быть между 0 и 1.")
        try:
            with Path(path).open(encoding="utf-8-sig", newline="") as source:
                reader = csv.reader(source, strict=True)
                header = next(reader, [])
                data = np.asarray(list(reader), dtype=float)
        except OSError as error:
            raise StorageError(
                f"Не удалось открыть {path}: {error}"
            ) from error
        except (ValueError, csv.Error) as error:
            raise MismatchedDataError(
                "Проверьте числа и строки CSV."
            ) from error
        if (
            data.ndim != 2
            or data.shape[1] != len(header)
            or len(header) < 2
            or not all(name.strip() for name in header)
            or len(data) < 2
            or not np.isfinite(data).all()
        ):
            raise MismatchedDataError(
                "Нужны заголовки и хотя бы две строки чисел."
            )
        if not np.isin(data[:, -1], [0, 1]).all():
            raise MismatchedDataError(
                "Метки последней колонки должны быть 0 или 1."
            )
        # Две фигуры, сдвинутые в пределах кадра, могут дать одну строку.
        # Одинаковые входы всегда отправляем в одну часть выборки.
        _, groups, sizes = np.unique(
            data[:, :-1], axis=0, return_inverse=True, return_counts=True
        )
        if len(sizes) < 2:
            raise MismatchedDataError(
                "Нужны хотя бы два разных набора признаков."
            )
        order = np.random.default_rng(seed).permutation(len(sizes))
        totals = sizes[order].cumsum()[:-1]
        boundary = int(np.argmin(abs(totals - test * len(data)))) + 1
        mask = np.isin(groups.ravel(), order[:boundary])
        check, train = data[mask], data[~mask]
        self.raw_train = train[:, :-1]
        self.names = header[:-1]
        try:
            with np.errstate(over="raise", invalid="raise"):
                self.mean = self.raw_train.mean(axis=0)
                self.scale = self.raw_train.std(axis=0)
        except FloatingPointError as error:
            raise MismatchedDataError(
                "Значения слишком велики для расчёта среднего и разброса."
            ) from error
        self.scale[self.scale == 0] = 1
        self.train = (self.raw_train - self.mean) / self.scale
        self.labels = train[:, -1:]
        self.raw_test = check[:, :-1]
        self.answers = check[:, -1:]
