"""Полносвязный перцептрон для двух классов."""

from pathlib import Path

import numpy as np

from .exceptions import (
    InvalidInputError,
    InvalidLayerSizeError,
    MismatchedDataError,
    StorageError,
)


def sigmoid(values):
    """Вернуть устойчивую сигмоиду массива values."""
    return np.exp(-np.logaddexp(0, -values))


class NeuralNetwork:
    """Перцептрон с одним скрытым слоем и одним выходом."""

    def __init__(self, inputs, hidden, activation="relu", seed=42) -> None:
        """Создать сеть со случайными весами.

        inputs задаёт число признаков, hidden задаёт ширину слоя.
        activation выбирает функцию, seed позволяет повторить опыт.
        """
        if (
            any(type(size) is not int or size < 1 for size in (inputs, hidden))
            or inputs * hidden > 2_000_000
            or hidden > 100000
        ):
            raise InvalidLayerSizeError(
                "Задайте допустимые положительные размеры слоёв."
            )
        self.set_activation(activation)
        self.rng = np.random.default_rng(seed)
        self.first = self.rng.normal(0, np.sqrt(2 / inputs), (inputs, hidden))
        self.second = self.rng.normal(0, np.sqrt(1 / hidden), (hidden, 1))
        self.bias = np.zeros(hidden)
        self.offset = np.zeros(1)
        self.history = []
        self.mean = np.zeros(inputs)
        self.scale = np.ones(inputs)

    def set_activation(self, name) -> None:
        """Выбрать name из relu и sigmoid для скрытого слоя."""
        if name not in ("relu", "sigmoid"):
            raise InvalidInputError("Допустимы relu и sigmoid.")
        self.activation = name

    def forward(self, features):
        """Вернуть скрытый слой и вероятности для нормализованных features."""
        if (
            features.ndim != 2
            or features.shape[1] != self.first.shape[0]
            or not len(features)
            or not np.isfinite(features).all()
        ):
            raise MismatchedDataError(
                f"Ожидается признаков: {self.first.shape[0]}."
            )
        scores = features @ self.first + self.bias
        hidden = (
            np.maximum(0, scores)
            if self.activation == "relu"
            else sigmoid(scores)
        )
        return hidden, sigmoid(hidden @ self.second + self.offset)

    def gradients(self, features, labels):
        """Вернуть четыре градиента средней ошибки по features и labels."""
        hidden, probabilities = self.forward(features)
        if labels.shape != probabilities.shape:
            raise MismatchedDataError("Нужна одна метка на строку.")
        output_delta = (probabilities - labels) / len(features)
        slope = (
            (hidden > 0)
            if self.activation == "relu"
            else hidden * (1 - hidden)
        )
        hidden_delta = (output_delta @ self.second.T) * slope
        return (
            features.T @ hidden_delta,
            hidden_delta.sum(axis=0),
            hidden.T @ output_delta,
            output_delta.sum(axis=0),
        )

    def loss(self, features, labels):
        """Вернуть среднюю двоичную кросс-энтропию для features и labels."""
        hidden, _ = self.forward(features)
        scores = hidden @ self.second + self.offset
        if labels.shape != scores.shape:
            raise MismatchedDataError("Нужна одна метка на строку.")
        return float(np.mean(np.logaddexp(0, scores) - labels * scores))

    def fit(self, dataset, rate, epochs, batch, progress=None):
        """Обучить на dataset с шагом rate за epochs эпох порциями batch.

        Функция progress получает номер эпохи и ошибку. Возвращает историю.
        """
        if not (
            np.isfinite(rate)
            and rate > 0
            and type(epochs) is int
            and type(batch) is int
            and min(epochs, batch) > 0
        ):
            raise InvalidInputError(
                "Шаг, число эпох и размер батча должны быть положительными."
            )
        self.forward(dataset.train)
        if self.history and (
            not np.array_equal(self.mean, dataset.mean)
            or not np.array_equal(self.scale, dataset.scale)
        ):
            raise MismatchedDataError(
                "Для другой выборки создайте новую сеть."
            )
        self.mean, self.scale = dataset.mean.copy(), dataset.scale.copy()
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(dataset.train))
            for start in range(0, len(order), batch):
                end = start + batch
                group = order[start:end]
                with np.errstate(over="raise", invalid="raise"):
                    grads = self.gradients(
                        dataset.train[group], dataset.labels[group]
                    )
                    params = (self.first, self.bias, self.second, self.offset)
                    updated = [
                        param - rate * grad
                        for param, grad in zip(params, grads)
                    ]
                    self.first, self.bias, self.second, self.offset = updated
            error = self.loss(dataset.train, dataset.labels)
            if not np.isfinite(error):
                raise InvalidInputError(
                    "Уменьшите шаг и создайте сеть заново."
                )
            self.history.append(error)
            if progress:
                progress(epoch, error)
        return self.history

    def predict(self, raw):
        """Вернуть вероятности класса 1 для строк raw до стандартизации."""
        try:
            values = np.atleast_2d(np.asarray(raw, dtype=float))
        except (ValueError, TypeError) as error:
            raise MismatchedDataError(
                "Нужны числовые строки одинаковой длины."
            ) from error
        if values.ndim != 2 or values.shape[1] != len(self.mean):
            raise MismatchedDataError(
                f"Ожидается признаков: {len(self.mean)}."
            )
        try:
            with np.errstate(over="raise", invalid="raise"):
                return self.forward((values - self.mean) / self.scale)[1]
        except FloatingPointError as error:
            raise InvalidInputError("Слишком большие значения.") from error

    def save(self, path) -> None:
        """Записать параметры, масштаб и историю в path."""
        try:
            target = Path(path)
            if target.suffix.lower() != ".npz":
                raise InvalidInputError("Для весов укажите файл .npz.")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as stream:
                np.savez(
                    stream,
                    first=self.first,
                    second=self.second,
                    bias=self.bias,
                    offset=self.offset,
                    mean=self.mean,
                    scale=self.scale,
                    history=self.history,
                    activation=self.activation,
                )
        except OSError as error:
            raise StorageError(f"Ошибка записи {path}: {error}") from error

    @classmethod
    def load(cls, path):
        """Вернуть сеть из файла path, проверив форму и значения параметров."""
        from zipfile import BadZipFile

        try:
            with np.load(path, allow_pickle=False) as archive:
                inputs, hidden = archive["first"].shape
                model = cls(inputs, hidden, str(archive["activation"].item()))
                for name in (
                    "first",
                    "second",
                    "bias",
                    "offset",
                    "mean",
                    "scale",
                ):
                    value = archive[name].astype(float)
                    if (
                        value.shape != getattr(model, name).shape
                        or not np.isfinite(value).all()
                    ):
                        raise ValueError(name)
                    setattr(model, name, value)
                history = archive["history"].astype(float)
                if (
                    history.ndim != 1
                    or not np.isfinite(history).all()
                    or (model.scale <= 0).any()
                ):
                    raise ValueError("history or scale")
                model.history = history.tolist()
                return model
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            EOFError,
            BadZipFile,
            InvalidInputError,
        ) as error:
            raise StorageError(
                f"Не удалось прочитать модель {path}."
            ) from error
