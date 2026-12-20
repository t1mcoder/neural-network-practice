"""Сверка производных и повторного чтения модели."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from part1_mlp.app.models import NeuralNetwork
from part1_mlp.app.exceptions import (
    InvalidLayerSizeError,
    StorageError,
    MismatchedDataError,
    InvalidInputError,
)
from part1_mlp.app.manager import DatasetManager

DATA = Path(__file__).resolve().parents[1] / "data/input/figures.csv"


class NetworkTests(unittest.TestCase):
    """Проверки сети на фиксированных данных без внешних параметров."""

    def test_derivatives(self) -> None:
        """Сравнить каждый градиент с конечной разностью."""
        features = np.array([[0.4, 0.2], [-0.3, 0.5], [1.0, 0.1]])
        labels = np.array([[1.0], [0.0], [1.0]])
        delta = 1e-6
        for name in ("relu", "sigmoid"):
            model = NeuralNetwork(2, 3, name)
            layers = (model.first, model.bias, model.second, model.offset)
            for layer, grad in zip(layers, model.gradients(features, labels)):
                for index in np.ndindex(layer.shape):
                    initial = layer[index]
                    layer[index] = initial + delta
                    above = model.loss(features, labels)
                    layer[index] = initial - delta
                    below = model.loss(features, labels)
                    layer[index] = initial
                    self.assertAlmostEqual(
                        (above - below) / (2 * delta), grad[index], places=7
                    )

    def test_reload(self) -> None:
        """Проверить обучение и точное совпадение прогнозов."""
        data = DatasetManager(DATA)
        model = NeuralNetwork(2, 12)
        history = model.fit(data, 0.1, 80, 16)
        self.assertLess(history[-1], history[0])
        predicted = model.predict(data.raw_test)
        self.assertGreater(((predicted >= 0.5) == data.answers).mean(), 0.95)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "net.npz"
            model.save(target)
            loaded = NeuralNetwork.load(target)
            np.testing.assert_array_equal(
                predicted, loaded.predict(data.raw_test)
            )
            self.assertEqual(loaded.history, history)

    def test_errors(self) -> None:
        """Проверить ошибки файла, ввода и размерности."""
        with self.assertRaises(StorageError):
            DatasetManager(DATA / "missing")
        with self.assertRaises(InvalidLayerSizeError):
            NeuralNetwork(-1, 4)
        with self.assertRaises(MismatchedDataError):
            NeuralNetwork(2, 3).predict([1])
        with self.assertRaises(InvalidInputError):
            NeuralNetwork(2, 3).fit(DatasetManager(DATA), -1, 2, 4)

    def test_constant(self) -> None:
        """Проверить константу и статистики обучающей части."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.csv"
            path.write_text(
                "constant,value,mark\n3,2,0\n3,5,1\n3,9,0\n", encoding="utf-8"
            )
            data = DatasetManager(path)
            self.assertEqual(data.scale[0], 1)
            self.assertAlmostEqual(
                data.mean[1], (16 - data.raw_test[0, 1]) / 2
            )
            path.write_text("col,mark\n1,0\n2,3\n", encoding="utf-8")
            with self.assertRaises(MismatchedDataError):
                DatasetManager(path)

    def test_bad_weights(self) -> None:
        """Проверить отказ при чтении повреждённого архива."""
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "bad.npz"
            target.write_bytes(b"Not a model")
            with self.assertRaises(StorageError):
                NeuralNetwork.load(target)
            np.savez(target, first=np.zeros((2, 3)), activation="relu")
            with self.assertRaises(StorageError):
                NeuralNetwork.load(target)

    def test_no_overlap(self) -> None:
        """Ни одна пара признаков из теста не встречается при обучении."""
        data = DatasetManager(DATA)
        training = set(map(tuple, data.raw_train))
        examples = set(map(tuple, data.raw_test))
        self.assertTrue(training.isdisjoint(examples))
        self.assertEqual(len(data.raw_test), 48)
        self.assertEqual(set(data.answers.flatten()), {0, 1})
        self.assertEqual(len(data.train) + len(data.raw_test), 240)

    def test_single_group(self) -> None:
        """У одинаковых входов нельзя выделить независимый тест."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "same.csv"
            path.write_text("width,label\n4,1\n4,1\n", encoding="utf-8")
            with self.assertRaises(MismatchedDataError):
                DatasetManager(path)

    def test_menu_recovery(self) -> None:
        """Сохранить текущую сеть при ошибке и проверить явный сброс."""
        from unittest.mock import patch
        from part1_mlp.app.main import action

        model = NeuralNetwork(3, 5)
        with patch("builtins.input", side_effect=[str(DATA), "0.2"]):
            with self.assertRaises(MismatchedDataError):
                action("2", model, None)
        with patch("builtins.print"):
            self.assertEqual(action("8", model, None), (None, None))

    def test_prediction_input(self) -> None:
        """Проверить неполный пример и нечисловое значение."""
        model = NeuralNetwork(2, 4)
        for values in ([[1, 2], [3]], ["zero", 1], [float("nan"), 1]):
            with self.assertRaises(MismatchedDataError):
                model.predict(values)

    def test_second_activation(self) -> None:
        """Обучить сеть с сигмоидой при неполном последнем батче."""
        model = NeuralNetwork(2, 12)
        model.set_activation("sigmoid")
        data = DatasetManager(DATA)
        history = model.fit(data, 0.1, 15, 17)
        self.assertLess(history[-1], history[0])
        self.assertEqual(len(history), 15)
