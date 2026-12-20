"""Проверки очередей, остановки и порядка данных."""

import multiprocessing
from pathlib import Path
import tempfile
import threading
import unittest

import numpy as np

from make_data import generate
from part3_parallel.app.producer_consumer import sequential, parallel


class ParallelTests(unittest.TestCase):
    """Проверить два режима в отдельных временных каталогах."""

    def test_equal(self) -> None:
        """Сравнить порядок, значения и размер."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            generate(root, 17)
            args = (root, {".png"}, 40, 5)
            expected = sequential(*args)
            actual = parallel(*args, 3, 2)
            np.testing.assert_array_equal(expected, actual)
            self.assertEqual(actual.shape, (51, 40, 40))
            self.assertGreaterEqual(actual.min(), 0)
            self.assertLessEqual(actual.max(), 1)
            self.assertFalse(multiprocessing.active_children())

    def test_bad_image(self) -> None:
        """Проверить остановку после повреждённого файла."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            generate(root, 40)
            (root / "bad.png").write_bytes(b"bad")
            with self.assertRaises(OSError):
                parallel(root, {".png"}, 32, 42, 2, 2)
            self.assertFalse(multiprocessing.active_children())
            self.assertFalse(
                any(
                    thread.name.startswith(("Поиск", "Чтение-"))
                    for thread in threading.enumerate()
                )
            )

    def test_missing_folder(self) -> None:
        """Передать ошибку обхода в главный поток."""
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                parallel(Path(folder) / "missing", {".png"}, 32, 42, 2, 1)
            self.assertFalse(multiprocessing.active_children())

    def test_invalid_threads(self) -> None:
        """Исключить ожидание очереди без читателей."""
        with self.assertRaises(ValueError):
            parallel(Path.cwd(), {".png"}, 32, 1, 0, 1)

    def test_single_file(self) -> None:
        """Завершить все потоки, когда их больше, чем файлов."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            generate(root, 1)
            args = (root, {".png"}, 64, 42)
            result = parallel(*args, 4, 1)
            np.testing.assert_array_equal(result, sequential(*args))
            self.assertEqual(len(result), 3)
