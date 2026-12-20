"""Проверка поиска файлов и нормализации."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import io
import contextlib

import numpy as np
from PIL import Image

from part2_prepare.app.cli import doctor
from part2_prepare.app.scanner import prepare, save


class PrepareTests(unittest.TestCase):
    """Проверки на временных файлах без внешних параметров."""

    def test_images(self) -> None:
        """Проверить подкаталоги, регистр и размер."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "sub").mkdir()
            Image.new("L", (4, 4), 255).save(root / "sub" / "one.PNG")
            Image.new("L", (2, 1), 0).save(root / "two.jpg")
            array, total = prepare(root, ["png,.JPG"], 8)
            self.assertEqual(total, 2)
            self.assertEqual(array.shape, (2, 8, 8))
            self.assertEqual(array.mean(), 0.5)
            path = root / "result.npy"
            save(path, array)
            np.testing.assert_array_equal(np.load(path), array)

    def test_tables(self) -> None:
        """Проверить масштаб двух CSV и постоянную колонку."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for index in range(2):
                (root / f"{index}.csv").write_text(f"num,fixed\n{index},3\n")
            array, count = prepare(root, ["csv"], 4)
            self.assertEqual(count, 2)
            np.testing.assert_array_equal(array, [[0, 0], [1, 0]])
            with self.assertRaises(ValueError):
                prepare(root, ["csv", "png"], 4)
            with self.assertRaises(ValueError):
                prepare(root, ["jpg"], 4)

    def test_driver(self) -> None:
        """Проверить разбор ответа драйвера с подменой вызова."""
        with (
            patch("shutil.which", return_value="nvidia-smi"),
            patch("subprocess.run") as call,
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            call.return_value.stdout = "CUDA Version: 12.0"
            doctor()
            self.assertIn("CUDA Version: 12.0", out.getvalue())

    def test_settings(self) -> None:
        """Убедиться, что аргумент имеет приоритет над окружением."""
        import os
        from part2_prepare.app.cli import main

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("L", (5, 5), 255).save(root / "sample.png")
            env = {
                "DATA_PATH": folder,
                "OUTPUT_DIR": str(root / "out"),
                "LOG_LEVEL": "WARNING",
            }
            with (
                patch.dict(os.environ, env),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with patch("sys.argv", ["run", "prepare"]):
                    main()
                self.assertTrue((root / "out/input.npy").exists())
                result = root / "new.npy"
                with patch(
                    "sys.argv",
                    ["run", "prepare", "--output", str(result), "--size", "8"],
                ):
                    main()
                self.assertEqual(np.load(result).shape, (1, 8, 8))

    def test_bad_tables(self) -> None:
        """Проверить пустые заголовки, пропуски и слишком большие числа."""
        cases = [
            "first,\n3,2\n",
            "column\n1\n-1e308\n1e308\n",
            "one,two\n1,2\n3\n",
            "one,two\n3,nan\n",
        ]
        with tempfile.TemporaryDirectory() as folder:
            for content in cases:
                with self.subTest(table=content):
                    path = Path(folder) / "sample.csv"
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        prepare(path.parent, ["csv"], 64)
