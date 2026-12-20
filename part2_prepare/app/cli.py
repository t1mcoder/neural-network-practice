"""Подготовка наборов данных и диагностика системы."""

import argparse
import csv
import platform
import shutil
import subprocess
from importlib import import_module
from pathlib import Path
from time import perf_counter

from .config import add_logging, add_options, parse
from .logging_config import configure


def doctor() -> None:
    """Без параметров показать версии и сведения о драйвере."""
    print("Python", platform.python_version())
    for module in ("numpy", "PIL", "matplotlib"):
        try:
            print(module, import_module(module).__version__)
        except ImportError as error:
            print(f"Не удалось загрузить {module}: {error}")
    print("Каталог:", Path.cwd())
    driver = shutil.which("nvidia-smi")
    if not driver:
        print("CUDA: nvidia-smi не найдена. Для работы достаточно CPU.")
        return
    try:
        info = subprocess.run(
            [driver],
            capture_output=True,
            timeout=8,
            text=True,
            errors="replace",
            check=True,
        )
        for line in info.stdout.splitlines():
            if "CUDA Version" in line:
                print("Драйвер:", line.strip("| "))
                return
        print("Драйвер ответил, версия CUDA не указана.")
    except (OSError, subprocess.SubprocessError) as error:
        print(f"Проверка CUDA не выполнена: {error}")


def main() -> None:
    """Запустить одну команду по аргументам консоли."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    add_logging(commands.add_parser("doctor"))
    add_options(commands.add_parser("prepare"), "input.npy")
    args = parse(parser)
    configure(args.log_level)
    if args.command == "doctor":
        doctor()
        return
    from .scanner import prepare, save

    try:
        start = perf_counter()
        data, count = prepare(args.path, args.ext, args.size)
        length = save(args.output, data)
        elapsed = perf_counter() - start
        print(f"Файлов: {count}   Форма: {data.shape}   Тип: {data.dtype}")
        print(f"Диапазон: {data.min():.2f} ... {data.max():.2f}")
        print(f"{args.output}   {length} байт   {elapsed:.4f} с")
    except (OSError, ValueError, csv.Error, MemoryError) as error:
        parser.error(str(error) or "Недостаточно памяти.")


if __name__ == "__main__":
    main()
