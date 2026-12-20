"""Общие настройки команд."""

import os
from pathlib import Path


def directory():
    """Без параметров вернуть путь к результатам из окружения."""
    return Path(os.getenv("OUTPUT_DIR") or "data/output")


def add_options(parser, filename) -> None:
    """Настроить parser с выходным файлом filename."""
    parser.add_argument(
        "--path",
        type=Path,
        default=os.getenv("DATA_PATH") or "data/input/images",
    )
    parser.add_argument("--output", type=Path, default=directory() / filename)
    parser.add_argument("--ext", nargs="+", default=["png"])
    parser.add_argument(
        "--size",
        type=int,
        default=128,
        help="Длина стороны изображения в пикселях",
    )
    add_logging(parser)


def add_logging(parser) -> None:
    """Добавить в parser настройку сообщений."""
    parser.add_argument(
        "--log-level", type=str.upper, default=os.getenv("LOG_LEVEL") or "INFO"
    )


def parse(parser):
    """Вернуть проверенные параметры parser из командной строки."""
    args = parser.parse_args()
    if args.log_level not in ("DEBUG", "INFO", "WARNING", "ERROR"):
        parser.error("Уровни журнала: DEBUG, INFO, WARNING, ERROR")
    if hasattr(args, "size"):
        if not 1 <= args.size <= 4096:
            parser.error("Размер стороны от 1 до 4096")
        if args.output.suffix.lower() != ".npy":
            parser.error("Укажите выходной файл .npy")
    return args
