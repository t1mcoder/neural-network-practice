"""Настройка журнала командной строки."""

import logging


def configure(level) -> None:
    """Задать уровень level и включить имена потоков."""
    logging.basicConfig(level=level, format="%(threadName)s | %(message)s")
