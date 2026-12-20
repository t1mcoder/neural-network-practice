"""Запуск сравнения из корня проекта."""

from multiprocessing import freeze_support

from .app.performance import main

if __name__ == "__main__":
    freeze_support()
    main()
