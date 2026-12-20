"""Консольное меню для обучения и проверки перцептрона."""

from pathlib import Path

import numpy as np

from .exceptions import (
    InvalidInputError,
    MismatchedDataError,
    PracticeError,
    StorageError,
)
from .manager import DatasetManager
from .models import NeuralNetwork

MENU = """
1 Создать сеть   2 Загрузить CSV   3 Обучить   4 Прогноз
5 Сохранить      6 Открыть веса    7 График    8 Сброс   0 Выход"""


def ask(prompt, convert=str):
    """Показать prompt и вернуть непустое значение после convert."""
    value = input(prompt + ": ").strip()
    if not value:
        raise InvalidInputError("Пустой ввод. Повторите выбор.")
    try:
        return convert(value)
    except ValueError as error:
        raise InvalidInputError("Проверьте формат числа.") from error


def check_pair(model, data) -> None:
    """Проверить совместимость model и data."""
    if model and data and len(data.names) != len(model.mean):
        raise MismatchedDataError(
            f"Входов у сети: {len(model.mean)}, признаков: {len(data.names)}."
            " Для сброса выберите 8."
        )


def forecast(model, data) -> None:
    """Вывести прогноз model по строкам или тесту data."""
    request = ask("Числа через пробел, строки через ; или test")
    if request.lower() == "test":
        if not data:
            raise InvalidInputError("Сначала загрузите CSV.")
        predictions = model.predict(data.raw_test)
        correct = (predictions >= 0.5) == data.answers
        for label in (0, 1):
            rows = np.flatnonzero(data.answers.ravel() == label)
            if rows.size:
                index = rows[0]
                print(
                    f"{data.raw_test[index].tolist()}  "
                    f"P(1) = {predictions[index, 0]:.4f}  метка = {label}"
                )
        unique = np.unique(data.raw_test, axis=0)
        print(f"Разных наборов признаков в тесте: {len(unique)}")
        print(
            f"Верно: {correct.sum()} из {len(correct)} ({correct.mean():.1%})"
        )
        return
    try:
        values = [
            [float(item) for item in row.split()] for row in request.split(";")
        ]
        for probability in model.predict(values).ravel():
            print(
                f"P(1) = {probability:.4f}  класс = {int(probability >= 0.5)}"
            )
    except ValueError as error:
        raise InvalidInputError("Проверьте числа и длину строк.") from error


def plot(model) -> None:
    """Сохранить график истории model по указанному пути."""
    import matplotlib.pyplot as plt

    if not model.history:
        raise InvalidInputError("Сначала обучите сеть.")
    target = ask("Путь к графику PNG", Path)
    if target.suffix.lower() != ".png":
        raise InvalidInputError("Для графика укажите файл .png.")
    figure, axis = plt.subplots(figsize=(7.4, 2.7), layout="constrained")
    epochs = np.arange(1, len(model.history) + 1)
    axis.plot(epochs, model.history, color="#116B73", linewidth=2.5)
    axis.fill_between(epochs, model.history, color="#E2F3F0")
    axis.set(xlabel="Эпоха", ylabel="Средняя ошибка", ylim=(0, None))
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.3)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(target, dpi=200, format="png")
        print(f"График сохранён: {target}")
    except OSError as error:
        raise StorageError(f"Ошибка записи графика: {error}") from error
    finally:
        plt.close(figure)


def action(choice, model, data):
    """Выполнить команду choice и вернуть текущие model и data."""
    if choice == "8":
        print("Сеть и таблица сброшены. Файлы на диске не изменены.")
        return None, None
    if choice == "1":
        model = NeuralNetwork(
            ask("Входов", int),
            ask("Скрытых нейронов", int),
            ask("Функция (relu / sigmoid)").lower(),
        )
        check_pair(model, data)
        print(
            f"Сеть: {len(model.mean)} x {len(model.bias)} x 1"
            f", {model.activation}"
        )
    elif choice == "2":
        data = DatasetManager(ask("Путь CSV"), ask("Доля теста", float))
        check_pair(model, data)
        print(f"Обучение: {len(data.train)}   Тест: {len(data.answers)}")
        print("Признаки:", ", ".join(data.names))
    elif choice == "6":
        model = NeuralNetwork.load(ask("Путь NPZ"))
        check_pair(model, data)
        print(f"Веса загружены. Эпох: {len(model.history)}")
    elif choice not in ("3", "4", "5", "7"):
        raise InvalidInputError("Нет такого пункта.")
    elif model is None:
        raise InvalidInputError("Создайте сеть или откройте веса.")
    elif choice == "3":
        if not data:
            raise InvalidInputError("Загрузите CSV.")
        rate, epochs, batch = (
            ask("Шаг", float),
            ask("Эпох", int),
            ask("Размер батча", int),
        )

        def progress(epoch, error) -> None:
            """Показать номер epoch и ошибку error."""
            if (
                epoch == 1
                or epoch == epochs
                or epoch % max(1, epochs // 5) == 0
            ):
                print(f"Эпоха {epoch:3} из {epochs}   ошибка {error:.6f}")

        model.fit(data, rate, epochs, batch, progress)
    elif choice == "4":
        forecast(model, data)
    elif choice == "5":
        model.save(ask("Путь NPZ"))
        print("Сохранены веса, параметры стандартизации и история.")
    else:
        plot(model)
    return model, data


def main() -> None:
    """Запустить меню без аргументов."""
    model = data = None
    while True:
        try:
            print(MENU)
            choice = ask("Выбор")
            if choice == "0":
                return
            try:
                model, data = action(choice, model, data)
            except (FloatingPointError, OverflowError) as error:
                raise InvalidInputError(
                    "Слишком большие числа. Проверьте параметры."
                ) from error
        except PracticeError as error:
            print("Ошибка:", error)
        except (KeyboardInterrupt, EOFError):
            print("Работа завершена.")
            return


if __name__ == "__main__":
    main()
