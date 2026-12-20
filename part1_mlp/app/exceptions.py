"""Исключения с сообщениями для пользователя консоли."""


class PracticeError(Exception):
    """Ошибка программы. Принимает описание причины."""


class InvalidInputError(PracticeError):
    """Неверный ввод. Принимает подсказку по исправлению."""


class InvalidLayerSizeError(InvalidInputError):
    """Недопустимый размер слоя. Принимает описание ограничения."""


class MismatchedDataError(PracticeError):
    """Ошибка структуры данных. Принимает описание ожидаемого формата."""


class StorageError(PracticeError):
    """Ошибка чтения или записи. Принимает описание проблемы с файлом."""
