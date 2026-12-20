# Основы нейронных сетей

Практическая работа на Python 3.12. Все команды выполняются из корня проекта.

```console
python -m venv .venv
```

Активация в Windows PowerShell: `.\.venv\Scripts\Activate.ps1`. В Linux и macOS: `source .venv/bin/activate`.

```console
python -m pip install -r requirements.txt
python -m part1_mlp.app.main
```

[Порядок работы с меню](part1_mlp/README.md)

В data/input лежат 240 изображений 128 × 128 пикселей и CSV. Их можно воспроизвести командой `python make_data.py`. Для другого объёма используйте отдельную пустую папку, например `python make_data.py --count 500 --path data/extra`. Генератор не удаляет старые файлы.

У круга метка 0, у квадрата 1. В таблице записаны площадь ограничивающего квадрата и число белых пикселей. Строка с индексом 0 соответствует 0000.png. Разные картинки иногда дают одинаковую пару чисел. Все строки с такой парой попадают в одну выборку. Это исключает совпадения между обучением и тестом.

[Команды prepare и doctor](part2_prepare/README.md)

[Сравнение двух режимов аугментации](part3_parallel/README.md)

## Проверка

```console
python -m unittest discover -s tests -v
```

Тесты проверяют градиенты по конечным разностям, сохранение модели, масштабирование, обработку ошибок, равенство массивов и остановку при повреждённом файле. Для дополнительной проверки стиля можно установить flake8 и выполнить `python -m flake8 part1_mlp part2_prepare part3_parallel tests make_data.py`.

Все результаты создаются локально. Каталог data/output исключён из Git. Видеокарта не нужна.
