"""Обход папки, потоки чтения и ограниченная очередь заданий пула."""

import logging
from collections import deque
from functools import partial
from multiprocessing import get_context
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

import numpy as np

from part2_prepare.app.scanner import read_image, scan
from .augment import augment


def sequential(folder, suffixes, size, seed):
    """По folder, suffixes, size и seed вернуть набор без распараллеливания."""
    groups = [
        augment(index, read_image(path, size), seed)
        for index, path in enumerate(scan(folder, suffixes))
    ]
    if not groups:
        raise ValueError("Нет изображений.")
    return np.concatenate(groups)


def parallel(folder, suffixes, size, seed, threads, workers):
    """Вернуть тот же набор из folder для suffixes, size и seed.

    threads задаёт число читателей, workers задаёт размер пула.
    """
    if threads < 1 or workers < 1:
        raise ValueError("Нужен хотя бы один читатель и один процесс.")
    paths = Queue(maxsize=threads * 2)
    frames = Queue(maxsize=threads * 2)
    stop = Event()
    lock = Lock()
    count = 0

    def send(channel, item):
        """Отправить item в channel. Вернуть False при остановке."""
        while not stop.is_set():
            try:
                channel.put(item, timeout=0.1)
                return True
            except Full:
                continue
        return False

    def produce() -> None:
        """Выдать пути всем читателям, затем сигналы конца."""
        try:
            for index, path in enumerate(scan(folder, suffixes)):
                if not send(paths, (index, path)):
                    break
            logging.info("Обход каталога завершён")
        except (OSError, RuntimeError, ValueError, MemoryError) as error:
            send(frames, error)
        finally:
            for _ in range(threads):
                send(paths, None)

    def consume() -> None:
        """Читать файлы, сообщать об ошибках и завершении."""
        nonlocal count
        local = 0
        try:
            while not stop.is_set():
                try:
                    task = paths.get(timeout=0.1)
                except Empty:
                    continue
                if task is None:
                    return
                index, path = task
                frame = read_image(path, size)
                if not send(frames, (index, frame)):
                    return
                with lock:
                    count += 1
                local += 1
        except (OSError, RuntimeError, ValueError, MemoryError) as error:
            send(frames, error)
        finally:
            logging.info("Прочитано файлов: %d", local)
            send(frames, None)

    pool = get_context("spawn").Pool(workers)
    team = [Thread(target=produce, name="Поиск")]
    team.extend(
        Thread(target=consume, name=f"Чтение-{number + 1}")
        for number in range(threads)
    )
    jobs = deque()
    results = {}

    def store_result(value, key):
        """Сохранить тройку кадров value под номером файла key."""
        results[key] = value

    success = False
    try:
        for thread in team:
            thread.start()
        remaining = threads
        while remaining:
            item = frames.get()
            if item is None:
                remaining -= 1
            elif isinstance(item, Exception):
                raise item
            else:
                index, frame = item
                jobs.append(
                    pool.apply_async(
                        augment,
                        (index, frame, seed),
                        callback=partial(store_result, key=index),
                    )
                )
                if len(jobs) >= 2 * workers:
                    jobs.popleft().get(timeout=120)
        for job in jobs:
            job.get(timeout=120)
        if not count or len(results) != count:
            raise ValueError("Набор пуст или получены не все результаты.")
        success = True
    finally:
        stop.set()
        for thread in team:
            if thread.ident is not None:
                thread.join()
        if success:
            pool.close()
        else:
            pool.terminate()
        pool.join()
    logging.info("Готово: %d файлов. Потоки и пул завершены", count)
    return np.concatenate([results[index] for index in range(count)])
