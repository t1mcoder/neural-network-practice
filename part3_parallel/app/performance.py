"""Сравнение времени работы на одних и тех же файлах."""

import argparse
import json
from multiprocessing import TimeoutError as PoolTimeout
from time import perf_counter

import numpy as np

from part2_prepare.app.config import add_options, parse
from part2_prepare.app.logging_config import configure
from part2_prepare.app.scanner import extensions, save
from .producer_consumer import parallel, sequential


def benchmark(args):
    """Измерить оба режима по args, записать файлы и вернуть замеры."""
    suffixes = extensions(args.ext)
    if ".csv" in suffixes:
        raise ValueError("Для аугментации нужны изображения.")
    params = (args.path, suffixes, args.size, args.seed)
    start = perf_counter()
    reference = sequential(*params)
    middle = perf_counter()
    result = parallel(*params, args.threads, args.workers)
    end = perf_counter()
    if not np.array_equal(reference, result):
        raise ValueError("Результаты двух режимов различаются.")
    single = middle - start
    combined = end - middle
    report = {
        "input_files": len(reference) // 3,
        "output_shape": list(result.shape),
        "threads": args.threads,
        "processes": args.workers,
        "seed": args.seed,
        "sequential_seconds": round(single, 6),
        "parallel_seconds": round(combined, 6),
        "speedup": round(single / combined, 4),
        "arrays_equal": True,
    }
    save(args.output, result)
    report_path = args.output.with_name("performance_report.json")
    report_path.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    """Прочитать аргументы консоли и вывести замеры."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser, "augmented.npy")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parse(parser)
    if not (
        1 <= args.threads <= 64 and 1 <= args.workers <= 32 and args.seed >= 0
    ):
        parser.error("Потоки 1..64, процессы 1..32, seed от 0.")
    configure(args.log_level)
    try:
        data = benchmark(args)
        print("Последовательно:", data["sequential_seconds"], "с")
        print("Параллельно:    ", data["parallel_seconds"], "с")
        print("Массивы совпали. Форма:", tuple(data["output_shape"]))
        print(args.output.with_name("performance_report.json"))
    except (
        OSError,
        ValueError,
        RuntimeError,
        PoolTimeout,
        MemoryError,
    ) as error:
        parser.error(str(error) or "Проверьте память и время ожидания.")


if __name__ == "__main__":
    main()
