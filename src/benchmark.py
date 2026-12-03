"""Спринт 3.3 — воспроизводимое сравнение времени, CPU и памяти."""

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil

from convolution import convolve2d_naive, convolve2d_opencv
from convolution_vectorized import convolve2d_vectorized
from kernels import KERNELS

PROJECT_DIR = Path(__file__).resolve().parent.parent
IMPLEMENTATIONS = {
    "Naive": convolve2d_naive,
    "NumPy": convolve2d_vectorized,
    "OpenCV": convolve2d_opencv,
}
SAMPLE_FIELDS = (
    "width",
    "height",
    "pixels",
    "kernel",
    "implementation",
    "repeat",
    "calls",
    "wall_ms",
    "cpu_ms",
    "cpu_percent",
)
SUMMARY_FIELDS = (
    "width",
    "height",
    "pixels",
    "kernel",
    "implementation",
    "wall_ms_median",
    "wall_ms_min",
    "wall_ms_max",
    "cpu_ms_median",
    "cpu_percent_median",
    "speedup_vs_naive",
    "rss_before_mib",
    "rss_peak_mib",
    "tracemalloc_peak_mib",
)


def parse_size(value: str) -> tuple[int, int]:
    try:
        width, height = map(int, value.lower().split("x"))
        if width < 1 or height < 1:
            raise ValueError
    except ValueError as error:
        raise argparse.ArgumentTypeError("Размер задаётся как 256x256.") from error
    return width, height


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image", type=Path, required=True, help="Исходное 4K-изображение"
    )
    parser.add_argument("--kernel", choices=KERNELS, default="sharpen")
    parser.add_argument(
        "--sizes",
        type=parse_size,
        nargs="+",
        default=[(256, 256), (1024, 1024), (3840, 2160)],
    )
    parser.add_argument("--repeats", type=int, default=3)
    # Внутренние параметры для отдельных процессов измерения.
    parser.add_argument(
        "--worker", choices=("time", "rss", "trace"), help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--implementation", choices=IMPLEMENTATIONS, help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Число повторов должно быть положительным.")
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("Размеры изображений должны различаться.")
    return args


def peak_rss_mib() -> float:
    """Пик резидентной памяти за время жизни текущего процесса."""
    if sys.platform == "win32":
        return getattr(psutil.Process().memory_info(), "peak_wset") / 1024**2
    import resource

    # Linux сообщает ru_maxrss в КиБ, macOS — в байтах.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


def run_worker(args: argparse.Namespace) -> dict:
    """Измерить одну реализацию на одном размере в отдельном процессе ОС."""
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    # Чтение и изменение размера выполняются до запуска таймеров.
    # fromfile/imdecode также поддерживают Unicode в путях Windows.
    encoded = np.fromfile(args.image, dtype=np.uint8)
    original = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if original is None:
        raise ValueError(f"Не удалось прочитать изображение: {args.image}")
    image = cv2.resize(original, args.sizes[0], interpolation=cv2.INTER_AREA)
    del encoded, original
    kernel = KERNELS[args.kernel]
    func = IMPLEMENTATIONS[args.implementation]
    gc.collect()

    if args.worker == "time":
        # Прогрев выполняется до измерения. Буфер результата освобождаем.
        result = func(image, kernel)
        result = None
        samples = []
        for repeat in range(1, args.repeats + 1):
            result = None
            gc.collect()
            start_wall = time.perf_counter_ns()
            start_cpu = time.process_time_ns()
            calls = 0
            while True:
                result = func(image, kernel)
                calls += 1
                wall_ns = time.perf_counter_ns() - start_wall
                # Короткие операции объединяем в серию не короче 200 мс,
                # чтобы снизить влияние дискретности учёта CPU.
                if wall_ns >= 200_000_000:
                    break
                result = None
            cpu_ns = time.process_time_ns() - start_cpu
            samples.append(
                {
                    "repeat": repeat,
                    "calls": calls,
                    "wall_ms": wall_ns / calls / 1_000_000,
                    "cpu_ms": cpu_ns / calls / 1_000_000,
                    "cpu_percent": 100 * cpu_ns / wall_ns,
                }
            )
        payload = {"samples": samples}
    elif args.worker == "rss":
        rss_before = psutil.Process().memory_info().rss / 1024**2
        result = func(image, kernel)
        # Читаем пик до создания эталонного буфера для проверки.
        payload = {"rss_before_mib": rss_before, "rss_peak_mib": peak_rss_mib()}
    else:
        tracemalloc.start()
        try:
            result = func(image, kernel)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        payload = {"tracemalloc_peak_mib": peak_bytes / 1024**2}

    np.testing.assert_array_equal(result, convolve2d_opencv(image, kernel))
    return payload


def measure(
    args: argparse.Namespace, size: tuple[int, int], implementation: str
) -> dict:
    measurements = {}
    # spawn через новый интерпретатор создаёт независимую кучу и счётчики RSS.
    # Отдельные процессы исключают влияние tracemalloc на замеры времени и RSS.
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONIOENCODING="utf-8",
    )
    for mode in ("time", "rss", "trace"):
        print(f"  {implementation}: {mode}", flush=True)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            mode,
            "--implementation",
            implementation,
            "--image",
            str(args.image),
            "--kernel",
            args.kernel,
            "--sizes",
            f"{size[0]}x{size[1]}",
            "--repeats",
            str(args.repeats),
        ]
        process = subprocess.run(
            command, env=env, capture_output=True, encoding="utf-8"
        )
        if process.returncode:
            raise RuntimeError(f"{implementation}, {size}, {mode}:\n{process.stderr}")
        measurements.update(json.loads(process.stdout))
    return measurements


def write_row(writer: csv.DictWriter, row: dict) -> None:
    # Сохраняем числовую точность и используем десятичную запятую для Excel.
    writer.writerow(
        {
            name: str(value).replace(".", ",") if isinstance(value, float) else value
            for name, value in row.items()
        }
    )


def run_benchmark(args: argparse.Namespace) -> None:
    if not args.image.is_file():
        raise FileNotFoundError(f"Изображение не найдено: {args.image}")
    args.image = args.image.resolve()
    output_dir = (
        PROJECT_DIR / "results" / datetime.now().strftime("benchmark_%Y%m%d_%H%M%S_%f")
    )
    output_dir.mkdir(parents=True)
    with args.image.open("rb") as image_file:
        image_hash = hashlib.file_digest(image_file, "sha256").hexdigest()
    metadata = {
        "image": str(args.image),
        "image_sha256": image_hash,
        "python": sys.version,
        "os": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "guest_ram_mib": psutil.virtual_memory().total / 1024**2,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "psutil": psutil.__version__,
        "opencv_threads": 1,
        "opencl": False,
        "kernel": args.kernel,
        "kernel_coefficients": KERNELS[args.kernel].tolist(),
        "sizes": args.sizes,
        "repeats": args.repeats,
        "expected_summary_rows": len(args.sizes) * len(IMPLEMENTATIONS),
        "warmup_calls": 1,
        "minimum_sample_ms": 200,
        "resize": "INTER_AREA, width x height, grayscale uint8",
        "measured_operation": "filter response float32 including padding and allocation",
        "rss_scope": "process lifetime peak including interpreter, imports and input loading",
        "memory_calls": "one call per fresh process, no warmup",
    }
    (output_dir / "environment.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Результаты: {output_dir}", flush=True)
    # CSV сбрасывается после завершённых случаев, сохраняя частичный результат.
    with (
        (output_dir / "performance_samples.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as raw_file,
        (output_dir / "performance_summary.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as summary_file,
    ):
        raw_writer = csv.DictWriter(raw_file, fieldnames=SAMPLE_FIELDS, delimiter=";")
        summary_writer = csv.DictWriter(
            summary_file, fieldnames=SUMMARY_FIELDS, delimiter=";"
        )
        raw_writer.writeheader()
        summary_writer.writeheader()
        for width, height in args.sizes:
            print(f"\nРазмер {width}x{height}, ядро {args.kernel}", flush=True)
            cases = {}
            for implementation in IMPLEMENTATIONS:
                measured = measure(args, (width, height), implementation)
                cases[implementation] = measured
                for sample in measured["samples"]:
                    write_row(
                        raw_writer,
                        {
                            "width": width,
                            "height": height,
                            "pixels": width * height,
                            "kernel": args.kernel,
                            "implementation": implementation,
                            **sample,
                        },
                    )
                raw_file.flush()
            naive_ms = statistics.median(
                s["wall_ms"] for s in cases["Naive"]["samples"]
            )
            for implementation, measured in cases.items():
                samples = measured.pop("samples")
                median_ms = statistics.median(s["wall_ms"] for s in samples)
                row = {
                    "width": width,
                    "height": height,
                    "pixels": width * height,
                    "kernel": args.kernel,
                    "implementation": implementation,
                    "wall_ms_median": median_ms,
                    "wall_ms_min": min(s["wall_ms"] for s in samples),
                    "wall_ms_max": max(s["wall_ms"] for s in samples),
                    "cpu_ms_median": statistics.median(s["cpu_ms"] for s in samples),
                    "cpu_percent_median": statistics.median(
                        s["cpu_percent"] for s in samples
                    ),
                    "speedup_vs_naive": naive_ms / median_ms,
                    **measured,
                }
                write_row(summary_writer, row)
                summary_file.flush()
                print(
                    f"[{implementation}] Медиана: {median_ms:.3f} мс | "
                    f"CPU: {row['cpu_ms_median']:.3f} мс "
                    f"({row['cpu_percent_median']:.1f}%) | "
                    f"Ускорение: {naive_ms / median_ms:.2f}x | "
                    f"Пик RSS: {measured['rss_peak_mib']:.2f} МиБ",
                    flush=True,
                )


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.worker:
        print(json.dumps(run_worker(arguments)))
    else:
        run_benchmark(arguments)
