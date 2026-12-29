"""Запустить решатель для всех инстансов и сохранить отчёт."""
from __future__ import annotations

# ИМПОРТЫ

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import psutil

from checker import load_instance, validate_solution
from solver_core.worker import CPU_LIMIT_EXIT, CPU_SAMPLE, atomic, objective


# СБОРКА НАТИВНОГО PRICING

def build_pricing():
    """Собрать C++ pricing, если библиотеки ещё нет."""
    native_dir = Path(__file__).resolve().parent / "native"
    native_dir.mkdir(exist_ok=True)
    library = native_dir / ("pricing.dll" if os.name == "nt" else "pricing.so")
    if library.exists():
        return

    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if compiler is None:
        raise RuntimeError("Для сборки pricing нужен g++ или clang++")

    flags = ["-std=c++17", "-O2", "-shared"]
    flags.append("-static" if os.name == "nt" else "-fPIC")
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        target = Path(tmp) / library.name
        subprocess.run(
            [compiler, *flags, str(native_dir / "pricing.cpp"), "-o", str(target)],
            check=True,
        )
        subprocess.run(
            [sys.executable, "-c",
             "import ctypes,sys; ctypes.CDLL(sys.argv[1]).price_shift", str(target)],
            check=True,
        )
        target.replace(library)


# УЧЁТ CPU-ВРЕМЕНИ ДОЧЕРНЕГО ПРОЦЕССА

def cpu_used(proc):
    """Вернуть накопленное процессорное время дочернего процесса."""
    times = proc.cpu_times()
    return times.user + times.system


def finish_cpu(child):
    """Дождаться завершения процесса и получить его итоговое CPU-время."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        child.wait()
        stamps = [wintypes.FILETIME() for _ in range(4)]
        ok = ctypes.windll.kernel32.GetProcessTimes(wintypes.HANDLE(int(child._handle)),
                                                   *(ctypes.byref(t) for t in stamps))
        if not ok:
            raise ctypes.WinError()
        return sum((s.dwHighDateTime << 32) + s.dwLowDateTime for s in stamps[2:]) / 1e7
    _, status, usage = os.wait4(child.pid, 0)
    child.returncode = os.waitstatus_to_exitcode(status)
    return usage.ru_utime + usage.ru_stime


def alive(child, proc):
    """Проверить, что дочерний процесс ещё выполняется."""
    if os.name == "nt":
        return child.poll() is None
    return proc.status() != psutil.STATUS_ZOMBIE


# ЗАПУСК ОДНОГО ИНСТАНСА

def dispatch(path, out, case, seconds, method, start, writer, stream):
    """Запустить worker, следить за бюджетом и проверить сохранённый checkpoint."""
    wall = time.perf_counter()
    case.mkdir(parents=True, exist_ok=True)
    instance = load_instance(path)
    name = instance.instance_id
    dest = out / "solutions" / (name + "_sol.json")
    empty = dict(instance_id=name, trips=[], oversize=[])
    initial = objective(validate_solution(instance, empty))
    checkpoint = case / "checkpoint.json"
    cpu_sample = case / CPU_SAMPLE
    cpu_sample.unlink(missing_ok=True)
    atomic(checkpoint, dict(schedule=empty, upper=initial, lower=0, events=[], info={}))
    atomic(dest, empty)
    launch_cpu = time.process_time() - start
    reserve = min(1.0, max(.15, seconds * .04))
    env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS"):
        env[key] = "1"

    # Запускаем worker как модуль, чтобы работали относительные импорты solver_core
    command = [sys.executable, "-B", "-m", "solver_core.worker", str(path),
               str(case), str(seconds - launch_cpu - 2 * reserve), method,
               str(seconds - launch_cpu - reserve)]
    rss = 0
    stopped = "finished"
    with (case / "stderr.log").open("w", encoding="utf-8") as log:
        child = subprocess.Popen(command, env=env, stderr=log,
            cwd=Path(__file__).resolve().parent)
        proc = psutil.Process(child.pid)
        try:
            while alive(child, proc):
                try:
                    used = cpu_used(proc) + time.process_time() - start
                    mem = proc.memory_info()
                    rss = max(rss, getattr(mem, "peak_wset", mem.rss))
                except psutil.NoSuchProcess:
                    break
                if used >= seconds - reserve:
                    stopped = "CPU watchdog"
                    child.kill() if os.name == "nt" else os.kill(child.pid, 9)
                    break
                time.sleep(.025)
        except KeyboardInterrupt:
            stopped = "keyboard interrupt"
            child.kill() if os.name == "nt" else os.kill(child.pid, 9)
        finally:
            external_cpu = finish_cpu(child)
    reported_cpu = json.loads(cpu_sample.read_bytes()) if cpu_sample.exists() else None
    child_cpu = external_cpu if reported_cpu is None else max(external_cpu, reported_cpu)
    if stopped == "finished":
        if child.returncode == CPU_LIMIT_EXIT:
            stopped = "CPU watchdog"
        elif child.returncode:
            stopped = "worker error, last checkpoint"
    record = json.loads(checkpoint.read_bytes())
    atomic(dest, record["schedule"])
    checked = validate_solution(instance, json.loads(dest.read_bytes()))
    ub, lb = record["upper"], record["lower"]
    if not checked["valid"] or objective(checked) != ub or not 0 <= lb <= ub:
        raise ValueError(f"{name}: checkpoint failed final verification")
    gap = (ub - lb) / max(1000, abs(ub))
    info = dict(instance=name, budget=seconds, method=method, seed=0, stop=stopped,
                valid=True, upper=ub, lower=lb, gap=gap, child_cpu=child_cpu,
                external_child_cpu=external_cpu, reported_child_cpu=reported_cpu,
                peak_worker_bytes=rss, first_ub_cpu=launch_cpu, events=record["events"],
                phases=record["info"], wall=time.perf_counter()-wall)
    atomic(case / "metrics.json", info)
    
    # Учитываем время записи строки отчёта
    pos = stream.tell()
    row = [name, f"{ub / 1000:.3f}", f"{lb / 1000:.3f}", f"{gap:.12g}"]
    writer.writerow([*row, "000000000.000000"])
    stream.flush()
    elapsed = time.process_time()-start+child_cpu
    stream.seek(pos)
    writer.writerow([*row, f"{elapsed:016.6f}"])
    stream.flush()
    print(
        f"{name} UB={ub / 1000:.3f} LB={lb / 1000:.3f} "
        f"CPU={elapsed:.3f} {stopped}",
        flush=True,
    )
    if elapsed > seconds:
        raise RuntimeError(f"{name}: measured CPU over budget ({elapsed})")
    if stopped == "keyboard interrupt":
        raise KeyboardInterrupt


# ПАРАЛЛЕЛЬНЫЙ ЗАПУСК НЕЗАВИСИМЫХ ИНСТАНСОВ

def run_parallel(paths, out, details, seconds, method, jobs):
    """Решить инстансы отдельными процессами и собирать общий report.csv."""
    # Каждый процесс отдельно считает своё CPU-время
    def run_case(path):
        """Запустить отдельный процесс для одного инстанса.

        Вернуть строку отчёта после завершения дочернего процесса.
        """
        case_out = out / "runs" / path.stem
        command = [sys.executable, "-B", str(Path(__file__).resolve()),
            str(path.parent), str(case_out),
                   "--seconds", str(seconds), "--instance", path.stem, "--details",
                       str(details)]
        command += ["--portfolio"] if method == "cp_sat_portfolio" else ["--method",
            method]
        subprocess.run(command, check=True)
        with (case_out / "report.csv").open(encoding="utf-8", newline="") as source:
            row, = csv.DictReader(source)
        name = path.stem + "_sol.json"
        shutil.copyfile(case_out / "solutions" / name, out / "solutions" / name)
        return row

    fields = ["instance", "ub", "lb", "gap", "time_seconds"]
    rows = {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(run_case, path) for path in sorted(paths,
            key=lambda p: -p.stat().st_size)]
        for task in as_completed(futures):
            result = task.result()
            rows[result["instance"]] = result
            with (out / "report.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows[name] for name in sorted(rows))


# ТОЧКА ВХОДА И АРГУМЕНТЫ КОМАНДНОЙ СТРОКИ

def main():
    """Разобрать параметры запуска и передать инстансы выбранному решателю."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instances_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--instance", action="append")
    parser.add_argument("--details", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--method", choices=("branch_price_pool", "cp_sat"),
                        default="branch_price_pool")
    parser.add_argument("--portfolio", action="store_true",
        help="use two CP-SAT workers")
    args = parser.parse_args()
    if args.portfolio:
        args.method = "cp_sat_portfolio"
    if not 1 <= args.seconds <= 600:
        parser.error("budget must be between 1 and 600 CPU seconds")
    if args.jobs < 1:
        parser.error("jobs must be positive")
    paths = sorted(args.instances_dir.glob("*.json"))
    if args.instance:
        paths = [p for p in paths if p.stem in args.instance]
        if {p.stem for p in paths} != set(args.instance):
            parser.error("unknown requested instance")
    if not paths:
        parser.error("no instances found")
    if args.method != "cp_sat" and not args.portfolio:
        build_pricing()
    out = args.out_dir.resolve()
    (out / "solutions").mkdir(parents=True, exist_ok=True)
    if args.jobs > 1:
        run_parallel([path.resolve() for path in paths], out,
            (args.details or out / "details").resolve(),
                     args.seconds, args.method, args.jobs)
        return
    with tempfile.TemporaryDirectory() as tmp, (out / "report.csv").open("w+",
        encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["instance", "ub", "lb", "gap", "time_seconds"])
        stream.flush()
        for i, path in enumerate(paths):
            start = time.process_time() if i else 0.
            case = (args.details or Path(tmp)) / path.stem
            dispatch(path.resolve(), out, case, args.seconds, args.method, start,
                writer, stream)


if __name__ == "__main__":
    main()
