"""Estimate detector counts and measure wall time and worker CPU time."""

import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import argparse
import csv
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from geometry import Geometry, MODERATOR_RADII
from materials import MaterialLibrary
from _detector_extended_transport import simulate_split_history


RESULTS_DIR = Path(__file__).resolve().parent / "results" / "transport"

# Each worker loads its own copy on its first chunk.
worker_geometry = None
worker_library = None


def simulate_chunk(task):
    configuration, seed, factor, first, stop = task
    started = time.process_time()

    global worker_geometry, worker_library
    if worker_library is None:
        worker_geometry = Geometry()
        worker_library = MaterialLibrary()

    configuration_index = list(MODERATOR_RADII).index(configuration)
    rows = []

    for history_id in range(first, stop):
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, configuration_index, history_id])
        )

        try:
            result = simulate_split_history(
                rng,
                worker_geometry,
                worker_library,
                configuration=configuration,
                split_factor=factor,
                split_radius_cm=2.0,
                maximum_events=1_000_000,
            )
            score = float(result["detector"])
            if not math.isfinite(score) or score < 0:
                raise ValueError(f"Invalid detector score: {score}")

            rows.append((
                history_id,
                score,
                int(result["endpoint_lookups"]),
                int(result["transport_steps"]),
                result["split_surface"],
                result["band_scores"]["thermal"],
                result["band_scores"]["middle"],
                result["band_scores"]["fast"],
            ))
        except Exception as error:
            raise RuntimeError(
                f"Configuration {configuration}, history {history_id} failed."
            ) from error

    return rows, time.process_time() - started


def run_configuration(args, configuration):
    stem = (
        f"detector_{configuration}_extended_passage_M{args.split_factor}"
        f"_n{args.n}_seed{args.seed}_W{args.workers}_cpu"
    )
    tasks = [
        (configuration, args.seed, args.split_factor, first, min(first + args.chunk_size, args.n + 1))
        for first in range(1, args.n + 1, args.chunk_size)
    ]

    completed = scoring_histories = endpoint_histories = steps = 0
    mean = squared_deviations = worker_cpu_seconds = 0.0

    wall_start = time.perf_counter()
    parent_cpu_start = time.process_time()
    last_progress = wall_start

    history_file = None
    partial_path = RESULTS_DIR / f"{stem}_histories.partial.csv"
    history_path = RESULTS_DIR / f"{stem}_histories.csv"

    try:
        writer = None
        if args.save_results:
            history_file = partial_path.open("w", newline="", encoding="utf-8")
            writer = csv.writer(history_file)
            writer.writerow([
                "history", "detector_score", "endpoint_lookups", "transport_steps",
                "split_surface", "thermal_score", "middle_score", "fast_score"
            ])

        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
        ) as executor:
            for rows, chunk_cpu_seconds in executor.map(simulate_chunk, tasks):
                worker_cpu_seconds += chunk_cpu_seconds

                for _, score, endpoint_lookups, history_steps, surface, thermal, middle, fast in rows:
                    if not math.isclose(score, thermal + middle + fast,
                                        rel_tol=1e-12, abs_tol=1e-15):
                        raise RuntimeError("Detector band scores disagree.")
                    completed += 1
                    scoring_histories += int(score > 0.0)
                    endpoint_histories += int(endpoint_lookups > 0)
                    steps += history_steps

                    # Update the mean and variance using every history,
                    # including histories with zero detector score.
                    delta = score - mean
                    mean += delta / completed
                    squared_deviations += delta * (score - mean)

                if writer is not None:
                    writer.writerows(rows)

                now = time.perf_counter()
                if now - last_progress >= 5 or completed == args.n:
                    print(
                        f"[{configuration}] {completed}/{args.n} histories; "
                        f"{scoring_histories} scored at the detector",
                        flush=True,
                    )
                    last_progress = now
    finally:
        if history_file is not None:
            history_file.close()

    if completed != args.n:
        raise RuntimeError(f"Completed {completed} histories, expected {args.n}.")

    if args.save_results:
        partial_path.replace(history_path)

    wall_seconds = time.perf_counter() - wall_start
    parent_cpu_seconds = time.process_time() - parent_cpu_start
    measured_cpu_seconds = parent_cpu_seconds + worker_cpu_seconds

    standard_error = None
    relative_standard_error = None
    wall_efficiency = None
    cpu_efficiency = None

    if scoring_histories > 0:
        variance = max(0.0, squared_deviations / (completed - 1))
        standard_error = math.sqrt(variance / completed)
        relative_standard_error = standard_error / mean

        if standard_error > 0.0:
            wall_efficiency = 1.0 / (standard_error**2 * wall_seconds)
            if measured_cpu_seconds > 0.0:
                cpu_efficiency = 1.0 / (standard_error**2 * measured_cpu_seconds)

    goal_met = (
        relative_standard_error is not None
        and relative_standard_error <= 0.15
    )

    results = {
        "configuration": configuration,
        "source_histories": completed,
        "seed": args.seed,
        "workers": args.workers,
        "chunk_size": args.chunk_size,
        "source": "isotropic",
        "split_factor": args.split_factor,
        "detector_scoring_histories": scoring_histories,
        "transport_endpoint_histories": endpoint_histories,
        "total_transport_steps": steps,
        "detector_counts_per_source": mean,
        "standard_error": standard_error,
        "relative_standard_error": relative_standard_error,
        "relative_standard_error_goal_met": goal_met,
        "wall_seconds": wall_seconds,
        "parent_cpu_seconds": parent_cpu_seconds,
        "worker_chunk_cpu_seconds": worker_cpu_seconds,
        "measured_cpu_seconds": measured_cpu_seconds,
        "wall_efficiency": wall_efficiency,
        "measured_cpu_efficiency": cpu_efficiency,
    }

    def display(value, spec):
        return "undetermined" if value is None else format(value, spec)

    lines = [
        f"Detector results | configuration {configuration}",
        f"Source histories: {completed:,}",
        f"Seed: {args.seed}",
        f"Workers: {args.workers}",
        f"Source: isotropic; passage splitting factor {args.split_factor}",
        f"Histories scoring at detector: {scoring_histories:,}",
        f"Histories using endpoint lookup: {endpoint_histories:,}",
        f"Total transport loop steps: {steps:,}",
        "",
        f"Detector counts per source neutron: {mean:.8e}",
        f"Standard error: {display(standard_error, '.8e')}",
        f"Relative standard error: {display(relative_standard_error, '.2%')}",
        f"15% RSE goal met: {goal_met}",
        "",
        f"Wall time: {wall_seconds:.3f} s",
        f"Average wall time per history: {wall_seconds / completed:.8g} s",
        f"Parent CPU time: {parent_cpu_seconds:.3f} CPU-s",
        f"Worker chunk CPU time: {worker_cpu_seconds:.3f} CPU-s",
        f"Total measured CPU time: {measured_cpu_seconds:.3f} CPU-s",
        "Wall efficiency, 1 / (SE^2 * wall seconds): "
        f"{display(wall_efficiency, '.6e')}",
        "CPU efficiency, 1 / (SE^2 * measured CPU seconds): "
        f"{display(cpu_efficiency, '.6e')}",
        "",
        "Wall time includes worker startup and history CSV writing, if enabled.",
        "Worker CPU time includes material initialization inside the first chunk.",
        "Worker CPU time excludes process startup, imports and result transfer.",
    ]
    summary = "\n".join(lines) + "\n"
    print("\n" + summary)

    if args.save_results:
        (RESULTS_DIR / f"{stem}_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        (RESULTS_DIR / f"{stem}_settings.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Results saved in {RESULTS_DIR}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=150_000)
    parser.add_argument("--seed", type=int, default=55)
    parser.add_argument("--split-factor", type=int, choices=(1, 5, 10), default=5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument(
        "--spheres",
        nargs="+",
        choices=("bare", "30"),
        default=("bare", "30"),
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if args.n < 2:
        parser.error("--n must be at least 2.")
    if not 1 <= args.workers <= 6:
        parser.error("--workers must be between 1 and 6.")
    if args.seed < 0 or args.chunk_size < 1:
        parser.error("Use a nonnegative seed and a positive chunk size.")
    if len(set(args.spheres)) != len(args.spheres):
        parser.error("List each configuration only once.")

    if args.save_results:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for configuration in args.spheres:
        run_configuration(args, configuration)


if __name__ == "__main__":
    mp.freeze_support()
    main()