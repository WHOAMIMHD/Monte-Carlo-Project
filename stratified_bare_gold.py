import os

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

import argparse
import csv
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from geometry import Geometry
from materials import MaterialLibrary
from source import sample_source
from splitting_transport import simulate_split_history


PROJECT_DIR = Path(__file__).resolve().parent
SCORE_NAMES = (
    "gold_capture",
    "gold_track_length",
    "gold_flight_probability",
)

WORKER_GEOMETRY = None
WORKER_LIBRARY = None
WORKER_SETTINGS = None


def angular_window(source_x, source_y, radius_cm):
    """Return the azimuthal half-width and original probability."""

    distance = math.hypot(source_x, source_y)

    if not 0 < radius_cm < distance:
        raise ValueError("Aim radius must be positive and below source distance.")

    half_width = math.asin(radius_cm / distance)
    probability = half_width / math.pi
    center = math.atan2(-source_y, -source_x)

    return center, half_width, probability


def source_in_stratum(rng, geometry, stratum, radius_cm):
    """Sample source energy normally and azimuth uniformly within A or B."""

    positions, energies, _directions = sample_source(
        rng,
        n_neutrons=1,
        source_position=(geometry.source_x, geometry.source_y, 0.0),
        maximum_energy_mev=20.0,
    )

    center, half_width, _probability = angular_window(
        geometry.source_x,
        geometry.source_y,
        radius_cm,
    )

    if stratum == "A":
        offset = rng.uniform(-half_width, half_width)
    elif stratum == "B":
        # The complement of (-half_width, half_width) has total
        # angular width 2*pi - 2*half_width.
        offset = rng.uniform(half_width, 2.0 * math.pi - half_width)
    else:
        raise ValueError("Stratum must be A or B.")

    azimuth = center + offset
    mu_z = rng.uniform(-1.0, 1.0)
    transverse = math.sqrt(max(0.0, 1.0 - mu_z * mu_z))

    direction = np.array(
        [
            transverse * math.cos(azimuth),
            transverse * math.sin(azimuth),
            mu_z,
        ],
        dtype=float,
    )

    return positions[0], float(energies[0]), direction


def initialize_worker(settings):
    global WORKER_GEOMETRY, WORKER_LIBRARY, WORKER_SETTINGS

    WORKER_SETTINGS = settings
    WORKER_GEOMETRY = Geometry()
    WORKER_LIBRARY = MaterialLibrary()


def simulate_chunk(task):
    stratum, first, stop = task
    settings = WORKER_SETTINGS
    rows = []

    for history_id in range(first, stop):
        # The stratum index makes A and B random streams independent.
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [
                    settings["seed"],
                    0 if stratum == "A" else 1,
                    history_id,
                ]
            )
        )

        source_state = source_in_stratum(
            rng,
            WORKER_GEOMETRY,
            stratum,
            settings["aim_radius_cm"],
        )

        try:
            result = simulate_split_history(
                rng,
                WORKER_GEOMETRY,
                WORKER_LIBRARY,
                configuration="bare",
                split_factor=settings["split_factor"],
                split_radius_cm=settings["split_radius_cm"],
                maximum_events=settings["maximum_events"],
                source_state=source_state,
            )
        except Exception as error:
            raise RuntimeError(
                f"Stratum {stratum}, history {history_id} failed."
            ) from error

        rows.append(
            (
                stratum,
                history_id,
                *[float(result[name]) for name in SCORE_NAMES],
                int(result["entered_gold"]),
                int(result["split_events"]),
                int(result["transport_steps"]),
                int(result["endpoint_lookups"]),
            )
        )

    return rows


class RunningScores:
    def __init__(self):
        self.n = 0
        self.mean = np.zeros(len(SCORE_NAMES), dtype=float)
        self.m2 = np.zeros(len(SCORE_NAMES), dtype=float)
        self.nonzero = np.zeros(len(SCORE_NAMES), dtype=int)
        self.gold_paths = 0
        self.split_histories = 0
        self.steps = 0
        self.endpoint_histories = 0

    def add(self, row):
        values = np.asarray(row[2:5], dtype=float)

        if not np.all(np.isfinite(values)):
            raise ValueError("A score is not finite.")

        self.n += 1
        delta = values - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (values - self.mean)
        self.nonzero += values != 0

        self.gold_paths += row[5]
        self.split_histories += int(row[6] > 0)
        self.steps += row[7]
        self.endpoint_histories += int(row[8] > 0)

    def variance_of_mean(self):
        if self.n < 2:
            raise ValueError("At least two histories are required.")

        return np.maximum(self.m2, 0.0) / ((self.n - 1) * self.n)


def main():
    parser = argparse.ArgumentParser(
        description="Stratified source-direction estimate for bare gold."
    )
    parser.add_argument("--n-a", type=int, default=10_000)
    parser.add_argument("--n-b", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--aim-radius", type=float, default=0.05)
    parser.add_argument("--split-factor", type=int, default=1)
    parser.add_argument("--split-radius", type=float, default=2.0)
    parser.add_argument("--maximum-events", type=int, default=1_000_000)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if args.n_a < 2 or args.n_b < 2:
        parser.error("Both history counts must be at least 2.")
    if not 1 <= args.workers <= 6:
        parser.error("--workers must be between 1 and 6.")
    if args.chunk_size < 1 or args.split_factor < 1:
        parser.error("Chunk size and split factor must be positive.")
    if args.seed < 0:
        parser.error("Seed must be nonnegative.")

    geometry = Geometry()
    _center, _half_width, p_a = angular_window(
        geometry.source_x,
        geometry.source_y,
        args.aim_radius,
    )
    p_b = 1.0 - p_a

    settings = {
        "seed": args.seed,
        "aim_radius_cm": args.aim_radius,
        "split_factor": args.split_factor,
        "split_radius_cm": args.split_radius,
        "maximum_events": args.maximum_events,
    }

    tasks = []

    for stratum, count in (("A", args.n_a), ("B", args.n_b)):
        tasks.extend(
            (stratum, first, min(first + args.chunk_size, count + 1))
            for first in range(1, count + 1, args.chunk_size)
        )

    tallies = {"A": RunningScores(), "B": RunningScores()}

    results_dir = PROJECT_DIR / "results" / "transport"
    stem = (
        f"stratified_bare_A{args.aim_radius:g}"
        f"_NA{args.n_a}_NB{args.n_b}"
        f"_M{args.split_factor}_seed{args.seed}"
    )

    output_file = None
    writer = None

    if args.save_results:
        results_dir.mkdir(parents=True, exist_ok=True)
        output_file = (results_dir / f"{stem}_histories.csv").open(
            "w", newline="", encoding="utf-8"
        )
        writer = csv.writer(output_file)
        writer.writerow(
            [
                "stratum",
                "history",
                *SCORE_NAMES,
                "entered_gold",
                "split_events",
                "transport_steps",
                "endpoint_lookups",
            ]
        )

    started = time.perf_counter()

    try:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=initialize_worker,
            initargs=(settings,),
        ) as executor:
            for batch in executor.map(simulate_chunk, tasks):
                for row in batch:
                    tallies[row[0]].add(row)
                    if writer is not None:
                        writer.writerow(row)

        if tallies["A"].n != args.n_a or tallies["B"].n != args.n_b:
            raise RuntimeError("The simulation did not finish all histories.")

    finally:
        if output_file is not None:
            output_file.close()

    elapsed = time.perf_counter() - started

    a, b = tallies["A"], tallies["B"]
    combined_mean = p_a * a.mean + p_b * b.mean
    combined_variance = (
        p_a**2 * a.variance_of_mean()
        + p_b**2 * b.variance_of_mean()
    )
    combined_se = np.sqrt(combined_variance)

    lines = [
        "Stratified bare-gold source sampling",
        f"Seed: {args.seed}",
        f"Workers: {args.workers}",
        f"A histories: {a.n}",
        f"B histories: {b.n}",
        f"A aim-cylinder radius: {args.aim_radius:g} cm",
        f"Original isotropic probability of A: {p_a:.10g}",
        f"Original isotropic probability of B: {p_b:.10g}",
        f"Splitting factor: {args.split_factor}",
        "One split maximum; descendants grouped by original history",
        f"A histories with gold paths: {a.gold_paths}",
        f"B histories with gold paths: {b.gold_paths}",
        f"A histories split: {a.split_histories}",
        f"B histories split: {b.split_histories}",
        f"A endpoint histories: {a.endpoint_histories}",
        f"B endpoint histories: {b.endpoint_histories}",
        f"Total transport loop steps: {a.steps + b.steps}",
        f"Wall time: {elapsed:.3f} s",
        "",
    ]

    for index, name in enumerate(SCORE_NAMES):
        mean = combined_mean[index]
        se = combined_se[index]
        rse = se / mean if mean > 0 else math.nan

        a_part = p_a * a.mean[index]
        b_part = p_b * b.mean[index]

        lines.extend(
            [
                name,
                f"  Weighted A contribution: {a_part:.8e}",
                f"  Weighted B contribution: {b_part:.8e}",
                f"  Combined mean per isotropic source: {mean:.8e}",
                f"  Estimated standard error: {se:.8e}",
                f"  Relative standard error: {100*rse:.3f}%",
                f"  A nonzero histories: {a.nonzero[index]}",
                f"  B nonzero histories: {b.nonzero[index]}",
                "",
            ]
        )

    lines.extend(
        [
            "Uncertainty uses independent original histories within each group.",
            "A zero B contribution does not establish that its true contribution is zero.",
            "Direction groups concern initial rays; later scattering can reach gold.",
            "The existing transport physics and boundary approximations apply.",
        ]
    )

    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        (results_dir / f"{stem}_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")


if __name__ == "__main__":
    mp.freeze_support()
    main()