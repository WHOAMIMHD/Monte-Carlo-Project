import os

# Prevent each worker from creating additional numerical-library threads.
# These settings must precede the NumPy import.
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
from source import sample_source
from splitting_transport import simulate_split_history
from compare_gold_estimators import HistoryStatistics, append_score_summary
from scattering import TEMPERATURE_K, THERMAL_MAX_ENERGY_EV


PROJECT_DIR = Path(__file__).resolve().parent

SCORE_NAMES = (
    "gold_capture",
    "gold_track_length",
    "gold_flight_probability",
    "detector",
)

WORKER_GEOMETRY = None
WORKER_LIBRARY = None
WORKER_SETTINGS = None


def direction_parameters(geometry, radius_cm):
    """Azimuth interval whose rays intersect a cylinder centred at (0, 0)."""
    source_distance = math.hypot(
        geometry.source_x, geometry.source_y
    )

    if not 0 < radius_cm < source_distance:
        raise ValueError(
            "Aim radius must be positive and smaller than source distance."
        )

    centre_phi = math.atan2(
        -geometry.source_y, -geometry.source_x
    )
    half_angle = math.asin(radius_cm / source_distance)

    # Original isotropic probability of lying in this azimuth interval.
    isotropic_hit_probability = half_angle / math.pi
    return centre_phi, half_angle, isotropic_hit_probability


def sample_biased_source(rng, geometry, library, beta, aim_radius_cm):
    """Sample source state and return its exact mixture importance weight."""
    positions, energies, directions = sample_source(
        rng,
        n_neutrons=1,
        source_position=(geometry.source_x, geometry.source_y, 0.0),
        maximum_energy_mev=min(20.0, library.maximum_mev),
    )

    position = positions[0].copy()
    energy = float(energies[0])
    direction = directions[0].copy()

    centre_phi, half_angle, p_hit = direction_parameters(
        geometry, aim_radius_cm
    )

    # The existing source direction is already isotropic.
    # Replace it only when the targeted mixture component is selected.
    if beta > 0 and rng.random() < beta:
        phi = centre_phi + rng.uniform(-half_angle, half_angle)
        mu_z = rng.uniform(-1.0, 1.0)
        transverse = math.sqrt(max(0.0, 1.0 - mu_z * mu_z))
        direction = np.array([
            transverse * math.cos(phi),
            transverse * math.sin(phi),
            mu_z,
        ])
        aimed = True
    else:
        phi = math.atan2(direction[1], direction[0])
        delta = math.atan2(
            math.sin(phi - centre_phi),
            math.cos(phi - centre_phi),
        )
        aimed = abs(delta) <= half_angle

    # q / p = (1-beta) + beta / p_hit inside the aim interval.
    # Outside the interval, only the isotropic component contributes.
    density_ratio = (1.0 - beta) + (beta / p_hit if aimed else 0.0)
    weight = 1.0 / density_ratio

    return (position, energy, direction), weight, aimed


def check_mixture_formula(beta, p_hit):
    """Check exact normalization and weighted hit probability."""
    q_hit = beta + (1.0 - beta) * p_hit
    q_miss = (1.0 - beta) * (1.0 - p_hit)

    w_hit = 1.0 / ((1.0 - beta) + beta / p_hit)
    w_miss = 1.0 / (1.0 - beta)

    if not math.isclose(
        q_hit * w_hit + q_miss * w_miss, 1.0,
        rel_tol=0.0, abs_tol=1e-12,
    ):
        raise AssertionError("Importance-weight normalization failed.")

    if not math.isclose(
        q_hit * w_hit, p_hit,
        rel_tol=1e-12, abs_tol=1e-15,
    ):
        raise AssertionError("Weighted direction probability failed.")


def initialize_worker(settings):
    global _worker_cpu_baseline
    _worker_cpu_baseline = time.process_time()
    global WORKER_GEOMETRY, WORKER_LIBRARY, WORKER_SETTINGS

    WORKER_SETTINGS = settings
    WORKER_GEOMETRY = Geometry()
    WORKER_LIBRARY = MaterialLibrary()


def simulate_chunk(bounds):
    global _worker_cpu_baseline
    cpu_start = _worker_cpu_baseline
    _worker_cpu_baseline = time.process_time()
    if cpu_start is None:
        cpu_start = _worker_cpu_baseline
    _worker_cpu_baseline = None
    """Each worker returns compact records, never full event logs."""
    first, stop = bounds
    settings = WORKER_SETTINGS
    rows = []

    for history_id in range(first, stop):
        # Independent of worker number, chunk size, and execution order.
        rng = np.random.default_rng(
            np.random.SeedSequence([
                settings["seed"],
                settings["configuration_index"],
                history_id,
            ])
        )

        try:
            state, weight, aimed = sample_biased_source(
                rng,
                WORKER_GEOMETRY,
                WORKER_LIBRARY,
                settings["beta"],
                settings["aim_radius"],
            )

            result = simulate_split_history(
                rng,
                WORKER_GEOMETRY,
                WORKER_LIBRARY,
                settings["configuration"],
                split_factor=settings["split_factor"],
                split_radius_cm=settings["split_radius"],
                maximum_events=settings["maximum_events"],
                source_state=state,
            )

            row = {
                "history": history_id,
                "source_weight": weight,
                "direction_in_aim_interval": int(aimed),
            }

            # Scale each complete source-history score, including descendants.
            for name in SCORE_NAMES:
                row[name] = weight * float(result[name])

            row.update({
                "split_events": result["split_events"],
                "transport_steps": result["transport_steps"],
                "endpoint_lookups": result["endpoint_lookups"],
                "entered_gold": int(result["entered_gold"]),
                "absorption_weight": weight * result["absorption_weight"],
                "escape_weight": weight * result["escape_weight"],
            })

            if not math.isclose(
                row["absorption_weight"] + row["escape_weight"],
                weight,
                rel_tol=1e-10,
                abs_tol=1e-12,
            ):
                raise AssertionError("Weighted history balance failed.")

            rows.append(row)

        except Exception as error:
            raise RuntimeError(
                f"Configuration {settings['configuration']}, "
                f"source history {history_id}: "
                f"{type(error).__name__}: {error}"
            ) from error

    return rows, time.process_time() - cpu_start


def verify_source_input(geometry, library, configuration, seed):
    """Verify that supplying an unbiased source reproduces old transport."""
    configuration_index = list(MODERATOR_RADII).index(configuration)

    for history_id in range(1, 6):
        seed_values = [seed, configuration_index, history_id]

        original = simulate_split_history(
            np.random.default_rng(np.random.SeedSequence(seed_values)),
            geometry, library, configuration, split_factor=1,
        )

        rng = np.random.default_rng(np.random.SeedSequence(seed_values))
        state, weight, _ = sample_biased_source(
            rng, geometry, library, beta=0.0, aim_radius_cm=0.05
        )
        supplied = simulate_split_history(
            rng, geometry, library, configuration,
            split_factor=1, source_state=state,
        )

        if weight != 1.0:
            raise AssertionError("Unbiased source weight must equal 1.")

        for key in original:
            if original[key] != supplied[key]:
                raise AssertionError(
                    f"Source-input check failed: history={history_id}, "
                    f"field={key}"
                )

    print(
        f"[{configuration}] Five source-input compatibility checks passed.",
        flush=True,
    )


def number_tag(value):
    return f"{value:.8g}".replace(".", "p").replace("-", "m")


def run_configuration(args, geometry, configuration, results_dir):
    if args.aim_radius is not None:
        aim_radius = args.aim_radius
    elif configuration == "bare":
        # Gold radius: diameter is 1 mm = 0.1 cm.
        aim_radius = 0.05
    else:
        aim_radius = float(MODERATOR_RADII[configuration])

    _, _, p_hit = direction_parameters(geometry, aim_radius)
    check_mixture_formula(args.beta, p_hit)

    settings = {
        "configuration": configuration,
        "configuration_index": list(MODERATOR_RADII).index(configuration),
        "seed": args.seed,
        "beta": args.beta,
        "aim_radius": aim_radius,
        "split_factor": args.split_factor,
        "split_radius": args.split_radius,
        "maximum_events": args.maximum_events,
    }

    stem = (
        f"importance_{configuration}"
        f"_B{number_tag(args.beta)}_A{number_tag(aim_radius)}"
        f"_M{args.split_factor}_R{number_tag(args.split_radius)}"
        f"_n{args.n}_seed{args.seed}_W{args.workers}_cpu"
    )

    tallies = {name: HistoryStatistics() for name in SCORE_NAMES}
    source_weights = HistoryStatistics()
    completed = 0
    aimed_count = 0
    split_count = 0
    gold_count = 0
    endpoint_count = 0
    total_steps = 0
    absorbed = 0.0
    escaped = 0.0
    csv_file = None
    writer = None

    if results_dir is not None:
        csv_file = (results_dir / f"{stem}_histories.csv").open(
            "w", newline="", encoding="utf-8"
        )

    bounds = [
        (first, min(first + args.chunk_size, args.n + 1))
        for first in range(1, args.n + 1, args.chunk_size)
    ]

    print(
        f"\n[{configuration}] beta={args.beta:g}, "
        f"aim radius={aim_radius:g} cm, M={args.split_factor}, "
        f"workers={args.workers}",
        flush=True,
    )

    start = time.perf_counter()
    parent_cpu_start = time.process_time()
    worker_cpu_seconds = 0.0
    last_report = start

    try:
        # Windows-compatible process startup.
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=initialize_worker,
            initargs=(settings,),
        ) as executor:

            # map returns chunks in input order. This also keeps statistical
            # accumulation and saved rows reproducible across worker counts.
            for rows, chunk_cpu in executor.map(
                simulate_chunk, bounds, chunksize=1
            ):
                worker_cpu_seconds += chunk_cpu
                for row in rows:
                    completed += 1
                    if row["history"] != completed:
                        raise AssertionError("Unexpected history ordering.")

                    for name in SCORE_NAMES:
                        tallies[name].add(row[name])

                    source_weights.add(row["source_weight"])
                    aimed_count += row["direction_in_aim_interval"]
                    split_count += int(row["split_events"] > 0)
                    gold_count += row["entered_gold"]
                    endpoint_count += int(row["endpoint_lookups"] > 0)
                    total_steps += row["transport_steps"]
                    absorbed += row["absorption_weight"]
                    escaped += row["escape_weight"]

                    if csv_file is not None:
                        if writer is None:
                            writer = csv.DictWriter(
                                csv_file, fieldnames=list(row)
                            )
                            writer.writeheader()
                        writer.writerow(row)

                now = time.perf_counter()
                if now - last_report >= 5.0 or completed == args.n:
                    if csv_file is not None:
                        csv_file.flush()
                    print(
                        f"[{configuration}] {completed}/{args.n}; "
                        f"gold histories={gold_count}; "
                        f"split histories={split_count}; "
                        f"elapsed={now - start:.1f} s",
                        flush=True,
                    )
                    last_report = now

    except Exception as error:
        if results_dir is not None:
            (results_dir / f"{stem}_FAILED.txt").write_text(
                f"INCOMPLETE RUN: {stem}\n"
                f"Rows received: {completed}/{args.n}\n"
                f"{type(error).__name__}: {error}\n",
                encoding="utf-8",
            )
        raise
    finally:
        if csv_file is not None:
            csv_file.close()

    elapsed = time.perf_counter() - start
    parent_cpu_seconds = time.process_time() - parent_cpu_start
    cpu_seconds = parent_cpu_seconds + worker_cpu_seconds

    q_hit = args.beta + (1.0 - args.beta) * p_hit
    lines = [
        "Parallel importance-sampling comparison",
        f"Configuration: {configuration}",
        f"Source histories: {completed}",
        f"Seed: {args.seed}",
        f"Worker processes: {args.workers}",
        f"Targeted mixture fraction beta: {args.beta:g}",
        f"Aim-cylinder radius: {aim_radius:g} cm",
        f"Splitting factor: {args.split_factor}",
        f"Splitting radius: {args.split_radius:g} cm",
        f"H/C temperature: {TEMPERATURE_K:g} K",
        f"H/C thermal switching energy: {THERMAL_MAX_ENERGY_EV:g} eV",
        "",
        f"Original directional hit probability: {p_hit:.8g}",
        f"Sampled directional hit probability: {q_hit:.8g}",
        f"Observed fraction in aim interval: {aimed_count / completed:.8g}",
        "Direction intersection ignores intervening collisions.",
        "",
        f"Mean initial weight: {source_weights.mean:.8g}",
        f"SE of mean initial weight: {source_weights.standard_error:.8g}",
        "Expected mean initial weight: 1",
        f"Total absorbed weight: {absorbed:.10g}",
        f"Total escaped weight: {escaped:.10g}",
        "Their sum equals sampled source weight, not necessarily N.",
        "",
        f"Source histories split: {split_count}",
        f"Source histories with gold paths: {gold_count}",
        f"Source histories using endpoint lookup: {endpoint_count}",
        f"Total transport loop steps: {total_steps}",
        f"Wall time, including worker startup and output: {elapsed:.3f} s",
        f"Parent batch CPU time: {parent_cpu_seconds:.3f} CPU-s",
        f"Worker CPU time (initialization and chunks): {worker_cpu_seconds:.3f} CPU-s",
        f"Total measured CPU time: {cpu_seconds:.3f} CPU-s",
        "Worker timing excludes startup, imports and result transfer.",
        "CPU efficiency = 1 / (SE^2 * measured CPU seconds).",
        "",
    ]

    for name, tally in tallies.items():
        append_score_summary(lines, name, tally, 0.15)

        rse = tally.relative_error
        if rse is not None and rse > 0:
            fom = 1.0 / (rse * rse * elapsed)
            lines.append(f"  Figure of merit: {fom:.8g}")
            se = abs(tally.mean) * rse
            if se > 0 and cpu_seconds > 0:
                efficiency = 1.0 / (se**2 * cpu_seconds)
                lines.append(f"  CPU efficiency: {efficiency:.8g}")
            else:
                lines.append("  CPU efficiency: undetermined")
        else:
            lines.append("  Figure of merit: undetermined")
            lines.append("  CPU efficiency: undetermined")
        lines.append("")

    lines.extend([
        "Each score includes the source importance weight.",
        "All descendants are grouped by original source history.",
        "Means are divided by N, not by the sum of weights.",
        "Compare FOM using the same worker count and similar machine load.",
        "Small numbers of contributing histories give unstable error estimates.",
        "Physical approximations and boundary nudges are inherited from transport.",
    ])

    summary = "\n".join(lines) + "\n"
    print(summary, flush=True)

    if results_dir is not None:
        (results_dir / f"{stem}_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        metadata = {
            **settings,
            "histories": args.n,
            "workers": args.workers,
            "chunk_size": args.chunk_size,
            "wall_seconds": elapsed,
            "parent_cpu_seconds": parent_cpu_seconds,
            "worker_cpu_seconds": worker_cpu_seconds,
            "measured_cpu_seconds": cpu_seconds,
            "temperature_K": TEMPERATURE_K,
            "thermal_switch_eV": THERMAL_MAX_ENERGY_EV,
            "source_weight_mean": source_weights.mean,
            "source_weight_standard_error": source_weights.standard_error,
            "seed_scheme": "[seed, configuration_index, history_id]",
        }
        (results_dir / f"{stem}_settings.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

        failure_marker = results_dir / f"{stem}_FAILED.txt"
        if failure_marker.exists():
            failure_marker.unlink()


def main():
    parser = argparse.ArgumentParser(
        description="Parallel source importance sampling with optional splitting."
    )
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument(
        "--spheres", nargs="+",
        choices=list(MODERATOR_RADII), default=["bare", "30"],
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--beta", type=float, default=0.8)
    parser.add_argument(
        "--aim-radius", type=float, default=None,
        help="Override automatic gold/moderator aim radius, in cm.",
    )
    parser.add_argument("--split-factor", type=int, default=1)
    parser.add_argument("--split-radius", type=float, default=2.0)
    parser.add_argument("--maximum-events", type=int, default=1_000_000)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if args.n < 2 or args.seed < 0:
        parser.error("--n must be >= 2 and --seed must be nonnegative.")
    if not 1 <= args.workers <= 61:
        parser.error("--workers must be between 1 and 61.")
    if args.chunk_size < 1 or args.maximum_events < 1:
        parser.error("Chunk size and event limit must be positive.")
    if not math.isfinite(args.beta) or not 0 <= args.beta < 1:
        parser.error("--beta must satisfy 0 <= beta < 1.")
    if args.split_factor < 1:
        parser.error("--split-factor must be positive.")
    if not math.isfinite(args.split_radius) or not (
        1.25 < args.split_radius < 39.0
    ):
        parser.error("--split-radius must be between 1.25 and 39 cm.")
    if args.aim_radius is not None and (
        not math.isfinite(args.aim_radius) or args.aim_radius <= 0
    ):
        parser.error("--aim-radius must be finite and positive.")

    geometry = Geometry()
    configurations = list(dict.fromkeys(args.spheres))

    if args.verify:
        library = MaterialLibrary()
        for configuration in configurations:
            verify_source_input(
                geometry, library, configuration, args.seed
            )
        del library

    results_dir = None
    if args.save_results:
        results_dir = PROJECT_DIR / "results" / "transport"
        results_dir.mkdir(parents=True, exist_ok=True)

    for configuration in configurations:
        run_configuration(args, geometry, configuration, results_dir)

    if results_dir is not None:
        print(f"Results saved in {results_dir}")


if __name__ == "__main__":
    mp.freeze_support()
    main()