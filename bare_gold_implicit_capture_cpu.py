"""Compare gold capture estimators in the bare configuration."""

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
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from boundary_tracking import next_boundary
from collision_outcomes import process_collision
from collisions import sample_collision_distance
from energy_policy import EnergyPolicy
from geometry import Geometry
from materials import MaterialLibrary
from materials_geometry import material_at
from reactions import sample_reaction
from source import sample_source


CONFIGURATION = "bare"
BOUNDARY_NUDGE_CM = 1e-8
RESULTS_DIR = Path(__file__).resolve().parent / "results" / "transport"


def initialize_worker(analog, seed, maximum_events):
    global geometry, library, policy, run_analog, base_seed, event_limit

    global initialization_cpu
    cpu_started = time.process_time()
    geometry = Geometry()
    library = MaterialLibrary()
    policy = EnergyPolicy(library.minimum_mev, library.maximum_mev)
    run_analog = analog
    base_seed = seed
    event_limit = maximum_events
    initialization_cpu = time.process_time() - cpu_started


def survives_reaction(reaction):
    return reaction in ("elastic", "inelastic") or reaction.endswith(
        ("_elastic", "_inelastic")
    )


def simulate_history(history_id):
    rng = np.random.default_rng(np.random.SeedSequence([base_seed, history_id]))
    positions, energies, directions = sample_source(
        rng,
        n_neutrons=1,
        source_position=(geometry.source_x, geometry.source_y, 0.0),
        maximum_energy_mev=min(20.0, library.maximum_mev),
    )
    position = positions[0]
    energy = float(energies[0])
    direction = directions[0]
    material = material_at(*position[:2], geometry, CONFIGURATION)

    weight = 1.0
    absorbed = 0.0
    escaped = 0.0
    collision_score = 0.0
    flight_score = 0.0
    entered_gold = False
    endpoint_used = False

    for step in range(1, event_limit + 1):
        if material == "outside":
            escaped = weight
            break

        boundary = next_boundary(position, direction, geometry, CONFIGURATION)
        distance_to_boundary = (
            float(boundary.distance) if boundary is not None else math.inf
        )

        channels = {}
        lookup_energy = energy
        if material not in ("vacuum", "detector"):
            lookup_energy, at_endpoint = policy.lookup_energy(energy)
            endpoint_used |= at_endpoint
            channels = library.macroscopic(material, lookup_energy)

        total = sum(channels.values())
        capture = channels.get("radiative_capture", 0.0) if material == "gold" else 0.0

        if material == "gold" and distance_to_boundary > 0.0:
            entered_gold = True
            if capture > 0.0:
                # The flight starts with the weight before any collision.
                collision_probability = -math.expm1(-total * distance_to_boundary)
                flight_score += weight * (capture / total) * collision_probability

        collision_distance = sample_collision_distance(rng, total)
        if not math.isfinite(min(collision_distance, distance_to_boundary)):
            raise RuntimeError("No finite collision or boundary ahead.")

        if collision_distance >= distance_to_boundary:
            if boundary.material_before != material:
                raise RuntimeError("Boundary tracker disagrees with current material.")

            position = np.array([boundary.x, boundary.y, boundary.z], dtype=float)
            material = boundary.material_after
            if material == "outside":
                escaped = weight
                break

            position += BOUNDARY_NUDGE_CM * direction
            if material_at(*position[:2], geometry, CONFIGURATION) != material:
                raise RuntimeError("Boundary displacement missed the new material.")
            continue

        position = position + collision_distance * direction

        if run_analog:
            reaction = sample_reaction(rng, channels)
        else:
            # Score capture at the collision using the incoming weight.
            collision_score += weight * (capture / total)

            scattering = {
                name: sigma
                for name, sigma in channels.items()
                if sigma > 0.0 and survives_reaction(name)
            }
            scatter_total = sum(scattering.values())
            surviving_weight = weight * (scatter_total / total)
            absorbed += weight - surviving_weight
            weight = surviving_weight

            if weight == 0.0:
                break

            reaction = sample_reaction(rng, scattering)

        outcome = process_collision(
            rng,
            library,
            material,
            reaction,
            energy,
            direction,
            lookup_energy_mev=lookup_energy,
        )

        if not outcome.alive:
            if not run_analog:
                raise RuntimeError(
                    f"Reaction {reaction!r} was classified as scattering "
                    "but terminated the neutron."
                )
            if material == "gold" and reaction == "radiative_capture":
                collision_score += weight
            absorbed += weight
            break

        energy = float(outcome.energy_mev)
        direction = np.asarray(outcome.direction, dtype=float)
        if not math.isfinite(energy) or energy <= 0.0:
            raise RuntimeError("Scattering produced invalid neutron energy.")
    else:
        raise RuntimeError(f"History {history_id} exceeded the event limit.")

    if not math.isclose(absorbed + escaped, 1.0, rel_tol=0.0, abs_tol=1e-10):
        raise RuntimeError(f"Weight was not conserved in history {history_id}.")

    return (
        history_id,
        collision_score,
        flight_score,
        int(entered_gold),
        int(endpoint_used),
        step,
        absorbed,
        escaped,
    )


def simulate_chunk(bounds):
    global initialization_cpu
    cpu_started = time.process_time()
    first, stop = bounds
    rows = []
    for history_id in range(first, stop):
        try:
            rows.append(simulate_history(history_id))
        except Exception as error:
            raise RuntimeError(f"Bare gold history {history_id} failed.") from error
    cpu_seconds = time.process_time() - cpu_started + initialization_cpu
    initialization_cpu = 0.0
    return rows, cpu_seconds


def summarize_scores(name, scores, elapsed, cpu_seconds):
    mean = float(scores.mean())
    nonzero = int(np.count_nonzero(scores))
    if nonzero == 0:
        return [
            name,
            "  No nonzero scores observed.",
            "  Relative standard error and figure of merit: undetermined",
        ]

    standard_error = float(scores.std(ddof=1) / math.sqrt(len(scores)))
    rse = standard_error / mean
    fom = 1.0 / (rse**2 * elapsed) if rse > 0.0 else math.nan
    variance = standard_error**2
    wall_efficiency = 1 / (variance * elapsed) if variance * elapsed > 0 else math.nan
    cpu_efficiency = 1 / (variance * cpu_seconds) if variance * cpu_seconds > 0 else math.nan
    return [
        name,
        f"  Nonzero source histories: {nonzero}",
        f"  Mean per source neutron: {mean:.8e}",
        f"  Standard error: {standard_error:.8e}",
        f"  Relative standard error: {rse:.3%}",
        f"  Figure of merit: {fom:.6g}",
        f"  Wall efficiency: {wall_efficiency:.6g}",
        f"  CPU efficiency: {cpu_efficiency:.6g}",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=54)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--maximum-events", type=int, default=100_000)
    parser.add_argument("--analog", action="store_true")
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if args.n < 2:
        parser.error("--n must be at least 2.")
    if not 1 <= args.workers <= 6:
        parser.error("--workers must be between 1 and 6.")
    if args.seed < 0 or min(args.chunk_size, args.maximum_events) < 1:
        parser.error("Use a nonnegative seed and positive chunk size and event limit.")

    mode = "analog" if args.analog else "implicit"
    collision_label = "sampled_capture" if args.analog else "implicit_capture_collision"
    stem = f"bare_gold_{mode}_n{args.n}_seed{args.seed}_W{args.workers}_cpu"
    chunks = [
        (first, min(first + args.chunk_size, args.n + 1))
        for first in range(1, args.n + 1, args.chunk_size)
    ]

    collision_scores = np.empty(args.n)
    flight_scores = np.empty(args.n)
    completed = gold_paths = endpoint_histories = steps = 0
    absorbed = escaped = 0.0
    output = None
    writer = None

    started = time.perf_counter()
    parent_cpu_started = time.process_time()
    worker_cpu = 0.0
    last_progress = started

    if args.save_results:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        output = (RESULTS_DIR / f"{stem}_histories.csv").open(
            "w", encoding="utf-8", newline=""
        )
        writer = csv.writer(output)
        writer.writerow([
            "history", collision_label, "gold_flight_probability",
            "entered_gold", "endpoint_used", "transport_steps",
            "absorbed_weight", "escaped_weight",
        ])

    try:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=initialize_worker,
            initargs=(args.analog, args.seed, args.maximum_events),
        ) as executor:
            for batch, chunk_cpu in executor.map(simulate_chunk, chunks):
                worker_cpu += chunk_cpu
                for row in batch:
                    history_id, collision, flight, gold, endpoint, count, lost, out = row
                    collision_scores[history_id - 1] = collision
                    flight_scores[history_id - 1] = flight
                    completed += 1
                    gold_paths += gold
                    endpoint_histories += endpoint
                    steps += count
                    absorbed += lost
                    escaped += out

                if writer is not None:
                    writer.writerows(batch)

                now = time.perf_counter()
                if now - last_progress >= 5 or completed == args.n:
                    print(f"[{mode}] {completed}/{args.n}; gold paths: {gold_paths}",
                          flush=True)
                    last_progress = now
    finally:
        if output is not None:
            output.close()

    elapsed = time.perf_counter() - started
    parent_cpu = time.process_time() - parent_cpu_started
    total_cpu = parent_cpu + worker_cpu
    if completed != args.n:
        raise RuntimeError("The simulation did not finish all source histories.")

    differences = collision_scores - flight_scores
    difference_se = differences.std(ddof=1) / math.sqrt(completed)

    lines = [
        f"Bare gold | {mode} transport",
        f"Source histories: {completed}",
        f"Seed: {args.seed}",
        f"Workers: {args.workers}",
        "Source: isotropic; splitting factor 1",
        f"Source histories with gold paths: {gold_paths}",
        f"Source histories using endpoint lookup: {endpoint_histories}",
        f"Total transport loop steps: {steps}",
        f"Absorbed weight: {absorbed:.10g}",
        f"Escaped weight: {escaped:.10g}",
        f"Wall time: {elapsed:.3f} s",
        f"Parent CPU time: {parent_cpu:.3f} CPU-s",
        f"Worker CPU time (initialization and chunks): {worker_cpu:.3f} CPU-s",
        f"Total measured CPU time: {total_cpu:.3f} CPU-s",
        "",
        *summarize_scores(collision_label, collision_scores, elapsed, total_cpu),
        "",
        *summarize_scores("gold_flight_probability", flight_scores, elapsed, total_cpu),
        "",
        f"Paired difference (collision minus flight): {differences.mean():.8e}",
        f"Paired standard error: {difference_se:.8e}",
        "Efficiency = 1 / (SE^2 * measured seconds).",
        "Worker CPU timing excludes process startup, imports and result transfer.",
        "FOM = 1 / (RSE^2 * wall time in seconds).",
    ]
    summary = "\n".join(lines)
    print(summary)
    if args.save_results:
        (RESULTS_DIR / f"{stem}_summary.txt").write_text(
            summary + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    mp.freeze_support()
    main()