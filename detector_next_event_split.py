"""Front-passage splitting with sampled-direction next-event detector scoring."""

import argparse
import csv
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import detector_next_event as nee
import detector_passage_transport as tr


RESULTS = Path(__file__).resolve().parent / "results" / "transport"
BANDS = ("thermal", "middle", "fast")


def initialize(configuration, seed, factor):
    global split_factor
    split_factor = factor
    # Initializes the geometry, material library, energy policy, source
    # seed and configuration index used by the installed next-event code.
    nee.initialize(configuration, seed)


def simulate(history):
    rng = np.random.default_rng(
        np.random.SeedSequence([nee.base_seed, nee.config_index, history])
    )
    positions, energies, directions = tr.sample_source(
        rng,
        n_neutrons=1,
        source_position=(nee.geom.source_x, nee.geom.source_y, 0.0),
        maximum_energy_mev=min(20.0, nee.library.maximum_mev),
    )
    position = positions[0].copy()
    energy = float(energies[0])
    direction = directions[0].copy()
    material = tr.material_at(*position[:2], nee.geom, nee.config)

    ordinary = [0.0, 0.0, 0.0]
    virtual = [0.0, 0.0, 0.0]
    # The source emits outside the detector in the assigned geometry.
    virtual[nee.energy_band(energy)] += nee.next_event(
        position, direction, energy, material
    )

    # position, energy, direction, material, weight, detector already entered
    bank = [(position, energy, direction, material, 1.0, False)]
    did_split = False
    endpoint_used = False
    terminated_weight = 0.0
    steps = 0

    while bank:
        position, energy, direction, material, weight, entered = bank.pop()

        while True:
            steps += 1
            if steps > 1_000_000:
                raise RuntimeError(f"History {history} exceeded the step limit.")

            if material == "outside":
                terminated_weight += weight
                break

            if material == "detector" and not entered:
                ordinary[nee.energy_band(energy)] += weight * tr.detector_score(energy)
                entered = True

            boundary = tr.next_boundary(position, direction, nee.geom, nee.config)
            boundary_distance = (
                float(boundary.distance) if boundary is not None else math.inf
            )
            split_distance = math.inf
            if split_factor > 1 and not did_split:
                split_distance = tr.passage_split_distance(position, direction)

            channels = {}
            lookup_energy = energy
            if material not in ("vacuum", "detector"):
                lookup_energy, low = nee.policy.lookup_energy(energy)
                endpoint_used |= bool(low)
                channels = nee.library.macroscopic(material, lookup_energy)

            # Match the installed splitting transport's RNG and tie handling.
            collision_distance = math.inf
            if split_distance != 0.0:
                collision_distance = tr.sample_collision_distance(
                    rng, float(sum(channels.values()))
                )

            if not math.isfinite(min(split_distance, boundary_distance, collision_distance)):
                raise RuntimeError(f"No finite event ahead in history {history}.")

            if split_distance <= collision_distance and split_distance < boundary_distance:
                position = position + split_distance * direction
                child_weight = weight / split_factor
                for _ in range(split_factor):
                    bank.append((
                        position.copy(), energy, direction.copy(), material,
                        child_weight, entered,
                    ))
                did_split = True
                # No virtual score here or when these daughters leave the bank.
                break

            if collision_distance >= boundary_distance:
                if boundary.material_before != material:
                    raise RuntimeError(f"Boundary mismatch in history {history}.")
                position, material = nee.cross_boundary(boundary, direction)
                continue

            position = position + collision_distance * direction
            reaction = tr.sample_reaction(rng, channels)
            outcome = tr.process_collision(
                rng, nee.library, material, reaction, energy, direction,
                lookup_energy_mev=lookup_energy,
            )
            if not outcome.alive:
                terminated_weight += weight
                break

            energy = float(outcome.energy_mev)
            direction = np.asarray(outcome.direction, dtype=float)
            if not math.isfinite(energy) or energy <= 0:
                raise RuntimeError(f"Invalid outgoing energy in history {history}.")

            if not entered:
                virtual[nee.energy_band(energy)] += weight * nee.next_event(
                    position, direction, energy, material
                )

    if not math.isclose(terminated_weight, 1.0, rel_tol=0.0, abs_tol=1e-10):
        raise RuntimeError(f"Weight balance failed in history {history}.")
    return history, *ordinary, *virtual, int(did_split), int(endpoint_used), steps


def run_chunk(bounds):
    start = time.process_time()
    first, stop = bounds
    rows = [simulate(history) for history in range(first, stop)]
    seconds = nee.init_cpu + time.process_time() - start
    nee.init_cpu = 0.0
    return rows, seconds


def summarize(name, scores, cpu, wall):
    n = len(scores)
    mean = float(scores.mean())
    se = float(scores.std(ddof=1) / math.sqrt(n))
    lines = [
        name,
        f"  Nonzero source histories: {np.count_nonzero(scores)}",
        f"  Mean per source neutron: {mean:.9e}",
        f"  Estimated standard error: {se:.9e}",
    ]
    if mean > 0 and se > 0:
        rse = se / mean
        lines.extend([
            f"  Relative standard error: {rse:.3%}",
            f"  15% RSE goal met: {rse <= 0.15}",
            f"  Wall efficiency using paired-run cost: {1/(se**2 * wall):.7e}",
            f"  CPU efficiency using paired-run cost: {1/(se**2 * cpu):.7e}",
        ])
    else:
        lines.append("  Relative precision unresolved.")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sphere", choices=("bare", "30"), default="30")
    parser.add_argument("--split-factor", type=int, choices=(1, 5, 10), default=10)
    parser.add_argument("--n", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=56)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()
    if args.n < 2 or args.seed < 0 or min(args.workers, args.chunk_size) < 1:
        parser.error("Use n >= 2, a nonnegative seed, and positive workers/chunk size.")

    stem = (
        f"detector_{args.sphere}_next_event_front_M{args.split_factor}"
        f"_n{args.n}_seed{args.seed}_W{args.workers}"
    )
    tasks = (
        (first, min(first + args.chunk_size, args.n + 1))
        for first in range(1, args.n + 1, args.chunk_size)
    )
    values = np.empty((args.n, 6), dtype=float)
    completed = split_count = endpoint_count = step_count = 0
    worker_cpu = 0.0
    output = None
    wall_start = time.perf_counter()
    parent_start = time.process_time()

    try:
        if args.save_results:
            RESULTS.mkdir(parents=True, exist_ok=True)
            partial = RESULTS / f"{stem}_histories.partial.csv"
            output = partial.open("w", newline="", encoding="utf-8")
            writer = csv.writer(output)
            writer.writerow([
                "history", *[f"ordinary_{b}" for b in BANDS],
                *[f"next_event_{b}" for b in BANDS],
                "split", "physical_endpoint_used", "transport_steps",
            ])

        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=initialize,
            initargs=(args.sphere, args.seed, args.split_factor),
        ) as pool:
            for rows, seconds in pool.map(run_chunk, tasks):
                worker_cpu += seconds
                for row in rows:
                    values[row[0] - 1] = row[1:7]
                    split_count += row[7]
                    endpoint_count += row[8]
                    step_count += row[9]
                if output is not None:
                    writer.writerows(rows)
                completed += len(rows)
                if completed % 5000 == 0 or completed == args.n:
                    print(f"{completed}/{args.n}; histories split: {split_count}",
                          flush=True)
    finally:
        if output is not None:
            output.close()

    if completed != args.n:
        raise RuntimeError("Incomplete simulation.")
    if args.save_results:
        partial.replace(RESULTS / f"{stem}_histories.csv")

    wall = time.perf_counter() - wall_start
    parent_cpu = time.process_time() - parent_start
    cpu = parent_cpu + worker_cpu
    ordinary = values[:, :3].sum(axis=1)
    virtual = values[:, 3:].sum(axis=1)
    difference = virtual - ordinary
    lines = [
        f"Detector next-event comparison | configuration {args.sphere}",
        f"Source histories: {args.n}; seed: {args.seed}; workers: {args.workers}",
        f"Isotropic source; first front-passage split x{args.split_factor}",
        f"Histories split: {split_count}",
        f"Histories using endpoint lookup in physical transport: {endpoint_count}",
        f"Transport steps: {step_count}",
        f"Wall time: {wall:.3f} s",
        f"Parent CPU: {parent_cpu:.3f} CPU-s",
        f"Worker initialization and chunks: {worker_cpu:.3f} CPU-s",
        f"Total measured CPU: {cpu:.3f} CPU-s",
        *summarize("Ordinary first-entry tally", ordinary, cpu, wall),
        *summarize("Sampled-direction next-event tally", virtual, cpu, wall),
        f"Paired difference (next-event minus ordinary): {difference.mean():.9e}",
        f"SE of paired difference: {difference.std(ddof=1)/math.sqrt(args.n):.9e}",
        "Band contributions per million original source neutrons, with one SE:",
    ]
    for offset, label in ((0, "ordinary"), (3, "next-event")):
        for i, band in enumerate(BANDS):
            scores = values[:, offset + i]
            mean = scores.mean() * 1e6
            se = scores.std(ddof=1) / math.sqrt(args.n) * 1e6
            lines.append(
                f"  {label} {band}: {mean:.8g} +/- {se:.8g}; "
                f"nonzero histories={np.count_nonzero(scores)}"
            )

    summary = "\n".join(lines)
    print(summary)
    if args.save_results:
        (RESULTS / f"{stem}_summary.txt").write_text(summary + "\n", encoding="utf-8")


if __name__ == "__main__":
    mp.freeze_support()
    main()