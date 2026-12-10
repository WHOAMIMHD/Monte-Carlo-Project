"""Sampled-direction next-event estimator for first detector entry."""

import argparse
import csv
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import detector_passage_transport as tr
from geometry import Geometry, MODERATOR_RADII
from materials import MaterialLibrary


RESULTS = Path(__file__).resolve().parent / "results" / "transport"
BANDS = ("thermal", "middle", "fast")


def initialize(configuration, seed):
    global geom, library, policy, config, base_seed, config_index, init_cpu
    start = time.process_time()
    geom = Geometry()
    library = MaterialLibrary()
    policy = tr.EnergyPolicy(library.minimum_mev, library.maximum_mev)
    config = configuration
    base_seed = seed
    config_index = list(MODERATOR_RADII).index(config)
    init_cpu = time.process_time() - start


def energy_band(energy_mev):
    ev = energy_mev * 1e6
    if ev < 0.125:
        return 0
    if ev <= 10:
        return 1
    return 2


def ray_can_hit(position, direction):
    """Cheap forward-ray test for the detector cylinder, infinite along z."""
    x = position[0] - geom.detector_x
    y = position[1] - geom.detector_y
    dx, dy = direction[:2]
    a = dx * dx + dy * dy
    if a == 0:
        return False

    # Transverse distance to the ray's closest point on its forward half.
    projection = -(x * dx + y * dy)
    if projection <= 0:
        return False
    cross = x * dy - y * dx
    return cross * cross <= geom.detector_radius**2 * a


def cross_boundary(boundary, direction):
    material = boundary.material_after
    position = np.array([boundary.x, boundary.y, boundary.z], dtype=float)
    if material != "outside":
        position += tr.BOUNDARY_NUDGE_CM * direction
        if tr.material_at(*position[:2], geom, config) != material:
            raise RuntimeError("Boundary nudge entered an unexpected material.")
    return position, material


def next_event(position, direction, energy, material):
    """Expected first-entry score along this ray, with no intermediate collision."""
    if not ray_can_hit(position, direction):
        return 0.0

    optical_depth = 0.0
    lookup_energy = None
    # A virtual ray stays straight at constant energy. No random draws.
    for _ in range(256):
        if material == "detector":
            return float(tr.detector_score(energy)) * math.exp(-optical_depth)
        if material == "outside":
            return 0.0

        boundary = tr.next_boundary(position, direction, geom, config)
        if boundary is None:
            raise RuntimeError("Virtual ray has no next boundary.")
        if boundary.material_before != material:
            raise RuntimeError("Virtual-ray boundary mismatch.")

        if material != "vacuum":
            if lookup_energy is None:
                lookup_energy, _ = policy.lookup_energy(energy)
            channels = library.macroscopic(material, lookup_energy)
            optical_depth += sum(channels.values()) * float(boundary.distance)

        position, material = cross_boundary(boundary, direction)

    raise RuntimeError("Virtual ray exceeded the boundary-crossing limit.")


def simulate(history):
    rng = np.random.default_rng(
        np.random.SeedSequence([base_seed, config_index, history])
    )
    positions, energies, directions = tr.sample_source(
        rng, n_neutrons=1,
        source_position=(geom.source_x, geom.source_y, 0.0),
        maximum_energy_mev=min(20.0, library.maximum_mev),
    )
    position = positions[0].copy()
    energy = float(energies[0])
    direction = directions[0].copy()
    material = tr.material_at(*position[:2], geom, config)

    ordinary = [0.0] * 3
    virtual = [0.0] * 3
    entered_detector = False
    new_outgoing_ray = True
    endpoint_used = False

    for step in range(1, 1_000_001):
        if material == "outside":
            return history, *ordinary, *virtual, int(endpoint_used), step

        if material == "detector" and not entered_detector:
            ordinary[energy_band(energy)] = float(tr.detector_score(energy))
            entered_detector = True

        # Exactly once at the source or after scattering. Crossing an
        # ordinary boundary continues the same ray and earns no new score.
        if new_outgoing_ray and not entered_detector:
            virtual[energy_band(energy)] += next_event(
                position, direction, energy, material
            )
        new_outgoing_ray = False

        boundary = tr.next_boundary(position, direction, geom, config)
        distance = float(boundary.distance) if boundary is not None else math.inf
        channels = {}
        lookup_energy = energy
        if material not in ("vacuum", "detector"):
            lookup_energy, low = policy.lookup_energy(energy)
            endpoint_used |= bool(low)
            channels = library.macroscopic(material, lookup_energy)

        flight = tr.sample_collision_distance(rng, float(sum(channels.values())))
        if not math.isfinite(min(flight, distance)):
            raise RuntimeError(f"No finite flight or boundary in history {history}.")

        if flight >= distance:
            if boundary.material_before != material:
                raise RuntimeError("Physical boundary mismatch.")
            position, material = cross_boundary(boundary, direction)
            continue

        position = position + flight * direction
        reaction = tr.sample_reaction(rng, channels)
        outcome = tr.process_collision(
            rng, library, material, reaction, energy, direction,
            lookup_energy_mev=lookup_energy,
        )
        if not outcome.alive:
            return history, *ordinary, *virtual, int(endpoint_used), step

        energy = float(outcome.energy_mev)
        direction = np.asarray(outcome.direction, dtype=float)
        new_outgoing_ray = True

    raise RuntimeError(f"History {history} exceeded the transport limit.")


def chunk(bounds):
    global init_cpu
    start = time.process_time()
    first, stop = bounds
    rows = [simulate(history) for history in range(first, stop)]
    seconds = init_cpu + time.process_time() - start
    init_cpu = 0.0
    return rows, seconds


def describe(name, values, runtime):
    mean = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(len(values)))
    lines = [
        name,
        f"  Nonzero histories: {np.count_nonzero(values)}",
        f"  Mean per source neutron: {mean:.9e}",
        f"  Standard error: {se:.9e}",
    ]
    if mean > 0 and se > 0:
        lines.extend([
            f"  Relative standard error: {se / mean:.3%}",
            f"  15% RSE goal met: {se / mean <= 0.15}",
            f"  CPU efficiency using paired-run cost: {1/(se**2 * runtime):.7e}",
        ])
    else:
        lines.append("  Relative precision unresolved.")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sphere", choices=("bare", "30"), default="30")
    parser.add_argument("--n", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=56)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()
    if args.n < 2 or args.seed < 0 or min(args.workers, args.chunk_size) < 1:
        parser.error("Use n >= 2, a nonnegative seed, and positive worker/chunk counts.")

    stem = f"detector_{args.sphere}_next_event_n{args.n}_seed{args.seed}_W{args.workers}"
    values = np.empty((args.n, 6), dtype=float)
    tasks = (
        (first, min(first + args.chunk_size, args.n + 1))
        for first in range(1, args.n + 1, args.chunk_size)
    )
    output = None
    worker_cpu = 0.0
    completed = 0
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
                "physical_endpoint_used", "transport_steps",
            ])

        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=initialize,
            initargs=(args.sphere, args.seed),
        ) as pool:
            for rows, seconds in pool.map(chunk, tasks):
                worker_cpu += seconds
                for row in rows:
                    values[row[0] - 1] = row[1:7]
                if output is not None:
                    writer.writerows(rows)
                completed += len(rows)
                if completed % 5000 == 0 or completed == args.n:
                    print(f"{completed}/{args.n}", flush=True)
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
        f"Detector next-event comparison | {args.sphere}",
        f"Source histories: {args.n}; seed: {args.seed}; workers: {args.workers}",
        "Isotropic source, unit weight, no splitting",
        f"Wall time: {wall:.3f} s",
        f"Parent CPU: {parent_cpu:.3f} CPU-s",
        f"Worker initialization and chunks: {worker_cpu:.3f} CPU-s",
        f"Total measured CPU: {cpu:.3f} CPU-s",
        *describe("Ordinary first-entry tally", ordinary, cpu),
        *describe("Sampled-direction next-event tally", virtual, cpu),
        f"Paired difference (next-event minus ordinary): {difference.mean():.9e}",
        f"SE of paired difference: {difference.std(ddof=1)/math.sqrt(args.n):.9e}",
        "Band contributions per million original source neutrons:",
    ]
    for i, band in enumerate(BANDS):
        lines.append(
            f"  {band}: ordinary={values[:, i].mean()*1e6:.6g}, "
            f"next-event={values[:, i+3].mean()*1e6:.6g}, "
            f"next-event scoring histories={np.count_nonzero(values[:, i+3])}"
        )
    summary = "\n".join(lines)
    print(summary)
    if args.save_results:
        (RESULTS / f"{stem}_summary.txt").write_text(summary + "\n", encoding="utf-8")


if __name__ == "__main__":
    mp.freeze_support()
    main()