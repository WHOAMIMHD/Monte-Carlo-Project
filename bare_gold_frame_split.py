"""Bare-gold analog transport with one optional split at a frame scatter."""

import argparse
import csv
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import bare_gold_implicit_capture as transport


RESULTS = Path(__file__).resolve().parent / "results" / "transport"


def initialize(seed, factor, layer_cm, maximum_events):
    global split_factor, layer_depth, initialization_cpu
    started = time.process_time()
    transport.initialize_worker(True, seed, maximum_events)
    split_factor = factor
    layer_depth = layer_cm
    initialization_cpu = time.process_time() - started


def in_frame(position, material):
    """Select collision locations. The source opening is on the +y side."""
    if material not in ("cadmium", "borated_polyethylene"):
        return False

    x, y = position[:2]
    g = transport.geometry
    if y >= g.cavity_half_width - g.cadmium_thickness:
        if abs(x - g.source_x) <= g.recess_half_width:
            return False

    # Square radius, measured in the x-y cross section. The material
    # lookup already excludes the hatch, vacuum, and other materials.
    square_radius = max(abs(x), abs(y))
    depth = square_radius - g.cavity_half_width
    return -g.cadmium_thickness <= depth <= layer_depth


def simulate(history):
    g = transport.geometry
    library = transport.library
    rng = np.random.default_rng(
        np.random.SeedSequence([transport.base_seed, history])
    )
    positions, energies, directions = transport.sample_source(
        rng,
        n_neutrons=1,
        source_position=(g.source_x, g.source_y, 0.0),
        maximum_energy_mev=min(20.0, library.maximum_mev),
    )

    capture_score = flight_score = absorbed = escaped = 0.0
    entered_gold = endpoint_used = did_split = False
    steps = 0

    def follow(position, direction, energy, material, weight, eligible, used):
        nonlocal capture_score, flight_score, absorbed, escaped
        nonlocal entered_gold, endpoint_used, did_split, steps

        for event in range(used + 1, transport.event_limit + 1):
            steps += 1
            boundary = transport.next_boundary(position, direction, g, "bare")
            distance = float(boundary.distance) if boundary is not None else math.inf

            lookup_energy = energy
            channels = {}
            if material not in ("vacuum", "detector"):
                lookup_energy, endpoint = transport.policy.lookup_energy(energy)
                endpoint_used |= bool(endpoint)
                channels = library.macroscopic(material, lookup_energy)

            total = sum(channels.values())
            if material == "gold" and distance > 0:
                entered_gold = True
                capture = channels.get("radiative_capture", 0.0)
                if capture > 0:
                    p_collision = -math.expm1(-total * distance)
                    flight_score += weight * (capture / total) * p_collision

            flight = transport.sample_collision_distance(rng, total)
            if not math.isfinite(min(flight, distance)):
                raise RuntimeError(f"No finite flight or boundary in history {history}")

            if flight >= distance:
                if boundary.material_before != material:
                    raise RuntimeError(f"Boundary mismatch in history {history}")
                material = boundary.material_after
                if material == "outside":
                    escaped += weight
                    return
                position = np.array([boundary.x, boundary.y, boundary.z], dtype=float)
                position += transport.BOUNDARY_NUDGE_CM * direction
                if transport.material_at(*position[:2], g, "bare") != material:
                    raise RuntimeError(f"Boundary nudge mismatch in history {history}")
                continue

            position = position + flight * direction
            reaction = transport.sample_reaction(rng, channels)

            def sample_outcome():
                return transport.process_collision(
                    rng, library, material, reaction, energy, direction,
                    lookup_energy_mev=lookup_energy,
                )

            if (
                eligible
                and split_factor > 1
                and transport.survives_reaction(reaction)
                and in_frame(position, material)
            ):
                did_split = True
                daughter_weight = weight / split_factor
                for _ in range(split_factor):
                    outcome = sample_outcome()
                    if not outcome.alive:
                        raise RuntimeError(f"Scattering terminated history {history}")
                    follow(
                        position.copy(),
                        np.asarray(outcome.direction, dtype=float),
                        float(outcome.energy_mev),
                        material,
                        daughter_weight,
                        False,
                        event,
                    )
                return

            outcome = sample_outcome()
            if not outcome.alive:
                absorbed += weight
                if material == "gold" and reaction == "radiative_capture":
                    capture_score += weight
                return

            direction = np.asarray(outcome.direction, dtype=float)
            energy = float(outcome.energy_mev)

        raise RuntimeError(f"History {history} exceeded the per-branch event limit")

    start = positions[0]
    follow(
        start, directions[0], float(energies[0]),
        transport.material_at(*start[:2], g, "bare"), 1.0, True, 0,
    )
    if not math.isclose(absorbed + escaped, 1.0, abs_tol=1e-10, rel_tol=0):
        raise RuntimeError(f"Weight balance failed in history {history}")

    return (
        history, capture_score, flight_score, int(did_split), int(entered_gold),
        int(endpoint_used), steps, absorbed, escaped,
    )


def simulate_chunk(bounds):
    global initialization_cpu
    started = time.process_time()
    first, stop = bounds
    rows = [simulate(i) for i in range(first, stop)]
    cpu = initialization_cpu + time.process_time() - started
    initialization_cpu = 0.0
    return rows, cpu


def describe(name, scores, wall, cpu):
    mean = float(scores.mean())
    se = float(scores.std(ddof=1) / math.sqrt(len(scores)))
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
            f"  Wall efficiency: {1 / (se**2 * wall):.7e}",
            f"  CPU efficiency: {1 / (se**2 * cpu):.7e}",
        ])
    else:
        lines.append("  Precision and efficiency unresolved from this sample.")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=59)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--split-factor", type=int, default=5)
    parser.add_argument("--layer-cm", type=float, default=0.5)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--maximum-events", type=int, default=100_000)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()
    if args.n < 2 or args.seed < 0:
        parser.error("Use at least two histories and a nonnegative seed.")
    if min(args.workers, args.split_factor, args.chunk_size, args.maximum_events) < 1:
        parser.error("Worker, splitting, chunk and event counts must be positive.")
    if not math.isfinite(args.layer_cm) or args.layer_cm < 0:
        parser.error("Layer thickness must be finite and nonnegative.")

    chunks = (
        (i, min(i + args.chunk_size, args.n + 1))
        for i in range(1, args.n + 1, args.chunk_size)
    )
    stem = (
        f"bare_gold_frame_M{args.split_factor}_layer{args.layer_cm:g}"
        f"_n{args.n}_seed{args.seed}_W{args.workers}"
    )
    captures = np.empty(args.n)
    flights = np.empty(args.n)
    split = gold = endpoint = steps = completed = 0
    absorbed = escaped = worker_cpu = 0.0
    output = None
    wall_start = time.perf_counter()
    parent_start = time.process_time()
    try:
        if args.save_results:
            RESULTS.mkdir(parents=True, exist_ok=True)
            output = (RESULTS / f"{stem}_histories.csv").open(
                "w", newline="", encoding="utf-8"
            )
            writer = csv.writer(output)
            writer.writerow([
                "history", "sampled_capture", "gold_flight_probability", "split",
                "entered_gold", "endpoint_used", "transport_steps",
                "absorbed_weight", "escaped_weight",
            ])

        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=initialize,
            initargs=(args.seed, args.split_factor, args.layer_cm, args.maximum_events),
        ) as pool:
            for rows, seconds in pool.map(simulate_chunk, chunks):
                worker_cpu += seconds
                if output is not None:
                    writer.writerows(rows)
                for i, cap, prob, branched, hit, low, count, lost, out in rows:
                    captures[i - 1] = cap
                    flights[i - 1] = prob
                    split += branched
                    gold += hit
                    endpoint += low
                    steps += count
                    absorbed += lost
                    escaped += out
                completed += len(rows)
                if completed % 5000 == 0 or completed == args.n:
                    print(f"{completed}/{args.n}, split {split}, gold paths {gold}",
                          flush=True)
    finally:
        if output is not None:
            output.close()

    wall = time.perf_counter() - wall_start
    parent_cpu = time.process_time() - parent_start
    cpu = parent_cpu + worker_cpu
    lines = [
        f"Bare gold, isotropic analog transport | {stem}",
        f"Completed source histories: {completed}",
        f"Histories split: {split}",
        f"Histories with gold paths: {gold}",
        f"Histories using endpoint lookup: {endpoint}",
        f"Total transport loop steps: {steps}",
        f"Absorbed weight: {absorbed:.8f}",
        f"Escaped weight: {escaped:.8f}",
        f"Wall time: {wall:.3f} s",
        f"Parent CPU: {parent_cpu:.3f} CPU-s",
        f"Worker initialization and chunks: {worker_cpu:.3f} CPU-s",
        f"Total measured CPU: {cpu:.3f} CPU-s",
        "Worker CPU excludes startup, imports and result transfer.",
        *describe("Sampled gold capture", captures, wall, cpu),
        *describe("Gold flight probability", flights, wall, cpu),
    ]
    summary = "\n".join(lines)
    print(summary)
    if args.save_results:
        (RESULTS / f"{stem}_summary.txt").write_text(summary + "\n", encoding="utf-8")


if __name__ == "__main__":
    mp.freeze_support()
    main()