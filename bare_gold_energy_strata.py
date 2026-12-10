"""Bare gold: stratify the isotropic source by emitted energy."""

import argparse
import csv
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

import bare_gold_implicit_capture as transport


RESULTS = Path(__file__).resolve().parent / "results" / "transport"
ORIGINAL_SOURCE = transport.sample_source
BANDS = ("low", "middle", "high")
TALLIES = ("sampled_capture", "gold_flight_probability")


def source_cdf(energy):
    """Untruncated Gamma(shape=1.5, scale=1.4 MeV) CDF."""
    x = math.sqrt(energy / 1.4)
    return math.erf(x) - 2.0 * x * math.exp(-x * x) / math.sqrt(math.pi)


def energy_boundaries(cap):
    """Tertiles conditional on the installed source's upper cutoff."""
    cuts = [0.0]
    for fraction in (1 / 3, 2 / 3):
        target = fraction * source_cdf(cap)
        lo, hi = 0.0, cap
        for _ in range(64):
            mid = (lo + hi) / 2
            if source_cdf(mid) < target:
                lo = mid
            else:
                hi = mid
        cuts.append((lo + hi) / 2)
    return (*cuts, cap)


def conditional_source(rng, n_neutrons, source_position, maximum_energy_mev):
    """Draw from the installed source conditional on the current band."""
    global emitted_energy
    if n_neutrons != 1:
        raise ValueError("This transport samples one neutron per history.")
    if maximum_energy_mev != boundaries[-1]:
        raise ValueError("Source cutoff differs from the one used for tertiles.")

    lo, hi = boundaries[active_band:active_band + 2]
    while True:
        positions, energies, directions = ORIGINAL_SOURCE(
            rng,
            n_neutrons=1,
            source_position=source_position,
            maximum_energy_mev=maximum_energy_mev,
        )
        energy = float(energies[0])
        if lo <= energy < hi or (active_band == 2 and energy == hi):
            emitted_energy = energy
            return positions, energies, directions


def initialize(seed, event_limit):
    global boundaries, init_cpu
    start = time.process_time()
    transport.initialize_worker(True, seed, event_limit)
    boundaries = energy_boundaries(min(20.0, transport.library.maximum_mev))
    # Process-local change. The installed transport file stays as supplied.
    transport.sample_source = conditional_source
    init_cpu = time.process_time() - start


def run_chunk(task):
    global active_band, init_cpu
    band, first, stop = task
    active_band = band
    started = time.process_time()
    rows = []
    for history in range(first, stop):
        # IDs are unique across bands. The installed transport seeds each
        # history using [base_seed, history_id], independently of scheduling.
        result = transport.simulate_history(history)
        rows.append((band, emitted_energy, *result))
    cpu = init_cpu + time.process_time() - started
    init_cpu = 0.0
    return rows, cpu, boundaries


def allocate(n, fractions):
    raw = n * np.asarray(fractions)
    counts = np.floor(raw).astype(int)
    # Largest remainders give exactly n histories.
    for index in np.argsort(-(raw - counts), kind="stable")[:n - counts.sum()]:
        counts[index] += 1
    if min(counts) < 2:
        raise ValueError("Increase --n so each band gets at least two histories.")
    return counts.tolist()


def make_chunks(counts, chunk_size):
    # Interleave equal-size chunks from the bands to balance worker load.
    groups = []
    offset = 1
    for band, count in enumerate(counts):
        end = offset + count
        groups.append([
            (band, first, min(first + chunk_size, end))
            for first in range(offset, end, chunk_size)
        ])
        offset = end
    for index in range(max(map(len, groups))):
        for group in groups:
            if index < len(group):
                yield group[index]


def summarize(name, values, wall, cpu):
    lines = [name]
    combined_mean = 0.0
    variance_of_mean = 0.0
    for band, scores in zip(BANDS, values):
        mean = float(scores.mean())
        sample_var = float(scores.var(ddof=1))
        combined_mean += mean / 3
        variance_of_mean += sample_var / (9 * len(scores))
        lines.append(
            f"  {band}: N={len(scores)}, nonzero={np.count_nonzero(scores)}, "
            f"conditional mean={mean:.9e}, weighted contribution={mean / 3:.9e}"
        )

    se = math.sqrt(variance_of_mean)
    lines.extend([
        f"  Combined mean per isotropic source neutron: {combined_mean:.9e}",
        f"  Estimated standard error: {se:.9e}",
    ])
    if combined_mean > 0 and se > 0:
        rse = se / combined_mean
        lines.extend([
            f"  Relative standard error: {rse:.3%}",
            f"  15% RSE goal met: {rse <= 0.15}",
            f"  Wall efficiency: {1 / (variance_of_mean * wall):.7e}",
            f"  CPU efficiency: {1 / (variance_of_mean * cpu):.7e}",
        ])
    else:
        lines.append("  Precision and efficiency unresolved from this sample.")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=63)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--maximum-events", type=int, default=100_000)
    parser.add_argument("--equal", action="store_true",
                        help="Use equal allocation as an optional control.")
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()
    if args.seed < 0 or min(args.workers, args.chunk_size, args.maximum_events) < 1:
        parser.error("Use a nonnegative seed and positive worker/chunk/event counts.")
    if args.n < 12:
        parser.error("Use at least 12 original source histories.")

    fractions = (1/3, 1/3, 1/3) if args.equal else (0.17, 0.62, 0.21)
    counts = allocate(args.n, fractions)
    starts = np.cumsum([1, *counts[:-1]])
    captures = [np.empty(n) for n in counts]
    flights = [np.empty(n) for n in counts]
    allocation = "equal" if args.equal else "17_62_21"
    stem = f"bare_gold_energy_{allocation}_n{args.n}_seed{args.seed}_W{args.workers}"

    cpu_workers = 0.0
    completed = gold_paths = endpoint_histories = steps = 0
    seen = [0, 0, 0]
    absorbed = escaped = 0.0
    cuts = None
    wall_start = time.perf_counter()
    parent_start = time.process_time()
    output = None
    try:
        if args.save_results:
            RESULTS.mkdir(parents=True, exist_ok=True)
            output = (RESULTS / f"{stem}_histories.csv").open(
                "w", newline="", encoding="utf-8"
            )
            writer = csv.writer(output)
            writer.writerow([
                "source_band", "source_energy_MeV", "history",
                *TALLIES, "entered_gold", "endpoint_used", "transport_steps",
                "absorbed_weight", "escaped_weight",
            ])

        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=initialize,
            initargs=(args.seed, args.maximum_events),
        ) as pool:
            for rows, seconds, cuts in pool.map(
                run_chunk, make_chunks(counts, args.chunk_size)
            ):
                cpu_workers += seconds
                for band, energy, h, cap, flight, hit, low, count, lost, out in rows:
                    index = h - starts[band]
                    captures[band][index] = cap
                    flights[band][index] = flight
                    seen[band] += 1
                    gold_paths += hit
                    endpoint_histories += low
                    steps += count
                    absorbed += lost
                    escaped += out
                    if output is not None:
                        writer.writerow([
                            BANDS[band], energy, h, cap, flight, hit, low,
                            count, lost, out,
                        ])
                completed += len(rows)
                if completed % 5000 == 0 or completed == args.n:
                    print(f"{completed}/{args.n}; gold paths: {gold_paths}", flush=True)
    finally:
        if output is not None:
            output.close()

    wall = time.perf_counter() - wall_start
    parent_cpu = time.process_time() - parent_start
    cpu = parent_cpu + cpu_workers
    if seen != counts or not math.isclose(absorbed + escaped, args.n, abs_tol=1e-7):
        raise RuntimeError("Completed histories or transport weight balance disagrees.")

    lines = [
        f"Bare gold | stratified isotropic source | {stem}",
        "Analog transport, unit initial weight, no splitting",
        f"Seed: {args.seed}; workers: {args.workers}",
        f"Energy boundaries (MeV): {cuts}",
        f"Histories by band (low, middle, high): {counts}",
        "Physical probability of each band: 1/3",
        f"Source histories with gold paths: {gold_paths}",
        f"Source histories with endpoint lookup: {endpoint_histories}",
        f"Total transport loop steps: {steps}",
        f"Wall time: {wall:.3f} s",
        f"Parent CPU: {parent_cpu:.3f} CPU-s",
        f"Worker initialization and chunks: {cpu_workers:.3f} CPU-s",
        f"Total measured CPU: {cpu:.3f} CPU-s",
        "Worker CPU excludes startup, imports and result transfer.",
    ]
    for name, scores in zip(TALLIES, (captures, flights)):
        lines.extend(["", *summarize(name, scores, wall, cpu)])
    summary = "\n".join(lines)
    print(summary)
    if args.save_results:
        (RESULTS / f"{stem}_summary.txt").write_text(summary + "\n", encoding="utf-8")


if __name__ == "__main__":
    mp.freeze_support()
    main()