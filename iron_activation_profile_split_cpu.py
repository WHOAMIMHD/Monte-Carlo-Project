import os

# Avoid each worker starting additional numerical-library threads.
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
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from geometry import Geometry, MODERATOR_RADII
from materials_geometry import material_at
from materials import MaterialLibrary
from iron_activation import IronActivation
from energy_policy import EnergyPolicy

import iron_splitting_history as splitting_transport

from scattering import TEMPERATURE_K, THERMAL_MAX_ENERGY_EV


PROJECT_DIR = Path(__file__).resolve().parent

PRODUCTS = ("Fe55", "Fe59", "Mn56")

IRON_INNER_X = 45.0
IRON_OUTER_X = 55.0

WORKER_GEOMETRY = None
WORKER_LIBRARY = None
WORKER_ACTIVATION = None
WORKER_POLICY = None
WORKER_SETTINGS = None


def lengths_in_bins(start_x, end_x, length_cm, edges):
    """Allocate physical 3D flight length between planar depth bins."""

    edges = np.asarray(edges, dtype=float)
    lengths = np.zeros(len(edges) - 1, dtype=float)

    if not np.isfinite(length_cm) or length_cm < 0:
        raise ValueError("Flight length must be finite and nonnegative.")

    if not np.isfinite(start_x) or not np.isfinite(end_x):
        raise ValueError("Flight coordinates must be finite.")

    if length_cm == 0:
        return lengths

    tolerance = 1e-7

    if (
        start_x < edges[0] - tolerance
        or start_x > edges[-1] + tolerance
        or end_x < edges[0] - tolerance
        or end_x > edges[-1] + tolerance
    ):
        raise ValueError(
            "An iron flight lies outside the specified iron extent: "
            f"x_start={start_x}, x_end={end_x}."
        )

    start_x = float(np.clip(start_x, edges[0], edges[-1]))
    end_x = float(np.clip(end_x, edges[0], edges[-1]))

    delta_x = end_x - start_x
    fractions = [0.0, 1.0]

    if delta_x != 0:
        for edge in edges[1:-1]:
            fraction = (edge - start_x) / delta_x
            if 0.0 < fraction < 1.0:
                fractions.append(float(fraction))

    fractions = sorted(fractions)

    for left, right in zip(fractions[:-1], fractions[1:]):
        midpoint_fraction = 0.5 * (left + right)
        midpoint_x = start_x + midpoint_fraction * delta_x

        bin_index = int(
            np.searchsorted(edges, midpoint_x, side="right") - 1
        )
        bin_index = min(max(bin_index, 0), len(lengths) - 1)

        lengths[bin_index] += length_cm * (right - left)

    if not np.isclose(
        lengths.sum(),
        length_cm,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise AssertionError("Depth-bin lengths do not sum to flight length.")

    return lengths


def check_binning():
    """Check forward, reverse, oblique, and constant-depth flights."""

    edges = np.linspace(45.0, 55.0, 6)

    cases = (
        (45.0, 55.0, 10.0, [2, 2, 2, 2, 2]),
        (55.0, 45.0, 10.0, [2, 2, 2, 2, 2]),
        (45.0, 55.0, 20.0, [4, 4, 4, 4, 4]),
        (50.0, 50.0, 3.0, [0, 0, 3, 0, 0]),
        (46.0, 50.0, 4.0, [1, 2, 1, 0, 0]),
    )

    for start_x, end_x, length_cm, expected in cases:
        actual = lengths_in_bins(start_x, end_x, length_cm, edges)

        if not np.allclose(actual, expected, rtol=0, atol=1e-12):
            raise AssertionError(
                f"Depth-bin allocation failed: {actual} != {expected}"
            )

    print("Depth-bin allocation checks passed.")


def initialize_worker(settings):
    """Load material data once per worker process."""

    global WORKER_GEOMETRY
    global WORKER_LIBRARY
    global WORKER_ACTIVATION
    global WORKER_POLICY
    global WORKER_SETTINGS

    WORKER_SETTINGS = settings

    WORKER_GEOMETRY = Geometry()
    WORKER_LIBRARY = MaterialLibrary()

    iron_density = WORKER_LIBRARY.model("iron").density
    WORKER_ACTIVATION = IronActivation(density=iron_density)

    WORKER_POLICY = EnergyPolicy(
        WORKER_ACTIVATION.minimum_mev,
        WORKER_ACTIVATION.maximum_mev,
    )

    # This assignment is made in every spawned worker.
    splitting_transport.SPLIT_FACTOR = settings["split_factor"]

    source_maximum = min(20.0, WORKER_LIBRARY.maximum_mev)

    if source_maximum > WORKER_ACTIVATION.maximum_mev:
        raise ValueError(
            "The activation tables do not cover the source energy range."
        )

    configuration = settings["configuration"]
    epsilon = 1e-6

    geometry_checks = (
        (IRON_INNER_X + epsilon, True),
        (IRON_OUTER_X - epsilon, True),
        (IRON_INNER_X - epsilon, False),
        (IRON_OUTER_X + epsilon, False),
    )

    for x, should_be_iron in geometry_checks:
        region = material_at(
            x,
            0.0,
            WORKER_GEOMETRY,
            configuration,
        )

        if (region == "iron") != should_be_iron:
            raise RuntimeError(
                "The expected iron extent x=45 to 55 cm does not "
                f"match the geometry at x={x}: material={region}."
            )


def score_activation(events, edges):
    """Return one combined activation score for an original history."""

    number_of_bins = len(edges) - 1

    scores = np.zeros(
        (len(PRODUCTS), number_of_bins),
        dtype=float,
    )
    iron_path = np.zeros(number_of_bins, dtype=float)

    activation_endpoint_segments = 0
    previous = None

    for event in events:
        event_type = event["event"]

        # Descendants are concatenated in the log. This reset prevents
        # creating a fictitious flight between different descendants.
        if event_type in ("emission", "branch_start"):
            previous = event
            continue

        if previous is None:
            raise RuntimeError("The log is missing a branch-start record.")

        if (
            event_type in ("collision", "boundary_crossing")
            and previous["region"] == "iron"
        ):
            length_cm = float(event["distance_cm"])

            if not np.isfinite(length_cm) or length_cm < 0:
                raise RuntimeError("Invalid physical flight length.")

            if length_cm > 0:
                weight = float(previous["weight"])

                if not np.isfinite(weight) or weight < 0:
                    raise RuntimeError("Invalid particle weight.")

                end_x = float(event["x_cm"])

                # Reconstruct the physical start, excluding the
                # numerical displacement following boundary crossings.
                start_x = (
                    end_x
                    - length_cm * float(previous["direction_x"])
                )

                bin_lengths = lengths_in_bins(
                    start_x,
                    end_x,
                    length_cm,
                    edges,
                )

                energy = float(previous["energy_MeV"])
                lookup_energy, endpoint_used = (
                    WORKER_POLICY.lookup_energy(energy)
                )

                activation_endpoint_segments += int(endpoint_used)
                responses = WORKER_ACTIVATION.macroscopic(lookup_energy)

                for product_index, product in enumerate(PRODUCTS):
                    sigma = float(responses[product])

                    if not np.isfinite(sigma) or sigma < 0:
                        raise RuntimeError(
                            f"Invalid activation cross section for {product}."
                        )

                    scores[product_index] += (
                        weight * sigma * bin_lengths
                    )

                # Diagnostic path length only; not an activation score.
                iron_path += bin_lengths

        previous = event

    return scores, iron_path, activation_endpoint_segments


def simulate_chunk(bounds):
    """Simulate a batch and return compact per-source-history results."""

    first_history, stop_history = bounds
    settings = WORKER_SETTINGS
    edges = np.asarray(settings["edges"], dtype=float)

    rows = []

    for history_id in range(first_history, stop_history):
        seed_sequence = np.random.SeedSequence([
            settings["seed"],
            settings["configuration_index"],
            history_id,
        ])
        rng = np.random.default_rng(seed_sequence)

        try:
            result = splitting_transport.simulate_history(
                rng,
                WORKER_GEOMETRY,
                WORKER_LIBRARY,
                configuration=settings["configuration"],
                maximum_events=settings["maximum_events"],
            )

            scores, iron_path, activation_endpoints = score_activation(
                result["events"],
                edges,
            )

            rows.append((
                history_id,
                scores,
                float(iron_path.sum()),
                activation_endpoints,
                int(result["endpoint_lookups"]),
                int(result["split_events"]),
                int(result["transport_steps"]),
                float(result["absorbed_weight"]),
                float(result["escaped_weight"]),
            ))

        except Exception as error:
            raise RuntimeError(
                f"Configuration {settings['configuration']}, "
                f"original history {history_id} failed."
            ) from error

    return rows


def calculate_statistics(n, mean, m2, nonzero):
    """Estimate uncertainties using independent original histories."""

    if n < 2:
        raise ValueError("At least two source histories are required.")

    variance = np.maximum(m2, 0.0) / (n - 1)
    standard_error = np.sqrt(variance / n)

    relative_error = np.full(mean.shape, np.nan, dtype=float)

    np.divide(
        standard_error,
        np.abs(mean),
        out=relative_error,
        where=mean != 0,
    )

    # No observed contributions do not establish zero uncertainty.
    standard_error = np.where(
        nonzero > 0,
        standard_error,
        np.nan,
    )

    return standard_error, relative_error


def format_value(value):
    return f"{value:.6e}" if np.isfinite(value) else "undetermined"


def format_percent(value):
    return f"{100 * value:.2f}%" if np.isfinite(value) else "undetermined"


def figure_of_merit(relative_error, wall_time):
    """RSE is a fraction, not a percentage."""

    if (
        not np.isfinite(relative_error)
        or relative_error <= 0
        or wall_time <= 0
    ):
        return np.nan

    return 1.0 / (relative_error**2 * wall_time)



def cpu_efficiency(standard_error, cpu_seconds):
    if standard_error is None or cpu_seconds <= 0:
        return "undetermined"
    se = float(standard_error)
    if not 0 < se < float("inf"):
        return "undetermined"
    return f"{1.0 / (se**2 * cpu_seconds):.6e}"


def timed_initialize_worker(settings):
    global worker_init_cpu
    start = time.process_time()
    initialize_worker(settings)
    worker_init_cpu = time.process_time() - start


def timed_simulate_chunk(bounds):
    global worker_init_cpu
    start = time.process_time()
    rows = simulate_chunk(bounds)
    cpu = time.process_time() - start + worker_init_cpu
    worker_init_cpu = 0.0
    return rows, cpu


def run_configuration(args, configuration, results_dir):
    edges = np.linspace(
        IRON_INNER_X,
        IRON_OUTER_X,
        args.bins + 1,
    )
    depth_edges = edges - IRON_INNER_X

    settings = {
        "configuration": configuration,
        "configuration_index": list(MODERATOR_RADII).index(configuration),
        "seed": args.seed,
        "edges": edges.tolist(),
        "maximum_events": args.maximum_events,
        "split_factor": args.split_factor,
    }

    stem = (
        f"iron_profile_split_M{args.split_factor}_{configuration}"
        f"_bins{args.bins}_n{args.n}_seed{args.seed}_cpu"
    )

    # Last column stores the whole-door score for each original history.
    # Its variance includes correlations between different depth bins.
    shape = (len(PRODUCTS), args.bins + 1)

    mean = np.zeros(shape, dtype=float)
    m2 = np.zeros(shape, dtype=float)
    nonzero = np.zeros(shape, dtype=np.int64)

    completed = 0
    iron_histories = 0
    split_histories = 0
    activation_endpoint_histories = 0
    transport_endpoint_histories = 0
    total_steps = 0
    absorbed_weight = 0.0
    escaped_weight = 0.0

    history_file = None
    writer = None

    worker_cpu = 0.0
    parent_cpu_start = time.process_time()
    started = time.perf_counter()
    last_progress = started

    if results_dir is not None:
        history_file = (
            results_dir / f"{stem}_histories.csv"
        ).open("w", newline="", encoding="utf-8")

        writer = csv.writer(history_file)

        header = [
            "history",
            "iron_path_cm",
            "split_events",
            "activation_endpoint_segments",
            "transport_endpoint_lookups",
            "transport_steps",
            "absorbed_weight",
            "escaped_weight",
        ]

        for product in PRODUCTS:
            header.extend(
                f"{product}_bin_{index + 1}"
                for index in range(args.bins)
            )
            header.append(f"{product}_total")

        writer.writerow(header)

    chunks = [
        (first, min(first + args.chunk_size, args.n + 1))
        for first in range(1, args.n + 1, args.chunk_size)
    ]

    try:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=timed_initialize_worker,
            initargs=(settings,),
        ) as executor:

            for batch, batch_cpu in executor.map(timed_simulate_chunk, chunks):
                worker_cpu += batch_cpu
                for row in batch:
                    (
                        history_id,
                        scores,
                        iron_path_cm,
                        activation_endpoints,
                        transport_endpoints,
                        split_events,
                        steps,
                        absorbed,
                        escaped,
                    ) = row

                    combined = np.column_stack((
                        scores,
                        scores.sum(axis=1),
                    ))

                    # One update per original source neutron,
                    # including histories with all-zero scores.
                    completed += 1
                    delta = combined - mean
                    mean += delta / completed
                    m2 += delta * (combined - mean)
                    nonzero += combined != 0

                    iron_histories += int(iron_path_cm > 0)
                    split_histories += int(split_events > 0)
                    activation_endpoint_histories += int(
                        activation_endpoints > 0
                    )
                    transport_endpoint_histories += int(
                        transport_endpoints > 0
                    )

                    total_steps += steps
                    absorbed_weight += absorbed
                    escaped_weight += escaped

                    if writer is not None:
                        writer.writerow([
                            history_id,
                            iron_path_cm,
                            split_events,
                            activation_endpoints,
                            transport_endpoints,
                            steps,
                            absorbed,
                            escaped,
                            *combined.ravel().tolist(),
                        ])

                now = time.perf_counter()

                if now - last_progress >= 5 or completed == args.n:
                    print(
                        f"[{configuration}; M={args.split_factor}] "
                        f"{completed}/{args.n}; "
                        f"iron histories: {iron_histories}; "
                        f"split histories: {split_histories}",
                        flush=True,
                    )
                    last_progress = now

    except Exception as error:
        if results_dir is not None:
            (results_dir / f"{stem}_FAILED.txt").write_text(
                "Incomplete run. Do not treat partial output as a "
                "completed simulation.\n"
                f"Completed source histories: {completed}\n"
                f"Error: {error!r}\n",
                encoding="utf-8",
            )
        raise

    finally:
        if history_file is not None:
            history_file.close()

    wall_time = time.perf_counter() - started
    parent_cpu = time.process_time() - parent_cpu_start
    total_cpu = parent_cpu + worker_cpu

    if completed != args.n:
        raise AssertionError("The requested history count was not completed.")

    if not np.isclose(
        absorbed_weight + escaped_weight,
        completed,
        rtol=1e-10,
        atol=1e-7,
    ):
        raise AssertionError("Total terminal weight is not conserved.")

    standard_error, relative_error = calculate_statistics(
        completed,
        mean,
        m2,
        nonzero,
    )

    lines = [
        "Iron depth profile: selected radioactive-product production",
        f"Configuration: {configuration}",
        f"Source histories: {completed}",
        f"Seed: {args.seed}",
        f"Workers: {args.workers}",
        "Source: isotropic; initial weight 1",
        f"Splitting factor on first iron entry: {args.split_factor}",
        "One split maximum; no Russian roulette",
        "All descendants grouped by original source history",
        "Depth coordinate: x - 45 cm",
        "Iron extent: x=45 to 55 cm",
        f"Depth bins: {args.bins}",
        f"H/C thermal temperature: {TEMPERATURE_K} K",
        f"H/C thermal switching energy: {THERMAL_MAX_ENERGY_EV} eV",
        f"Histories travelling in iron: {iron_histories}",
        f"Source histories split: {split_histories}",
        "Histories using activation endpoint extrapolation: "
        f"{activation_endpoint_histories}",
        "Histories using transport endpoint extrapolation: "
        f"{transport_endpoint_histories}",
        f"Total transport loop steps: {total_steps}",
        f"Total absorbed weight: {absorbed_weight:.10g}",
        f"Total escaped weight: {escaped_weight:.10g}",
        f"Wall time: {wall_time:.3f} s",
        f"Parent CPU time: {parent_cpu:.3f} CPU-s",
        f"Worker CPU time: {worker_cpu:.3f} CPU-s",
        f"Total measured CPU time: {total_cpu:.3f} CPU-s",
        "CPU efficiency = 1 / (SE^2 * CPU seconds).",
        "Worker timing includes initialization and history chunks.",
        "Worker timing excludes startup, imports and result transfer.",
        "Timing includes worker startup and history CSV writing,",
        "but excludes final summary and figure generation.",
        "Bin scores: produced nuclei per original source neutron",
        "Uncertainties: estimated one-standard-error sampling uncertainties",
        f"Relative standard-error goal: {100 * args.relative_goal:.1f}%",
        "",
    ]

    profile_rows = []

    for product_index, product in enumerate(PRODUCTS):
        lines.extend([
            product,
            "Depth_cm | Production/source | Standard_error | "
            "RSE | Nonzero | Goal_met | FOM | CPU efficiency",
        ])

        for bin_index in range(args.bins):
            low = depth_edges[bin_index]
            high = depth_edges[bin_index + 1]
            width = high - low

            value = mean[product_index, bin_index]
            se = standard_error[product_index, bin_index]
            rse = relative_error[product_index, bin_index]
            count = int(nonzero[product_index, bin_index])

            goal_met = bool(
                count >= 2
                and np.isfinite(rse)
                and rse <= args.relative_goal
            )
            fom = figure_of_merit(rse, wall_time)

            lines.append(
                f"{low:g}-{high:g} | {value:.6e} | "
                f"{format_value(se)} | {format_percent(rse)} | "
                f"{count} | {goal_met} | {format_value(fom)} | "
                f"{cpu_efficiency(se, total_cpu)}"
            )

            profile_rows.append([
                product,
                low,
                high,
                value,
                se,
                rse,
                count,
                goal_met,
                fom,
                value / width,
                se / width,
            ])

        total_mean = mean[product_index, -1]
        total_se = standard_error[product_index, -1]
        total_rse = relative_error[product_index, -1]

        lines.extend([
            f"Whole-door production/source: {total_mean:.6e}",
            f"Whole-door standard error: {format_value(total_se)}",
            f"Whole-door CPU efficiency: {cpu_efficiency(total_se, total_cpu)}",
            f"Whole-door relative error: {format_percent(total_rse)}",
            "Whole-door FOM: "
            f"{format_value(figure_of_merit(total_rse, wall_time))}",
            "",
        ])

    lines.extend([
        "FOM = 1 / (RSE^2 * wall_time_seconds), with RSE as a fraction.",
        "Compare FOM using the same worker count and similar machine load.",
        "Few contributing original histories can make uncertainty estimates unstable.",
        "No nonzero scores means uncertainty is undetermined, not zero.",
        "Profiles include only the three selected reaction products.",
        "These are production yields, not Bq or volume concentrations.",
        "The existing transport omits some reaction channels, including",
        "explicit Fe-56(n,p) collision sampling; production is a response",
        "evaluated on that approximate transport model.",
        "Single-level inelastic scattering and boundary nudges are retained.",
    ])

    summary = "\n".join(lines) + "\n"
    print("\n" + summary)

    if results_dir is not None:
        (results_dir / f"{stem}_summary.txt").write_text(
            summary,
            encoding="utf-8",
        )

        with (
            results_dir / f"{stem}_profile.csv"
        ).open("w", newline="", encoding="utf-8") as file:
            csv_writer = csv.writer(file)
            csv_writer.writerow([
                "product",
                "depth_low_cm",
                "depth_high_cm",
                "production_per_source",
                "standard_error",
                "relative_standard_error",
                "nonzero_source_histories",
                "precision_goal_met",
                "figure_of_merit",
                "production_per_source_per_cm",
                "standard_error_per_cm",
            ])
            csv_writer.writerows(profile_rows)

        metadata = {
            **settings,
            "source_histories": completed,
            "workers": args.workers,
            "chunk_size": args.chunk_size,
            "relative_standard_error_goal": args.relative_goal,
            "products": list(PRODUCTS),
            "estimator": "weighted sampled track length",
            "source_sampling": "isotropic",
            "initial_particle_weight": 1.0,
            "temperature_K": TEMPERATURE_K,
            "thermal_switching_energy_eV": THERMAL_MAX_ENERGY_EV,
            "wall_time_seconds": wall_time,
            "uncertainty_unit": "original source history",
        }

        (results_dir / f"{stem}_settings.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        centers = 0.5 * (depth_edges[:-1] + depth_edges[1:])
        widths = np.diff(depth_edges)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

        for product_index, (product, ax) in enumerate(
            zip(PRODUCTS, axes)
        ):
            values = mean[product_index, :-1] / widths
            errors = standard_error[product_index, :-1] / widths
            observed = nonzero[product_index, :-1] > 0

            if np.any(observed):
                ax.errorbar(
                    centers[observed],
                    values[observed],
                    yerr=errors[observed],
                    xerr=0.5 * widths[observed],
                    fmt="o",
                    capsize=3,
                    label="Mean ± 1 SE",
                )

            if np.any(~observed):
                ax.scatter(
                    centers[~observed],
                    np.zeros(np.count_nonzero(~observed)),
                    marker="x",
                    color="red",
                    label="No contributions observed",
                )

            ax.set_title(product)
            ax.set_xlabel("Depth into iron (cm)")
            ax.set_ylabel("Production / source neutron / cm depth")
            ax.set_xlim(0, IRON_OUTER_X - IRON_INNER_X)
            ax.ticklabel_format(
                axis="y",
                style="sci",
                scilimits=(0, 0),
            )
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8)

        fig.suptitle(
            f"Iron production profile — configuration {configuration}, "
            f"M={args.split_factor}, N={completed:,}"
        )
        fig.tight_layout()

        fig.savefig(
            results_dir / f"{stem}_profile.png",
            dpi=250,
        )
        plt.close(fig)

        failure_marker = results_dir / f"{stem}_FAILED.txt"
        if failure_marker.exists():
            failure_marker.unlink()

        print(f"Results saved in {results_dir}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Estimate iron activation depth profiles using "
            "single-stage particle splitting and parallel workers."
        )
    )

    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--bins", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--split-factor", type=int, default=10)
    parser.add_argument("--maximum-events", type=int, default=100_000)
    parser.add_argument("--relative-goal", type=float, default=0.15)
    parser.add_argument(
        "--spheres",
        nargs="+",
        choices=list(MODERATOR_RADII),
        default=["bare", "30"],
    )
    parser.add_argument("--save-results", action="store_true")

    args = parser.parse_args()

    if args.n < 2:
        parser.error("--n must be at least 2.")

    if args.seed < 0:
        parser.error("--seed must be nonnegative.")

    if not 1 <= args.workers <= 6:
        parser.error("--workers must be between 1 and 6.")

    if args.bins < 1:
        parser.error("--bins must be positive.")

    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive.")

    if args.split_factor < 1:
        parser.error("--split-factor must be positive.")

    if args.maximum_events < 1:
        parser.error("--maximum-events must be positive.")

    if (
        not np.isfinite(args.relative_goal)
        or args.relative_goal <= 0
    ):
        parser.error("--relative-goal must be finite and positive.")

    check_binning()

    results_dir = None

    if args.save_results:
        results_dir = PROJECT_DIR / "results" / "activation"
        results_dir.mkdir(parents=True, exist_ok=True)

    for configuration in args.spheres:
        run_configuration(args, configuration, results_dir)


if __name__ == "__main__":
    mp.freeze_support()
    main()