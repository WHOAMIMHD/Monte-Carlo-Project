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

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from geometry import Geometry, MODERATOR_RADII
from materials_geometry import material_at
from materials import MaterialLibrary
from neutron_history import simulate_history
from iron_activation import IronActivation
from energy_policy import EnergyPolicy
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
    """Allocate physical segment length among x-depth bins.

    This handles forward, backward, oblique, and constant-x flights.
    """
    lengths = np.zeros(len(edges) - 1, dtype=float)

    if not math.isfinite(length_cm) or length_cm < 0:
        raise ValueError("Invalid segment length.")
    if length_cm == 0:
        return lengths

    if not math.isfinite(start_x) or not math.isfinite(end_x):
        raise ValueError("Invalid segment position.")

    # Allow small endpoint reconstruction roundoff.
    tolerance = 1e-7
    if (
        min(start_x, end_x) < edges[0] - tolerance
        or max(start_x, end_x) > edges[-1] + tolerance
    ):
        raise ValueError(
            f"Iron flight lies outside depth bounds: "
            f"x={start_x} to {end_x}."
        )

    start_x = float(np.clip(start_x, edges[0], edges[-1]))
    end_x = float(np.clip(end_x, edges[0], edges[-1]))
    delta_x = end_x - start_x

    cuts = [0.0, 1.0]
    if delta_x != 0:
        for edge in edges[1:-1]:
            fraction = (edge - start_x) / delta_x
            if 0.0 < fraction < 1.0:
                cuts.append(float(fraction))

    cuts.sort()

    for left, right in zip(cuts[:-1], cuts[1:]):
        midpoint_x = start_x + 0.5 * (left + right) * delta_x
        index = int(np.searchsorted(edges, midpoint_x, side="right") - 1)
        index = min(max(index, 0), len(lengths) - 1)

        lengths[index] += length_cm * (right - left)

    if not np.isclose(
        lengths.sum(), length_cm, rtol=1e-12, atol=1e-12
    ):
        raise AssertionError("Depth binning did not conserve path length.")

    return lengths


def check_binning():
    """Deterministic checks of physical path allocation."""
    edges = np.linspace(45.0, 55.0, 6)

    cases = [
        # Straight traversal.
        (45.0, 55.0, 10.0, [2, 2, 2, 2, 2]),
        # Backward traversal.
        (55.0, 45.0, 10.0, [2, 2, 2, 2, 2]),
        # Oblique traversal: 20 cm physical distance across 10 cm in x.
        (45.0, 55.0, 20.0, [4, 4, 4, 4, 4]),
        # A flight parallel to the bin faces.
        (50.0, 50.0, 3.0, [0, 0, 3, 0, 0]),
        # Partial traversal spanning three bins.
        (46.0, 50.0, 4.0, [1, 2, 1, 0, 0]),
    ]

    for start_x, end_x, length, expected in cases:
        actual = lengths_in_bins(start_x, end_x, length, edges)
        if not np.allclose(actual, expected, rtol=0, atol=1e-12):
            raise AssertionError(
                f"Depth-binning check failed: {actual} versus {expected}"
            )

    print("Depth-binning checks passed.", flush=True)


def initialize_worker(settings):
    global WORKER_GEOMETRY, WORKER_LIBRARY
    global WORKER_ACTIVATION, WORKER_POLICY, WORKER_SETTINGS

    WORKER_SETTINGS = settings
    WORKER_GEOMETRY = Geometry()
    WORKER_LIBRARY = MaterialLibrary()

    # Match the density used by the transport's iron material.
    iron_density = WORKER_LIBRARY.model("iron").density
    WORKER_ACTIVATION = IronActivation(density=iron_density)

    WORKER_POLICY = EnergyPolicy(
        WORKER_ACTIVATION.minimum_mev,
        WORKER_ACTIVATION.maximum_mev,
    )

    source_maximum = min(20.0, WORKER_LIBRARY.maximum_mev)
    if source_maximum > WORKER_ACTIVATION.maximum_mev:
        raise ValueError(
            "Activation tables do not cover the source's maximum energy."
        )

    # Confirm that our depth coordinates match the existing door geometry.
    configuration = settings["configuration"]
    epsilon = 1e-6

    checks = [
        (IRON_INNER_X + epsilon, True),
        (IRON_OUTER_X - epsilon, True),
        (IRON_INNER_X - epsilon, False),
        (IRON_OUTER_X + epsilon, False),
    ]

    for x, should_be_iron in checks:
        is_iron = material_at(
            x, 0.0, WORKER_GEOMETRY, configuration
        ) == "iron"
        if is_iron != should_be_iron:
            raise ValueError(
                "Iron geometry does not match the assumed x=45..55 cm door."
            )


def score_activation(events, edges):
    """Return one complete source history's depth-bin production scores."""
    scores = np.zeros((len(PRODUCTS), len(edges) - 1))
    iron_path = np.zeros(len(edges) - 1)
    endpoint_segments = 0

    if not events or events[0]["event"] != "emission":
        raise ValueError("Invalid neutron event log.")

    previous = events[0]

    for event in events[1:]:
        flight_ended = event["event"] in (
            "collision", "boundary_crossing"
        )

        # A boundary event labels the destination material.
        # The previous event identifies the material traversed.
        if flight_ended and previous["region"] == "iron":
            length = float(event["distance_cm"])

            if length > 0:
                # Reconstruct the physical flight's start from its end.
                # This accounts for the existing boundary nudge.
                end_x = float(event["x_cm"])
                direction_x = float(previous["direction_x"])
                start_x = end_x - length * direction_x

                bin_lengths = lengths_in_bins(
                    start_x, end_x, length, edges
                )

                energy = float(previous["energy_MeV"])
                lookup_energy, endpoint_used = (
                    WORKER_POLICY.lookup_energy(energy)
                )
                endpoint_segments += int(endpoint_used)

                responses = WORKER_ACTIVATION.macroscopic(lookup_energy)

                for product_index, product in enumerate(PRODUCTS):
                    sigma = float(responses[product])
                    if not math.isfinite(sigma) or sigma < 0:
                        raise ValueError("Invalid activation response.")

                    # Unit-weight source and analog transport in this script.
                    scores[product_index] += sigma * bin_lengths

                iron_path += bin_lengths

        previous = event

    return scores, iron_path, endpoint_segments


def simulate_chunk(bounds):
    first, stop = bounds
    settings = WORKER_SETTINGS
    edges = np.asarray(settings["edges"], dtype=float)
    results = []

    for history_id in range(first, stop):
        rng = np.random.default_rng(
            np.random.SeedSequence([
                settings["seed"],
                settings["configuration_index"],
                history_id,
            ])
        )

        try:
            result = simulate_history(
                rng,
                WORKER_GEOMETRY,
                WORKER_LIBRARY,
                configuration=settings["configuration"],
                maximum_events=settings["maximum_events"],
            )

            scores, path, activation_endpoints = score_activation(
                result["events"], edges
            )

            results.append((
                history_id,
                scores,
                path,
                activation_endpoints,
                result["endpoint_lookups"],
            ))

        except Exception as error:
            raise RuntimeError(
                f"Configuration {settings['configuration']}, "
                f"history {history_id}: {type(error).__name__}: {error}"
            ) from error

    return results


def statistics(n, mean, m2, nonzero):
    variance = np.maximum(m2 / (n - 1), 0.0)
    se = np.sqrt(variance / n)

    rse = np.full_like(mean, np.nan)
    np.divide(se, np.abs(mean), out=rse, where=mean != 0)

    # All-zero observations do not establish zero uncertainty.
    se = np.where(nonzero > 0, se, np.nan)
    return se, rse


def run_configuration(args, configuration, results_dir):
    edges = np.linspace(IRON_INNER_X, IRON_OUTER_X, args.bins + 1)
    widths = np.diff(edges)

    settings = {
        "configuration": configuration,
        "configuration_index": list(MODERATOR_RADII).index(configuration),
        "seed": args.seed,
        "edges": edges.tolist(),
        "maximum_events": args.maximum_events,
    }

    stem = (
        f"iron_profile_{configuration}_bins{args.bins}"
        f"_n{args.n}_seed{args.seed}"
    )

    # Last column stores the whole-door score.
    # Its uncertainty must be calculated from whole-history totals,
    # because scores in different depth bins are correlated.
    shape = (len(PRODUCTS), args.bins + 1)
    mean = np.zeros(shape)
    m2 = np.zeros(shape)
    nonzero = np.zeros(shape, dtype=int)

    n = 0
    iron_histories = 0
    activation_endpoint_histories = 0
    transport_endpoint_histories = 0

    history_file = None
    history_writer = None

    if results_dir is not None:
        history_file = (results_dir / f"{stem}_histories.csv").open(
            "w", newline="", encoding="utf-8"
        )
        history_writer = csv.writer(history_file)

        header = ["history", "iron_path_cm"]
        for product in PRODUCTS:
            header.extend(
                f"{product}_bin{k + 1}" for k in range(args.bins)
            )
            header.append(f"{product}_total")
        history_writer.writerow(header)

    chunks = [
        (first, min(first + args.chunk_size, args.n + 1))
        for first in range(1, args.n + 1, args.chunk_size)
    ]

    start = time.perf_counter()
    last_report = start

    try:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=initialize_worker,
            initargs=(settings,),
        ) as executor:

            for batch in executor.map(simulate_chunk, chunks, chunksize=1):
                for history_id, scores, path, act_end, transport_end in batch:
                    n += 1
                    if history_id != n:
                        raise AssertionError("Unexpected history ordering.")

                    values = np.column_stack((
                        scores,
                        scores.sum(axis=1),
                    ))

                    # Welford update, including every zero-score history.
                    delta = values - mean
                    mean += delta / n
                    m2 += delta * (values - mean)
                    nonzero += values > 0

                    iron_histories += int(path.sum() > 0)
                    activation_endpoint_histories += int(act_end > 0)
                    transport_endpoint_histories += int(transport_end > 0)

                    if history_writer is not None:
                        history_writer.writerow([
                            history_id,
                            float(path.sum()),
                            *values.ravel().tolist(),
                        ])

                now = time.perf_counter()
                if now - last_report >= 5 or n == args.n:
                    if history_file is not None:
                        history_file.flush()
                    print(
                        f"[{configuration}] {n}/{args.n}; "
                        f"histories travelling in iron={iron_histories}; "
                        f"elapsed={now - start:.1f} s",
                        flush=True,
                    )
                    last_report = now

    except Exception as error:
        if results_dir is not None:
            (results_dir / f"{stem}_FAILED.txt").write_text(
                f"INCOMPLETE: {n}/{args.n} histories received\n"
                f"{type(error).__name__}: {error}\n",
                encoding="utf-8",
            )
        raise
    finally:
        if history_file is not None:
            history_file.close()

    elapsed = time.perf_counter() - start
    se, rse = statistics(n, mean, m2, nonzero)

    lines = [
        "Iron depth profile: selected radioactive-product production",
        f"Configuration: {configuration}",
        f"Source histories: {n}",
        f"Seed: {args.seed}",
        f"Workers: {args.workers}",
        "Source: isotropic; no splitting; unit weight",
        "Depth coordinate: x - 45 cm",
        "Iron extent: x=45 to 55 cm",
        f"Depth bins: {args.bins}",
        f"H/C thermal temperature: {TEMPERATURE_K:g} K",
        f"H/C thermal switching energy: {THERMAL_MAX_ENERGY_EV:g} eV",
        f"Histories travelling in iron: {iron_histories}",
        f"Histories using activation endpoint extrapolation: "
        f"{activation_endpoint_histories}",
        f"Histories using transport endpoint extrapolation: "
        f"{transport_endpoint_histories}",
        f"Wall time: {elapsed:.3f} s",
        "Bin scores: produced nuclei per original source neutron",
        "Uncertainties: estimated one-standard-error sampling uncertainties",
        "",
    ]

    profile_rows = []

    for p_index, product in enumerate(PRODUCTS):
        lines.extend([
            product,
            "Depth_cm | Production/source | Standard_error | RSE | Nonzero",
        ])

        for k in range(args.bins):
            left = edges[k] - IRON_INNER_X
            right = edges[k + 1] - IRON_INNER_X
            error_text = (
                f"{100 * rse[p_index, k]:.2f}%"
                if np.isfinite(rse[p_index, k])
                else "undetermined"
            )

            lines.append(
                f"{left:g}-{right:g} | {mean[p_index, k]:.6e} | "
                f"{se[p_index, k]:.6e} | {error_text} | "
                f"{nonzero[p_index, k]}"
            )

            profile_rows.append({
                "product": product,
                "depth_low_cm": left,
                "depth_high_cm": right,
                "mean_production_per_source": mean[p_index, k],
                "standard_error": se[p_index, k],
                "relative_standard_error": rse[p_index, k],
                "nonzero_source_histories": nonzero[p_index, k],
                "production_per_source_per_cm": (
                    mean[p_index, k] / widths[k]
                ),
                "standard_error_per_cm": (
                    se[p_index, k] / widths[k]
                ),
            })

        total_error = (
            f"{100 * rse[p_index, -1]:.2f}%"
            if np.isfinite(rse[p_index, -1])
            else "undetermined"
        )
        lines.extend([
            f"Whole-door production/source: {mean[p_index, -1]:.6e}",
            f"Whole-door standard error: {se[p_index, -1]:.6e}",
            f"Whole-door relative error: {total_error}",
            "",
        ])

    lines.extend([
        "No nonzero scores means uncertainty is undetermined, not zero.",
        "Profiles include only the three selected reaction products.",
        "These are production yields, not Bq or volume concentrations.",
        "The existing transport omits some reaction channels, including",
        "explicit Fe-56(n,p) collision sampling; production is a response",
        "evaluated on that approximate transport model.",
        "Single-level inelastic scattering and boundary nudges are retained.",
    ])

    summary = "\n".join(lines) + "\n"
    print(summary, flush=True)

    if results_dir is not None:
        (results_dir / f"{stem}_summary.txt").write_text(
            summary, encoding="utf-8"
        )

        with (results_dir / f"{stem}_profile.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(profile_rows[0]))
            writer.writeheader()
            writer.writerows(profile_rows)

        metadata = {
            **settings,
            "histories": n,
            "workers": args.workers,
            "wall_seconds": elapsed,
            "products": list(PRODUCTS),
            "estimator": "sampled path length",
            "source_sampling": "isotropic",
            "splitting": False,
        }
        (results_dir / f"{stem}_settings.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

        midpoints = 0.5 * (edges[:-1] + edges[1:]) - IRON_INNER_X
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

        for p_index, (product, ax) in enumerate(zip(PRODUCTS, axes)):
            values = mean[p_index, :-1] / widths
            errors = se[p_index, :-1] / widths
            observed = nonzero[p_index, :-1] > 0

            if np.any(observed):
                ax.errorbar(
                    midpoints[observed],
                    values[observed],
                    yerr=errors[observed],
                    xerr=widths[observed] / 2,
                    fmt="o",
                    capsize=3,
                    label="Estimate ± 1 SE",
                )

            if np.any(~observed):
                ax.scatter(
                    midpoints[~observed],
                    np.zeros(np.count_nonzero(~observed)),
                    marker="x",
                    color="red",
                    label="No contribution observed",
                )

            ax.set_title(product)
            ax.set_xlabel("Depth from inner iron face (cm)")
            ax.set_ylabel("Produced nuclei / source neutron / cm")
            ax.set_xlim(0, IRON_OUTER_X - IRON_INNER_X)
            ax.grid(alpha=0.25)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            ax.legend(fontsize=8)

        fig.suptitle(
            f"Selected iron production profiles — configuration {configuration}"
        )
        fig.tight_layout()
        fig.savefig(results_dir / f"{stem}_profile.png", dpi=250)
        plt.close(fig)

        failure_marker = results_dir / f"{stem}_FAILED.txt"
        if failure_marker.exists():
            failure_marker.unlink()


def main():
    parser = argparse.ArgumentParser(
        description="Compute selected iron production profiles from neutron paths."
    )
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--bins", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--maximum-events", type=int, default=100_000)
    parser.add_argument(
        "--spheres", nargs="+",
        choices=list(MODERATOR_RADII),
        default=["bare", "30"],
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if args.n < 2 or args.seed < 0:
        parser.error("--n must be >= 2 and --seed must be nonnegative.")
    if not 1 <= args.workers <= 61:
        parser.error("--workers must be between 1 and 61.")
    if args.bins < 1 or args.chunk_size < 1 or args.maximum_events < 1:
        parser.error("Bins, chunk size, and event limit must be positive.")

    check_binning()

    results_dir = None
    if args.save_results:
        results_dir = PROJECT_DIR / "results" / "activation"
        results_dir.mkdir(parents=True, exist_ok=True)

    for configuration in dict.fromkeys(args.spheres):
        run_configuration(args, configuration, results_dir)

    if results_dir is not None:
        print(f"Results saved in {results_dir}")


if __name__ == "__main__":
    mp.freeze_support()
    main()