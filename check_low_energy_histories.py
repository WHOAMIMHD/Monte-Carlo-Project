import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np

from geometry import Geometry, MODERATOR_RADII
from materials import MaterialLibrary
from neutron_history import simulate_history


def fraction_statistics(successes, count):
    """Fraction, estimated standard error, and 95% Wilson interval."""
    if count <= 0:
        raise ValueError("At least one history is required.")

    p = successes / count
    standard_error = math.sqrt(p * (1.0 - p) / count)

    z = 1.959963984540054
    denominator = 1.0 + z * z / count
    centre = (p + z * z / (2.0 * count)) / denominator
    half_width = (
        z
        * math.sqrt(
            p * (1.0 - p) / count
            + z * z / (4.0 * count * count)
        )
        / denominator
    )

    return {
        "fraction": p,
        "standard_error": standard_error,
        "lower_95": max(0.0, centre - half_width),
        "upper_95": min(1.0, centre + half_width),
    }


def format_fraction(label, successes, count):
    stats = fraction_statistics(successes, count)
    return [
        f"{label}: {successes} / {count}",
        f"  Percentage: {100.0 * stats['fraction']:.6f}%",
        "  Estimated standard error: "
        f"{100.0 * stats['standard_error']:.6f} percentage points",
        "  95% Wilson interval: "
        f"[{100.0 * stats['lower_95']:.6f}%, "
        f"{100.0 * stats['upper_95']:.6f}%]",
    ]


def run_configuration(
    geometry,
    library,
    configuration,
    n_histories,
    seed,
    maximum_events,
    progress_every,
    results_dir=None,
):
    minimum_mev = float(library.minimum_mev)

    # Stable configuration-specific streams, independent of which
    # configurations are requested or their order.
    configuration_index = list(MODERATOR_RADII).index(configuration)

    below_count = 0
    endpoint_history_count = 0
    endpoint_evaluation_count = 0
    smallest_energy = math.inf
    termination_counts = Counter()
    absorption_counts = Counter()
    first_below_regions = Counter()

    csv_file = None
    writer = None

    stem = (
        f"low_energy_{configuration}_n{n_histories}_seed{seed}"
    )

    if results_dir is not None:
        csv_file = (results_dir / f"{stem}_histories.csv").open(
            "w", newline="", encoding="utf-8"
        )
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "history",
                "configuration",
                "termination",
                "minimum_energy_MeV",
                "ever_below_minimum",
                "endpoint_lookup_used",
                "endpoint_lookup_evaluations",
                "first_below_region",
                "absorption_region",
                "absorption_reaction",
                "target_capture",
                "detector_count",
                "logged_events",
            ],
        )
        writer.writeheader()

    try:
        for history_id in range(1, n_histories + 1):
            # Each history can be reproduced independently using
            # this same seed construction.
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [seed, configuration_index, history_id]
                )
            )

            try:
                result = simulate_history(
                    rng,
                    geometry,
                    library,
                    configuration=configuration,
                    maximum_events=maximum_events,
                )
            except Exception as error:
                message = (
                    f"Stopped: configuration={configuration}, "
                    f"history={history_id}, seed={seed}.\n"
                    f"Completed histories before failure: {history_id - 1}\n"
                    f"Error: {type(error).__name__}: {error}\n"
                    "This run is incomplete. Do not treat its partial "
                    "CSV as a completed batch.\n"
                )
                if results_dir is not None:
                    (results_dir / f"{stem}_FAILED.txt").write_text(
                        message, encoding="utf-8"
                    )
                raise RuntimeError(message) from error

            events = result["events"]
            if not events:
                raise RuntimeError("History returned an empty event log.")

            energies = [
                float(event["energy_MeV"]) for event in events
            ]
            if any(
                not math.isfinite(energy) or energy <= 0.0
                for energy in energies
            ):
                raise RuntimeError(
                    f"Invalid logged energy in history {history_id}."
                )

            minimum_energy = min(energies)
            ever_below = minimum_energy < minimum_mev
            endpoint_evaluations = int(result["endpoint_lookups"])
            endpoint_used = endpoint_evaluations > 0

            first_below_region = ""
            if ever_below:
                first_below_region = next(
                    event["region"]
                    for event in events
                    if float(event["energy_MeV"]) < minimum_mev
                )
                first_below_regions[first_below_region] += 1

            termination = result["termination"]
            if termination not in ("absorption", "escape"):
                raise RuntimeError(
                    f"Unexpected termination: {termination!r}"
                )

            absorption_region = ""
            absorption_reaction = ""
            if termination == "absorption":
                final_event = events[-1]
                if final_event["event"] != "absorption":
                    raise RuntimeError(
                        "Absorbed history lacks a final absorption event."
                    )
                absorption_region = final_event["region"]
                absorption_reaction = final_event["reaction"]
                absorption_counts[
                    (absorption_region, absorption_reaction)
                ] += 1

            below_count += int(ever_below)
            endpoint_history_count += int(endpoint_used)
            endpoint_evaluation_count += endpoint_evaluations
            smallest_energy = min(smallest_energy, minimum_energy)
            termination_counts[termination] += 1

            if writer is not None:
                writer.writerow({
                    "history": history_id,
                    "configuration": configuration,
                    "termination": termination,
                    "minimum_energy_MeV": minimum_energy,
                    "ever_below_minimum": int(ever_below),
                    "endpoint_lookup_used": int(endpoint_used),
                    "endpoint_lookup_evaluations": endpoint_evaluations,
                    "first_below_region": first_below_region,
                    "absorption_region": absorption_region,
                    "absorption_reaction": absorption_reaction,
                    "target_capture": result["target_capture"],
                    "detector_count": result["detector_count"],
                    "logged_events": len(events),
                })

            # Release the detailed log before the next history.
            del events, result, energies

            if (
                history_id % progress_every == 0
                or history_id == n_histories
            ):
                if csv_file is not None:
                    csv_file.flush()
                print(
                    f"[{configuration}] {history_id}/{n_histories}; "
                    f"ever below: {100.0 * below_count / history_id:.3f}%; "
                    "endpoint used: "
                    f"{100.0 * endpoint_history_count / history_id:.3f}%",
                    flush=True,
                )
    finally:
        if csv_file is not None:
            csv_file.close()

    lines = [
        f"Configuration: {configuration}",
        f"Completed histories: {n_histories}",
        f"Base seed: {seed}",
        f"Cross-section minimum: {minimum_mev:.10g} MeV",
        f"Cross-section minimum: {minimum_mev * 1e6:.10g} eV",
        "",
    ]

    lines.extend(format_fraction(
        "Histories ever below the minimum",
        below_count,
        n_histories,
    ))
    lines.append("")
    lines.extend(format_fraction(
        "Histories using endpoint extrapolation",
        endpoint_history_count,
        n_histories,
    ))

    lines.extend([
        "",
        f"Total endpoint lookup evaluations: {endpoint_evaluation_count}",
        f"Smallest recorded energy: {smallest_energy:.8e} MeV",
        f"Escaped histories: {termination_counts['escape']}",
        f"Absorbed histories: {termination_counts['absorption']}",
        "",
        "First region where energy fell below the minimum:",
    ])

    if first_below_regions:
        for region, count in sorted(first_below_regions.items()):
            lines.append(f"  {region}: {count}")
    else:
        lines.append("  None")

    lines.append("")
    lines.append("Absorption outcomes:")
    if absorption_counts:
        for (region, reaction), count in sorted(absorption_counts.items()):
            lines.append(f"  {region}, {reaction}: {count}")
    else:
        lines.append("  None")

    summary = "\n".join(lines) + "\n"

    if results_dir is not None:
        (results_dir / f"{stem}_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        # Remove a stale failure marker only after a successful rerun.
        failure_marker = results_dir / f"{stem}_FAILED.txt"
        if failure_marker.exists():
            failure_marker.unlink()

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Measure histories affected by low-energy extrapolation."
    )
    parser.add_argument(
        "--n", type=int, default=10_000,
        help="Number of histories per configuration.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--spheres",
        nargs="+",
        choices=list(MODERATOR_RADII),
        default=["bare", "30"],
    )
    parser.add_argument("--maximum-events", type=int, default=100_000)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if args.n < 2:
        parser.error("--n must be at least 2.")
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")
    if args.maximum_events < 1:
        parser.error("--maximum-events must be positive.")
    if args.progress_every < 1:
        parser.error("--progress-every must be positive.")

    configurations = list(dict.fromkeys(args.spheres))

    print(
        "Using the currently installed neutron_history and collision modules.\n"
        "For the stationary baseline, keep thermal scattering disconnected.",
        flush=True,
    )

    geometry = Geometry()
    library = MaterialLibrary()

    results_dir = None
    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "transport"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

    for configuration in configurations:
        summary = run_configuration(
            geometry=geometry,
            library=library,
            configuration=configuration,
            n_histories=args.n,
            seed=args.seed,
            maximum_events=args.maximum_events,
            progress_every=args.progress_every,
            results_dir=results_dir,
        )
        print("\n" + summary, flush=True)

    if results_dir is not None:
        print(f"Results saved in {results_dir}")


if __name__ == "__main__":
    main()