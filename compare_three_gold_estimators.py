import argparse
import csv
import math
from pathlib import Path

import numpy as np

from geometry import Geometry, MODERATOR_RADII
from materials import MaterialLibrary
from energy_policy import EnergyPolicy
from boundary_tracking import next_boundary
from neutron_history import simulate_history
from scattering import TEMPERATURE_K, THERMAL_MAX_ENERGY_EV

from compare_gold_estimators import (
    HistoryStatistics,
    append_score_summary,
    gold_track_length_score,
)


PROJECT_DIR = Path(__file__).resolve().parent

# Must match the boundary displacement in neutron_history.py.
BOUNDARY_NUDGE_CM = 1e-8


def gold_probability_score(events, geometry, library, configuration):
    """Sum expected next-flight capture contributions inside gold.

    Reconstruct each flight's starting state from the event log.
    The boundary distance is recomputed without drawing random numbers.
    """
    if not events or events[0]["event"] != "emission":
        raise ValueError("Expected an event log starting with emission.")

    policy = EnergyPolicy(library.minimum_mev, library.maximum_mev)
    previous = events[0]
    score = 0.0
    gold_flights = 0

    for event in events[1:]:
        is_flight_end = event["event"] in (
            "collision", "boundary_crossing"
        )

        if is_flight_end and previous["region"] == "gold":
            position = np.array([
                previous["x_cm"],
                previous["y_cm"],
                previous["z_cm"],
            ], dtype=float)

            direction = np.array([
                previous["direction_x"],
                previous["direction_y"],
                previous["direction_z"],
            ], dtype=float)

            # Boundary events are recorded before the transport nudge.
            # Reproduce the actual starting position of the next flight.
            if previous["event"] == "boundary_crossing":
                position = position + BOUNDARY_NUDGE_CM * direction

            energy = float(previous["energy_MeV"])
            lookup_energy, _ = policy.lookup_energy(energy)
            channels = library.macroscopic("gold", lookup_energy)

            sigma_capture = float(channels["radiative_capture"])
            sigma_total = float(sum(channels.values()))

            if (
                not math.isfinite(sigma_total)
                or not math.isfinite(sigma_capture)
                or sigma_total <= 0
                or not 0 <= sigma_capture <= sigma_total
            ):
                raise ValueError("Invalid gold cross sections.")

            boundary = next_boundary(
                position, direction, geometry, configuration
            )

            if boundary is None:
                # An exactly axial direction can remain within an
                # infinite gold cylinder indefinitely.
                distance = math.inf
            else:
                if boundary.material_before != "gold":
                    raise RuntimeError(
                        "Reconstructed gold flight starts in a different "
                        f"region: {boundary.material_before}"
                    )
                distance = float(boundary.distance)

                if not math.isfinite(distance) or distance <= 0:
                    raise ValueError("Invalid distance to gold boundary.")

            if math.isinf(distance):
                collision_probability = 1.0
            else:
                # Stable evaluation of 1 - exp(-Sigma_t * d).
                collision_probability = -math.expm1(
                    -sigma_total * distance
                )

            contribution = (
                sigma_capture / sigma_total
            ) * collision_probability

            score += contribution
            gold_flights += 1

        previous = event

    return score, gold_flights


def run_configuration(args, geometry, library, configuration, results_dir):
    tallies = {
        "binary": HistoryStatistics(),
        "track_length": HistoryStatistics(),
        "flight_probability": HistoryStatistics(),
        "detector": HistoryStatistics(),
    }

    pairs = [
        ("track_length", "binary"),
        ("flight_probability", "binary"),
        ("flight_probability", "track_length"),
    ]
    differences = {
        pair: HistoryStatistics() for pair in pairs
    }

    config_index = list(MODERATOR_RADII).index(configuration)
    stem = (
        f"three_gold_estimators_{configuration}"
        f"_n{args.n}_seed{args.seed}"
    )

    visits = 0
    escaped = 0
    absorbed = 0
    endpoint_histories = 0
    csv_file = None
    writer = None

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
                "binary",
                "track_length",
                "flight_probability",
                "detector",
                "gold_path_cm",
                "gold_flights",
                "endpoint_lookups",
            ],
        )
        writer.writeheader()

    try:
        for history_id in range(1, args.n + 1):
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [args.seed, config_index, history_id]
                )
            )

            result = simulate_history(
                rng,
                geometry,
                library,
                configuration=configuration,
                maximum_events=args.maximum_events,
            )

            track, gold_length, _ = gold_track_length_score(
                result["events"], library
            )

            probability, flights = gold_probability_score(
                result["events"], geometry, library, configuration
            )

            scores = {
                "binary": float(result["target_capture"]),
                "track_length": float(track),
                "flight_probability": float(probability),
                "detector": float(result["detector_count"]),
            }

            if scores["binary"] not in (0.0, 1.0):
                raise ValueError("Expected a binary actual-capture score.")

            for name, value in scores.items():
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid {name} score: {value}")
                tallies[name].add(value)

            for pair, tally in differences.items():
                first, second = pair
                tally.add(scores[first] - scores[second])

            termination = result["termination"]
            if termination == "escape":
                escaped += 1
            elif termination == "absorption":
                absorbed += 1
            else:
                raise ValueError(f"Unexpected termination: {termination}")

            visits += int(gold_length > 0)
            endpoint_histories += int(result["endpoint_lookups"] > 0)

            if writer is not None:
                writer.writerow({
                    "history": history_id,
                    "configuration": configuration,
                    "termination": termination,
                    **scores,
                    "gold_path_cm": gold_length,
                    "gold_flights": flights,
                    "endpoint_lookups": result["endpoint_lookups"],
                })

            del result

            if (
                history_id % args.progress_every == 0
                or history_id == args.n
            ):
                if csv_file is not None:
                    csv_file.flush()
                print(
                    f"[{configuration}] {history_id}/{args.n}; "
                    f"gold-path histories={visits}; "
                    f"actual captures={tallies['binary'].nonzero}",
                    flush=True,
                )

    except Exception as error:
        message = (
            f"INCOMPLETE RUN: configuration={configuration}, "
            f"seed={args.seed}, history={history_id}\n"
            f"{type(error).__name__}: {error}\n"
            "Do not interpret the partial CSV as a completed batch.\n"
        )
        if results_dir is not None:
            (results_dir / f"{stem}_FAILED.txt").write_text(
                message, encoding="utf-8"
            )
        raise RuntimeError(message) from error
    finally:
        if csv_file is not None:
            csv_file.close()

    lines = [
        "Three gold estimator comparison",
        f"Configuration: {configuration}",
        f"Completed histories: {args.n}",
        f"Seed: {args.seed}",
        f"H/C thermal temperature: {TEMPERATURE_K:g} K",
        f"H/C switching energy: {THERMAL_MAX_ENERGY_EV:g} eV",
        "Particle statistical weight: 1",
        f"Histories with positive gold path: {visits}",
        f"Histories using endpoint extrapolation: {endpoint_histories}",
        f"Escaped: {escaped}",
        f"Absorbed: {absorbed}",
        "",
    ]

    for name, tally in tallies.items():
        append_score_summary(
            lines, name, tally, args.relative_goal
        )

    lines.append("Paired estimator differences:")
    for (first, second), tally in differences.items():
        lines.extend([
            f"  {first} minus {second}",
            f"    Mean difference: {tally.mean:.8e}",
            f"    Estimated SE of difference: {tally.standard_error:.8e}",
        ])

    lines.extend(["", "Observed variance ratios:"])

    for first, second in pairs:
        first_se = tallies[first].standard_error
        second_se = tallies[second].standard_error

        if first_se > 0 and second_se > 0:
            ratio = (second_se / first_se) ** 2
            lines.append(
                f"  {second} / {first}: {ratio:.6g} "
                f"(above 1 favours {first})"
            )
        else:
            lines.append(
                f"  {second} / {first}: not informative "
                "because an estimated variance is zero"
            )

    lines.extend([
        "",
        "Few scoring histories make variance comparisons unstable.",
        "All three gold scores estimate the same expected capture count",
        "under the current transport model.",
        "The probability score may exceed 1 when summed over many flights;",
        "it is not a single-history capture probability.",
        "Boundary nudges remain omitted from physical flight scoring.",
        "Sampling errors exclude modelling errors.",
    ])

    summary = "\n".join(lines) + "\n"

    if results_dir is not None:
        (results_dir / f"{stem}_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        failure_marker = results_dir / f"{stem}_FAILED.txt"
        if failure_marker.exists():
            failure_marker.unlink()

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Compare three gold estimators on identical histories."
    )
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument(
        "--spheres",
        nargs="+",
        choices=list(MODERATOR_RADII),
        default=["bare", "30"],
    )
    parser.add_argument("--maximum-events", type=int, default=100_000)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--relative-goal", type=float, default=0.15)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if args.n < 2:
        parser.error("--n must be at least 2.")
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")
    if args.maximum_events < 1 or args.progress_every < 1:
        parser.error("Event limit and progress interval must be positive.")
    if not math.isfinite(args.relative_goal) or not (
        0 < args.relative_goal < 1
    ):
        parser.error("--relative-goal must be between 0 and 1.")

    geometry = Geometry()
    library = MaterialLibrary()

    results_dir = None
    if args.save_results:
        results_dir = PROJECT_DIR / "results" / "transport"
        results_dir.mkdir(parents=True, exist_ok=True)

    for configuration in dict.fromkeys(args.spheres):
        summary = run_configuration(
            args, geometry, library, configuration, results_dir
        )
        print("\n" + summary, flush=True)

    if results_dir is not None:
        print(f"Results saved in {results_dir}")


if __name__ == "__main__":
    main()