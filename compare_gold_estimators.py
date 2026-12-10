import argparse
import csv
import math
from pathlib import Path

import numpy as np

from geometry import Geometry, MODERATOR_RADII
from materials import MaterialLibrary
from energy_policy import EnergyPolicy
from neutron_history import simulate_history
from scattering import TEMPERATURE_K, THERMAL_MAX_ENERGY_EV


PROJECT_DIR = Path(__file__).resolve().parent


class HistoryStatistics:
    """Statistics of independent source-history scores, including zeros."""

    def __init__(self):
        self.n = 0
        self.nonzero = 0
        self.mean = 0.0
        self.m2 = 0.0

    def add(self, score):
        score = float(score)
        if not math.isfinite(score):
            raise ValueError("A score must be finite.")

        self.n += 1
        self.nonzero += int(score != 0.0)

        delta = score - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (score - self.mean)

    @property
    def standard_error(self):
        if self.n < 2:
            return math.nan
        variance = max(0.0, self.m2 / (self.n - 1))
        return math.sqrt(variance / self.n)

    @property
    def relative_error(self):
        if self.mean <= 0.0:
            return None
        return self.standard_error / self.mean


def gold_track_length_score(events, library):
    """Calculate gold capture track-length score from one history log.

    A collision/boundary row records the flight just completed.
    Its STARTING region and energy come from the preceding event.

    In particular, a boundary row labels the destination material,
    which must not be used to identify the traversed material.

    The transport's existing 1e-8 cm boundary nudges are not included
    in the logged flight distances and therefore are not scored.
    """
    if not events or events[0]["event"] != "emission":
        raise ValueError("Expected an event log starting with emission.")

    policy = EnergyPolicy(library.minimum_mev, library.maximum_mev)
    previous = events[0]

    score = 0.0
    gold_length_cm = 0.0
    gold_segments = 0

    for event in events[1:]:
        event_name = event["event"]

        if event_name in ("collision", "boundary_crossing"):
            distance = float(event["distance_cm"])

            if not math.isfinite(distance) or distance < 0:
                raise ValueError("Invalid flight distance in event log.")

            if previous["region"] == "gold" and distance > 0.0:
                physical_energy = float(previous["energy_MeV"])
                lookup_energy, _ = policy.lookup_energy(physical_energy)

                # Exactly the same material data and energy policy
                # as the current transport model.
                channels = library.macroscopic("gold", lookup_energy)
                sigma_capture = float(channels["radiative_capture"])

                if not math.isfinite(sigma_capture) or sigma_capture < 0:
                    raise ValueError("Invalid gold capture cross section.")

                score += sigma_capture * distance
                gold_length_cm += distance
                gold_segments += 1

        # after_scattering updates the energy for the next flight;
        # boundary_crossing updates the region for the next flight.
        previous = event

    return score, gold_length_cm, gold_segments


def append_score_summary(lines, name, tally, relative_goal):
    lines.extend([
        name,
        f"  Source histories: {tally.n}",
        f"  Nonzero histories: {tally.nonzero}",
        f"  Mean per source neutron: {tally.mean:.8e}",
    ])

    if tally.nonzero == 0:
        lines.extend([
            "  No nonzero scores observed.",
            "  Relative uncertainty: undetermined",
            "  Precision goal met: False",
        ])
    else:
        rse = tally.relative_error
        lines.extend([
            f"  Estimated standard error: {tally.standard_error:.8e}",
            f"  Relative standard error: {100.0 * rse:.3f}%",
            "  Precision goal met: "
            f"{rse <= relative_goal and tally.nonzero >= 2}",
        ])
        if tally.nonzero < 30:
            lines.append(
                "  Few scoring histories: uncertainty estimate is provisional."
            )

    lines.append("")


def run_configuration(
    geometry,
    library,
    configuration,
    n,
    seed,
    maximum_events,
    progress_every,
    relative_goal,
    results_dir,
):
    binary = HistoryStatistics()
    track = HistoryStatistics()
    detector = HistoryStatistics()

    # Paired differences account for the correlation between estimators.
    difference = HistoryStatistics()

    escaped = 0
    absorbed = 0
    histories_with_gold_length = 0
    endpoint_histories = 0

    configuration_index = list(MODERATOR_RADII).index(configuration)
    stem = f"gold_estimators_{configuration}_n{n}_seed{seed}"

    file = None
    writer = None

    if results_dir is not None:
        file = (results_dir / f"{stem}_histories.csv").open(
            "w", newline="", encoding="utf-8"
        )
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "history",
                "configuration",
                "termination",
                "gold_binary",
                "gold_track_length",
                "track_minus_binary",
                "gold_path_cm",
                "gold_segments",
                "detector_count",
                "endpoint_lookups",
            ],
        )
        writer.writeheader()

    try:
        for history_id in range(1, n + 1):
            # Same construction as check_low_energy_histories.py.
            # With unchanged modules and seed, this reproduces its histories.
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [seed, configuration_index, history_id]
                )
            )

            result = simulate_history(
                rng,
                geometry,
                library,
                configuration=configuration,
                maximum_events=maximum_events,
            )

            track_score, gold_length, segments = gold_track_length_score(
                result["events"], library
            )
            binary_score = float(result["target_capture"])
            detector_score = float(result["detector_count"])

            if binary_score not in (0.0, 1.0):
                raise ValueError("Expected a binary gold-capture score.")
            if track_score < 0 or detector_score < 0:
                raise ValueError("Response scores must be nonnegative.")

            termination = result["termination"]
            if termination == "escape":
                escaped += 1
            elif termination == "absorption":
                absorbed += 1
            else:
                raise ValueError(f"Unexpected termination: {termination}")

            binary.add(binary_score)
            track.add(track_score)
            detector.add(detector_score)
            difference.add(track_score - binary_score)

            histories_with_gold_length += int(gold_length > 0)
            endpoint_histories += int(result["endpoint_lookups"] > 0)

            if writer is not None:
                writer.writerow({
                    "history": history_id,
                    "configuration": configuration,
                    "termination": termination,
                    "gold_binary": binary_score,
                    "gold_track_length": track_score,
                    "track_minus_binary": track_score - binary_score,
                    "gold_path_cm": gold_length,
                    "gold_segments": segments,
                    "detector_count": detector_score,
                    "endpoint_lookups": result["endpoint_lookups"],
                })

            # Detailed events are not retained across histories.
            del result

            if history_id % progress_every == 0 or history_id == n:
                if file is not None:
                    file.flush()
                print(
                    f"[{configuration}] {history_id}/{n}; "
                    f"gold-path histories={histories_with_gold_length}; "
                    f"captures={binary.nonzero}",
                    flush=True,
                )

    except Exception as error:
        message = (
            f"INCOMPLETE RUN: configuration={configuration}, seed={seed}\n"
            f"Failure while processing history {history_id}\n"
            f"{type(error).__name__}: {error}\n"
            "Do not interpret the partial CSV as a completed batch.\n"
        )
        if results_dir is not None:
            (results_dir / f"{stem}_FAILED.txt").write_text(
                message, encoding="utf-8"
            )
        raise RuntimeError(message) from error
    finally:
        if file is not None:
            file.close()

    lines = [
        "Gold estimator comparison",
        f"Configuration: {configuration}",
        f"Completed histories: {n}",
        f"Seed: {seed}",
        f"H/C thermal temperature: {TEMPERATURE_K:g} K",
        f"H/C thermal switching energy: {THERMAL_MAX_ENERGY_EV:g} eV",
        "Particle statistical weight: 1",
        f"Relative standard-error goal: {100 * relative_goal:g}%",
        f"Histories with positive path length in gold: "
        f"{histories_with_gold_length}",
        f"Histories using endpoint extrapolation: {endpoint_histories}",
        f"Escaped: {escaped}",
        f"Absorbed: {absorbed}",
        "",
    ]

    append_score_summary(lines, "Gold: binary capture", binary, relative_goal)
    append_score_summary(lines, "Gold: track length", track, relative_goal)
    append_score_summary(lines, "Detector expected count", detector, relative_goal)

    lines.extend([
        "Paired comparison: track length minus binary",
        f"  Mean difference: {difference.mean:.8e}",
    ])
    if histories_with_gold_length == 0:
        lines.append("  No gold paths: estimator agreement cannot be assessed.")
    else:
        lines.append(
            f"  Estimated standard error of difference: "
            f"{difference.standard_error:.8e}"
        )
        if histories_with_gold_length < 30:
            lines.append("  Too few gold-path histories for a strong comparison.")

    if binary.standard_error > 0 and track.standard_error > 0:
        variance_ratio = (
            binary.standard_error / track.standard_error
        ) ** 2
        lines.extend([
            "",
            f"Observed variance ratio, binary / track: {variance_ratio:.5g}",
            "A ratio above 1 favours the track-length estimator.",
            "With few scoring histories, this ratio is unstable.",
        ])

    lines.extend([
        "",
        "Track scoring uses logged physical flights only.",
        "The existing boundary nudges remain omitted and need sensitivity checks.",
        "Sampling uncertainties do not include modelling error.",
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
        description="Compare binary and track-length gold capture estimators."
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
            geometry,
            library,
            configuration,
            args.n,
            args.seed,
            args.maximum_events,
            args.progress_every,
            args.relative_goal,
            results_dir,
        )
        print("\n" + summary, flush=True)

    if results_dir is not None:
        print(f"Results saved in {results_dir}")


if __name__ == "__main__":
    main()