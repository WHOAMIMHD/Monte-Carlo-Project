import argparse
import csv
import math
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results" / "transport"


class ScoreStatistics:
    """Online statistics with one score per source history, including zeros."""

    def __init__(self):
        self.count = 0
        self.nonzero = 0
        self.mean = 0.0
        self.m2 = 0.0

    def add(self, score):
        if not math.isfinite(score) or score < 0:
            raise ValueError("Scores must be finite and nonnegative.")

        self.count += 1
        self.nonzero += int(score > 0)

        delta = score - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (score - self.mean)

    def report(self, relative_goal):
        if self.count < 2:
            raise ValueError("At least two histories are required.")

        variance = max(0.0, self.m2 / (self.count - 1))
        standard_error = math.sqrt(variance / self.count)

        # All-zero observations do not establish a zero true response.
        relative_error = (
            standard_error / self.mean
            if self.mean > 0
            else None
        )

        projected_total = None
        if relative_error is not None and variance > 0:
            projected_total = max(
                self.count,
                math.ceil(
                    self.count * (relative_error / relative_goal) ** 2
                ),
            )

        return {
            "histories": self.count,
            "nonzero_histories": self.nonzero,
            "mean_per_source": self.mean,
            "sample_standard_error": standard_error,
            "relative_standard_error": relative_error,
            "precision_goal_met": (
                relative_error is not None
                and relative_error <= relative_goal
                and self.nonzero >= 2
            ),
            "rough_projected_total_histories": projected_total,
        }


def analyze_file(path, expected_count, expected_configuration, relative_goal):
    tallies = {
        "gold_capture": ScoreStatistics(),
        "detector_expected_count": ScoreStatistics(),
    }

    required = {
        "history",
        "configuration",
        "termination",
        "target_capture",
        "detector_count",
    }

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"{path.name}: required columns are missing.")

        count = 0
        for line_number, row in enumerate(reader, start=2):
            count += 1

            if int(row["history"]) != count:
                raise ValueError(
                    f"{path.name}, line {line_number}: "
                    "history numbers must start at 1 and be consecutive."
                )

            if row["configuration"] != expected_configuration:
                raise ValueError(
                    f"{path.name}: unexpected configuration."
                )

            if row["termination"] not in ("absorption", "escape"):
                raise ValueError(
                    f"{path.name}, line {line_number}: incomplete history."
                )

            gold_score = float(row["target_capture"])
            detector_score = float(row["detector_count"])

            # These checks correspond to our present unit-weight model:
            # at most one gold capture and one detector score per history.
            if gold_score not in (0.0, 1.0):
                raise ValueError(
                    f"{path.name}: gold score must be 0 or 1."
                )
            if not math.isfinite(detector_score) or not (
                0.0 <= detector_score <= 0.9 + 1e-12
            ):
                raise ValueError(
                    f"{path.name}: invalid detector score."
                )

            tallies["gold_capture"].add(gold_score)
            tallies["detector_expected_count"].add(detector_score)

    if count != expected_count:
        raise ValueError(
            f"{path.name}: expected {expected_count} completed histories, "
            f"found {count}. Do not analyze an incomplete batch."
        )

    return {
        name: tally.report(relative_goal)
        for name, tally in tallies.items()
    }


def main():
    parser = argparse.ArgumentParser(
        description="Analyze saved gold and detector history scores."
    )
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--spheres", nargs="+", default=["bare", "30"])
    parser.add_argument(
        "--relative-goal", type=float, default=0.15,
        help="Target relative standard error; default 0.15 means 15%%.",
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if args.n < 2:
        parser.error("--n must be at least 2.")
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")
    if not math.isfinite(args.relative_goal) or not (
        0 < args.relative_goal < 1
    ):
        parser.error("--relative-goal must be between 0 and 1.")

    configurations = list(dict.fromkeys(args.spheres))
    allowed = {"bare", "7", "12", "17", "30"}
    if any(configuration not in allowed for configuration in configurations):
        parser.error("--spheres must use bare, 7, 12, 17, or 30.")

    lines = [
        "Transport score analysis",
        "All source histories are included, including zero scores.",
        f"Input batch seed: {args.seed}",
        f"Histories per configuration: {args.n}",
        f"Relative standard-error goal: {100 * args.relative_goal:g}%",
        "Uncertainties describe sampling error, not modelling error.",
        "",
    ]
    output_rows = []

    for configuration in configurations:
        stem = (
            f"low_energy_{configuration}_n{args.n}_seed{args.seed}"
        )
        path = RESULTS_DIR / f"{stem}_histories.csv"
        failure_path = RESULTS_DIR / f"{stem}_FAILED.txt"

        if failure_path.exists():
            raise RuntimeError(
                f"Failure marker exists: {failure_path}. "
                "Resolve the failed batch before analysis."
            )
        if not path.is_file():
            raise FileNotFoundError(f"Cannot find input file: {path}")

        statistics = analyze_file(
            path,
            expected_count=args.n,
            expected_configuration=configuration,
            relative_goal=args.relative_goal,
        )

        lines.extend([
            f"Configuration: {configuration}",
            f"Input: {path.name}",
            "",
        ])

        for name, values in statistics.items():
            mean = values["mean_per_source"]
            se = values["sample_standard_error"]
            rse = values["relative_standard_error"]
            nonzero = values["nonzero_histories"]
            projected = values["rough_projected_total_histories"]

            lines.extend([
                name,
                f"  Source histories: {values['histories']}",
                f"  Nonzero-score histories: {nonzero}",
                f"  Mean score per source neutron: {mean:.8e}",
            ])

            if rse is None:
                lines.extend([
                    "  No nonzero scores observed.",
                    "  Relative uncertainty: undetermined",
                    "  The true mean is not established to be zero.",
                    "  Precision goal met: False",
                    "  Required history count cannot be estimated "
                    "from these zero scores.",
                ])
            else:
                lines.extend([
                    f"  Estimated standard error: {se:.8e}",
                    f"  Relative standard error: {100 * rse:.3f}%",
                    "  Precision goal met: "
                    f"{values['precision_goal_met']}",
                ])

                if projected is not None:
                    lines.append(
                        "  Rough projected TOTAL histories for goal: "
                        f"{projected:,}"
                    )

                if nonzero < 30:
                    lines.append(
                        "  Few scoring histories: uncertainty and run-size "
                        "estimates are provisional."
                    )

            lines.append("")

            output_rows.append({
                "configuration": configuration,
                "score": name,
                "input_file": path.name,
                **values,
            })

    lines.extend([
        "Projected history counts assume the same model and",
        "approximately unchanged variance, with error scaling as 1/sqrt(N).",
        "They are planning estimates, not guaranteed stopping counts.",
    ])

    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        configuration_label = "_".join(configurations)
        output_stem = (
            f"score_analysis_{configuration_label}"
            f"_n{args.n}_seed{args.seed}"
        )

        (RESULTS_DIR / f"{output_stem}.txt").write_text(
            summary, encoding="utf-8"
        )
        with (RESULTS_DIR / f"{output_stem}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=list(output_rows[0])
            )
            writer.writeheader()
            writer.writerows(output_rows)

        print(f"Results saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()