import argparse
from pathlib import Path

import numpy as np


class HistoryTally:
    """Accumulate one total score per independent source history.

    Uses an incremental mean and variance calculation.
    Call add(0.0) for histories with no contribution.
    """

    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.sum_squared_deviations = 0.0
        self.nonzero_histories = 0

    def add(self, score):
        """Add the complete score of one source history."""
        score = float(score)

        if not np.isfinite(score) or score < 0:
            raise ValueError("Scores must be finite and nonnegative.")

        self.n += 1
        self.nonzero_histories += int(score > 0)

        difference = score - self.mean
        self.mean += difference / self.n

        self.sum_squared_deviations += (
            difference * (score - self.mean)
        )

    def statistics(self):
        """Return the mean and estimated Monte Carlo uncertainty."""
        if self.n < 2:
            raise ValueError("At least two source histories are required.")

        variance = max(
            self.sum_squared_deviations / (self.n - 1),
            0.0,
        )
        standard_error = np.sqrt(variance / self.n)

        relative_error = (
            standard_error / self.mean
            if self.mean > 0
            else float("nan")
        )

        return {
            "histories": self.n,
            "nonzero_histories": self.nonzero_histories,
            "mean": self.mean,
            "sample_variance": variance,
            "standard_error": float(standard_error),
            "relative_standard_error": float(relative_error),
        }


def main():
    parser = argparse.ArgumentParser(
        description="Check history-score normalization and uncertainty."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    # Illustrative example: 10 arrivals among 1,000 emissions.
    scores = np.zeros(1000)
    scores[:10] = 0.10

    tally = HistoryTally()

    # Add every source history, including the 990 zeros.
    for score in scores:
        tally.add(score)

    result = tally.statistics()

    expected_mean = 0.001
    reference_variance = scores.var(ddof=1)
    reference_standard_error = np.sqrt(
        reference_variance / len(scores)
    )

    checks_passed = (
        result["histories"] == 1000
        and result["nonzero_histories"] == 10
        and np.isclose(
            result["mean"], expected_mean, rtol=1e-12, atol=0
        )
        and np.isclose(
            result["standard_error"],
            reference_standard_error,
            rtol=1e-12,
            atol=0,
        )
    )

    summary = (
        "History-score statistics check\n"
        f"Source histories: {result['histories']}\n"
        f"Nonzero histories: {result['nonzero_histories']}\n"
        f"Mean score: {result['mean']:.8g}\n"
        f"Standard error: {result['standard_error']:.8g}\n"
        f"Relative standard error: "
        f"{result['relative_standard_error']:.4%}\n"
        f"All checks passed: {checks_passed}\n"
    )
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "statistics"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "history_tally_check.txt").write_text(
            summary, encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")

    if not checks_passed:
        raise AssertionError("A history-tally check failed.")


if __name__ == "__main__":
    main()