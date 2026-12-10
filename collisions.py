import argparse
from pathlib import Path

import numpy as np


def sample_collision_distance(rng, sigma_total, size=None):
    """Sample distances to collision in a homogeneous material.

    Parameters
    ----------
    rng : NumPy random generator
    sigma_total : float
        Macroscopic total cross section in cm^-1.
    size : int or None
        Number of samples. None returns one distance.

    Returns
    -------
    float or NumPy array
        Collision distances in cm.
    """
    if not np.isfinite(sigma_total) or sigma_total < 0:
        raise ValueError("The total cross section must be finite and nonnegative.")

    if sigma_total == 0:
        if size is None:
            return float("inf")
        return np.full(size, np.inf)

    uniform_samples = rng.random(size=size)

    # log1p(-U) evaluates ln(1-U) accurately for small U.
    return -np.log1p(-uniform_samples) / sigma_total


def main():
    parser = argparse.ArgumentParser(
        description="Check exponential collision-distance sampling."
    )
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if args.n < 2:
        parser.error("--n must be at least 2.")

    rng = np.random.default_rng(args.seed)

    # Illustrative value for checking the sampler.
    # This is not a material cross section for the project.
    sigma_total = 0.2

    distances = sample_collision_distance(
        rng,
        sigma_total,
        size=args.n,
    )

    theoretical_mean = 1.0 / sigma_total
    sample_mean = distances.mean()
    standard_error = distances.std(ddof=1) / np.sqrt(args.n)

    # Also check the probability of travelling beyond 5 cm.
    threshold = 5.0
    theoretical_survival = np.exp(-sigma_total * threshold)
    sample_survival = np.mean(distances > threshold)

    vacuum_distance = sample_collision_distance(rng, sigma_total=0.0)

    summary = (
        "Collision-distance sampling check\n"
        f"Number of samples: {args.n}\n"
        f"Random seed: {args.seed}\n"
        f"Illustrative total cross section: {sigma_total} cm^-1\n"
        f"Sample mean distance: {sample_mean:.6f} cm\n"
        f"Theoretical mean distance: {theoretical_mean:.6f} cm\n"
        f"Standard error of sample mean: {standard_error:.6f} cm\n"
        f"Sample probability of exceeding {threshold} cm: "
        f"{sample_survival:.6f}\n"
        f"Theoretical probability: {theoretical_survival:.6f}\n"
        f"Vacuum collision distance: {vacuum_distance}\n"
    )
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "collisions"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "sampling_summary.txt").write_text(
            summary, encoding="utf-8"
        )

        np.savetxt(
            results_dir / "sampled_distances.csv",
            distances,
            delimiter=",",
            header="distance_cm",
            comments="",
        )
        print(f"Results saved in {results_dir}")


if __name__ == "__main__":
    main()