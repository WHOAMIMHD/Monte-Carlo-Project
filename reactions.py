import argparse
from pathlib import Path

import numpy as np


def sample_reaction(rng, cross_sections, size=None):
    """Sample a reaction conditional on a collision occurring.

    cross_sections maps reaction names to macroscopic cross sections
    in cm^-1, evaluated at the neutron's current energy.

    Channels must be mutually exclusive and together account for
    the total cross section used to sample collision distances.

    With size=None, return one reaction name.
    With size=n, return an array of n reaction names.
    """
    if not cross_sections:
        raise ValueError("Provide at least one reaction channel.")

    names = list(cross_sections)
    values = np.asarray(list(cross_sections.values()), dtype=float)

    if values.ndim != 1:
        raise ValueError("Each reaction cross section must be a scalar.")

    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Cross sections must be finite and nonnegative.")

    total = values.sum()

    if not np.isfinite(total) or total <= 0:
        raise ValueError("The sum of reaction cross sections must be positive.")

    probabilities = values / total
    return rng.choice(names, size=size, p=probabilities)


def main():
    parser = argparse.ArgumentParser(
        description="Check reaction sampling at a collision."
    )
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if args.n < 1:
        parser.error("--n must be positive.")

    rng = np.random.default_rng(args.seed)

    # Illustrative values for this numerical check.
    cross_sections = {
        "scattering": 0.15,
        "radiative_capture": 0.05,
    }

    reactions = sample_reaction(
        rng,
        cross_sections,
        size=args.n,
    )

    total = sum(cross_sections.values())

    lines = [
        "Reaction sampling check",
        f"Number of collisions: {args.n}",
        f"Random seed: {args.seed}",
        f"Illustrative total cross section: {total:.6f} cm^-1",
        "",
    ]

    csv_rows = [
        "reaction,count,observed_fraction,expected_probability,"
        "theoretical_standard_error"
    ]

    for name, cross_section in cross_sections.items():
        count = np.count_nonzero(reactions == name)
        observed = count / args.n
        expected = cross_section / total

        # Standard deviation of a sampled fraction for independent trials.
        standard_error = np.sqrt(
            expected * (1.0 - expected) / args.n
        )

        lines.extend([
            name,
            f"  Count: {count}",
            f"  Observed fraction: {observed:.6f}",
            f"  Expected probability: {expected:.6f}",
            f"  Theoretical standard error: {standard_error:.6f}",
            "",
        ])

        csv_rows.append(
            f"{name},{count},{observed:.8f},"
            f"{expected:.8f},{standard_error:.8f}"
        )

    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "collisions"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "reaction_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        (results_dir / "reaction_counts.csv").write_text(
            "\n".join(csv_rows) + "\n",
            encoding="utf-8",
        )
        print(f"Results saved in {results_dir}")


if __name__ == "__main__":
    main()