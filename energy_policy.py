import argparse
from pathlib import Path

import numpy as np


class EnergyPolicy:
    """Choose a supported lookup energy while retaining physical energy.

    Below the data range, use the lower endpoint cross sections.
    Above the data range, raise an error.
    """

    def __init__(self, minimum_mev, maximum_mev):
        if (
            not np.isfinite(minimum_mev)
            or not np.isfinite(maximum_mev)
            or minimum_mev <= 0
            or minimum_mev >= maximum_mev
        ):
            raise ValueError("Provide positive, finite, ordered energy limits.")

        self.minimum_mev = float(minimum_mev)
        self.maximum_mev = float(maximum_mev)

    def lookup_energy(self, energy_mev):
        """Return (lookup_energy_mev, lower_endpoint_used)."""
        energy = np.asarray(energy_mev, dtype=float)

        if energy.ndim != 0:
            raise ValueError("Supply one neutron energy.")

        energy = float(energy)

        if not np.isfinite(energy) or energy <= 0:
            raise ValueError("A moving neutron needs finite positive energy.")

        if energy > self.maximum_mev:
            raise ValueError(
                f"Energy {energy:.10g} MeV exceeds the supported "
                f"maximum {self.maximum_mev:.10g} MeV."
            )

        lower_endpoint_used = energy < self.minimum_mev
        lookup = max(energy, self.minimum_mev)

        return lookup, lower_endpoint_used


def main():
    parser = argparse.ArgumentParser(
        description="Check the cross-section lookup energy policy."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    # Representative limits; transport will use the actual shared limits.
    policy = EnergyPolicy(minimum_mev=1e-11, maximum_mev=20.0)

    cases = (
        (1e-12, 1e-11, True),
        (1e-11, 1e-11, False),
        (0.0253e-6, 0.0253e-6, False),
        (2.0, 2.0, False),
        (20.0, 20.0, False),
    )

    lines = [
        "Cross-section energy policy checks",
        "Below minimum: constant endpoint extrapolation",
        "Above maximum: error",
        "",
    ]
    all_passed = True

    for physical_energy, expected_lookup, expected_flag in cases:
        lookup, endpoint_used = policy.lookup_energy(physical_energy)

        passed = (
            lookup == expected_lookup
            and endpoint_used == expected_flag
        )
        all_passed = all_passed and passed

        lines.append(
            f"Physical energy: {physical_energy:.8g} MeV; "
            f"lookup: {lookup:.8g} MeV; "
            f"lower endpoint used: {endpoint_used}; passed: {passed}"
        )

    try:
        policy.lookup_energy(21.0)
    except ValueError:
        upper_check = True
    else:
        upper_check = False

    all_passed = all_passed and upper_check

    lines.extend([
        "",
        f"Above-range rejection passed: {upper_check}",
        f"All checks passed: {all_passed}",
    ])

    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "cross_sections"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "energy_policy_checks.txt").write_text(
            summary, encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("An energy-policy check failed.")


if __name__ == "__main__":
    main()