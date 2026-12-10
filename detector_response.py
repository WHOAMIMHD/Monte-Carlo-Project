import argparse
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent

THERMAL_LIMIT_MEV = 0.125 / 1e6
INTERMEDIATE_LIMIT_MEV = 10.0 / 1e6


def detector_efficiency(energy_mev):
    """Return detector counting efficiency for one energy or an array.

    Input energies are in MeV.
    """
    energy = np.asarray(energy_mev, dtype=float)

    if not np.all(np.isfinite(energy)) or np.any(energy < 0):
        raise ValueError("Energies must be finite and nonnegative.")

    efficiency = np.full(energy.shape, 0.001, dtype=float)

    intermediate = (
        (energy >= THERMAL_LIMIT_MEV)
        & (energy <= INTERMEDIATE_LIMIT_MEV)
    )
    thermal = energy < THERMAL_LIMIT_MEV

    efficiency[intermediate] = 0.10
    efficiency[thermal] = 0.90

    if energy.ndim == 0:
        return float(efficiency)

    return efficiency


def detector_score(energy_mev, weight=1.0):
    """Return the expected count contribution for one detector entry."""
    energy = np.asarray(energy_mev, dtype=float)

    if energy.ndim != 0:
        raise ValueError("Supply one neutron energy for an entry score.")

    if not np.isfinite(weight) or weight < 0:
        raise ValueError("Weight must be finite and nonnegative.")

    return float(weight * detector_efficiency(float(energy)))


def main():
    parser = argparse.ArgumentParser(
        description="Check the external detector counting response."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    cases = (
        ("Thermal neutron", 0.0253 / 1e6, 0.90),
        (
            "Immediately below 0.125 eV",
            np.nextafter(THERMAL_LIMIT_MEV, 0.0),
            0.90,
        ),
        ("Exactly 0.125 eV", THERMAL_LIMIT_MEV, 0.10),
        ("1 eV", 1.0 / 1e6, 0.10),
        ("Exactly 10 eV", INTERMEDIATE_LIMIT_MEV, 0.10),
        (
            "Immediately above 10 eV",
            np.nextafter(INTERMEDIATE_LIMIT_MEV, np.inf),
            0.001,
        ),
        ("1 MeV", 1.0, 0.001),
    )

    lines = [
        "External detector response checks",
        "E < 0.125 eV: efficiency 0.90",
        "0.125 <= E <= 10 eV: efficiency 0.10",
        "E > 10 eV: efficiency 0.001",
        "",
    ]

    csv_rows = [
        "case,energy_MeV,calculated_efficiency,expected_efficiency,passed"
    ]

    all_passed = True

    for name, energy, expected in cases:
        actual = detector_efficiency(energy)
        passed = np.isclose(actual, expected, rtol=0, atol=1e-15)
        all_passed = all_passed and passed

        lines.append(
            f"{name}: calculated {actual:.6g}, "
            f"expected {expected:.6g}, passed {passed}"
        )

        csv_rows.append(
            f"{name},{energy:.17g},{actual:.8g},{expected:.8g},{passed}"
        )

    weighted_score = detector_score(0.0253 / 1e6, weight=0.25)
    weight_passed = np.isclose(
        weighted_score, 0.225, rtol=0, atol=1e-15
    )
    all_passed = all_passed and weight_passed

    # Check that array input agrees with scalar input.
    energies = np.array([case[1] for case in cases])
    expected_values = np.array([case[2] for case in cases])
    array_passed = np.allclose(
        detector_efficiency(energies),
        expected_values,
        rtol=0,
        atol=1e-15,
    )
    all_passed = all_passed and array_passed

    lines.extend([
        "",
        f"Weighted thermal score: {weighted_score:.6g}",
        f"Weight check passed: {weight_passed}",
        f"Array check passed: {array_passed}",
        f"All checks passed: {all_passed}",
    ])

    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = PROJECT_DIR / "results" / "detector"
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "response_checks.txt").write_text(
            summary, encoding="utf-8"
        )
        (results_dir / "response_checks.csv").write_text(
            "\n".join(csv_rows) + "\n",
            encoding="utf-8",
        )
        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("A detector response check failed.")


if __name__ == "__main__":
    main()