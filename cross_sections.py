import argparse
from pathlib import Path

import numpy as np


AVOGADRO = 6.02214076e23
BARN_TO_CM2 = 1e-24


def number_densities(density, mass_fractions, molar_masses):
    """Calculate isotope number densities in atoms/cm^3.

    density: material density in g/cm^3
    mass_fractions: dictionary mapping isotope names to mass fractions
    molar_masses: matching dictionary of molar masses in g/mol
    """
    if not np.isfinite(density) or density <= 0:
        raise ValueError("Density must be finite and positive.")

    if not mass_fractions:
        raise ValueError("Provide at least one material component.")

    if set(mass_fractions) != set(molar_masses):
        raise ValueError("Mass fractions and molar masses need matching names.")

    fractions = np.asarray(list(mass_fractions.values()), dtype=float)
    masses = np.asarray(list(molar_masses.values()), dtype=float)

    if not np.all(np.isfinite(fractions)) or np.any(fractions < 0):
        raise ValueError("Mass fractions must be finite and nonnegative.")

    if not np.isclose(fractions.sum(), 1.0, rtol=0, atol=1e-8):
        raise ValueError("Mass fractions must sum to one.")

    if not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError("Molar masses must be finite and positive.")

    return {
        name: density * fraction * AVOGADRO / molar_masses[name]
        for name, fraction in mass_fractions.items()
    }


def macroscopic_cross_section(atom_densities, microscopic_barns):
    """Calculate one reaction's macroscopic cross section in cm^-1.

    Supply microscopic cross sections for all components at the
    same neutron energy.
    """
    if not atom_densities:
        raise ValueError("Provide at least one material component.")

    if set(atom_densities) != set(microscopic_barns):
        raise ValueError("Number densities and cross sections need matching names.")

    total = 0.0

    for name, atom_density in atom_densities.items():
        microscopic = microscopic_barns[name]

        if not np.isfinite(atom_density) or atom_density < 0:
            raise ValueError("Number densities must be finite and nonnegative.")

        if not np.isfinite(microscopic) or microscopic < 0:
            raise ValueError("Cross sections must be finite and nonnegative.")

        total += atom_density * microscopic * BARN_TO_CM2

    return total


def main():
    parser = argparse.ArgumentParser(
        description="Check microscopic-to-macroscopic unit conversion."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    # Artificial material for a transparent arithmetic check.
    # These are not physical data for a project material.
    atom_densities = number_densities(
        density=1.0,
        mass_fractions={"example_isotope": 1.0},
        molar_masses={"example_isotope": 10.0},
    )

    sigma = macroscopic_cross_section(
        atom_densities,
        microscopic_barns={"example_isotope": 2.0},
    )

    # (1 / 10) * 6.02214076e23 * 2e-24
    expected_sigma = 0.1204428152
    passed = np.isclose(sigma, expected_sigma, rtol=0, atol=1e-12)

    summary = (
        "Microscopic-to-macroscopic conversion check\n"
        "Artificial example material\n"
        "Density: 1 g/cm^3\n"
        "Molar mass: 10 g/mol\n"
        "Microscopic cross section: 2 barns\n"
        f"Number density: {atom_densities['example_isotope']:.8e} atoms/cm^3\n"
        f"Calculated macroscopic cross section: {sigma:.10f} cm^-1\n"
        f"Expected macroscopic cross section: {expected_sigma:.10f} cm^-1\n"
        f"Passed: {passed}\n"
    )
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "cross_sections"
        )
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "conversion_check.txt").write_text(
            summary, encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")

    if not passed:
        raise AssertionError("Cross-section conversion check failed.")


if __name__ == "__main__":
    main()