import argparse
from pathlib import Path

import numpy as np

from gold_capture import GoldCapture
from inspect_carbon import (
    CarbonInelastic as ThresholdInelastic,
    check_linear_interpolation,
)
from cross_sections import number_densities
from polyethylene_material import PolyethyleneMaterial
from inspect_borated_polyethylene import (
    mixture_mass_fractions,
    MOLAR_MASSES,
)


PROJECT_DIR = Path(__file__).resolve().parent

# Density from the JCS JCPE5 specification supplied for this project.
# Source: https://johncaunt.com/products/jcpe5/
DEFAULT_DENSITY = 1.04  # g/cm^3


class BoratedPolyethyleneMaterial(PolyethyleneMaterial):
    """Polyethylene with 5% elemental natural boron by mass.

    Input energies: MeV.
    Macroscopic cross sections: cm^-1.
    Flight distances: cm.

    Collision sampling uses the sum of retained reaction channels.
    """

    def __init__(self, data_dir=None, density=DEFAULT_DENSITY):
        if data_dir is None:
            data_dir = PROJECT_DIR / "data"
        data_dir = Path(data_dir)

        # Reuse the H-1 and C-12 tables and existing sampling methods.
        super().__init__(data_dir=data_dir, density=density)

        # Replace ordinary-polyethylene composition with the full mixture.
        self.mass_fractions = mixture_mass_fractions()
        self.atom_densities = number_densities(
            density=density,
            mass_fractions=self.mass_fractions,
            molar_masses=MOLAR_MASSES,
        )

        boron_channels = {
            "B10": ("elastic", "capture", "nalpha"),
            "B11": ("elastic", "capture", "inelastic"),
        }

        lower_limits = [self.minimum_mev]
        upper_limits = [self.maximum_mev]

        for isotope, channels in boron_channels.items():
            for reaction in channels:
                path = (
                    data_dir
                    / isotope
                    / f"{isotope}_{reaction}_pointwise.txt"
                )
                check_linear_interpolation(path)

                if reaction == "inelastic":
                    table = ThresholdInelastic(path)
                else:
                    table = GoldCapture(path)
                    lower_limits.append(table.minimum_mev)

                channel_name = f"{isotope}_{reaction}"

                self.tables[channel_name] = table
                self.channel_isotope[channel_name] = isotope
                upper_limits.append(table.maximum_mev)

        self.minimum_mev = max(lower_limits)
        self.maximum_mev = min(upper_limits)

        if self.minimum_mev >= self.maximum_mev:
            raise ValueError("The mixture tables have no shared energy range.")


def main():
    parser = argparse.ArgumentParser(
        description="Inspect the borated-polyethylene material model."
    )
    parser.add_argument(
        "--density",
        type=float,
        default=DEFAULT_DENSITY,
        help="Mixture density in g/cm^3; default is 1.04 for JCS JCPE5.",
    )
    parser.add_argument(
        "--save-results",
        action="store_true",
        help="Save the numerical summary and reaction probabilities.",
    )
    args = parser.parse_args()

    material = BoratedPolyethyleneMaterial(density=args.density)

    boron_number_density = (
        material.atom_densities["B10"]
        + material.atom_densities["B11"]
    )
    b10_atomic_fraction = (
        material.atom_densities["B10"] / boron_number_density
    )
    hydrogen_carbon_ratio = (
        material.atom_densities["H1"]
        / material.atom_densities["C12"]
    )

    composition_passed = (
        np.isclose(
            sum(material.mass_fractions.values()),
            1.0,
            rtol=0,
            atol=1e-12,
        )
        and np.isclose(
            material.mass_fractions["B10"]
            + material.mass_fractions["B11"],
            0.05,
            rtol=0,
            atol=1e-12,
        )
        and np.isclose(
            b10_atomic_fraction,
            0.199,
            rtol=0,
            atol=1e-12,
        )
        and np.isclose(
            hydrogen_carbon_ratio,
            2.0,
            rtol=0,
            atol=1e-12,
        )
    )

    lines = [
        "Borated-polyethylene material model",
        "Assumed elemental boron loading: 5% by mass",
        "Assumed natural-boron atomic fractions: "
        "B-10 = 19.9%, B-11 = 80.1%",
        f"Density used: {material.density} g/cm^3",
        "Reference density: JCS JCPE5, 1.04 g/cm^3",
        "Density reference: https://johncaunt.com/products/jcpe5/",
        f"Supported range: {material.minimum_mev:.8g} "
        f"to {material.maximum_mev:.8g} MeV",
        "Model total: sum of retained reaction cross sections",
        "Additional channels and bound-atom thermal effects omitted",
        "",
    ]

    for isotope in material.mass_fractions:
        lines.append(
            f"{isotope}: mass fraction "
            f"{material.mass_fractions[isotope]:.6%}, "
            f"number density "
            f"{material.atom_densities[isotope]:.8e} atoms/cm^3"
        )

    lines.extend([
        "",
        f"Composition check passed: {composition_passed}",
        "",
    ])

    channel_names = list(material.tables)
    csv_rows = [
        ",".join(
            ["energy_MeV", "total_cm_inverse", "mean_free_path_cm"]
            + [f"p_{name}" for name in channel_names]
        )
    ]

    all_passed = composition_passed

    example_energies = (
        0.0253e-6,
        1e-6,
        0.1,
        1.0,
        2.0,
        5.0,
        10.0,
        20.0,
    )

    for energy in example_energies:
        channels = material.macroscopic(energy)
        total = sum(channels.values())
        probabilities = material.probabilities(energy)
        mean_free_path = 1.0 / total

        passed = (
            all(value >= 0 for value in channels.values())
            and np.isclose(
                sum(probabilities.values()),
                1.0,
                rtol=0,
                atol=1e-12,
            )
        )
        all_passed = all_passed and passed

        lines.extend([
            f"Energy: {energy:.8g} MeV",
            f"  Model total: {total:.8g} cm^-1",
            f"  Mean free path: {mean_free_path:.8g} cm",
        ])

        for channel, probability in probabilities.items():
            lines.append(f"  P({channel}): {probability:.6%}")

        lines.append(f"  Probability check passed: {passed}\n")

        row = [energy, total, mean_free_path]
        row.extend(probabilities[name] for name in channel_names)
        csv_rows.append(",".join(f"{value:.12g}" for value in row))

    lines.append(f"All checks passed: {all_passed}")
    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = PROJECT_DIR / "results" / "cross_sections"
        results_dir.mkdir(parents=True, exist_ok=True)

        summary_path = (
            results_dir / "borated_polyethylene_material_summary.txt"
        )
        summary_path.write_text(summary, encoding="utf-8")

        values_path = (
            results_dir / "borated_polyethylene_material_values.csv"
        )
        values_path.write_text(
            "\n".join(csv_rows) + "\n",
            encoding="utf-8",
        )

        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("A borated-polyethylene model check failed.")


if __name__ == "__main__":
    main()