import argparse
from pathlib import Path

import numpy as np

from gold_capture import GoldCapture
from inspect_carbon import (
    CarbonInelastic as ThresholdInelastic,
    check_linear_interpolation,
)
from cross_sections import number_densities, macroscopic_cross_section
from collisions import sample_collision_distance
from reactions import sample_reaction


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "Fe"

# Source: https://periodic-table.rsc.org/element/26/iron
DEFAULT_DENSITY = 7.87  # g/cm^3
IRON_MOLAR_MASS = 55.845  # g/mol


class IronMaterial:
    """Natural-iron transport model using JENDL-3.2 data.

    Input energies: MeV.
    Microscopic cross sections: barns.
    Macroscopic cross sections: cm^-1.
    Flight distances: cm.

    Retained channels: elastic, radiative capture, and inelastic.
    """

    def __init__(self, data_dir=DATA_DIR, density=DEFAULT_DENSITY):
        data_dir = Path(data_dir)

        paths = {
            "elastic": data_dir / "Fe_elastic_pointwise.txt",
            "radiative_capture": data_dir / "Fe_capture_pointwise.txt",
            "inelastic": data_dir / "Fe_inelastic_pointwise.txt",
        }

        for path in paths.values():
            check_linear_interpolation(path)

        self.tables = {
            "elastic": GoldCapture(paths["elastic"]),
            "radiative_capture": GoldCapture(paths["radiative_capture"]),
            "inelastic": ThresholdInelastic(paths["inelastic"]),
        }

        self.density = density
        self.atom_densities = number_densities(
            density=density,
            mass_fractions={"Fe": 1.0},
            molar_masses={"Fe": IRON_MOLAR_MASS},
        )

        # Inelastic scattering is zero below its table threshold.
        self.minimum_mev = max(
            self.tables["elastic"].minimum_mev,
            self.tables["radiative_capture"].minimum_mev,
        )
        self.maximum_mev = min(
            table.maximum_mev for table in self.tables.values()
        )

        if self.minimum_mev >= self.maximum_mev:
            raise ValueError("The iron tables have no shared energy range.")

    def microscopic(self, energy_mev):
        """Return retained reaction cross sections in barns."""
        energy = np.asarray(energy_mev, dtype=float)

        if energy.ndim != 0:
            raise ValueError("Supply one neutron energy at a time.")

        energy = float(energy)

        if not np.isfinite(energy):
            raise ValueError("Energy must be finite.")

        if not self.minimum_mev <= energy <= self.maximum_mev:
            raise ValueError(
                f"Iron supports {self.minimum_mev:.10g} "
                f"to {self.maximum_mev:.10g} MeV."
            )

        return {
            reaction: table(energy)
            for reaction, table in self.tables.items()
        }

    def macroscopic(self, energy_mev):
        """Return retained reaction cross sections in cm^-1."""
        microscopic = self.microscopic(energy_mev)

        return {
            reaction: macroscopic_cross_section(
                self.atom_densities,
                {"Fe": sigma},
            )
            for reaction, sigma in microscopic.items()
        }

    def total(self, energy_mev):
        """Return the sum of retained macroscopic cross sections."""
        return sum(self.macroscopic(energy_mev).values())

    def probabilities(self, energy_mev):
        """Return reaction probabilities conditional on a collision."""
        channels = self.macroscopic(energy_mev)
        total = sum(channels.values())

        if total <= 0:
            raise ValueError("Reaction probabilities require a positive total.")

        return {
            reaction: sigma / total
            for reaction, sigma in channels.items()
        }

    def sample_flight(self, rng, energy_mev):
        """Sample distance to collision before checking boundaries."""
        return sample_collision_distance(
            rng,
            sigma_total=self.total(energy_mev),
        )

    def sample_collision_reaction(self, rng, energy_mev):
        """Select a reaction when a collision occurs."""
        return sample_reaction(
            rng,
            cross_sections=self.macroscopic(energy_mev),
        )


def main():
    parser = argparse.ArgumentParser(
        description="Inspect the natural-iron transport model."
    )
    parser.add_argument(
        "--density",
        type=float,
        default=DEFAULT_DENSITY,
        help="Iron density in g/cm^3; default is 7.87.",
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    material = IronMaterial(density=args.density)

    lines = [
        "Natural-iron transport model",
        "Cross-section library: JENDL-3.2",
        f"Density: {material.density} g/cm^3",
        f"Molar mass: {IRON_MOLAR_MASS} g/mol",
        "Material-property reference: "
        "https://periodic-table.rsc.org/element/26/iron",
        f"Number density: "
        f"{material.atom_densities['Fe']:.8e} atoms/cm^3",
        f"Supported range: {material.minimum_mev:.8g} "
        f"to {material.maximum_mev:.8g} MeV",
        "Model total: elastic + radiative capture + inelastic",
        "Additional reaction channels omitted",
        "Radioactive-isotope production tally remains to be defined",
        "",
    ]

    channel_names = list(material.tables)
    csv_rows = [
        ",".join(
            [
                "energy_MeV",
                "total_cm_inverse",
                "mean_free_path_cm",
                "uncollided_transmission_10cm",
            ]
            + [f"p_{name}" for name in channel_names]
        )
    ]

    all_passed = True
    iron_thickness_cm = 10.0

    examples = (
        0.0253e-6,
        1e-6,
        0.01,
        0.1,
        0.5,
        1.0,
        2.0,
        5.0,
        10.0,
        20.0,
    )

    for energy in examples:
        channels = material.macroscopic(energy)
        total = sum(channels.values())
        probabilities = material.probabilities(energy)
        mean_free_path = 1.0 / total

        # Normal-incidence probability of crossing 10 cm
        # without any collision in the retained-channel model.
        transmission = np.exp(-total * iron_thickness_cm)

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
            f"  Uncollided transmission through 10 cm: "
            f"{transmission:.8g}",
        ])

        for reaction, probability in probabilities.items():
            lines.append(f"  P({reaction}): {probability:.6%}")

        lines.append(f"  Probability check passed: {passed}\n")

        row = [energy, total, mean_free_path, transmission]
        row.extend(probabilities[name] for name in channel_names)
        csv_rows.append(",".join(f"{value:.12g}" for value in row))

    lines.append(f"All checks passed: {all_passed}")
    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = PROJECT_DIR / "results" / "cross_sections"
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "iron_material_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        (results_dir / "iron_material_values.csv").write_text(
            "\n".join(csv_rows) + "\n",
            encoding="utf-8",
        )
        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("An iron material probability check failed.")


if __name__ == "__main__":
    main()