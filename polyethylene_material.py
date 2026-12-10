import argparse
from pathlib import Path

import numpy as np

from gold_capture import GoldCapture
from inspect_carbon import CarbonInelastic
from cross_sections import number_densities, macroscopic_cross_section
from collisions import sample_collision_distance
from reactions import sample_reaction


PROJECT_DIR = Path(__file__).resolve().parent

# Molar masses for the isotopes used in this approximation, g/mol.
H1_MOLAR_MASS = 1.007825
C12_MOLAR_MASS = 12.0

# Provisional material-density choice, g/cm^3.
DEFAULT_DENSITY = 0.94


class PolyethyleneMaterial:
    """Ordinary polyethylene represented by H-1 and C-12.

    Input energies: MeV.
    Macroscopic cross sections: cm^-1.
    Flight distances: cm.

    Total cross section is the sum of the retained channels.
    """

    def __init__(self, data_dir=None, density=DEFAULT_DENSITY):
        if data_dir is None:
            data_dir = PROJECT_DIR / "data"
        data_dir = Path(data_dir)

        hydrogen_dir = data_dir / "H1"
        carbon_dir = data_dir / "C12"

        self.tables = {
            "H1_elastic": GoldCapture(
                hydrogen_dir / "H1_elastic_pointwise.txt"
            ),
            "H1_capture": GoldCapture(
                hydrogen_dir / "H1_capture_pointwise.txt"
            ),
            "C12_elastic": GoldCapture(
                carbon_dir / "C12_elastic_pointwise.txt"
            ),
            "C12_capture": GoldCapture(
                carbon_dir / "C12_capture_pointwise.txt"
            ),
            "C12_inelastic": CarbonInelastic(
                carbon_dir / "C12_inelastic_pointwise.txt"
            ),
        }

        self.channel_isotope = {
            "H1_elastic": "H1",
            "H1_capture": "H1",
            "C12_elastic": "C12",
            "C12_capture": "C12",
            "C12_inelastic": "C12",
        }

        self.density = density

        # CH2 and C2H4 give the same elemental mass fractions.
        repeat_unit_mass = C12_MOLAR_MASS + 2 * H1_MOLAR_MASS

        self.atom_densities = number_densities(
            density=density,
            mass_fractions={
                "H1": 2 * H1_MOLAR_MASS / repeat_unit_mass,
                "C12": C12_MOLAR_MASS / repeat_unit_mass,
            },
            molar_masses={
                "H1": H1_MOLAR_MASS,
                "C12": C12_MOLAR_MASS,
            },
        )

        # Inelastic scattering is zero below its threshold.
        ordinary_tables = [
            table
            for name, table in self.tables.items()
            if name != "C12_inelastic"
        ]

        self.minimum_mev = max(
            table.minimum_mev for table in ordinary_tables
        )
        self.maximum_mev = min(
            table.maximum_mev for table in self.tables.values()
        )

        if self.minimum_mev >= self.maximum_mev:
            raise ValueError("The material tables have no shared energy range.")

    def microscopic(self, energy_mev):
        """Return the retained isotope-reaction cross sections in barns."""
        energy = np.asarray(energy_mev, dtype=float)

        if energy.ndim != 0:
            raise ValueError("Supply one neutron energy at a time.")

        energy = float(energy)

        if not np.isfinite(energy):
            raise ValueError("Energy must be finite.")

        if not self.minimum_mev <= energy <= self.maximum_mev:
            raise ValueError(
                f"Polyethylene supports {self.minimum_mev:.10g} "
                f"to {self.maximum_mev:.10g} MeV."
            )

        return {
            name: table(energy)
            for name, table in self.tables.items()
        }

    def macroscopic(self, energy_mev):
        """Return isotope-reaction cross sections in cm^-1."""
        microscopic = self.microscopic(energy_mev)
        result = {}

        for channel, sigma in microscopic.items():
            isotope = self.channel_isotope[channel]

            result[channel] = macroscopic_cross_section(
                {isotope: self.atom_densities[isotope]},
                {isotope: sigma},
            )

        return result

    def total(self, energy_mev):
        """Return the sum of the retained macroscopic cross sections."""
        return sum(self.macroscopic(energy_mev).values())

    def probabilities(self, energy_mev):
        """Return isotope-reaction probabilities given a collision."""
        channels = self.macroscopic(energy_mev)
        total = sum(channels.values())

        if total <= 0:
            raise ValueError("Reaction probabilities require a positive total.")

        return {
            channel: sigma / total
            for channel, sigma in channels.items()
        }

    def sample_flight(self, rng, energy_mev):
        """Sample distance to collision before checking boundaries."""
        return sample_collision_distance(
            rng,
            sigma_total=self.total(energy_mev),
        )

    def sample_collision_reaction(self, rng, energy_mev):
        """Select isotope and reaction when a collision occurs."""
        return sample_reaction(
            rng,
            cross_sections=self.macroscopic(energy_mev),
        )


def main():
    parser = argparse.ArgumentParser(
        description="Inspect the ordinary polyethylene material model."
    )
    parser.add_argument("--density", type=float, default=DEFAULT_DENSITY)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    material = PolyethyleneMaterial(density=args.density)

    atom_ratio = (
        material.atom_densities["H1"]
        / material.atom_densities["C12"]
    )
    all_passed = np.isclose(atom_ratio, 2.0, rtol=0, atol=1e-12)

    lines = [
        "Ordinary polyethylene material model",
        "Isotope approximation: H-1 and C-12",
        f"Density: {material.density} g/cm^3",
        "Density is a provisional modelling choice",
        f"H-1 number density: "
        f"{material.atom_densities['H1']:.8e} atoms/cm^3",
        f"C-12 number density: "
        f"{material.atom_densities['C12']:.8e} atoms/cm^3",
        f"Hydrogen/carbon atomic ratio: {atom_ratio:.8f}",
        f"Supported range: {material.minimum_mev:.8g} "
        f"to {material.maximum_mev:.8g} MeV",
        "Additional reaction channels and bound-atom thermal effects omitted",
        "",
    ]

    channel_names = list(material.tables)
    csv_rows = [
        ",".join(
            ["energy_MeV", "total_cm_inverse", "mean_free_path_cm"]
            + [f"p_{name}" for name in channel_names]
        )
    ]

    for energy in (0.0253e-6, 1e-6, 0.1, 1.0, 2.0, 5.0, 10.0, 20.0):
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

        (results_dir / "polyethylene_material_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        (results_dir / "polyethylene_material_values.csv").write_text(
            "\n".join(csv_rows) + "\n", encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("A polyethylene material check failed.")


if __name__ == "__main__":
    main()