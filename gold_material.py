import argparse
from pathlib import Path

import numpy as np

from gold_capture import GoldCapture
from compare_gold_inelastic import GoldInelastic
from cross_sections import number_densities, macroscopic_cross_section
from collisions import sample_collision_distance
from reactions import sample_reaction


DATA_DIR = Path(r"D:\m2\MonteCarloPro\E4R19604_e4")

GOLD_DENSITY = 19.3       # g/cm^3
GOLD_MOLAR_MASS = 196.967  # g/mol


class GoldMaterial:
    """Three-channel gold model.

    Input energies: MeV.
    Macroscopic cross sections: cm^-1.
    Flight distances: cm.

    Retained reactions:
        elastic
        radiative_capture
        inelastic

    Additional reaction channels are omitted.
    """

    def __init__(self, data_dir=DATA_DIR, density=GOLD_DENSITY):
        data_dir = Path(data_dir)

        self.elastic = GoldCapture(
            data_dir / "Au197_elastic_pointwise.txt"
        )
        self.capture = GoldCapture(
            data_dir / "Au197_capture_pointwise.txt"
        )
        self.inelastic = GoldInelastic(
            data_dir / "Au197_inelastic_pointwise.txt"
        )

        self.density = density
        self.atom_densities = number_densities(
            density=density,
            mass_fractions={"Au197": 1.0},
            molar_masses={"Au197": GOLD_MOLAR_MASS},
        )

        self.minimum_mev = max(
            self.elastic.minimum_mev,
            self.capture.minimum_mev,
        )
        self.maximum_mev = min(
            self.elastic.maximum_mev,
            self.capture.maximum_mev,
            self.inelastic.maximum_mev,
        )

        if self.minimum_mev >= self.maximum_mev:
            raise ValueError("Gold tables have no shared energy range.")

    def microscopic(self, energy_mev):
        """Return reaction cross sections in barns for one energy."""
        energy = np.asarray(energy_mev, dtype=float)

        if energy.ndim != 0:
            raise ValueError("Supply one neutron energy at a time.")

        energy = float(energy)

        if not np.isfinite(energy):
            raise ValueError("Energy must be finite.")

        if not self.minimum_mev <= energy <= self.maximum_mev:
            raise ValueError(
                f"Gold model supports {self.minimum_mev:.10g} "
                f"to {self.maximum_mev:.10g} MeV."
            )

        return {
            "elastic": self.elastic(energy),
            "radiative_capture": self.capture(energy),
            "inelastic": self.inelastic(energy),
        }

    def macroscopic(self, energy_mev):
        """Return reaction cross sections in cm^-1."""
        microscopic = self.microscopic(energy_mev)

        return {
            reaction: macroscopic_cross_section(
                self.atom_densities,
                {"Au197": sigma},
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
        """Sample distance to collision, before checking boundaries."""
        return sample_collision_distance(
            rng,
            sigma_total=self.total(energy_mev),
        )

    def sample_collision_reaction(self, rng, energy_mev):
        """Select a reaction when a collision actually occurs."""
        return sample_reaction(
            rng,
            cross_sections=self.macroscopic(energy_mev),
        )


def main():
    parser = argparse.ArgumentParser(
        description="Inspect the three-channel gold material model."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    gold = GoldMaterial()

    # Low energies are converted from eV to MeV.
    example_energies_mev = (
        0.0253e-6,
        5.0e-6,
        0.1,
        1.0,
        2.0,
        5.0,
        10.0,
    )

    lines = [
        "Gold material model",
        "Retained channels: elastic, radiative capture, inelastic",
        "Total cross section: sum of retained channels",
        "Additional reaction channels omitted",
        f"Density: {gold.density} g/cm^3",
        f"Molar mass: {GOLD_MOLAR_MASS} g/mol",
        "Density and molar-mass source: "
        "https://periodic-table.rsc.org/element/79/Gold",
        f"Number density: {gold.atom_densities['Au197']:.8e} atoms/cm^3",
        f"Energy range: {gold.minimum_mev:.8g} "
        f"to {gold.maximum_mev:.8g} MeV",
        "",
    ]

    csv_rows = [
        "energy_MeV,elastic_cm_inverse,capture_cm_inverse,"
        "inelastic_cm_inverse,total_cm_inverse,mean_free_path_cm,"
        "p_elastic,p_capture,p_inelastic"
    ]

    all_passed = True

    for energy in example_energies_mev:
        channels = gold.macroscopic(energy)
        total = sum(channels.values())
        probabilities = gold.probabilities(energy)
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
            f"  P(elastic): {probabilities['elastic']:.6%}",
            f"  P(capture): {probabilities['radiative_capture']:.6%}",
            f"  P(inelastic): {probabilities['inelastic']:.6%}",
            f"  Probability check passed: {passed}",
            "",
        ])

        csv_rows.append(
            f"{energy:.12g},"
            f"{channels['elastic']:.12g},"
            f"{channels['radiative_capture']:.12g},"
            f"{channels['inelastic']:.12g},"
            f"{total:.12g},{mean_free_path:.12g},"
            f"{probabilities['elastic']:.12g},"
            f"{probabilities['radiative_capture']:.12g},"
            f"{probabilities['inelastic']:.12g}"
        )

    lines.append(f"All probability checks passed: {all_passed}")
    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent
            / "results"
            / "cross_sections"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "gold_material_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        (results_dir / "gold_material_values.csv").write_text(
            "\n".join(csv_rows) + "\n",
            encoding="utf-8",
        )
        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("A gold material probability check failed.")


if __name__ == "__main__":
    main()