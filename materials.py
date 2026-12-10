import argparse
from pathlib import Path

import numpy as np

from gold_material import GoldMaterial
from polyethylene_material import PolyethyleneMaterial
from borated_polyethylene_material import BoratedPolyethyleneMaterial
from cadmium_material import CadmiumMaterial
from iron_material import IronMaterial


PROJECT_DIR = Path(__file__).resolve().parent


class MaterialLibrary:
    """Connect geometry region names to neutron-interaction models."""

    def __init__(self):
        # Match the names returned by material_at().
        self.models = {
            "gold": GoldMaterial(),
            "polyethylene": PolyethyleneMaterial(density=0.94),
            "borated_polyethylene": BoratedPolyethyleneMaterial(
                density=1.04
            ),
            "cadmium": CadmiumMaterial(),
            "iron": IronMaterial(),
        }

        self.minimum_mev = max(
            model.minimum_mev for model in self.models.values()
        )
        self.maximum_mev = min(
            model.maximum_mev for model in self.models.values()
        )

        if self.minimum_mev >= self.maximum_mev:
            raise ValueError("Material models have no shared energy range.")

    def model(self, material_name):
        """Return a physical-material model."""
        if material_name not in self.models:
            raise ValueError(
                f"No interaction model for region {material_name!r}."
            )

        return self.models[material_name]

    def macroscopic(self, material_name, energy_mev):
        """Return retained reaction cross sections in cm^-1."""
        energy = np.asarray(energy_mev, dtype=float)

        if energy.ndim != 0 or not np.isfinite(energy):
            raise ValueError("Supply one finite energy.")

        energy = float(energy)

        if not self.minimum_mev <= energy <= self.maximum_mev:
            raise ValueError(
                f"Shared material range is {self.minimum_mev:.10g} "
                f"to {self.maximum_mev:.10g} MeV."
            )

        if material_name == "vacuum":
            return {}

        return self.model(material_name).macroscopic(energy)

    def total(self, material_name, energy_mev):
        """Return the retained total cross section in cm^-1."""
        return sum(self.macroscopic(material_name, energy_mev).values())


def main():
    parser = argparse.ArgumentParser(
        description="Check the connection between geometry and materials."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    library = MaterialLibrary()

    lines = [
        "Material library check",
        f"Shared minimum energy: {library.minimum_mev:.10g} MeV",
        f"Shared maximum energy: {library.maximum_mev:.10g} MeV",
        "Ordinary-polyethylene density: provisional 0.94 g/cm^3",
        "Borated-polyethylene density: 1.04 g/cm^3",
        "",
    ]

    all_passed = True
    example_energies = (0.0253e-6, 1.0, 5.0, 20.0)

    for name in library.models:
        lines.append(name)

        for energy in example_energies:
            channels = library.macroscopic(name, energy)
            total = sum(channels.values())

            passed = (
                np.isfinite(total)
                and total > 0
                and all(
                    np.isfinite(value) and value >= 0
                    for value in channels.values()
                )
            )
            all_passed = all_passed and passed

            lines.append(
                f"  E = {energy:.8g} MeV: "
                f"total = {total:.8g} cm^-1, passed {passed}"
            )

        lines.append("")

    vacuum_passed = library.total("vacuum", 1.0) == 0
    all_passed = all_passed and vacuum_passed

    lines.extend([
        f"Vacuum check passed: {vacuum_passed}",
        f"All checks passed: {all_passed}",
    ])

    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = PROJECT_DIR / "results" / "cross_sections"
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "material_library_check.txt").write_text(
            summary, encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("A material-library check failed.")


if __name__ == "__main__":
    main()