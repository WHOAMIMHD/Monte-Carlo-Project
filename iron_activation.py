import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gold_capture import GoldCapture
from inspect_carbon import (
    CarbonInelastic as ThresholdTable,
    check_linear_interpolation,
)
from cross_sections import number_densities, BARN_TO_CM2
from iron_material import DEFAULT_DENSITY, IRON_MOLAR_MASS


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "Fe_activation"

# Atomic fractions within natural iron.
# Source: https://periodic-table.rsc.org/element/26/iron
PARENT_ABUNDANCES = {
    "Fe55": 0.05845,  # Fe-54(n,gamma)
    "Fe59": 0.00282,  # Fe-58(n,gamma)
    "Mn56": 0.91754,  # Fe-56(n,p)
}


class IronActivation:
    """Selected radioactive-product production cross sections.

    Input energies: MeV.
    Returned macroscopic production cross sections: cm^-1.

    These are response functions evaluated along neutron paths.
    """

    def __init__(self, data_dir=DATA_DIR, density=DEFAULT_DENSITY):
        data_dir = Path(data_dir)

        paths = {
            "Fe55": data_dir / "Fe54_capture_pointwise.txt",
            "Fe59": data_dir / "Fe58_capture_pointwise.txt",
            "Mn56": data_dir / "Fe56_np_pointwise.txt",
        }

        for path in paths.values():
            check_linear_interpolation(path)

        self.tables = {
            "Fe55": GoldCapture(paths["Fe55"]),
            "Fe59": GoldCapture(paths["Fe59"]),
            "Mn56": ThresholdTable(paths["Mn56"]),
        }

        self.density = density
        self.iron_number_density = number_densities(
            density=density,
            mass_fractions={"Fe": 1.0},
            molar_masses={"Fe": IRON_MOLAR_MASS},
        )["Fe"]

        self.minimum_mev = max(
            self.tables["Fe55"].minimum_mev,
            self.tables["Fe59"].minimum_mev,
        )
        self.maximum_mev = min(
            table.maximum_mev for table in self.tables.values()
        )

        if self.minimum_mev >= self.maximum_mev:
            raise ValueError("Activation tables have no shared energy range.")

    def macroscopic(self, energy_mev):
        """Return production cross sections for one energy or an array."""
        energy = np.asarray(energy_mev, dtype=float)

        if not np.all(np.isfinite(energy)):
            raise ValueError("Energies must be finite.")

        if np.any(energy < self.minimum_mev) or np.any(
            energy > self.maximum_mev
        ):
            raise ValueError(
                f"Activation model supports {self.minimum_mev:.10g} "
                f"to {self.maximum_mev:.10g} MeV."
            )

        return {
            product: (
                self.iron_number_density
                * PARENT_ABUNDANCES[product]
                * table(energy)
                * BARN_TO_CM2
            )
            for product, table in self.tables.items()
        }

    def segment_scores(self, energy_mev, length_cm, weight=1.0):
        """Return production scores for one constant-energy path segment.

        The segment must lie entirely within the iron depth bin
        being scored. Scores are normalized per source history later.
        """
        energy = np.asarray(energy_mev, dtype=float)

        if energy.ndim != 0:
            raise ValueError("A segment requires one neutron energy.")

        if not np.isfinite(length_cm) or length_cm < 0:
            raise ValueError("Segment length must be finite and nonnegative.")

        if not np.isfinite(weight) or weight < 0:
            raise ValueError("Weight must be finite and nonnegative.")

        return {
            product: float(weight * length_cm * sigma)
            for product, sigma in self.macroscopic(float(energy)).items()
        }


def main():
    parser = argparse.ArgumentParser(
        description="Inspect selected iron activation responses."
    )
    parser.add_argument("--density", type=float, default=DEFAULT_DENSITY)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    activation = IronActivation(density=args.density)

    raw_tables = (
        activation.tables["Fe55"],
        activation.tables["Fe59"],
        activation.tables["Mn56"].table,
    )

    grid_parts = []

    for table in raw_tables:
        grid_parts.append(table.energies_mev)
        repeated = np.diff(table.energies_mev) == 0
        grid_parts.append(
            np.nextafter(table.energies_mev[:-1][repeated], -np.inf)
        )

    energies = np.unique(np.concatenate(grid_parts))
    energies = energies[
        (energies >= activation.minimum_mev)
        & (energies <= activation.maximum_mev)
    ]
    responses = activation.macroscopic(energies)

    threshold = activation.tables["Mn56"].threshold_mev
    threshold_passed = (
        activation.tables["Mn56"](threshold * 0.5) == 0
        and activation.tables["Mn56"](threshold) == 0
    )

    # Check linear scaling of the path-length estimator.
    check_energy = 5.0
    short_scores = activation.segment_scores(check_energy, 0.5)
    long_scores = activation.segment_scores(check_energy, 1.0)

    scaling_passed = all(
        np.isclose(
            long_scores[product],
            2 * short_scores[product],
            rtol=1e-12,
            atol=0,
        )
        for product in short_scores
    )

    lines = [
        "Selected iron activation responses",
        "Library: JENDL-3.2",
        f"Density: {activation.density} g/cm^3",
        f"Iron number density: "
        f"{activation.iron_number_density:.8e} atoms/cm^3",
        f"Shared range: {activation.minimum_mev:.8g} "
        f"to {activation.maximum_mev:.8g} MeV",
        f"Fe-56(n,p) table onset: {threshold:.8g} MeV",
        f"Threshold check passed: {threshold_passed}",
        f"Path-length scaling check passed: {scaling_passed}",
        "",
        "Energy_MeV | Fe55_cm^-1 | Fe59_cm^-1 | Mn56_cm^-1",
    ]

    examples = np.array([
        0.0253e-6, 1e-6, 0.1, 1.0, 3.5, 5.0, 10.0, 20.0
    ])
    examples = examples[
        (examples >= activation.minimum_mev)
        & (examples <= activation.maximum_mev)
    ]

    for energy in examples:
        values = activation.macroscopic(energy)
        lines.append(
            f"{energy:.8g} | {values['Fe55']:.8e} | "
            f"{values['Fe59']:.8e} | {values['Mn56']:.8e}"
        )

    summary = "\n".join(lines) + "\n"
    print(summary)

    fig, ax = plt.subplots(figsize=(10, 6))

    for product, values in responses.items():
        visible_values = np.ma.masked_where(values <= 0, values)
        ax.loglog(energies * 1e6, visible_values, label=product)

    ax.set_xlabel("Neutron energy (eV)")
    ax.set_ylabel("Macroscopic production cross section (cm⁻¹)")
    ax.set_title("Selected activation responses in natural iron")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()

    if args.save_results:
        results_dir = PROJECT_DIR / "results" / "cross_sections"
        results_dir.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            results_dir / "iron_activation_responses.png",
            dpi=300,
        )
        (results_dir / "iron_activation_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        np.savetxt(
            results_dir / "iron_activation_responses.csv",
            np.column_stack((
                energies,
                responses["Fe55"],
                responses["Fe59"],
                responses["Mn56"],
            )),
            delimiter=",",
            header="energy_MeV,Fe55_cm_inverse,Fe59_cm_inverse,Mn56_cm_inverse",
            comments="",
        )
        print(f"Results saved in {results_dir}")

    if not (threshold_passed and scaling_passed):
        raise AssertionError("An activation-response check failed.")

    plt.show()


if __name__ == "__main__":
    main()