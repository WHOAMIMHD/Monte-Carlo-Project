from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from borated_polyethylene_material import BoratedPolyethyleneMaterial
from gold_capture import GoldCapture
from iron_material import IronMaterial
from polyethylene_material import PolyethyleneMaterial


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "results" / "cross_sections"

BARN_TO_CM2 = 1e-24

CHANNEL_LABELS = {
    "elastic": "Elastic scattering",
    "capture": "Radiative capture",
    "inelastic": "Inelastic scattering",
    "nalpha": r"$^{10}$B$(n,\alpha)$",
}


def energy_grid(material, total_tables, grid_csv, energy_column, to_mev):
    """Reuse the inspection grid and add the evaluated-total tabulation points."""
    data = np.genfromtxt(grid_csv, delimiter=",", names=True)
    parts = [data[energy_column] * to_mev]

    for table in total_tables.values():
        energies = table.energies_mev
        parts.append(energies)

        # Sample immediately below duplicate knots to show table jumps.
        repeated = energies[:-1][np.diff(energies) == 0]
        parts.append(np.nextafter(repeated, -np.inf))

    lower = max(
        material.minimum_mev,
        *(table.minimum_mev for table in total_tables.values()),
    )
    upper = min(
        material.maximum_mev,
        *(table.maximum_mev for table in total_tables.values()),
        20.0,
    )
    energies = np.unique(np.concatenate(parts + [np.array([lower, upper])]))
    return energies[(energies >= lower) & (energies <= upper)]


def cross_sections(material, energies, total_tables):
    """Compute evaluated totals and group retained channels by reaction."""
    evaluated = np.zeros_like(energies)
    for isotope, table in total_tables.items():
        evaluated += (
            material.atom_densities[isotope]
            * table(energies)
            * BARN_TO_CM2
        )

    retained = {
        reaction: np.zeros_like(energies) for reaction in CHANNEL_LABELS
    }
    for index, energy in enumerate(energies):
        for channel, sigma in material.macroscopic(float(energy)).items():
            # PE channels use names such as H1_elastic; Fe uses elastic.
            reaction = channel.rsplit("_", 1)[-1]
            retained[reaction][index] += sigma

    return evaluated, retained


def save_plot(title, filename, energies, evaluated, retained):
    energies_ev = energies * 1e6
    retained_total = np.sum(list(retained.values()), axis=0)
    remaining_percent = np.divide(
        100.0 * (evaluated - retained_total),
        evaluated,
        out=np.full_like(evaluated, np.nan),
        where=evaluated > 0,
    )

    fig, (upper, lower) = plt.subplots(
        2, 1, figsize=(7.4, 5.2), sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
        layout="constrained",
    )
    upper.loglog(energies_ev, evaluated, color="black", label="Evaluated total")
    for reaction, values in retained.items():
        if np.any(values > 0):
            upper.loglog(
                energies_ev,
                np.where(values > 0, values, np.nan),
                label=CHANNEL_LABELS[reaction],
            )

    upper.set_title(title)
    upper.set_ylabel(r"Macroscopic cross section (cm$^{-1}$)")
    upper.legend(fontsize=8, loc="best")

    lower.semilogx(energies_ev, remaining_percent, color="tab:blue")
    lower.axhline(0, color="0.5", linewidth=0.8)
    lower.set_xlabel("Neutron energy (eV)")
    lower.set_ylabel("Remaining / total (%)")

    for axis in (upper, lower):
        axis.grid(True, which="major", alpha=0.25)

    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    cases = (
        (
            "Polyethylene", "xs_polyethylene.png", PolyethyleneMaterial(),
            "polyethylene_residual.csv", "energy_MeV", 1.0,
        ),
        (
            "Borated polyethylene", "xs_borated_polyethylene.png",
            BoratedPolyethyleneMaterial(),
            "borated_polyethylene_residual.csv", "energy_MeV", 1.0,
        ),
        (
            "Natural iron", "xs_iron.png", IronMaterial(),
            "iron_comparison.csv", "energy_eV", 1e-6,
        ),
    )
    for title, filename, material, grid_file, column, to_mev in cases:
        totals = {
            isotope: GoldCapture(
                DATA_DIR / isotope / f"{isotope}_total_pointwise.txt"
            )
            for isotope in material.atom_densities
        }
        energies = energy_grid(
            material, totals, OUTPUT_DIR / grid_file, column, to_mev
        )
        evaluated, retained = cross_sections(material, energies, totals)
        save_plot(title, filename, energies, evaluated, retained)


if __name__ == "__main__":
    main()