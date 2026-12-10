import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gold_capture import GoldCapture
from inspect_carbon import (
    CarbonInelastic as ThresholdInelastic,
    check_linear_interpolation,
)
from polyethylene_material import H1_MOLAR_MASS, C12_MOLAR_MASS


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

MOLAR_MASSES = {
    "H1": H1_MOLAR_MASS,
    "C12": C12_MOLAR_MASS,
    "B10": 10.01293695,
    "B11": 11.00930536,
}

# Documented composition assumptions.
BORON_MASS_FRACTION = 0.05
B10_ATOMIC_FRACTION = 0.199
B11_ATOMIC_FRACTION = 0.801

RETAINED_CHANNELS = {
    "H1": ("elastic", "capture"),
    "C12": ("elastic", "capture", "inelastic"),
    "B10": ("elastic", "capture", "nalpha"),
    "B11": ("elastic", "capture", "inelastic"),
}


def mixture_mass_fractions():
    """Return isotope mass fractions for 5 wt% natural-boron polyethylene."""
    polymer_fraction = 1.0 - BORON_MASS_FRACTION

    repeat_unit_mass = (
        2 * MOLAR_MASSES["H1"] + MOLAR_MASSES["C12"]
    )
    average_boron_mass = (
        B10_ATOMIC_FRACTION * MOLAR_MASSES["B10"]
        + B11_ATOMIC_FRACTION * MOLAR_MASSES["B11"]
    )

    return {
        "H1": (
            polymer_fraction
            * 2 * MOLAR_MASSES["H1"] / repeat_unit_mass
        ),
        "C12": (
            polymer_fraction
            * MOLAR_MASSES["C12"] / repeat_unit_mass
        ),
        "B10": (
            BORON_MASS_FRACTION
            * B10_ATOMIC_FRACTION
            * MOLAR_MASSES["B10"] / average_boron_mass
        ),
        "B11": (
            BORON_MASS_FRACTION
            * B11_ATOMIC_FRACTION
            * MOLAR_MASSES["B11"] / average_boron_mass
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Inspect omitted channels in borated polyethylene."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    mass_fractions = mixture_mass_fractions()

    if not np.isclose(sum(mass_fractions.values()), 1.0):
        raise ValueError("Mass fractions do not sum to one.")

    totals = {}
    reactions = {}
    raw_tables = []
    lower_limits = []
    upper_limits = []

    for isotope, channels in RETAINED_CHANNELS.items():
        isotope_dir = DATA_DIR / isotope

        total_path = isotope_dir / f"{isotope}_total_pointwise.txt"
        check_linear_interpolation(total_path)
        totals[isotope] = GoldCapture(total_path)

        raw_tables.append(totals[isotope])
        lower_limits.append(totals[isotope].minimum_mev)
        upper_limits.append(totals[isotope].maximum_mev)

        reactions[isotope] = {}

        for channel in channels:
            path = isotope_dir / f"{isotope}_{channel}_pointwise.txt"
            check_linear_interpolation(path)

            if channel == "inelastic":
                table = ThresholdInelastic(path)
                raw_tables.append(table.table)
            else:
                table = GoldCapture(path)
                raw_tables.append(table)
                lower_limits.append(table.minimum_mev)

            reactions[isotope][channel] = table
            upper_limits.append(table.maximum_mev)

    minimum = max(lower_limits)
    maximum = min(upper_limits)

    if minimum >= maximum:
        raise ValueError("The mixture tables have no shared energy range.")

    grid_parts = []

    for table in raw_tables:
        grid_parts.append(table.energies_mev)
        repeated = np.diff(table.energies_mev) == 0
        grid_parts.append(
            np.nextafter(table.energies_mev[:-1][repeated], -np.inf)
        )

    energies = np.unique(np.concatenate(grid_parts))
    energies = energies[
        (energies >= minimum) & (energies <= maximum)
    ]

    def mixture_values(energy):
        evaluated = np.zeros_like(np.asarray(energy, dtype=float))
        retained = np.zeros_like(evaluated)

        for isotope, fraction in mass_fractions.items():
            # The common density, Avogadro, and barn factors cancel.
            weight = fraction / MOLAR_MASSES[isotope]

            evaluated = evaluated + weight * totals[isotope](energy)

            for table in reactions[isotope].values():
                retained = retained + weight * table(energy)

        return evaluated, retained

    evaluated, retained = mixture_values(energies)
    residual = evaluated - retained

    relative = np.divide(
        residual,
        evaluated,
        out=np.full_like(residual, np.nan),
        where=evaluated > 0,
    )

    lines = [
        "Borated polyethylene comparison",
        "Assumed elemental boron loading: 5% by mass",
        "Boron atomic fractions: B-10 = 19.9%, B-11 = 80.1%",
        "",
        "Mass fractions in the complete material:",
    ]

    for isotope, fraction in mass_fractions.items():
        lines.append(f"  {isotope}: {fraction:.6%}")

    lines.extend([
        "",
        f"Shared range: {minimum:.8g} to {maximum:.8g} MeV",
        "",
        "Energy_MeV | Remaining fraction of evaluated mixture total",
    ])

    examples = np.array([
        0.0253e-6, 1e-6, 0.1, 1.0, 2.0, 5.0,
        8.0, 10.0, 15.0, 20.0,
    ])
    examples = examples[
        (examples >= minimum) & (examples <= maximum)
    ]

    for energy in examples:
        full, model = mixture_values(energy)
        fraction = float((full - model) / full)
        lines.append(f"{energy:12.6g} | {fraction:.6%}")

    finite_indices = np.flatnonzero(np.isfinite(relative))

    if finite_indices.size:
        for label, index in (
            (
                "Minimum",
                finite_indices[np.argmin(relative[finite_indices])],
            ),
            (
                "Maximum",
                finite_indices[np.argmax(relative[finite_indices])],
            ),
        ):
            lines.extend([
                "",
                f"{label} relative residual: {relative[index]:.8%}",
                f"Energy there: {energies[index]:.10g} MeV",
            ])

    summary = "\n".join(lines) + "\n"
    print(summary)

    visible = energies >= 0.01

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.semilogx(energies[visible], 100 * relative[visible])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Neutron energy (MeV)")
    ax.set_ylabel("Remaining / evaluated total (%)")
    ax.set_title("5 wt% borated polyethylene — omitted channels")
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()

    if args.save_results:
        results_dir = PROJECT_DIR / "results" / "cross_sections"
        results_dir.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            results_dir / "borated_polyethylene_residual.png",
            dpi=300,
        )
        (results_dir / "borated_polyethylene_residual.txt").write_text(
            summary, encoding="utf-8"
        )
        np.savetxt(
            results_dir / "borated_polyethylene_residual.csv",
            np.column_stack((energies, relative)),
            delimiter=",",
            header="energy_MeV,remaining_fraction",
            comments="",
        )
        print(f"Results saved in {results_dir}")

    plt.show()


if __name__ == "__main__":
    main()