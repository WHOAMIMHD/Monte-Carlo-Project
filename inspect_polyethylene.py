import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gold_capture import GoldCapture
from inspect_carbon import CarbonInelastic


PROJECT_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(
        description="Inspect omitted reaction contributions in polyethylene."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    hydrogen_dir = PROJECT_DIR / "data" / "H1"
    carbon_dir = PROJECT_DIR / "data" / "C12"

    h_total = GoldCapture(hydrogen_dir / "H1_total_pointwise.txt")
    h_elastic = GoldCapture(hydrogen_dir / "H1_elastic_pointwise.txt")
    h_capture = GoldCapture(hydrogen_dir / "H1_capture_pointwise.txt")

    c_total = GoldCapture(carbon_dir / "C12_total_pointwise.txt")
    c_elastic = GoldCapture(carbon_dir / "C12_elastic_pointwise.txt")
    c_capture = GoldCapture(carbon_dir / "C12_capture_pointwise.txt")
    c_inelastic = CarbonInelastic(
        carbon_dir / "C12_inelastic_pointwise.txt"
    )

    ordinary_tables = (
        h_total, h_elastic, h_capture,
        c_total, c_elastic, c_capture,
    )
    all_tables = ordinary_tables + (c_inelastic.table,)

    minimum = max(table.minimum_mev for table in ordinary_tables)
    maximum = min(table.maximum_mev for table in all_tables)

    if minimum >= maximum:
        raise ValueError("No shared energy range.")

    grid_parts = [table.energies_mev for table in all_tables]

    for table in all_tables:
        repeated = np.diff(table.energies_mev) == 0
        grid_parts.append(
            np.nextafter(table.energies_mev[:-1][repeated], -np.inf)
        )

    energies = np.unique(np.concatenate(grid_parts))
    energies = energies[
        (energies >= minimum) & (energies <= maximum)
    ]

    def mixture_values(energy):
        # Cross-section sums per one carbon atom and two hydrogen atoms.
        evaluated = 2 * h_total(energy) + c_total(energy)

        retained = (
            2 * (h_elastic(energy) + h_capture(energy))
            + c_elastic(energy)
            + c_capture(energy)
            + c_inelastic(energy)
        )
        return evaluated, retained

    evaluated, retained = mixture_values(energies)
    residual = evaluated - retained

    fraction = np.divide(
        residual,
        evaluated,
        out=np.full_like(residual, np.nan),
        where=evaluated > 0,
    )

    lines = [
        "Polyethylene reaction-channel comparison",
        "Composition approximation: H-1 and C-12",
        "Atomic ratio H:C = 2:1",
        "Retained hydrogen channels: elastic and capture",
        "Retained carbon channels: elastic, capture, and inelastic",
        f"Shared range: {minimum:.8g} to {maximum:.8g} MeV",
        "",
        "Energy_MeV | Remaining fraction of mixture total",
    ]

    examples = np.array([0.1, 1.0, 2.0, 5.0, 8.0, 10.0, 15.0, 20.0])
    examples = examples[
        (examples >= minimum) & (examples <= maximum)
    ]

    for energy in examples:
        full_value, model_value = mixture_values(energy)
        relative = (full_value - model_value) / full_value
        lines.append(f"{energy:10.4g} | {relative:.6%}")

    finite_indices = np.flatnonzero(np.isfinite(fraction))
    if finite_indices.size:
        peak_index = finite_indices[
            np.argmax(fraction[finite_indices])
        ]
        lines.extend([
            "",
            f"Maximum remaining fraction: {fraction[peak_index]:.6%}",
            f"Energy there: {energies[peak_index]:.8g} MeV",
        ])

    summary = "\n".join(lines) + "\n"
    print(summary)

    # Focus on the fast-neutron range relevant to the discrepancy.
    visible = energies >= 0.01

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.semilogx(energies[visible], 100 * fraction[visible])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Neutron energy (MeV)")
    ax.set_ylabel("Remaining / evaluated total (%)")
    ax.set_title("Polyethylene — omitted reaction contribution")
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()

    if args.save_results:
        results_dir = PROJECT_DIR / "results" / "cross_sections"
        results_dir.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            results_dir / "polyethylene_residual.png", dpi=300
        )
        (results_dir / "polyethylene_residual.txt").write_text(
            summary, encoding="utf-8"
        )
        np.savetxt(
            results_dir / "polyethylene_residual.csv",
            np.column_stack((energies, evaluated, retained, fraction)),
            delimiter=",",
            header=(
                "energy_MeV,evaluated_sum_barns,"
                "retained_sum_barns,remaining_fraction"
            ),
            comments="",
        )
        print(f"Results saved in {results_dir}")

    plt.show()


if __name__ == "__main__":
    main()