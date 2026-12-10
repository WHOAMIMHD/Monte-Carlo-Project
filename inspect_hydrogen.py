import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gold_capture import GoldCapture


DATA_DIR = Path(r"D:\m2\MonteCarloPro\data\H1")


def main():
    parser = argparse.ArgumentParser(
        description="Inspect hydrogen cross sections and their consistency."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    tables = {
        "Total": GoldCapture(DATA_DIR / "H1_total_pointwise.txt"),
        "Elastic": GoldCapture(DATA_DIR / "H1_elastic_pointwise.txt"),
        "Capture": GoldCapture(DATA_DIR / "H1_capture_pointwise.txt"),
    }

    minimum = max(table.minimum_mev for table in tables.values())
    maximum = min(table.maximum_mev for table in tables.values())

    if minimum >= maximum:
        raise ValueError("The hydrogen tables have no shared energy range.")

    grid_parts = []
    lines = ["Hydrogen cross-section inspection", ""]

    for name, table in tables.items():
        grid_parts.append(table.energies_mev)

        repeated = np.diff(table.energies_mev) == 0
        repeated_energies = table.energies_mev[:-1][repeated]
        grid_parts.append(np.nextafter(repeated_energies, -np.inf))

        lines.extend([
            name,
            f"  Number of rows: {len(table.energies_ev)}",
            f"  Energy range: {table.energies_ev[0]:.8g} "
            f"to {table.energies_ev[-1]:.8g} eV",
            f"  Repeated adjacent energies: {np.count_nonzero(repeated)}",
        ])

    energy_mev = np.unique(np.concatenate(grid_parts))
    energy_mev = energy_mev[
        (energy_mev >= minimum) & (energy_mev <= maximum)
    ]
    energy_ev = energy_mev * 1e6

    total = tables["Total"](energy_mev)
    elastic = tables["Elastic"](energy_mev)
    capture = tables["Capture"](energy_mev)

    residual = total - elastic - capture
    relative_residual = np.divide(
        residual,
        total,
        out=np.full_like(residual, np.nan),
        where=total > 0,
    )

    tolerance = 1e-8 + 1e-5 * np.maximum(
        np.abs(total),
        np.abs(elastic) + np.abs(capture),
    )
    negative_count = np.count_nonzero(residual < -tolerance)

    maximum_absolute_index = int(np.argmax(np.abs(residual)))

    lines.extend([
        "",
        f"Shared range: {minimum:.8g} to {maximum:.8g} MeV",
        f"Negative residuals beyond numerical tolerance: {negative_count}",
        f"Largest absolute discrepancy: "
        f"{residual[maximum_absolute_index]:.8e} barns",
        f"Energy at that discrepancy: "
        f"{energy_ev[maximum_absolute_index]:.8g} eV",
    ])

    finite_indices = np.flatnonzero(np.isfinite(relative_residual))

    if finite_indices.size:
        maximum_relative_index = finite_indices[
            np.argmax(np.abs(relative_residual[finite_indices]))
        ]
        lines.extend([
            f"Largest relative discrepancy, including sign: "
            f"{relative_residual[maximum_relative_index]:.8%}",
            f"Energy at that discrepancy: "
            f"{energy_ev[maximum_relative_index]:.8g} eV",
        ])

    summary = "\n".join(lines) + "\n"
    print(summary)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Show each original grid, so its spacing remains visible.
    for name, table in tables.items():
        visible_values = np.ma.masked_where(
            table.cross_sections_barns <= 0,
            table.cross_sections_barns,
        )
        axes[0].loglog(
            table.energies_ev,
            visible_values,
            marker=".",
            markersize=3,
            linewidth=1,
            label=name,
        )

    axes[0].set_ylabel("Cross section (barns)")
    axes[0].set_title("H-1 cross sections — original tabulated points")
    axes[0].legend()

    axes[1].semilogx(energy_ev, relative_residual)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("Neutron energy (eV)")
    axes[1].set_ylabel("(Total - elastic - capture) / total")

    for ax in axes:
        ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "cross_sections"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            results_dir / "hydrogen_cross_sections.png",
            dpi=300,
        )
        (results_dir / "hydrogen_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        np.savetxt(
            results_dir / "hydrogen_comparison.csv",
            np.column_stack((
                energy_ev,
                total,
                elastic,
                capture,
                residual,
                relative_residual,
            )),
            delimiter=",",
            header=(
                "energy_eV,total_barns,elastic_barns,capture_barns,"
                "residual_barns,relative_residual"
            ),
            comments="",
        )
        print(f"Results saved in {results_dir}")

    plt.show()


if __name__ == "__main__":
    main()