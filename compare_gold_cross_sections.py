import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gold_capture import GoldCapture


DATA_DIR = Path(r"D:\m2\MonteCarloPro\E4R19604_e4")


def main():
    parser = argparse.ArgumentParser(
        description="Compare Au-197 total, elastic, and capture cross sections."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    total = GoldCapture(DATA_DIR / "Au197_total_pointwise.txt")
    elastic = GoldCapture(DATA_DIR / "Au197_elastic_pointwise.txt")
    capture = GoldCapture(DATA_DIR / "Au197_capture_pointwise.txt")

    tables = (total, elastic, capture)

    # Compare only the energy range covered by all three tables.
    minimum = max(table.minimum_mev for table in tables)
    maximum = min(table.maximum_mev for table in tables)

    if minimum >= maximum:
        raise ValueError("The tables have no shared energy interval.")

    # Use every original energy from all three tables.
    combined_grid = np.unique(
        np.concatenate([table.energies_mev for table in tables])
    )
    combined_grid = combined_grid[
        (combined_grid >= minimum) & (combined_grid <= maximum)
    ]

    # Include values immediately below repeated-energy jumps.
    # This checks both sides of each discontinuity.
    left_probes = []

    for table in tables:
        repeated = np.diff(table.energies_mev) == 0
        jump_energies = table.energies_mev[:-1][repeated]
        left_probes.extend(np.nextafter(jump_energies, -np.inf))

    energy_mev = np.unique(
        np.concatenate((combined_grid, np.asarray(left_probes)))
    )
    energy_mev = energy_mev[
        (energy_mev >= minimum) & (energy_mev <= maximum)
    ]
    energy_ev = energy_mev * 1e6

    sigma_total = total(energy_mev)
    sigma_elastic = elastic(energy_mev)
    sigma_capture = capture(energy_mev)

    residual = sigma_total - sigma_elastic - sigma_capture

    # Numerical comparison tolerance, not a physical uncertainty.
    tolerance = 1e-8 + 1e-5 * np.maximum.reduce([
        np.abs(sigma_total),
        np.abs(sigma_elastic) + np.abs(sigma_capture),
    ])
    negative = residual < -tolerance

    residual_fraction = np.divide(
        residual,
        sigma_total,
        out=np.full_like(residual, np.nan),
        where=sigma_total > 0,
    )

    minimum_index = int(np.argmin(residual))
    finite_fraction = np.isfinite(residual_fraction)

    lines = [
        "Au-197 cross-section comparison",
        "Library: ENDF/B-VIII.1",
        f"Shared energy range: {minimum * 1e6:.8g} "
        f"to {maximum * 1e6:.8g} eV",
        f"Number of comparison energies: {len(energy_mev)}",
        f"Significantly negative residuals: {np.count_nonzero(negative)}",
        f"Minimum residual: {residual[minimum_index]:.8e} barns",
        f"Energy at minimum residual: {energy_ev[minimum_index]:.8g} eV",
        "Comparison tolerance: 1e-8 barns + 1e-5 times cross-section scale",
    ]

    if np.any(finite_fraction):
        maximum_fraction_index = int(
            np.nanargmax(residual_fraction)
        )
        lines.extend([
            f"Largest residual fraction: "
            f"{residual_fraction[maximum_fraction_index]:.6%}",
            f"Energy at largest residual fraction: "
            f"{energy_ev[maximum_fraction_index]:.8g} eV",
        ])

    if np.any(negative):
        lines.append(
            "Investigate the negative residuals before using these "
            "tables together for reaction sampling."
        )

    summary = "\n".join(lines) + "\n"
    print(summary)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    for values, label in (
        (sigma_total, "Total"),
        (sigma_elastic, "Elastic"),
        (sigma_capture, "Capture"),
    ):
        positive_values = np.ma.masked_where(values <= 0, values)
        axes[0].loglog(energy_ev, positive_values, label=label)

    axes[0].set_ylabel("Cross section (barns)")
    axes[0].set_title("Au-197 — ENDF/B-VIII.1")
    axes[0].legend()

    axes[1].semilogx(energy_ev, residual_fraction)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("Neutron energy (eV)")
    axes[1].set_ylabel("Other / total")

    for ax in axes:
        ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "cross_sections"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            results_dir / "gold_cross_section_comparison.png",
            dpi=300,
        )
        (results_dir / "gold_cross_section_comparison.txt").write_text(
            summary, encoding="utf-8"
        )

        np.savetxt(
            results_dir / "gold_cross_section_comparison.csv",
            np.column_stack((
                energy_ev,
                sigma_total,
                sigma_elastic,
                sigma_capture,
                residual,
                residual_fraction,
            )),
            delimiter=",",
            header=(
                "energy_eV,total_barns,elastic_barns,capture_barns,"
                "other_barns,other_fraction"
            ),
            comments="",
        )
        print(f"Results saved in {results_dir}")

    plt.show()


if __name__ == "__main__":
    main()