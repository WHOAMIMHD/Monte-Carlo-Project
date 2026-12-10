import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gold_capture import GoldCapture
from inspect_carbon import check_linear_interpolation


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "B10"


def main():
    parser = argparse.ArgumentParser(
        description="Inspect B-10 reaction cross sections."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    paths = {
        "Total": DATA_DIR / "B10_total_pointwise.txt",
        "Elastic": DATA_DIR / "B10_elastic_pointwise.txt",
        "Radiative capture": DATA_DIR / "B10_capture_pointwise.txt",
        "(n,alpha)": DATA_DIR / "B10_nalpha_pointwise.txt",
    }

    tables = {}

    for name, path in paths.items():
        check_linear_interpolation(path)
        tables[name] = GoldCapture(path)

    minimum = max(table.minimum_mev for table in tables.values())
    maximum = min(table.maximum_mev for table in tables.values())

    if minimum >= maximum:
        raise ValueError("The tables have no shared energy range.")

    grid_parts = []
    lines = ["B-10 cross-section inspection", ""]

    for name, table in tables.items():
        grid_parts.append(table.energies_mev)

        repeated = np.diff(table.energies_mev) == 0
        repeated_energies = table.energies_mev[:-1][repeated]
        grid_parts.append(np.nextafter(repeated_energies, -np.inf))

        lines.extend([
            name,
            f"  Number of rows: {len(table.energies_ev)}",
            f"  Energy range: {table.energies_ev[0]:.10g} "
            f"to {table.energies_ev[-1]:.10g} eV",
            f"  Repeated adjacent energies: {np.count_nonzero(repeated)}",
        ])

    energies = np.unique(np.concatenate(grid_parts))
    energies = energies[
        (energies >= minimum) & (energies <= maximum)
    ]
    energies_ev = energies * 1e6

    total = tables["Total"](energies)
    elastic = tables["Elastic"](energies)
    capture = tables["Radiative capture"](energies)
    nalpha = tables["(n,alpha)"](energies)

    component_sum = elastic + capture + nalpha
    residual = total - component_sum

    relative_residual = np.divide(
        residual,
        total,
        out=np.full_like(residual, np.nan),
        where=total > 0,
    )

    # Numerical comparison tolerance, not a physical uncertainty.
    tolerance = 1e-8 + 1e-5 * np.maximum(
        np.abs(total), np.abs(component_sum)
    )
    negative = residual < -tolerance

    minimum_index = int(np.argmin(residual))
    maximum_index = int(np.argmax(residual))

    lines.extend([
        "",
        f"Shared range: {minimum:.10g} to {maximum:.10g} MeV",
        f"Negative residuals beyond numerical tolerance: "
        f"{np.count_nonzero(negative)}",
        f"Minimum residual: {residual[minimum_index]:.8e} barns",
        f"Energy there: {energies_ev[minimum_index]:.10g} eV",
        f"Maximum residual: {residual[maximum_index]:.8e} barns",
        f"Energy there: {energies_ev[maximum_index]:.10g} eV",
    ])

    finite_indices = np.flatnonzero(np.isfinite(relative_residual))

    if finite_indices.size:
        for label, index in (
            (
                "Minimum",
                finite_indices[
                    np.argmin(relative_residual[finite_indices])
                ],
            ),
            (
                "Maximum",
                finite_indices[
                    np.argmax(relative_residual[finite_indices])
                ],
            ),
        ):
            lines.extend([
                f"{label} relative residual: "
                f"{relative_residual[index]:.8%}",
                f"Energy there: {energies_ev[index]:.10g} eV",
            ])

    lines.extend([
        "",
        "Selected energies:",
        "Energy_MeV | Total_b | Elastic_b | Capture_b | "
        "Nalpha_b | Remaining/total",
    ])

    examples = np.array([
        0.0253e-6, 1e-6, 0.1, 1.0, 2.0, 5.0, 10.0, 20.0
    ])
    examples = examples[
        (examples >= minimum) & (examples <= maximum)
    ]

    for energy in examples:
        full = tables["Total"](energy)
        el = tables["Elastic"](energy)
        cap = tables["Radiative capture"](energy)
        alpha = tables["(n,alpha)"](energy)

        remaining = full - el - cap - alpha
        fraction = remaining / full if full > 0 else np.nan

        lines.append(
            f"{energy:.8g} | {full:.8g} | {el:.8g} | "
            f"{cap:.8g} | {alpha:.8g} | {fraction:.6%}"
        )

    summary = "\n".join(lines) + "\n"
    print(summary)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    for name, table in tables.items():
        visible_values = np.ma.masked_where(
            table.cross_sections_barns <= 0,
            table.cross_sections_barns,
        )
        axes[0].loglog(
            table.energies_ev,
            visible_values,
            label=name,
        )

    axes[0].set_title("B-10 cross sections")
    axes[0].set_ylabel("Cross section (barns)")
    axes[0].legend()

    axes[1].semilogx(energies_ev, relative_residual)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("Neutron energy (eV)")
    axes[1].set_ylabel("Remaining / total")

    for ax in axes:
        ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()

    if args.save_results:
        results_dir = PROJECT_DIR / "results" / "cross_sections"
        results_dir.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            results_dir / "boron10_cross_sections.png",
            dpi=300,
        )
        (results_dir / "boron10_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        np.savetxt(
            results_dir / "boron10_comparison.csv",
            np.column_stack((
                energies_ev,
                total,
                elastic,
                capture,
                nalpha,
                residual,
                relative_residual,
            )),
            delimiter=",",
            header=(
                "energy_eV,total_barns,elastic_barns,capture_barns,"
                "nalpha_barns,residual_barns,relative_residual"
            ),
            comments="",
        )
        print(f"Results saved in {results_dir}")

    plt.show()


if __name__ == "__main__":
    main()