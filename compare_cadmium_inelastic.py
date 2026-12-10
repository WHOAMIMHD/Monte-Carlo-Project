import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gold_capture import GoldCapture
from inspect_carbon import (
    CarbonInelastic as ThresholdInelastic,
    check_linear_interpolation,
)


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "Cd"


def main():
    parser = argparse.ArgumentParser(
        description="Compare cadmium inelastic scattering with the residual."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    paths = {
        "Total": DATA_DIR / "Cd_total_pointwise.txt",
        "Elastic": DATA_DIR / "Cd_elastic_pointwise.txt",
        "Capture": DATA_DIR / "Cd_capture_pointwise.txt",
        "Inelastic": DATA_DIR / "Cd_inelastic_pointwise.txt",
    }

    for path in paths.values():
        check_linear_interpolation(path)

    total = GoldCapture(paths["Total"])
    elastic = GoldCapture(paths["Elastic"])
    capture = GoldCapture(paths["Capture"])
    inelastic = ThresholdInelastic(paths["Inelastic"])

    raw_tables = (
        total,
        elastic,
        capture,
        inelastic.table,
    )

    # The inelastic cross section is zero below its table threshold.
    minimum = max(
        total.minimum_mev,
        elastic.minimum_mev,
        capture.minimum_mev,
    )
    maximum = min(table.maximum_mev for table in raw_tables)

    if minimum >= maximum:
        raise ValueError("The cadmium tables have no shared energy range.")

    grid_parts = []

    for table in raw_tables:
        grid_parts.append(table.energies_mev)

        repeated = np.diff(table.energies_mev) == 0
        repeated_energies = table.energies_mev[:-1][repeated]

        # Include the left side of tabulated discontinuities.
        grid_parts.append(np.nextafter(repeated_energies, -np.inf))

    energies = np.unique(np.concatenate(grid_parts))
    energies = energies[
        (energies >= minimum) & (energies <= maximum)
    ]
    energies_ev = energies * 1e6

    sigma_total = total(energies)
    sigma_elastic = elastic(energies)
    sigma_capture = capture(energies)
    sigma_inelastic = inelastic(energies)

    original_residual = sigma_total - sigma_elastic - sigma_capture
    residual = original_residual - sigma_inelastic

    relative_residual = np.divide(
        residual,
        sigma_total,
        out=np.full_like(residual, np.nan),
        where=sigma_total > 0,
    )

    component_sum = sigma_elastic + sigma_capture + sigma_inelastic

    # Numerical consistency tolerance, not a physical uncertainty.
    tolerance = 1e-8 + 1e-5 * np.maximum(
        np.abs(sigma_total),
        np.abs(component_sum),
    )
    negative = residual < -tolerance

    threshold_check = (
        inelastic(inelastic.threshold_mev * 0.5) == 0
        and inelastic(inelastic.threshold_mev) == 0
    )

    minimum_index = int(np.argmin(residual))
    maximum_index = int(np.argmax(residual))

    lines = [
        "Natural-cadmium inelastic comparison",
        "Selected library: ENDF/B-VI",
        f"Inelastic threshold: {inelastic.threshold_mev:.12g} MeV",
        f"Threshold check passed: {threshold_check}",
        f"Shared range: {minimum:.10g} to {maximum:.10g} MeV",
        f"Negative residuals beyond numerical tolerance: "
        f"{np.count_nonzero(negative)}",
        f"Minimum residual: {residual[minimum_index]:.8e} barns",
        f"Energy there: {energies_ev[minimum_index]:.10g} eV",
        f"Maximum residual: {residual[maximum_index]:.8e} barns",
        f"Energy there: {energies_ev[maximum_index]:.10g} eV",
    ]

    finite_indices = np.flatnonzero(np.isfinite(relative_residual))

    if finite_indices.size:
        minimum_relative_index = finite_indices[
            np.argmin(relative_residual[finite_indices])
        ]
        maximum_relative_index = finite_indices[
            np.argmax(relative_residual[finite_indices])
        ]

        lines.extend([
            f"Minimum relative residual: "
            f"{relative_residual[minimum_relative_index]:.8%}",
            f"Energy there: "
            f"{energies_ev[minimum_relative_index]:.10g} eV",
            f"Maximum relative residual: "
            f"{relative_residual[maximum_relative_index]:.8%}",
            f"Energy there: "
            f"{energies_ev[maximum_relative_index]:.10g} eV",
        ])

    lines.extend([
        "",
        "Selected energies:",
        "Energy_MeV | Original_other_b | Inelastic_b | "
        "Remaining_b | Remaining/total",
    ])

    examples = np.array([
        0.0253e-6,
        1e-6,
        0.1,
        0.5,
        1.0,
        2.0,
        5.0,
        10.0,
        20.0,
    ])
    examples = examples[
        (examples >= minimum) & (examples <= maximum)
    ]

    for energy in examples:
        full = total(energy)
        original_other = full - elastic(energy) - capture(energy)
        inelastic_value = inelastic(energy)
        remaining = original_other - inelastic_value

        fraction = remaining / full if full > 0 else np.nan

        lines.append(
            f"{energy:.8g} | {original_other:.8g} | "
            f"{inelastic_value:.8g} | {remaining:.8g} | "
            f"{fraction:.6%}"
        )

    summary = "\n".join(lines) + "\n"
    print(summary)

    fig, axes = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, layout="constrained"
    )

    axes[0].semilogx(
        energies_ev,
        original_residual,
        label="Total - elastic - capture",
    )
    axes[0].semilogx(
        energies_ev,
        sigma_inelastic,
        linestyle="--",
        label="Inelastic",
    )
    axes[0].set_title("Natural cadmium — inelastic contribution")
    axes[0].set_ylabel("Cross section (barns)")
    axes[0].legend()

    axes[1].semilogx(energies_ev, relative_residual)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("Neutron energy (eV)")
    axes[1].set_ylabel("Remaining / total")

    for ax in axes:
        ax.grid(True, which="both", alpha=0.25)

    if args.save_results:
        results_dir = PROJECT_DIR / "results" / "cross_sections"
        results_dir.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            results_dir / "cadmium_inelastic_comparison.png",
            dpi=300,
        )
        (results_dir / "cadmium_inelastic_comparison.txt").write_text(
            summary, encoding="utf-8"
        )
        np.savetxt(
            results_dir / "cadmium_inelastic_comparison.csv",
            np.column_stack((
                energies_ev,
                sigma_total,
                sigma_elastic,
                sigma_capture,
                sigma_inelastic,
                residual,
                relative_residual,
            )),
            delimiter=",",
            header=(
                "energy_eV,total_barns,elastic_barns,capture_barns,"
                "inelastic_barns,residual_barns,relative_residual"
            ),
            comments="",
        )
        print(f"Results saved in {results_dir}")

    plt.show()


if __name__ == "__main__":
    main()
