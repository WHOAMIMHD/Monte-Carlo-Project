import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gold_capture import GoldCapture


DATA_DIR = Path(r"D:\m2\MonteCarloPro\E4R19604_e4")


class GoldInelastic:
    """Inelastic cross section in barns for neutron energies in MeV."""

    def __init__(self, path):
        self.table = GoldCapture(path)
        self.threshold_mev = self.table.minimum_mev
        self.maximum_mev = self.table.maximum_mev

        if self.table.cross_sections_barns[0] != 0:
            raise ValueError(
                "Expected a zero cross section at the inelastic threshold."
            )

    def __call__(self, energy_mev):
        query = np.asarray(energy_mev, dtype=float)

        if not np.all(np.isfinite(query)) or np.any(query < 0):
            raise ValueError("Energies must be finite and nonnegative.")

        if np.any(query > self.maximum_mev):
            raise ValueError("Energy exceeds the inelastic table maximum.")

        flat_query = query.ravel()
        result = np.zeros_like(flat_query)

        above_threshold = flat_query >= self.threshold_mev
        result[above_threshold] = self.table(
            flat_query[above_threshold]
        )

        result = result.reshape(query.shape)

        if query.ndim == 0:
            return float(result)

        return result


def main():
    parser = argparse.ArgumentParser(
        description="Compare Au-197 inelastic scattering with the residual."
    )
    parser.add_argument(
        "--save-results",
        action="store_true",
        help="Save the graph, numerical table, and diagnostics.",
    )
    args = parser.parse_args()

    total = GoldCapture(DATA_DIR / "Au197_total_pointwise.txt")
    elastic = GoldCapture(DATA_DIR / "Au197_elastic_pointwise.txt")
    capture = GoldCapture(DATA_DIR / "Au197_capture_pointwise.txt")
    inelastic = GoldInelastic(
        DATA_DIR / "Au197_inelastic_pointwise.txt"
    )

    tables = (total, elastic, capture, inelastic.table)

    # Inelastic scattering is zero below its threshold.
    minimum = max(
        total.minimum_mev,
        elastic.minimum_mev,
        capture.minimum_mev,
    )
    maximum = min(table.maximum_mev for table in tables)

    if minimum >= maximum:
        raise ValueError("The tables have no shared energy range.")

    grid_parts = [table.energies_mev for table in tables]

    # Include the left side of repeated-energy discontinuities.
    # Exact repeated energies use the last listed value.
    for table in tables:
        repeated = np.diff(table.energies_mev) == 0
        jump_energies = table.energies_mev[:-1][repeated]
        grid_parts.append(np.nextafter(jump_energies, -np.inf))

    energy_mev = np.unique(np.concatenate(grid_parts))
    energy_mev = energy_mev[
        (energy_mev >= minimum) & (energy_mev <= maximum)
    ]
    energy_ev = energy_mev * 1e6

    sigma_total = total(energy_mev)
    sigma_elastic = elastic(energy_mev)
    sigma_capture = capture(energy_mev)
    sigma_inelastic = inelastic(energy_mev)

    original_residual = sigma_total - sigma_elastic - sigma_capture
    remaining_residual = original_residual - sigma_inelastic

    remaining_fraction = np.divide(
        remaining_residual,
        sigma_total,
        out=np.full_like(remaining_residual, np.nan),
        where=sigma_total > 0,
    )

    # Numerical consistency tolerance, not a physical uncertainty.
    component_sum = sigma_elastic + sigma_capture + sigma_inelastic
    tolerance = 1e-8 + 1e-5 * np.maximum(
        np.abs(sigma_total),
        np.abs(component_sum),
    )
    negative = remaining_residual < -tolerance

    threshold_check = (
        inelastic(inelastic.threshold_mev * 0.5) == 0
        and inelastic(inelastic.threshold_mev) == 0
    )

    lines = [
        "Au-197 inelastic comparison",
        "Library: ENDF/B-VIII.1",
        f"Threshold: {inelastic.threshold_mev:.8g} MeV",
        f"Threshold check passed: {threshold_check}",
        f"Compared energy range: {minimum:.8g} to {maximum:.8g} MeV",
        f"Number of comparison energies: {len(energy_mev)}",
        f"Negative residuals beyond numerical tolerance: "
        f"{np.count_nonzero(negative)}",
        "Tolerance: 1e-8 barns + 1e-5 times cross-section scale",
        "",
        "Selected energies:",
        "Energy_MeV | Original_other_b | Inelastic_b | "
        "Remaining_b | Remaining/total",
    ]

    example_mev = np.array([
        0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0
    ])
    example_mev = example_mev[
        (example_mev >= minimum) & (example_mev <= maximum)
    ]

    for energy in example_mev:
        total_value = total(energy)
        other_value = (
            total_value - elastic(energy) - capture(energy)
        )
        inelastic_value = inelastic(energy)
        remaining = other_value - inelastic_value

        fraction = (
            remaining / total_value
            if total_value > 0
            else np.nan
        )

        lines.append(
            f"{energy:10.4g} | "
            f"{other_value:16.7g} | "
            f"{inelastic_value:11.7g} | "
            f"{remaining:11.7g} | "
            f"{fraction: .6%}"
        )

    # Inspect the largest absolute and relative negative discrepancies.
    minimum_index = int(np.argmin(remaining_residual))
    finite_indices = np.flatnonzero(np.isfinite(remaining_fraction))

    lines.extend([
        "",
        "Negative residual diagnostics:",
        f"Minimum residual: "
        f"{remaining_residual[minimum_index]:.8e} barns",
        f"Energy at minimum residual: "
        f"{energy_ev[minimum_index]:.10g} eV",
        f"Total cross section there: "
        f"{sigma_total[minimum_index]:.8e} barns",
        f"Elastic cross section there: "
        f"{sigma_elastic[minimum_index]:.8e} barns",
        f"Capture cross section there: "
        f"{sigma_capture[minimum_index]:.8e} barns",
        f"Inelastic cross section there: "
        f"{sigma_inelastic[minimum_index]:.8e} barns",
    ])

    if finite_indices.size:
        relative_index = finite_indices[
            np.argmin(remaining_fraction[finite_indices])
        ]
        lines.extend([
            f"Minimum relative residual: "
            f"{remaining_fraction[relative_index]:.8%}",
            f"Energy at minimum relative residual: "
            f"{energy_ev[relative_index]:.10g} eV",
            f"Absolute residual there: "
            f"{remaining_residual[relative_index]:.8e} barns",
        ])

    if np.any(negative):
        lines.append(
            "\nNegative residuals require inspection before reaction sampling."
        )

    summary = "\n".join(lines) + "\n"
    print(summary)

    fig, axes = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True
    )

    # Linear vertical axes preserve zero and negative residual values.
    axes[0].semilogx(
        energy_ev,
        original_residual,
        label="Total - elastic - capture",
    )
    axes[0].semilogx(
        energy_ev,
        sigma_inelastic,
        linestyle="--",
        label="Inelastic",
    )
    axes[0].set_ylabel("Cross section (barns)")
    axes[0].set_title(
        "Au-197 — contribution of inelastic scattering"
    )
    axes[0].legend()

    axes[1].semilogx(energy_ev, remaining_fraction)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("Neutron energy (eV)")
    axes[1].set_ylabel("Remaining / total")

    for ax in axes:
        ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent
            / "results"
            / "cross_sections"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            results_dir / "gold_inelastic_comparison.png",
            dpi=300,
        )

        (results_dir / "gold_inelastic_comparison.txt").write_text(
            summary,
            encoding="utf-8",
        )

        np.savetxt(
            results_dir / "gold_inelastic_comparison.csv",
            np.column_stack((
                energy_ev,
                sigma_total,
                sigma_elastic,
                sigma_capture,
                sigma_inelastic,
                original_residual,
                remaining_residual,
                remaining_fraction,
            )),
            delimiter=",",
            header=(
                "energy_eV,total_barns,elastic_barns,capture_barns,"
                "inelastic_barns,original_other_barns,"
                "remaining_barns,remaining_fraction"
            ),
            comments="",
        )

        print(f"Results saved in {results_dir}")

    plt.show()


if __name__ == "__main__":
    main()