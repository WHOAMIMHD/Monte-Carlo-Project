import argparse
import html
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gold_capture import GoldCapture


DATA_DIR = Path(r"D:\m2\MonteCarloPro\data\C12")


def check_linear_interpolation(path):
    """Check that every numerical row specifies Lin-Lin interpolation."""
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(),
        start=1,
    ):
        line = html.unescape(raw_line).strip()
        line = line.removeprefix("\\").removesuffix("\\").strip()

        if not line or line.startswith("#"):
            continue

        fields = line.split()

        if len(fields) != 3 or fields[2].lower() != "lin-lin":
            raise ValueError(
                f"{path.name}, line {line_number}: "
                "expected energy, cross section, and Lin-Lin. "
                f"Found: {line}"
            )


class CarbonInelastic:
    """C-12 inelastic cross section in barns; input energy in MeV."""

    def __init__(self, path):
        self.table = GoldCapture(path)
        self.threshold_mev = self.table.minimum_mev
        self.maximum_mev = self.table.maximum_mev

        if self.table.cross_sections_barns[0] != 0:
            raise ValueError(
                "The inelastic table does not start at zero cross section. "
                "Inspect its first rows before assuming a threshold."
            )

    def __call__(self, energy_mev):
        query = np.asarray(energy_mev, dtype=float)

        if not np.all(np.isfinite(query)) or np.any(query < 0):
            raise ValueError("Energies must be finite and nonnegative.")

        if np.any(query > self.maximum_mev):
            raise ValueError("Energy exceeds the inelastic table maximum.")

        flat_query = query.ravel()
        result = np.zeros_like(flat_query)

        covered = flat_query >= self.threshold_mev
        result[covered] = self.table(flat_query[covered])

        result = result.reshape(query.shape)

        if query.ndim == 0:
            return float(result)

        return result


def main():
    parser = argparse.ArgumentParser(
        description="Inspect C-12 cross sections and their consistency."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    paths = {
        "Total": DATA_DIR / "C12_total_pointwise.txt",
        "Elastic": DATA_DIR / "C12_elastic_pointwise.txt",
        "Capture": DATA_DIR / "C12_capture_pointwise.txt",
        "Inelastic": DATA_DIR / "C12_inelastic_pointwise.txt",
    }

    for path in paths.values():
        check_linear_interpolation(path)

    total = GoldCapture(paths["Total"])
    elastic = GoldCapture(paths["Elastic"])
    capture = GoldCapture(paths["Capture"])
    inelastic = CarbonInelastic(paths["Inelastic"])

    tables = {
        "Total": total,
        "Elastic": elastic,
        "Capture": capture,
        "Inelastic": inelastic.table,
    }

    # Below its threshold, inelastic scattering is explicitly zero.
    minimum = max(
        total.minimum_mev,
        elastic.minimum_mev,
        capture.minimum_mev,
    )
    maximum = min(table.maximum_mev for table in tables.values())

    if minimum >= maximum:
        raise ValueError("The carbon tables have no shared energy range.")

    grid_parts = []
    lines = [
        "C-12 cross-section inspection",
        "Interpolation checked: Lin-Lin",
        "",
    ]

    for name, table in tables.items():
        grid_parts.append(table.energies_mev)

        repeated = np.diff(table.energies_mev) == 0
        repeated_energies = table.energies_mev[:-1][repeated]

        # Include values immediately below discontinuities.
        grid_parts.append(np.nextafter(repeated_energies, -np.inf))

        lines.extend([
            name,
            f"  Number of rows: {len(table.energies_ev)}",
            f"  Energy range: {table.energies_ev[0]:.10g} "
            f"to {table.energies_ev[-1]:.10g} eV",
            f"  Repeated adjacent energies: {np.count_nonzero(repeated)}",
        ])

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
    residual = original_residual - sigma_inelastic

    relative_residual = np.divide(
        residual,
        sigma_total,
        out=np.full_like(residual, np.nan),
        where=sigma_total > 0,
    )

    component_sum = sigma_elastic + sigma_capture + sigma_inelastic

    # Numerical comparison tolerance, not a physical uncertainty.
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

    lines.extend([
        "",
        f"Inelastic threshold: {inelastic.threshold_mev:.10g} MeV",
        f"Threshold check passed: {threshold_check}",
        f"Shared range: {minimum:.10g} to {maximum:.10g} MeV",
        f"Negative residuals beyond numerical tolerance: "
        f"{np.count_nonzero(negative)}",
        f"Minimum residual: {residual[minimum_index]:.8e} barns",
        f"Energy at minimum residual: "
        f"{energy_ev[minimum_index]:.10g} eV",
        f"Maximum residual: {residual[maximum_index]:.8e} barns",
        f"Energy at maximum residual: "
        f"{energy_ev[maximum_index]:.10g} eV",
    ])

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
            f"{energy_ev[minimum_relative_index]:.10g} eV",
            f"Maximum relative residual: "
            f"{relative_residual[maximum_relative_index]:.8%}",
            f"Energy there: "
            f"{energy_ev[maximum_relative_index]:.10g} eV",
        ])

    lines.extend([
        "",
        "Selected energies:",
        "Energy_MeV | Total_b | Elastic_b | Capture_b | "
        "Inelastic_b | Remaining/total",
    ])

    examples = np.array([
        0.0253e-6, 1e-6, 0.1, 1.0, 2.0, 5.0, 10.0, 20.0
    ])
    examples = examples[
        (examples >= minimum) & (examples <= maximum)
    ]

    for energy in examples:
        total_value = total(energy)
        elastic_value = elastic(energy)
        capture_value = capture(energy)
        inelastic_value = inelastic(energy)

        remaining = (
            total_value
            - elastic_value
            - capture_value
            - inelastic_value
        )
        fraction = (
            remaining / total_value
            if total_value > 0
            else np.nan
        )

        lines.append(
            f"{energy:.8g} | {total_value:.8g} | "
            f"{elastic_value:.8g} | {capture_value:.8g} | "
            f"{inelastic_value:.8g} | {fraction:.6%}"
        )

    summary = "\n".join(lines) + "\n"
    print(summary)

    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)

    # Original data points, including each table's original range.
    for name, table in tables.items():
        positive_values = np.ma.masked_where(
            table.cross_sections_barns <= 0,
            table.cross_sections_barns,
        )
        axes[0].loglog(
            table.energies_ev,
            positive_values,
            marker=".",
            markersize=2,
            linewidth=1,
            label=name,
        )

    axes[0].set_title("C-12 cross sections")
    axes[0].set_ylabel("Cross section (barns)")
    axes[0].legend()

    axes[1].semilogx(
        energy_ev,
        original_residual,
        label="Total - elastic - capture",
    )
    axes[1].semilogx(
        energy_ev,
        sigma_inelastic,
        linestyle="--",
        label="Inelastic",
    )
    axes[1].set_ylabel("Cross section (barns)")
    axes[1].legend()

    axes[2].semilogx(energy_ev, relative_residual)
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_xlabel("Neutron energy (eV)")
    axes[2].set_ylabel("Remaining / total")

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
            results_dir / "carbon_cross_sections.png",
            dpi=300,
        )
        (results_dir / "carbon_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        np.savetxt(
            results_dir / "carbon_comparison.csv",
            np.column_stack((
                energy_ev,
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