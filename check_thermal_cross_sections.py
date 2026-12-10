import argparse
import csv
import math
from pathlib import Path

import numpy as np

from polyethylene_material import PolyethyleneMaterial


BOLTZMANN_EV_PER_K = 8.617333262e-5


def thermal_factor(energy_ev, mass_ratio, temperature_k):
    """Mean relative speed divided by incident neutron speed."""
    if energy_ev <= 0 or mass_ratio <= 0 or temperature_k <= 0:
        raise ValueError("Energy, mass ratio and temperature must be positive.")

    x = math.sqrt(
        mass_ratio * energy_ev
        / (BOLTZMANN_EV_PER_K * temperature_k)
    )

    # Small-x expansion avoids very large cancelling intermediate terms.
    if x < 1e-3:
        return (
            2.0 / (math.sqrt(math.pi) * x)
            * (1.0 + x * x / 3.0 - x**4 / 30.0)
        )

    return (
        (1.0 + 1.0 / (2.0 * x * x)) * math.erf(x)
        + math.exp(-x * x) / (math.sqrt(math.pi) * x)
    )


def main():
    parser = argparse.ArgumentParser(
        description="Compare H/C elastic tables with a free-gas thermal model."
    )
    parser.add_argument("--temperature", type=float, default=293.6)
    parser.add_argument("--reference-ev", type=float, default=1.0)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be finite and positive.")
    if not math.isfinite(args.reference_ev) or args.reference_ev <= 0:
        parser.error("--reference-ev must be finite and positive.")

    material = PolyethyleneMaterial()
    rows = []

    lines = [
        "Elastic-table comparison with constant-XS free-gas model",
        f"Assumed temperature: {args.temperature:g} K",
        f"Reference energy: {args.reference_ev:g} eV",
        "Model normalization matches the table at the reference energy.",
        "Agreement is a consistency check, not proof of data temperature.",
        "No transport files or cross sections are modified.",
        "",
    ]

    examples = [
        ("H1_elastic", 1.0),
        ("C12_elastic", 12.0),
    ]

    for channel, mass_ratio in examples:
        table = material.tables[channel]
        minimum_ev = float(table.minimum_mev) * 1e6
        maximum_ev = float(table.maximum_mev) * 1e6
        reference_mev = args.reference_ev * 1e-6

        if not table.minimum_mev <= reference_mev <= table.maximum_mev:
            parser.error(f"Reference energy is outside the {channel} table.")

        reference_sigma = float(table(reference_mev))
        sigma_zero = reference_sigma / thermal_factor(
            args.reference_ev, mass_ratio, args.temperature
        )

        if sigma_zero <= 0:
            raise ValueError(f"{channel} has a nonpositive reference value.")

        # Use the actual lower endpoint, avoiding rounded endpoint errors.
        energies_ev = sorted(set([
            minimum_ev,
            *[
                energy
                for energy in (
                    1e-4, 1e-3, 0.01, 0.0253, 0.1, 1.0,
                    args.reference_ev,
                )
                if minimum_ev <= energy <= maximum_ev
            ],
        ]))

        lines.extend([
            channel,
            f"  Inferred constant sigma_0: {sigma_zero:.8g} barns",
            "  Energy_eV | Table_b | Free_gas_b | Difference",
        ])

        differences = []

        for energy_ev in energies_ev:
            energy_mev = min(
                table.maximum_mev,
                max(table.minimum_mev, energy_ev * 1e-6),
            )
            tabulated = float(table(energy_mev))
            factor = thermal_factor(
                energy_ev, mass_ratio, args.temperature
            )
            predicted = sigma_zero * factor
            relative_difference = (tabulated - predicted) / predicted
            differences.append(abs(relative_difference))

            lines.append(
                f"  {energy_ev:11.5g} | {tabulated:10.6g} | "
                f"{predicted:10.6g} | {100 * relative_difference:+.5f}%"
            )

            rows.append({
                "channel": channel,
                "mass_ratio": mass_ratio,
                "temperature_K": args.temperature,
                "energy_eV": energy_ev,
                "table_barns": tabulated,
                "free_gas_prediction_barns": predicted,
                "relative_difference": relative_difference,
                "thermal_factor": factor,
                "inferred_sigma0_barns": sigma_zero,
            })

        lines.extend([
            "  Largest absolute relative difference at checked energies: "
            f"{100 * max(differences):.5f}%",
            "",
        ])

    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent
            / "results"
            / "cross_sections"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "thermal_cross_sections_summary.txt").write_text(
            summary, encoding="utf-8"
        )

        with (results_dir / "thermal_cross_sections_values.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        print(f"Results saved in {results_dir}")


if __name__ == "__main__":
    main()