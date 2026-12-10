import argparse
import html
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_capture_table(path):
    """Read energy in eV and capture cross section in barns."""
    rows = []

    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(),
        start=1,
    ):
        line = html.unescape(raw_line).strip()

        # Handle formatting that may appear in copied text.
        line = line.removeprefix("\\").removesuffix("\\").strip()

        if not line or line.startswith("#"):
            continue

        fields = line.split()

        if len(fields) < 2:
            raise ValueError(f"Missing columns on line {line_number}.")

        try:
            energy = float(fields[0])
            cross_section = float(fields[1])
        except ValueError as error:
            raise ValueError(
                f"Invalid numerical data on line {line_number}: {line}"
            ) from error

        rows.append((energy, cross_section))

    if len(rows) < 2:
        raise ValueError("The file must contain at least two data rows.")

    data = np.asarray(rows, dtype=float)
    energies = data[:, 0]
    cross_sections = data[:, 1]

    if not np.all(np.isfinite(data)):
        raise ValueError("The table contains nonfinite values.")

    if np.any(energies <= 0):
        raise ValueError("Energies must be positive.")

    if np.any(cross_sections < 0):
        raise ValueError("Cross sections must be nonnegative.")

    if np.any(np.diff(energies) < 0):
        raise ValueError("Energies must be in increasing order.")

    return energies, cross_sections


def main():
    parser = argparse.ArgumentParser(
        description="Inspect the Au-197 radiative-capture table."
    )
    parser.add_argument(
        "--save-results",
        action="store_true",
        help="Save the graph and numerical summary.",
    )
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent

    data_path = Path(
        r"D:\m2\MonteCarloPro\E4R19604_e4\Au197_capture_pointwise.txt"
    )

    energies, cross_sections = load_capture_table(data_path)

    duplicate_count = np.count_nonzero(np.diff(energies) == 0)
    zoom_mask = (energies >= 0.1) & (energies <= 100.0)
    positive = cross_sections > 0

    summary = (
        "Au-197 capture table inspection\n"
        f"Input file: {data_path}\n"
        f"Number of data points: {len(energies)}\n"
        f"Minimum energy: {energies.min():.8e} eV\n"
        f"Maximum energy: {energies.max():.8e} eV\n"
        f"Minimum cross section: {cross_sections.min():.8e} barns\n"
        f"Maximum cross section: {cross_sections.max():.8e} barns\n"
        f"Repeated adjacent energies: {duplicate_count}\n"
        f"Points between 0.1 and 100 eV: {zoom_mask.sum()}\n"
        f"Zero cross-section values: {np.count_nonzero(~positive)}\n"
    )

    # Expected maximum from the header you supplied.
    if not np.isclose(energies[-1], 3e7):
        summary += (
            "CHECK: The final energy differs from the header's "
            "30,000,000 eV maximum. Verify that the entire table was saved.\n"
        )

    if np.count_nonzero(zoom_mask) < 2:
        summary += (
            "CHECK: Too few points between 0.1 and 100 eV "
            "to inspect the resonance region.\n"
        )

    print(summary)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Zero values cannot be displayed on a logarithmic vertical axis.
    plotted_cross_sections = np.ma.masked_where(
        ~positive, cross_sections
    )

    axes[0].loglog(energies, plotted_cross_sections)
    axes[0].set_title("Full downloaded energy range")

    axes[1].loglog(energies, plotted_cross_sections)
    axes[1].set_xlim(0.1, 100.0)
    axes[1].set_title("Low-energy resonance region")

    # Adjust the zoom panel's vertical limits to its visible data.
    zoom_positive = cross_sections[zoom_mask & positive]
    if zoom_positive.size > 0:
        axes[1].set_ylim(
            zoom_positive.min() / 1.5,
            zoom_positive.max() * 1.5,
        )

    for ax in axes:
        ax.set_xlabel("Neutron energy (eV)")
        ax.set_ylabel("Capture cross section (barns)")
        ax.grid(True, which="both", alpha=0.25)

    fig.suptitle("Au-197 radiative capture — ENDF/B-VIII.1")
    fig.tight_layout()

    if args.save_results:
        results_dir = project_dir / "results" / "cross_sections"
        results_dir.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            results_dir / "gold_capture.png",
            dpi=300,
        )
        (results_dir / "gold_capture_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")

    plt.show()


if __name__ == "__main__":
    main()