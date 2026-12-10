import argparse
from pathlib import Path

import numpy as np

from inspect_gold_capture import load_capture_table


DEFAULT_DATA_PATH = Path(
    r"D:\m2\MonteCarloPro\E4R19604_e4\Au197_capture_pointwise.txt"
)


class GoldCapture:
    """Piecewise linear capture interpolation with repeated-energy support.

    Input energies are in MeV.
    Returned microscopic cross sections are in barns.

    At an exactly repeated energy, the last listed value is used.
    """

    def __init__(self, path):
        self.path = Path(path)
        energies, cross_sections = load_capture_table(self.path)

        if len(np.unique(energies)) < 2:
            raise ValueError("At least two distinct energies are required.")

        # Preserve the original ordering, including repeated energies.
        self.energies_ev = energies
        self.cross_sections_barns = cross_sections

        # Use the same converted grid for queries and node checks.
        self.energies_mev = energies / 1e6

        distinct_intervals = np.diff(energies) > 0
        if np.any(
            np.diff(self.energies_mev)[distinct_intervals] <= 0
        ):
            raise ValueError("Energy conversion collapsed distinct grid points.")

        self.minimum_mev = float(self.energies_mev[0])
        self.maximum_mev = float(self.energies_mev[-1])

    def __call__(self, energy_mev):
        """Evaluate one energy or an array of energies."""
        query = np.asarray(energy_mev, dtype=float)

        if not np.all(np.isfinite(query)):
            raise ValueError("Requested energies must be finite.")

        if np.any(query < self.minimum_mev) or np.any(
            query > self.maximum_mev
        ):
            raise ValueError(
                "Requested energy is outside the capture table. "
                f"Supported range: {self.minimum_mev:.12g} "
                f"to {self.maximum_mev:.12g} MeV."
            )

        flat_query = query.ravel()
        grid = self.energies_mev
        values = self.cross_sections_barns

        # The last tabulated point at or below each query.
        # At duplicates, side='right' selects the last listed value.
        left = np.searchsorted(grid, flat_query, side="right") - 1
        result = values[left].copy()

        # Exact grid points already have their assigned values.
        between = flat_query > grid[left]

        left_indices = left[between]
        right_indices = left_indices + 1

        # For a query strictly between energies, the next entry is
        # the first value at the next distinct energy.
        fraction = (
            flat_query[between] - grid[left_indices]
        ) / (
            grid[right_indices] - grid[left_indices]
        )

        result[between] = (
            values[left_indices]
            + fraction * (values[right_indices] - values[left_indices])
        )

        result = result.reshape(query.shape)

        if query.ndim == 0:
            return float(result)

        return result


def main():
    parser = argparse.ArgumentParser(
        description="Verify Au-197 capture interpolation."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    capture = GoldCapture(args.data)

    energies = capture.energies_ev
    grid = capture.energies_mev
    values = capture.cross_sections_barns

    repeated = np.diff(energies) == 0
    jumps = repeated & (values[1:] != values[:-1])

    # Exact-node convention: keep the last value at each energy.
    last_at_energy = np.concatenate((np.diff(energies) > 0, [True]))
    node_queries = grid[last_at_energy]
    node_expected = values[last_at_energy]
    node_actual = capture(node_queries)

    nodes_passed = np.allclose(
        node_actual, node_expected, rtol=1e-10, atol=1e-12
    )

    # Check every interval of positive width.
    # A zero-width interval represents a jump and is not interpolated.
    interval_indices = np.flatnonzero(np.diff(grid) > 0)
    left_energy = grid[interval_indices]
    right_energy = grid[interval_indices + 1]

    midpoints = left_energy + 0.5 * (right_energy - left_energy)

    # Exclude intervals with no representable floating-point midpoint.
    interior = (midpoints > left_energy) & (midpoints < right_energy)
    interval_indices = interval_indices[interior]
    midpoints = midpoints[interior]

    fractions = (
        midpoints - grid[interval_indices]
    ) / (
        grid[interval_indices + 1] - grid[interval_indices]
    )
    midpoint_expected = (
        values[interval_indices]
        + fractions * (
            values[interval_indices + 1] - values[interval_indices]
        )
    )

    midpoints_passed = np.allclose(
        capture(midpoints),
        midpoint_expected,
        rtol=1e-10,
        atol=1e-12,
    )

    rejected = []
    for query in (
        capture.minimum_mev * 0.5,
        capture.maximum_mev * 1.01,
    ):
        try:
            capture(query)
        except ValueError:
            rejected.append(True)
        else:
            rejected.append(False)

    bounds_passed = all(rejected)
    all_passed = nodes_passed and midpoints_passed and bounds_passed

    lines = [
        "Au-197 capture interpolation verification",
        f"Input: {capture.path}",
        "Interpolation: linear between distinct energies",
        "At repeated energies: last listed value",
        f"Number of original rows: {len(energies)}",
        f"Repeated adjacent energies: {np.count_nonzero(repeated)}",
        f"Repeated pairs with different values: {np.count_nonzero(jumps)}",
        f"Energy range: {energies[0]:.10g} to {energies[-1]:.10g} eV",
        f"Node check passed: {nodes_passed}",
        f"Interior interpolation check passed: {midpoints_passed}",
        f"Out-of-range rejection passed: {bounds_passed}",
        f"All checks passed: {all_passed}",
        "",
        "Discontinuities in the supplied table:",
    ]

    for index in np.flatnonzero(jumps):
        lines.append(
            f"E = {energies[index]:.12g} eV: "
            f"{values[index]:.12g} -> {values[index + 1]:.12g} barns"
        )

    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "cross_sections"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "gold_interpolation_checks.txt").write_text(
            summary, encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("A capture interpolation check failed.")


if __name__ == "__main__":
    main()