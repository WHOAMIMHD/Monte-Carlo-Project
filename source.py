import argparse
from pathlib import Path

import numpy as np


MAXIMUM_SOURCE_ENERGY_MEV = 20.0


def sample_energies(
    rng,
    n_neutrons,
    maximum_energy_mev=MAXIMUM_SOURCE_ENERGY_MEV,
):
    """Sample Cf-252 energies conditional on E <= maximum_energy_mev."""
    if n_neutrons <= 0:
        raise ValueError("The number of neutrons must be positive.")

    if not np.isfinite(maximum_energy_mev) or maximum_energy_mev <= 0:
        raise ValueError("The maximum energy must be finite and positive.")

    energies = rng.gamma(shape=1.5, scale=1.4, size=n_neutrons)
    rejected = energies > maximum_energy_mev

    while np.any(rejected):
        energies[rejected] = rng.gamma(
            shape=1.5,
            scale=1.4,
            size=np.count_nonzero(rejected),
        )
        rejected = energies > maximum_energy_mev

    return energies


def sample_directions(rng, n_neutrons):
    """Sample isotropic unit directions in three dimensions."""
    if n_neutrons <= 0:
        raise ValueError("The number of neutrons must be positive.")

    cosine_z = rng.uniform(-1.0, 1.0, size=n_neutrons)
    azimuth = rng.uniform(0.0, 2.0 * np.pi, size=n_neutrons)

    transverse_component = np.sqrt(
        np.maximum(0.0, 1.0 - cosine_z**2)
    )

    return np.column_stack((
        transverse_component * np.cos(azimuth),
        transverse_component * np.sin(azimuth),
        cosine_z,
    ))


def sample_source(
    rng,
    n_neutrons,
    source_position,
    maximum_energy_mev=MAXIMUM_SOURCE_ENERGY_MEV,
):
    """Return positions, energies, and directions for a point source.

    Positions: array of shape (n_neutrons, 3), in cm.
    Energies: array of shape (n_neutrons,), in MeV.
    Directions: array of shape (n_neutrons, 3), with unit row lengths.

    A two-coordinate position is accepted with z set to zero.
    """
    if n_neutrons <= 0:
        raise ValueError("The number of neutrons must be positive.")

    source_position = np.asarray(source_position, dtype=float)

    if source_position.shape == (2,):
        source_position = np.append(source_position, 0.0)

    if (
        source_position.shape != (3,)
        or not np.all(np.isfinite(source_position))
    ):
        raise ValueError("Source position needs two or three finite coordinates.")

    positions = np.tile(source_position, (n_neutrons, 1))

    energies = sample_energies(
        rng,
        n_neutrons,
        maximum_energy_mev=maximum_energy_mev,
    )
    directions = sample_directions(rng, n_neutrons)

    return positions, energies, directions


def main():
    parser = argparse.ArgumentParser(
        description="Check the point source with isotropic 3D emission."
    )
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if args.n < 2:
        parser.error("--n must be at least 2.")

    from geometry import Geometry

    geometry = Geometry()
    source_position = np.array([
        geometry.source_x,
        geometry.source_y,
        0.0,
    ])

    rng = np.random.default_rng(args.seed)

    positions, energies, directions = sample_source(
        rng,
        n_neutrons=args.n,
        source_position=source_position,
    )

    lengths = np.linalg.norm(directions, axis=1)
    mean_components = directions.mean(axis=0)
    mean_squares = (directions**2).mean(axis=0)

    energy_check = bool(np.all(
        (energies >= 0)
        & (energies <= MAXIMUM_SOURCE_ENERGY_MEV)
    ))
    direction_check = bool(np.allclose(
        lengths, 1.0, rtol=0, atol=1e-12
    ))
    position_check = bool(np.all(positions == source_position))

    # For isotropic 3D directions:
    # E[d_i] = 0 and E[d_i^2] = 1/3.
    component_mean_se = 1.0 / np.sqrt(3.0 * args.n)
    squared_component_mean_se = np.sqrt(4.0 / (45.0 * args.n))

    all_passed = energy_check and direction_check and position_check

    lines = [
        "Cf-252 point-source check",
        f"Number of source neutrons: {args.n}",
        f"Random seed: {args.seed}",
        f"Source position: {tuple(source_position)} cm",
        "Emission: isotropic in three dimensions",
        f"Upper energy limit: {MAXIMUM_SOURCE_ENERGY_MEV} MeV",
        "Energy sampling is conditional on this upper limit",
        f"Sample mean energy: {energies.mean():.8g} MeV",
        f"Maximum sampled energy: {energies.max():.8g} MeV",
        f"Energy-range check passed: {energy_check}",
        f"Unit-direction check passed: {direction_check}",
        f"Source-position check passed: {position_check}",
        "",
        "Statistical isotropy diagnostics:",
    ]

    for index, axis in enumerate(("x", "y", "z")):
        lines.extend([
            f"  Mean d_{axis}: {mean_components[index]:.6f} "
            f"(expected 0, standard error {component_mean_se:.6f})",
            f"  Mean d_{axis}^2: {mean_squares[index]:.6f} "
            f"(expected 1/3, standard error "
            f"{squared_component_mean_se:.6f})",
        ])

    lines.append(f"\nAll deterministic checks passed: {all_passed}")
    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = Path(__file__).resolve().parent / "results" / "source"
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "summary.txt").write_text(
            summary, encoding="utf-8"
        )
        np.savetxt(
            results_dir / "initial_neutrons.csv",
            np.column_stack((positions, energies, directions)),
            delimiter=",",
            header="x_cm,y_cm,z_cm,energy_MeV,direction_x,direction_y,direction_z",
            comments="",
        )
        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("A source sampler check failed.")


if __name__ == "__main__":
    main()