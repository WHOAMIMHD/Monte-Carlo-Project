import argparse
from pathlib import Path

import numpy as np


def elastic_alpha(mass_ratio):
    """Minimum outgoing/incoming energy ratio for elastic scattering."""
    if not np.isfinite(mass_ratio) or mass_ratio <= 0:
        raise ValueError("Mass ratio must be finite and positive.")

    return ((mass_ratio - 1.0) / (mass_ratio + 1.0)) ** 2


def sample_elastic_scattering(
    rng,
    energy_mev,
    direction,
    mass_ratio,
    size=None,
):
    """Sample outgoing energy and laboratory direction jointly.

    Parameters
    ----------
    energy_mev : float
        Positive incoming neutron energy in MeV.
    direction : array-like, shape (3,)
        Incoming laboratory unit direction.
    mass_ratio : float
        Target-nucleus mass divided by neutron mass.
    size : int or None
        None samples one collision. An integer samples that many
        independent collisions with the same incoming state.

    Returns
    -------
    outgoing_energy, outgoing_direction
        For one collision: float and array of shape (3,).
        For multiple collisions: arrays of shapes (size,) and (size, 3).
    """
    energy = np.asarray(energy_mev, dtype=float)

    if energy.ndim != 0 or not np.isfinite(energy) or energy <= 0:
        raise ValueError("Incoming energy must be one finite positive value.")

    energy = float(energy)
    direction = np.asarray(direction, dtype=float)

    if direction.shape != (3,) or not np.all(np.isfinite(direction)):
        raise ValueError("Direction must contain three finite components.")

    if not np.isclose(
        np.linalg.norm(direction), 1.0, rtol=0, atol=1e-12
    ):
        raise ValueError("Incoming direction must have unit length.")

    # Remove tiny normalization roundoff.
    direction = direction / np.linalg.norm(direction)
    elastic_alpha(mass_ratio)

    if size is not None and (
        isinstance(size, bool)
        or not isinstance(size, (int, np.integer))
        or size <= 0
    ):
        raise ValueError("size must be a positive integer or None.")

    count = 1 if size is None else int(size)

    # Isotropy makes the CM outgoing direction uniform over the sphere.
    cosine_z = rng.uniform(-1.0, 1.0, size=count)
    azimuth = rng.uniform(0.0, 2.0 * np.pi, size=count)
    transverse = np.sqrt(np.maximum(0.0, 1.0 - cosine_z**2))

    cm_directions = np.column_stack((
        transverse * np.cos(azimuth),
        transverse * np.sin(azimuth),
        cosine_z,
    ))

    # Laboratory outgoing velocity divided by incoming neutron speed.
    velocity_ratios = (
        direction + mass_ratio * cm_directions
    ) / (mass_ratio + 1.0)

    energy_ratios = np.sum(velocity_ratios**2, axis=1)
    outgoing_directions = np.empty_like(velocity_ratios)

    moving = energy_ratios > 0
    outgoing_directions[moving] = (
        velocity_ratios[moving]
        / np.sqrt(energy_ratios[moving])[:, None]
    )

    # Exact stopping is a zero-probability limiting event.
    # Its direction is undefined, so retain the incoming direction.
    outgoing_directions[~moving] = direction

    alpha = elastic_alpha(mass_ratio)
    outgoing_energies = energy * np.clip(energy_ratios, alpha, 1.0)

    if size is None:
        return float(outgoing_energies[0]), outgoing_directions[0]

    return outgoing_energies, outgoing_directions


def sample_elastic_energy(rng, energy_mev, mass_ratio, size=None):
    """Energy-only interface retained for earlier callers."""
    energies, _ = sample_elastic_scattering(
        rng,
        energy_mev,
        direction=(1.0, 0.0, 0.0),
        mass_ratio=mass_ratio,
        size=size,
    )
    return energies


def main():
    parser = argparse.ArgumentParser(
        description="Check joint 3D elastic-scattering kinematics."
    )
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if args.n < 2:
        parser.error("--n must be at least 2.")

    rng = np.random.default_rng(args.seed)
    incoming_energy = 2.0
    incoming_direction = np.array([0.6, 0.0, 0.8])

    # Approximate mass ratios for these checks.
    examples = {"Hydrogen": 1.0, "Carbon": 12.0, "Iron": 56.0}

    lines = [
        "Joint 3D elastic-scattering checks",
        "Stationary nuclei; isotropic centre-of-mass scattering",
        f"Incoming energy: {incoming_energy} MeV",
        f"Incoming direction: {incoming_direction}",
        f"Samples per material: {args.n}",
        "",
    ]
    all_passed = True

    for name, mass_ratio in examples.items():
        energies, directions = sample_elastic_scattering(
            rng,
            incoming_energy,
            incoming_direction,
            mass_ratio,
            size=args.n,
        )

        alpha = elastic_alpha(mass_ratio)
        expected_mean = incoming_energy * (1.0 + alpha) / 2.0
        standard_error = energies.std(ddof=1) / np.sqrt(args.n)

        bounds_passed = bool(np.all(
            (energies >= alpha * incoming_energy)
            & (energies <= incoming_energy)
        ))
        directions_passed = bool(np.allclose(
            np.linalg.norm(directions, axis=1),
            1.0,
            rtol=0,
            atol=1e-12,
        ))

        # Reconstruct the outgoing laboratory velocity divided by
        # incoming speed. Momentum conservation gives nuclear recoil.
        velocity_ratios = (
            np.sqrt(energies / incoming_energy)[:, None] * directions
        )
        recoil_ratios = (
            incoming_direction - velocity_ratios
        ) / mass_ratio

        energy_balance = (
            np.sum(velocity_ratios**2, axis=1)
            + mass_ratio * np.sum(recoil_ratios**2, axis=1)
        )
        conservation_passed = bool(np.allclose(
            energy_balance, 1.0, rtol=0, atol=1e-12
        ))

        passed = (
            bounds_passed
            and directions_passed
            and conservation_passed
        )

        if mass_ratio == 1.0:
            forward_cosines = directions @ incoming_direction
            forward_passed = bool(np.all(forward_cosines >= -1e-12))
            passed = passed and forward_passed
            lines.append(
                f"Hydrogen has no backward outgoing neutrons: {forward_passed}"
            )

        all_passed = all_passed and passed

        lines.extend([
            name,
            f"  Sample mean energy: {energies.mean():.8f} MeV",
            f"  Theoretical mean: {expected_mean:.8f} MeV",
            f"  Standard error of mean: {standard_error:.8e} MeV",
            f"  Energy bounds passed: {bounds_passed}",
            f"  Unit directions passed: {directions_passed}",
            f"  Energy conservation passed: {conservation_passed}",
            "",
        ])

    lines.append(f"All deterministic checks passed: {all_passed}")
    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "scattering"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "elastic_scattering_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("An elastic-scattering check failed.")


if __name__ == "__main__":
    main()