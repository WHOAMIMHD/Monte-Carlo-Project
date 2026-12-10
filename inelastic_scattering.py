import argparse
from pathlib import Path

import numpy as np


def sample_inelastic_scattering(
    rng,
    energy_mev,
    direction,
    mass_ratio,
    threshold_mev,
):
    """Sample a single-effective-level inelastic collision.

    Assumptions:
        stationary target nucleus
        isotropic centre-of-mass outgoing direction
        effective excitation inferred from the supplied table onset

    Energies are in MeV. Direction must be a 3D unit vector.
    """
    for name, value in (
        ("Incoming energy", energy_mev),
        ("Mass ratio", mass_ratio),
        ("Threshold", threshold_mev),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")

    if energy_mev < threshold_mev:
        raise ValueError("Inelastic scattering is below its model threshold.")

    direction = np.asarray(direction, dtype=float)

    if direction.shape != (3,) or not np.all(np.isfinite(direction)):
        raise ValueError("Direction must contain three finite components.")

    if not np.isclose(
        np.linalg.norm(direction), 1.0, rtol=0, atol=1e-12
    ):
        raise ValueError("Direction must have unit length.")

    direction = direction / np.linalg.norm(direction)

    cosine_z = rng.uniform(-1.0, 1.0)
    azimuth = rng.uniform(0.0, 2.0 * np.pi)
    transverse = np.sqrt(max(0.0, 1.0 - cosine_z**2))

    cm_direction = np.array([
        transverse * np.cos(azimuth),
        transverse * np.sin(azimuth),
        cosine_z,
    ])

    cm_speed_ratio = (
        mass_ratio / (mass_ratio + 1.0)
        * np.sqrt(max(0.0, 1.0 - threshold_mev / energy_mev))
    )

    velocity_ratio = (
        direction / (mass_ratio + 1.0)
        + cm_speed_ratio * cm_direction
    )

    speed_ratio = np.linalg.norm(velocity_ratio)
    outgoing_energy = energy_mev * speed_ratio**2

    # In the zero-speed limiting case, direction is undefined.
    outgoing_direction = (
        velocity_ratio / speed_ratio
        if speed_ratio > 0
        else direction.copy()
    )

    return float(outgoing_energy), outgoing_direction


def main():
    parser = argparse.ArgumentParser(
        description="Check the effective-level inelastic collision model."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    incoming_direction = np.array([0.6, 0.0, 0.8])

    # Example based on the C-12 table onset.
    mass_ratio = 12.0
    threshold = 4.812998
    excitation = mass_ratio / (mass_ratio + 1.0) * threshold

    lines = [
        "Effective-level inelastic scattering check",
        "Example: C-12",
        f"Model threshold: {threshold} MeV",
        f"Effective excitation: {excitation:.8f} MeV",
        "",
    ]

    all_passed = True

    for incoming_energy in (threshold, 5.0, 10.0, 20.0):
        maximum_balance_error = 0.0

        for _ in range(1000):
            energy, direction = sample_inelastic_scattering(
                rng,
                incoming_energy,
                incoming_direction,
                mass_ratio,
                threshold,
            )

            # Velocities normalized by incoming neutron speed.
            neutron_velocity = (
                np.sqrt(energy / incoming_energy) * direction
            )
            recoil_velocity = (
                incoming_direction - neutron_velocity
            ) / mass_ratio

            recoil_energy = (
                incoming_energy
                * mass_ratio
                * np.dot(recoil_velocity, recoil_velocity)
            )

            balance_error = abs(
                energy + recoil_energy + excitation - incoming_energy
            )
            maximum_balance_error = max(
                maximum_balance_error, balance_error
            )

            passed = (
                0 <= energy <= incoming_energy
                and np.isclose(
                    np.linalg.norm(direction),
                    1.0,
                    rtol=0,
                    atol=1e-12,
                )
                and balance_error < 1e-10
            )
            all_passed = all_passed and passed

        lines.append(
            f"Incoming energy {incoming_energy:.8g} MeV: "
            f"maximum energy-balance error "
            f"{maximum_balance_error:.3e} MeV"
        )

    lines.append(f"\nAll checks passed: {all_passed}")
    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "scattering"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "inelastic_scattering_check.txt").write_text(
            summary, encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("An inelastic kinematics check failed.")


if __name__ == "__main__":
    main()