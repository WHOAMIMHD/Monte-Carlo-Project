"""Free-gas elastic scattering with constant microscopic scattering XS.

This module tests collision kinematics independently of transport.

Assumptions:
- Thermal nuclei at a specified temperature.
- Constant microscopic elastic cross section over relative velocities.
- Isotropic scattering in the centre-of-mass frame.
- No molecular binding effects.

Velocities are scaled so that neutron energy in MeV equals |v|**2.
A nucleus with mass ratio A then has kinetic energy A * |V|**2.
"""

import argparse
from pathlib import Path

import numpy as np


BOLTZMANN_MEV_PER_K = 8.617333262e-11


def isotropic_direction(rng):
    cosine = rng.uniform(-1.0, 1.0)
    phi = rng.uniform(0.0, 2.0 * np.pi)
    transverse = np.sqrt(max(0.0, 1.0 - cosine * cosine))
    return np.array([
        transverse * np.cos(phi),
        transverse * np.sin(phi),
        cosine,
    ])


def sample_colliding_nucleus_velocity(
    rng, neutron_velocity, mass_ratio, temperature_k
):
    """Sample target velocity conditional on an elastic collision.

    For constant microscopic scattering XS:
        p(V | collision) is proportional to f_Maxwell(V) * |v - V|.

    Rejection proposal is proportional to:
        f_Maxwell(V) * (|v| + |V|).

    The triangle inequality ensures acceptance probability <= 1.
    """
    thermal_scale = np.sqrt(
        BOLTZMANN_MEV_PER_K * temperature_k / mass_ratio
    )
    neutron_speed = np.linalg.norm(neutron_velocity)

    # Maxwell mean speed in the scaled velocity units.
    mean_target_speed = 2.0 * thermal_scale / np.sqrt(np.pi)
    ordinary_probability = neutron_speed / (
        neutron_speed + mean_target_speed
    )

    for _ in range(100_000):
        if rng.random() < ordinary_probability:
            # Ordinary Maxwell velocity: independent Gaussian components.
            target_velocity = rng.normal(
                0.0, thermal_scale / np.sqrt(2.0), size=3
            )
        else:
            # Speed-biased Maxwell distribution:
            # (speed / thermal_scale)**2 follows Gamma(shape=2).
            speed = thermal_scale * np.sqrt(rng.gamma(shape=2.0))
            target_velocity = speed * isotropic_direction(rng)

        target_speed = np.linalg.norm(target_velocity)
        relative_speed = np.linalg.norm(
            neutron_velocity - target_velocity
        )
        envelope = neutron_speed + target_speed

        if envelope > 0.0 and rng.random() < min(
            1.0, relative_speed / envelope
        ):
            return target_velocity

    raise RuntimeError("Target-velocity sampling did not converge.")


def sample_thermal_elastic_scattering(
    rng,
    energy_mev,
    direction,
    mass_ratio,
    temperature_k=293.6,
    return_diagnostics=False,
):
    """Sample one thermal elastic collision.

    Returns outgoing energy (MeV) and laboratory unit direction.
    Optionally also returns conservation diagnostics.
    """
    energy = float(energy_mev)
    mass_ratio = float(mass_ratio)
    temperature_k = float(temperature_k)
    direction = np.asarray(direction, dtype=float)

    if not np.isfinite(energy) or energy <= 0.0:
        raise ValueError("Energy must be finite and positive.")

    if not np.isfinite(mass_ratio) or mass_ratio <= 0.0:
        raise ValueError("Mass ratio must be finite and positive.")

    if not np.isfinite(temperature_k) or temperature_k <= 0.0:
        raise ValueError("Temperature must be finite and positive.")

    if direction.shape != (3,) or not np.all(np.isfinite(direction)):
        raise ValueError("Direction must have three finite components.")

    norm = np.linalg.norm(direction)
    if not np.isclose(norm, 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("Direction must have unit length.")

    direction = direction / norm
    neutron_velocity = np.sqrt(energy) * direction

    target_velocity = sample_colliding_nucleus_velocity(
        rng, neutron_velocity, mass_ratio, temperature_k
    )

    cm_velocity = (
        neutron_velocity + mass_ratio * target_velocity
    ) / (1.0 + mass_ratio)

    relative_speed = np.linalg.norm(neutron_velocity - target_velocity)
    outgoing_cm_direction = isotropic_direction(rng)

    outgoing_velocity = (
        cm_velocity
        + mass_ratio / (1.0 + mass_ratio)
        * relative_speed
        * outgoing_cm_direction
    )

    # The nucleus has the opposite CM momentum.
    outgoing_target_velocity = (
        cm_velocity
        - relative_speed / (1.0 + mass_ratio)
        * outgoing_cm_direction
    )

    outgoing_energy = float(np.dot(outgoing_velocity, outgoing_velocity))
    if outgoing_energy <= 0.0:
        raise FloatingPointError("Exactly zero outgoing neutron speed.")

    outgoing_direction = outgoing_velocity / np.sqrt(outgoing_energy)

    if not return_diagnostics:
        return outgoing_energy, outgoing_direction

    initial_energy = energy + mass_ratio * np.dot(
        target_velocity, target_velocity
    )
    final_energy = outgoing_energy + mass_ratio * np.dot(
        outgoing_target_velocity, outgoing_target_velocity
    )

    initial_momentum = neutron_velocity + mass_ratio * target_velocity
    final_momentum = (
        outgoing_velocity + mass_ratio * outgoing_target_velocity
    )

    # Positive scales avoid dividing by nearly cancelled total momentum.
    momentum_scale = (
        np.linalg.norm(neutron_velocity)
        + mass_ratio * np.linalg.norm(target_velocity)
    )

    diagnostics = {
        "relative_energy_error": abs(
            final_energy - initial_energy
        ) / initial_energy,
        "relative_momentum_error": np.linalg.norm(
            final_momentum - initial_momentum
        ) / momentum_scale,
    }

    return outgoing_energy, outgoing_direction, diagnostics


def main():
    parser = argparse.ArgumentParser(
        description="Check thermal free-gas elastic-scattering kinematics."
    )
    parser.add_argument("--n", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=293.6)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if args.n < 2:
        parser.error("--n must be at least 2.")
    if not np.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be finite and positive.")

    rng = np.random.default_rng(args.seed)
    kT = BOLTZMANN_MEV_PER_K * args.temperature
    direction = np.array([0.6, 0.0, 0.8])

    lines = [
        "Thermal elastic-scattering checks",
        "Free gas; constant microscopic elastic XS; isotropic CM",
        f"Temperature: {args.temperature:g} K",
        f"kT: {kT * 1e6:.8g} eV",
        f"Independent collisions per case: {args.n}",
        "Particle statistical weight: unchanged",
        "",
    ]
    rows = [
        "mass_ratio,incoming_energy_eV,mean_outgoing_energy_eV,"
        "upscatter_fraction,maximum_relative_energy_error,"
        "maximum_relative_momentum_error"
    ]
    all_passed = True

    # These are independent collisions with a fixed incoming energy,
    # not a trajectory or a thermal-equilibrium spectrum.
    for mass_ratio in (1.0, 12.0):
        for incoming_ev in (1e-8, 0.0253, 1.0):
            incoming_mev = incoming_ev * 1e-6
            energies = np.empty(args.n)
            maximum_energy_error = 0.0
            maximum_momentum_error = 0.0
            maximum_direction_error = 0.0

            for index in range(args.n):
                energy, outgoing_direction, diagnostics = (
                    sample_thermal_elastic_scattering(
                        rng,
                        incoming_mev,
                        direction,
                        mass_ratio,
                        args.temperature,
                        return_diagnostics=True,
                    )
                )
                energies[index] = energy
                maximum_energy_error = max(
                    maximum_energy_error,
                    diagnostics["relative_energy_error"],
                )
                maximum_momentum_error = max(
                    maximum_momentum_error,
                    diagnostics["relative_momentum_error"],
                )
                maximum_direction_error = max(
                    maximum_direction_error,
                    abs(np.linalg.norm(outgoing_direction) - 1.0),
                )

            upscatter_fraction = float(np.mean(energies > incoming_mev))
            passed = (
                np.all(np.isfinite(energies))
                and np.all(energies > 0)
                and maximum_energy_error < 1e-12
                and maximum_momentum_error < 1e-12
                and maximum_direction_error < 1e-12
            )
            all_passed = all_passed and passed

            lines.extend([
                f"A={mass_ratio:g}; incoming energy={incoming_ev:g} eV",
                f"  Mean outgoing energy: {energies.mean() * 1e6:.8g} eV",
                f"  Energy-gain fraction: {upscatter_fraction:.4%}",
                f"  Maximum relative energy error: {maximum_energy_error:.3e}",
                f"  Maximum relative momentum error: {maximum_momentum_error:.3e}",
                f"  Kinematic checks passed: {passed}",
            ])

            if incoming_ev == 1e-8:
                # Analytic v -> 0 limit for this collision kernel.
                expected_mean = (
                    4.0 * mass_ratio / (1.0 + mass_ratio) ** 2 * kT
                )
                standard_error = energies.std(ddof=1) / np.sqrt(args.n)
                lines.extend([
                    "  Near-zero incident-energy limit:",
                    f"    Expected mean: {expected_mean * 1e6:.8g} eV",
                    f"    Sample standard error: {standard_error * 1e6:.3e} eV",
                ])

            lines.append("")
            rows.append(
                f"{mass_ratio:g},{incoming_ev:.12g},"
                f"{energies.mean() * 1e6:.12g},{upscatter_fraction:.12g},"
                f"{maximum_energy_error:.12g},{maximum_momentum_error:.12g}"
            )

    lines.append(f"All kinematic checks passed: {all_passed}")
    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = Path(__file__).resolve().parent / "results" / "scattering"
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "thermal_elastic_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        (results_dir / "thermal_elastic_checks.csv").write_text(
            "\n".join(rows) + "\n", encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("Thermal-scattering kinematic checks failed.")


if __name__ == "__main__":
    main()