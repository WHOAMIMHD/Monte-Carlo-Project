import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from materials import MaterialLibrary
from energy_policy import EnergyPolicy
from scattering import scatter_elastically, ELASTIC_MASS_RATIOS
from inelastic_scattering import sample_inelastic_scattering


INELASTIC_MASS_RATIOS = {
    "gold": {"inelastic": 197.0},
    "polyethylene": {"C12_inelastic": 12.0},
    "borated_polyethylene": {
        "C12_inelastic": 12.0,
        "B11_inelastic": 11.0,
    },
    "cadmium": {"inelastic": 112.0},
    "iron": {"inelastic": 56.0},
}

ABSORPTION_REACTIONS = {
    "radiative_capture",
    "H1_capture",
    "C12_capture",
    "B10_capture",
    "B11_capture",
    "B10_nalpha",
}


@dataclass(frozen=True)
class CollisionOutcome:
    """Neutron state after processing a selected collision."""

    alive: bool
    energy_mev: float
    direction: np.ndarray
    reaction: str


def process_collision(
    rng,
    library,
    material_name,
    reaction_name,
    energy_mev,
    direction,
    lookup_energy_mev=None,
):
    """Apply a selected reaction using the actual neutron energy.

    lookup_energy_mev is used only to validate reaction cross sections.
    If omitted, cross sections are evaluated at energy_mev.
    """
    if not np.isfinite(energy_mev) or energy_mev <= 0:
        raise ValueError("Actual energy must be finite and positive.")

    direction = np.asarray(direction, dtype=float)

    if direction.shape != (3,) or not np.all(np.isfinite(direction)):
        raise ValueError("Direction must contain three finite components.")

    if not np.isclose(
        np.linalg.norm(direction), 1.0, rtol=0, atol=1e-12
    ):
        raise ValueError("Direction must have unit length.")

    if lookup_energy_mev is None:
        lookup_energy_mev = energy_mev

    channels = library.macroscopic(material_name, lookup_energy_mev)

    if reaction_name not in channels or channels[reaction_name] <= 0:
        raise ValueError(
            f"Reaction {reaction_name!r} has no positive cross section "
            f"in {material_name!r} at lookup energy "
            f"{lookup_energy_mev} MeV."
        )

    if reaction_name in ABSORPTION_REACTIONS:
        return CollisionOutcome(
            alive=False,
            energy_mev=float(energy_mev),
            direction=direction.copy(),
            reaction=reaction_name,
        )

    if reaction_name in ELASTIC_MASS_RATIOS.get(material_name, {}):
        outgoing_energy, outgoing_direction = scatter_elastically(
            rng,
            material_name,
            reaction_name,
            energy_mev,
            direction,
        )

    elif reaction_name in INELASTIC_MASS_RATIOS.get(material_name, {}):
        material = library.model(material_name)

        if material_name == "gold":
            inelastic_table = material.inelastic
        else:
            inelastic_table = material.tables[reaction_name]

        outgoing_energy, outgoing_direction = sample_inelastic_scattering(
            rng,
            energy_mev,
            direction,
            INELASTIC_MASS_RATIOS[material_name][reaction_name],
            inelastic_table.threshold_mev,
        )

    else:
        raise ValueError(
            f"No outcome model for {material_name!r}, {reaction_name!r}."
        )

    return CollisionOutcome(
        alive=True,
        energy_mev=outgoing_energy,
        direction=outgoing_direction,
        reaction=reaction_name,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Check collision outcomes and low-energy lookup handling."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    library = MaterialLibrary()
    policy = EnergyPolicy(library.minimum_mev, library.maximum_mev)
    rng = np.random.default_rng(args.seed)

    incoming_direction = np.array([0.6, 0.0, 0.8])
    incoming_energy = 5.0

    lines = [
        "Collision outcome checks",
        "Actual energy is used for scattering kinematics",
        "Lookup energy is used for cross-section validation",
        "",
    ]
    all_passed = True

    for material_name in library.models:
        channels = library.macroscopic(material_name, incoming_energy)

        for reaction_name, cross_section in channels.items():
            if cross_section <= 0:
                continue

            outcome = process_collision(
                rng,
                library,
                material_name,
                reaction_name,
                incoming_energy,
                incoming_direction,
            )

            passed = (
                outcome.alive
                == (reaction_name not in ABSORPTION_REACTIONS)
                and np.isfinite(outcome.energy_mev)
                and 0 <= outcome.energy_mev <= incoming_energy + 1e-12
                and np.isclose(
                    np.linalg.norm(outcome.direction),
                    1.0,
                    rtol=0,
                    atol=1e-12,
                )
            )
            all_passed = all_passed and passed

            lines.append(
                f"{material_name}, {reaction_name}: passed {passed}"
            )

    # Verify that endpoint lookup does not increase physical energy.
    low_energy = library.minimum_mev / 10.0
    lookup_energy, endpoint_used = policy.lookup_energy(low_energy)

    elastic_outcome = process_collision(
        rng,
        library,
        "polyethylene",
        "H1_elastic",
        low_energy,
        incoming_direction,
        lookup_energy_mev=lookup_energy,
    )

    capture_outcome = process_collision(
        rng,
        library,
        "gold",
        "radiative_capture",
        low_energy,
        incoming_direction,
        lookup_energy_mev=lookup_energy,
    )

    low_energy_passed = (
        endpoint_used
        and elastic_outcome.alive
        and 0 <= elastic_outcome.energy_mev <= low_energy
        and not capture_outcome.alive
        and capture_outcome.energy_mev == low_energy
    )
    all_passed = all_passed and low_energy_passed

    lines.extend([
        "",
        f"Actual low energy: {low_energy:.8e} MeV",
        f"Cross-section lookup energy: {lookup_energy:.8e} MeV",
        f"Scattered energy: {elastic_outcome.energy_mev:.8e} MeV",
        f"Low-energy separation check passed: {low_energy_passed}",
        f"All checks passed: {all_passed}",
    ])

    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "scattering"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "collision_outcome_checks.txt").write_text(
            summary, encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("A collision outcome check failed.")


if __name__ == "__main__":
    main()