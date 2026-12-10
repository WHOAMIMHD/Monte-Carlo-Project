import argparse
import csv
import io
from pathlib import Path

import numpy as np

from geometry import Geometry, MODERATOR_RADII
from materials_geometry import material_at
from boundary_tracking import next_boundary
from materials import MaterialLibrary
from source import sample_source
from energy_policy import EnergyPolicy
from collisions import sample_collision_distance
from reactions import sample_reaction
from collision_outcomes import process_collision
from detector_response import detector_score


def simulate_history(
    rng,
    geometry,
    library,
    configuration,
    maximum_events=100_000,
):
    """Simulate one source history and return scores and an event log."""
    policy = EnergyPolicy(library.minimum_mev, library.maximum_mev)

    positions, energies, directions = sample_source(
        rng,
        n_neutrons=1,
        source_position=(geometry.source_x, geometry.source_y, 0.0),
        maximum_energy_mev=min(20.0, library.maximum_mev),
    )

    position = positions[0]
    energy = float(energies[0])
    direction = directions[0]

    material = material_at(
        position[0], position[1], geometry, configuration
    )

    target_capture = 0.0
    detector_count = 0.0
    detector_scored = False
    endpoint_lookups = 0
    events = []

    def record(event, distance, region, reaction=""):
        events.append({
            "event": event,
            "distance_cm": float(distance),
            "x_cm": float(position[0]),
            "y_cm": float(position[1]),
            "z_cm": float(position[2]),
            "energy_MeV": float(energy),
            "direction_x": float(direction[0]),
            "direction_y": float(direction[1]),
            "direction_z": float(direction[2]),
            "region": region,
            "reaction": reaction,
        })

    record("emission", 0.0, material)

    for _ in range(maximum_events):
        if material == "outside":
            return {
                "termination": "escape",
                "target_capture": target_capture,
                "detector_count": detector_count,
                "endpoint_lookups": endpoint_lookups,
                "events": events,
            }

        if material == "detector" and not detector_scored:
            detector_count = detector_score(energy)
            detector_scored = True
            record("detector_score", 0.0, material)

        boundary = next_boundary(
            position, direction, geometry, configuration
        )
        boundary_distance = (
            boundary.distance if boundary is not None else np.inf
        )

        # The idealized detector has a response but no transport material.
        channels = {}
        lookup_energy = energy

        if material not in ("vacuum", "detector"):
            lookup_energy, endpoint_used = policy.lookup_energy(energy)
            endpoint_lookups += int(endpoint_used)
            channels = library.macroscopic(material, lookup_energy)

        total = sum(channels.values())
        collision_distance = sample_collision_distance(rng, total)

        if not np.isfinite(min(collision_distance, boundary_distance)):
            raise RuntimeError(
                "History has no collision or escape boundary ahead. "
                "This can occur for an exactly axial ray in vacuum."
            )

        if collision_distance < boundary_distance:
            position = position + collision_distance * direction
            reaction = sample_reaction(rng, channels)

            # This row records the incoming collision state.
            record("collision", collision_distance, material, reaction)

            outcome = process_collision(
                rng,
                library,
                material,
                reaction,
                energy,
                direction,
                lookup_energy_mev=lookup_energy,
            )

            if not outcome.alive:
                if material == "gold" and reaction == "radiative_capture":
                    target_capture = 1.0

                record("absorption", 0.0, material, reaction)

                return {
                    "termination": "absorption",
                    "target_capture": target_capture,
                    "detector_count": detector_count,
                    "endpoint_lookups": endpoint_lookups,
                    "events": events,
                }

            energy = outcome.energy_mev
            direction = outcome.direction
            record("after_scattering", 0.0, material, reaction)

            if energy <= 0:
                raise RuntimeError(
                    "A zero-energy scattering outcome requires "
                    "an explicit stopping treatment."
                )

        else:
            if boundary.material_before != material:
                raise RuntimeError(
                    f"Boundary region mismatch: current={material}, "
                    f"tracker={boundary.material_before}."
                )

            position = np.array([boundary.x, boundary.y, boundary.z])
            material = boundary.material_after
            record("boundary_crossing", boundary_distance, material)

            if material != "outside":
                # Move a tiny distance into the new region to avoid
                # repeatedly detecting the same numerical surface.
                epsilon = 1e-8  # physical cm
                proposed_position = position + epsilon * direction

                proposed_material = material_at(
                    proposed_position[0],
                    proposed_position[1],
                    geometry,
                    configuration,
                )

                if proposed_material != material:
                    raise RuntimeError(
                        "Could not move safely across a boundary. "
                        "Inspect the event log and surface geometry."
                    )

                position = proposed_position

    raise RuntimeError(
        "History exceeded the event limit. "
        "Investigate before treating it as a completed history."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Inspect one complete neutron history."
    )
    parser.add_argument("--sphere", choices=MODERATOR_RADII, default="30")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    geometry = Geometry()
    library = MaterialLibrary()
    rng = np.random.default_rng(args.seed)

    result = simulate_history(
        rng, geometry, library, configuration=args.sphere
    )

    lines = [
        f"Configuration: {args.sphere}",
        f"Seed: {args.seed}",
        f"Termination: {result['termination']}",
        f"Target capture score: {result['target_capture']}",
        f"Detector expected-count score: {result['detector_count']}",
        f"Lower-endpoint lookup evaluations: {result['endpoint_lookups']}",
        f"Logged events: {len(result['events'])}",
        "",
    ]

    for event in result["events"]:
        lines.append(
            f"{event['event']}: "
            f"({event['x_cm']:.5f}, {event['y_cm']:.5f}, "
            f"{event['z_cm']:.5f}) cm; "
            f"E={event['energy_MeV']:.6g} MeV; "
            f"{event['region']} {event['reaction']}"
        )

    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "transport"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        stem = f"history_{args.sphere}_seed{args.seed}"
        (results_dir / f"{stem}.txt").write_text(
            summary, encoding="utf-8"
        )

        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(
            buffer, fieldnames=list(result["events"][0])
        )
        writer.writeheader()
        writer.writerows(result["events"])

        (results_dir / f"{stem}.csv").write_text(
            buffer.getvalue(), encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")


if __name__ == "__main__":
    main()