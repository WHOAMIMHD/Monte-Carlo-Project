"""Single-stage splitting on first entry into iron.

Compatible with the event-log interface used by iron_activation_profile.py.
Each event includes its particle weight.

All descendants are returned together as one original source history.
"""

import numpy as np

from materials_geometry import material_at
from boundary_tracking import next_boundary
from source import sample_source
from energy_policy import EnergyPolicy
from collisions import sample_collision_distance
from reactions import sample_reaction
from collision_outcomes import process_collision
from detector_response import detector_score


SPLIT_FACTOR = 10
BOUNDARY_EPSILON_CM = 1e-8


def simulate_history(
    rng,
    geometry,
    library,
    configuration,
    maximum_events=100_000,
):
    """Transport one original source neutron and all its descendants."""

    if (
        isinstance(SPLIT_FACTOR, bool)
        or not isinstance(SPLIT_FACTOR, (int, np.integer))
        or SPLIT_FACTOR < 1
    ):
        raise ValueError("SPLIT_FACTOR must be a positive integer.")

    policy = EnergyPolicy(library.minimum_mev, library.maximum_mev)

    positions, energies, directions = sample_source(
        rng,
        n_neutrons=1,
        source_position=(geometry.source_x, geometry.source_y, 0.0),
        maximum_energy_mev=min(20.0, library.maximum_mev),
    )

    initial_position = np.asarray(positions[0], dtype=float)
    initial_direction = np.asarray(directions[0], dtype=float)
    initial_energy = float(energies[0])

    initial_material = material_at(
        initial_position[0],
        initial_position[1],
        geometry,
        configuration,
    )

    # State:
    # position, energy, direction, material, weight,
    # detector_already_scored, splitting_already_done
    bank = [
        (
            initial_position.copy(),
            initial_energy,
            initial_direction.copy(),
            initial_material,
            1.0,
            False,
            SPLIT_FACTOR == 1,
        )
    ]

    events = []
    endpoint_lookups = 0
    target_capture = 0.0
    detector_count = 0.0

    absorbed_weight = 0.0
    escaped_weight = 0.0
    split_events = 0
    total_steps = 0

    while bank:
        (
            position,
            energy,
            direction,
            material,
            weight,
            detector_scored,
            already_split,
        ) = bank.pop()

        def record(event, distance=0.0, reaction=""):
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
                "region": material,
                "reaction": reaction,
                "weight": float(weight),
            })

        # A zero-distance record separates branches in the combined log.
        # It prevents scoring a fictitious flight between descendants.
        record("emission" if not events else "branch_start")

        branch_finished = False

        for _ in range(maximum_events):
            total_steps += 1

            if material == "outside":
                escaped_weight += weight
                branch_finished = True
                break

            # Split once, before the first physical flight in iron.
            if material == "iron" and not already_split:
                child_weight = weight / SPLIT_FACTOR

                for _child in range(SPLIT_FACTOR):
                    bank.append((
                        position.copy(),
                        energy,
                        direction.copy(),
                        material,
                        child_weight,
                        detector_scored,
                        True,
                    ))

                split_events += 1
                branch_finished = True
                break

            if material == "detector" and not detector_scored:
                detector_count += weight * detector_score(energy)
                detector_scored = True
                record("detector_score")

            boundary = next_boundary(
                position,
                direction,
                geometry,
                configuration,
            )

            boundary_distance = (
                float(boundary.distance)
                if boundary is not None
                else np.inf
            )

            channels = {}
            lookup_energy = energy

            if material not in ("vacuum", "detector"):
                lookup_energy, endpoint_used = policy.lookup_energy(energy)
                endpoint_lookups += int(endpoint_used)
                channels = library.macroscopic(material, lookup_energy)

            total = float(sum(channels.values()))
            collision_distance = sample_collision_distance(rng, total)

            if not np.isfinite(min(collision_distance, boundary_distance)):
                raise RuntimeError(
                    "No finite collision or boundary ahead."
                )

            if collision_distance < boundary_distance:
                position = position + collision_distance * direction
                reaction = sample_reaction(rng, channels)

                # Record incoming energy and direction.
                record("collision", collision_distance, reaction)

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
                    absorbed_weight += weight

                    if (
                        material == "gold"
                        and reaction == "radiative_capture"
                    ):
                        target_capture += weight

                    record("absorption", reaction=reaction)
                    branch_finished = True
                    break

                energy = float(outcome.energy_mev)
                direction = np.asarray(outcome.direction, dtype=float)

                if not np.isfinite(energy) or energy <= 0:
                    raise RuntimeError(
                        "Scattering produced a nonpositive or invalid energy."
                    )

                record("after_scattering", reaction=reaction)

            else:
                if boundary.material_before != material:
                    raise RuntimeError(
                        "Boundary region mismatch: "
                        f"current={material}, "
                        f"tracker={boundary.material_before}."
                    )

                position = np.array(
                    [boundary.x, boundary.y, boundary.z],
                    dtype=float,
                )
                material = boundary.material_after
                record("boundary_crossing", boundary_distance)

                if material != "outside":
                    proposed_position = (
                        position + BOUNDARY_EPSILON_CM * direction
                    )

                    proposed_material = material_at(
                        proposed_position[0],
                        proposed_position[1],
                        geometry,
                        configuration,
                    )

                    if proposed_material != material:
                        raise RuntimeError(
                            "Could not move safely across a boundary."
                        )

                    position = proposed_position

        if not branch_finished:
            raise RuntimeError(
                "A particle branch exceeded maximum_events. "
                "This original history is incomplete."
            )

    if split_events > 1:
        raise AssertionError("An original history split more than once.")

    if not np.isclose(
        absorbed_weight + escaped_weight,
        1.0,
        rtol=0.0,
        atol=1e-10,
    ):
        raise AssertionError(
            "Terminal particle weights do not sum to the source weight."
        )

    if absorbed_weight == 0:
        termination = "escape"
    elif escaped_weight == 0:
        termination = "absorption"
    else:
        termination = "mixed"

    return {
        "termination": termination,
        "target_capture": target_capture,
        "detector_count": detector_count,
        "endpoint_lookups": endpoint_lookups,
        "events": events,
        "split_events": split_events,
        "transport_steps": total_steps,
        "absorbed_weight": absorbed_weight,
        "escaped_weight": escaped_weight,
    }