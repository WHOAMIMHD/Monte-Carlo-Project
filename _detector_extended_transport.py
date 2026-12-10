import argparse
import csv
import math
import time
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
from scattering import TEMPERATURE_K, THERMAL_MAX_ENERGY_EV
from compare_gold_estimators import HistoryStatistics, append_score_summary


PROJECT_DIR = Path(__file__).resolve().parent
BOUNDARY_NUDGE_CM = 1e-8

SCORE_NAMES = (
    "gold_capture",
    "gold_track_length",
    "gold_flight_probability",
    "detector",
)


def passage_split_distance(position, direction):
    """Distance to the first forward crossing into the door passage."""
    x, y = position[:2]
    dx, dy = direction[:2]
    plane_x = 40.00001
    if dx <= 0.0 or x >= plane_x:
        return math.inf
    distance = (plane_x - x) / dx
    return distance if abs(y + distance * dy) < 20.0 else math.inf



def extended_split_distance(position, direction, geometry):
    """Return distance and label of the next inward splitting-plane crossing."""
    x, y = position[:2]
    dx, dy = direction[:2]

    left = geometry.cavity_half_width
    right = geometry.outer_half_width
    half_height = geometry.hatch_half_height
    inset = 1e-5

    # Use the original front-plane function exactly.
    distance = passage_split_distance(position, direction)
    label = "front" if math.isfinite(distance) else "none"

    if dy < 0:
        side_y = half_height - inset
        if y >= side_y:
            candidate = (side_y - y) / dy
            x_cross = x + candidate * dx
            if left <= x_cross < right and candidate < distance:
                distance, label = candidate, "upper"

    elif dy > 0:
        side_y = -half_height + inset
        if y <= side_y:
            candidate = (side_y - y) / dy
            x_cross = x + candidate * dx
            if left <= x_cross < right and candidate < distance:
                distance, label = candidate, "lower"

    return distance, label


def simulate_split_history(
    rng,
    geometry,
    library,
    configuration,
    split_factor=10,
    split_radius_cm=20.0,
    maximum_events=1_000_000,
    source_state=None,
):
    """Transport one source history and its statistical descendants.

    source_state:
        None: sample using the original isotropic source.
        Otherwise: (position, energy_MeV, unit_direction).

    This function starts with weight 1. Source importance weights
    are applied to its complete history scores by parallel_importance.py.
    """
    policy = EnergyPolicy(library.minimum_mev, library.maximum_mev)

    if source_state is None:
        positions, energies, directions = sample_source(
            rng,
            n_neutrons=1,
            source_position=(geometry.source_x, geometry.source_y, 0.0),
            maximum_energy_mev=min(20.0, library.maximum_mev),
        )
    else:
        source_position, source_energy, source_direction = source_state

        positions = np.asarray(
            source_position, dtype=float
        ).reshape(1, 3)

        energies = np.asarray([source_energy], dtype=float)

        directions = np.asarray(
            source_direction, dtype=float
        ).reshape(1, 3)

        if (
            not np.all(np.isfinite(positions))
            or not np.all(np.isfinite(directions))
            or not np.isfinite(energies[0])
            or energies[0] <= 0
            or not np.isclose(
                np.linalg.norm(directions[0]),
                1.0,
                rtol=0.0,
                atol=1e-12,
            )
        ):
            raise ValueError("Invalid supplied source state.")

    initial_position = positions[0].copy()
    initial_material = material_at(
        initial_position[0],
        initial_position[1],
        geometry,
        configuration,
    )

    # State:
    # position, energy, direction, material, weight,
    # detector_already_scored, already_split.
    bank = [(
        initial_position,
        float(energies[0]),
        directions[0].copy(),
        initial_material,
        1.0,
        False,
        split_factor == 1,
    )]

    scores = dict.fromkeys(SCORE_NAMES, 0.0)

    split_surface = "none"
    band_scores = {"thermal": 0.0, "middle": 0.0, "fast": 0.0}
    split_events = 0
    transport_steps = 0
    endpoint_lookups = 0
    absorption_weight = 0.0
    escape_weight = 0.0
    entered_gold = False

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

        while True:
            transport_steps += 1

            if transport_steps > maximum_events:
                raise RuntimeError(
                    "Source history and descendants exceeded the event limit."
                )

            if material == "outside":
                escape_weight += weight
                break

            if material == "detector" and not detector_scored:
                contribution = weight * detector_score(energy)
                scores["detector"] += contribution
                energy_ev = energy * 1e6
                if energy_ev < 0.125:
                    band = "thermal"
                elif energy_ev <= 10.0:
                    band = "middle"
                else:
                    band = "fast"
                band_scores[band] += contribution
                detector_scored = True

            boundary = next_boundary(
                position, direction, geometry, configuration
            )
            boundary_distance = (
                float(boundary.distance)
                if boundary is not None
                else math.inf
            )

            split_distance = math.inf

            if not already_split:
                split_distance, candidate_surface = extended_split_distance(
                    position, direction, geometry
                )

            channels = {}
            lookup_energy = energy

            if material not in ("vacuum", "detector"):
                lookup_energy, endpoint_used = policy.lookup_energy(energy)
                endpoint_lookups += int(endpoint_used)
                channels = library.macroscopic(material, lookup_energy)

            sigma_total = float(sum(channels.values()))

            # An immediate split requires no collision-distance draw.
            if split_distance == 0.0:
                collision_distance = math.inf
            else:
                collision_distance = sample_collision_distance(
                    rng, sigma_total
                )

            distance = min(
                collision_distance,
                boundary_distance,
                split_distance,
            )

            if not math.isfinite(distance):
                raise RuntimeError(
                    "No finite collision, boundary, or splitting event ahead."
                )

            if material == "gold":
                sigma_capture = float(channels["radiative_capture"])

                scores["gold_track_length"] += (
                    weight * sigma_capture * distance
                )
                entered_gold = entered_gold or distance > 0

                # End the expected flight at the next physical boundary
                # or artificial splitting surface.
                flight_limit = min(boundary_distance, split_distance)

                if sigma_total > 0:
                    probability = (
                        1.0
                        if math.isinf(flight_limit)
                        else -math.expm1(-sigma_total * flight_limit)
                    )

                    scores["gold_flight_probability"] += (
                        weight
                        * sigma_capture / sigma_total
                        * probability
                    )

            # On an exact tie with a physical boundary,
            # process the physical boundary first.
            if (
                split_distance <= collision_distance
                and split_distance < boundary_distance
            ):
                position = position + split_distance * direction
                child_weight = weight / split_factor

                for _ in range(split_factor):
                    bank.append((
                        position.copy(),
                        energy,
                        direction.copy(),
                        material,
                        child_weight,
                        detector_scored,
                        True,
                    ))

                split_surface = candidate_surface
                split_events += 1
                break

            if collision_distance < boundary_distance:
                position = position + collision_distance * direction
                reaction = sample_reaction(rng, channels)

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
                    absorption_weight += weight

                    if (
                        material == "gold"
                        and reaction == "radiative_capture"
                    ):
                        scores["gold_capture"] += weight

                    break

                energy = float(outcome.energy_mev)
                direction = outcome.direction

                if not math.isfinite(energy) or energy <= 0:
                    raise RuntimeError("Invalid outgoing neutron energy.")

            else:
                if boundary is None:
                    raise RuntimeError("Missing physical boundary.")

                if boundary.material_before != material:
                    raise RuntimeError(
                        f"Boundary mismatch: {material} versus "
                        f"{boundary.material_before}."
                    )

                position = np.array([
                    boundary.x,
                    boundary.y,
                    boundary.z,
                ])
                material = boundary.material_after

                if material != "outside":
                    proposed = (
                        position + BOUNDARY_NUDGE_CM * direction
                    )

                    proposed_material = material_at(
                        proposed[0],
                        proposed[1],
                        geometry,
                        configuration,
                    )

                    if proposed_material != material:
                        raise RuntimeError(
                            "Could not cross boundary safely."
                        )

                    position = proposed

    # Unit initial weight is conserved through statistical splitting.
    if not math.isclose(
        absorption_weight + escape_weight,
        1.0,
        rel_tol=0.0,
        abs_tol=1e-10,
    ):
        raise AssertionError(
            "Terminated particle weights do not sum to 1."
        )

    if split_events > 1:
        raise AssertionError(
            "More than one splitting event in a source history."
        )

    return {
        **scores,
        "split_surface": split_surface,
        "band_scores": band_scores,
        "split_events": split_events,
        "transport_steps": transport_steps,
        "endpoint_lookups": endpoint_lookups,
        "entered_gold": entered_gold,
        "absorption_weight": absorption_weight,
        "escape_weight": escape_weight,
    }


