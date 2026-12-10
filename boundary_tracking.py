import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from geometry import Geometry, MODERATOR_RADII
from geometry_intersections import circle_distances, validate_ray
from materials_geometry import material_at


@dataclass(frozen=True)
class BoundaryCrossing:
    """One region change along a straight neutron trajectory."""

    distance: float
    x: float
    y: float
    material_before: str
    material_after: str
    z: float = 0.0


def ray_in_3d(position, direction):
    """Validate a ray and extend planar inputs with z=0."""
    validate_ray(position, direction)

    position = np.asarray(position, dtype=float)
    direction = np.asarray(direction, dtype=float)

    if position.shape == (2,):
        position = np.append(position, 0.0)

    if direction.shape == (2,):
        direction = np.append(direction, 0.0)

    return position, direction


def candidate_distances(position, direction, geometry, configuration):
    """Return possible boundary distances measured along the 3D path."""
    position, direction = ray_in_3d(position, direction)
    g = geometry

    cavity = g.cavity_half_width
    outer = g.outer_half_width
    recess = g.recess_half_width
    thickness = g.cadmium_thickness

    # These planes include every rectangular edge in material_at().
    x_planes = (
        -outer,
        -cavity,
        -cavity + thickness,
        -recess,
        -recess + thickness,
        recess - thickness,
        recess,
        cavity - thickness,
        cavity,
        g.iron_start,
        outer,
        g.iron_end,
        g.escape_x,
    )

    y_planes = (
        -outer,
        -cavity,
        -cavity + thickness,
        -g.hatch_half_height,
        g.hatch_half_height,
        cavity - thickness,
        cavity,
        outer,
    )

    distances = []

    for coordinate, component, planes in (
        (position[0], direction[0], x_planes),
        (position[1], direction[1], y_planes),
    ):
        if component == 0:
            continue

        for plane in planes:
            distance = (plane - coordinate) / component

            if np.isfinite(distance) and distance > 0:
                distances.append(float(distance))

    cylinders = [
        ((0.0, 0.0), g.target_radius),
        ((g.detector_x, g.detector_y), g.detector_radius),
    ]

    moderator_radius = MODERATOR_RADII[configuration]

    if moderator_radius > 0:
        cylinders.extend([
            ((0.0, 0.0), g.moderator_inner_radius),
            ((0.0, 0.0), moderator_radius),
        ])

    for centre, radius in cylinders:
        distances.extend(
            circle_distances(
                position,
                direction,
                centre,
                radius,
                tolerance=0.0,
            )
        )

    return sorted(set(distances))


def trace_boundaries(position, direction, geometry, configuration):
    """Return material changes up to the first escape.

    Distances are measured from the original position.
    A starting boundary is assigned to the region immediately ahead.
    """
    position, direction = ray_in_3d(position, direction)

    distances = candidate_distances(
        position, direction, geometry, configuration
    )

    if not distances:
        # An exactly axial ray has no transverse boundary crossings.
        return []

    first_probe = position + 0.5 * distances[0] * direction

    current_material = material_at(
        first_probe[0],
        first_probe[1],
        geometry,
        configuration,
    )

    if current_material == "outside":
        return []

    crossings = []

    for index, distance in enumerate(distances):
        if index + 1 < len(distances):
            next_distance = distances[index + 1]
            probe_distance = distance + 0.5 * (next_distance - distance)
        else:
            # Beyond the last candidate, there are no further surfaces.
            probe_distance = distance + max(1.0, abs(distance))

        probe_position = position + probe_distance * direction

        following_material = material_at(
            probe_position[0],
            probe_position[1],
            geometry,
            configuration,
        )

        if following_material == current_material:
            continue

        crossing_position = position + distance * direction

        crossings.append(
            BoundaryCrossing(
                distance=float(distance),
                x=float(crossing_position[0]),
                y=float(crossing_position[1]),
                z=float(crossing_position[2]),
                material_before=current_material,
                material_after=following_material,
            )
        )

        current_material = following_material

        if current_material == "outside":
            break

    return crossings


def next_boundary(position, direction, geometry, configuration):
    """Return the nearest region crossing, or None if none is found."""
    crossings = trace_boundaries(
        position, direction, geometry, configuration
    )
    return crossings[0] if crossings else None


def main():
    parser = argparse.ArgumentParser(
        description="Check 3D paths through the extruded geometry."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    geometry = Geometry()

    expected_x = np.array([
        39.9, 40.0, 45.0, 55.0, 59.0, 61.0, 62.0
    ])
    expected_transitions = [
        ("vacuum", "cadmium"),
        ("cadmium", "borated_polyethylene"),
        ("borated_polyethylene", "iron"),
        ("iron", "vacuum"),
        ("vacuum", "detector"),
        ("detector", "vacuum"),
        ("vacuum", "outside"),
    ]

    cases = (
        (
            "Planar path through the hatch",
            (20.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
        ),
        (
            "3D path through the hatch",
            (20.0, 0.0, 0.0),
            (0.6, 0.0, 0.8),
        ),
        (
            "Same 3D path starting at a different height",
            (20.0, 0.0, 100.0),
            (0.6, 0.0, 0.8),
        ),
    )

    lines = ["Boundary tracking checks", ""]
    all_passed = True

    for name, position, direction in cases:
        crossings = trace_boundaries(
            position, direction, geometry, configuration="bare"
        )

        actual_distances = np.array([
            crossing.distance for crossing in crossings
        ])
        actual_z = np.array([
            crossing.z for crossing in crossings
        ])
        actual_transitions = [
            (crossing.material_before, crossing.material_after)
            for crossing in crossings
        ]

        expected_distances = (expected_x - position[0]) / direction[0]
        expected_z = position[2] + expected_distances * direction[2]

        passed = (
            len(crossings) == len(expected_x)
            and actual_transitions == expected_transitions
            and np.allclose(
                actual_distances, expected_distances, rtol=0, atol=1e-9
            )
            and np.allclose(
                actual_z, expected_z, rtol=0, atol=1e-9
            )
        )
        all_passed = all_passed and passed

        lines.extend([name, f"Passed: {passed}"])

        for crossing in crossings:
            lines.append(
                f"  s={crossing.distance:.6f} cm, "
                f"position=({crossing.x:.6f}, "
                f"{crossing.y:.6f}, {crossing.z:.6f}) cm: "
                f"{crossing.material_before} -> "
                f"{crossing.material_after}"
            )

        lines.append("")

    axial_result = next_boundary(
        (50.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        geometry,
        configuration="bare",
    )
    axial_passed = axial_result is None
    all_passed = all_passed and axial_passed

    lines.extend([
        f"Axial path has no boundary crossing: {axial_passed}",
        f"All checks passed: {all_passed}",
    ])

    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "geometry"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "boundary_tracking_checks.txt").write_text(
            summary, encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("A boundary tracking check failed.")


if __name__ == "__main__":
    main()