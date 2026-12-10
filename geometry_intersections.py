import argparse
import math
from pathlib import Path

import numpy as np


def validate_ray(position, direction):
    """Validate a planar or 3D ray and return its x,y components.

    A 3D direction must be a unit vector in 3D.
    Its x,y projection is returned without renormalization.
    """
    position = np.asarray(position, dtype=float)
    direction = np.asarray(direction, dtype=float)

    if position.shape not in ((2,), (3,)):
        raise ValueError("Position must have two or three coordinates.")

    if direction.shape not in ((2,), (3,)):
        raise ValueError("Direction must have two or three components.")

    if not np.all(np.isfinite(position)):
        raise ValueError("Position must be finite.")

    if not np.all(np.isfinite(direction)):
        raise ValueError("Direction must be finite.")

    if not np.isclose(
        np.linalg.norm(direction), 1.0, rtol=0, atol=1e-12
    ):
        raise ValueError("The complete direction vector must have unit length.")

    return position[:2], direction[:2]


def validate_tolerance(tolerance):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative.")


def circle_distances(
    position,
    direction,
    centre,
    radius,
    tolerance=1e-10,
):
    """Return physical distances to an infinite cylindrical surface.

    The cylinder axis is parallel to z.
    centre contains its x,y coordinates.
    Planar rays remain supported for existing checks.
    """
    position_xy, direction_xy = validate_ray(position, direction)
    validate_tolerance(tolerance)

    centre = np.asarray(centre, dtype=float)

    if centre.shape != (2,) or not np.all(np.isfinite(centre)):
        raise ValueError("Cylinder centre needs two finite coordinates.")

    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Radius must be finite and positive.")

    a = float(np.dot(direction_xy, direction_xy))

    # A ray parallel to the cylinder axis has no transverse crossing.
    if a == 0:
        return ()

    offset = position_xy - centre
    b = float(np.dot(offset, direction_xy))
    c = float(np.dot(offset, offset) - radius**2)

    discriminant = b**2 - a * c

    if discriminant < 0:
        return ()

    root = math.sqrt(discriminant)

    # Stable quadratic formula for a*s^2 + 2*b*s + c = 0.
    numerator = -b - math.copysign(root, b)

    if numerator == 0:
        candidates = (-b / a,)
    else:
        candidates = (numerator / a, c / numerator)

    return tuple(sorted({
        float(distance)
        for distance in candidates
        if math.isfinite(distance) and distance > tolerance
    }))


def rectangle_distances(
    position,
    direction,
    bounds,
    tolerance=1e-10,
):
    """Return physical distances to a rectangle extruded along z.

    bounds = (xmin, xmax, ymin, ymax).
    Surface contacts are geometric candidates.
    """
    position_xy, direction_xy = validate_ray(position, direction)
    validate_tolerance(tolerance)

    bounds = np.asarray(bounds, dtype=float)

    if bounds.shape != (4,) or not np.all(np.isfinite(bounds)):
        raise ValueError("Bounds must contain four finite values.")

    xmin, xmax, ymin, ymax = bounds

    if xmin >= xmax or ymin >= ymax:
        raise ValueError("The rectangle must have positive width and height.")

    entry = -math.inf
    exit_distance = math.inf

    coordinate_intervals = (
        (position_xy[0], direction_xy[0], xmin, xmax),
        (position_xy[1], direction_xy[1], ymin, ymax),
    )

    for coordinate, component, lower, upper in coordinate_intervals:
        if component == 0:
            if coordinate < lower or coordinate > upper:
                return ()
            continue

        first = (lower - coordinate) / component
        second = (upper - coordinate) / component

        entry = max(entry, min(first, second))
        exit_distance = min(exit_distance, max(first, second))

        if entry > exit_distance:
            return ()

    return tuple(sorted({
        float(distance)
        for distance in (entry, exit_distance)
        if math.isfinite(distance) and distance > tolerance
    }))


def main():
    parser = argparse.ArgumentParser(
        description="Check physical distances in the extruded geometry."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    from geometry import Geometry

    geometry = Geometry()

    detector_centre = (geometry.detector_x, geometry.detector_y)
    iron_bounds = (
        geometry.iron_start,
        geometry.iron_end,
        -geometry.hatch_half_height,
        geometry.hatch_half_height,
    )

    checks = [
        (
            "Planar detector crossing",
            circle_distances(
                (57.0, 0.0),
                (1.0, 0.0),
                detector_centre,
                geometry.detector_radius,
            ),
            (2.0, 4.0),
        ),
        (
            "3D detector crossing",
            circle_distances(
                (57.0, 0.0, 0.0),
                (0.6, 0.0, 0.8),
                detector_centre,
                geometry.detector_radius,
            ),
            (2.0 / 0.6, 4.0 / 0.6),
        ),
        (
            "Planar iron crossing",
            rectangle_distances(
                (42.0, 0.0),
                (1.0, 0.0),
                iron_bounds,
            ),
            (3.0, 13.0),
        ),
        (
            "3D iron crossing",
            rectangle_distances(
                (42.0, 0.0, 0.0),
                (0.6, 0.0, 0.8),
                iron_bounds,
            ),
            (5.0, 13.0 / 0.6),
        ),
        (
            "3D reverse iron crossing",
            rectangle_distances(
                (60.0, 0.0, 7.0),
                (-0.6, 0.0, 0.8),
                iron_bounds,
            ),
            (5.0 / 0.6, 15.0 / 0.6),
        ),
        (
            "Axial flight inside detector cylinder",
            circle_distances(
                (60.0, 0.0, 0.0),
                (0.0, 0.0, 1.0),
                detector_centre,
                geometry.detector_radius,
            ),
            (),
        ),
        (
            "Axial flight inside iron",
            rectangle_distances(
                (50.0, 0.0, 0.0),
                (0.0, 0.0, 1.0),
                iron_bounds,
            ),
            (),
        ),
    ]

    lines = ["3D geometry intersection checks; distances in cm", ""]
    all_passed = True

    for name, actual, expected in checks:
        passed = (
            len(actual) == len(expected)
            and np.allclose(actual, expected, rtol=0, atol=1e-9)
        )
        all_passed = all_passed and passed

        lines.extend([
            name,
            f"  Calculated: {actual}",
            f"  Expected:   {expected}",
            f"  Passed: {passed}",
            "",
        ])

    lines.append(f"All checks passed: {all_passed}")
    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "geometry"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "intersection_checks.txt").write_text(
            summary, encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("A geometry intersection check failed.")


if __name__ == "__main__":
    main()