import argparse
from pathlib import Path

import numpy as np

from geometry import Geometry
from boundary_tracking import trace_boundaries


def main():
    parser = argparse.ArgumentParser(
        description="Check additional paths through the geometry."
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    geometry = Geometry()

    # Each expected entry contains:
    # (distance from starting point, material before, material after).
    cases = [
        (
            "From target centre through the largest moderator",
            (0.0, 0.0),
            (1.0, 0.0),
            "30",
            [
                (0.05, "gold", "vacuum"),
                (1.25, "vacuum", "polyethylene"),
                (15.0, "polyethylene", "vacuum"),
                (39.9, "vacuum", "cadmium"),
                (40.0, "cadmium", "borated_polyethylene"),
                (45.0, "borated_polyethylene", "iron"),
                (55.0, "iron", "vacuum"),
                (59.0, "vacuum", "detector"),
                (61.0, "detector", "vacuum"),
                (62.0, "vacuum", "outside"),
            ],
        ),
        (
            "From target centre towards the left wall",
            (0.0, 0.0),
            (-1.0, 0.0),
            "bare",
            [
                (0.05, "gold", "vacuum"),
                (39.9, "vacuum", "cadmium"),
                (40.0, "cadmium", "borated_polyethylene"),
                (50.0, "borated_polyethylene", "outside"),
            ],
        ),
        (
            "Upward escape from the source recess",
            (0.0, 45.0),
            (0.0, 1.0),
            "bare",
            [
                (5.0, "vacuum", "outside"),
            ],
        ),
        (
            "Oblique path from inside the iron",
            (50.0, 0.0),
            (0.6, 0.8),
            "bare",
            [
                (25.0 / 3.0, "iron", "vacuum"),
                (20.0, "vacuum", "outside"),
            ],
        ),
    ]

    lines = ["Additional boundary tracking checks", ""]
    all_passed = True

    for name, position, direction, configuration, expected in cases:
        crossings = trace_boundaries(
            position,
            direction,
            geometry,
            configuration,
        )

        actual_distances = [item.distance for item in crossings]
        expected_distances = [item[0] for item in expected]

        actual_transitions = [
            (item.material_before, item.material_after)
            for item in crossings
        ]
        expected_transitions = [
            (item[1], item[2]) for item in expected
        ]

        passed = (
            len(crossings) == len(expected)
            and np.allclose(
                actual_distances,
                expected_distances,
                rtol=0,
                atol=1e-9,
            )
            and actual_transitions == expected_transitions
        )
        all_passed = all_passed and passed

        lines.append(name)
        lines.append(f"Passed: {passed}")

        for item in crossings:
            lines.append(
                f"  s = {item.distance:.8f} cm: "
                f"{item.material_before} -> {item.material_after}"
            )

        if not passed:
            lines.append(f"  Expected: {expected}")

        lines.append("")

    lines.append(f"All checks passed: {all_passed}")
    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "geometry"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        output_path = results_dir / "additional_boundary_checks.txt"
        output_path.write_text(summary, encoding="utf-8")
        print(f"Results saved in {output_path}")

    if not all_passed:
        raise AssertionError("At least one boundary tracking check failed.")


if __name__ == "__main__":
    main()