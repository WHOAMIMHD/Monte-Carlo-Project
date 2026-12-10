import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

from geometry import Geometry, MODERATOR_RADII


MATERIALS = (
    "outside",
    "vacuum",
    "borated_polyethylene",
    "cadmium",
    "iron",
    "polyethylene",
    "gold",
    "detector",
)

COLORS = (
    "lightgray",
    "white",
    "forestgreen",
    "royalblue",
    "deepskyblue",
    "plum",
    "darkorange",
    "purple",
)


def in_rectangle(x, y, xmin, xmax, ymin, ymax):
    return xmin <= x < xmax and ymin <= y < ymax


def material_at(x, y, geometry, configuration):
    """Return the region containing (x, y), with coordinates in cm."""
    g = geometry
    outer_radius = MODERATOR_RADII[configuration]

    cavity = g.cavity_half_width
    outer = g.outer_half_width
    recess = g.recess_half_width
    hatch = g.hatch_half_height
    thickness = g.cadmium_thickness

    # Simulation domain: main square plus the external detector region.
    in_main_domain = in_rectangle(
        x, y, -outer, outer, -outer, outer
    )
    in_extension = in_rectangle(
        x, y, outer, g.escape_x, -hatch, hatch
    )
    if not (in_main_domain or in_extension):
        return "outside"

    detector_distance_squared = (
        (x - g.detector_x) ** 2 + (y - g.detector_y) ** 2
    )
    if detector_distance_squared < g.detector_radius**2:
        return "detector"

    radius_squared = x**2 + y**2

    if radius_squared < g.target_radius**2:
        return "gold"

    if (
        g.moderator_inner_radius**2
        <= radius_squared
        < outer_radius**2
    ):
        return "polyethylene"

    if in_rectangle(
        x, y, g.iron_start, g.iron_end, -hatch, hatch
    ):
        return "iron"

    # Same cadmium rectangles as in the geometry drawing.
    cadmium_regions = (
        (-cavity, -cavity + thickness, -cavity, cavity),
        (-cavity, cavity, -cavity, -cavity + thickness),
        (cavity - thickness, cavity, -cavity, cavity),
        (-cavity, -recess, cavity - thickness, cavity),
        (recess, cavity, cavity - thickness, cavity),
        (-recess, -recess + thickness, cavity - thickness, outer),
        (recess - thickness, recess, cavity - thickness, outer),
    )

    for bounds in cadmium_regions:
        if in_rectangle(x, y, *bounds):
            return "cadmium"

    in_cavity = in_rectangle(
        x, y, -cavity, cavity, -cavity, cavity
    )
    in_recess = in_rectangle(
        x, y, -recess, recess, cavity, outer
    )
    in_external_vacuum = in_rectangle(
        x, y, g.iron_end, g.escape_x, -hatch, hatch
    )

    if in_cavity or in_recess or in_external_vacuum:
        return "vacuum"

    return "borated_polyethylene"


def main():
    parser = argparse.ArgumentParser(
        description="Inspect the material assigned to each position."
    )
    parser.add_argument(
        "--sphere", choices=MODERATOR_RADII, default="30"
    )
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    geometry = Geometry()

    # Representative points, away from material boundaries.
    check_points = (
        ("Target centre", 0.0, 0.0),
        ("Source", 0.0, 45.0),
        ("Moderator location", 2.0, 0.0),
        ("Cavity vacuum", 20.0, 0.0),
        ("Cadmium lining", 39.95, 0.0),
        ("Hatch polyethylene", 42.0, 0.0),
        ("Iron", 50.0, 0.0),
        ("External vacuum", 57.0, 0.0),
        ("Detector centre", 60.0, 0.0),
        ("Beyond escape boundary", 63.0, 0.0),
    )

    lines = [f"Material checks for configuration: {args.sphere}"]
    for name, x, y in check_points:
        material = material_at(x, y, geometry, args.sphere)
        lines.append(f"{name}: ({x}, {y}) cm -> {material}")

    summary = "\n".join(lines) + "\n"
    print(summary)

    # This grid is only for visual inspection.
    # The material function itself uses exact geometric inequalities.
    x_values = np.linspace(-52.0, 64.0, 581)
    y_values = np.linspace(-52.0, 52.0, 521)
    material_ids = {name: index for index, name in enumerate(MATERIALS)}

    grid = np.empty((len(y_values), len(x_values)), dtype=int)

    for row, y in enumerate(y_values):
        for column, x in enumerate(x_values):
            material = material_at(x, y, geometry, args.sphere)
            grid[row, column] = material_ids[material]

    cmap = ListedColormap(COLORS)
    norm = BoundaryNorm(
        np.arange(len(MATERIALS) + 1) - 0.5,
        len(MATERIALS),
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.pcolormesh(
        x_values,
        y_values,
        grid,
        cmap=cmap,
        norm=norm,
        shading="nearest",
    )
    colorbar = fig.colorbar(image, ax=ax, ticks=range(len(MATERIALS)))
    colorbar.ax.set_yticklabels(MATERIALS)

    ax.set_aspect("equal")
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_title(f"Material map — configuration {args.sphere}")
    fig.tight_layout()

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "geometry"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            results_dir / f"material_map_{args.sphere}.png",
            dpi=300,
        )
        (results_dir / f"material_checks_{args.sphere}.txt").write_text(
            summary, encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")

    plt.show()


if __name__ == "__main__":
    main()