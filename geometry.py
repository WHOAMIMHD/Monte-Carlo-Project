import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle


@dataclass(frozen=True)
class Geometry:
    """Geometry parameters. All lengths are in centimetres."""

    target_radius: float = 0.05
    escape_x: float = 62.0

    cavity_half_width: float = 40.0
    outer_half_width: float = 50.0
    cadmium_thickness: float = 0.1

    source_x: float = 0.0
    source_y: float = 45.0
    recess_half_width: float = 5.0

    hatch_half_height: float = 20.0
    iron_start: float = 45.0
    iron_end: float = 55.0

    detector_x: float = 60.0
    detector_y: float = 0.0
    detector_radius: float = 1.0

    moderator_inner_radius: float = 1.25

    def __post_init__(self):
        if not 0 < self.target_radius < self.moderator_inner_radius:
            raise ValueError("Target radius must be between 0 and 1.25 cm.")

        if not np.isfinite(self.escape_x):
            raise ValueError("The escape boundary must be finite.")

        if self.escape_x <= self.detector_x + self.detector_radius:
            raise ValueError("The escape boundary must lie beyond the detector.")


# Sphere set 2: labels are outer diameters in cm, values are radii in cm.
MODERATOR_RADII = {
    "bare": 0.0,
    "7": 3.5,
    "12": 6.0,
    "17": 8.5,
    "30": 15.0,
}


def draw_geometry(geometry, configuration):
    """Return a figure of the selected moderator configuration."""
    g = geometry
    outer_radius = MODERATOR_RADII[configuration]

    cavity = g.cavity_half_width
    outer = g.outer_half_width
    recess = g.recess_half_width
    hatch = g.hatch_half_height
    thickness = g.cadmium_thickness

    fig, ax = plt.subplots(figsize=(11, 8))

    def rectangle(x, y, width, height, color, label=None):
        ax.add_patch(
            Rectangle(
                (x, y),
                width,
                height,
                facecolor=color,
                edgecolor="none",
                label=label,
            )
        )

    # Borated polyethylene around the cavity.
    rectangle(
        -outer,
        -outer,
        outer - cavity,
        2 * outer,
        "forestgreen",
        "Borated polyethylene",
    )
    rectangle(
        -cavity,
        -outer,
        outer + cavity,
        outer - cavity,
        "forestgreen",
    )

    # Top shielding, leaving the source recess open.
    rectangle(
        -cavity,
        cavity,
        cavity - recess,
        outer - cavity,
        "forestgreen",
    )
    rectangle(
        recess,
        cavity,
        outer - recess,
        outer - cavity,
        "forestgreen",
    )

    # Right wall above and below the hatch.
    rectangle(
        cavity,
        hatch,
        outer - cavity,
        cavity - hatch,
        "forestgreen",
    )
    rectangle(
        cavity,
        -cavity,
        outer - cavity,
        cavity - hatch,
        "forestgreen",
    )

    # Hatch: 5 cm borated polyethylene followed by 10 cm iron.
    rectangle(
        cavity,
        -hatch,
        g.iron_start - cavity,
        2 * hatch,
        "forestgreen",
    )
    rectangle(
        g.iron_start,
        -hatch,
        g.iron_end - g.iron_start,
        2 * hatch,
        "deepskyblue",
        "Iron",
    )

    # Cadmium occupies the cavity side of the nominal wall boundaries.
    cadmium_color = "royalblue"

    rectangle(
        -cavity,
        -cavity,
        thickness,
        2 * cavity,
        cadmium_color,
        "Cadmium",
    )
    rectangle(
        -cavity,
        -cavity,
        2 * cavity,
        thickness,
        cadmium_color,
    )
    rectangle(
        cavity - thickness,
        -cavity,
        thickness,
        2 * cavity,
        cadmium_color,
    )
    rectangle(
        -cavity,
        cavity - thickness,
        cavity - recess,
        thickness,
        cadmium_color,
    )
    rectangle(
        recess,
        cavity - thickness,
        cavity - recess,
        thickness,
        cadmium_color,
    )

    # Cadmium on the two sides of the source recess.
    rectangle(
        -recess,
        cavity - thickness,
        thickness,
        outer - cavity + thickness,
        cadmium_color,
    )
    rectangle(
        recess - thickness,
        cavity - thickness,
        thickness,
        outer - cavity + thickness,
        cadmium_color,
    )

    # Hollow moderator, made of ordinary polyethylene.
    if outer_radius > 0:
        ax.add_patch(
            Circle(
                (0, 0),
                outer_radius,
                facecolor="plum",
                edgecolor="none",
                label="Ordinary polyethylene",
            )
        )
        ax.add_patch(
            Circle(
                (0, 0),
                g.moderator_inner_radius,
                facecolor="white",
                edgecolor="none",
            )
        )

    # Target and detector are drawn to their actual scale.
    ax.add_patch(
        Circle(
            (0, 0),
            g.target_radius,
            facecolor="darkorange",
            edgecolor="none",
            label="Au-197 target",
        )
    )
    ax.add_patch(
        Circle(
            (g.detector_x, g.detector_y),
            g.detector_radius,
            facecolor="purple",
            edgecolor="none",
            label="Detector D",
        )
    )

    # Marker for the point source.
    ax.plot(
        g.source_x,
        g.source_y,
        "o",
        color="deepskyblue",
        markersize=4,
    )

    ax.annotate(
        "S",
        (g.source_x, g.source_y),
        xytext=(6, 0),
        textcoords="offset points",
    )
    ax.annotate("T", (0, 0), xytext=(5, 5), textcoords="offset points")
    ax.annotate(
        "D",
        (g.detector_x, g.detector_y),
        xytext=(-10, 8),
        textcoords="offset points",
    )

    # Closed escape boundary, including the external vacuum region.
    boundary_x = [
        -outer, outer, outer, g.escape_x, g.escape_x,
        outer, outer, -outer, -outer,
    ]
    boundary_y = [
        outer, outer, hatch, hatch, -hatch,
        -hatch, -outer, -outer, outer,
    ]
    ax.plot(
        boundary_x,
        boundary_y,
        color="red",
        linestyle="--",
        label="Escape boundary",
    )

    ax.set_aspect("equal")
    ax.set_xlim(-outer - 5, g.escape_x + 5)
    ax.set_ylim(-outer - 5, outer + 5)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")

    configuration_label = (
        "bare target"
        if configuration == "bare"
        else f"{configuration} cm moderator"
    )
    ax.set_title(f"Geometry — {configuration_label}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))

    fig.tight_layout()
    return fig


def geometry_summary(geometry, configuration):
    """Return a readable description of the geometry."""
    g = geometry
    outer_radius = MODERATOR_RADII[configuration]

    return (
        "Geometry dimensions in cm\n"
        f"Moderator configuration: {configuration}\n"
        f"Moderator outer radius: {outer_radius}\n"
        f"Moderator inner radius when present: {g.moderator_inner_radius}\n"
        "Target material: Au-197\n"
        "Target centre: (0, 0)\n"
        f"Target diameter: {2 * g.target_radius} cm "
        "(confirmed 1 mm)\n"
        f"Source position: ({g.source_x}, {g.source_y})\n"
        f"Detector centre: ({g.detector_x}, {g.detector_y})\n"
        f"Detector radius: {g.detector_radius}\n"
        f"Hatch polyethylene: x = {g.cavity_half_width} "
        f"to {g.iron_start}\n"
        f"Iron: x = {g.iron_start} to {g.iron_end}\n"
        f"Hatch vertical extent: y = {-g.hatch_half_height} "
        f"to {g.hatch_half_height}\n"
        f"Cadmium thickness: {g.cadmium_thickness}\n"
        "Cadmium placement convention: inside nominal vacuum boundaries\n"
        f"Right escape boundary: x = {g.escape_x}\n"
        "Right escape boundary chosen beyond the detector in vacuum\n"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Inspect the project geometry."
    )
    parser.add_argument(
        "--sphere",
        choices=MODERATOR_RADII,
        default="30",
        help="Moderator outer diameter in cm, or 'bare'.",
    )
    parser.add_argument(
        "--escape-x",
        type=float,
        default=62.0,
        help="Right escape boundary coordinate in cm.",
    )
    parser.add_argument(
        "--save-results",
        action="store_true",
        help="Save the geometry figure and its dimensions.",
    )
    args = parser.parse_args()

    geometry = Geometry(escape_x=args.escape_x)
    summary = geometry_summary(geometry, args.sphere)

    print(summary)
    fig = draw_geometry(geometry, args.sphere)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "geometry"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            results_dir / f"geometry_{args.sphere}.png",
            dpi=300,
        )
        (results_dir / f"geometry_{args.sphere}.txt").write_text(
            summary,
            encoding="utf-8",
        )
        print(f"Results saved in {results_dir}")

    plt.show()


if __name__ == "__main__":
    main()