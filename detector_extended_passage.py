"""Run the detector pilot with front, upper, and lower splitting surfaces."""

import csv
import importlib
import math
import multiprocessing as mp
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "transport"

TRANSPORT_MODULE = "_detector_extended_transport"
DRIVER_MODULE = "_detector_extended_driver"


def replace_once(text, old, new):
    """Stop if the installed source differs from the checked version."""
    if text.count(old) != 1:
        raise RuntimeError(
            "The installed simulator differs from the expected version. "
            f"Could not uniquely locate:\n{old}"
        )
    return text.replace(old, new, 1)


def save_module(name, source):
    path = ROOT / f"{name}.py"
    compile(source, str(path), "exec")
    if path.exists() and path.read_text(encoding="utf-8") == source:
        return
    temporary = path.with_suffix(".tmp")
    temporary.write_text(source, encoding="utf-8")
    temporary.replace(path)


SURFACE_FUNCTION = '''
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

'''


def build_transport():
    source = (ROOT / "detector_passage_transport.py").read_text(
        encoding="utf-8-sig"
    )

    source = replace_once(
        source,
        "def simulate_split_history(",
        SURFACE_FUNCTION + "\ndef simulate_split_history(",
    )

    source = replace_once(
        source,
        "    split_events = 0",
        '    split_surface = "none"\n'
        '    band_scores = {"thermal": 0.0, "middle": 0.0, "fast": 0.0}\n'
        "    split_events = 0",
    )

    source = replace_once(
        source,
        '                scores["detector"] += weight * detector_score(energy)',
        "                contribution = weight * detector_score(energy)\n"
        '                scores["detector"] += contribution\n'
        "                energy_ev = energy * 1e6\n"
        "                if energy_ev < 0.125:\n"
        '                    band = "thermal"\n'
        "                elif energy_ev <= 10.0:\n"
        '                    band = "middle"\n'
        "                else:\n"
        '                    band = "fast"\n'
        "                band_scores[band] += contribution",
    )

    source = replace_once(
        source,
        "                split_distance = passage_split_distance(position, direction)",
        "                split_distance, candidate_surface = extended_split_distance(\n"
        "                    position, direction, geometry\n"
        "                )",
    )

    # Record the surface only if it actually wins the race against the
    # next collision and the next physical boundary.
    source = replace_once(
        source,
        "                split_events += 1",
        "                split_surface = candidate_surface\n"
        "                split_events += 1",
    )

    source = replace_once(
        source,
        '        "split_events": split_events,',
        '        "split_surface": split_surface,\n'
        '        "band_scores": band_scores,\n'
        '        "split_events": split_events,',
    )
    save_module(TRANSPORT_MODULE, source)


def build_driver():
    source = (ROOT / "detector_passage_split.py").read_text(encoding="utf-8-sig")

    source = replace_once(
        source,
        "from detector_passage_transport import simulate_split_history",
        f"from {TRANSPORT_MODULE} import simulate_split_history",
    )

    # Support either the original driver or a driver already allowing M10.
    if "choices=(1, 5), default=5" in source:
        source = replace_once(
            source, "choices=(1, 5), default=5", "choices=(1, 5, 10), default=5"
        )
    elif "choices=(1, 5, 10), default=5" not in source:
        raise RuntimeError("Could not verify the driver's splitting-factor options.")

    source = replace_once(
        source,
        'f"detector_{configuration}_passage_M{args.split_factor}"',
        'f"detector_{configuration}_extended_passage_M{args.split_factor}"',
    )

    source = replace_once(
        source,
        '                int(result["transport_steps"]),',
        '                int(result["transport_steps"]),\n'
        '                result["split_surface"],\n'
        '                result["band_scores"]["thermal"],\n'
        '                result["band_scores"]["middle"],\n'
        '                result["band_scores"]["fast"],',
    )

    source = replace_once(
        source,
        '"history", "detector_score", "endpoint_lookups", "transport_steps"',
        '"history", "detector_score", "endpoint_lookups", "transport_steps",\n'
        '                "split_surface", "thermal_score", "middle_score", '
        '"fast_score"',
    )
    source = replace_once(
        source,
        "for _, score, endpoint_lookups, history_steps in rows:",
        "for _, score, endpoint_lookups, history_steps, surface, "
        "thermal, middle, fast in rows:\n"
        "                    if not math.isclose(score, thermal + middle + fast,\n"
        "                                        rel_tol=1e-12, abs_tol=1e-15):\n"
        '                        raise RuntimeError("Detector band scores disagree.")',
    )
    save_module(DRIVER_MODULE, source)


def check_surfaces(module):
    g = module.Geometry()
    # With the current geometry these are non-edge test points on each face.
    tests = [
        ((39, 0, 0), (1, 0, 0), "front"),
        ((45, 21, 0), (0, -1, 0), "upper"),
        ((45, -21, 0), (0, 1, 0), "lower"),
        ((51, 21, 0), (0, -1, 0), "none"),
        ((45, 19, 0), (0, 1, 0), "none"),
        ((45, -19, 0), (0, -1, 0), "none"),
    ]
    for position, direction, expected in tests:
        distance, actual = module.extended_split_distance(position, direction, g)
        if actual != expected or math.isfinite(distance) != (expected != "none"):
            raise AssertionError(f"Surface check failed: {position}, {direction}")


def summarize_surfaces(path):
    names = ("none", "front", "upper", "lower")
    groups = {
        name: {"histories": 0, "scorers": 0, "scores": [0.0, 0.0, 0.0]}
        for name in names
    }
    bands = ("thermal_score", "middle_score", "fast_score")

    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            group = groups[row["split_surface"]]
            group["histories"] += 1
            group["scorers"] += int(float(row["detector_score"]) > 0)
            for i, band in enumerate(bands):
                group["scores"][i] += float(row[band])

    total = sum(group["histories"] for group in groups.values())
    lines = [
        "Detector contributions grouped by first splitting surface",
        "Band contributions are expected counts per million original source neutrons.",
        "surface | original histories | scoring histories | thermal | middle | fast",
    ]
    for name in names:
        group = groups[name]
        contributions = [score * 1e6 / total for score in group["scores"]]
        lines.append(
            f"{name:5s} | {group['histories']:8d} | {group['scorers']:6d} | "
            + " | ".join(f"{value:.6g}" for value in contributions)
        )

    summary = "\n".join(lines)
    print("\n" + summary)
    out = path.with_name(path.name.replace("_histories.csv", "_surfaces.txt"))
    out.write_text(summary + "\n", encoding="utf-8")


def main():
    build_transport()
    build_driver()
    importlib.invalidate_caches()
    extended = importlib.import_module(TRANSPORT_MODULE)
    check_surfaces(extended)

    pattern = "detector_*_extended_passage_M*_cpu_histories.csv"
    previous = {p: p.stat().st_mtime_ns for p in RESULTS.glob(pattern)}
    driver = importlib.import_module(DRIVER_MODULE)
    driver.main()

    if "--save-results" in sys.argv:
        for path in sorted(RESULTS.glob(pattern)):
            if previous.get(path) != path.stat().st_mtime_ns:
                summarize_surfaces(path)


if __name__ == "__main__":
    mp.freeze_support()
    main()