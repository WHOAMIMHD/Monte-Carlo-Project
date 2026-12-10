"""Replay selected detector histories from the 30 cm, M5 passage runs."""

import argparse
import csv
import inspect
import math
import multiprocessing as mp
import random
import textwrap
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import detector_passage_transport as transport
from geometry import Geometry, MODERATOR_RADII
from materials import MaterialLibrary


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "transport"

FIELDS = [
    "seed", "history", "selection", "saved_history_score", "branch",
    "weight", "source_eV", "passage_eV", "first_iron_eV", "detector_eV",
    "arrival_band", "last_scatter_material", "last_scatter_x_cm",
    "last_scatter_y_cm", "last_scatter_z_cm", "last_scatter_out_eV",
]


def energy_band(energy_eV):
    if energy_eV < 0.125:
        return "thermal"
    if energy_eV <= 10:
        return "middle"
    return "fast"


def instrument_transport():
    """Add observations to an in-memory copy of the installed function.

    No project file is edited. No observation draws a random number.
    Fail explicitly if the expected transport structure has changed.
    """
    source = textwrap.dedent(inspect.getsource(transport.simulate_split_history))

    def insert_before(marker, code):
        nonlocal source
        if source.count(marker) != 1:
            raise RuntimeError(f"Expected one transport observation point: {marker!r}")
        source = source.replace(marker, code + marker, 1)

    insert_before(
        "    while bank:\n",
        "    source_eV = float(energies[0]) * 1e6\n"
        "    passage_eV = None\n"
        "    inherited_iron = None\n"
        "    inherited_scatter = None\n"
        "    branch_number = 0\n"
        "    observations = []\n",
    )
    insert_before(
        "        while True:\n",
        "        branch_number += 1\n"
        "        first_iron = inherited_iron\n"
        "        last_scatter = inherited_scatter\n"
        "        arrival = None\n"
        "        scatter_at_arrival = None\n",
    )
    insert_before(
        '            if material == "detector" and not detector_scored:\n',
        '            if material == "iron" and first_iron is None and arrival is None:\n'
        "                first_iron = energy * 1e6\n",
    )
    insert_before(
        '                scores["detector"] += weight * detector_score(energy)\n',
        "                arrival = energy * 1e6\n"
        "                scatter_at_arrival = last_scatter\n",
    )
    insert_before(
        "                child_weight = weight / split_factor\n",
        "                passage_eV = energy * 1e6\n"
        "                inherited_iron = first_iron\n"
        "                inherited_scatter = last_scatter\n",
    )
    insert_before(
        "                energy = float(outcome.energy_mev)\n",
        "                last_scatter = (material, *map(float, position),\n"
        "                                float(outcome.energy_mev) * 1e6)\n",
    )
    insert_before(
        "    # Unit initial weight is conserved",
        # The original parent stops at splitting. Record terminal paths only,
        # except when the parent itself already made a first detector entry.
        "        if arrival is not None or already_split or split_events == 0:\n"
        "            observations.append((branch_number, weight, source_eV,\n"
        "                                 passage_eV, first_iron, arrival,\n"
        "                                 scatter_at_arrival))\n\n",
    )
    insert_before(
        '        "split_events": split_events,\n',
        '        "observations": observations,\n',
    )

    namespace = vars(transport).copy()
    exec(compile(source, "<detector observation replay>", "exec"), namespace)
    return namespace["simulate_split_history"]


def initialize():
    global geometry, library, replay_function
    geometry = Geometry()
    library = MaterialLibrary()
    replay_function = instrument_transport()


def replay(task):
    seed, history, saved_score, steps, endpoints = task
    index = list(MODERATOR_RADII).index("30")
    rng = np.random.default_rng(np.random.SeedSequence([seed, index, history]))
    result = replay_function(rng, geometry, library, "30", split_factor=5)

    if (
        not math.isclose(result["detector"], saved_score, rel_tol=1e-10, abs_tol=1e-14)
        or result["transport_steps"] != steps
        or result["endpoint_lookups"] != endpoints
    ):
        raise RuntimeError(
            f"Replay mismatch for seed {seed}, history {history}. "
            "Check the CSV, seed, and installed simulation version."
        )

    rows = []
    observed_score = 0.0
    for branch, weight, source, passage, iron, arrival, scatter in result["observations"]:
        if arrival is not None:
            observed_score += weight * transport.detector_score(arrival / 1e6)
        if arrival is None and passage is None:
            continue
        rows.append((
            seed, history, "scorer" if saved_score else "zero_control",
            saved_score, branch, weight, source, passage, iron, arrival,
            energy_band(arrival) if arrival is not None else "no_arrival",
            *(scatter if scatter is not None else (None,) * 5),
        ))

    if not math.isclose(observed_score, saved_score, rel_tol=1e-10, abs_tol=1e-14):
        raise RuntimeError(f"Branch scores disagree for seed {seed}, history {history}")
    return rows


def select_histories(seed, n, controls):
    path = RESULTS / f"detector_30_passage_M5_n{n}_seed{seed}_W6_cpu_histories.csv"
    scoring, zero = [], []
    with path.open(newline="", encoding="utf-8-sig") as file:
        for record in csv.DictReader(file):
            score = float(record["detector_score"])
            task = (
                seed, int(record["history"]), score,
                int(record["transport_steps"]), int(record["endpoint_lookups"]),
            )
            (scoring if score else zero).append(task)

    if len(scoring) + len(zero) != n:
        raise ValueError(f"Unexpected history count in {path}")
    draw = random.Random(100_000 + seed)
    sample = draw.sample(zero, min(controls, len(zero)))
    print(f"Seed {seed}: replaying {len(scoring)} scorers and {len(sample)} controls.")
    return scoring + sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--controls", type=int, default=2000,
                        help="Zero-score original histories sampled per seed.")
    args = parser.parse_args()
    if args.workers < 1 or args.controls < 0:
        parser.error("Use positive workers and nonnegative controls.")

    tasks = select_histories(56, 50_000, args.controls)
    tasks += select_histories(58, 150_000, args.controls)

    path = RESULTS / f"detector_30_M5_seed56_58_trace_controls{args.controls}.csv"
    temp = path.with_suffix(".partial.csv")
    middle = []
    counts = dict(thermal=0, middle=0, fast=0)
    with temp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=initialize,
            mp_context=mp.get_context("spawn"),
        ) as pool:
            for rows in pool.map(replay, tasks, chunksize=10):
                writer.writerows(rows)
                for row in rows:
                    band = row[10]
                    if band in counts:
                        counts[band] += 1
                    if band == "middle":
                        middle.append(dict(zip(FIELDS, row)))
    temp.replace(path)

    print("\nVerified first-entry events:", counts)
    print("\nMiddle-band detector arrivals (all energies in eV)")
    print("Seed | History | Source | Passage | First iron | Detector | Last scatter")
    for row in middle:
        values = []
        for field in ("source_eV", "passage_eV", "first_iron_eV", "detector_eV"):
            value = row[field]
            values.append("—" if value is None else f"{value:.5g}")
        print(row["seed"], row["history"], *values,
              row["last_scatter_material"] or "none", sep=" | ")
    print(f"\nFull branch records: {path}")


if __name__ == "__main__":
    mp.freeze_support()
    main()