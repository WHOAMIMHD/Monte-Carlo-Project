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


def inward_cylinder_distance(position, direction, radius):
    """Distance to entering a cylinder centred at x=y=0.

    The cylinder is infinite along z.
    Distance is measured along the full 3D unit direction.
    """
    xy = position[:2]
    dxy = direction[:2]

    a = float(np.dot(dxy, dxy))
    b = float(np.dot(xy, dxy))
    c = float(np.dot(xy, xy) - radius * radius)

    if c < 0:
        return 0.0

    if a == 0:
        return math.inf

    if c == 0:
        return 0.0 if b < 0 else math.inf

    discriminant = b * b - a * c
    if discriminant <= 0:
        return math.inf

    # Stable roots of a*s^2 + 2*b*s + c = 0.
    q = -b - math.copysign(math.sqrt(discriminant), b)
    if q == 0:
        return math.inf

    for distance in sorted((q / a, c / q)):
        if distance >= 0:
            point = xy + distance * dxy
            if np.dot(point, dxy) < 0:
                return float(distance)

    return math.inf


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
                scores["detector"] += weight * detector_score(energy)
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
                split_distance = inward_cylinder_distance(
                    position, direction, split_radius_cm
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
        "split_events": split_events,
        "transport_steps": transport_steps,
        "endpoint_lookups": endpoint_lookups,
        "entered_gold": entered_gold,
        "absorption_weight": absorption_weight,
        "escape_weight": escape_weight,
    }


def history_rng(seed, configuration, history_id):
    """Reproducible stream for one original source history."""
    config_index = list(MODERATOR_RADII).index(configuration)

    return np.random.default_rng(
        np.random.SeedSequence([
            seed,
            config_index,
            history_id,
        ])
    )


def verify_unsplit(geometry, library, configuration, seed):
    """Compare ten unsplit histories with the original transport."""
    from neutron_history import simulate_history
    from compare_gold_estimators import gold_track_length_score
    from compare_three_gold_estimators import gold_probability_score

    for history_id in range(1, 11):
        original = simulate_history(
            history_rng(seed, configuration, history_id),
            geometry,
            library,
            configuration,
        )

        new = simulate_split_history(
            history_rng(seed, configuration, history_id),
            geometry,
            library,
            configuration,
            split_factor=1,
        )

        track, _, _ = gold_track_length_score(
            original["events"], library
        )
        probability, _ = gold_probability_score(
            original["events"],
            geometry,
            library,
            configuration,
        )

        expected = {
            "gold_capture": original["target_capture"],
            "gold_track_length": track,
            "gold_flight_probability": probability,
            "detector": original["detector_count"],
        }

        for name, value in expected.items():
            if not math.isclose(
                new[name],
                value,
                rel_tol=1e-10,
                abs_tol=1e-14,
            ):
                raise AssertionError(
                    f"Unsplit comparison failed: history={history_id}, "
                    f"score={name}, original={value}, new={new[name]}"
                )

        expected_escape = float(
            original["termination"] == "escape"
        )

        if new["escape_weight"] != expected_escape:
            raise AssertionError(
                "Unsplit termination comparison failed."
            )

        if new["endpoint_lookups"] != original["endpoint_lookups"]:
            raise AssertionError("Unsplit endpoint counts differ.")

    print(
        f"[{configuration}] Ten unsplit reference histories passed.",
        flush=True,
    )



def cpu_efficiency(standard_error, cpu_seconds):
    if standard_error is None or cpu_seconds <= 0:
        return "undetermined"
    se = float(standard_error)
    if not 0 < se < float("inf"):
        return "undetermined"
    return f"{1.0 / (se**2 * cpu_seconds):.6e}"


def run_batch(args, geometry, library, configuration, results_dir):
    """Run a sequential batch; also used by test_inner_splitting.py."""
    tallies = {
        name: HistoryStatistics()
        for name in SCORE_NAMES
    }

    split_histories = 0
    gold_histories = 0
    endpoint_histories = 0
    total_steps = 0
    absorption_weight = 0.0
    escape_weight = 0.0

    radius_tag = f"{args.split_radius:g}".replace(".", "p")
    stem = (
        f"splitting_{configuration}_M{args.split_factor}"
        f"_R{radius_tag}_n{args.n}_seed{args.seed}_cpu"
    )

    file = None
    writer = None

    if results_dir is not None:
        file = (results_dir / f"{stem}_histories.csv").open(
            "w",
            newline="",
            encoding="utf-8",
        )

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "history",
                *SCORE_NAMES,
                "split_events",
                "transport_steps",
                "endpoint_lookups",
                "entered_gold",
                "absorption_weight",
                "escape_weight",
            ],
        )
        writer.writeheader()

    cpu_start = time.process_time()
    start = time.perf_counter()
    history_id = 0

    try:
        for history_id in range(1, args.n + 1):
            result = simulate_split_history(
                history_rng(
                    args.seed, configuration, history_id
                ),
                geometry,
                library,
                configuration,
                split_factor=args.split_factor,
                split_radius_cm=args.split_radius,
                maximum_events=args.maximum_events,
            )

            # ONE score per original source history,
            # including all descendant contributions.
            for name in SCORE_NAMES:
                tallies[name].add(result[name])

            split_histories += int(result["split_events"] > 0)
            gold_histories += int(result["entered_gold"])
            endpoint_histories += int(
                result["endpoint_lookups"] > 0
            )
            total_steps += result["transport_steps"]
            absorption_weight += result["absorption_weight"]
            escape_weight += result["escape_weight"]

            if writer is not None:
                writer.writerow({
                    "history": history_id,
                    **result,
                })

            if (
                history_id % args.progress_every == 0
                or history_id == args.n
            ):
                if file is not None:
                    file.flush()

                print(
                    f"[{configuration}, M={args.split_factor}] "
                    f"{history_id}/{args.n}; "
                    f"split histories={split_histories}; "
                    f"histories reaching gold={gold_histories}",
                    flush=True,
                )

    except Exception as error:
        message = (
            f"INCOMPLETE: {stem}, history {history_id}\n"
            f"{type(error).__name__}: {error}\n"
        )

        if results_dir is not None:
            (results_dir / f"{stem}_FAILED.txt").write_text(
                message,
                encoding="utf-8",
            )

        raise RuntimeError(message) from error

    finally:
        if file is not None:
            file.close()

    elapsed = time.perf_counter() - start
    cpu_seconds = time.process_time() - cpu_start

    lines = [
        "Single-stage particle splitting",
        f"Configuration: {configuration}",
        f"Source histories: {args.n}",
        f"Seed: {args.seed}",
        f"Splitting factor: {args.split_factor}",
        f"Splitting cylinder radius: {args.split_radius:g} cm",
        f"H/C temperature: {TEMPERATURE_K:g} K",
        f"H/C thermal switching energy: {THERMAL_MAX_ENERGY_EV:g} eV",
        f"Source histories split: {split_histories}",
        f"Source histories with a gold path: {gold_histories}",
        f"Source histories using endpoint lookup: {endpoint_histories}",
        f"Total transport loop steps: {total_steps}",
        f"Total absorbed weight: {absorption_weight:.8g}",
        f"Total escaped weight: {escape_weight:.8g}",
        f"Runtime: {elapsed:.3f} seconds",
        "",
    ]

    for name, tally in tallies.items():
        append_score_summary(lines, name, tally, 0.15)
        lines.append(
            f"  CPU efficiency: {cpu_efficiency(tally.standard_error, cpu_seconds)}"
        )

        rse = tally.relative_error

        if rse is not None and rse > 0:
            fom = 1.0 / (rse * rse * elapsed)
            lines.append(
                "  Figure of merit 1/(RSE^2 * seconds): "
                f"{fom:.6g}"
            )
        else:
            lines.append("  Figure of merit: undetermined")

        lines.append("")

    lines.extend([
        "Higher figure of merit indicates better measured precision per time.",
        "Few scoring histories make this comparison provisional.",
        "All descendants are grouped into their original source history.",
        "One split maximum; no Russian roulette.",
        "Existing physical and boundary-nudge approximations are retained.",
    ])

    lines.extend([
        f"Measured batch CPU time: {cpu_seconds:.3f} CPU-s",
        "CPU efficiency = 1 / (SE^2 * CPU seconds).",
        "Batch CPU timing excludes setup before the history loop.",
    ])
    summary = "\n".join(lines) + "\n"

    if results_dir is not None:
        (results_dir / f"{stem}_summary.txt").write_text(
            summary,
            encoding="utf-8",
        )

        failure_marker = results_dir / f"{stem}_FAILED.txt"
        if failure_marker.exists():
            failure_marker.unlink()

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Compare unsplit and single-stage splitting transport."
    )

    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument(
        "--spheres",
        nargs="+",
        choices=list(MODERATOR_RADII),
        default=["30"],
    )
    parser.add_argument("--split-factor", type=int, default=10)
    parser.add_argument("--split-radius", type=float, default=20.0)
    parser.add_argument(
        "--maximum-events",
        type=int,
        default=1_000_000,
    )
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--verify-unsplit", action="store_true")
    parser.add_argument("--save-results", action="store_true")

    args = parser.parse_args()

    if args.n < 2 or args.seed < 0:
        parser.error(
            "--n must be >= 2 and --seed must be nonnegative."
        )

    if args.split_factor < 1:
        parser.error("--split-factor must be >= 1.")

    if not math.isfinite(args.split_radius) or not (
        1.25 < args.split_radius < 39.0
    ):
        parser.error(
            "--split-radius must be between 1.25 and 39 cm."
        )

    if args.maximum_events < 1 or args.progress_every < 1:
        parser.error(
            "Event limit and progress interval must be positive."
        )

    geometry = Geometry()
    library = MaterialLibrary()

    results_dir = None
    if args.save_results:
        results_dir = PROJECT_DIR / "results" / "transport"
        results_dir.mkdir(parents=True, exist_ok=True)

    for configuration in dict.fromkeys(args.spheres):
        if args.verify_unsplit:
            verify_unsplit(
                geometry,
                library,
                configuration,
                args.seed,
            )

        summary = run_batch(
            args,
            geometry,
            library,
            configuration,
            results_dir,
        )
        print(summary)

    if results_dir is not None:
        print(f"Results saved in {results_dir}")


if __name__ == "__main__":
    main()