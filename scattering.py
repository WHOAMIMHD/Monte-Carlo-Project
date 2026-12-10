import argparse
from pathlib import Path

import numpy as np

from elastic_scattering import sample_elastic_scattering
from thermal_elastic_scattering import sample_thermal_elastic_scattering


# Transport defaults. These are modelling choices.
TEMPERATURE_K = 293.6
THERMAL_MAX_ENERGY_EV = 1.0

# Approximate nucleus-to-neutron mass ratios.
ELASTIC_MASS_RATIOS = {
    "gold": {
        "elastic": 197.0,
    },
    "polyethylene": {
        "H1_elastic": 1.0,
        "C12_elastic": 12.0,
    },
    "borated_polyethylene": {
        "H1_elastic": 1.0,
        "C12_elastic": 12.0,
        "B10_elastic": 10.0,
        "B11_elastic": 11.0,
    },
    "cadmium": {
        "elastic": 112.0,
    },
    "iron": {
        "elastic": 56.0,
    },
}

THERMAL_PAIRS = {
    ("polyethylene", "H1_elastic"),
    ("polyethylene", "C12_elastic"),
    ("borated_polyethylene", "H1_elastic"),
    ("borated_polyethylene", "C12_elastic"),
}


def use_thermal_scattering(
    material_name,
    reaction_name,
    energy_mev,
    thermal_max_energy_ev=THERMAL_MAX_ENERGY_EV,
):
    """Select the thermal model using actual neutron energy."""
    return (
        (material_name, reaction_name) in THERMAL_PAIRS
        and energy_mev <= thermal_max_energy_ev * 1e-6
    )


def scatter_elastically(
    rng,
    material_name,
    reaction_name,
    energy_mev,
    direction,
    *,
    temperature_k=TEMPERATURE_K,
    thermal_max_energy_ev=THERMAL_MAX_ENERGY_EV,
):
    """Return outgoing neutron energy and laboratory unit direction.

    Energy units: MeV.
    Directions: three components.

    H-1 and C-12 in polyethylene:
        Free-gas thermal scattering up to the switching energy.
        Stationary-nucleus scattering above it.

    Other elastic channels:
        Existing stationary-nucleus approximation.

    This function changes neither cross sections nor particle weights.
    Supply actual neutron energy, not endpoint-clamped lookup energy.
    """
    try:
        mass_ratio = ELASTIC_MASS_RATIOS[material_name][reaction_name]
    except KeyError as error:
        raise ValueError(
            "Unsupported elastic material/reaction pair: "
            f"{material_name!r}, {reaction_name!r}."
        ) from error

    energy = np.asarray(energy_mev, dtype=float)
    if energy.ndim != 0 or not np.isfinite(energy) or energy <= 0:
        raise ValueError("Energy must be one finite positive value.")
    energy = float(energy)

    if not np.isfinite(temperature_k) or temperature_k <= 0:
        raise ValueError("Temperature must be finite and positive.")

    if (
        not np.isfinite(thermal_max_energy_ev)
        or thermal_max_energy_ev < 0
    ):
        raise ValueError("Thermal switching energy must be nonnegative.")

    if use_thermal_scattering(
        material_name,
        reaction_name,
        energy,
        thermal_max_energy_ev,
    ):
        return sample_thermal_elastic_scattering(
            rng,
            energy,
            direction,
            mass_ratio,
            temperature_k=temperature_k,
        )

    return sample_elastic_scattering(
        rng,
        energy,
        direction,
        mass_ratio,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Check stationary/thermal elastic-scattering routing."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if args.seed < 0:
        parser.error("--seed must be nonnegative.")

    incoming_direction = np.array([0.6, 0.0, 0.8])
    cutoff_mev = THERMAL_MAX_ENERGY_EV * 1e-6

    # Check cold, thermal, exact switch, just above switch, and fast states.
    cases = [
        ("very_cold", 1e-14, True),
        ("thermal", 0.0253e-6, True),
        ("at_switch", cutoff_mev, True),
        ("above_switch", np.nextafter(cutoff_mev, np.inf), False),
        ("fast", 2.0, False),
    ]

    lines = [
        "Elastic-scattering integration checks",
        f"Temperature: {TEMPERATURE_K:g} K",
        f"Thermal switching energy: {THERMAL_MAX_ENERGY_EV:g} eV",
        "Thermal treatment: H-1 and C-12 in both polyethylene materials",
        "Other nuclei: stationary approximation",
        "Cross-section tables and particle weights unchanged",
        "Free-gas approximation; molecular binding omitted",
        "",
    ]

    rows = [
        "material,reaction,case,model,incoming_energy_MeV,"
        "outgoing_energy_MeV,energy_gained,passed"
    ]

    all_passed = True
    test_index = 0

    for material_name, reactions in ELASTIC_MASS_RATIOS.items():
        for reaction_name, mass_ratio in reactions.items():
            for case_name, incoming_energy, below_switch in cases:
                test_index += 1
                pair = (material_name, reaction_name)
                expected_thermal = (
                    pair in THERMAL_PAIRS and below_switch
                )

                # Identical streams verify that the dispatcher calls
                # exactly the expected underlying sampler.
                seed_sequence = np.random.SeedSequence(
                    [args.seed, test_index]
                )
                rng_dispatch = np.random.default_rng(seed_sequence)
                rng_direct = np.random.default_rng(
                    np.random.SeedSequence([args.seed, test_index])
                )

                energy, direction = scatter_elastically(
                    rng_dispatch,
                    material_name,
                    reaction_name,
                    incoming_energy,
                    incoming_direction,
                )

                if expected_thermal:
                    expected_energy, expected_direction = (
                        sample_thermal_elastic_scattering(
                            rng_direct,
                            incoming_energy,
                            incoming_direction,
                            mass_ratio,
                            temperature_k=TEMPERATURE_K,
                        )
                    )
                    model = "thermal"
                else:
                    expected_energy, expected_direction = (
                        sample_elastic_scattering(
                            rng_direct,
                            incoming_energy,
                            incoming_direction,
                            mass_ratio,
                        )
                    )
                    model = "stationary"

                routing_passed = (
                    energy == expected_energy
                    and np.array_equal(direction, expected_direction)
                )
                state_passed = (
                    np.isfinite(energy)
                    and energy > 0
                    and np.all(np.isfinite(direction))
                    and np.isclose(
                        np.linalg.norm(direction),
                        1.0,
                        rtol=0,
                        atol=1e-12,
                    )
                )

                # Stationary bounds do NOT apply to thermal collisions.
                bounds_passed = True
                if not expected_thermal:
                    alpha = ((mass_ratio - 1) / (mass_ratio + 1)) ** 2
                    bounds_passed = (
                        alpha * incoming_energy
                        <= energy
                        <= incoming_energy
                    )

                passed = bool(
                    routing_passed and state_passed and bounds_passed
                )
                all_passed = all_passed and passed

                rows.append(
                    f"{material_name},{reaction_name},{case_name},"
                    f"{model},{incoming_energy:.12g},{energy:.12g},"
                    f"{energy > incoming_energy},{passed}"
                )

                if not passed:
                    lines.append(
                        f"FAILED: {material_name}, {reaction_name}, "
                        f"{case_name}"
                    )

            lines.append(
                f"Checked {material_name}, {reaction_name}: "
                "cold, thermal, switch boundary, and fast energies"
            )

    lines.extend([
        "",
        f"Number of checked cases: {test_index}",
        f"All integration checks passed: {all_passed}",
        "These checks verify routing and valid outputs,",
        "not full transport accuracy or switching-energy sensitivity.",
    ])

    summary = "\n".join(lines) + "\n"
    print(summary)

    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "scattering"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

        (results_dir / "thermal_connections_summary.txt").write_text(
            summary, encoding="utf-8"
        )
        (results_dir / "thermal_connections.csv").write_text(
            "\n".join(rows) + "\n", encoding="utf-8"
        )
        print(f"Results saved in {results_dir}")

    if not all_passed:
        raise AssertionError("An elastic-scattering integration check failed.")


if __name__ == "__main__":
    main()