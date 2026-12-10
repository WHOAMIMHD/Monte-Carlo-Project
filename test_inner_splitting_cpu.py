import argparse
import math
from pathlib import Path

from geometry import Geometry, MODERATOR_RADII
from materials import MaterialLibrary
from splitting_transport_cpu import run_batch, verify_unsplit


def main():
    parser = argparse.ArgumentParser(
        description="Test single-stage splitting closer to the gold target."
    )
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument(
        "--spheres",
        nargs="+",
        choices=list(MODERATOR_RADII),
        default=["30"],
    )
    parser.add_argument("--split-factor", type=int, default=10)
    parser.add_argument("--split-radius", type=float, default=2.0)
    parser.add_argument("--maximum-events", type=int, default=1_000_000)
    parser.add_argument("--progress-every", type=int, default=500)
    parser.add_argument("--verify-unsplit", action="store_true")
    parser.add_argument("--save-results", action="store_true")
    args = parser.parse_args()

    if args.n < 2:
        parser.error("--n must be at least 2.")
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")
    if args.split_factor < 1:
        parser.error("--split-factor must be at least 1.")
    if args.maximum_events < 1 or args.progress_every < 1:
        parser.error("Event limit and progress interval must be positive.")

    # Keep the splitting surface outside the 1.25 cm central cavity.
    # This includes the earlier 20 cm option.
    if not math.isfinite(args.split_radius) or not (
        1.25 < args.split_radius < 39.0
    ):
        parser.error("--split-radius must be between 1.25 and 39 cm.")

    geometry = Geometry()
    library = MaterialLibrary()

    results_dir = None
    if args.save_results:
        results_dir = (
            Path(__file__).resolve().parent / "results" / "transport"
        )
        results_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Splitting factor: {args.split_factor}\n"
        f"Splitting radius: {args.split_radius:g} cm\n"
        "Each source history can split only once.\n"
        "Descendant scores are combined before uncertainty calculation.",
        flush=True,
    )

    for configuration in dict.fromkeys(args.spheres):
        if args.verify_unsplit:
            verify_unsplit(
                geometry, library, configuration, args.seed
            )

        summary = run_batch(
            args, geometry, library, configuration, results_dir
        )
        print("\n" + summary, flush=True)

    if results_dir is not None:
        print(f"Results saved in {results_dir}")


if __name__ == "__main__":
    main()