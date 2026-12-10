from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


OUTPUT = Path(__file__).resolve().parent / "results" / "detector_report_figures"
BLUE = "#2166ac"
ORANGE = "#b45318"
GRAY = "#666666"


def save(fig, name):
    for extension in ("png", "pdf"):
        path = OUTPUT / f"{name}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def pool_batches(batches):
    """Pool independent batches supplied as (N, mean, SE)."""
    total_n = sum(n for n, _, _ in batches)
    mean = sum(n * value for n, value, _ in batches) / total_n
    sum_squares = sum(
        (n - 1) * n * se**2 + n * (value - mean)**2
        for n, value, se in batches
    )
    return mean, sqrt(sum_squares / (total_n * (total_n - 1)))


def plot_zoomed_yield():
    # All means and SEs are in counts per million source neutrons.
    bare = (1.588777711, 0.2374658788)
    moderated = pool_batches([
        (50_000, 1.366656746, 0.3127875658),
        (100_000, 1.642790069, 0.2505493729),
    ])

    fig, ax = plt.subplots(figsize=(7.1, 4.2), layout="constrained")
    for x, (mean, se) in enumerate((bare, moderated)):
        ax.errorbar(x, mean, yerr=se, fmt="o", color=BLUE,
                    capsize=6, markersize=8, zorder=3)
        ax.annotate(f"{mean:.3f} ± {se:.3f}", (x, mean),
                    xytext=(12, 0), textcoords="offset points",
                    va="center", color=BLUE, fontsize=11)

    ax.set_xticks([0, 1], ["Bare\n$N=100{,}000$", "30 cm\n$N=150{,}000$"])
    ax.set(xlim=(-0.4, 1.6), ylim=(1.25, 1.90),
           ylabel="Expected counts per million source neutrons")
    ax.yaxis.set_major_locator(MultipleLocator(0.10))
    ax.set_title("Detector response\nFront ×10 + next event · mean ± 1 SE")
    ax.grid(axis="y", alpha=0.25)
    save(fig, "detector_01_yield")


def plot_bare_comparison():
    # Each row gives the label, mean, SE and marker color.
    runs = [
        ("First entry, unsplit\n$N=150{,}000$ · seed 55",
         0.586666667, 0.0625207378, ORANGE),
        ("First entry, front ×10\n$N=100{,}000$ · seed 66",
         1.122, 0.2661693439, GRAY),
        ("Next event, front ×10\n$N=100{,}000$ · seed 66",
         1.588777711, 0.2374658788, BLUE),
    ]

    fig, ax = plt.subplots(figsize=(8.8, 3.8), layout="constrained")
    for y, (_, mean, se, color) in enumerate(runs):
        ax.errorbar(mean, y, xerr=se, fmt="o", color=color,
                    capsize=5, markersize=7, zorder=3)
        note = f"{100 * se / mean:.2f}% RSE"
        if y == 0:
            note += "\n88 fast scoring histories only"
        ax.text(1.95, y, note, va="center", color=color, fontsize=9)

    ax.set_yticks(range(len(runs)), [label for label, *_ in runs])
    ax.set(xlim=(0, 2.85), ylim=(2.55, -0.55),
           xlabel="Expected counts per million source neutrons (±1 SE)")
    ax.set_title("Bare detector · comparison of scoring results")
    ax.grid(axis="x", alpha=0.25)
    save(fig, "detector_04_bare_comparison")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_zoomed_yield()
    plot_bare_comparison()