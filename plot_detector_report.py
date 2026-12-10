from pathlib import Path
import csv
from math import sqrt

import matplotlib.pyplot as plt
import numpy as np


OUTPUT = Path(__file__).resolve().parent / "results" / "detector_report_figures"
BLUE = "#2166ac"
ORANGE = "#b45318"

# Means and standard errors are in counts per million source neutrons.
# Band order is thermal, middle, fast.
BARE = {
    "n": 100_000,
    "cpu": 5314.219,
    "total": (1.588777711, 0.2374658788),
    "entry": [(0, 0), (0.7, 0.26456719), (0.422, 0.021359394)],
    "next": [
        (0.094540572, 0.069466594),
        (1.0481885, 0.22521916),
        (0.44604864, 0.015766687),
    ],
}

MODERATED = [
    {
        "n": 50_000,
        "cpu": 3288.125,
        "total": (1.366656746, 0.3127875658),
        "entry": [(0, 0), (1.2, 0.48987345), (0.416, 0.034821877)],
        "next": [
            (0.31530811, 0.26738463),
            (0.64840514, 0.15918226),
            (0.40294349, 0.022806144),
        ],
    },
    {
        "n": 100_000,
        "cpu": 6735.266,
        "total": (1.642790069, 0.2505493729),
        "entry": [(0, 0), (1.5, 0.38727122), (0.469, 0.026321233)],
        "next": [
            (0.04261987, 0.039169671),
            (1.1264683, 0.24655613),
            (0.47370193, 0.018335069),
        ],
    },
]

# Configuration 30 cm, N = 50,000, seed 56.
# Each row contains the method, RSE (%), and measured CPU efficiency.
PERFORMANCE = [
    ("First entry, unsplit*", 20.408, 6.441948e10),
    ("First entry, front ×5", 43.07, 8.636075e8),
    ("First entry, front ×10", 30.540, 1.261442e9),
    ("First entry, front + sides ×10", 30.74, 1.278486e9),
    ("Next event, unsplit", 38.270, 3.2070523e9),
    ("Next event, front ×10", 22.887, 3.1085132e9),
]


def pool(rows):
    """Pool independent batches supplied as (N, mean, standard error)."""
    total_n = sum(n for n, _, _ in rows)
    mean = sum(n * batch_mean for n, batch_mean, _ in rows) / total_n

    # Batch sample variance is N * SE².
    squared_deviations = sum(
        (n - 1) * n * se**2 + n * (batch_mean - mean)**2
        for n, batch_mean, se in rows
    )
    se = sqrt(squared_deviations / ((total_n - 1) * total_n))
    return mean, se


def pooled_moderated():
    result = {
        "n": sum(run["n"] for run in MODERATED),
        "cpu": sum(run["cpu"] for run in MODERATED),
        "total": pool([(run["n"], *run["total"]) for run in MODERATED]),
    }
    for tally in ("entry", "next"):
        result[tally] = [
            pool([(run["n"], *run[tally][band]) for run in MODERATED])
            for band in range(3)
        ]
    return result


def save(fig, name):
    for extension in ("png", "pdf"):
        path = OUTPUT / f"{name}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def plot_yield(configurations):
    fig, ax = plt.subplots(figsize=(6.1, 3.5), layout="constrained")
    labels = [f"{name}\n$N={run['n']:,}$" for name, run in configurations]
    means, errors = np.array([run["total"] for _, run in configurations]).T

    ax.errorbar(
        range(len(labels)), means, yerr=errors,
        fmt="o", color=BLUE, capsize=5, zorder=3,
    )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Expected counts per million source neutrons")
    ax.set_title("Detector response\nFront ×10 + next event, mean ± 1 SE")
    ax.grid(axis="y", alpha=0.25)
    save(fig, "detector_01_yield")

    path = OUTPUT / "detector_01_yield_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Configuration", "Source histories", "Counts per million",
            "SE per million", "RSE (%)", "Measured CPU seconds",
            "CPU efficiency using SE per source neutron",
        ])
        for name, run in configurations:
            mean, se = run["total"]
            efficiency = 1 / ((se * 1e-6)**2 * run["cpu"])
            writer.writerow([
                name, run["n"], f"{mean:.6f}", f"{se:.6f}",
                f"{100 * se / mean:.3f}", f"{run['cpu']:.3f}",
                f"{efficiency:.6e}",
            ])
    print(f"Saved {path}")


def plot_performance():
    labels, rse, efficiency = zip(*PERFORMANCE)
    y = np.arange(len(labels))
    colors = [ORANGE, BLUE, BLUE, BLUE, "#21765e", "#21765e"]

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(9.4, 4.2), sharey=True, layout="constrained",
    )
    fig.suptitle("Detector method comparison\n30 cm · 50,000 histories · seed 56")

    left.scatter(rse, y, c=colors, zorder=3)
    left.axvline(15, color="0.35", linestyle="--", label="15% goal")
    left.set(
        xlabel="Estimated RSE (%)", xlim=(10, 48),
        yticks=y, yticklabels=labels,
    )
    left.invert_yaxis()
    left.legend(loc="lower right", frameon=False, fontsize=8)

    right.scatter(efficiency, y, c=colors, zorder=3)
    right.set_xscale("log")
    right.set_xlabel(r"CPU efficiency, $1/(\mathrm{SE}^2 T_{\rm CPU})$")
    right.tick_params(axis="y", left=False)

    for ax in (left, right):
        ax.grid(axis="x", alpha=0.25)

    fig.supxlabel(
        "* Only fast-band arrivals scored. Next-event efficiencies use "
        "the CPU time of the joint tally run.",
        fontsize=8,
    )
    save(fig, "detector_02_method_performance")


def plot_energy_bands(configurations):
    fig, axes = plt.subplots(
        1, 2, figsize=(8.6, 4), sharey=True, layout="constrained",
    )
    fig.suptitle("Detector contribution by arrival-energy band\nFront ×10 splitting")
    x = np.arange(3)

    for ax, (name, run) in zip(axes, configurations):
        for tally, offset, color, marker, label in [
            ("entry", -0.12, BLUE, "o", "Ordinary first entry"),
            ("next", 0.12, ORANGE, "s", "Sampled-direction next event"),
        ]:
            means, errors = np.asarray(run[tally]).T
            observed = means > 0
            ax.errorbar(
                x[observed] + offset, means[observed], yerr=errors[observed],
                fmt=marker, linestyle="none", color=color, capsize=4,
                label=label, zorder=3,
            )
            if tally == "entry":
                ax.scatter(
                    x[~observed] + offset, means[~observed],
                    facecolors="none", edgecolors=color, marker=marker,
                    zorder=4,
                )

        ax.axhline(0, color="0.75", linewidth=0.8)
        ax.set_title(f"{name} · $N={run['n']:,}$")
        ax.set_xticks(x, ["Thermal", "Middle", "Fast"])
        ax.set_ylim(bottom=-0.06)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Expected counts per million source neutrons")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.supxlabel("Error bars show ±1 SE. Open circles mark no observed arrivals.", fontsize=9)
    save(fig, "detector_03_energy_bands")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    configurations = [("Bare", BARE), ("30 cm", pooled_moderated())]
    plot_yield(configurations)
    plot_performance()
    plot_energy_bands(configurations)


if __name__ == "__main__":
    main()