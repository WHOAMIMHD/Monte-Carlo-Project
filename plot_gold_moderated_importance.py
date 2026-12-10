from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT = Path(__file__).resolve().parent / "results" / "gold_report_figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

DIAMETERS = [7, 12, 17, 30]
X = np.arange(len(DIAMETERS))
METHODS = ["Sampled capture", "Track length", "Flight probability"]
COLORS = {0.0: "#246795", 0.8: "#B55221"}
LABELS = {0.0: "Isotropic", 0.8: "Targeted (β = 0.8)"}

# Each row contains (mean captures per source neutron, standard error).
# Within each list the moderator diameters are 7, 12, 17 and 30 cm.
DATA = {
    "Sampled capture": {
        0.0: [
            (7.00000000e-05, 2.64495739e-05),
            (1.70000000e-04, 4.35580042e-05),
            (2.10000000e-04, 4.79147115e-05),
            (2.00000000e-05, 2.00000000e-05),
        ],
        0.8: [
            (8.29424482e-05, 5.01064176e-05),
            (2.59511601e-04, 8.69546085e-05),
            (2.45244554e-04, 7.15727240e-05),
            (8.68932100e-05, 1.11381263e-05),
        ],
    },
    "Track length": {
        0.0: [
            (9.49846095e-05, 2.61915115e-05),
            (1.53326040e-04, 2.92021438e-05),
            (2.45869583e-04, 4.69539245e-05),
            (3.34688380e-05, 1.41992335e-05),
        ],
        0.8: [
            (6.63232602e-05, 2.92176861e-05),
            (1.77758962e-04, 3.89830451e-05),
            (1.96130833e-04, 3.75370183e-05),
            (7.51351067e-05, 8.18107385e-06),
        ],
    },
    "Flight probability": {
        0.0: [
            (8.87517277e-05, 2.25915922e-05),
            (1.65166334e-04, 3.01247481e-05),
            (2.19170799e-04, 3.84301206e-05),
            (2.89250896e-05, 1.20808160e-05),
        ],
        0.8: [
            (6.55830188e-05, 2.93778791e-05),
            (1.93093295e-04, 4.41581960e-05),
            (2.06840058e-04, 4.80699141e-05),
            (7.42090686e-05, 7.58068000e-06),
        ],
    },
}

# Total measured CPU seconds, in the same diameter order.
CPU = {
    0.0: np.array([316.797, 370.125, 405.312, 398.203]),
    0.8: np.array([1783.922, 1853.203, 1893.609, 1150.938]),
}


def save_figure(fig, stem):
    for extension in ("pdf", "png"):
        path = OUTPUT / f"{stem}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def diameter_axis(ax):
    ax.set_xticks(X, [str(d) for d in DIAMETERS])
    ax.set_xlabel("Moderator outer diameter (cm)")
    ax.set_xlim(-0.45, len(X) - 0.55)


def plot_yields():
    fig, ax = plt.subplots(figsize=(7.1, 4.1), constrained_layout=True)

    for beta, offset, marker in [(0.0, -0.10, "o"), (0.8, 0.10, "s")]:
        mean, se = np.asarray(DATA["Flight probability"][beta]).T
        ax.errorbar(
            X + offset, mean * 1e6, yerr=se * 1e6,
            fmt=marker, linestyle="none", color=COLORS[beta],
            capsize=4, markersize=6, label=LABELS[beta],
        )

    diameter_axis(ax)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Gold captures per million source neutrons")
    ax.set_title("Gold flight-probability yield\n"
                 "10,000 source histories per point · ×10 splitting · bars show ±1 SE")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)
    save_figure(fig, "gold_05_moderated_importance_yield")


def plot_performance():
    fig, axes = plt.subplots(
        2, 3, figsize=(10, 5.3), sharex=True, sharey="row",
        constrained_layout=True,
    )
    fig.suptitle("Directional importance sampling for moderated gold\n"
                 "10,000 source histories per setting · ×10 splitting")

    for column, method in enumerate(METHODS):
        top, bottom = axes[:, column]
        efficiency = {}

        for beta, offset, marker in [(0.0, -0.10, "o"), (0.8, 0.10, "s")]:
            mean, se = np.asarray(DATA[method][beta]).T
            rse = 100 * se / mean
            efficiency[beta] = 1 / (se**2 * CPU[beta])
            top.scatter(
                X + offset, rse, color=COLORS[beta], marker=marker,
                s=32, label=LABELS[beta], zorder=3,
            )

        top.axhline(15, color="0.35", linestyle="--", linewidth=1,
                    label="15% RSE goal")
        top.set_ylim(0, 110)
        top.set_title(method)
        top.grid(axis="y", alpha=0.2)

        gain = efficiency[0.8] / efficiency[0.0]
        bottom.axhline(1, color="0.35", linestyle="--", linewidth=1)
        bottom.scatter(X, gain, color="#263F4B", s=32, zorder=3)
        for x, value in zip(X, gain):
            bottom.annotate(
                f"{value:.2f}×", (x, value),
                xytext=(0, 8), textcoords="offset points",
                ha="center", fontsize=8,
            )

        bottom.set_yscale("log")
        bottom.set_ylim(0.03, 1.75)
        bottom.set_yticks([0.05, 0.1, 0.25, 0.5, 1.0],
                          ["0.05", "0.10", "0.25", "0.50", "1.00"])
        bottom.grid(axis="y", which="major", alpha=0.2)
        diameter_axis(bottom)

    axes[0, 0].set_ylabel("Estimated RSE (%)")
    axes[1, 0].set_ylabel("CPU efficiency ratio\n(targeted / isotropic)")
    axes[0, 1].legend(loc="upper left", frameon=False, fontsize=8)
    save_figure(fig, "gold_06_moderated_importance_performance")


if __name__ == "__main__":
    plot_yields()
    plot_performance()