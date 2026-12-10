from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


OUTPUT = Path(__file__).resolve().parent / "results" / "gold_report_figures"

BLUE = "#2166ac"
ORANGE = "#b45309"
GREEN = "#22745b"
GRAY = "#656565"

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def save(fig, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = OUTPUT / f"{name}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(path)
    plt.close(fig)


def pool_equally_weighted_histories(runs):
    """Pool independent runs of the same estimator.

    Each tuple contains (number of histories, mean, standard error).
    Means and standard errors must use the same units.
    """
    total_n = sum(n for n, mean, se in runs)
    pooled_mean = sum(n * mean for n, mean, se in runs) / total_n

    # For each run, history-level sample variance = n * SE^2.
    sum_squares = sum(
        (n - 1) * n * se**2 + n * (mean - pooled_mean)**2
        for n, mean, se in runs
    )
    pooled_se = np.sqrt(sum_squares / ((total_n - 1) * total_n))
    return pooled_mean, pooled_se


# All yields and SEs below are captures per million original source neutrons.
# Bare isotropic unsplit flight-probability runs, seeds 57 and 67.
BARE_MEAN, BARE_SE = pool_equally_weighted_histories([
    (500_000, 6.44769007, 2.07750632),
    (2_000_000, 9.49436324, 1.51225123),
])


def plot_gold_yield():
    """Figure 1. Main physical result for the five configurations."""
    labels = ["Bare", "7 cm", "12 cm", "17 cm", "30 cm"]
    means = [BARE_MEAN, 103.861112, 184.800986, 198.158877, 84.225825]
    errors = [BARE_SE, 11.6907624, 15.5025072, 15.5640705, 10.5946587]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(7.1, 4.1), layout="constrained")
    ax.errorbar(x, means, yerr=errors, fmt="o", color=BLUE, capsize=4)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.45, 4.45)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Moderator outer diameter")
    ax.set_ylabel("Gold captures per million source neutrons")
    ax.set_title("Gold capture yield", loc="left")
    ax.grid(axis="y", alpha=0.22)
    ax.text(
        0.02, 0.98,
        "Flight-probability estimate ± 1 SE\n"
        "Bare: 2,500,000 histories, unsplit\n"
        "Moderated: 50,000 histories each, ×10 splitting",
        transform=ax.transAxes, ha="left", va="top", fontsize=8,
    )
    save(fig, "gold_01_yield")


def plot_splitting():
    """Figure 2. Same estimator and N; compare split and unsplit transport."""
    labels = ["7 cm", "12 cm", "17 cm", "30 cm"]
    x = np.arange(len(labels))
    rse_unsplit = [28.835, 20.326, 19.298, 30.957]
    rse_split = [11.256, 8.389, 7.854, 12.579]

    # Efficiencies use SE in captures per source neutron.
    cpu_unsplit = np.array([694927.4, 515096.7, 553762.9, 719918.5])
    cpu_split = np.array([5113601, 2868872, 2681286, 5269565])
    gain = cpu_split / cpu_unsplit

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(8.8, 3.8), layout="constrained"
    )
    left.scatter(x - 0.09, rse_unsplit, color=GRAY, marker="s",
                 label="Unsplit", zorder=3)
    left.scatter(x + 0.09, rse_split, color=BLUE, marker="o",
                 label="×10 split", zorder=3)
    left.axhline(15, color=ORANGE, linestyle="--", label="15% goal")
    left.set_ylabel("Estimated relative standard error (%)")
    left.set_ylim(0, 37)
    left.legend(fontsize=8, loc="upper center", ncol=3, frameon=False)

    right.bar(x, gain, width=0.53, color=BLUE)
    right.axhline(1, color=GRAY, linestyle="--", linewidth=1)
    for pos, value in zip(x, gain):
        right.text(pos, value + 0.16, f"{value:.2f}×", ha="center")
    right.set_ylim(0, 8.4)
    right.set_ylabel("CPU efficiency ratio (split / unsplit)")

    for ax in (left, right):
        ax.set_xticks(x, labels)
        ax.set_xlabel("Moderator outer diameter")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    fig.suptitle("Gold flight probability · 50,000 histories per setting")
    save(fig, "gold_02_splitting")


def plot_estimators():
    """Figure 3. Three scoring rules evaluated on the same histories."""
    labels = ["Analog capture", "Track length", "Flight probability"]
    means = [100.0, 78.8415167, 84.225825]
    errors = [15.4856319, 10.8057415, 10.5946587]
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    ax.errorbar(means, y, xerr=errors, fmt="o", color=BLUE, capsize=4)
    for pos, mean, se in zip(y, means, errors):
        ax.text(120, pos, f"{100 * se / mean:.2f}% RSE", va="center")
    ax.set_yticks(y, labels)
    ax.set_ylim(2.6, -0.6)
    ax.set_xlim(55, 144)
    ax.set_xlabel("Gold captures per million source neutrons (±1 SE)")
    ax.set_title("30 cm moderator · same 50,000 histories · ×10 splitting",
                 loc="left")
    ax.grid(axis="x", alpha=0.22)
    save(fig, "gold_03_estimators")


def plot_bare_methods():
    """Figure 4. Exploratory methods and narrow-aim seed variability.

    Both panels use the flight-probability estimator. Each panel has
    its own labelled horizontal scale to keep the error bars readable.
    """
    # Label, estimate, SE. N_A and N_B denote fixed stratum sizes.
    methods = [
        ("Isotropic, unsplit\nN = 2,500,000 (pooled)",
         BARE_MEAN, BARE_SE),
        ("Implicit capture\nN = 100,000",
         6.27581624, 2.59942344),
        ("2 cm cylinder split ×10\nN = 50,000",
         13.3264988, 6.27776837),
        ("Frame split ×5, 0.5 cm layer\nN = 50,000",
         12.7790910, 5.048487779),
        ("Frame split ×5, 0.1 cm layer\nN = 50,000",
         4.856336511, 2.717874519),
        ("Stratified directions\nN = 10,000 + 100,000",
         7.53985526, 2.92976947),
        ("Stratified energies, 17/62/21%\nN = 800,000",
         12.84235085, 3.657874071),
    ]

    # Narrow directional importance sampling alone: bare gold,
    # beta = 0.8, aiming radius = 0.05 cm, splitting factor = 1.
    seeds = [44, 45, 46, 47, 48]
    means = [0.189658319, 0.771097585, 0.192320989,
             0.969743121, 0.445406929]
    errors = [0.00654162581, 0.542120146, 0.00386427611,
              0.526368590, 0.250793950]

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8.2, 8.4), layout="constrained",
        gridspec_kw={"height_ratios": [1.65, 1]},
    )

    for pos, (label, mean, se) in enumerate(methods):
        top.errorbar(mean, pos, xerr=se, fmt="o", color=BLUE, capsize=3)
    top.set_yticks(range(len(methods)), [row[0] for row in methods],
                   fontsize=8)
    top.invert_yaxis()
    top.set_xlim(left=0)
    top.set_title("A. Bare-gold transport and source-sampling methods",
                  loc="left")

    for pos, (mean, se) in enumerate(zip(means, errors)):
        rse = 100 * se / mean
        color = ORANGE if rse < 15 else GREEN
        bottom.errorbar(mean, pos, xerr=se, fmt="o", color=color, capsize=3)
        bottom.text(1.58, pos, f"{rse:.1f}%", va="center", fontsize=9)
    bottom.set_yticks(range(len(seeds)), [f"Seed {s}" for s in seeds])
    bottom.set_ylim(len(seeds) - 0.4, -0.6)
    bottom.set_xlim(0, 1.87)
    bottom.set_title(
        "B. Narrow directional importance sampling · 10,000 histories per seed",
        loc="left", fontsize=10,
    )
    bottom.legend(
        handles=[Line2D([], [], marker="o", linestyle="none", color=ORANGE,
                        label="Reported RSE below 15%")],
        loc="lower right", bbox_to_anchor=(1, 1), frameon=False, fontsize=8,
    )

    for ax in (top, bottom):
        ax.set_xlabel("Gold captures per million source neutrons (±1 SE)")
        ax.grid(axis="x", alpha=0.22)

    save(fig, "gold_04_bare_methods")


if __name__ == "__main__":
    plot_gold_yield()
    plot_splitting()
    plot_estimators()
    plot_bare_methods()