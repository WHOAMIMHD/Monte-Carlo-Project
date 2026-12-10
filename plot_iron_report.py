import csv
from pathlib import Path

import matplotlib.pyplot as plt


OUTPUT = Path(__file__).resolve().parent / "results" / "iron_report_figures"
DEPTH = [1, 3, 5, 7, 9]
PRODUCTS = ["Fe55", "Fe59", "Mn56"]
LABELS = {
    "Fe55": r"$^{55}\mathrm{Fe}$",
    "Fe59": r"$^{59}\mathrm{Fe}$",
    "Mn56": r"$^{56}\mathrm{Mn}$",
}
COLORS = {"Bare": "#2166ac", "30 cm": "#b45318"}

# Split runs. Each pair is (yield per source neutron, SE per source neutron).
# All depth lists follow the bin order 0–2, 2–4, 4–6, 6–8, and 8–10 cm.
PROFILES = {
    "Bare": {
        "Fe55": [
            (4.531532e-5, 1.281312e-6), (2.620967e-5, 7.851958e-7),
            (1.586248e-5, 5.137247e-7), (8.859193e-6, 3.095839e-7),
            (4.252864e-6, 1.779902e-7),
        ],
        "Fe59": [
            (2.044906e-6, 1.383572e-7), (1.364280e-6, 8.604256e-8),
            (9.633578e-7, 9.354423e-8), (5.874846e-7, 6.524326e-8),
            (2.140639e-7, 2.706269e-8),
        ],
        "Mn56": [
            (1.017420e-5, 8.829519e-7), (6.671595e-6, 6.049461e-7),
            (4.467030e-6, 4.559279e-7), (2.891864e-6, 3.495572e-7),
            (1.724047e-6, 2.068160e-7),
        ],
    },
    "30 cm": {
        "Fe55": [
            (4.608174e-5, 1.466848e-6), (2.653324e-5, 7.939448e-7),
            (1.568015e-5, 5.144453e-7), (9.042469e-6, 3.212510e-7),
            (4.084096e-6, 1.599122e-7),
        ],
        "Fe59": [
            (2.353876e-6, 2.025717e-7), (1.390626e-6, 9.878007e-8),
            (8.515017e-7, 7.205478e-8), (5.677067e-7, 6.543613e-8),
            (3.671386e-7, 6.590671e-8),
        ],
        "Mn56": [
            (1.031731e-5, 8.493889e-7), (6.871924e-6, 6.437903e-7),
            (4.375571e-6, 4.539783e-7), (2.812102e-6, 3.188393e-7),
            (1.540721e-6, 1.707861e-7),
        ],
    },
}

UNSPLIT_RSE = {
    "Bare": {
        "Fe55": [4.71, 8.74, 7.50, 8.85, 11.84],
        "Fe59": [14.72, 20.93, 22.74, 15.16, 18.10],
        "Mn56": [10.23, 12.66, 15.32, 19.37, 23.61],
    },
    "30 cm": {
        "Fe55": [5.59, 6.96, 12.09, 8.83, 8.84],
        "Fe59": [15.82, 21.16, 27.41, 24.32, 13.44],
        "Mn56": [8.78, 11.09, 15.73, 20.68, 21.73],
    },
}

# Unsplit bin standard errors in nuclei per source neutron.
UNSPLIT_SE = {
    "Bare": {
        "Fe55": [2.012627e-6, 2.332202e-6, 1.137035e-6, 8.640183e-7, 5.591317e-7],
        "Fe59": [3.319566e-7, 3.246426e-7, 2.153748e-7, 6.282134e-8, 2.940916e-8],
        "Mn56": [1.073056e-6, 8.125298e-7, 6.131584e-7, 4.997650e-7, 3.575537e-7],
    },
    "30 cm": {
        "Fe55": [2.626137e-6, 1.732332e-6, 2.081111e-6, 7.797316e-7, 3.292148e-7],
        "Fe59": [3.766995e-7, 3.686382e-7, 3.660228e-7, 1.340248e-7, 1.781979e-8],
        "Mn56": [8.865010e-7, 7.058504e-7, 7.235295e-7, 6.752542e-7, 3.557858e-7],
    },
}

# Total measured CPU seconds by configuration and splitting factor.
CPU = {
    "Bare": {1: 5834.406, 10: 7286.969},
    "30 cm": {1: 8464.828, 10: 10166.656},
}

# Configuration, product, split yield, split SE, unsplit SE.
WHOLE_DOOR = [
    ("Bare", "Fe55", 1.004995e-4, 2.504977e-6, 4.659813e-6),
    ("Bare", "Fe59", 5.174092e-6, 2.486184e-7, 5.740420e-7),
    ("Bare", "Mn56", 2.592874e-5, 2.353363e-6, 2.535197e-6),
    ("30 cm", "Fe55", 1.014217e-4, 2.629862e-6, 5.066200e-6),
    ("30 cm", "Fe59", 5.530849e-6, 2.966915e-7, 7.505072e-7),
    ("30 cm", "Mn56", 2.591763e-5, 2.302935e-6, 2.601803e-6),
]


def efficiency(se, cpu_seconds):
    return 1 / (se**2 * cpu_seconds)


def save_figure(fig, stem):
    for extension in ("png", "pdf"):
        path = OUTPUT / f"{stem}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def format_depth_axis(ax):
    ax.set_xlim(0, 10)
    ax.set_xticks(range(0, 11, 2))
    ax.grid(axis="y", alpha=0.25)


def mark_bin(ax, value, offset):
    ax.annotate(
        "*", (9, value), xytext=offset, textcoords="offset points",
        color=COLORS["30 cm"], fontsize=14, fontweight="bold",
    )


def plot_profiles():
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.2), layout="constrained")
    fig.suptitle("Iron production versus depth\n"
                 "250,000 source histories per configuration · ×10 splitting")
    fig.supylabel("Produced nuclei per million source neutrons per cm")
    fig.supxlabel(
        "Depth into iron (cm)\n"
        "Horizontal bars show bin widths. Vertical bars show ±1 SE. "
        "* RSE above 15%.",
        fontsize=9,
    )

    # Convert bin-integrated yields and SEs to yields per million per cm.
    scale = 1e6 / 2
    for ax, product in zip(axes, PRODUCTS):
        for config, marker in [("Bare", "o"), ("30 cm", "s")]:
            means, errors = zip(*PROFILES[config][product])
            ax.errorbar(
                DEPTH, [scale * value for value in means],
                xerr=1, yerr=[scale * se for se in errors],
                fmt=marker, linestyle="none", color=COLORS[config],
                alpha=0.85, capsize=3, label=config,
            )

        if product == "Fe59":
            mean, se = PROFILES["30 cm"][product][-1]
            mark_bin(ax, scale * (mean + se), (4, 3))

        ax.set_title(LABELS[product])
        ax.set_ylim(bottom=0)
        format_depth_axis(ax)

    axes[0].legend(frameon=False)
    save_figure(fig, "iron_01_depth_profiles")


def plot_splitting_performance():
    fig, axes = plt.subplots(
        2, 3, figsize=(10, 6.2), sharex=True, sharey="row",
        layout="constrained",
    )
    fig.suptitle("Effect of first-iron-entry splitting\n"
                 "250,000 source histories per run · seed 52")
    fig.supxlabel("Depth into iron (cm)")

    for column, product in enumerate(PRODUCTS):
        top, bottom = axes[0, column], axes[1, column]

        for config, color in COLORS.items():
            means, split_se = zip(*PROFILES[config][product])
            split_rse = [100 * se / mean for mean, se in zip(means, split_se)]
            top.plot(
                DEPTH, UNSPLIT_RSE[config][product], "o--",
                color=color, markerfacecolor="white", label=f"{config}, unsplit",
            )
            top.plot(DEPTH, split_rse, "s-", color=color, label=f"{config}, ×10")

            ratios = [
                efficiency(se10, CPU[config][10]) / efficiency(se1, CPU[config][1])
                for se10, se1 in zip(split_se, UNSPLIT_SE[config][product])
            ]
            bottom.plot(DEPTH, ratios, "s-", color=color, label=config)

            if config == "30 cm" and product == "Fe59":
                mark_bin(top, split_rse[-1], (4, 3))
                mark_bin(bottom, ratios[-1], (4, 3))

        top.set_title(LABELS[product])
        top.axhline(15, color="0.35", linestyle=":", label="15% goal")
        top.set_ylim(0, 30)
        bottom.set_yscale("log")
        bottom.axhline(1, color="0.35", linestyle=":")

        for ax in (top, bottom):
            format_depth_axis(ax)

    axes[0, 0].set_ylabel("Estimated RSE (%)")
    axes[1, 0].set_ylabel("CPU efficiency ratio\n(×10 / unsplit)")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    save_figure(fig, "iron_02_splitting_performance")


def save_whole_door_table():
    rows = []
    for config, product, mean, split_se, unsplit_se in WHOLE_DOOR:
        split_efficiency = efficiency(split_se, CPU[config][10])
        unsplit_efficiency = efficiency(unsplit_se, CPU[config][1])
        rows.append((
            config, product, mean * 1e6, split_se * 1e6,
            100 * split_se / mean, split_efficiency, unsplit_efficiency,
            split_efficiency / unsplit_efficiency,
        ))

    csv_path = OUTPUT / "iron_03_whole_door.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Configuration", "Product", "Split yield per million",
            "Split SE per million", "Split RSE (%)", "Split CPU efficiency",
            "Unsplit CPU efficiency", "CPU efficiency ratio (split / unsplit)",
        ])
        for config, product, mean, se, rse, split_eff, unsplit_eff, gain in rows:
            writer.writerow([
                config, product, f"{mean:.6f}", f"{se:.6f}", f"{rse:.4f}",
                f"{split_eff:.6e}", f"{unsplit_eff:.6e}", f"{gain:.4f}",
            ])

    tex_path = OUTPUT / "iron_03_whole_door.tex"
    with tex_path.open("w", encoding="utf-8") as file:
        file.write(
            "% Requires booktabs. Each run used 250,000 source histories.\n"
            "% Yield and SE are in produced nuclei per million source neutrons.\n"
            "\\begin{tabular}{@{}llrrr@{}}\n"
            "\\toprule\n"
            "Configuration & Product & Yield $\\pm$ SE ($\\times10$ split)"
            " & RSE (\\%) & CPU eff. ratio \\\\\n"
            "\\midrule\n"
        )
        for config, product, mean, se, rse, _, _, gain in rows:
            config_tex = r"30\,cm" if config == "30 cm" else config
            file.write(
                f"{config_tex} & {LABELS[product]} & "
                f"${mean:.2f} \\pm {se:.2f}$ & {rse:.2f} & "
                f"${gain:.2f}\\times$ \\\\\n"
            )
        file.write("\\bottomrule\n\\end{tabular}\n")

    print(f"Saved {csv_path}")
    print(f"Saved {tex_path}")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_profiles()
    plot_splitting_performance()
    save_whole_door_table()


if __name__ == "__main__":
    main()