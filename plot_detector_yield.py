from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


output = Path(__file__).resolve().parent / "results" / "detector_report_figures"
output.mkdir(parents=True, exist_ok=True)

# Configuration, source histories, mean, and standard error.
# Means and standard errors are in counts per million source neutrons.
results = [
    ("Bare", 100_000, 1.589, 0.237),
    ("30 cm", 150_000, 1.551, 0.197),
]

fig, ax = plt.subplots(figsize=(7.1, 4.2), layout="constrained")
color = "#2166ac"

for x, (_, _, mean, se) in enumerate(results):
    ax.errorbar(
        x, mean, yerr=se, fmt="o", color=color,
        capsize=5, markersize=7, zorder=3,
    )
    ax.annotate(
        f"{mean:.3f} ± {se:.3f}", (x, mean),
        xytext=(12, 0), textcoords="offset points",
        va="center", color=color,
    )

ax.set_xticks(
    range(len(results)),
    [f"{name}\n$N={n:,}$" for name, n, _, _ in results],
)
ax.set_xlim(-0.4, 1.6)
ax.set_ylim(0, 3)
ax.yaxis.set_major_locator(MultipleLocator(0.5))
ax.set_ylabel("Expected counts per million source neutrons")
ax.set_title("Detector response\nFront ×10 + next event · mean ± 1 SE")
ax.grid(axis="y", alpha=0.25)

for extension in ("png", "pdf"):
    path = output / f"detector_01_yield.{extension}"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved {path}")

plt.close(fig)