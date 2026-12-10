from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

n_samples = 50_000
seed = 42

results_dir = (
    Path(r"D:\m2\MonteCarloPro\results") / "source_directions"
)
results_dir.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(seed)

# Isotropic emission within the 2D plane.
angles = rng.uniform(0.0, 2.0 * np.pi, size=n_samples)
direction_x = np.cos(angles)
direction_y = np.sin(angles)

# Check that the sampled directions have unit length.
lengths = np.hypot(direction_x, direction_y)
maximum_length_error = np.max(np.abs(lengths - 1.0))

summary = (
    "Source direction sampling\n"
    "Assumption: motion confined to the 2D plane\n"
    f"Number of samples: {n_samples}\n"
    f"Random seed: {seed}\n"
    f"Mean x component: {direction_x.mean():.6f}\n"
    f"Mean y component: {direction_y.mean():.6f}\n"
    f"Maximum unit-length error: {maximum_length_error:.3e}\n"
)

print(summary)
(results_dir / "summary.txt").write_text(summary, encoding="utf-8")

np.savetxt(
    results_dir / "directions.csv",
    np.column_stack((angles, direction_x, direction_y)),
    delimiter=",",
    header="angle_rad,direction_x,direction_y",
    comments="",
)

fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(
    angles,
    bins=np.linspace(0.0, 2.0 * np.pi, 37),
    density=True,
    alpha=0.6,
    label="Sampled angles",
)
ax.axhline(
    1.0 / (2.0 * np.pi),
    color="black",
    linestyle="--",
    label="Theoretical uniform density",
)

ax.set_xlabel("Emission angle (rad)")
ax.set_ylabel("Probability density (1/rad)")
ax.set_title("Isotropic source emission in 2D")
ax.set_xlim(0.0, 2.0 * np.pi)
ax.legend()

fig.tight_layout()
fig.savefig(results_dir / "angle_distribution.png", dpi=300)

print(f"Results saved in {results_dir}")
plt.show()