import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
from math import gamma

shape = 1.5
scale_mev = 1.4
n_samples = 50_000

# A fixed seed makes this check reproducible.
rng = np.random.default_rng(seed=42)
energies = rng.gamma(shape=shape, scale=scale_mev, size=n_samples)

print(f"Sample mean:      {energies.mean():.3f} MeV")
print(f"Theoretical mean: {shape * scale_mev:.3f} MeV")

results_dir = Path(r"D:\m2\MonteCarloPro\results")
results_dir.mkdir(parents=True, exist_ok=True)

# Save every sampled energy.
np.savetxt(
    results_dir / "cf252_sampled_energies.csv",
    energies,
    delimiter=",",
    header="energy_MeV",
    comments="",
)

# Save a readable summary of the sampling check.
summary = (
    "Cf-252 source energy sampling\n"
    f"Number of samples: {n_samples}\n"
    "Random seed: 42\n"
    f"Sample mean: {energies.mean():.6f} MeV\n"
    f"Theoretical mean: {shape * scale_mev:.6f} MeV\n"
)

(results_dir / "cf252_sampling_summary.txt").write_text(
    summary, encoding="utf-8"
)

# Bin the full sample, then zoom the display to the first 12 MeV.
plt.hist(energies, bins=120, density=True, alpha=0.5, label="Sampled energies")

# A density histogram should be compared with a curve of total area 1.
energy = np.linspace(0, 12, 600)
normalization = gamma(shape) * scale_mev**shape
density = energy ** (shape - 1) * np.exp(-energy / scale_mev) / normalization

plt.plot(energy, density, color="black", label="Theoretical probability density")
plt.xlim(0, 12)
plt.xlabel("Initial neutron energy (MeV)")
plt.ylabel("Probability density (1/MeV)")
plt.title("Checking the Cf-252 source energy sampler")
plt.legend()
plt.tight_layout()

plt.savefig(results_dir / "cf252_sampling_check.png", dpi=300)
print(f"Results saved in {results_dir}")

plt.show()