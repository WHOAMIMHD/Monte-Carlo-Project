import numpy as np
import matplotlib.pyplot as plt

# E is the emitted neutron energy in MeV.
def cf252_spectrum(E):
    return 0.6806 * np.sqrt(E) * np.exp(-E / 1.4)


energy = np.linspace(0, 12, 600)  # MeV; 12 is only the plotting limit

plt.plot(energy, cf252_spectrum(energy))
plt.xlabel("Neutron energy (MeV)")
plt.ylabel("Source intensity (s⁻¹ MeV⁻¹)")
plt.title("Cf-252 neutron emission spectrum")
plt.grid(alpha=0.3)
plt.show()