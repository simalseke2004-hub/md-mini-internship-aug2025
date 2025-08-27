import re
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# === STEP 1: Read the LAMMPS output.log ===
with open("output.log", "r") as f:
    text = f.read()

# === STEP 2: Extract strain and potential energy values ===
matches = re.findall(r"Strain = (\d+\.\d+), PE = (-?\d+\.\d+)", text)
strains = np.array([float(m[0]) for m in matches])
energies = np.array([float(m[1]) for m in matches])

# === STEP 3: Define quadratic energy function ===
def energy_func(epsilon, a, b, c):
    return a * epsilon**2 + b * epsilon + c

# === STEP 4: Fit the curve ===
params, _ = curve_fit(energy_func, strains, energies)
a, b, c = params

# === STEP 5: Compute Young's modulus ===
# Volume V0 = Lx * Ly * Lz0, assume 20 x 20 x 40 Å³
V0 = 20 * 20 * 40  # in Å³
youngs_modulus_eVA3 = 2 * a / V0  # in eV/Å³
youngs_modulus_GPa = youngs_modulus_eVA3 * 160.21766208  # convert to GPa

print(f"\nYoung's modulus: {youngs_modulus_GPa:.2f} GPa")

# === STEP 6: Plot the energy-strain curve ===
plt.figure(figsize=(8, 5))
plt.scatter(strains, energies, label="LAMMPS data", color='blue')
strain_fit = np.linspace(min(strains), max(strains), 200)
energy_fit = energy_func(strain_fit, *params)
plt.plot(strain_fit, energy_fit, label="Quadratic Fit", color='red')
plt.xlabel("Strain (ε)")
plt.ylabel("Potential Energy (eV)")
plt.title("Energy vs. Strain for Si Nanowire")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("energy_strain_plot.png")
plt.show()
