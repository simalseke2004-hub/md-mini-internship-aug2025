import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

# === Constants ===
EV_PER_ANGSTROM_TO_NN = 1.60218e-9             # 1 eV/Å = 1.60218 nN
KCAL_MOL_PER_ANGSTROM_TO_NN = 0.06948          # 1 kcal/mol/Å = 0.06948 nN

# === Input files and loads ===
load_values_kcal = [-0.1, -0.2, -0.3, -0.4, -0.5]  # Normal loads
file_names = {
    -0.1: 'friction_force_-0.1.dat',
    -0.2: 'friction_force_-0.2.dat',
    -0.3: 'friction_force_-0.3.dat',
    -0.4: 'friction_force_-0.4.dat',
    -0.5: 'friction_force_-0.5.dat'
}

# === Data containers
loads_nN = []
frictions_nN = []

# === Process each file
for load_kcal in load_values_kcal:
    file = file_names[load_kcal]
    try:
        data = np.loadtxt(file, comments='#')
        fx = data[:, 1]
        fx_avg = np.mean(fx)
        fx_nN = abs(fx_avg * EV_PER_ANGSTROM_TO_NN)

        load_nN = abs(load_kcal * KCAL_MOL_PER_ANGSTROM_TO_NN)

        loads_nN.append(load_nN)
        frictions_nN.append(fx_nN)

        print(f"✔ Load = {load_kcal} kcal/mol/Å → {load_nN:.4f} nN")
        print(f"  Avg Friction = {fx_avg:.2f} eV/Å → {fx_nN:.6f} nN")

    except Exception as e:
        print(f" Could not process {file}: {e}")

# === Fit line: Friction = μ × Load + intercept
if len(loads_nN) >= 2:
    slope, intercept, r_value, _, _ = linregress(loads_nN, frictions_nN)

    # === Plot
    plt.figure(figsize=(7, 5))
    plt.plot(loads_nN, frictions_nN, 'o', label='Data')
    plt.plot(loads_nN, [slope * x + intercept for x in loads_nN], '--', label=f'Fit: μ ≈ {slope:.2e}')
    plt.xlabel('Normal Load (nN)')
    plt.ylabel('Friction Force (nN)')
    plt.title('Friction vs. Load')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # === Print result
    print("\n=== Fit Results ===")
    print(f"Friction coefficient μ = {slope:.6e}")
    print(f"Avg Friction = {friction:.2e} nN")

    print(f"R² = {r_value**2:.3f}")
else:
    print("Not enough valid data points for a linear fit.")
