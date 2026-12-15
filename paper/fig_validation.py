"""Fig. 3: comparison of the KMC + Bruggeman chain with published oblique-angle-deposition data."""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "Inter", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
                     "legend.frameon": False})
INK, MUTED = "#1f2430", "#6b7280"
C_COL, C_GAS, C_EXP, C_HV = "#2563eb", "#ea580c", "#111827", "#16a34a"
V = ROOT + "/validation/"


def rho_from_n(n, nm):
    """Bruggeman packing density from film index n and dense index nm (voids = vacuum)."""
    e, em = n * n, nm * nm
    a, b = (em - e) / (em + 2 * e), (1 - e) / (1 + 2 * e)
    return -b / (a - b)


def agg(runs, mat, key="angle"):
    r = {}
    for x in runs:
        if x["mat"] == mat:
            r.setdefault(x[key], []).append(x["rho"])
    a = np.array(sorted(r)); m = np.array([np.mean(r[k]) for k in a]); s = np.array([np.std(r[k]) for k in a])
    return a, m, s


col = json.load(open(V + "oad_kmc.json"))           # collimated vapour (fscat = 0)
kn = json.load(open(V + "knudsen.json"))
gas = kn["runs"]; fS = kn["fscat"]["SiO2 low vacuum (Materials 2025)"]; fH = kn["fscat"]["HfO2 (Tokas et al.)"]

# experiments
A_exp = np.array([0, 25, 45, 55, 65, 75, 85]); p_exp = np.array([0, 4.2, 6.4, 10.6, 19.0, 27.4, 33.7]) / 100
rel_exp = 1 - p_exp                                 # porosity relative to the normal-incidence film
hv = [rho_from_n(1.08, 1.455), rho_from_n(1.05, 1.455)]   # high-vacuum SiO2 at 85 deg (n = 1.05-1.08)
hf80 = rho_from_n(1.37, 1.93)                       # HfO2 at 80 deg relative to its 0-deg film

fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0), gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.32))

# (a) SiO2 relative density vs angle
ax = axs[0]
a, m, s = agg(col, "SiO2"); ax.errorbar(a, m / m[0], s / m[0], fmt="-o", ms=4, color=C_COL, capsize=2,
                                         label="KMC, collimated vapour (high vacuum)")
a2, m2, s2 = agg(gas, "SiO2"); ax.errorbar(a2, m2 / m2[0], s2 / m2[0], fmt="--^", ms=4, color=C_GAS, capsize=2,
                                            label=f"KMC, gas-scattered fraction {fS:.2f} (predicted)")
ax.plot(A_exp, rel_exp, "s", ms=6, mfc="white", mec=C_EXP, mew=1.4, label="Experiment, 1.5×10⁻² Pa, 0.8 m throw")
ax.set(xlabel="Vapour incidence angle (deg)", ylabel="Packing density relative to normal incidence", ylim=(0, 1.08))
ax.set_title("SiO₂: angular trend, low-vacuum chamber")
ax.legend(fontsize=7.5, loc="lower left")
ax.text(-0.1, 1.05, "a", transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK)

# (b) absolute density at the most oblique angle: high-vacuum SiO2 and HfO2
ax = axs[1]
rows = [("SiO₂, 85°\nhigh vacuum", hv, m[-1], s[-1], None, None),
        ("HfO₂, 80°\n10⁻² Pa, 0.45 m", (hf80, hf80), None, None, None, None)]
aH, mH, sH = agg(col, "HfO2"); aH2, mH2, sH2 = agg(gas, "HfO2")
ax.fill_between([-0.3, 0.3], hv[0], hv[1], color=C_HV, alpha=0.25, lw=0)
ax.plot([-0.3, 0.3], [np.mean(hv)] * 2, color=C_HV, lw=1)
ax.errorbar([0], [m[-1]], [s[-1]], fmt="o", color=C_COL, ms=6, capsize=3)
ax.plot([1 - 0.3, 1 + 0.3], [hf80] * 2, color=C_EXP, lw=2)
ax.errorbar([1 - 0.08], [mH[-1] / mH[0]], [sH[-1] / mH[0]], fmt="o", color=C_COL, ms=6, capsize=3)
ax.errorbar([1 + 0.08], [mH2[-1] / mH2[0]], [sH2[-1] / mH2[0]], fmt="^", color=C_GAS, ms=6, capsize=3)
ax.set_xticks([0, 1], ["SiO₂, 85°\nhigh vacuum\n(absolute)", f"HfO₂, 80°\n10⁻² Pa, f = {fH:.2f}\n(relative to 0°)"])
ax.plot([], [], "o", color=C_COL, label="KMC, collimated"); ax.plot([], [], "^", color=C_GAS, label="KMC, gas-scattered")
ax.legend(fontsize=7.5, loc="upper left")
ax.set(ylabel="Packing density", ylim=(0, 0.7), xlim=(-0.6, 1.6))
ax.set_title("Most oblique angle: measured vs KMC")
ax.text(0.35, np.mean(hv), "measured", color=C_HV, fontsize=7.5, va="center")
ax.text(1.32, hf80, "measured", color=C_EXP, fontsize=7.5, va="center")
ax.text(-0.1, 1.05, "b", transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK)

# (c) gas-scattered fraction vs pressure, and the absolute-density failure
ax = axs[2]
kB, d, T = 1.380649e-23, 3.6e-10, 300.0
p = np.logspace(-5, -1, 200)
lam = kB * T / (np.sqrt(2) * np.pi * d ** 2 * p)
for D, ls in ((0.45, "-"), (0.8, "--")):
    ax.semilogx(p, 1 - np.exp(-D / lam), ls, color=MUTED, label=f"throw {D:.2f} m")
ax.plot([1.5e-2], [fS], "s", mfc="white", mec=C_EXP, mew=1.4, ms=7)
ax.annotate("SiO₂ study\n(2025)", (1.5e-2, fS), (1.2e-3, 0.88), fontsize=7.5, arrowprops=dict(arrowstyle="-", color=MUTED))
ax.plot([1e-2], [fH], "D", color=C_EXP, ms=5)
ax.annotate("HfO₂ study", (1e-2, fH), (1.2e-3, 0.5), fontsize=7.5, arrowprops=dict(arrowstyle="-", color=MUTED))
ax.axvspan(1e-5, 1e-3, color="#f3f4f6", lw=0)
ax.text(1.05e-5, 0.62, "high vacuum:\ncollimated vapour\n(twin domain)", fontsize=7.5, color=MUTED)
ax.set(xlabel="Background pressure (Pa)", ylabel="Gas-scattered fraction of vapour, 1 − exp(−D/λ)", ylim=(0, 1.02))
ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.48))
ax.set_title("Collimation sets the angular sensitivity")
ax.text(-0.1, 1.05, "c", transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK)
fig.savefig("fig3_validation.png", dpi=220, bbox_inches="tight")
out = dict(hv_rho=hv, hf80_rel=hf80, kmc_col_SiO2_85=float(m[-1]), kmc_col_SiO2_rel=(m / m[0]).tolist(),
           kmc_gas_SiO2_rel=(m2 / m2[0]).tolist(), kmc_gas_SiO2_rho0=float(m2[0]), kmc_col_SiO2_rho0=float(m[0]),
           kmc_col_HfO2_80_rel=float(mH[-1] / mH[0]), kmc_gas_HfO2_80_rel=float(mH2[-1] / mH2[0]),
           kmc_gas_HfO2_rho0=float(mH2[0]), fS=fS, fH=fH,
           rms_rel_col=float(np.sqrt(np.mean((m / m[0] - rel_exp) ** 2))),
           rms_rel_gas=float(np.sqrt(np.mean((m2 / m2[0] - rel_exp) ** 2))))
json.dump(out, open("validation_numbers.json", "w"), indent=1)
print(out)
