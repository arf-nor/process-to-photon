import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "Inter", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
                     "legend.frameon": False})
INK, MUTED = "#1f2430", "#6b7280"
D = ROOT + "/kmc/pruns/"
L, H = 96, 700
runs = [("eb50", "e-beam, 50 °C", "#2563eb"), ("eb250", "e-beam, 250 °C", "#ea580c"),
        ("iad", "IAD, 60 eV/atom", "#16a34a"), ("obl30", "30° vapour, rotating", "#7c3aed"),
        ("obl60", "60° vapour, fixed", "#be185d")]
fig = plt.figure(figsize=(13.5, 7.2))
gs = fig.add_gridspec(2, 5, height_ratios=[1.25, 1], hspace=0.42, wspace=0.28)
for i, (k, t, c) in enumerate(runs):
    s = np.fromfile(D + f"{k}_slice.bin", dtype=np.uint8).reshape(H, L)
    top = np.nonzero(s.any(axis=1))[0].max()
    ax = fig.add_subplot(gs[0, i])
    ax.imshow(s[max(0, top - 140): top + 4], origin="lower", cmap="Greys", interpolation="nearest", aspect="auto",
              extent=[0, L * 0.357, max(0, top - 140) * 0.357, (top + 4) * 0.357])
    ax.set_title(t, color=c)
    ax.set_xlabel("x (nm)")
    if i == 0:
        ax.set_ylabel("height (nm)")
    ax.text(-0.12, 1.06, "abcde"[i], transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK)

ax = fig.add_subplot(gs[1, :2])
for k, t, c in runs:
    r = np.loadtxt(D + f"{k}.txt")
    ok = r[:, 5] > 0
    ax.plot(r[ok, 0], r[ok, 5], "-o", ms=3, color=c, label=t)
ax.axvspan(60, 120, color="#f3f4f6", lw=0)
ax.text(90, 0.515, "steady-state window (used for ρ)", ha="center", fontsize=7.5, color=MUTED)
ax.set(xlabel="Deposited thickness (monolayers)", ylabel="Packing density of the slab below the surface", ylim=(0.5, 1.02))
ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
ax.set_title("Density converges after ~50 ML")
ax.text(-0.08, 1.05, "f", transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK)

ax = fig.add_subplot(gs[1, 2:4])
ax.add_patch(plt.Rectangle((-0.3, 0.88), 0.6, 0.07, color="#bfdbfe", lw=0))
ax.add_patch(plt.Rectangle((0.7, 0.98), 0.6, 0.01, color="#fed7aa", lw=0))
ax.scatter([0, 1], [0.918, 0.983], s=60, color=["#2563eb", "#ea580c"], zorder=3, edgecolor="white")
ax.set_xticks([0, 1], ["e-beam SiO₂, 50 °C", "e-beam SiO₂, 250 °C"])
ax.set(ylim=(0.85, 1.0), xlim=(-0.6, 1.6), ylabel="Packing density")
ax.set_title("Calibration: literature (bands) vs KMC")
ax.text(-0.14, 1.05, "g", transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK)

ax = fig.add_subplot(gs[1, 4])
ep = np.array([0, 10, 30, 60, 100]); rho = np.array([0.918, 0.922, 0.965, 0.986, 1.000])
ax.axvspan(10, 100, color="#dcfce7", lw=0)
ax.axhline(0.98, color=MUTED, lw=0.7, ls=":")
ax.plot(ep, rho, "-o", color="#16a34a", ms=5)
ax.set(xlabel="Ion energy per deposited atom (eV)", ylabel="ρ (SiO₂, 50 °C)", ylim=(0.9, 1.005))
ax.set_title("Ion model, not tuned")
ax.text(55, 0.905, "band: critical range\nreported for SiO₂", ha="center", fontsize=7.2, color="#166534")
ax.text(-0.25, 1.05, "h", transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK)
fig.savefig(ROOT + "/paper/fig2_kmc.png", dpi=220, bbox_inches="tight")
print("ok")
