import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analysis as an

L, H = 96, 500
fig = plt.figure(figsize=(12, 7.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1])
titles = {"T300": "300 K, no ions", "T400": "400 K, no ions",
          "ion2": "300 K, ions 300 eV, ratio 2", "dep60": "300 K, 60° oblique"}
zmax = 0
slices = {}
for k in titles:
    s = np.fromfile(f"runs/sl_{k}_slice.bin", dtype=np.uint8).reshape(H, L)
    slices[k] = s
    zmax = max(zmax, np.nonzero(s.any(axis=1))[0].max() + 5)
for i, (k, t) in enumerate(titles.items()):
    ax = fig.add_subplot(gs[0, i])
    ax.imshow(slices[k][:zmax], origin="lower", cmap="Greys", interpolation="nearest", aspect="auto")
    ax.set_title(t, fontsize=9)
    ax.set_xlabel("x (a)", fontsize=8)
    if i == 0:
        ax.set_ylabel("z (a)", fontsize=8)
    ax.tick_params(labelsize=7)

ps = {}
for f in glob.glob("process_study_*.json"):
    ps.update(json.load(open(f)))
order = ["dep60deg", "dep30deg", "T300", "ion300eV_r0.3", "ion100eV_r1.0", "T350", "T400",
         "ion300eV_r1.0", "ion500eV_r1.0", "ion300eV_r2.0"]
labels = ["60° oblique", "30° oblique", "300 K", "ions 300 eV ×0.3", "ions 100 eV ×1", "350 K", "400 K",
          "ions 300 eV ×1", "ions 500 eV ×1", "ions 300 eV ×2"]
ax = fig.add_subplot(gs[1, :2])
ax.barh(range(len(order)), [ps[k]["rho"] for k in order], color="#4c72b0")
ax.set_yticks(range(len(order)), labels, fontsize=8)
ax.set_xlabel("Packing density ρ", fontsize=9)
ax.set_xlim(0, 1)
ax.set_title("Process sets film density (KMC, 60 ML)", fontsize=10)
for i, k in enumerate(order):
    ax.text(ps[k]["rho"] + 0.01, i, f"{ps[k]['rho']:.2f}", va="center", fontsize=7)

ax = fig.add_subplot(gs[1, 2:])
rows = np.loadtxt("runs/T300_ml*.bin", ndmin=1) if False else None
hs = an.heightmaps("runs/T300", L)
fit = ps["T300"]
files = sorted(glob.glob("runs/T300_ml*.bin"))
mls = [float(f.split("_ml")[1][:-4]) for f in files]
cmap = plt.get_cmap("viridis")
sel = [i for i, m in enumerate(mls) if m >= 10][::2]
# mean height per snapshot from the stored run summary is not saved per file; recompute
for j, i in enumerate(sel):
    h = hs[i]
    f, p = an.radial_psd(h)
    d = h.mean()
    c = cmap(j / max(1, len(sel) - 1))
    ax.loglog(f, p, ".", ms=3, color=c)
    ff = np.logspace(np.log10(f.min()), np.log10(0.5 * f.max()), 100)
    ax.loglog(ff, an.stearns_single_layer(ff, d, fit["nu"], fit["n"], fit["omega"]), "-", color=c, lw=1,
              label=f"{mls[i]:.0f} ML")
ax.set_xlabel("Spatial frequency f (1/a)", fontsize=9)
ax.set_ylabel("PSD (a⁴)", fontsize=9)
ax.set_title(f"300 K: KMC PSD (dots) vs fitted linear growth model\n"
             f"ν = {fit['nu']:.2f}, n = {fit['n']:.2f}, Ω = {fit['omega']:.0f} a³", fontsize=9)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig("kmc_results.png", dpi=150)
print("saved")
