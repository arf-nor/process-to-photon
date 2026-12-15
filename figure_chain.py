import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

res = {}
for f in sorted(glob.glob("chain_results_*.json")):
    res.update(json.load(open(f)))
order = ["e-beam, 50 C", "e-beam, 250 C", "IAD 50 C, 300 eV, 60 eV/atom", "e-beam 50 C, 30 deg oblique"]
order = [o for o in order if o in res]
cols = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]

fig, ax = plt.subplots(1, 3, figsize=(14, 4.3), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
for c, k in zip(cols, order):
    m = res[k]["mirror"]
    ax[0].plot(m["wls"], m["R"], color=c, label=k)
ax[0].axvline(1064, color="0.6", ls="--", lw=0.8)
ax[0].set(xlabel="Wavelength (nm)", ylabel="Reflectance", title="(a) 31-layer HfO2/SiO2 mirror, quarter-wave\nwith each process's own film indices")
ax[0].legend(fontsize=7, loc="lower center")

x = np.arange(len(order))
tis = [res[k]["mirror"]["TIS"] * 1e6 for k in order]
tis0 = [res[k]["mirror"]["TIS_films_only"] * 1e6 for k in order]
loss = [(1 - res[k]["mirror"]["R1064"]) * 1e6 for k in order]
w = 0.27
ax[1].bar(x - w, loss, w, label="1 - R = transmission leak (ppm)", color="0.55")
ax[1].bar(x, tis, w, label="TIS, 0.2 nm substrate (ppm)", color="#4c72b0")
ax[1].bar(x + w, tis0, w, label="TIS from films only (ppm)", color="#55a868")
ax[1].set_xticks(x, ["50 C", "250 C", "IAD", "30° obl."], fontsize=8)
ax[1].set_yscale("log"); ax[1].set(ylabel="ppm at 1064 nm (log)", title="(b) Loss channels at 1064 nm")
ax[1].legend(fontsize=7)

rS = [res[k]["films"]["SiO2"]["rho"] for k in order]
rH = [res[k]["films"]["HfO2"]["rho"] for k in order]
ax[2].bar(x - 0.18, rS, 0.36, label="SiO2", color="#8172b3")
ax[2].bar(x + 0.18, rH, 0.36, label="HfO2", color="#937860")
for i in range(len(order)):
    ax[2].text(x[i] - 0.18, rS[i] + 0.005, f"{rS[i]:.2f}", ha="center", fontsize=7)
    ax[2].text(x[i] + 0.18, rH[i] + 0.005, f"{rH[i]:.2f}", ha="center", fontsize=7)
ax[2].set_xticks(x, ["50 C", "250 C", "IAD", "30° obl."], fontsize=8)
ax[2].set(ylim=(0.6, 1.03), ylabel="Packing density (KMC, steady state)", title="(c) Process -> film density")
ax[2].legend(fontsize=7)
fig.tight_layout()
fig.savefig("chain_results.png", dpi=150)
print("saved")
