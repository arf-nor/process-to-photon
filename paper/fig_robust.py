"""Fig. 8: seed statistics, angle-model robustness and moisture sensitivity of co-design."""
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
C = {"fixed": "#9ca3af", "co": "#2563eb", "mf": "#7c3aed"}
S = json.load(open(ROOT + "/gen/study.json"))
tasks = [t for t in S if all(m in S[t] for m in ("A", "B"))]
short = {"Broadband AR": "AR", "Long-pass dichroic": "Dichroic", "Laser mirror 1000-1100 nm": "Mirror"}
rng = np.random.default_rng(0)
summ = {}

fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.1), gridspec_kw=dict(wspace=0.3))
# (a) dry errors across seeds, models A and B
ax = axs[0]
xt, xl = [], []
for i, t in enumerate(tasks):
    for j, mdl in enumerate(("A", "B")):
        rows = S[t][mdl]
        x0 = i * 3 + j * 1.25
        for k, (key, lab) in enumerate((("fixed", "best fixed recipe"), ("co", "co-design"), ("mf", "MeanFlow + guidance"))):
            if key not in rows[0]:
                continue
            v = np.array([r[key]["0.0"] for r in rows])
            x = x0 + (k - 1) * 0.32
            ax.scatter(x + rng.uniform(-0.06, 0.06, len(v)), v, s=14, color=C[key], alpha=0.85,
                       label=lab if (i == 0 and j == 0) else None, zorder=3)
            ax.plot([x - 0.12, x + 0.12], [np.median(v)] * 2, color=INK, lw=1.4, zorder=4)
            summ.setdefault(t, {}).setdefault(mdl, {})[key] = [float(np.mean(v)), float(np.std(v, ddof=1)),
                                                                 float(np.median(v))]
        xt.append(x0); xl.append(f"{short[t]}\n{'KMC twin' if mdl == 'A' else 'measured trend'}")
ax.set_yscale("log")
ax.set_xticks(xt, xl, fontsize=7.2)
ax.set_ylabel("In-band RMS reflectance error (dry)")
ax.set_title("Five seeds per method; bar = median")
ax.legend(fontsize=7.5, loc="upper left")
ax.text(-0.1, 1.05, "a", transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK)

# (b) ratio fixed / co-design per seed
ax = axs[1]
for i, t in enumerate(tasks):
    for j, mdl in enumerate(("A", "B")):
        rows = S[t][mdl]
        r = np.array([x["fixed"]["0.0"] / x["co"]["0.0"] for x in rows])
        x = i * 3 + j * 1.25
        ax.scatter(x + rng.uniform(-0.08, 0.08, len(r)), r, s=16, color=C["co"] if mdl == "A" else "#ea580c", zorder=3)
        g = float(np.exp(np.mean(np.log(r))))
        ax.plot([x - 0.18, x + 0.18], [g, g], color=INK, lw=1.4)
        summ[t][mdl]["ratio_geo"] = g
        summ[t][mdl]["ratio_min_max"] = [float(r.min()), float(r.max())]
ax.axhline(1, color=MUTED, lw=0.8, ls="--")
ax.set_yscale("log"); ax.set_xticks(xt, xl, fontsize=7.2)
ax.set_ylabel("Error ratio, best fixed recipe / co-design")
ax.set_title("Gain of co-design (bar = geometric mean)")
ax.text(-0.1, 1.05, "b", transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK)

# (c) moisture: dry-optimised vs humidity-robust, worst case over water filling 0/0.5/1 (model A)
ax = axs[2]
W = ("0.0", "0.5", "1.0")
for i, t in enumerate(tasks):
    rows = [r for r in S[t]["A"] if "co_rob" in r]
    vals = {}
    for k, (key, lab, col, mk) in enumerate((("fixed", "fixed recipe, dry-optimised", C["fixed"], "o"),
                                              ("fixed_rob", "fixed recipe, humidity-robust", C["fixed"], "s"),
                                              ("co", "co-design, dry-optimised", C["co"], "o"),
                                              ("co_rob", "co-design, humidity-robust", C["co"], "s"))):
        dry = np.array([r[key]["0.0"] for r in rows]); wet = np.array([max(r[key][w] for w in W) for r in rows])
        x = i * 3 + (k - 1.5) * 0.45
        for a, b in zip(dry, wet):
            ax.plot([x, x], [a, b], color=col, lw=1.2, alpha=0.7)
        ax.scatter([x] * len(dry), dry, s=16, color=col, marker=mk, facecolor="white" if "rob" not in key else col,
                   label=lab if i == 0 else None, zorder=3)
        ax.scatter([x] * len(wet), wet, s=22, color=col, marker="v", zorder=3)
        vals[key] = dict(dry=float(np.mean(dry)), worst=float(np.mean(wet)))
    summ[t]["moisture_A"] = vals
ax.set_yscale("log"); ax.set_xticks([0, 3, 6][:len(tasks)], [short[t] for t in tasks])
ax.set_ylabel("RMS error: dry (marker) → worst water filling (▼)")
ax.set_title("Water in the voids (KMC twin)")
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
ax.text(-0.1, 1.05, "c", transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK)
fig.savefig("fig8_robustness.png", dpi=220, bbox_inches="tight")
json.dump(summ, open("robust_numbers.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
