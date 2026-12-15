import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, ROOT + "/gen")
import forward as fw  # noqa: E402
import jax.numpy as jnp  # noqa: E402

plt.rcParams.update({
    "font.family": "Inter", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "semibold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 220, "axes.titlelocation": "left",
})
INK, MUTED = "#1f2430", "#6b7280"
COL = {"HfO2": "#c2541b", "SiO2": "#2a7ab0"}
METH = [
    ("Ideal design (as designed)", dict(color="#9ca3af", ls=(0, (3, 2)), lw=1.1)),
    ("Ideal design, built by e-beam", dict(color="#dc2626", lw=1.4)),
    ("Ideal design, built with full IAD", dict(color="#6b7280", lw=1.2)),
    ("Co-design, multi-start gradient", dict(color="#2563eb", lw=1.4)),
    ("MeanFlow 1-step", dict(color="#7c3aed", lw=2.4)),
]
SHORT = {"Ideal design (as designed)": "ideal design (paper)", "Ideal design, built by e-beam": "ideal design, e-beam",
         "Ideal design, built with full IAD": "ideal design, full IAD", "Co-design, multi-start gradient": "co-design, gradient",
         "MeanFlow 1-step": "co-design, MeanFlow (ours)", "Flow matching 20-step": "co-design, flow matching 20-step"}

E = json.load(open("evaluate.json"))
res, w = E["results"], np.array(E["wls"])
tasks = list(res)


def letter(ax, s, x=-0.1, y=1.05):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK, va="bottom")


def stack_barcode(ax, u, title):
    d, ep, th = (np.array(a) for a in fw.decode(jnp.asarray(u)))
    rho = np.array(fw.density(jnp.asarray(ep), jnp.asarray(th)))
    x = 0.0
    ymax = 1.0
    ax.add_patch(Rectangle((-60, 0), 60, ymax, color="#f3f4f6", lw=0))
    ax.text(-30, 0.5, "air", ha="center", va="center", fontsize=7, color=MUTED, rotation=90)
    for i in range(fw.L):
        if d[i] < 1.0:
            continue
        mat = "HfO2" if fw.MATS[i] == 1 else "SiO2"
        c = COL[mat]
        alpha = 0.15 + 0.85 * (rho[i] - 0.65) / 0.35
        ax.add_patch(Rectangle((x, 0), d[i], ymax, facecolor=c, alpha=float(np.clip(alpha, 0.15, 1)), lw=0.5, edgecolor="white"))
        # columns tilted at the vapour angle: slanted strokes inside the layer
        if th[i] > 3:
            t = np.tan(np.radians(th[i]))
            for yy in np.linspace(0.05, 0.95, 6):
                x0 = x + 0.12 * d[i]; ax.plot([x0, min(x + d[i] * 0.88, x0 + 0.18 / max(t, 1e-3) * 30)], [yy, yy + 0.08],
                                              color="white", lw=0.6, alpha=0.9)
        # ion dose lollipop above the layer
        if ep[i] > 2:
            xm = x + d[i] / 2
            h = 0.05 + 0.5 * ep[i] / fw.EP_MAX
            ax.plot([xm, xm], [ymax, ymax + h], color=INK, lw=0.8)
            ax.scatter([xm], [ymax + h], s=10, color="#f59e0b", edgecolor=INK, lw=0.5, zorder=4)
        x += d[i]
    ax.add_patch(Rectangle((x, 0), 90, ymax, color="#e5e7eb", lw=0))
    ax.text(x + 45, 0.5, "substrate", ha="center", va="center", fontsize=7, color=MUTED, rotation=90)
    ax.set_xlim(-60, x + 90); ax.set_ylim(0, ymax + 0.62)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("depth from surface (nm)")
    ax.set_title(title, fontsize=9)
    return x


# ================================================= Figure G1
fig = plt.figure(figsize=(14.5, 10.2))
gs = fig.add_gridspec(3, 3, height_ratios=[1.2, 0.55, 1.0], hspace=0.95, wspace=0.26)
for k, task in enumerate(tasks):
    r = res[task]
    ax = fig.add_subplot(gs[0, k])
    for a, b, v in __import__("evaluate_tasks").TASKS[task]:
        ax.axvspan(a, b, color="#10b981" if v == 0 else "#f59e0b", alpha=0.10, lw=0)
        ax.plot([a, b], [v, v], color="#10b981" if v == 0 else "#d97706", lw=3, alpha=0.55, solid_capstyle="butt")
    for name, sty in METH:
        if name in r:
            e = r[name]["err"]
            ax.plot(w, r[name]["R"], label=f"{SHORT[name]}  ({e:.3f})", **sty)
    ax.set(xlim=(400, 1100), ylim=(-0.02, 1.04), xlabel="Wavelength (nm)", ylabel="Reflectance" if k == 0 else None)
    ax.set_title(task)
    ax.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, title="RMS error in the target band",
              title_fontsize=6.8, handlelength=1.6, columnspacing=1.0)
    letter(ax, "abc"[k])

    ax = fig.add_subplot(gs[1, k])
    stack_barcode(ax, r["MeanFlow 1-step"]["u"], "Generated stack and recipe (MeanFlow)")
    letter(ax, "def"[k])

    ax = fig.add_subplot(gs[2, k])
    mf_ = r["MeanFlow 1-step"]
    ax.scatter(np.array(mf_["raw_dose"]) + 0.3, mf_["raw_errs"], s=4, color="#c4b5fd", alpha=0.5, lw=0,
               label="1-step samples (1024, %.2f s)" % mf_["seconds_generate"])
    ax.scatter(np.array(mf_["refined_dose"]) + 0.3, mf_["refined_errs"], s=16, color="#7c3aed", lw=0, label="after 60 guided steps (32)")
    pts = np.array(sorted(zip(np.array(mf_["refined_dose"]) + 0.3, mf_["refined_errs"])))
    front, best = [], np.inf
    for p in pts:
        if p[1] < best:
            front.append(p); best = p[1]
    front = np.array(front)
    ax.step(front[:, 0], front[:, 1], where="post", color="#4c1d95", lw=1.2, label="Pareto front")
    for name, mk in (("Ideal design, built by e-beam", "X"), ("Ideal design, built with full IAD", "s"), ("Co-design, multi-start gradient", "D")):
        ax.scatter([r[name]["dose"] + 0.3], [r[name]["err"]], marker=mk, s=46, color=METH[[m[0] for m in METH].index(name)][1]["color"],
                   edgecolor="white", lw=0.8, zorder=5, label=SHORT[name])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set(xlabel="Ion energy budget  Σ Eₚ·d / 1000  (log, +0.3)", ylabel="RMS spectral error" if k == 0 else None)
    ax.set_title("Accuracy vs ion budget")
    ax.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, columnspacing=1.0)
    letter(ax, "ghi"[k])
fig.suptitle("Generative co-design: one network call proposes the layer stack and the deposition recipe of every layer",
             x=0.06, ha="left", fontsize=12, fontweight="bold", color=INK, y=0.965)
fig.text(0.06, 0.035, "Stack diagrams d–f: colour = material (HfO₂ orange, SiO₂ blue), shade = packing density from the twin "
         "(lighter = more porous), pin height = ion dose of that layer, white strokes = layer grown with oblique vapour.",
         fontsize=8, color=MUTED, ha="left")
fig.savefig("fig_codesign.png", bbox_inches="tight")
print("codesign saved")

# ================================================= Figure G2
fig = plt.figure(figsize=(14, 4.4))
gs = fig.add_gridspec(1, 3, wspace=0.32)
ax = fig.add_subplot(gs[0, 0])
mk = ["o", "s", "^"]
for k, task in enumerate(tasks):
    r = res[task]
    for name, col in (("Co-design, multi-start gradient", "#2563eb"), ("Flow matching 20-step", "#0f766e"), ("MeanFlow 1-step", "#7c3aed")):
        ax.scatter(r[name]["seconds"], r[name]["err"], marker=mk[k], s=58, color=col, edgecolor="white", lw=0.8, zorder=3)
    ax.plot([r[n]["seconds"] for n in ("MeanFlow 1-step", "Co-design, multi-start gradient")],
            [r[n]["err"] for n in ("MeanFlow 1-step", "Co-design, multi-start gradient")], color=MUTED, lw=0.6, ls=":")
ax.set_xscale("log"); ax.set_yscale("log")
for name, col in (("co-design, gradient (64 starts × 300 steps)", "#2563eb"), ("flow matching 20-step + guidance", "#0f766e"),
                  ("MeanFlow 1-step + guidance (ours)", "#7c3aed")):
    ax.scatter([], [], color=col, s=40, label=name)
for k, task in enumerate(tasks):
    ax.scatter([], [], marker=mk[k], color="white", edgecolor=INK, s=40, label=task)
ax.legend(fontsize=6.8, loc="center right")
ax.set(xlabel="Wall-clock time on 2 CPU cores (s)", ylabel="RMS spectral error")
ax.set_title("Speed vs accuracy (after refinement)")
ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g")); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xticks([2, 3, 5, 10, 20])
letter(ax, "a")

ax = fig.add_subplot(gs[0, 1])
pos = 0; ticks = []
for k, task in enumerate(tasks):
    r = res[task]
    rnd = np.array(r["random_errs"]); gen = np.array(r["MeanFlow 1-step"]["raw_errs"])
    for j, (vals, col) in enumerate(((rnd, "#d1d5db"), (gen, "#a78bfa"))):
        v = ax.violinplot(np.log10(vals), positions=[pos + j * 0.8], widths=0.7, showextrema=False)
        for b in v["bodies"]:
            b.set_facecolor(col); b.set_alpha(0.9); b.set_edgecolor("none")
        ax.scatter([pos + j * 0.8], [np.log10(np.median(vals))], color=INK, s=10, zorder=3)
    ticks.append(pos + 0.4); pos += 2.2
ax.set_xticks(ticks, [t.replace(" 1000-1100 nm", "") for t in tasks], fontsize=8)
ax.set_ylabel("log₁₀ RMS spectral error")
ax.scatter([], [], color="#d1d5db", marker="s", s=40, label="random designs (prior)")
ax.scatter([], [], color="#a78bfa", marker="s", s=40, label="MeanFlow one-step samples")
ax.legend(fontsize=7, loc="upper right")
ax.set_title("One-step samples vs random designs")
letter(ax, "b")

ax = fig.add_subplot(gs[0, 2])
pos = 0; ticks = []
for k, task in enumerate(tasks):
    rd = res[task]["robust_dist"]
    for j, (key, col) in enumerate((("nominal", "#fca5a5"), ("robust", "#86efac"))):
        vals = np.array(rd[key])
        v = ax.violinplot(vals, positions=[pos + j * 0.8], widths=0.7, showextrema=False)
        for b in v["bodies"]:
            b.set_facecolor(col); b.set_alpha(0.95); b.set_edgecolor("none")
        q = np.quantile(vals, 0.9)
        ax.plot([pos + j * 0.8 - 0.3, pos + j * 0.8 + 0.3], [q, q], color=INK, lw=1.2)
    ticks.append(pos + 0.4); pos += 2.2
ax.set_xticks(ticks, [t.replace(" 1000-1100 nm", "") for t in tasks], fontsize=8)
ax.set_ylabel("RMS error under twin uncertainty")
ax.scatter([], [], color="#fca5a5", marker="s", s=40, label="nominal guidance")
ax.scatter([], [], color="#86efac", marker="s", s=40, label="conformal-robust guidance")
ax.plot([], [], color=INK, lw=1.2, label="90th percentile")
ax.legend(fontsize=7, loc="upper left")
ax.set_title("Robust guidance narrows the risk tail")
letter(ax, "c")
fig.savefig("fig_speed_robust.png", bbox_inches="tight")
print("speed/robust saved")
