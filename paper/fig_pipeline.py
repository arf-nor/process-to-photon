import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "Inter", "font.size": 9})
INK, MUTED = "#1f2430", "#6b7280"
fig, ax = plt.subplots(figsize=(13, 4.6))
ax.set_xlim(0, 13); ax.set_ylim(-0.35, 5.0); ax.axis("off")


def box(x, y, w, h, title, lines, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=10, fontweight="bold", color=INK)
    for i, l in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.68 - 0.3 * i, l, ha="center", va="top", fontsize=8, color=INK)


def arrow(x0, y0, x1, y1, txt=None, style="-|>", ls="-", col=INK, rad=0.0, tx=0, ty=0.12):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=12, lw=1.2, color=col,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))
    if txt:
        ax.text((x0 + x1) / 2 + tx, (y0 + y1) / 2 + ty, txt, ha="center", fontsize=7.5, color=MUTED)


box(0.15, 2.45, 2.2, 1.9, "Process recipe p", ["substrate temperature T", "ion energy Eᵢ, ion/atom ratio", "vapour angle θ", "(per layer)"], "#fff7ed", "#ea580c")
box(2.95, 2.45, 2.35, 1.9, "M1  KMC growth (C)", ["ballistic arrival + transient", "mobility, BKL diffusion,", "sputtering + knock-on", "calibrated on SiO₂ data"], "#eff6ff", "#2563eb")
box(5.9, 2.45, 2.35, 1.9, "M2  Optics (JAX)", ["Bruggeman index ρ → n", "TMM + Névot–Croce", "linear-growth PSDs", "1st-order scatter, TIS"], "#eff6ff", "#2563eb")
box(8.85, 2.45, 1.95, 1.9, "Performance", ["R(λ), T(λ), A(λ)", "TIS (ppm)", "ion budget"], "#f0fdf4", "#16a34a")
box(2.95, 0.15, 2.35, 1.75, "M3  Process twin", ["Gaussian processes on", "130 KMC runs / material", "active learning, conformal", "Sobol sensitivity"], "#f5f3ff", "#7c3aed")
box(5.9, 0.15, 2.35, 1.75, "M4  Generator", ["conditional MeanFlow", "one network call →", "stack + recipe", "(1024 designs in 0.05 s)"], "#f5f3ff", "#7c3aed")
box(8.85, 0.15, 1.95, 1.75, "M5  Guidance", ["gradient through twin", "+ optics; conformal-", "robust objective"], "#f5f3ff", "#7c3aed")
box(11.2, 1.25, 1.65, 2.1, "Target", ["masked spectrum", "R*(λ), m(λ)", "+ ion budget β"], "#f9fafb", "#9ca3af")

arrow(2.35, 3.4, 2.95, 3.4)
arrow(5.3, 3.4, 5.9, 3.4, "ρ, ν, Ω", ty=0.12)
arrow(8.25, 3.4, 8.85, 3.4)
arrow(3.85, 2.45, 3.85, 1.9, "KMC labels", tx=-0.55, ty=0.0)
arrow(4.45, 1.9, 4.45, 2.45, "queries", tx=0.5, ty=0.0, ls="--")
arrow(5.3, 1.0, 5.9, 1.0, "fast,\ndifferentiable", ty=-0.55)
arrow(8.25, 1.0, 8.85, 1.0)
arrow(11.2, 2.3, 10.8, 1.3, None, rad=0.2)
arrow(9.8, 1.9, 9.8, 2.45, "final check", tx=0.55, ty=-0.05)
arrow(7.07, 1.9, 7.07, 2.45, "differentiable chain", tx=0.75, ty=-0.05, ls="--")
ax.text(0.15, 4.95, "Process-to-photon co-design framework", fontsize=12, fontweight="bold", color=INK, va="top")
ax.text(12.85, -0.25, "blue: physics   violet: AI   green: outputs", ha="right", fontsize=7.5, color=MUTED)
fig.savefig(ROOT + "/paper/fig1_pipeline.png", dpi=220, bbox_inches="tight")
print("ok")
