"""Demo: how deposition-dependent porosity and roughness change a 1064 nm HfO2/SiO2 mirror.

Growth parameters here are ILLUSTRATIVE placeholders; in the paper they come
from KMC calibration (module M1). Optical constants are measured film data.
"""
import time
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import materials as mt
import optics as op
import growth as gr

H, L, SUB = mt.get("HfO2"), mt.get("SiO2"), mt.get("SiO2")
wl0, N = 1064.0, 15
mats = ["H", "L"] * N + ["H"]


def stack_indices(wl, rho_H, rho_L):
    nH = complex(H.nk(wl)[0]); nL = complex(L.nk(wl)[0]); ns = complex(SUB.nk(wl)[0])
    nHe = complex(op.n_from_eps(op.bruggeman(nH**2, rho_H)))
    nLe = complex(op.n_from_eps(op.bruggeman(nL**2, rho_L)))
    return np.array([1.0, *[nHe if m == "H" else nLe for m in mats], ns])


# design at full density (designer assumes dense layers)
n_design = stack_indices(wl0, 1.0, 1.0)
d = np.array([wl0 / (4 * n_design[i + 1].real) for i in range(len(mats))])

cases = {
    "Dense (ion-assisted)": dict(rho=(1.0, 1.0), nu=4.0, omega=0.03),
    "Porous (plain evaporation)": dict(rho=(0.93, 0.95), nu=0.3, omega=0.4),
}
wls = np.linspace(850, 1300, 451)
A, B, C = gr.abc_from_sigma(0.2, 2000.0, C=3.0)  # superpolished substrate: 0.2 nm rms
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for name, c in cases.items():
    nw = np.array([stack_indices(w, *c["rho"]) for w in wls])
    R = np.array(op.spectrum(nw, d, wls)["R"])
    ax[0].plot(wls, R, label=name)
    n1 = stack_indices(wl0, *c["rho"])
    Lc = len(mats)
    pm = lambda fx, fy, c=c: gr.stack_psd_matrix(
        jnp.sqrt(fx**2 + fy**2), d, jnp.full(Lc, c["nu"]), jnp.full(Lc, 4.0),
        jnp.full(Lc, c["omega"]), gr.psd_abc(jnp.sqrt(fx**2 + fy**2), A, B, C))
    t0 = time.time()
    T = float(op.tis(n1, d, wl0, 0.0, pm, n_theta=160, n_phi=8))
    th = np.linspace(0.5, 80, 160) * np.pi / 180
    ars = np.array(jax.jit(jax.vmap(lambda t: op.brdf(n1, d, wl0, 0.0, t, 0.0, pm)))(jnp.asarray(th))) * np.cos(th)
    ax[1].semilogy(th * 180 / np.pi, ars, label=f"{name}: TIS = {T * 1e6:.1f} ppm")
    R0 = float(op.solve(n1, d, wl0)["R"])
    print(f"{name}: R(1064) = {R0:.6f}  TIS = {T * 1e6:.2f} ppm  ({time.time() - t0:.1f} s)")
ax[0].axvline(wl0, color="0.6", lw=0.8, ls="--")
ax[0].set(xlabel="Wavelength (nm)", ylabel="Specular reflectance", title="Porosity shifts the stop band")
ax[0].legend(fontsize=8)
ax[1].set(xlabel="Scatter angle (deg)", ylabel="ARS (1/sr)", title="Diffuse scatter at 1064 nm, normal incidence")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("demo_mirror.png", dpi=150)
print("saved demo_mirror.png")
