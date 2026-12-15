"""Fabrication-gap maps over the (ion dose, deposition angle) plane at 50 C:
a 31-layer 1064 nm mirror designed for dense films is evaluated with the films the
process really makes (twin -> EMA indices, growth-model PSDs -> TMM + scatter)."""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import json
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, ROOT + "")
import growth as gr  # noqa: E402
import materials as mt  # noqa: E402
import optics as op  # noqa: E402
from twin import A_NM, Twin, load, to_latent  # noqa: E402

data = load()
tw = {m: Twin(*data[(m, "pool")]) for m in ("SiO2", "HfO2")}
E_ION, T = 300.0, 323.0
NX, NY = 46, 46
ep = np.linspace(0, 120, NX)          # eV per deposited atom = ratio * 300 eV
th = np.linspace(0, 45, NY)
EP, TH = np.meshgrid(ep, th)
X = np.column_stack([np.full(EP.size, T), np.full(EP.size, E_ION), EP.ravel() / E_ION, TH.ravel()])
pS, pH = tw["SiO2"].predict(X), tw["HfO2"].predict(X)

wls = np.linspace(880, 1280, 321)
H, L, S = mt.get("HfO2"), mt.get("SiO2"), mt.get("SiO2")
nH = np.array([complex(v) for v in H.nk(wls)]); nL = np.array([complex(v) for v in L.nk(wls)])
nS = np.array([complex(v) for v in S.nk(wls)])
N = 15
seq = np.array([1, 0] * N + [1])  # 1 = HfO2, 0 = SiO2
d = np.array([1064 / (4 * (complex(H.nk(1064.0)[0]).real if s else complex(L.nk(1064.0)[0]).real)) for s in seq])


def eff(n0, rho):  # (W,), scalar -> (W,)
    return op.n_from_eps(op.bruggeman(n0 * n0, rho))


@jax.jit
def spectrum_for(rhoH, rhoL):
    eH, eL = eff(jnp.asarray(nH), rhoH), eff(jnp.asarray(nL), rhoL)
    layers = jnp.where(jnp.asarray(seq)[None, :] == 1, eH[:, None], eL[:, None])
    stack = jnp.concatenate([jnp.ones((len(wls), 1), complex), layers, jnp.asarray(nS)[:, None]], axis=1)
    return jax.vmap(lambda n, w: op.solve(n, d, w)["R"])(stack, jnp.asarray(wls))


t0 = time.time()
Rall = np.array(jax.lax.map(lambda r: spectrum_for(r[0], r[1]), jnp.asarray(np.column_stack([pH["rho"], pS["rho"]]))))
print("spectra", Rall.shape, round(time.time() - t0, 1), "s", flush=True)


def band_center(R):
    i0 = np.argmin(np.abs(wls - 1064))
    hi = R > 0.99
    if not hi[i0]:
        j = np.argmax(R); i0 = j
    a = i0
    while a > 0 and hi[a - 1]:
        a -= 1
    b = i0
    while b < len(R) - 1 and hi[b + 1]:
        b += 1
    return 0.5 * (wls[a] + wls[b])


R_dense = np.array(spectrum_for(1.0, 1.0))
c0 = band_center(R_dense)
shift = np.array([band_center(R) - c0 for R in Rall]).reshape(NY, NX)
i1064 = np.argmin(np.abs(wls - 1064))
loss = ((1 - Rall[:, i1064]) * 1e6).reshape(NY, NX)

# uncertainty of the shift: Monte Carlo over the twin's latent posterior (first-order centre formula)
from analyses_helpers import center_shift  # noqa: E402

muS, sdS = tw["SiO2"].latent(X); muH, sdH = tw["HfO2"].latent(X)
rng = np.random.default_rng(0)
mc = []
for _ in range(200):
    rS = 1 / (1 + np.exp(-(muS[:, 0] + sdS[:, 0] * rng.standard_normal(len(X)))))
    rH = 1 / (1 + np.exp(-(muH[:, 0] + sdH[:, 0] * rng.standard_normal(len(X)))))
    mc.append(center_shift(rH, rS))
mc = np.array(mc)
shift_sd = mc.std(0).reshape(NY, NX)
shift_lin = center_shift(pH["rho"], pS["rho"]).reshape(NY, NX)

# films-only scatter on a coarse grid
cx, cy = np.linspace(0, 120, 13), np.linspace(0, 45, 10)
tis = np.zeros((len(cy), len(cx)))
t0 = time.time()
for j, a in enumerate(cy):
    for i, e in enumerate(cx):
        x = np.array([[T, E_ION, e / E_ION, a]])
        qS, qH = tw["SiO2"].predict(x), tw["HfO2"].predict(x)
        n0 = np.array([1.0, *[complex(eff(jnp.asarray([complex(H.nk(1064.)[0])]), qH["rho"][0])[0]) if s else
                              complex(eff(jnp.asarray([complex(L.nk(1064.)[0])]), qS["rho"][0])[0]) for s in seq],
                       complex(S.nk(1064.)[0])])
        aS, aH = A_NM["SiO2"], A_NM["HfO2"]
        nu = jnp.array([qH["nu"][0] * aH**2 if s else qS["nu"][0] * aS**2 for s in seq])
        om = jnp.array([qH["omega"][0] * aH**3 if s else qS["omega"][0] * aS**3 for s in seq])
        pm = lambda fx, fy, nu=nu, om=om: gr.stack_psd_matrix(jnp.sqrt(fx**2 + fy**2), d, nu, jnp.full(len(seq), 3.0), om, 0.0)
        tis[j, i] = float(op.tis(n0, d, 1064.0, 0.0, pm, n_theta=64, n_phi=4)) * 1e6
print("tis grid", round(time.time() - t0, 1), "s", flush=True)

json.dump(dict(ep=ep.tolist(), th=th.tolist(), shift=shift.tolist(), shift_sd=shift_sd.tolist(),
               shift_lin=shift_lin.tolist(), loss=loss.tolist(), rhoS=pS["rho"].reshape(NY, NX).tolist(),
               rhoH=pH["rho"].reshape(NY, NX).tolist(), cx=cx.tolist(), cy=cy.tolist(), tis=tis.tolist(),
               wls=wls.tolist(), R_dense=R_dense.tolist(),
               R_examples={k: Rall[idx].tolist() for k, idx in
                           {"dense-ish (120 eV, 0°)": NX - 1, "e-beam (0 eV, 0°)": 0,
                            "oblique (0 eV, 45°)": (NY - 1) * NX}.items()}),
          open("maps.json", "w"))
print("saved maps.json")
