"""Differentiable forward model for co-design (JAX):
   per-layer design (thickness d, ion dose E_p, vapour angle theta)
   -> twin density rho (GP posterior mean, re-implemented in JAX) -> Bruggeman index
   -> TMM reflectance spectrum (normal incidence, measured n,k dispersion).

Stack: L layers alternating HfO2 (odd, from the top) / SiO2, on fused silica.
Process: 50 C, 300 eV ions, ion/atom ratio = E_p / 300 eV.
"""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import sys

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, ROOT + "")
sys.path.insert(0, ROOT + "/twin")
import materials as mt  # noqa: E402
import optics as op  # noqa: E402
from twin import BOUNDS, Twin, load  # noqa: E402

jax.config.update("jax_enable_x64", True)

L = 13
MATS = np.array([1, 0] * (L // 2) + [1])            # 1 = HfO2, 0 = SiO2 (top -> bottom)
D_MAX, EP_MAX, TH_MAX = 250.0, 120.0, 45.0
WLS = np.linspace(400.0, 1100.0, 64)
T_SUB, E_ION = 323.0, 300.0

_H, _S = mt.get("HfO2"), mt.get("SiO2")
NH = jnp.asarray(np.array([complex(v) for v in _H.nk(WLS)]))
NL = jnp.asarray(np.array([complex(v) for v in _S.nk(WLS)]))
NSUB = NL


class GPMean:
    """sklearn GP (ConstantKernel * Matern-5/2 ARD + White, normalize_y) posterior mean & sd in JAX."""

    def __init__(self, gp):
        k = gp.kernel_
        self.c = float(k.k1.k1.constant_value)
        self.noise = float(k.k2.noise_level)
        self.ls = jnp.asarray(k.k1.k2.length_scale)
        self.X = jnp.asarray(gp.X_train_)
        self.alpha = jnp.asarray(gp.alpha_.ravel())
        self.ym = float(np.ravel(gp._y_train_mean)[0])
        self.ys = float(np.ravel(gp._y_train_std)[0])
        Kxx = np.asarray(gp.kernel_(gp.X_train_))
        self.Kinv = jnp.asarray(np.linalg.inv(Kxx))

    def kern(self, Xs):
        d = (Xs[:, None, :] - self.X[None, :, :]) / self.ls
        r = jnp.sqrt(jnp.sum(d * d, -1) + 1e-30)
        s5 = jnp.sqrt(5.0) * r
        return self.c * (1 + s5 + s5 * s5 / 3.0) * jnp.exp(-s5)

    def mean(self, Xs):
        return self.ym + self.ys * (self.kern(Xs) @ self.alpha)

    def sd(self, Xs):
        K = self.kern(Xs)
        var = self.c + self.noise - jnp.sum((K @ self.Kinv) * K, -1)  # includes KMC run-to-run noise
        return self.ys * jnp.sqrt(jnp.maximum(var, 1e-12))


_data = load()
_tw = {m: Twin(*_data[(m, "pool")]) for m in ("SiO2", "HfO2")}
GP = {m: GPMean(_tw[m].gps[0]) for m in _tw}   # density (logit) GPs
TWINS = _tw


def proc_x(ep, th):
    """(..., ) E_p and theta -> scaled twin inputs (..., 4)."""
    raw = jnp.stack([jnp.full_like(ep, T_SUB), jnp.full_like(ep, E_ION), ep / E_ION, th], -1)
    return (raw - BOUNDS[:, 0]) / (BOUNDS[:, 1] - BOUNDS[:, 0])


def density(ep, th, z_shift=None):
    """Per-layer density for one design; z_shift (L,) optional latent offsets (for uncertainty)."""
    xs = proc_x(ep, th)
    zH, zS = GP["HfO2"].mean(xs), GP["SiO2"].mean(xs)
    z = jnp.where(jnp.asarray(MATS) == 1, zH, zS)
    if z_shift is not None:
        z = z + z_shift
    return jax.nn.sigmoid(z)


def density_sd(ep, th):
    xs = proc_x(ep, th)
    return jnp.where(jnp.asarray(MATS) == 1, GP["HfO2"].sd(xs), GP["SiO2"].sd(xs))


def decode(u):
    """Unconstrained/normalised design u in [-1,1]^(3L) -> physical (d, ep, th)."""
    u = jnp.clip(u, -1.0, 1.0).reshape(L, 3)
    s = 0.5 * (u + 1.0)
    return s[:, 0] * D_MAX, s[:, 1] * EP_MAX, s[:, 2] * TH_MAX


def encode(d, ep, th):
    return (jnp.stack([d / D_MAX, ep / EP_MAX, th / TH_MAX], -1) * 2.0 - 1.0).reshape(-1)


def spectrum_phys(d, rho):
    """R(lambda) for thicknesses d (L,) and densities rho (L,)."""
    n0 = jnp.where(jnp.asarray(MATS)[None, :] == 1, NH[:, None], NL[:, None])       # (W, L)
    eps = op.bruggeman(n0 * n0, rho[None, :])
    n = op.n_from_eps(eps)
    stack = jnp.concatenate([jnp.ones((len(WLS), 1), complex), n, NSUB[:, None]], axis=1)
    return jax.vmap(lambda nn, w: op.solve(nn, d, w)["R"])(stack, jnp.asarray(WLS))


def spectrum(u, z_shift=None):
    d, ep, th = decode(u)
    return spectrum_phys(d, density(ep, th, z_shift))


def ion_dose(u):
    """Ion energy delivered per unit film area, in eV per deposited atom x nm, normalised by total thickness 1 um."""
    d, ep, th = decode(u)
    return jnp.sum(ep * d) / 1000.0


spectrum_b = jax.jit(jax.vmap(spectrum))
