"""Interface roughness statistics of a grown multilayer (JAX).

Linear continuum growth model (Spiller/Stearns), per layer m:
    a_m(q)   = exp(-nu_m q^{n_m} d_m)              replication factor
    PSD_top  = a_m^2 PSD_bottom + Omega_m (1 - a_m^2) / (2 nu_m q^{n_m})
q = 2 pi f (rad/nm).  n_m: smoothing mechanism (1 viscous flow,
2 condensation/evaporation, 3 bulk diffusion, 4 surface diffusion).
Small d: intrinsic term -> Omega d (random deposition, white noise).
Cross-correlation between an upper interface i and a lower one k:
    PSD_ik = (prod_{m=k+1..i} a_m) PSD_k
All PSDs are 2D, isotropic, normalised so that sigma^2 = int PSD d^2f (nm^4).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def psd_abc(f, A, B, C):
    """k-correlation (ABC) PSD of a substrate. sigma^2 = 2 pi A / (B^2 (C-1))."""
    return A / (1.0 + (B * f) ** 2) ** ((C + 1.0) / 2.0)


def abc_from_sigma(sigma, corr_len, C=2.0):
    """ABC parameters for a target rms sigma (nm) and correlation length B (nm)."""
    A = sigma**2 * corr_len**2 * (C - 1.0) / (2.0 * jnp.pi)
    return A, corr_len, C


def stack_psd_matrix(f, d, nu, nexp, omega, psd_substrate):
    """(L+1)x(L+1) interface PSD matrix in OPTICS order.

    d, nu, nexp, omega : per-layer arrays in OPTICS order (layer 1 = top)
    psd_substrate      : PSD of the bare substrate at f
    Optics interface j (0 = ambient/top layer, L = last layer/substrate).
    """
    d, nu, nexp, omega = (jnp.asarray(x, dtype=jnp.float64)[::-1] for x in (d, nu, nexp, omega))
    q = 2.0 * jnp.pi * jnp.maximum(f, 1e-12)
    qn = q ** nexp
    loga = -nu * qn * d
    a2 = jnp.exp(2.0 * loga)
    intrinsic = omega * (1.0 - a2) / (2.0 * nu * qn)

    def step(g, x):
        g_new = x[0] * g + x[1]
        return g_new, g_new

    _, gs = jax.lax.scan(step, jnp.asarray(psd_substrate, dtype=jnp.float64),
                         jnp.stack([a2, intrinsic], axis=1))
    G = jnp.concatenate([jnp.atleast_1d(jnp.asarray(psd_substrate, dtype=jnp.float64)), gs])
    S = jnp.concatenate([jnp.zeros(1), jnp.cumsum(loga)])  # growth order
    i = jnp.arange(G.shape[0])[:, None]
    k = jnp.arange(G.shape[0])[None, :]
    P = jnp.where(i >= k, jnp.exp(S[:, None] - S[None, :]) * G[None, :],
                  jnp.exp(S[None, :] - S[:, None]) * G[:, None])
    return P[::-1, ::-1]  # growth order -> optics order
