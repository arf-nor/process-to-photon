"""Differentiable optics of rough, porous multilayer coatings (JAX, float64).

Physics implemented
-------------------
1. Bruggeman effective-medium index of a porous film (packing density rho).
2. Transfer-matrix method (TMM) for absorbing multilayers, s and p, oblique
   incidence, with general 2x2 interface matrices so that the Nevot-Croce
   roughness factors can be applied (specular reflectance/transmittance of
   rough interfaces).
3. Fields at every interface (smooth reference structure).
4. First-order (DWBA / Born) diffuse scattering of a multilayer with
   arbitrary auto- and cross-correlated interface roughness:
       BRDF(theta_i, theta_s, phi_s) = pi^2/lambda^4 / (cos_i cos_s)
            * sum_jk F_j F_k^* PSD_jk(f)
       F_j = (eps_{j+1} - eps_j) * E_in(z_j) * E_rev(z_j)
   E_in : tangential field at interface j for the incident wave,
   E_rev: field at interface j for a unit wave arriving from the scattering
          direction (reciprocity).  s-polarised fields are used; this is exact
          to first order for s->s scattering in the plane of incidence and is
          the standard scalar approximation elsewhere (polarisation factor
          cos^2(phi) of the s-s channel dropped).  For one interface it
          reduces exactly to Rayleigh-Rice with Q_ss(phi=0).
5. Total integrated scatter (TIS) into the reflection hemisphere by
   Gauss-Legendre quadrature over theta_s and phi_s.

Units: lengths in nm.  Complex index N = n + i k.  Ambient must be n0 = 1.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------- 1. EMA ---
def bruggeman(eps_m, rho, eps_v=1.0 + 0j):
    """Two-phase Bruggeman EMA (spherical inclusions), packing density rho.

    Solves rho (em-e)/(em+2e) + (1-rho)(ev-e)/(ev+2e) = 0 for e.
    """
    eps_m = jnp.asarray(eps_m, dtype=jnp.complex128)
    eps_v = jnp.asarray(eps_v, dtype=jnp.complex128)
    b = (3.0 * rho - 1.0) * eps_m + (2.0 - 3.0 * rho) * eps_v
    root = jnp.sqrt(b * b + 8.0 * eps_m * eps_v)
    e1 = (b + root) / 4.0
    e2 = (b - root) / 4.0
    # physical branch: non-negative imaginary part, positive real part
    good1 = (jnp.imag(e1) >= -1e-12) & (jnp.real(e1) > 0)
    return jnp.where(good1, e1, e2)


def n_from_eps(eps):
    n = jnp.sqrt(jnp.asarray(eps, dtype=jnp.complex128))
    return jnp.where(jnp.imag(n) < 0, -n, n)


# --------------------------------------------------------------- 2. TMM ---
def _cos_in(n, n0_sin0):
    """cos(theta) in each medium, branch chosen for a forward/decaying wave."""
    sin_t = n0_sin0 / n
    c = jnp.sqrt(1.0 - sin_t * sin_t + 0j)
    nc = n * c
    flip = (jnp.imag(nc) < 0) | ((jnp.abs(jnp.imag(nc)) < 1e-14) & (jnp.real(nc) < 0))
    return jnp.where(flip, -c, c)


def _fresnel(ni, nf, ci, cf, pol):
    if pol == "s":
        r = (ni * ci - nf * cf) / (ni * ci + nf * cf)
        t = 2 * ni * ci / (ni * ci + nf * cf)
    else:
        r = (nf * ci - ni * cf) / (nf * ci + ni * cf)
        t = 2 * ni * ci / (nf * ci + ni * cf)
    return r, t


def _interface_matrix(ni, nf, ci, cf, kzi, kzf, sigma, pol):
    """2x2 matrix mapping (a_f, b_f) -> (a_i, b_i) at one interface,
    with Nevot-Croce roughness factors."""
    r_if, t_if = _fresnel(ni, nf, ci, cf, pol)
    r_fi, t_fi = _fresnel(nf, ni, cf, ci, pol)
    s2 = sigma * sigma
    nc_r = jnp.exp(-2.0 * kzi * kzf * s2)
    nc_t = jnp.exp(0.5 * (kzi - kzf) ** 2 * s2)
    r_if, r_fi = r_if * nc_r, r_fi * nc_r
    t_if, t_fi = t_if * nc_t, t_fi * nc_t
    return (1.0 / t_if) * jnp.array(
        [[1.0, -r_fi], [r_if, t_if * t_fi - r_if * r_fi]]
    )


def solve(n, d, wl, theta0=0.0, pol="s", sigma=None):
    """Stack solution at one wavelength and angle.

    n     : complex indices, shape (L+2,) = [ambient, layer_1..layer_L, substrate]
    d     : thicknesses of the L internal layers (nm)
    sigma : rms roughness of the L+1 interfaces (nm), for Nevot-Croce; None = smooth
    Returns dict with r, t, R, T, A (=1-R-T) and E (s-pol tangential field at
    each interface j, on the side of medium j, for unit incident amplitude).
    """
    n = jnp.asarray(n, dtype=jnp.complex128)
    d = jnp.asarray(d, dtype=jnp.float64)
    L = d.shape[0]
    if sigma is None:
        sigma = jnp.zeros(L + 1)
    n0_sin0 = n[0] * jnp.sin(theta0)
    c = _cos_in(n, n0_sin0)
    k0 = 2.0 * jnp.pi / wl
    kz = k0 * n * c
    delta = kz[1:-1] * d  # phase thickness of internal layers

    # interface matrices for all L+1 interfaces at once
    r_if, t_if = _fresnel(n[:-1], n[1:], c[:-1], c[1:], pol)
    r_fi, t_fi = _fresnel(n[1:], n[:-1], c[1:], c[:-1], pol)
    s2 = sigma * sigma
    nc_r = jnp.exp(-2.0 * kz[:-1] * kz[1:] * s2)
    nc_t = jnp.exp(0.5 * (kz[:-1] - kz[1:]) ** 2 * s2)
    r_if, r_fi, t_if, t_fi = r_if * nc_r, r_fi * nc_r, t_if * nc_t, t_fi * nc_t
    M = jnp.stack([jnp.stack([jnp.ones_like(r_if), -r_fi], -1),
                   jnp.stack([r_if, t_if * t_fi - r_if * r_fi], -1)], -2) / t_if[:, None, None]
    ph = jnp.concatenate([jnp.zeros(1, dtype=delta.dtype), delta])  # medium j phase (j=0: none)

    # backward sweep from the substrate; stored vec = (a, b) at right boundary of medium j
    def step(vec, x):
        Mj, phj = x
        v = Mj @ vec
        out = v
        v = jnp.array([v[0] * jnp.exp(-1j * phj), v[1] * jnp.exp(1j * phj)])
        return v, out

    _, V = jax.lax.scan(step, jnp.array([1.0 + 0j, 0.0 + 0j]), (M[::-1], ph[::-1]))
    V = V[::-1]  # V[j] for j = 0..L
    vecs = [V[0]]
    a0 = vecs[0][0]
    r = vecs[0][1] / a0
    t = 1.0 / a0
    if pol == "s":
        T = jnp.abs(t) ** 2 * jnp.real(n[-1] * c[-1]) / jnp.real(n[0] * c[0])
    else:
        T = jnp.abs(t) ** 2 * jnp.real(n[-1] * jnp.conj(c[-1])) / jnp.real(n[0] * jnp.conj(c[0]))
    R = jnp.abs(r) ** 2
    E = (V[:, 0] + V[:, 1]) / a0  # field at interfaces 0..L
    return {"r": r, "t": t, "R": R, "T": T, "A": 1.0 - R - T, "E": E}


def spectrum(n_of_wl, d, wls, theta0=0.0, pol="s", sigma=None):
    """Vectorised over wavelength. n_of_wl: array (W, L+2)."""
    f = lambda n, wl: solve(n, d, wl, theta0, pol, sigma)
    out = jax.jit(jax.vmap(f))(jnp.asarray(n_of_wl), jnp.asarray(wls))
    return {k: out[k] for k in ("R", "T", "A")}


# ------------------------------------------------------- 4-5. scattering ---
def _interface_eps_jump(n):
    eps = n * n
    return eps[1:] - eps[:-1]  # eps_{j+1} - eps_j for interface j


def brdf(n, d, wl, theta_i, theta_s, phi_s, psd_matrix):
    """First-order multilayer BRDF (scalar/s-field), reflection hemisphere.

    psd_matrix(fx, fy) -> (L+1, L+1) Hermitian matrix of 2D PSDs (nm^4)
    of the interface heights at spatial frequency (fx, fy) in nm^-1.
    """
    n = jnp.asarray(n, dtype=jnp.complex128)
    Ein = solve(n, d, wl, theta_i, "s")["E"]
    Erev = solve(n, d, wl, theta_s, "s")["E"]
    F = _interface_eps_jump(n) * Ein * Erev
    fx = (jnp.sin(theta_s) * jnp.cos(phi_s) - jnp.sin(theta_i)) / wl
    fy = (jnp.sin(theta_s) * jnp.sin(phi_s)) / wl
    P = psd_matrix(fx, fy)
    quad = jnp.real(jnp.conj(F) @ P @ F)
    return jnp.pi**2 / wl**4 * quad / (jnp.cos(theta_i) * jnp.cos(theta_s))


def tis(n, d, wl, theta_i, psd_matrix, n_theta=96, n_phi=48, theta_max=None):
    """Total integrated scatter into the reflection hemisphere:
    TIS = integral BRDF cos(theta_s) dOmega."""
    if theta_max is None:
        theta_max = 0.5 * np.pi * (1 - 1e-6)
    xt, wt = np.polynomial.legendre.leggauss(n_theta)
    th = 0.5 * theta_max * (xt + 1.0)
    wth = 0.5 * theta_max * wt
    xp, wp = np.polynomial.legendre.leggauss(n_phi)
    ph = np.pi * (xp + 1.0)
    wph = np.pi * wp
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    W = np.outer(wth, wph) * np.sin(TH) * np.cos(TH)
    f = lambda a, b: brdf(n, d, wl, theta_i, a, b, psd_matrix)
    vals = jax.jit(jax.vmap(jax.vmap(f)))(jnp.asarray(TH), jnp.asarray(PH))
    return jnp.sum(vals * W)
