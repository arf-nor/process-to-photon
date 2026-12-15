"""Run the C KMC code and analyse its output (PSD, Stearns-model calibration)."""
import glob
import os
import subprocess

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "kmc")


def run(out, **kw):
    """Run kmc with keyword options; returns array [ML, mean_h, sigma, rho, time]."""
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    for f in glob.glob(out + "_ml*.bin"):
        os.remove(f)
    args = [EXE, "-out", out]
    for k, v in kw.items():
        args += [f"-{k}", str(v)]
    res = subprocess.run(args, capture_output=True, text=True, check=True)
    rows = [list(map(float, l.split())) for l in res.stdout.splitlines() if l and l[0] != "#"]
    return np.array(rows)


def heightmaps(out, L):
    files = sorted(glob.glob(out + "_ml*.bin"))
    return [np.fromfile(f, dtype=np.int16).reshape(L, L).astype(float) for f in files]


def radial_psd(h, a=1.0, nbins=None):
    """Isotropic 2D PSD (sigma^2 = int PSD d^2f), radially averaged.
    h in lattice units, a = lattice constant (output f in 1/[a], PSD in [a]^4)."""
    N = h.shape[0]
    H = np.fft.fft2(h - h.mean())
    P = np.abs(H) ** 2 * a**2 / N**2
    fx = np.fft.fftfreq(N, d=a)
    FX, FY = np.meshgrid(fx, fx, indexing="ij")
    fr = np.sqrt(FX**2 + FY**2).ravel()
    df = 1.0 / (N * a)
    if nbins is None:
        nbins = N // 2
    edges = (np.arange(nbins + 1) + 0.5) * df
    idx = np.digitize(fr, edges)
    f_c, p_c = [], []
    for b in range(1, nbins + 1):
        m = idx == b
        if m.any():
            f_c.append(fr[m].mean()); p_c.append(P.ravel()[m].mean())
    return np.array(f_c), np.array(p_c)


def stearns_single_layer(f, d, nu, n, omega):
    q = 2 * np.pi * f
    x = nu * q**n
    return omega * (1 - np.exp(-2 * x * d)) / (2 * x)


def fit_stearns(fs, psds, ds, fmax_frac=0.5, n_fixed=None):
    """Fit (nu, n, Omega) of the linear growth model to PSDs at several thicknesses.
    fs, psds: lists of radial PSD arrays; ds: film thicknesses (same length unit).
    Uses f up to fmax_frac * Nyquist to avoid lattice-scale artefacts."""
    F, D, P = [], [], []
    for f, p, d in zip(fs, psds, ds):
        m = f <= fmax_frac * f.max()
        F.append(f[m]); P.append(p[m]); D.append(np.full(m.sum(), d))
    F, D, P = map(np.concatenate, (F, D, P))

    def resid(x):
        nu, n, om = np.exp(x[0]), (n_fixed if n_fixed else x[1]), np.exp(x[2])
        return np.log(stearns_single_layer(F, D, nu, n, om)) - np.log(P)

    x0 = [np.log(1.0), 2.0, np.log(1.0)]
    lb, ub = [-20, 1.0, -20], [20, 4.0, 20]
    r = least_squares(resid, x0, bounds=(lb, ub))
    nu, n, om = np.exp(r.x[0]), (n_fixed if n_fixed else r.x[1]), np.exp(r.x[2])
    rms_log = np.sqrt(np.mean(r.fun**2))
    return dict(nu=nu, n=n, omega=om, rms_log_error=rms_log)
