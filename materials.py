"""Optical constants from the refractiveindex.info database (CC0).

Supports the entry types used by the coating materials in this project:
  - tabulated nk / tabulated n / tabulated k
  - formula 1 (Sellmeier, squared poles) and formula 2 (Sellmeier, linear poles)
Wavelengths in the database are in micrometres; this module works in nanometres.
Convention: complex index N = n + i k, k >= 0 for absorption.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass

import numpy as np
import yaml

DB_ROOT = os.environ.get(
    "RII_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "rii")
)


@dataclass
class Material:
    name: str
    source: str
    wl_min_nm: float
    wl_max_nm: float
    _fn: object

    def nk(self, wl_nm):
        wl_nm = np.atleast_1d(np.asarray(wl_nm, dtype=float))
        if np.any(wl_nm < self.wl_min_nm * (1 - 1e-9)) or np.any(
            wl_nm > self.wl_max_nm * (1 + 1e-9)
        ):
            raise ValueError(
                f"{self.name} ({self.source}) valid {self.wl_min_nm:.1f}-"
                f"{self.wl_max_nm:.1f} nm, requested {wl_nm.min():.1f}-{wl_nm.max():.1f} nm"
            )
        return self._fn(wl_nm)


def _sellmeier(coeffs, kind):
    c = np.asarray(coeffs, dtype=float)

    def f(wl_nm):
        lam = wl_nm / 1000.0  # um
        n2 = 1.0 + c[0]
        for i in range(1, len(c) - 1, 2):
            pole = c[i + 1] ** 2 if kind == 1 else c[i + 1]
            n2 = n2 + c[i] * lam**2 / (lam**2 - pole)
        return np.sqrt(n2 + 0j)

    return f


def load(material: str, source: str) -> Material:
    path = os.path.join(DB_ROOT, material, "nk", f"{source}.yml")
    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    n_fn = k_fn = None
    lo, hi = 0.0, np.inf
    for entry in doc["DATA"]:
        t = entry["type"]
        if t.startswith("tabulated"):
            arr = np.loadtxt(io.StringIO(entry["data"]))
            arr = arr[np.argsort(arr[:, 0])]
            wl = arr[:, 0] * 1000.0
            lo, hi = max(lo, wl[0]), min(hi, wl[-1])
            if t == "tabulated nk":
                n_tab, k_tab = arr[:, 1], arr[:, 2]
                n_fn = (lambda w, wl=wl, n=n_tab: np.interp(w, wl, n))
                k_fn = (lambda w, wl=wl, k=k_tab: np.interp(w, wl, k))
            elif t == "tabulated n":
                n_fn = (lambda w, wl=wl, n=arr[:, 1]: np.interp(w, wl, n))
            elif t == "tabulated k":
                k_fn = (lambda w, wl=wl, k=arr[:, 1]: np.interp(w, wl, k))
        elif t in ("formula 1", "formula 2"):
            coeffs = [float(x) for x in str(entry["coefficients"]).split()]
            rng = [float(x) * 1000.0 for x in str(entry["wavelength_range"]).split()]
            lo, hi = max(lo, rng[0]), min(hi, rng[1])
            sf = _sellmeier(coeffs, 1 if t == "formula 1" else 2)
            n_fn = (lambda w, sf=sf: np.real(sf(w)))
        else:
            raise NotImplementedError(f"{path}: entry type '{t}' not supported")
    if n_fn is None:
        raise ValueError(f"{path}: no n data")

    def fn(w, n_fn=n_fn, k_fn=k_fn):
        k = k_fn(w) if k_fn is not None else np.zeros_like(w)
        return n_fn(w) + 1j * k

    return Material(material, source, lo, hi, fn)


# Default film data sets for this project (all thin-film or bulk-glass measurements)
DEFAULTS = {
    "SiO2": ("SiO2", "Malitson"),       # fused silica, Sellmeier, 210-6700 nm
    "HfO2": ("HfO2", "Franta"),         # e-beam evaporated film, wide range
    "Ta2O5": ("Ta2O5", "Franta-2015"),  # film
    "Al": ("Al", "Rakic"),              # evaporated Al, 0.2 nm - 200 um
    "MgF2": ("MgF2", "Rodriguez-de Marcos"),  # FUV film data
    "LaF3": ("LaF3", "Rodriguez-de Marcos"),
}


def get(name: str) -> Material:
    mat, src = DEFAULTS[name]
    return load(mat, src)
