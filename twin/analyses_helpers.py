import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import sys

import numpy as np

sys.path.insert(0, ROOT + "")
import materials as mt  # noqa: E402
import optics as op  # noqa: E402

nH0 = complex(mt.get("HfO2").nk(1064.0)[0])
nL0 = complex(mt.get("SiO2").nk(1064.0)[0])


def n_eff(n0, rho):
    e = op.bruggeman(np.asarray(n0) ** 2 * np.ones_like(rho), rho)
    return np.real(np.sqrt(np.asarray(e)))


def center_shift(rhoH, rhoL):
    """First-order stop-band centre shift (nm) of a quarter-wave stack designed for dense films."""
    nH, nL = n_eff(nH0, rhoH), n_eff(nL0, rhoL)
    dH, dL = 1064 / (4 * nH0.real), 1064 / (4 * nL0.real)
    return 1064 * ((nH * dH + nL * dL) / (nH0.real * dH + nL0.real * dL) - 1)
