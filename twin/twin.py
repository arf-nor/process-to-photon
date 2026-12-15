"""Process digital twin: Gaussian-process surrogates of the calibrated KMC.

Inputs  p = (T [K], E_ion [eV], ion-to-atom ratio, deposition angle [deg]), scaled to [0,1].
Outputs per material: packing density rho (logit), log Omega, log nu (growth model,
n = 3 fixed), each with its own GP (Matern-5/2, ARD length scales, white noise).
"""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import json

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

BOUNDS = np.array([[300, 473], [100, 500], [0.0, 0.4], [0.0, 45.0]])
NAMES = ["Temperature", "Ion energy", "Ion/atom ratio", "Deposition angle"]
A_NM = {"SiO2": (60.08 / 2.20 / 6.02214076e23 * 1e21) ** (1 / 3),
        "HfO2": (210.49 / 9.68 / 6.02214076e23 * 1e21) ** (1 / 3)}


def load(path=ROOT + "/twin/dataset.jsonl"):
    rows = [json.loads(l) for l in open(path)]
    data = {}
    for mat in ("SiO2", "HfO2"):
        for split in ("pool", "test"):
            r = sorted([d for d in rows if d["mat"] == mat and d["split"] == split], key=lambda d: d["i"])
            X = np.array([[d["T"], d["E"], d["ratio"], d["theta"]] for d in r])
            Y = np.array([[d["rho"], d["omega"], d["nu"]] for d in r])
            data[(mat, split)] = (X, Y)
    return data


def scale(X):
    return (X - BOUNDS[:, 0]) / (BOUNDS[:, 1] - BOUNDS[:, 0])


def to_latent(Y):
    rho = np.clip(Y[:, 0], 1e-3, 1 - 1e-4)
    return np.column_stack([np.log(rho / (1 - rho)), np.log(Y[:, 1]), np.log(Y[:, 2])])


def from_latent(Z):
    return np.column_stack([1 / (1 + np.exp(-Z[:, 0])), np.exp(Z[:, 1]), np.exp(Z[:, 2])])


def make_gp(seed=0):
    k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=[0.5] * 4, length_scale_bounds=(0.03, 30), nu=2.5) \
        + WhiteKernel(1e-3, (1e-6, 1e0))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=seed)


class Twin:
    def __init__(self, X, Y, seed=0):
        Z = to_latent(Y)
        self.gps = [make_gp(seed).fit(scale(X), Z[:, j]) for j in range(Z.shape[1])]

    def latent(self, X):
        out = [gp.predict(scale(X), return_std=True) for gp in self.gps]
        return np.column_stack([o[0] for o in out]), np.column_stack([o[1] for o in out])

    def predict(self, X):
        mu, sd = self.latent(X)
        rho = 1 / (1 + np.exp(-mu[:, 0]))
        rho_sd = sd[:, 0] * rho * (1 - rho)  # delta method
        return dict(rho=rho, rho_sd=rho_sd, omega=np.exp(mu[:, 1]), nu=np.exp(mu[:, 2]),
                    logomega_sd=sd[:, 1], lognu_sd=sd[:, 2])
