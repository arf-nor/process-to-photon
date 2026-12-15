"""Analyses of the process digital twin. Produces the numbers in analyses.json; figures are
drawn by figures.py from that file and twin predictions."""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import json
import sys
import time

import numpy as np
sys.path.insert(0, ROOT + "")

from twin import BOUNDS, Twin, load, make_gp, scale, to_latent

rng = np.random.default_rng(0)
data = load()
out = {}

# ---------------------------------------------------------------- 1. accuracy on test set
twins = {}
for m in ("SiO2", "HfO2"):
    X, Y = data[(m, "pool")]
    twins[m] = Twin(X, Y)
    Xt, Yt = data[(m, "test")]
    p = twins[m].predict(Xt)
    out[f"test_{m}"] = dict(rho_true=Yt[:, 0].tolist(), rho_pred=p["rho"].tolist(), rho_sd=p["rho_sd"].tolist(),
                            om_true=Yt[:, 1].tolist(), om_pred=p["omega"].tolist(),
                            om_sd=p["logomega_sd"].tolist())

# ---------------------------------------------------------------- 2. pool-based active learning
def rmse_rho(idx, m, Xp, Zp, Xt, Yt):
    gp = make_gp().set_params(n_restarts_optimizer=1).fit(scale(Xp[idx]), Zp[idx, 0])
    mu = gp.predict(scale(Xt))
    return np.sqrt(np.mean((1 / (1 + np.exp(-mu)) - Yt[:, 0]) ** 2)), gp


steps = list(range(8, 61, 4))
curves = {}
t0 = time.time()
for m in ("SiO2", "HfO2"):
    Xp, Yp = data[(m, "pool")]
    Zp = to_latent(Yp)
    Xt, Yt = data[(m, "test")]
    for strat in ("random", "uncertainty"):
        allc = []
        for rep in range(16):
            r = np.random.default_rng(100 + rep)
            idx = list(r.choice(len(Xp), 8, replace=False))
            c = []
            for n in steps:
                while len(idx) < n:
                    if strat == "random":
                        rest = [i for i in range(len(Xp)) if i not in idx]
                        idx += list(r.choice(rest, min(4, n - len(idx)), replace=False))
                    else:
                        _, gp = rmse_rho(idx, m, Xp, Zp, Xt, Yt)
                        rest = np.array([i for i in range(len(Xp)) if i not in idx])
                        _, sd = gp.predict(scale(Xp[rest]), return_std=True)
                        # batch of 4: greedy max-variance with distance penalty (diverse batch)
                        chosen = []
                        for _ in range(min(4, n - len(idx))):
                            score = sd.copy()
                            for c_ in chosen:
                                dist = np.linalg.norm(scale(Xp[rest]) - scale(Xp[[c_]]), axis=1)
                                score *= 1 - np.exp(-(dist / 0.25) ** 2)
                            j = rest[np.argmax(score)]
                            chosen.append(j)
                        idx += chosen
                c.append(rmse_rho(idx, m, Xp, Zp, Xt, Yt)[0])
            allc.append(c)
        curves[f"{m}_{strat}"] = np.array(allc).tolist()
print("active learning", round(time.time() - t0), "s", flush=True)
out["al_steps"] = steps
out["al_curves"] = curves

# ---------------------------------------------------------------- 3. conformal calibration
cov = {}
levels = np.linspace(0.5, 0.98, 13)
from scipy.stats import norm  # noqa: E402

for m in ("SiO2", "HfO2"):
    Xp, Yp = data[(m, "pool")]
    Xt, Yt = data[(m, "test")]
    Xall = np.vstack([Xp, Xt]); Yall = np.vstack([Yp, Yt])
    Zall = to_latent(Yall)
    raw, conf = [], []
    for rep in range(30):
        r = np.random.default_rng(rep)
        perm = r.permutation(len(Xall))
        tr, ca, ev = perm[:70], perm[70:100], perm[100:]
        gp = make_gp().set_params(n_restarts_optimizer=0).fit(scale(Xall[tr]), Zall[tr, 0])
        mu_c, sd_c = gp.predict(scale(Xall[ca]), return_std=True)
        mu_e, sd_e = gp.predict(scale(Xall[ev]), return_std=True)
        s_c = np.abs(Zall[ca, 0] - mu_c) / sd_c
        s_e = np.abs(Zall[ev, 0] - mu_e) / sd_e
        raw.append([np.mean(s_e <= norm.ppf(0.5 + a / 2)) for a in levels])
        nc = len(s_c)
        q = [np.quantile(s_c, min(1.0, np.ceil((nc + 1) * a) / nc), method="higher") for a in levels]
        conf.append([np.mean(s_e <= qq) for qq in q])
    cov[m] = dict(raw=np.mean(raw, 0).tolist(), raw_sd=np.std(raw, 0).tolist(),
                  conformal=np.mean(conf, 0).tolist(), conformal_sd=np.std(conf, 0).tolist())
out["coverage_levels"] = levels.tolist()
out["coverage"] = cov
print("conformal done", flush=True)

# ---------------------------------------------------------------- 4. Sobol indices (Jansen/Saltelli) on the twin
import materials as mt  # noqa: E402
import optics as op  # noqa: E402

nH0 = complex(mt.get("HfO2").nk(1064.0)[0]); nL0 = complex(mt.get("SiO2").nk(1064.0)[0])


def n_eff(n0, rho):
    e = op.bruggeman(np.asarray(n0) ** 2 * np.ones_like(rho), rho)
    return np.real(np.sqrt(np.asarray(e)))


def center_shift(rhoH, rhoL):
    """First-order stop-band centre shift (nm) of a quarter-wave stack designed for dense films."""
    nH, nL = n_eff(nH0, rhoH), n_eff(nL0, rhoL)
    dH, dL = 1064 / (4 * nH0.real), 1064 / (4 * nL0.real)
    return 1064 * ((nH * dH + nL * dL) / (nH0.real * dH + nL0.real * dL) - 1)


def outputs(Xn):
    X = BOUNDS[:, 0] + Xn * (BOUNDS[:, 1] - BOUNDS[:, 0])
    pS, pH = twins["SiO2"].predict(X), twins["HfO2"].predict(X)
    return {"Density SiO2": pS["rho"], "Density HfO2": pH["rho"],
            "Roughness source Ω SiO2": np.log(pS["omega"]), "Roughness source Ω HfO2": np.log(pH["omega"]),
            "Stop-band shift": center_shift(pH["rho"], pS["rho"])}


N, d = 16384, 4
A = rng.random((N, d)); B = rng.random((N, d))
fA, fB = outputs(A), outputs(B)
S1, ST = {}, {}
for k in fA:
    mu = np.mean(np.concatenate([fA[k], fB[k]]))
    var = np.var(np.concatenate([fA[k], fB[k]]))
    fAk, fBk = fA[k] - mu, fB[k] - mu  # centring removes the large-mean bias of the S1 estimator
    S1[k], ST[k] = [], []
    for i in range(d):
        ABi = A.copy(); ABi[:, i] = B[:, i]
        fABi = outputs(ABi)[k] - mu
        S1[k].append(float(np.mean(fBk * (fABi - fAk)) / var))
        ST[k].append(float(0.5 * np.mean((fAk - fABi) ** 2) / var))
out["sobol"] = dict(S1=S1, ST=ST)
print("sobol done", flush=True)
json.dump(out, open("analyses.json", "w"))
print("saved analyses.json")
