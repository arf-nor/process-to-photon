"""Bootstrap confidence intervals: (i) test-set density RMSE (resampling test points);
(ii) total Sobol indices (refitting the twin on bootstrap resamples of the training pool)."""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import json, sys
import numpy as np
sys.path.insert(0, ROOT + "")
from twin import BOUNDS, Twin, load
import analyses_helpers as ah   # center_shift
rng = np.random.default_rng(7); data = load(); out = {}
A0 = json.load(open("analyses.json"))
for m in ("SiO2", "HfO2"):
    t = A0[f"test_{m}"]; r = np.array(t["rho_pred"]) - np.array(t["rho_true"])
    bs = [np.sqrt(np.mean(rng.choice(r, len(r)) ** 2)) for _ in range(4000)]
    out[f"rmse_{m}"] = [float(np.sqrt(np.mean(r ** 2))), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    lo = np.array(t["om_pred"]); tr = np.array(t["om_true"]); e = np.log(lo) - np.log(tr)
    bs = [np.sqrt(np.mean(rng.choice(e, len(e)) ** 2)) for _ in range(4000)]
    out[f"rmse_logomega_{m}"] = [float(np.sqrt(np.mean(e ** 2))), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
print(out, flush=True)
N, d, B = 4096, 4, 20
STs = {k: [] for k in ("Density SiO2", "Density HfO2", "Roughness source SiO2", "Roughness source HfO2", "Stop-band shift")}
for b in range(B):
    tw = {}
    for m in ("SiO2", "HfO2"):
        X, Y = data[(m, "pool")]; idx = rng.integers(0, len(X), len(X))
        tw[m] = Twin(X[idx], Y[idx], seed=b)
    def outputs(Xn):
        X = BOUNDS[:, 0] + Xn * (BOUNDS[:, 1] - BOUNDS[:, 0])
        pS, pH = tw["SiO2"].predict(X), tw["HfO2"].predict(X)
        return {"Density SiO2": pS["rho"], "Density HfO2": pH["rho"], "Roughness source SiO2": np.log(pS["omega"]),
                "Roughness source HfO2": np.log(pH["omega"]), "Stop-band shift": ah.center_shift(pH["rho"], pS["rho"])}
    Am = rng.random((N, d)); Bm = rng.random((N, d)); fA = outputs(Am); fB = outputs(Bm)
    fAB = [outputs(np.where(np.arange(d) == i, Bm, Am)) for i in range(d)]
    for k in STs:
        v = np.var(np.concatenate([fA[k], fB[k]]))
        STs[k].append([float(0.5 * np.mean((fA[k] - fAB[i][k]) ** 2) / v) for i in range(d)])
    print("boot", b, flush=True)
out["ST_boot"] = {k: dict(mean=np.mean(v, 0).tolist(), lo=np.percentile(v, 2.5, 0).tolist(),
                          hi=np.percentile(v, 97.5, 0).tolist()) for k, v in STs.items()}
json.dump(out, open("bootstrap.json", "w"), indent=1)
for k, v in out["ST_boot"].items(): print(k, np.round(v["lo"], 3), np.round(v["hi"], 3))
