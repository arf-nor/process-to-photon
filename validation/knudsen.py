import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import json, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, ROOT + "/kmc"); import analysis as an
kB = 1.380649e-23; d = 3.6e-10; T = 300.0
lam = lambda p: kB * T / (np.sqrt(2) * np.pi * d ** 2 * p)          # m, p in Pa
EXPS = {"SiO2 low vacuum (Materials 2025)": (1.5e-2, 0.80), "HfO2 (Tokas et al.)": (1.0e-2, 0.45)}
fs = {k: float(1 - np.exp(-D / lam(p))) for k, (p, D) in EXPS.items()}
print({k: (lam(p), fs[k]) for k, (p, D) in EXPS.items()})
TM = 3031 / 1986
def job(c):
    m, T_, a, f, seed = c
    E0, Eb = (0.40, 0.30) if m == "SiO2" else (0.40 * TM, 0.30 * TM)
    kw = dict(L=64, H=900, ml=120, snaps=12, ntr=5, pext=1.0, F=1.0, T=T_, E0=E0, Eb=Eb, seed=seed, fscat=f)
    if a > 0: kw.update(thdep=a, phidep=0)
    rows = an.run(f"runs/kn_{m}_{a}_{f:.2f}_{seed}", **kw)
    return dict(mat=m, angle=a, fscat=f, seed=seed, rho=float(rows[rows[:, 0] >= 60, 5].mean()))
fS = fs["SiO2 low vacuum (Materials 2025)"]; fH = fs["HfO2 (Tokas et al.)"]
jobs = [("SiO2", 328, a, fS, s) for a in (0, 25, 45, 55, 65, 75, 85) for s in (51, 52, 53)] + \
       [("HfO2", 473, a, fH, s) for a in (0, 40, 57, 68, 80) for s in (51, 52, 53)]
res = Pool(2).map(job, jobs)
json.dump(dict(fscat=fs, runs=res), open("knudsen.json", "w"), indent=1)
for m in ("SiO2", "HfO2"):
    r = {}
    for x in res:
        if x["mat"] == m: r.setdefault(x["angle"], []).append(x["rho"])
    print(m, {a: round(np.mean(v) / np.mean(r[0]), 3) for a, v in r.items()}, "rho0", round(np.mean(r[0]), 3))
