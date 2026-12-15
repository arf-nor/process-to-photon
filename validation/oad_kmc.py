"""KMC at the conditions of published oblique-angle deposition (OAD) experiments, fixed azimuth."""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import json, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, ROOT + "/kmc"); import analysis as an
TM = 3031.0 / 1986.0
CASES = [("SiO2", 328.0, a) for a in (0, 25, 45, 55, 65, 75, 85)] + \
        [("HfO2", 473.0, a) for a in (0, 40, 57, 68, 80)]
MAT = {"SiO2": (0.40, 0.30), "HfO2": (0.40 * TM, 0.30 * TM)}
def job(c):
    m, T, a, seed = c
    kw = dict(L=64, H=900, ml=120, snaps=12, ntr=5, pext=1.0, F=1.0, T=T,
              E0=MAT[m][0], Eb=MAT[m][1], seed=seed)
    if a > 0: kw.update(thdep=a, phidep=0)
    rows = an.run(f"runs/{m}_{a}_{seed}", **kw)
    return dict(mat=m, T=T, angle=a, seed=seed, rho=float(rows[rows[:, 0] >= 60, 5].mean()))
if __name__ == "__main__":
    jobs = [(m, T, a, s) for m, T, a in CASES for s in (21, 22, 23)]
    with Pool(2) as p: res = p.map(job, jobs)
    json.dump(res, open("oad_kmc.json", "w"), indent=1)
    for r in res: print(r)
