import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import json, sys, itertools
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, ROOT + "/kmc"); import analysis as an
def job(c):
    ntr, pext, a = c
    kw = dict(L=48, H=900, ml=100, snaps=10, ntr=ntr, pext=pext, F=1.0, T=328, E0=0.40, Eb=0.30, seed=5)
    if a > 0: kw.update(thdep=a, phidep=0)
    rows = an.run(f"runs/scan_{ntr}_{pext}_{a}", **kw)
    return (ntr, pext, a, float(rows[rows[:, 0] >= 50, 5].mean()))
jobs = list(itertools.product([5, 15, 40, 100], [0.0, 1.0], [0, 45, 65, 85]))
with Pool(2) as p: res = p.map(job, jobs)
exp = {0: 1, 45: 0.936, 65: 0.81, 85: 0.663}
for ntr, pext in itertools.product([5, 15, 40, 100], [0.0, 1.0]):
    r = {a: v for n, pe, a, v in res if n == ntr and pe == pext}
    print(ntr, pext, " ".join(f"{a}:{r[a]:.3f}({r[a]/r[0]:.2f}/{exp[a]})" for a in (0, 45, 65, 85)))
