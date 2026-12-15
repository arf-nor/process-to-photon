import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import sys, itertools, json
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, ROOT + "/kmc"); import analysis as an
def job(c):
    f, lw, a, seed = c
    kw = dict(L=64, H=900, ml=120, snaps=12, ntr=5, pext=1.0, lw=lw, F=1.0, T=328, E0=0.40, Eb=0.30, seed=seed, fscat=f)
    if a > 0: kw.update(thdep=a, phidep=0)
    rows = an.run(f"runs/s4_{f}_{lw}_{a}_{seed}", **kw)
    return (f, lw, a, seed, float(rows[rows[:, 0] >= 60, 5].mean()))
A = [0, 45, 65, 85]
res = Pool(2).map(job, list(itertools.product([0.0, 0.8], [0, 30, 150], A, [41])))
exp = dict(zip(A, [1, 0.936, 0.81, 0.663]))
for f, lw in itertools.product([0.0, 0.8], [0, 30, 150]):
    r = {a: v for ff, l, a, s, v in res if ff == f and l == lw}
    print(f, lw, "rho0=%.3f" % r[0], " ".join(f"{a}:{r[a]/r[0]:.2f}/{exp[a]}" for a in A))
