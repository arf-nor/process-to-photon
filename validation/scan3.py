import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import sys, itertools, json
from multiprocessing import Pool
sys.path.insert(0, ROOT + "/kmc"); import analysis as an
def job(c):
    f, a, seed = c
    kw = dict(L=64, H=900, ml=120, snaps=12, ntr=5, pext=1.0, F=1.0, T=328, E0=0.40, Eb=0.30, seed=seed, fscat=f)
    if a > 0: kw.update(thdep=a, phidep=0)
    rows = an.run(f"runs/s3_{f}_{a}_{seed}", **kw)
    return (f, a, seed, float(rows[rows[:, 0] >= 60, 5].mean()))
F = [0.0, 0.5, 0.7, 0.8, 0.9]; A = [0, 25, 45, 55, 65, 75, 85]
res = Pool(2).map(job, list(itertools.product(F, A, [31, 32])))
json.dump(res, open("scan3.json", "w"))
exp = dict(zip(A, [1, 0.958, 0.936, 0.894, 0.81, 0.726, 0.663]))
import numpy as np
for f in F:
    r = {a: np.mean([v for ff, aa, s, v in res if ff == f and aa == a]) for a in A}
    print(f, "rho0=%.3f" % r[0], " ".join(f"{a}:{r[a]/r[0]:.2f}/{exp[a]}" for a in A))
