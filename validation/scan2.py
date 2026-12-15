import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import sys, itertools
from multiprocessing import Pool
sys.path.insert(0, ROOT + "/kmc"); import analysis as an
def job(c):
    lw, pext, a = c
    kw = dict(L=48, H=900, ml=100, snaps=10, ntr=5, pext=pext, lw=lw, F=1.0, T=328, E0=0.40, Eb=0.30, seed=5)
    if a > 0: kw.update(thdep=a, phidep=0)
    rows = an.run(f"runs/s2_{lw}_{pext}_{a}", **kw)
    return (lw, pext, a, float(rows[rows[:, 0] >= 50, 5].mean()))
LW = [0, 4, 10, 25, 60]; PE = [0.0, 1.0]
res = Pool(2).map(job, list(itertools.product(LW, PE, [0, 45, 65, 85])))
exp = {0: 1, 45: 0.936, 65: 0.81, 85: 0.663}
for lw, pe in itertools.product(LW, PE):
    r = {a: v for l, p, a, v in res if l == lw and p == pe}
    print(lw, pe, " ".join(f"{a}:{r[a]:.3f}({r[a]/r[0]:.2f}/{exp[a]})" for a in (0, 45, 65, 85)))
