"""Label process points with the calibrated KMC (SiO2 and HfO2), in parallel.
Process vector p = (T [K], E_ion [eV], ion-to-atom ratio, deposition angle [deg]).
Writes one JSON line per (material, point) to dataset.jsonl (resumable)."""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.stats import qmc

sys.path.insert(0, ROOT + "/kmc")
import analysis as an  # noqa: E402

TM = 3031.0 / 1986.0
MAT = {"SiO2": dict(E0=0.40, Eb=0.30), "HfO2": dict(E0=0.40 * TM, Eb=0.30 * TM)}
BOUNDS = np.array([[300, 473], [100, 500], [0.0, 0.4], [0.0, 45.0]])
COMMON = dict(L=64, H=700, ml=90, snaps=9, ntr=5, pext=1.0, F=1.0)
OUT = ROOT + "/twin/dataset.jsonl"


def points():
    pool = qmc.scale(qmc.Sobol(4, scramble=True, seed=11).random(128)[:100], BOUNDS[:, 0], BOUNDS[:, 1])
    test = qmc.scale(np.random.default_rng(99).random((30, 4)), BOUNDS[:, 0], BOUNDS[:, 1])
    return [("pool", i, p) for i, p in enumerate(pool)] + [("test", i, p) for i, p in enumerate(test)]


def label(job):
    split, i, p, mat = job
    T, E, r, th = p
    tag = ROOT + f"/twin/runs/{mat}_{split}_{i}"
    kw = dict(COMMON, T=T, E0=MAT[mat]["E0"], Eb=MAT[mat]["Eb"], seed=1000 + i)
    if r > 1e-4:
        kw.update(Eion=E, ionratio=r)
    if th > 0.1:
        kw.update(thdep=th, phidep=-1)
    rows = an.run(tag, **kw)
    hs = an.heightmaps(tag, COMMON["L"])
    fs, ps, ds = [], [], []
    for row, h in zip(rows, hs):
        if row[0] >= 10:
            f, pp = an.radial_psd(h)
            fs.append(f); ps.append(pp); ds.append(row[1])
    fit = an.fit_stearns(fs, ps, ds, n_fixed=3.0)
    for f_ in os.listdir(os.path.dirname(tag)):
        if f_.startswith(os.path.basename(tag) + "_ml"):
            os.remove(os.path.join(os.path.dirname(tag), f_))
    return dict(split=split, i=i, mat=mat, T=T, E=E, ratio=r, theta=th,
                rho=float(rows[rows[:, 0] >= 60, 5].mean()), sigma=float(rows[-1, 2]),
                nu=float(fit["nu"]), omega=float(fit["omega"]), fit_err=float(fit["rms_log_error"]),
                kmc_seconds=float(rows[-1, 4]))


if __name__ == "__main__":
    os.makedirs(ROOT + "/twin/runs", exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            d = json.loads(l); done.add((d["split"], d["i"], d["mat"]))
    jobs = [(s, i, p, m) for s, i, p in points() for m in MAT if (s, i, m) not in done]
    # cheap jobs first so results accumulate steadily
    jobs.sort(key=lambda j: j[2][0])
    with Pool(2) as pool, open(OUT, "a") as fh:
        for res in pool.imap_unordered(label, jobs):
            fh.write(json.dumps(res) + "\n"); fh.flush()
