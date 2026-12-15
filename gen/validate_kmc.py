"""Independent check of final co-designs: every layer's density is recomputed with the calibrated
KMC itself (not the twin) for the layer's own recipe, and the spectrum is recomputed."""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import json
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, ROOT + "/kmc")
import analysis as an  # noqa: E402

TM = 3031.0 / 1986.0
MAT = {"SiO2": dict(E0=0.40, Eb=0.30), "HfO2": dict(E0=0.40 * TM, Eb=0.30 * TM)}
COMMON = dict(L=64, H=700, ml=90, snaps=9, ntr=5, pext=1.0, F=1.0, T=323)
METHODS = ["Ideal design, built by e-beam", "Co-design, multi-start gradient", "MeanFlow 1-step",
           "MeanFlow 1-step + robust guidance"]


def kmc_rho(job):
    mat, ep, th, seed = job
    kw = dict(COMMON, E0=MAT[mat]["E0"], Eb=MAT[mat]["Eb"], seed=seed)
    if ep > 0.5:
        kw.update(Eion=300.0, ionratio=ep / 300.0)
    if th > 0.5:
        kw.update(thdep=th, phidep=-1)
    rows = an.run(ROOT + f"/gen/vruns/{mat}_{ep:.2f}_{th:.2f}_{seed}", **kw)
    return job, float(rows[rows[:, 0] >= 60, 5].mean())


if __name__ == "__main__":
    import os
    os.makedirs(ROOT + "/gen/vruns", exist_ok=True)
    sys.path.insert(0, ROOT + "/gen")
    E = json.load(open(ROOT + "/gen/evaluate.json"))
    import forward as fw
    import jax.numpy as jnp
    jobs = set()
    designs = {}
    for task, res in E["results"].items():
        for m in METHODS:
            d, ep, th = (np.array(a) for a in fw.decode(jnp.asarray(res[m]["u"])))
            designs[(task, m)] = (d, np.round(ep, 2), np.round(th, 2))
            for i in range(fw.L):
                if d[i] >= 1.0:
                    mat = "HfO2" if fw.MATS[i] == 1 else "SiO2"
                    for s in (1, 2):
                        jobs.add((mat, float(np.round(ep[i], 2)), float(np.round(th[i], 2)), s))
    jobs = sorted(jobs)
    print(len(jobs), "KMC runs", flush=True)
    rho = {}
    with Pool(2) as p:
        for k, (job, r) in enumerate(p.imap_unordered(kmc_rho, jobs)):
            rho[job] = r
            if k % 20 == 0:
                print(k, flush=True)
    out = {}
    for (task, m), (d, ep, th) in designs.items():
        Rt = np.zeros(len(fw.WLS)); msk = np.zeros(len(fw.WLS))
        from evaluate_tasks import TASKS
        for a, b, v in TASKS[task]:
            s = (fw.WLS >= a) & (fw.WLS <= b); Rt[s] = v; msk[s] = 1
        r_kmc = np.ones(fw.L)
        r_twin = np.array(fw.density(jnp.asarray(ep), jnp.asarray(th)))
        for i in range(fw.L):
            if d[i] >= 1.0:
                mat = "HfO2" if fw.MATS[i] == 1 else "SiO2"
                r_kmc[i] = np.mean([rho[(mat, float(ep[i]), float(th[i]), s)] for s in (1, 2)])
            else:
                r_kmc[i] = r_twin[i]
        R_kmc = np.array(fw.spectrum_phys(jnp.asarray(d), jnp.asarray(r_kmc)))
        R_tw = np.array(fw.spectrum_phys(jnp.asarray(d), jnp.asarray(r_twin)))
        e = lambda R: float(np.sqrt(np.sum(msk * (R - Rt) ** 2) / msk.sum()))
        out[f"{task}|{m}"] = dict(err_twin=e(R_tw), err_kmc=e(R_kmc), R_kmc=R_kmc.tolist(),
                                  rho_twin=r_twin.tolist(), rho_kmc=r_kmc.tolist(), d=d.tolist())
        print(task, m, round(e(R_tw), 4), round(e(R_kmc), 4), flush=True)
    json.dump(out, open(ROOT + "/gen/validate_kmc.json", "w"))
    print("saved")
