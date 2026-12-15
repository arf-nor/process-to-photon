"""Process -> microstructure study with exact (uncapped) KMC, and Stearns-model fits.
Lattice units: length a, PSD a^4.  Writes process_study.json."""
import json
import sys
import time

import numpy as np

import analysis as an

L, ML, SNAPS = 96, 60, 12
base = dict(L=L, H=500, ml=ML, snaps=SNAPS, E0=0.2, Eb=0.4, F=1.0)
cases = {
    "T300": dict(T=300),
    "T350": dict(T=350),
    "T400": dict(T=400),
    "ion300eV_r0.3": dict(T=300, ionratio=0.3, Eion=300),
    "ion300eV_r1.0": dict(T=300, ionratio=1.0, Eion=300),
    "ion300eV_r2.0": dict(T=300, ionratio=2.0, Eion=300),
    "ion100eV_r1.0": dict(T=300, ionratio=1.0, Eion=100),
    "ion500eV_r1.0": dict(T=300, ionratio=1.0, Eion=500),
    "dep30deg": dict(T=300, thdep=30, phidep=0),
    "dep60deg": dict(T=300, thdep=60, phidep=0),
}
only = sys.argv[1:] or list(cases)
out = {}
for name in only:
    t0 = time.time()
    rows = an.run(f"runs/{name}", **base, **cases[name], seed=7)
    hs = an.heightmaps(f"runs/{name}", L)
    fs, ps, ds = [], [], []
    for row, h in zip(rows, hs):
        if row[0] < 10:  # skip the first thin snapshots (substrate transient)
            continue
        f, p = an.radial_psd(h)
        fs.append(f); ps.append(p); ds.append(row[1])
    fit = an.fit_stearns(fs, ps, ds)
    out[name] = dict(params=cases[name], rho=float(rows[-1, 3]), sigma=float(rows[-1, 2]),
                     mean_h=float(rows[-1, 1]), **{k: float(v) for k, v in fit.items()},
                     seconds=round(time.time() - t0, 1))
    print(name, out[name], flush=True)
    json.dump(out, open(f"process_study_{'_'.join(only) if sys.argv[1:] else 'all'}.json", "w"), indent=1)
