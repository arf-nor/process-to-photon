"""Full process-to-photon chain:
   deposition process -> KMC (calibrated) -> linear growth model (nu, n, Omega) and
   packing density -> effective indices + interface PSDs -> R, A, TIS of a
   1064 nm HfO2/SiO2 mirror.

Calibration (see README):
  SiO2 : E0 = 0.40 eV, Eb = 0.30 eV, transient mobility ntr = 5, pext = 1.0
         reproduces steady-state packing 0.917 at 50 C (lit. 0.88-0.95) and
         0.983 at 250 C (lit. 0.98-0.99) for e-beam SiO2.
  HfO2 : same transient mobility; barriers scaled by the melting-point ratio
         Tm(HfO2)/Tm(SiO2) = 3031 K / 1986 K (structure-zone scaling).
  Ions : model parameters NOT tuned; densification to rho >= 0.98 occurs at
         ~60 eV per deposited atom, inside the 10-100 eV range reported for SiO2.
"""
import json
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "kmc"))
import analysis as an  # noqa: E402
import growth as gr  # noqa: E402
import materials as mt  # noqa: E402
import optics as op  # noqa: E402

NA = 6.02214076e23
TM_RATIO = 3031.0 / 1986.0
MAT = {
    # molar mass g/mol, bulk density g/cm3 -> lattice constant a (nm) of one formula unit
    "SiO2": dict(M=60.08, rho_bulk=2.20, E0=0.40, Eb=0.30),
    "HfO2": dict(M=210.49, rho_bulk=9.68, E0=0.40 * TM_RATIO, Eb=0.30 * TM_RATIO),
}
for m in MAT.values():
    m["a_nm"] = (m["M"] / m["rho_bulk"] / NA * 1e21) ** (1 / 3)

PROCESSES = {
    "e-beam, 50 C": dict(T=323),
    "e-beam, 250 C": dict(T=523),
    "IAD 50 C, 300 eV, 60 eV/atom": dict(T=323, Eion=300, ionratio=0.2),
    "e-beam 50 C, 30 deg oblique": dict(T=323, thdep=30, phidep=-1),
}
KMC_COMMON = dict(L=64, H=700, ml=120, snaps=12, ntr=5, pext=1.0, F=1.0)


def kmc_material(mat, proc, seeds=(1, 2, 3)):
    p = MAT[mat]
    fs, ps, ds, rhos, sigs = [], [], [], [], []
    for sd in seeds:
        tag = f"runs/chain_{mat}_{abs(hash(str(proc))) % 10**6}_{sd}"
        rows = an.run(os.path.join("kmc", tag), **KMC_COMMON, E0=p["E0"], Eb=p["Eb"], seed=sd, **proc)
        for row, h in zip(rows, an.heightmaps(os.path.join("kmc", tag), KMC_COMMON["L"])):
            if row[0] < 10:
                continue
            f, pp = an.radial_psd(h)
            fs.append(f); ps.append(pp); ds.append(row[1])
        ss = rows[:, 0] >= 60  # steady-state density in a slab below the surface zone
        rhos.append(rows[ss, 5].mean()); sigs.append(rows[-1, 2])
    fit = an.fit_stearns(fs, ps, ds)
    a = p["a_nm"]
    return dict(rho=float(np.mean(rhos)), rho_sd=float(np.std(rhos)), sigma_a=float(np.mean(sigs)),
                nu_nm=float(fit["nu"] * a ** (fit["n"] - 1)), n=float(fit["n"]),
                omega_nm3=float(fit["omega"] * a**3), fit_rms_log=float(fit["rms_log_error"]))


def mirror(res, N=15, wl0=1064.0, sub_sigma=0.2, sub_corr=2000.0):
    H, L, S = mt.get("HfO2"), mt.get("SiO2"), mt.get("SiO2")

    def n_eff(mat_obj, rho, wl):
        n = complex(mat_obj.nk(wl)[0])
        return complex(op.n_from_eps(op.bruggeman(n * n, rho)))

    seq = ["H", "L"] * N + ["H"]
    rho = {"H": res["HfO2"]["rho"], "L": res["SiO2"]["rho"]}
    obj = {"H": H, "L": L}
    # quarter-wave design with the films' real (process-dependent) index
    d = np.array([wl0 / (4 * n_eff(obj[m], rho[m], wl0).real) for m in seq])

    def stack(wl):
        return np.array([1.0, *[n_eff(obj[m], rho[m], wl) for m in seq], complex(S.nk(wl)[0])])

    wls = np.linspace(850, 1300, 451)
    spec = op.spectrum(np.array([stack(w) for w in wls]), d, wls)
    n0 = stack(wl0)
    sol = op.solve(n0, d, wl0)
    key = {"H": "HfO2", "L": "SiO2"}
    nu = jnp.array([res[key[m]]["nu_nm"] for m in seq])
    nx = jnp.array([res[key[m]]["n"] for m in seq])
    om = jnp.array([res[key[m]]["omega_nm3"] for m in seq])
    A, B, C = gr.abc_from_sigma(sub_sigma, sub_corr, C=3.0)
    pm = lambda fx, fy: gr.stack_psd_matrix(jnp.sqrt(fx**2 + fy**2), d, nu, nx, om,
                                            gr.psd_abc(jnp.sqrt(fx**2 + fy**2), A, B, C))
    T = float(op.tis(n0, d, wl0, 0.0, pm, n_theta=160, n_phi=8))
    # intrinsic-only scatter (perfectly smooth substrate) isolates the film contribution
    pm0 = lambda fx, fy: gr.stack_psd_matrix(jnp.sqrt(fx**2 + fy**2), d, nu, nx, om, 0.0)
    T0 = float(op.tis(n0, d, wl0, 0.0, pm0, n_theta=160, n_phi=8))
    return dict(wls=wls.tolist(), R=np.array(spec["R"]).tolist(), R1064=float(sol["R"]),
                A1064=float(sol["A"]), TIS=T, TIS_films_only=T0, thickness_nm=float(d.sum()),
                nH=n_eff(H, rho["H"], wl0).real, nL=n_eff(L, rho["L"], wl0).real)


if __name__ == "__main__":
    out = {}
    names = [n for i, n in enumerate(PROCESSES) if not sys.argv[1:] or str(i) in sys.argv[1:]]
    for name in names:
        proc = PROCESSES[name]
        res = {m: kmc_material(m, proc) for m in MAT}
        opt = mirror(res)
        out[name] = dict(process=proc, films=res, mirror=opt)
        print(name, json.dumps({m: {k: round(v, 4) for k, v in r.items()} for m, r in res.items()}),
              f"R={opt['R1064']:.6f} A={opt['A1064']:.2e} TIS={opt['TIS'] * 1e6:.2f} ppm "
              f"(films only {opt['TIS_films_only'] * 1e6:.3f} ppm) nH={opt['nH']:.4f} nL={opt['nL']:.4f}",
              flush=True)
        json.dump(out, open(f"chain_results_{'_'.join(sys.argv[1:]) or 'all'}.json", "w"), indent=1)
