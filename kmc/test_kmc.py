"""KMC validation. Run: python3 test_kmc.py (after process_study.py)."""
import glob
import json

import numpy as np
from scipy import ndimage

import analysis as an

out = []


def check(name, ok, detail):
    out.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


# 1. Random deposition: Poisson statistics sigma^2 = <h>
r = an.run("runs/t_rd", L=128, H=300, ml=100, snaps=4, rd=1, seed=5)
err = np.max(np.abs(r[:, 2] ** 2 / r[:, 1] - 1))
check("Random deposition sigma^2 = <h> (Poisson)", err < 0.03, f"max rel. error {err:.3f}")

# 2. Submonolayer nucleation: N ~ (D/F)^-chi, chi -> 1/3 (irreversible, i = 1)
kB, T, Eb = 8.617333262e-5, 300, 0.5
D = 1e13 * np.exp(-Eb / (kB * T)) / 6
xs, ys = [], []
for F in [1.0, 0.1, 0.01, 0.001]:
    Ns = []
    for s in range(3):
        an.run("runs/t_nuc", L=256, H=8, ml=0.1, snaps=1, T=T, E0=0.0, Eb=Eb, F=F, seed=10 + s)
        h = an.heightmaps("runs/t_nuc", 256)[-1]
        lab, _ = ndimage.label(h >= 1, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
        Ns.append((np.bincount(lab.ravel())[1:] >= 2).sum() / 256**2)
    xs.append(np.log(D / F)); ys.append(np.log(np.mean(Ns)))
chi = -np.polyfit(xs, ys, 1)[0]
check("Island-density exponent (theory 1/3; ~0.30 at coverage 0.1)", 0.27 < chi < 0.36, f"chi = {chi:.3f}")

# 3. Physical trends from the process study
ps = {}
for f in glob.glob("process_study_*.json"):
    ps.update(json.load(open(f)))
rho = {k: v["rho"] for k, v in ps.items()}
check("Density rises with substrate temperature", rho["T300"] < rho["T350"] <= rho["T400"] + 0.02,
      f"{rho['T300']:.3f} < {rho['T350']:.3f} ~ {rho['T400']:.3f}")
check("Density rises with ion-to-atom ratio (300 eV)",
      rho["T300"] < rho["ion300eV_r0.3"] < rho["ion300eV_r1.0"] < rho["ion300eV_r2.0"],
      ", ".join(f"{rho[k]:.3f}" for k in ("T300", "ion300eV_r0.3", "ion300eV_r1.0", "ion300eV_r2.0")))
check("Density rises with ion energy (ratio 1)",
      rho["ion100eV_r1.0"] < rho["ion300eV_r1.0"] < rho["ion500eV_r1.0"],
      ", ".join(f"{rho[k]:.3f}" for k in ("ion100eV_r1.0", "ion300eV_r1.0", "ion500eV_r1.0")))
check("Density falls with deposition angle (shadowing)", rho["T300"] > rho["dep30deg"] > rho["dep60deg"],
      f"{rho['T300']:.3f} > {rho['dep30deg']:.3f} > {rho['dep60deg']:.3f}")
print(f"\n{sum(o[1] for o in out)}/{len(out)} checks passed")
