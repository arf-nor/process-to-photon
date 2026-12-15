"""Calibration checks of the KMC against published SiO2 data (steady-state slab density).
Targets: e-beam SiO2 packing density 0.88-0.95 at 50 C and 0.98-0.99 at 250 C;
ion-assisted SiO2 dense (rho >= 0.98) at 10-100 eV per deposited atom.
Run: python3 test_calibration.py   (about 5 minutes on 2 cores)"""
import numpy as np

import analysis as an

SIO2 = dict(L=64, H=600, ml=120, snaps=6, E0=0.4, Eb=0.3, ntr=5, pext=1.0)


def rho_ss(**kw):
    rows = an.run("runs/calib", **SIO2, **kw)
    return rows[rows[:, 0] >= 60, 5].mean()


ok_all = True
r50 = np.mean([rho_ss(T=323, seed=s) for s in (1, 2)])
ok = 0.88 <= r50 <= 0.95; ok_all &= ok
print(f"[{'PASS' if ok else 'FAIL'}] SiO2 e-beam 50 C: rho = {r50:.3f} (literature 0.88-0.95)")
r250 = rho_ss(T=523, seed=1)
ok = 0.975 <= r250 <= 0.995; ok_all &= ok
print(f"[{'PASS' if ok else 'FAIL'}] SiO2 e-beam 250 C: rho = {r250:.3f} (literature 0.98-0.99)")
eps = [10, 30, 60, 100]
rs = [rho_ss(T=323, Eion=300, ionratio=e / 300, seed=1) for e in eps]
crit = next((e for e, r in zip(eps, rs) if r >= 0.98), None)
ok = crit is not None and 10 <= crit <= 100; ok_all &= ok
print(f"[{'PASS' if ok else 'FAIL'}] Ion densification threshold: rho >= 0.98 at {crit} eV/atom "
      f"(literature 10-100 eV); rho = {', '.join(f'{r:.3f}' for r in rs)}")
print("all passed" if ok_all else "some failed")
