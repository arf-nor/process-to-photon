"""Physics validation of the optics + growth modules. Run: python3 test_physics.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import jax
import jax.numpy as jnp
import tmm  # independent reference implementation (S. Byrnes)

import optics as op
import growth as gr

rng = np.random.default_rng(1)
results = []


def check(name, ok, detail):
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# 1. TMM vs independent reference, absorbing stack, oblique, s and p
worst = 0.0
for trial in range(20):
    L = rng.integers(1, 8)
    n = np.concatenate([[1.0], rng.uniform(1.3, 2.6, L) + 1j * rng.uniform(0, 0.3, L),
                        [rng.uniform(1.4, 3.5) + 1j * rng.uniform(0, 1.0)]])
    d = rng.uniform(20, 300, L)
    wl = rng.uniform(300, 1500)
    th = rng.uniform(0, 1.3)
    for pol in "sp":
        ours = op.solve(n, d, wl, th, pol)
        ref = tmm.coh_tmm(pol, list(n), [np.inf, *d, np.inf], th, wl)
        worst = max(worst, abs(float(ours["R"]) - ref["R"]), abs(float(ours["T"]) - ref["T"]))
check("TMM vs tmm package (20 random absorbing stacks, s+p, oblique)", worst < 1e-10,
      f"max |dR|,|dT| = {worst:.2e}")

# 2. Energy conservation for a lossless stack
n = np.array([1.0, 2.1, 1.46, 2.1, 1.46, 1.52])
d = np.array([120.0, 180.0, 95.0, 210.0])
err = max(abs(float(op.solve(n, d, 633.0, th, p)["A"])) for th in (0, 0.5, 1.2) for p in "sp")
check("Energy conservation R+T=1 (lossless)", err < 1e-12, f"max |1-R-T| = {err:.2e}")

# 3. Quarter-wave mirror (HL)^N H: analytic peak reflectance
nH, nL, ns, N, wl0 = 2.1, 1.46, 1.52, 8, 1064.0
layers = [nH, nL] * N + [nH]
n = np.array([1.0, *layers, ns])
d = np.array([wl0 / (4 * x) for x in layers])
Y = (nH / nL) ** (2 * N) * nH**2 / ns
R_an = ((1 - Y) / (1 + Y)) ** 2
R_num = float(op.solve(n, d, wl0)["R"])
check("Quarter-wave stack peak R vs analytic", abs(R_num - R_an) < 1e-12,
      f"R = {R_num:.12f}, analytic {R_an:.12f}")

# 4. Field at top interface equals 1 + r (s-pol continuity)
s = op.solve(n, d, 900.0, 0.4, "s")
check("Interface field E_0 = 1 + r", abs(complex(s["E"][0]) - (1 + complex(s["r"]))) < 1e-12, "ok")

# 5. Nevot-Croce single interface: R_rough = R exp(-4 kz0 kz1 sigma^2)
n1, sig, wl, th = 1.5, 3.0, 400.0, 0.3
n2 = np.array([1.0, n1])
R0 = float(op.solve(n2, np.array([]), wl, th)["R"])
Rr = float(op.solve(n2, np.array([]), wl, th, sigma=jnp.array([sig]))["R"])
kz0 = 2 * np.pi / wl * np.cos(th)
kz1 = 2 * np.pi / wl * np.sqrt(n1**2 - np.sin(th) ** 2)
check("Nevot-Croce single interface", abs(Rr / R0 - np.exp(-4 * kz0 * kz1 * sig**2)) < 1e-12,
      f"ratio {Rr / R0:.6f}")

# 6. Bruggeman EMA: limits and equation residual
em = (2.1 + 0.01j) ** 2
ok = abs(complex(op.bruggeman(em, 1.0)) - em) < 1e-12 and abs(complex(op.bruggeman(em, 0.0)) - 1) < 1e-12
e = complex(op.bruggeman(em, 0.8))
res = 0.8 * (em - e) / (em + 2 * e) + 0.2 * (1 - e) / (1 + 2 * e)
check("Bruggeman limits + residual", ok and abs(res) < 1e-12, f"n_eff(rho=0.8) = {np.sqrt(e):.4f}")


# 7. TIS of one rough interface -> Davies limit R (4 pi sigma / lambda)^2
def single_psd(A, B, C):
    return lambda fx, fy: jnp.array([[gr.psd_abc(jnp.sqrt(fx**2 + fy**2), A, B, C)]])


sig, wl = 1.0, 633.0
A, B, C = gr.abc_from_sigma(sig, 40000.0, C=3.0)   # 40 um correlation length
n2 = np.array([1.0, 1.52])
T_num = float(op.tis(n2, np.array([]), wl, 0.0, single_psd(A, B, C), n_theta=1500, n_phi=8,
                     theta_max=0.6))
T_dav = float(op.solve(n2, np.array([]), wl)["R"]) * (4 * np.pi * sig / wl) ** 2
check("Single-interface TIS -> Davies limit", abs(T_num / T_dav - 1) < 0.01,
      f"TIS = {T_num:.4e}, Davies {T_dav:.4e}, ratio {T_num / T_dav:.4f}")

# 8. Fully replicated multilayer -> TIS = R_stack (4 pi sigma / lambda)^2
nH, nL, ns, N, wl0 = 2.1, 1.46, 1.52, 4, 1064.0
layers = [nH, nL] * N + [nH]
n = np.array([1.0, *layers, ns])
d = np.array([wl0 / (4 * x) for x in layers])
Lc = len(layers)
A, B, C = gr.abc_from_sigma(sig, 60000.0, C=3.0)
pm = lambda fx, fy: gr.stack_psd_matrix(jnp.sqrt(fx**2 + fy**2), d, jnp.full(Lc, 1e-12),
                                        jnp.full(Lc, 2.0), jnp.full(Lc, 1e-12),
                                        gr.psd_abc(jnp.sqrt(fx**2 + fy**2), A, B, C))
T_num = float(op.tis(n, d, wl0, 0.0, pm, n_theta=1500, n_phi=8, theta_max=0.6))
T_ref = float(op.solve(n, d, wl0)["R"]) * (4 * np.pi * sig / wl0) ** 2
check("Replicated multilayer TIS -> R (4 pi sigma/lambda)^2", abs(T_num / T_ref - 1) < 0.01,
      f"ratio {T_num / T_ref:.4f}")

# 9. Growth model limits
f = jnp.array(1e-3)
for dd, expect_name in ((0.01, "Omega*d"), (1e6, "Omega/(2 nu q^n)")):
    P = gr.stack_psd_matrix(f, jnp.array([dd]), jnp.array([5.0]), jnp.array([2.0]),
                            jnp.array([0.02]), 0.0)
    q = 2 * np.pi * 1e-3
    expect = 0.02 * dd if dd < 1 else 0.02 / (2 * 5.0 * q**2)
    check(f"Growth model limit {expect_name}", abs(float(P[0, 0]) / expect - 1) < 1e-3,
          f"{float(P[0, 0]):.4e} vs {expect:.4e}")

# 10. Autodiff gradient vs finite difference
n = np.array([1.0, 2.1 + 0.001j, 1.46, 2.1 + 0.001j, 1.52])
d0 = jnp.array([120.0, 180.0, 95.0])
g = jax.grad(lambda dd: op.solve(n, dd, 633.0, 0.3, "p")["R"])(d0)
h = 1e-5
fd = np.array([(float(op.solve(n, d0.at[i].add(h), 633.0, 0.3, "p")["R"]) -
                float(op.solve(n, d0.at[i].add(-h), 633.0, 0.3, "p")["R"])) / (2 * h) for i in range(3)])
check("Autodiff dR/dd vs finite difference", np.max(np.abs(np.array(g) - fd)) < 1e-8,
      f"max diff {np.max(np.abs(np.array(g) - fd)):.1e}")

print(f"\n{sum(r[1] for r in results)}/{len(results)} checks passed")
