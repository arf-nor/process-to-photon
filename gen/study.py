"""Robustness study for the revised manuscript.

1. Seed statistics: co-design and the best process-aware fixed recipe, 5 independent seeds.
2. Angle-model robustness: density model A = KMC twin (collimated vapour, high vacuum);
   model B = twin density at normal incidence times the measured relative angular trend of
   low-vacuum e-beam SiO2 (Materials 18, 2225 (2025)): r(0, 25, 45 deg) = 1, 0.958, 0.936.
3. Moisture: voids partly or fully filled with water (n = 1.333), three-phase Bruggeman;
   evaluation of dry-optimised designs, and humidity-robust optimisation of both methods.
"""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repository root
import json
import time
import sys

import numpy as np
import jax
import jax.numpy as jnp
import optax

import forward as fw
import meanflow as mf
import pickle
from evaluate_tasks import TASKS

sys.path.insert(0, ROOT + "")
import optics as op  # noqa: E402

EPS_W = 1.333 ** 2
BETA = 1e-7
RECIPES = {"e-beam": 0.0, "IAD 60 eV": 60.0, "IAD 120 eV": 120.0}
SEEDS = [0, 1, 2, 3, 4]
K0, STEPS = 64, 300


def target(task):
    R = np.zeros(len(fw.WLS)); m = np.zeros(len(fw.WLS))
    for a, b, v in TASKS[task]:
        sel = (fw.WLS >= a) & (fw.WLS <= b); R[sel] = v; m[sel] = 1
    return jnp.asarray(R), jnp.asarray(m)


def err(R, Rt, m):
    return jnp.sqrt(jnp.sum(m * (R - Rt) ** 2) / jnp.sum(m))


# ------------------------------------------------------------------ density models
def density_A(ep, th):
    return fw.density(ep, th)


def density_B(ep, th):
    r = jnp.interp(th, jnp.array([0.0, 25.0, 45.0]), jnp.array([1.0, 0.958, 0.936]))
    return fw.density(ep, jnp.zeros_like(th)) * r


DENS = {"A": density_A, "B": density_B}


# ------------------------------------------------------------------ optics with water in the voids
def bruggeman3(eps_m, rho, w):
    """Three-phase Bruggeman: dense material rho, water (1-rho) w, vacuum (1-rho)(1-w)."""
    e0 = op.bruggeman(eps_m, rho, 1.0 + w * (EPS_W - 1.0))     # starting guess
    fs = (rho, (1 - rho) * w, (1 - rho) * (1 - w))
    es = (eps_m, EPS_W + 0j, 1.0 + 0j)

    def f(e):
        return sum(fi * (ei - e) / (ei + 2 * e) for fi, ei in zip(fs, es))

    def df(e):
        return sum(-3 * fi * ei / (ei + 2 * e) ** 2 for fi, ei in zip(fs, es))
    e = e0
    for _ in range(8):
        e = e - f(e) / df(e)
    return e


def spectrum_rho(d, rho, w=0.0):
    n0 = jnp.where(jnp.asarray(fw.MATS)[None, :] == 1, fw.NH[:, None], fw.NL[:, None])
    eps = bruggeman3(n0 * n0, rho[None, :], w)
    n = op.n_from_eps(eps)
    stack = jnp.concatenate([jnp.ones((len(fw.WLS), 1), complex), n, fw.NSUB[:, None]], axis=1)
    return jax.vmap(lambda nn, wl: op.solve(nn, d, wl)["R"])(stack, jnp.asarray(fw.WLS))


def spec_u(u, model, w=0.0):
    d, ep, th = fw.decode(u)
    return spectrum_rho(d, DENS[model](ep, th), w)


# ------------------------------------------------------------------ optimiser
def optimise(w0, obj, steps=STEPS, lr=0.05):
    opt = optax.adam(lr)

    @jax.jit
    def run(w):
        st = opt.init(w)

        def body(c, _):
            w, st = c
            g = jax.grad(obj)(w)
            upd, st = opt.update(g, st, w)
            return (optax.apply_updates(w, upd), st), None
        (w, _), _ = jax.lax.scan(body, (w, st), None, length=steps)
        return w
    return jax.vmap(run)(w0)


WGRID = (0.0, 0.5, 1.0)


def loss(errs, robust):
    """errs: tuple of errors at WGRID; robust uses the mean square over humidity states."""
    if robust:
        return sum(e ** 2 for e in errs) / len(errs)
    return errs[0] ** 2


def codesign(task, model, seed, robust=False):
    Rt, m = target(task)

    def obj(wv):
        u = jnp.tanh(wv)
        ws = WGRID if robust else (0.0,)
        errs = tuple(err(spec_u(u, model, w), Rt, m) for w in ws)
        return loss(errs, robust) + BETA * fw.ion_dose(u)
    rng = np.random.default_rng(1000 + seed)
    t0 = time.time()
    u = jnp.tanh(optimise(jnp.asarray(rng.normal(0, 0.8, (K0, 3 * fw.L))), obj))
    e = jax.vmap(lambda x: obj(jnp.arctanh(jnp.clip(x, -0.999999, 0.999999))))(u)
    j = int(jnp.argmin(e))
    return np.array(u[j]), time.time() - t0


def fixed_recipe(task, model, seed, robust=False):
    Rt, m = target(task)
    best = None
    for name, epv in RECIPES.items():
        rho = DENS[model](jnp.full(fw.L, epv), jnp.zeros(fw.L))

        def obj(wv):
            d = (jnp.tanh(wv) + 1) / 2 * fw.D_MAX
            ws = WGRID if robust else (0.0,)
            return loss(tuple(err(spectrum_rho(d, rho, w), Rt, m) for w in ws), robust)
        rng = np.random.default_rng(2000 + seed)
        wv = optimise(jnp.asarray(rng.normal(0, 0.8, (K0, fw.L))), obj)
        o = jax.vmap(obj)(wv)
        j = int(jnp.argmin(o))
        d = (jnp.tanh(wv[j]) + 1) / 2 * fw.D_MAX
        u = fw.encode(d, jnp.full(fw.L, epv), jnp.zeros(fw.L))
        if best is None or float(o[j]) < best[0]:
            best = (float(o[j]), np.array(u), name)
    return best[1], best[2]


def errors_all_w(u, task, model):
    Rt, m = target(task)
    return {str(w): float(err(spec_u(jnp.asarray(u), model, w), Rt, m)) for w in WGRID}


# ------------------------------------------------------------------ MeanFlow (trained on model A)
ck = pickle.load(open("meanflow.pkl", "rb"))
P32 = jax.tree_util.tree_map(lambda a: jnp.asarray(a).astype(jnp.float32), ck["params"])
gen1 = jax.jit(lambda key, c: mf.sample_one_step(P32, key, c))


def meanflow(task, seed):
    Rt, m = target(task)
    c = jnp.concatenate([Rt * m, m])[None, :].astype(jnp.float32)
    t0 = time.time()
    x = jnp.clip(gen1(jax.random.PRNGKey(100 + seed), jnp.repeat(c, 1024, 0)).astype(jnp.float64), -1, 1)
    e = jax.vmap(lambda u: err(spec_u(u, "A"), Rt, m))(x)
    idx = jnp.argsort(e)[:32]

    def obj(wv):
        u = jnp.tanh(wv)
        return err(spec_u(u, "A"), Rt, m) ** 2 + BETA * fw.ion_dose(u)
    u = jnp.tanh(optimise(jnp.arctanh(jnp.clip(x[idx], -0.999, 0.999)), obj, steps=60, lr=0.03))
    o = jax.vmap(obj)(jnp.arctanh(jnp.clip(u, -0.999999, 0.999999)))
    j = int(jnp.argmin(o))
    return np.array(u[j]), time.time() - t0


if __name__ == "__main__":
    out = {}
    for task in TASKS:
        out[task] = {}
        for model in ("A", "B"):
            rows = []
            for s in SEEDS:
                uc, tc = codesign(task, model, s)
                uf, rec = fixed_recipe(task, model, s)
                row = dict(seed=s, co=errors_all_w(uc, task, model), co_dose=float(fw.ion_dose(jnp.asarray(uc))),
                           co_seconds=tc, fixed=errors_all_w(uf, task, model), fixed_recipe=rec,
                           co_u=uc.tolist(), fixed_u=uf.tolist())
                if model == "A":
                    um, tm = meanflow(task, s)
                    row.update(mf=errors_all_w(um, task, "A"), mf_seconds=tm)
                if s < 2:   # humidity-robust optimisation of both methods
                    ucr, _ = codesign(task, model, s, robust=True)
                    ufr, recr = fixed_recipe(task, model, s, robust=True)
                    row.update(co_rob=errors_all_w(ucr, task, model), fixed_rob=errors_all_w(ufr, task, model),
                               fixed_rob_recipe=recr)
                rows.append(row)
                print(task, model, s, "co %.4f fixed %.4f (%s)" % (row["co"]["0.0"], row["fixed"]["0.0"], rec),
                      ("mf %.4f" % row["mf"]["0.0"]) if "mf" in row else "", flush=True)
                json.dump(out | {task: out[task] | {model: rows}}, open("study.json", "w"))
            out[task][model] = rows
    json.dump(out, open("study.json", "w"))
