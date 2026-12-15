"""Process-aware fixed-recipe baseline: thicknesses optimised with the film densities a single,
fixed process produces (what a practising designer does with measured film indices)."""
import json, time
import numpy as np, jax, jax.numpy as jnp, optax
import forward as fw
from evaluate_tasks import TASKS

def target(task):
    R = np.zeros(len(fw.WLS)); m = np.zeros(len(fw.WLS))
    for a, b, v in TASKS[task]:
        sel = (fw.WLS >= a) & (fw.WLS <= b); R[sel] = v; m[sel] = 1
    return jnp.asarray(R), jnp.asarray(m)

def err(R, Rt, m): return jnp.sqrt(jnp.sum(m * (R - Rt) ** 2) / jnp.sum(m))

def optimise(w0, obj, steps=300, lr=0.05):
    opt = optax.adam(lr)
    @jax.jit
    def run(w):
        st = opt.init(w)
        def body(c, _):
            w, st = c; g = jax.grad(obj)(w); upd, st = opt.update(g, st, w)
            return (optax.apply_updates(w, upd), st), None
        (w, _), _ = jax.lax.scan(body, (w, st), None, length=steps); return w
    return jax.vmap(run)(w0)

rng = np.random.default_rng(0); out = {}
recipes = {"e-beam (Ep=0, normal)": (0.0, 0.0), "full IAD (Ep=120 eV)": (fw.EP_MAX, 0.0),
           "IAD 60 eV": (60.0, 0.0)}
for task in TASKS:
    Rt, m = target(task); out[task] = {}
    for name, (epv, thv) in recipes.items():
        rho = fw.density(jnp.full(fw.L, epv), jnp.full(fw.L, thv))
        obj = lambda w: err(fw.spectrum_phys((jnp.tanh(w) + 1) / 2 * fw.D_MAX, rho), Rt, m) ** 2
        t0 = time.time()
        w = optimise(jnp.asarray(rng.normal(0, 0.8, (64, fw.L))), obj)
        d = (jnp.tanh(w) + 1) / 2 * fw.D_MAX
        e = jax.vmap(lambda dd: err(fw.spectrum_phys(dd, rho), Rt, m))(d)
        j = int(jnp.argmin(e)); dose = float(jnp.sum(epv * d[j]) / 1000)
        out[task][name] = dict(err=float(e[j]), dose=dose, seconds=time.time() - t0,
                               d=np.array(d[j]).tolist(), ep=epv, th=thv)
        print(task, name, round(float(e[j]), 4), round(dose, 1))
json.dump(out, open("fair_baseline.json", "w"), indent=1)
