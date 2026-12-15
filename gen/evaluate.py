"""Benchmark of generative co-design against ideal-layer and optimisation baselines."""
import json
import pickle
import time

import numpy as np
import jax
import jax.numpy as jnp
import optax

import forward as fw
import meanflow as mf

W = jnp.asarray(fw.WLS)
from evaluate_tasks import TASKS
BETA = 1e-7          # weight of the ion-dose penalty (eV.nm per atom units / 1000)
rng = np.random.default_rng(0)


def target(task):
    R = np.zeros(len(fw.WLS)); m = np.zeros(len(fw.WLS))
    for a, b, v in TASKS[task]:
        sel = (fw.WLS >= a) & (fw.WLS <= b)
        R[sel] = v; m[sel] = 1
    return jnp.asarray(R), jnp.asarray(m)


def err(R, Rt, m):
    return jnp.sqrt(jnp.sum(m * (R - Rt) ** 2) / jnp.sum(m))


# ---------------------------------------------------------------- objective and optimisers
def make_obj(Rt, m, mode):
    def obj(w):
        u = jnp.tanh(w)
        if mode == "dense":       # ideal-layer design: rho = 1, thickness only
            d, _, _ = fw.decode(u)
            R = fw.spectrum_phys(d, jnp.ones(fw.L))
            return err(R, Rt, m) ** 2
        R = fw.spectrum(u)
        return err(R, Rt, m) ** 2 + BETA * fw.ion_dose(u)
    return obj


def make_robust_obj(Rt, m, n_mc=8):
    """Conformal-robust guidance: mean squared error over twin-density draws inside the 90% band."""
    def obj(w, key):
        u = jnp.tanh(w)
        d, ep, th = fw.decode(u)
        sd = fw.density_sd(ep, th) * QL
        z = jax.random.uniform(key, (n_mc, fw.L), minval=-1, maxval=1) * jax.lax.stop_gradient(sd)
        e2 = jax.vmap(lambda zz: err(fw.spectrum(u, zz), Rt, m) ** 2)(z)
        return jnp.mean(e2) + BETA * fw.ion_dose(u)
    return obj


def optimise_robust(w0, obj, steps, lr=0.03):
    opt = optax.adam(lr)

    @jax.jit
    def run(w, key):
        st = opt.init(w)

        def body(c, k):
            w, st = c
            g = jax.grad(obj)(w, k)
            upd, st = opt.update(g, st, w)
            return (optax.apply_updates(w, upd), st), None
        (w, _), _ = jax.lax.scan(body, (w, st), jax.random.split(key, steps))
        return w
    keys = jax.random.split(jax.random.PRNGKey(3), w0.shape[0])
    return jax.vmap(run)(w0, keys)


def optimise(w0, obj, steps, lr=0.05):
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


def atanh_c(u):
    return jnp.arctanh(jnp.clip(u, -0.999, 0.999))


# ---------------------------------------------------------------- conformal quantile of the twin
from twin import load, scale, to_latent  # noqa: E402

data = load()
Q = {}
for mname in ("SiO2", "HfO2"):
    Xt, Yt = data[(mname, "test")]
    Zt = to_latent(Yt)[:, 0]
    xs = jnp.asarray(scale(Xt))
    s = np.abs(Zt - np.array(fw.GP[mname].mean(xs))) / np.array(fw.GP[mname].sd(xs))
    n = len(s)
    Q[mname] = float(np.quantile(s, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher"))
print("conformal 90% quantiles (in sd units):", Q)
QL = jnp.where(jnp.asarray(fw.MATS) == 1, Q["HfO2"], Q["SiO2"])


def robust_errors(u, Rt, m, n=128, key=0):
    """Errors under twin uncertainty: latent density shifts drawn within the conformal 90% band."""
    d, ep, th = fw.decode(u)
    sd = fw.density_sd(ep, th) * QL
    shifts = jax.random.uniform(jax.random.PRNGKey(key), (n, fw.L), minval=-1, maxval=1) * sd
    return jax.vmap(lambda z: err(fw.spectrum(u, z), Rt, m))(shifts)


robust_errors_j = jax.jit(robust_errors, static_argnums=(3, 4))

# ---------------------------------------------------------------- methods
ck = pickle.load(open("meanflow.pkl", "rb"))
P = jax.tree_util.tree_map(jnp.asarray, ck["params"])
P32 = jax.tree_util.tree_map(lambda a: a.astype(jnp.float32), P)
gen1 = jax.jit(lambda key, c: mf.sample_one_step(P32, key, c))
genE = jax.jit(lambda key, c: mf.sample_euler(P32, key, c, 20))
spec_b = jax.jit(jax.vmap(fw.spectrum))
results = {}

for task in TASKS:
    Rt, m = target(task)
    res = {}
    K0, STEPS = 64, 300

    # M0/M1: ideal-layer design (dense films), multi-start
    t0 = time.time()
    w0 = jnp.asarray(rng.normal(0, 0.8, (K0, 3 * fw.L)))
    w = optimise(w0, make_obj(Rt, m, "dense"), STEPS)
    u = jnp.tanh(w)
    d_all = jax.vmap(lambda x: fw.decode(x)[0])(u)
    nominal = jax.vmap(lambda d: err(fw.spectrum_phys(d, jnp.ones(fw.L)), Rt, m))(d_all)
    best = int(jnp.argmin(nominal)); d_best = d_all[best]
    t_dense = time.time() - t0
    for name, epv, thv in (("Ideal design, built by e-beam", 0.0, 0.0), ("Ideal design, built with full IAD", fw.EP_MAX, 0.0)):
        ub = fw.encode(d_best, jnp.full(fw.L, epv), jnp.full(fw.L, thv))
        res[name] = dict(u=np.array(ub).tolist(), err=float(err(fw.spectrum(ub), Rt, m)),
                         err_design=float(nominal[best]), dose=float(fw.ion_dose(ub)), seconds=t_dense,
                         R=np.array(fw.spectrum(ub)).tolist())
    res["Ideal design (as designed)"] = dict(R=np.array(fw.spectrum_phys(d_best, jnp.ones(fw.L))).tolist(),
                                             err=float(nominal[best]))

    # M2: co-design by multi-start gradient optimisation (no generator)
    t0 = time.time()
    w = optimise(jnp.asarray(rng.normal(0, 0.8, (K0, 3 * fw.L))), make_obj(Rt, m, "co"), STEPS)
    u = jnp.tanh(w); R = spec_b(u)
    e = jax.vmap(lambda r: err(r, Rt, m))(R)
    j = int(jnp.argmin(e ** 2 + BETA * jax.vmap(fw.ion_dose)(u)))
    res["Co-design, multi-start gradient"] = dict(u=np.array(u[j]).tolist(), err=float(e[j]), dose=float(fw.ion_dose(u[j])),
                                                  seconds=time.time() - t0, R=np.array(R[j]).tolist())

    # M3: MeanFlow one-step generation + guided refinement + conformal-robust selection
    c = jnp.concatenate([Rt * m, m])[None, :].astype(jnp.float32)
    for label, gen, K in (("MeanFlow 1-step", gen1, 1024), ("Flow matching 20-step", genE, 1024)):
        gen(jax.random.PRNGKey(1), jnp.repeat(c, K, 0)).block_until_ready()  # compile
        t0 = time.time()
        x = jnp.clip(gen(jax.random.PRNGKey(2), jnp.repeat(c, K, 0)).astype(jnp.float64), -1, 1)
        x.block_until_ready(); t_gen = time.time() - t0
        R = spec_b(x)
        e_raw = jax.vmap(lambda r: err(r, Rt, m))(R)
        top = jnp.argsort(e_raw)[:32]
        w = optimise(atanh_c(x[top]), make_obj(Rt, m, "co"), 60, lr=0.03)
        u = jnp.tanh(w); Rr = spec_b(u)
        e = jax.vmap(lambda r: err(r, Rt, m))(Rr)
        dose = jax.vmap(fw.ion_dose)(u)
        t_all = time.time() - t0
        rob = np.array([np.quantile(np.array(robust_errors_j(u[i], Rt, m)), 0.9) for i in range(len(u))])
        j_nom = int(jnp.argmin(e ** 2 + BETA * dose))
        j_rob = int(np.argmin(rob ** 2 + BETA * np.array(dose)))
        res[label] = dict(u=np.array(u[j_rob]).tolist(), err=float(e[j_rob]), dose=float(dose[j_rob]),
                          seconds=t_all, seconds_generate=t_gen, R=np.array(Rr[j_rob]).tolist(),
                          raw_best_err=float(e_raw.min()), raw_errs=np.array(e_raw).tolist(),
                          raw_dose=np.array(jax.vmap(fw.ion_dose)(x)).tolist(),
                          refined_errs=np.array(e).tolist(), refined_dose=np.array(dose).tolist(),
                          robust_p90=rob.tolist(), j_nom=j_nom, j_rob=j_rob)
        if label == "MeanFlow 1-step":
            t1 = time.time()
            wr = optimise_robust(atanh_c(x[top]), make_robust_obj(Rt, m), 60)
            ur = jnp.tanh(wr); er = jax.vmap(lambda r: err(r, Rt, m))(spec_b(ur))
            robr = np.array([np.quantile(np.array(robust_errors_j(ur[i], Rt, m)), 0.9) for i in range(len(ur))])
            jr = int(np.argmin(robr ** 2 + BETA * np.array(jax.vmap(fw.ion_dose)(ur))))
            res["MeanFlow 1-step + robust guidance"] = dict(u=np.array(ur[jr]).tolist(), err=float(er[jr]),
                dose=float(fw.ion_dose(ur[jr])), seconds=t_gen + time.time() - t1, R=np.array(fw.spectrum(ur[jr])).tolist(),
                robust_p90=float(robr[jr]))
            res["robust_dist"] = dict(nominal=np.array(robust_errors_j(u[j_nom], Rt, m, 512, 7)).tolist(),
                                      robust=np.array(robust_errors_j(ur[jr], Rt, m, 512, 7)).tolist())
    # reference: errors of random designs from the training prior
    ur = jnp.asarray(np.clip(rng.normal(0, 0.8, (1024, 3 * fw.L)), -3, 3)); ur = jnp.tanh(ur)
    res["random_errs"] = np.array(jax.vmap(lambda r: err(r, Rt, m))(spec_b(ur))).tolist()
    # robustness of the baselines too
    for name in ("Ideal design, built by e-beam", "Co-design, multi-start gradient"):
        res[name]["robust_p90"] = float(np.quantile(np.array(robust_errors_j(jnp.asarray(res[name]["u"]), Rt, m)), 0.9))
    results[task] = res
    print(task, {k: (round(v["err"], 4), round(v.get("dose", 0), 1), round(v.get("seconds", 0), 1))
                 for k, v in res.items() if isinstance(v, dict) and "err" in v}, flush=True)

json.dump(dict(results=results, Q=Q, wls=fw.WLS.tolist(), mats=fw.MATS.tolist()), open("evaluate.json", "w"))
print("saved")
