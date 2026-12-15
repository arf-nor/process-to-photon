"""Amortised-design training set: random design targets (AR bands, high-reflection bands,
edge filters, with masks) and near-optimal co-designs found by gradient optimisation
through the differentiable process-to-photon chain. The generator learns to output
such solutions in one step."""
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp
import optax

import forward as fw

N_TARGETS = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
STARTS, STEPS, B = 2, 150, 128
wl = fw.WLS
rng = np.random.default_rng(5)


def random_target():
    R = np.zeros(len(wl)); m = np.zeros(len(wl))
    kind = rng.choice(["ar", "hr", "edge"], p=[0.35, 0.3, 0.35])
    if kind == "ar":
        a = rng.uniform(400, 750); b = a + rng.uniform(120, 650)
        s = (wl >= a) & (wl <= b); m[s] = 1
    elif kind == "hr":
        a = rng.uniform(420, 1030); b = a + rng.uniform(50, 220)
        s = (wl >= a) & (wl <= b); m[s] = 1; R[s] = 1
    else:
        c = rng.uniform(520, 980); g = rng.uniform(25, 70)
        lo = (wl >= max(400, c - rng.uniform(120, 300))) & (wl <= c - g)
        hi = (wl >= c + g) & (wl <= min(1100, c + rng.uniform(120, 400)))
        if rng.random() < 0.5:
            R[lo] = 1
        else:
            R[hi] = 1
        m[lo] = 1; m[hi] = 1
    return R, m


def err(R, Rt, m):
    return jnp.sqrt(jnp.sum(m * (R - Rt) ** 2) / jnp.sum(m))


def obj(w, Rt, m):
    u = jnp.tanh(w)
    return err(fw.spectrum(u), Rt, m) ** 2 + 1e-7 * fw.ion_dose(u)


opt = optax.adam(0.05)


def run(w, Rt, m):
    st = opt.init(w)

    def body(c, _):
        w, st = c
        g = jax.grad(obj)(w, Rt, m)
        upd, st = opt.update(g, st, w)
        return (optax.apply_updates(w, upd), st), None
    (w, _), _ = jax.lax.scan(body, (w, st), None, length=STEPS)
    u = jnp.tanh(w)
    return u, err(fw.spectrum(u), Rt, m)


runb = jax.jit(jax.vmap(run))
Ts = [random_target() for _ in range(N_TARGETS)]
RT = np.repeat(np.array([t[0] for t in Ts]), STARTS, 0)
M = np.repeat(np.array([t[1] for t in Ts]), STARTS, 0)
W0 = rng.normal(0, 0.8, (len(RT), 3 * fw.L))
U, E = [], []
t0 = time.time()
for i in range(0, len(RT), B):
    u, e = runb(jnp.asarray(W0[i:i + B]), jnp.asarray(RT[i:i + B]), jnp.asarray(M[i:i + B]))
    U.append(np.array(u)); E.append(np.array(e))
    if (i // B) % 10 == 0:
        print(i, len(RT), round(time.time() - t0), "s", flush=True)
        np.savez_compressed("amortized.npz", U=np.concatenate(U), E=np.concatenate(E), R=RT[:i + B], M=M[:i + B])
np.savez_compressed("amortized.npz", U=np.concatenate(U), E=np.concatenate(E), R=RT, M=M)
print("done", round(time.time() - t0), "s")
