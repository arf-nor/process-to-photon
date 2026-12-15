"""Conditional MeanFlow (Geng et al., NeurIPS 2025) for joint stack + process generation.

Data x: normalised design (3L,) in [-1,1]. Condition c = [R * m, m]: target reflectance
on the 64-point grid and a mask of the wavelengths that are specified.
Path z_t = (1 - t) x + t eps (t = 1 is noise); instantaneous velocity v = eps - x.
The network learns the average velocity u(z_t, r, t) over [r, t]; the MeanFlow identity
    u = v - (t - r) du/dt,   du/dt = v . d_z u + d_t u   (one JVP)
gives the regression target. One-step sampling: x = eps - u(eps, 0, 1).
The same network at r = t is an ordinary flow-matching velocity (multi-step baseline).
"""
import pickle
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp
import optax

D_IN, D_C, W, DEPTH = 39, 128, 512, 4


def init(key):
    def dense(k, i, o):
        return dict(w=jax.random.normal(k, (i, o)) * jnp.sqrt(2.0 / i), b=jnp.zeros(o))
    ks = jax.random.split(key, DEPTH + 4)
    p = dict(c1=dense(ks[0], D_C, 256), c2=dense(ks[1], 256, 256), inp=dense(ks[2], D_IN + 256 + 32, W),
             hid=[dense(ks[3 + i], W, W) for i in range(DEPTH)], out=dense(ks[-1], W, D_IN))
    p["out"]["w"] = p["out"]["w"] * 0.01
    return p


def temb(t, n=8):
    f = jnp.pi * jnp.exp(jnp.linspace(0.0, jnp.log(16.0), n))  # moderate frequencies keep d_t u bounded
    a = t[..., None] * f
    return jnp.concatenate([jnp.sin(a), jnp.cos(a)], -1)


def net(p, z, r, t, c):
    h_c = jax.nn.silu(c @ p["c1"]["w"] + p["c1"]["b"])
    h_c = h_c @ p["c2"]["w"] + p["c2"]["b"]
    h = jnp.concatenate([z, h_c, temb(t), temb(t - r)], -1)
    h = jax.nn.silu(h @ p["inp"]["w"] + p["inp"]["b"])
    for l in p["hid"]:
        h = h + jax.nn.silu(h @ l["w"] + l["b"])
    return h @ p["out"]["w"] + p["out"]["b"]


def random_mask(key, n, wn=64):
    k1, k2, k3 = jax.random.split(key, 3)
    a = jax.random.randint(k1, (n,), 0, wn - 8)
    ln = jax.random.randint(k2, (n,), 8, wn + 1)
    idx = jnp.arange(wn)[None, :]
    m = ((idx >= a[:, None]) & (idx < a[:, None] + ln[:, None])).astype(jnp.float32)
    full = jax.random.uniform(k3, (n, 1)) < 0.25
    return jnp.where(full, 1.0, m)


def loss_fn(p, key, x, R, m=None):
    n = x.shape[0]
    k1, k2, k3, k4 = jax.random.split(key, 4)
    if m is None:
        m = random_mask(k1, n)
    c = jnp.concatenate([R * m, m], -1)
    s = jax.nn.sigmoid(jax.random.normal(k2, (n, 2)) * 1.0 - 0.4)   # logit-normal times
    t, r = jnp.max(s, 1), jnp.min(s, 1)
    r = jnp.where(jax.random.uniform(k3, (n,)) < 0.75, t, r)        # 75 % r = t (flow matching)
    eps = jax.random.normal(k4, x.shape)
    zt = (1 - t)[:, None] * x + t[:, None] * eps
    v = eps - x
    f = lambda z, rr, tt: net(p, z, rr, tt, c)
    u, dudt = jax.jvp(f, (zt, r, t), (v, jnp.zeros_like(r), jnp.ones_like(t)))
    target = jax.lax.stop_gradient(v - (t - r)[:, None] * dudt)
    err = jnp.sum((u - target) ** 2, -1)
    w = jax.lax.stop_gradient(1.0 / (err + 1e-3))                  # adaptive weighting, p = 1
    return jnp.mean(w * err), jnp.mean(err)


def sample_one_step(p, key, c):
    eps = jax.random.normal(key, (c.shape[0], D_IN))
    return eps - net(p, eps, jnp.zeros(c.shape[0]), jnp.ones(c.shape[0]), c)


def sample_euler(p, key, c, steps):
    z = jax.random.normal(key, (c.shape[0], D_IN))
    ts = jnp.linspace(1.0, 0.0, steps + 1)
    for i in range(steps):
        t = jnp.full(c.shape[0], ts[i])
        z = z - (ts[i] - ts[i + 1]) * net(p, z, t, t, c)
    return z


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "meanflow.pkl"
    d = np.load("amortized.npz")
    # keep, for each target, the starts whose error is within 1.5x of the best start
    E = d["E"].reshape(-1, 2); keep = (E <= 1.5 * E.min(1, keepdims=True)).ravel()
    U, R, M = (jnp.asarray(d[k][keep], dtype=jnp.float32) for k in ("U", "R", "M"))
    n_val = 0
    key = jax.random.PRNGKey(0)
    p = init(key)
    sched = optax.warmup_cosine_decay_schedule(0.0, 3e-4, 1000, steps, 1e-5)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-4))
    st = opt.init(p)

    @jax.jit
    def step(p, st, key, x, y, m):
        (l, e), g = jax.value_and_grad(loss_fn, has_aux=True)(p, key, x, y, m)
        upd, st = opt.update(g, st, p)
        return optax.apply_updates(p, upd), st, e

    B = 512
    t0 = time.time(); hist = []
    print("training pairs", U.shape[0], flush=True)
    for i in range(steps):
        key, k1, k2 = jax.random.split(key, 3)
        idx = jax.random.randint(k1, (B,), 0, U.shape[0])
        p, st, e = step(p, st, k2, U[idx], R[idx], M[idx])
        if i % 500 == 0 or i == steps - 1:
            hist.append((i, float(e)))
            print(i, round(float(e), 4), round(time.time() - t0), "s", flush=True)
            pickle.dump(dict(params=jax.device_get(p), hist=hist), open(out, "wb"))
