"""Smoke tests of the trained artefacts: twin, differentiable forward model and MeanFlow generator.
Run from the repository root: python3 tests/test_smoke.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "gen"))
os.chdir(os.path.join(ROOT, "gen"))

import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pickle  # noqa: E402

import forward as fw  # noqa: E402
import meanflow as mf  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += (not ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


# 1. twin densities lie in (0, 1] and ions densify
rho0 = np.asarray(fw.density(jnp.zeros(fw.L), jnp.zeros(fw.L)))
rho1 = np.asarray(fw.density(jnp.full(fw.L, fw.EP_MAX), jnp.zeros(fw.L)))
rho_ob = np.asarray(fw.density(jnp.zeros(fw.L), jnp.full(fw.L, 45.0)))
check("twin densities in (0, 1]", bool(np.all((rho0 > 0) & (rho0 <= 1.0001))), f"e-beam {rho0.min():.3f}-{rho0.max():.3f}")
check("ion assistance densifies", bool(np.all(rho1 >= rho0 - 1e-6)), f"{rho0.mean():.3f} -> {rho1.mean():.3f}")
check("oblique vapour makes films porous", bool(np.all(rho_ob < rho0)), f"{rho0.mean():.3f} -> {rho_ob.mean():.3f}")

# 2. forward spectrum is physical and differentiable
u = jnp.zeros(3 * fw.L)
R = np.asarray(fw.spectrum(u))
check("reflectance in [0, 1]", bool(np.all((R >= 0) & (R <= 1))), f"range {R.min():.3f}-{R.max():.3f}")
g = jax.grad(lambda x: jnp.sum(fw.spectrum(x)))(u)
check("gradient finite", bool(np.all(np.isfinite(np.asarray(g)))))

# 3. MeanFlow one-step sampling
ck = pickle.load(open("meanflow.pkl", "rb"))
P = jax.tree_util.tree_map(lambda a: jnp.asarray(a).astype(jnp.float32), ck["params"])
m = jnp.ones(len(fw.WLS))
c = jnp.concatenate([jnp.zeros(len(fw.WLS)), m])[None, :].astype(jnp.float32)
x = mf.sample_one_step(P, jax.random.PRNGKey(0), jnp.repeat(c, 16, 0))
check("MeanFlow samples finite, shape", bool(np.all(np.isfinite(np.asarray(x)))) and x.shape == (16, 3 * fw.L), str(x.shape))

print(f"{6 - fails}/6 smoke checks passed")
sys.exit(1 if fails else 0)
