"""Training set for the generator: random co-designs and their realised spectra."""
import time
import numpy as np
import jax.numpy as jnp
import forward as fw

rng = np.random.default_rng(1)
N = 120_000
L = fw.L
d = rng.uniform(0, fw.D_MAX, (N, L)) * (rng.random((N, L)) > 0.25)          # 25 % of layers absent
ep = rng.uniform(0, fw.EP_MAX, (N, L)) * (rng.random((N, L)) < 0.6)         # 40 % plain evaporation
th = rng.uniform(0, fw.TH_MAX, (N, L)) * (rng.random((N, L)) < 0.4)         # 60 % normal incidence
U = np.array(fw.encode(jnp.asarray(d), jnp.asarray(ep), jnp.asarray(th))).reshape(N, -1)
t = time.time()
R = np.concatenate([np.array(fw.spectrum_b(jnp.asarray(U[i:i + 4000]))) for i in range(0, N, 4000)])
print("spectra", R.shape, round(time.time() - t), "s")
np.savez_compressed("train.npz", U=U.astype(np.float32), R=R.astype(np.float32))
