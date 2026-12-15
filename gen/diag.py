import pickle, numpy as np, jax, jax.numpy as jnp
import forward as fw, meanflow as mf
ck=pickle.load(open(__import__("sys").argv[1] if len(__import__("sys").argv)>1 else "meanflow.pkl","rb")); P=jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float32), ck["params"])
d=np.load("train.npz"); U,R=d["U"][:300],d["R"][:300]
c=jnp.concatenate([jnp.asarray(R),jnp.ones_like(jnp.asarray(R))],-1)
spec=jax.jit(jax.vmap(fw.spectrum))
for name,x in (("1-step",mf.sample_one_step(P,jax.random.PRNGKey(0),c)),("euler20",mf.sample_euler(P,jax.random.PRNGKey(0),c,20))):
    Rg=np.array(spec(jnp.clip(x.astype(jnp.float64),-1,1)))
    print(name,"median RMS spectral error vs condition: %.4f"%np.median(np.sqrt(((Rg-R)**2).mean(1))))
perm=np.random.default_rng(0).permutation(300)
print("random-pair baseline: %.4f"%np.median(np.sqrt(((R[perm]-R)**2).mean(1))))
print("step", ck["hist"][-1])
