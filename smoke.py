import time
import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.sharding import PartitionSpec
from jax.experimental.shard_map import shard_map

print("jax version:", jax.__version__)
print("devices:", jax.devices())
print("device_count:", jax.device_count())

n = jax.device_count()
devs = jax.devices()
mesh = Mesh(np.array(devs), ("x",))
print("mesh:", mesh)

a = jnp.ones((1024, 1024), dtype=jnp.float32)
t0 = time.time()
b = (a @ a).block_until_ready()
t1 = time.time()
print(f"matmul 1024^3 norm={float(jnp.linalg.norm(b)):.3f} in {t1-t0:.2f}s")

spec = P("x", None)
a_shard = NamedSharding(mesh, spec)
a_rep = NamedSharding(mesh, P(None, None))
x = jax.device_put(np.ones((n * 256, 512), dtype=np.float32), a_shard)
w = jax.device_put(np.eye(512, dtype=np.float32), a_rep)

@jax.jit
def f(x, w):
    return x @ w

t0 = time.time()
y = f(x, w).block_until_ready()
t1 = time.time()
print(f"sharded matmul ok shape={y.shape} in {t1-t0:.2f}s")

# Explicit collective via shard_map: all-reduce a vector across the mesh axis.
f_psum = jax.jit(
    shard_map(
        lambda x: jax.lax.psum(x, "x"),
        mesh=mesh,
        in_specs=P("x"),
        out_specs=P("x"),
    )
)
x2 = jax.device_put(np.arange(n, dtype=np.float32) + 1.0, NamedSharding(mesh, P("x")))
try:
    out = f_psum(x2).block_until_ready()
    print("psum ok:", np.asarray(out))
except Exception as e:
    print("psum failed:", type(e).__name__, e)

print("SMOKE_DONE")
