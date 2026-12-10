import time, sys
import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.experimental.shard_map import shard_map

print("jax:", jax.__version__, "backend:", jax.default_backend(), flush=True)
print("devices:", jax.devices(), flush=True)
n = jax.device_count()
devs = np.array(jax.devices())
mesh = Mesh(devs, ("x",))
a = jnp.ones((1024, 1024), dtype=jnp.float32)
t0 = time.time(); b = (a @ a).block_until_ready(); t1 = time.time()
print(f"matmul norm={float(jnp.linalg.norm(b)):.3f} in {t1-t0:.2f}s", flush=True)
x = jax.device_put(np.arange(n, dtype=np.float32) + 1.0, NamedSharding(mesh, P("x")))
f = jax.jit(shard_map(lambda x: jax.lax.psum(x, "x"), mesh=mesh, in_specs=P("x"), out_specs=P("x")))
out = f(x).block_until_ready()
print("psum:", np.asarray(out).ravel()[:4], "expect", (n * (n + 1)) // 2, flush=True)
print("SMOKE_DONE", flush=True)
