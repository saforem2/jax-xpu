import mpi4jax_shim  # noqa: F401  registers oneapi lowerings/FFI before mpi4jax import
import socket, time
import numpy as np
import jax, jax.numpy as jnp
from mpi4py import MPI
import mpi4jax

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
assert size == 2, f"expect 2 ranks, got {size}"
print(f"[{rank}] {socket.gethostname()} backend={jax.default_backend()} ndev={jax.device_count()}", flush=True)

rng = np.random.default_rng(1234)  # same seed on both ranks -> same "initial" global shard layout per rank? no: build disjoint slices
# Build a global vector of length 1024; rank r holds half.
n = 1024
local_n = n // size
base = np.arange(n, dtype=np.float32) * 1.5
local = jnp.array(base[rank*local_n:(rank+1)*local_n])
print(f"[{rank}] local sum={float(local.sum()):.3f} (expect {base[rank*local_n:(rank+1)*local_n].sum():.3f})", flush=True)

t0 = time.time()
y = None
for _ in range(5):
    y = mpi4jax.allreduce(local, comm=comm, op=MPI.SUM)
y = jax.block_until_ready(y)
torch = float(np.asarray(y.sum()))
expect = float(base.sum())
print(f"[{rank}] allreduce sum={torch:.6f} expect={expect:.6f} match={np.isclose(torch, expect, rtol=1e-5)}", flush=True)

# jit path
f = jax.jit(lambda a: mpi4jax.allreduce(a, comm=comm, op=MPI.SUM))
z = jax.block_until_ready(f(local))
print(f"[{rank}] jit allreduce sum={float(np.asarray(z).sum()):.6f}", flush=True)

# bf16 + larger tensor
x = jnp.full((4096,), 1.25, dtype=jnp.float32)
w = jax.block_until_ready(mpi4jax.allreduce(x, comm=comm, op=MPI.SUM))
print(f"[{rank}] big allreduce mean={float(np.asarray(w).mean()):.6f} (expect {2*1.25})", flush=True)

ok = np.isclose(torch, expect, rtol=1e-5)
print("RESULT", "PASS" if ok else "FAIL", flush=True)
