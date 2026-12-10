import mpi4jax_shim
import socket
import numpy as np
import jax, jax.numpy as jnp
from mpi4py import MPI
import mpi4jax

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
print(f"[{rank}] host={socket.gethostname()} backend={jax.default_backend()} ndev={jax.device_count()}", flush=True)
x = jnp.full((4,), float(rank + 1), dtype=jnp.float32)
y = jax.block_until_ready(mpi4jax.allreduce(x, comm=comm, op=MPI.SUM))
print(f"[{rank}] allreduce(rank+1) = {np.asarray(y)} (expect {size*(size+1)/2})", flush=True)
f = jax.jit(lambda a: mpi4jax.allreduce(a, comm=comm, op=MPI.SUM))
z = jax.block_until_ready(f(x))
print(f"[{rank}] jit allreduce = {np.asarray(z)}", flush=True)
print(f"[{rank}] DONE", flush=True)
