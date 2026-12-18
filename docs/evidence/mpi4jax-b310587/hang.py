"""Stress test for mpi4jax XPU: mix compute and collectives in a jitted loop."""
import argparse, time
import jax, jax.numpy as jnp
from mpi4py import MPI
import mpi4jax

p = argparse.ArgumentParser()
p.add_argument("--iters", type=int, default=200)
p.add_argument("--size", type=int, default=1 << 20)
args = p.parse_args()
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
x = jnp.ones((args.size,), dtype=jnp.float32) * (rank + 1)

def step(x, _):
    y = mpi4jax.allreduce(x, comm=comm, op=MPI.SUM)
    y = jnp.tanh(y * 1e-6) + y * 1e-3
    y = mpi4jax.allgather(y, comm=comm)
    return jnp.sum(y, axis=0, dtype=jnp.float32)[: args.size] * 0 + x, None

f = jax.jit(lambda x0: jax.lax.scan(step, x0, None, length=args.iters)[0])
t0 = time.time()
out = jax.block_until_ready(f(x))
dt = time.time() - t0
if rank == 0:
    print(f"HANGTEST ok iters={args.iters} size={args.size} time_s={dt:.2f} checksum={float(out.sum()):.6f}", flush=True)
