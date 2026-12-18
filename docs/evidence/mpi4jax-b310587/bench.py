"""Timing harness for mpi4jax XPU: allreduce + sendrecv at 1/16/256 MiB."""
import argparse, os, sys, time
import numpy as np
import jax, jax.numpy as jnp
from mpi4py import MPI
import mpi4jax

p = argparse.ArgumentParser()
p.add_argument("--op", choices=["allreduce", "sendrecv"], required=True)
p.add_argument("--mib", type=int, required=True)
p.add_argument("--iters", type=int, default=20)
p.add_argument("--warmup", type=int, default=3)
a = p.parse_args()
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nbytes = a.mib * 1024 * 1024
count = nbytes // 4

if a.op == "allreduce":
    x = jnp.ones((count,), dtype=jnp.float32)
    def call():
        return mpi4jax.allreduce(x, comm=comm, op=MPI.SUM)
else:
    x = jnp.ones((count,), dtype=jnp.float32)
    tmpl = jnp.zeros((count,), dtype=jnp.float32)
    def call():
        return mpi4jax.sendrecv(x, tmpl, source=1 - rank, dest=1 - rank,
                                sendtag=42, recvtag=42, comm=comm)

for _ in range(a.warmup):
    jax.block_until_ready(call())
t0 = time.perf_counter()
for _ in range(a.iters):
    y = jax.block_until_ready(call())
t1 = time.perf_counter()
dt = (t1 - t0) / a.iters
mode = "sycl-mpi" if os.environ.get("MPI4JAX_USE_SYCL_MPI") == "1" else "host-staged"
off = os.environ.get("I_MPI_OFFLOAD", "unset")
if rank == 0:
    print("BENCH op=%s mib=%d mode=%s offload=%s mean_s=%.6f GBps=%.3f" % (a.op, a.mib, mode, off, dt, nbytes / dt / 1e9), flush=True)
