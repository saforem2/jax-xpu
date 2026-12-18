#!/usr/bin/env python
"""Inter-node benchmark: JAX via oneccl4jax (XLA FFI -> oneCCL) vs mpi4jax.

Run under: mpiexec -n 2 -ppn 1 -hosts <n0>,<n1> $V/bin/python -u bench/bench_oneccl4jax.py
Prints BENCH lines. Dtypes: f32, bf16, f16 (mpi4jax path: f32 only).
"""
import argparse
import os
import time
import numpy as np
import jax
import jax.numpy as jnp

SIZES = [4 * 1024, 64 * 1024, 1 * 1024 * 1024, 16 * 1024 * 1024, 64 * 1024 * 1024]
FACTOR = {"allreduce": lambda p: 2.0 * (p - 1) / p,
          "allgather": lambda p: float(p - 1),
          "reduce_scatter": lambda p: (p - 1) / p,
          "bcast": lambda p: 1.0}

DTYPES = {"f32": jnp.float32, "bf16": jnp.bfloat16, "f16": jnp.float16}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--max-mb", type=int, default=64)
    p.add_argument("--dtypes", default="f32,bf16,f16")
    p.add_argument("--impl", choices=["oneccl4jax", "mpi4jax"], default="oneccl4jax")
    return p.parse_args()

def main():
    args = parse_args()
    import socket
    # Use launcher env (not mpi4py): the shim must be the first MPI initializer
    # and calls MPI_Init_thread(MPI_THREAD_MULTIPLE). Importing mpi4py first
    # initializes MPI single-threaded and breaks oneCCL.
    rank = int(os.environ.get("PMI_RANK", os.environ.get("OMPI_COMM_WORLD_RANK", "0")))
    world = int(os.environ.get("PMI_SIZE", os.environ.get("OMPI_COMM_WORLD_SIZE", "1")))

    if args.impl == "oneccl4jax":
        import oneccl4jax
        ops = {
            "allreduce": oneccl4jax.allreduce,
            "allgather": oneccl4jax.allgather,
            "reduce_scatter": oneccl4jax.reduce_scatter,
            "bcast": oneccl4jax.broadcast,
        }
        dtype_list = args.dtypes.split(",")
    else:
        from mpi4py import MPI
        import mpi4jax_shim  # noqa: F401  platform alias, only for mpi4jax path
        import mpi4jax
        comm = MPI.COMM_WORLD
        ops = {
            "allreduce": lambda x: mpi4jax.allreduce(x, op=MPI.SUM, comm=comm),
            "allgather": lambda x: mpi4jax.allgather(x, comm=comm),
            "reduce_scatter": getattr(mpi4jax, "reduce_scatter", None),
            "bcast": lambda x: mpi4jax.bcast(x, root=0, comm=comm),
        }
        dtype_list = ["f32"]

    for dt_name in dtype_list:
        jnp_dt = DTYPES[dt_name]
        import ml_dtypes
        np_dt = {"f32": np.float32, "f16": np.float16, "bf16": ml_dtypes.bfloat16}[dt_name]
        esz = jnp.dtype(jnp_dt).itemsize
        for nbytes in SIZES:
            if nbytes > args.max_mb * 1024 * 1024:
                continue
            n = max(1, nbytes // esz)
            # reduce_scatter needs dim0 divisible by world size.
            n = max(world, ((n + world - 1) // world) * world)
            x = jnp.array(np.full((n,), 1.0, dtype=np_dt))
            jax.block_until_ready(x)
            for name, op in ops.items():
                try:
                    op(x); jax.block_until_ready(op(x))
                except Exception as e:
                    if rank == 0:
                        print(f"BENCH impl={args.impl} collective={name} dtype={dt_name} bytes={nbytes} skipped reason=\"{e}\"")
                    continue
                for _ in range(args.warmup):
                    y = op(x)
                jax.block_until_ready(y)
                times = []
                for _ in range(args.iters):
                    t0 = time.perf_counter()
                    y = op(x)
                    jax.block_until_ready(y)
                    times.append(time.perf_counter() - t0)
                mean_s, min_s = sum(times) / len(times), min(times)
                algbw = FACTOR[name](world) * nbytes / mean_s / 1e9
                if rank == 0:
                    print(f"BENCH impl={args.impl} collective={name} dtype={dt_name} bytes={nbytes} "
                          f"mean_ms={mean_s*1e3:.3f} min_ms={min_s*1e3:.3f} algbw_GBps={algbw:.3f}", flush=True)

if __name__ == "__main__":
    main()
