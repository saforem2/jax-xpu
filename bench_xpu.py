#!/usr/bin/env python
"""Inter-node (2-node, 1 proc/node, 12 PVC tiles/node) collective benchmark:
JAX via mpi4jax vs PyTorch torch.distributed (xccl backend).

Run under: mpiexec -n 2 -ppn 1 -hosts <n0>,<n1> $V/bin/python -u bench_xpu.py
Environment (FI_PROVIDER, LD_LIBRARY_PATH, MASTER_ADDR/...) comes from the PBS wrapper.

Algorithmic-bandwidth (bus bandwidth proxy) factors, applied to the per-rank input bytes:
  allreduce     : 2*(P-1)/P * bytes   (standard ring allreduce, e.g. Thakur et al.)
  allgather     : (P-1)     * bytes   (each rank receives (P-1)*bytes from the other P-1 ranks)
  reduce_scatter: (P-1)/P   * bytes   (ring reduce-scatter, mirror of allreduce)
  bcast         : 1.0       * bytes   (one message of size `bytes`)
GB/s = factor * bytes / time_s, reported as algbw_GBps.
"""
import argparse
import os
import socket
import sys
import time

SIZES = [4 * 1024, 64 * 1024, 1 * 1024 * 1024, 16 * 1024 * 1024, 64 * 1024 * 1024]  # f32 bytes
COLLECTIVES = ["allreduce", "allgather", "reduce_scatter", "bcast"]
# multiply input bytes by FACTOR[c] to get algorithmic bytes moved per rank; see docstring
FACTOR = {"allreduce": lambda p: 2.0 * (p - 1) / p,
          "allgather": lambda p: float(p - 1),
          "reduce_scatter": lambda p: (p - 1) / p,
          "bcast": lambda p: 1.0}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--framework", choices=["jax", "torch", "both"], default="both")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--max-mb", type=int, default=64, help="cap largest message size in MiB")
    return p.parse_args()


def sizes_for(max_mb):
    cap = max_mb * 1024 * 1024
    return [s for s in SIZES if s <= cap]


def bench_loop(op, warmup, iters):
    for _ in range(warmup):
        op()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        op()
        times.append(time.perf_counter() - t0)
    mean_s = sum(times) / len(times)
    min_s = min(times)
    return mean_s, min_s


def report(framework, collective, nbytes, mean_s, min_s, world, rank):
    if rank != 0:
        return
    f = FACTOR[collective](world)
    algbw = f * nbytes / mean_s / 1e9
    print(f"BENCH framework={framework} collective={collective} bytes={nbytes} "
          f"mean_ms={mean_s * 1e3:.3f} min_ms={min_s * 1e3:.3f} algbw_GBps={algbw:.3f}",
          flush=True)


def report_skip(framework, collective, nbytes, reason, rank):
    if rank == 0:
        print(f'BENCH framework={framework} collective={collective} bytes={nbytes} '
              f'skipped reason="{reason}"', flush=True)


def bench_jax(args, rank0_sizes):
    try:
        import mpi4jax_shim  # noqa: F401  MUST be first: aliases xpu->oneapi lowerings/FFI
        import jax
        import jax.numpy as jnp
        import numpy as np  # noqa: F401  (parity with verify script environment)
        from mpi4py import MPI
        import mpi4jax
    except Exception as e:
        print(f"FRAMEWORK jax available=False reason={e!r}", flush=True)
        return

    comm = MPI.COMM_WORLD
    rank, world = comm.Get_rank(), comm.Get_size()
    try:
        devs = jax.device_count()
        backend = jax.default_backend()
    except Exception as e:
        print(f"FRAMEWORK jax available=False reason={e!r}", flush=True)
        return
    if rank == 0:
        print(f"FRAMEWORK jax available=True backend={backend} ndev={devs} world={world}", flush=True)

    def make_op(name, x):
        if name == "allreduce":
            return lambda: jax.block_until_ready(mpi4jax.allreduce(x, op=MPI.SUM, comm=comm))
        if name == "allgather":
            return lambda: jax.block_until_ready(mpi4jax.allgather(x, comm=comm))
        if name == "bcast":
            return lambda: jax.block_until_ready(mpi4jax.bcast(x, root=0, comm=comm))
        if name == "reduce_scatter":
            fn = getattr(mpi4jax, "reduce_scatter", None)
            if fn is None:
                return None  # not in this mpi4jax build
            try:
                return lambda: jax.block_until_ready(fn(x, op=MPI.SUM, comm=comm))
            except Exception:
                return None
        return None

    for nbytes in rank0_sizes:
        n = nbytes // 4  # f32 elements
        for name in COLLECTIVES:
            try:
                x = jnp.full((n,), 1.0, dtype=jnp.float32)
                jax.block_until_ready(x)
            except Exception as e:
                report_skip("jax", name, nbytes, f"alloc failed: {e!r}", rank)
                continue
            op = make_op(name, x)
            if op is None:
                report_skip("jax", name, nbytes, "not supported by this mpi4jax build", rank)
                continue
            try:
                # smoke-run once before timing so setup errors become skips, not hangs mid-loop
                op()
                comm.Barrier()
                mean_s, min_s = bench_loop(op, args.warmup, args.iters)
            except Exception as e:
                report_skip("jax", name, nbytes, f"{e!r}", rank)
                continue
            report("jax", name, nbytes, mean_s, min_s, world, rank)

    if rank == 0:
        print("BENCH-DONE framework=jax", flush=True)


def _mpi_rank_world():
    """Per-rank (rank, world) via mpi4py if usable, else None."""
    try:
        from mpi4py import MPI
        c = MPI.COMM_WORLD
        return c.Get_rank(), c.Get_size()
    except Exception:
        return None


def _torch_rank_world():
    """Per-rank (rank, world).

    The PBS wrapper exports RANK/WORLD_SIZE on the launcher shell only; under mpiexec every
    node would inherit the same RANK. Prefer mpi4py (real per-rank identity); fall back to
    this node's index in $PBS_NODEFILE (hostname compare), then to env.
    """
    mw = _mpi_rank_world()
    if mw is not None:
        return mw
    nodefile = os.environ.get("PBS_NODEFILE")
    host = socket.gethostname()
    if nodefile and os.path.exists(nodefile):
        with open(nodefile) as fh:
            nodes = [ln.strip() for ln in fh if ln.strip()]
        for i, n in enumerate(nodes):
            if n == host or n.startswith(host) or host.startswith(n):
                return i, len(nodes)
    try:
        return int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    except ValueError:
        return 0, 1


def bench_torch(args, rank0_sizes):
    try:
        import torch
        import torch.distributed as dist
    except Exception as e:
        print(f"FRAMEWORK torch available=False reason={e!r}", flush=True)
        return

    rank, world = _torch_rank_world()
    # init_method="env://" reads these; must be correct per rank on every node.
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ.setdefault("MASTER_ADDR", os.environ.get("MASTER_ADDR", "127.0.0.1"))
    os.environ.setdefault("MASTER_PORT", os.environ.get("MASTER_PORT", "29500"))
    os.environ["LOCAL_RANK"] = "0"  # one process per node
    local_rank = 0

    try:
        if not torch.xpu.is_available():
            print("FRAMEWORK torch available=False reason='torch.xpu not available'", flush=True)
            return
        device = torch.device("xpu", local_rank)
        torch.zeros(1, device=device)  # probe device
        dist.init_process_group(backend="xccl", init_method="env://",
                                rank=rank, world_size=world)
    except Exception as e:
        print(f"FRAMEWORK torch available=False reason={e!r}", flush=True)
        try:
            dist.destroy_process_group()
        except Exception:
            pass
        return

    if rank == 0:
        print(f"FRAMEWORK torch available=True backend=xccl device={device} world={world}", flush=True)

    def make_op(name, x):
        if name == "allreduce":
            def op():
                dist.all_reduce(x, op=dist.ReduceOp.SUM)
                torch.xpu.synchronize()
            return op
        if name == "allgather":
            out = [torch.empty_like(x) for _ in range(world)]

            def op():
                dist.all_gather(out, x)
                torch.xpu.synchronize()
            return op
        if name == "reduce_scatter":
            if not hasattr(dist, "reduce_scatter_tensor"):
                return None
            out = torch.empty(x.numel() // world, dtype=x.dtype, device=device)

            def op():
                dist.reduce_scatter_tensor(out, x, op=dist.ReduceOp.SUM)
                torch.xpu.synchronize()
            return op
        if name == "bcast":
            def op():
                dist.broadcast(x, src=0)
                torch.xpu.synchronize()
            return op
        return None

    for nbytes in rank0_sizes:
        n = nbytes // 4  # f32 elements
        for name in COLLECTIVES:
            try:
                x = torch.full((n,), 1.0, dtype=torch.float32, device=device)
                torch.xpu.synchronize()
            except Exception as e:
                report_skip("torch", name, nbytes, f"alloc failed: {e!r}", rank)
                continue
            try:
                op = make_op(name, x)
            except Exception as e:
                report_skip("torch", name, nbytes, f"setup failed: {e!r}", rank)
                continue
            if op is None:
                report_skip("torch", name, nbytes, "not supported by this torch build", rank)
                continue
            try:
                op()  # smoke-run once so setup errors become skips instead of hangs
                dist.barrier()
                mean_s, min_s = bench_loop(op, args.warmup, args.iters)
            except Exception as e:
                report_skip("torch", name, nbytes, f"{e!r}", rank)
                continue
            report("torch", name, nbytes, mean_s, min_s, world, rank)

    try:
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        pass
    if rank == 0:
        print("BENCH-DONE framework=torch", flush=True)


def main():
    args = parse_args()
    sizes = sizes_for(args.max_mb)
    todo = ["jax", "torch"] if args.framework == "both" else [args.framework]
    for fw in todo:
        if fw == "jax":
            bench_jax(args, sizes)
        else:
            bench_torch(args, sizes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
