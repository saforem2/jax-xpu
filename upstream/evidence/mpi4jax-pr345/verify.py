import socket, sys, time, traceback
import numpy as np
import jax, jax.numpy as jnp
from mpi4py import MPI
import mpi4jax
from pathlib import Path

source = Path(__file__).resolve().parent / "mpi4jax-src"
assert Path(mpi4jax.__file__).resolve().is_relative_to(source), mpi4jax.__file__
assert "mpi4jax_shim" not in sys.modules

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
assert size == 2, f"expect 2 ranks, got {size}"
devices = jax.devices()
assert devices and "intel" in devices[0].device_kind.lower(), devices
assert len(set(comm.allgather(socket.gethostname()))) == 2
print(f"[{rank}] mpi4jax={mpi4jax.__file__} python={sys.executable} "
      f"jax={jax.__version__} device={devices[0].device_kind}", flush=True)
if rank == 0:
    print(MPI.Get_library_version(), flush=True)
print(f"[{rank}] host={socket.gethostname()} backend={jax.default_backend()} ndev={jax.device_count()}", flush=True)

RTOL, ATOL = 1e-5, 1e-5

# Deterministic inputs, identical on both ranks (float32). base is a global
# vector of 16 elements; rank r holds the r-th contiguous half.
base = (np.arange(16, dtype=np.float32) * 0.5 - 3.0)
local_np = base[rank * 8:(rank + 1) * 8]
local = jnp.array(local_np)

failures = []

def run_check(name, fn, key="match"):
    try:
        ok = bool(fn())
    except Exception:
        traceback.print_exc()
        ok = False
    print(f"[{rank}] {name} {key}={ok}", flush=True)
    if not ok:
        failures.append(name)
    return ok

# allreduce is elementwise: both ranks hold disjoint 8-element halves, and the
# XLA custom-call sums the local device buffers. MPI on the host would need each
# rank to contribute a full vector; here both ranks hold DIFFERENT halves, so the
# elementwise sum of (rank0_half, rank1_half) per element is the correct check for
# what the XPU FFI actually computes: element j of the result = local0_half[j] + local1_half[j].
allreduce_expect = (base[:8] + base[8:]).astype(np.float32)

def check_allreduce():
    y = jax.block_until_ready(mpi4jax.allreduce(local, comm=comm, op=MPI.SUM))
    return np.allclose(np.asarray(y), allreduce_expect, rtol=RTOL, atol=ATOL)

def check_allreduce_jit():
    f = jax.jit(lambda a: mpi4jax.allreduce(a, comm=comm, op=MPI.SUM))
    y = jax.block_until_ready(f(local))
    return np.allclose(np.asarray(y), allreduce_expect, rtol=RTOL, atol=ATOL)

# ---- allgather (eager + jit) --------------------------------------------------
allgather_expect = np.stack([base[:8], base[8:]]).astype(np.float32)  # shape (nproc, 8)

def check_allgather():
    y = jax.block_until_ready(mpi4jax.allgather(local, comm=comm))
    return y.shape == allgather_expect.shape and np.allclose(
        np.asarray(y), allgather_expect, rtol=RTOL, atol=ATOL)

def check_allgather_jit():
    f = jax.jit(lambda a: mpi4jax.allgather(a, comm=comm))
    y = jax.block_until_ready(f(local))
    return y.shape == allgather_expect.shape and np.allclose(
        np.asarray(y), allgather_expect, rtol=RTOL, atol=ATOL)

# ---- alltoall (eager + jit) ---------------------------------------------------
# Distinct block per (src, dst) pair: rank r sends block j filled with r*100 + j*10 + arange(4).
send_np = np.stack([rank * 100 + dst * 10 + np.arange(4, dtype=np.float32) for dst in range(2)]).astype(np.float32)
recv_expect = np.stack([src * 100 + rank * 10 + np.arange(4, dtype=np.float32) for src in range(2)]).astype(np.float32)
a2a = jnp.array(send_np)

def check_alltoall():
    y = jax.block_until_ready(mpi4jax.alltoall(a2a, comm=comm))
    return np.allclose(np.asarray(y), recv_expect, rtol=RTOL, atol=ATOL)

def check_alltoall_jit():
    f = jax.jit(lambda a: mpi4jax.alltoall(a, comm=comm))
    y = jax.block_until_ready(f(a2a))
    return np.allclose(np.asarray(y), recv_expect, rtol=RTOL, atol=ATOL)

# ---- bcast (eager only; root is an int kwarg, not traced here) -----------------
def check_bcast():
    send = jnp.array(base[:8] if rank == 0 else np.zeros(8, dtype=np.float32))
    y = jax.block_until_ready(mpi4jax.bcast(send, root=0, comm=comm))
    return np.allclose(np.asarray(y), base[:8], rtol=RTOL, atol=ATOL)

# ---- gather (eager only; root kwarg + rank-dependent output shape) -------------
def check_gather():
    y = jax.block_until_ready(mpi4jax.gather(local, root=0, comm=comm))
    if rank == 0:
        expect = np.stack([base[:8], base[8:]])
        return y.shape == expect.shape and np.allclose(np.asarray(y), expect, rtol=RTOL, atol=ATOL)
    # non-root: mpi4jax returns the unmodified input
    return np.allclose(np.asarray(y), local_np, rtol=RTOL, atol=ATOL)

# ---- scatter (eager only; root kwarg + rank-dependent input shape) -------------
def check_scatter():
    if rank == 0:
        x = jnp.array(np.stack([base[:8], base[8:]]).astype(np.float32))
    else:
        x = jnp.zeros(8, dtype=np.float32)  # non-root: shape/dtype template only
    y = jax.block_until_ready(mpi4jax.scatter(x, root=0, comm=comm))
    return np.allclose(np.asarray(y), base[rank * 8:(rank + 1) * 8], rtol=RTOL, atol=ATOL)

# ---- reduce (eager only; root kwarg; root gets result, others unmodified input) --
def check_reduce():
    y = jax.block_until_ready(mpi4jax.reduce(local, MPI.SUM, root=0, comm=comm))
    if rank == 0:
        return np.allclose(np.asarray(y), base[:8] + base[8:], rtol=RTOL, atol=ATOL)
    return np.allclose(np.asarray(y), local_np, rtol=RTOL, atol=ATOL)

# ---- scan (eager only; inclusive scan across ranks) ----------------------------
def check_scan():
    y = jax.block_until_ready(mpi4jax.scan(local, MPI.SUM, comm=comm))
    expect = base[:8] if rank == 0 else base[:8] + base[8:]
    return np.allclose(np.asarray(y), expect, rtol=RTOL, atol=ATOL)

# ---- point-to-point: send/recv/sendrecv (eager only) ---------------------------
# jit of point-to-point ops is known to be tricky/fragile in mpi4jax (token
# threading and send/recv ordering through the XLA dispatcher are not
# guaranteed), so these stay eager.
msg_out = jnp.array((np.arange(6, dtype=np.float32) + 1.0) * (rank + 1) * 10.0)
msg_expect_from_peer = (np.arange(6, dtype=np.float32) + 1.0) * ((1 - rank) + 1) * 10.0

def check_send_recv():
    # ping: rank 0 -> rank 1, then pong: rank 1 -> rank 0
    if rank == 0:
        mpi4jax.send(msg_out, 1, tag=11, comm=comm)
        tmpl = jnp.zeros(6, dtype=jnp.float32)
        got = jax.block_until_ready(mpi4jax.recv(tmpl, source=1, tag=12, comm=comm))
    else:
        tmpl = jnp.zeros(6, dtype=jnp.float32)
        got = jax.block_until_ready(mpi4jax.recv(tmpl, source=0, tag=11, comm=comm))
        mpi4jax.send(msg_out, 0, tag=12, comm=comm)
    return np.allclose(np.asarray(got), msg_expect_from_peer, rtol=RTOL, atol=ATOL)

def check_sendrecv():
    tmpl = jnp.zeros(6, dtype=jnp.float32)
    got = jax.block_until_ready(
        mpi4jax.sendrecv(msg_out, tmpl, source=1 - rank, dest=1 - rank,
                         sendtag=21, recvtag=21, comm=comm))
    return np.allclose(np.asarray(got), msg_expect_from_peer, rtol=RTOL, atol=ATOL)

# ---- barrier: no numeric check; must not corrupt subsequent ops ----------------
def check_barrier():
    mpi4jax.barrier(comm=comm)
    # confirm a subsequent collective still works after the barrier
    y = jax.block_until_ready(mpi4jax.allreduce(local, comm=comm, op=MPI.SUM))
    return np.allclose(np.asarray(y), allreduce_expect, rtol=RTOL, atol=ATOL)

t0 = time.time()
run_check("allreduce", check_allreduce)
run_check("allreduce_jit", check_allreduce_jit)
run_check("allgather", check_allgather)
run_check("allgather_jit", check_allgather_jit)
run_check("alltoall", check_alltoall)
run_check("alltoall_jit", check_alltoall_jit)
run_check("bcast", check_bcast)
run_check("gather", check_gather)
run_check("scatter", check_scatter)
run_check("reduce", check_reduce)
run_check("scan", check_scan)
run_check("send_recv", check_send_recv)
run_check("sendrecv", check_sendrecv)
run_check("barrier", check_barrier, key="ok")
def check_payload(op, data, expected):
    result = jax.block_until_ready(op(data))
    return np.array_equal(np.asarray(result), expected)


for mib in (1, 16):
    count = mib * 1024**2 // np.dtype(np.float32).itemsize
    offsets = np.arange(count, dtype=np.float32) % 1024
    per_rank = [offsets + r * 2048 for r in range(size)]
    send_blocks = [block.reshape(size, -1) for block in per_rank]
    cases = (
        ("allreduce", lambda x: mpi4jax.allreduce(x, comm=comm, op=MPI.SUM),
         per_rank[rank], per_rank[0] + per_rank[1]),
        ("allgather", lambda x: mpi4jax.allgather(x, comm=comm),
         per_rank[rank], np.stack(per_rank)),
        ("alltoall", lambda x: mpi4jax.alltoall(x, comm=comm),
         send_blocks[rank], np.stack([block[rank] for block in send_blocks])),
    )
    for name, op, data, expected in cases:
        data = jnp.asarray(data)
        for mode, apply in (("eager", op), ("jit", jax.jit(op))):
            label = f"{name} {mode} input={mib}MiB/rank"
            print(f"[{rank}] START {label}", flush=True)
            run_check(label, lambda: check_payload(apply, data, expected))

print(f"[{rank}] elapsed={time.time() - t0:.3f}s", flush=True)

ok = not failures
if failures:
    print(f"[{rank}] FAILED checks: {','.join(failures)}", flush=True)
print("RESULT", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
