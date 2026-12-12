"""Correctness check for oneccl4jax against mpi4jax-free reference.

Run under: mpiexec -n 2 -ppn 1 -hosts <n0>,<n1> $V/bin/python -u oneccl_verify.py
Env: ZE_FLAT_DEVICE_HIERARCHY=FLAT, LD_LIBRARY_PATH incl. oneAPI ccl + 2025.3 compiler + venv lib.

Strategy: each rank builds a full local array (rank-dependent), allreduce is a
global sum, compare against numpy. We compare across the same jax/xpu path the
FFI uses for dtype and shape.
"""
import os, sys, socket
import numpy as np
import jax
import jax.numpy as jnp

rank = int(os.environ.get("PMI_RANK", "0"))
size = int(os.environ.get("PMI_SIZE", "1"))
print(f"[{rank}] host={socket.gethostname()} size={size} jax={jax.__version__} devices={jax.device_count()}", flush=True)

import oneccl4jax  # noqa: F401  registers FFI targets

RTOL, ATOL = 1e-5, 1e-5
base = (np.arange(64, dtype=np.float32) * 0.25 - 8.0) + rank * 100.0
x = jnp.array(base)

ok = True

y = oneccl4jax.allreduce(x)
ref = sum((np.arange(64, dtype=np.float32) * 0.25 - 8.0) + r * 100.0 for r in range(size))
ok_ar = np.allclose(np.asarray(y), ref, rtol=RTOL, atol=ATOL)
print(f"[{rank}] allreduce max_err={np.abs(np.asarray(y)-ref).max():.3e} ok={ok_ar}", flush=True)
ok &= ok_ar

# allgather: concat along axis 0
yg = oneccl4jax.allgather(x)
refg = np.concatenate([(np.arange(64, dtype=np.float32) * 0.25 - 8.0) + r * 100.0 for r in range(size)])
ok_ag = yg.shape == refg.shape and np.allclose(np.asarray(yg), refg, rtol=RTOL, atol=RTOL)
print(f"[{rank}] allgather shape={tuple(yg.shape)} max_err={np.abs(np.asarray(yg)-refg).max():.3e} ok={ok_ag}", flush=True)
ok &= ok_ag

# reduce_scatter: each rank receives 1/size of the summed vector
yrs = oneccl4jax.reduce_scatter(jnp.tile(x, size))
full = sum((np.arange(64, dtype=np.float32) * 0.25 - 8.0) + r * 100.0 for r in range(size))
full = np.tile(full, size)
refs = full[rank * 64:(rank + 1) * 64]
ok_rs = yrs.shape == refs.shape and np.allclose(np.asarray(yrs), refs, rtol=RTOL, atol=ATOL)
print(f"[{rank}] reduce_scatter max_err={np.abs(np.asarray(yrs)-refs).max():.3e} ok={ok_rs}", flush=True)
ok &= ok_rs
    # reference: sum the *rounded* per-rank inputs in f32, then round to the
    # result dtype (oneCCL reduces bf16/f16 with >= f32-ish accumulation and
    # stores rounded; comparing against unrounded f32 inputs bakes in the
    # input-rounding difference, ~1 ulp, which is not a shim error).
    ref = sum(np.asarray(((np.arange(64, dtype=np.float32) * 0.25 - 8.0) + r * 100.0).astype(np_dt)).astype(np.float32) for r in range(size))
    ok = np.array_equal(np.asarray(y), ref.astype(np_dt))
    print(f"[{rank}] allreduce[{dt_name}] max_abs_err={err:.3e} bitwise_vs_rounded_ref={ok}", flush=True)

# broadcast from root
yb = oneccl4jax.broadcast(x)
refb = (np.arange(64, dtype=np.float32) * 0.25 - 8.0) + 0 * 100.0
ok_b = np.allclose(np.asarray(yb), refb, rtol=RTOL, atol=ATOL)
print(f"[{rank}] broadcast max_err={np.abs(np.asarray(yb)-refb).max():.3e} ok={ok_b}", flush=True)
ok &= ok_b

print(f"[{rank}] RESULT {'PASS' if ok else 'FAIL'}", flush=True)
sys.exit(0 if ok else 1)
    full = sum(np.asarray(((np.arange(64, dtype=np.float32) * 0.25 - 8.0) + r * 100.0).astype(np_dt)).astype(np.float32) for r in range(size))
    full = np.tile(full.astype(np_dt).astype(np.float32), size)
    ok = np.array_equal(np.asarray(yrs), refs)
    print(f"[{rank}] reduce_scatter[{dt_name}] max_abs_err={err:.3e} bitwise_vs_rounded_ref={ok}", flush=True)
