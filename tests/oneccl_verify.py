"""Correctness check for oneccl4jax (f32, bf16, f16) vs numpy reference.

Run under: mpiexec -n 2 -ppn 1 -hosts <n0>,<n1> $V/bin/python -u tests/oneccl_verify.py
Env: ZE_FLAT_DEVICE_HIERARCHY=FLAT, LD_LIBRARY_PATH incl. oneAPI ccl + 2025.3 compiler + venv lib.
Bitwise-comparable vs numpy reference where the reduction order matches; otherwise
we report max-abs-err and require it to be 0 for allgather/broadcast (pure copies)
and small for allreduce/reduce_scatter (bf16 sums may differ in order).
"""
import os, sys, socket
import numpy as np
import jax
import jax.numpy as jnp

rank = int(os.environ.get("PMI_RANK", "0"))
size = int(os.environ.get("PMI_SIZE", "1"))
print(f"[{rank}] host={socket.gethostname()} size={size} jax={jax.__version__} devices={jax.device_count()}", flush=True)

import oneccl4jax  # noqa: F401  registers FFI targets

ok_all = True

def check(name, got, ref, exact):
    global ok_all
    got = np.asarray(got)
    ref = np.asarray(ref)
    if got.shape != ref.shape:
        print(f"[{rank}] {name} SHAPE MISMATCH got={got.shape} ref={ref.shape}", flush=True)
        ok_all = False
        return
    if exact:
        ok = np.array_equal(got, ref)
        print(f"[{rank}] {name} bitwise_equal={ok}", flush=True)
    else:
        err = np.abs(got.astype(np.float32) - ref.astype(np.float32)).max() if got.size else 0.0
        ok = err == 0.0
        print(f"[{rank}] {name} max_abs_err={err:.3e} exact={ok}", flush=True)
    ok_all &= bool(ok)

dtypes = [
    ("f32", np.float32, jnp.float32),
    ("f16", np.float16, jnp.float16),
    ("bf16", ml_dtypes_bf16 := __import__("ml_dtypes").bfloat16, jnp.bfloat16),
]

for dt_name, np_dt, jnp_dt in dtypes:
    base = (np.arange(64, dtype=np.float32) * 0.25 - 8.0) + rank * 100.0
    x = jnp.array(base.astype(np_dt))

    # allreduce
    y = oneccl4jax.allreduce(x)
    # reference: sum the *rounded* per-rank inputs in f32, then round to the
    # result dtype (oneCCL reduces bf16/f16 with >= f32-ish accumulation and
    # stores rounded; comparing against unrounded f32 inputs bakes in the
    # input-rounding difference, ~1 ulp, which is not a shim error).
    ref = sum(np.asarray(((np.arange(64, dtype=np.float32) * 0.25 - 8.0) + r * 100.0).astype(np_dt)).astype(np.float32) for r in range(size))
    got = np.asarray(y).astype(np.float32)
    err = np.abs(got - ref).max()
    ok = np.array_equal(np.asarray(y), ref.astype(np_dt))
    print(f"[{rank}] allreduce[{dt_name}] max_abs_err={err:.3e} bitwise_vs_rounded_ref={ok}", flush=True)
    ok_all &= bool(ok)

    # allgather (pure copy -> must be bitwise)
    yg = oneccl4jax.allgather(x)
    refg = np.concatenate([((np.arange(64, dtype=np.float32) * 0.25 - 8.0) + r * 100.0).astype(np_dt) for r in range(size)])
    check(f"allgather[{dt_name}]", np.asarray(yg), refg, exact=True)

    # reduce_scatter
    xr = jnp.array(np.tile(np.asarray(x), size))
    yrs = oneccl4jax.reduce_scatter(xr)
    full = sum(np.asarray(((np.arange(64, dtype=np.float32) * 0.25 - 8.0) + r * 100.0).astype(np_dt)).astype(np.float32) for r in range(size))
    full = np.tile(full.astype(np_dt).astype(np.float32), size)
    refs = full[rank * 64:(rank + 1) * 64].astype(np_dt)
    got = np.asarray(yrs).astype(np.float32)
    err = np.abs(got - refs.astype(np.float32)).max()
    ok = np.array_equal(np.asarray(yrs), refs)
    print(f"[{rank}] reduce_scatter[{dt_name}] max_abs_err={err:.3e} bitwise_vs_rounded_ref={ok}", flush=True)
    ok_all &= bool(ok)

    # broadcast (pure copy -> must be bitwise)
    yb = oneccl4jax.broadcast(x)
    refb = ((np.arange(64, dtype=np.float32) * 0.25 - 8.0) + 0 * 100.0).astype(np_dt)
    check(f"broadcast[{dt_name}]", np.asarray(yb), refb, exact=True)

print(f"[{rank}] RESULT {'PASS' if ok_all else 'FAIL'}", flush=True)
sys.exit(0 if ok_all else 1)
