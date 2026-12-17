"""Order-independent correctness check for oneccl4jax.

Uses inputs that are identical on every rank so any reduction tree yields the
same exactly representable result (N * 1.0). This separates communication
correctness from reduction-order rounding in f16/bf16.
"""
import os, sys, socket
import numpy as np
import jax
import jax.numpy as jnp
import ml_dtypes

rank = int(os.environ.get("PMI_RANK", "0"))
size = int(os.environ.get("PMI_SIZE", "1"))
print(f"[{rank}] host={socket.gethostname()} size={size} devices={jax.device_count()}", flush=True)
import oneccl4jax  # noqa: F401

N = 384  # divisible by 24

ok_all = True
for dt_name, np_dt in (("f32", np.float32), ("f16", np.float16), ("bf16", ml_dtypes.bfloat16)):
    # Every rank contributes the same value: sum is exactly size * value.
    x = jnp.array(np.ones(N, dtype=np_dt))
    expected = np_dt(float(size))

    y = np.asarray(oneccl4jax.allreduce(x))
    ok = np.array_equal(y, np.full(N, expected, dtype=np_dt))
    print(f"[{rank}] allreduce[{dt_name}] exact={ok}", flush=True)
    ok_all &= bool(ok)

    yg = np.asarray(oneccl4jax.allgather(x))
    ok = np.array_equal(yg, np.ones(N * size, dtype=np_dt))
    print(f"[{rank}] allgather[{dt_name}] exact={ok}", flush=True)
    ok_all &= bool(ok)

    yrs = np.asarray(oneccl4jax.reduce_scatter(x))
    ok = np.array_equal(yrs, np.full(N // size, expected, dtype=np_dt))
    print(f"[{rank}] reduce_scatter[{dt_name}] exact={ok}", flush=True)
    ok_all &= bool(ok)

    yb = np.asarray(oneccl4jax.broadcast(x))
    ok = np.array_equal(yb, np.ones(N, dtype=np_dt))
    print(f"[{rank}] broadcast[{dt_name}] exact={ok}", flush=True)
    ok_all &= bool(ok)

print(f"[{rank}] RESULT {'PASS' if ok_all else 'FAIL'}", flush=True)
sys.exit(0 if ok_all else 1)
