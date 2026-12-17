import os
import sys
import numpy as np
import jax
import jax.numpy as jnp
import ml_dtypes

rank = int(os.environ.get("PMI_RANK", "0"))
size = int(os.environ.get("PMI_SIZE", "1"))
import oneccl4jax  # noqa: F401

N = 384
ok_all = True
for dt_name, np_dt in (("f32", np.float32), ("f16", np.float16), ("bf16", ml_dtypes.bfloat16)):
    x = jnp.array(np.ones(N, dtype=np_dt))
    expected = np_dt(float(size))
    checks = {
        "allreduce": np.array_equal(np.asarray(oneccl4jax.allreduce(x)), np.full(N, expected, dtype=np_dt)),
        "allgather": np.array_equal(np.asarray(oneccl4jax.allgather(x)), np.ones(N * size, dtype=np_dt)),
        "reduce_scatter": np.array_equal(np.asarray(oneccl4jax.reduce_scatter(x)), np.full(N // size, expected, dtype=np_dt)),
        "broadcast": np.array_equal(np.asarray(oneccl4jax.broadcast(x)), np.ones(N, dtype=np_dt)),
    }
    for op, ok in checks.items():
        print(f"[{rank}] {op}[{dt_name}] exact={ok}", flush=True)
        ok_all &= bool(ok)
with open(f"rank_{rank}.result", "w") as f:
    f.write(f"{rank} {size} {ok_all}\n")
print(f"[{rank}] RESULT {'PASS' if ok_all else 'FAIL'}", flush=True)
sys.exit(0 if ok_all else 1)
