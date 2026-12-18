"""Minimal 2-node oneccl4jax example: allreduce a small f32 array.

Run under:
  mpiexec -n 2 -ppn 1 -hosts <n0>,<n1> $V/bin/python -u examples/oneccl4jax_example.py
Env: ZE_FLAT_DEVICE_HIERARCHY=FLAT, LD_LIBRARY_PATH incl. oneCCL 2021.15.2 +
MPI + venv lib (see scripts/oneccl_verify.pbs). PMI_RANK/PMI_SIZE come from mpiexec.
"""
import os, sys, socket
import numpy as np
import jax
import jax.numpy as jnp

rank = int(os.environ.get("PMI_RANK", "0"))
size = int(os.environ.get("PMI_SIZE", "1"))
print(f"[{rank}] host={socket.gethostname()} size={size} jax={jax.__version__} devices={jax.device_count()}", flush=True)

import oneccl4jax  # noqa: F401  registers FFI targets

x = jnp.arange(8, dtype=jnp.float32) + 1.0 + rank * 100.0
y = oneccl4jax.allreduce(x)
ref = sum(np.arange(8, dtype=np.float32) + 1.0 + r * 100.0 for r in range(size))
got = np.asarray(y)
print(f"[{rank}] input={np.asarray(x).tolist()}", flush=True)
print(f"[{rank}] allreduce={got.tolist()} expected={ref.tolist()}", flush=True)
ok = np.array_equal(got, ref)
print(f"[{rank}] {'PASS' if ok else 'FAIL'}", flush=True)
sys.exit(0 if ok else 1)
