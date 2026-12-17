#!/usr/bin/env python
"""Cross-node psum probe for the oneapi PJRT plugin.

Run under mpiexec on 2 nodes. Rank/size come from MPI (same launcher as the
FFI shim will use). Exit codes: 0 ok, 3 mismatch, 4 exception, 5 setup failure.
"""
import os
import sys
import time

import numpy as np

import jax
import jax.numpy as jnp

import ctypes
libmpi = ctypes.CDLL("libmpi.so")
MPI_COMM_WORLD_HANDLE = 0x44000000  # MPI_COMM_WORLD is a fixed predefined constant in Open MPI/MPICH; for Intel MPI it is 0x44000000 too (MPI_COMM_WORLD)
class _Comm(ctypes.c_int): pass
# Use PMI/PMI2 env for rank/size to stay MPI-implementation agnostic.
rank = int(os.environ.get("PMI_RANK", os.environ.get("OMPI_COMM_WORLD_RANK", "0")))
size = int(os.environ.get("PMI_SIZE", os.environ.get("OMPI_COMM_WORLD_SIZE", "1")))

for _k in ("HYDRA_BSTRAP_PROXY_ID", "HYDRA_PROXY_RETRY_COUNT"):
    os.environ.pop(_k, None)
t0 = time.time()
jax.distributed.initialize(
    coordinator_address=os.environ["COORD_HOST"] + ":" + os.environ.get("COORD_PORT", "29517"),
    num_processes=size,
    process_id=rank,
)
print(f"[{rank}] init ok {time.time()-t0:.2f}s local={len(jax.local_devices())} "
      f"global={jax.device_count()} ZE_FLAT={os.environ.get('ZE_FLAT_DEVICE_HIERARCHY')} "
      f"host={os.uname().nodename}", flush=True)

from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.experimental.shard_map import shard_map

ndev = jax.device_count()
nnode = ndev // size
mesh = Mesh(np.array(jax.devices()).reshape(size, nnode), ("nodes", "tiles"))
local = np.full((1, nnode), float(rank + 1), dtype=np.float32)
sharding = NamedSharding(mesh, P("nodes", "tiles"))
x = jax.make_array_from_process_local_data(sharding, local, (size, nnode))

@jax.jit
def f_nodes(x):
    return shard_map(lambda v: jax.lax.psum(v, "nodes"), mesh=mesh,
                     in_specs=P("nodes", "tiles"), out_specs=P("nodes", "tiles"))(x)

try:
    out = f_nodes(x).block_until_ready()
    got = np.asarray(out.addressable_shards[0].data).ravel()[0]
    expect = float(sum(range(1, size + 1)))
    ok = np.allclose(got, expect)
    print(f"[{rank}] nodes psum got={got} expect={expect} ok={ok}", flush=True)
    sys.exit(0 if ok else 3)
except Exception as e:
    print(f"[{rank}] FAILED {type(e).__name__}: {e}", flush=True)
    sys.exit(4)
