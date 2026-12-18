import os, sys, socket
import numpy as np

rank0 = int(os.environ.get("PMI_RANK", os.environ.get("OMPI_COMM_WORLD_RANK", "0")))
def log(msg):
    with open(os.environ.get("PROBE_LOG_DIR", ".") + f"/probe-{rank0}.log", "a") as fh:
        fh.write(str(msg) + "\n")
    print(f"[{rank0}] {msg}", flush=True)

from mpi4py import MPI
comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
rank0 = rank  # fix after MPI is up
log(f"host={socket.gethostname()} size={size}")

coord_host = os.environ.get("COORD_HOST") or socket.gethostbyname(socket.gethostname())
coord_host = comm.bcast(coord_host if rank == 0 else None, root=0)
port = int(os.environ.get("COORD_PORT", "29517"))

import jax
jax.distributed.initialize(
    coordinator_address=f"{coord_host}:{port}",
    num_processes=size,
    process_id=rank,
)
log(f"init ok local={len(jax.local_devices())} global={jax.device_count()}")

from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.experimental.shard_map import shard_map
import jax.numpy as jnp

n_local = len(jax.local_devices())
nodes = np.array(jax.devices()).reshape(size, n_local)
mesh = Mesh(nodes, ("nodes", "tiles"))
log(f"mesh={mesh}")
sharding = NamedSharding(mesh, P("nodes", "tiles"))
local = np.full((1, n_local), float(rank + 1), dtype=np.float32)
x = jax.make_array_from_process_local_data(sharding, local, (size, n_local))
log("array built: local value = " + str(rank + 1))

# Control 1: psum across tiles WITHIN this process (works single-node)
@jax.jit
def f_tiles(x):
    return shard_map(lambda x: jax.lax.psum(x, "tiles"), mesh=mesh,
                     in_specs=P("nodes", "tiles"), out_specs=P("nodes", "tiles"))(x)

# Test: psum across nodes
@jax.jit
def f_nodes(x):
    return shard_map(lambda x: jax.lax.psum(x, "nodes"), mesh=mesh,
                     in_specs=P("nodes", "tiles"), out_specs=P("nodes", "tiles"))(x)

for name, fn, expect in [("tiles", f_tiles, (n_local + 1) * (rank + 1)),
                          ("nodes", f_nodes, 3.0)]:
    try:
        out = fn(x).block_until_ready()
        vals = [np.asarray(s.data).ravel()[0] for s in out.addressable_shards]
        uniq = sorted(set(vals))
        log(f"{name}: shard values unique={uniq} expected={expect}")
    except Exception as e:
        import traceback
        log(f"{name} FAILED: {type(e).__name__}: {e}")

log("DONE")
sys.stdout.flush()
os._exit(0)
