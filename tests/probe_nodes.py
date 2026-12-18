import os, sys, socket
import numpy as np

rank0 = int(os.environ.get("PMI_RANK", "0"))
def log(msg):
    with open(os.environ.get("PROBE_LOG_DIR", ".") + f"/probe-{rank0}.log", "a") as fh:
        fh.write(str(msg) + "\n")
    print(f"[{rank0}] {msg}", flush=True)

from mpi4py import MPI
comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
rank0 = rank

coord_host = os.environ.get("COORD_HOST") or socket.gethostbyname(socket.gethostname())
coord_host = comm.bcast(coord_host if rank == 0 else None, root=0)
port = int(os.environ.get("COORD_PORT", "29517"))

import jax
jax.distributed.initialize(
    coordinator_address=f"{coord_host}:{port}",
    num_processes=size,
    process_id=rank,
)
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.experimental.shard_map import shard_map
import jax.numpy as jnp

n_local = len(jax.local_devices())
nodes = np.array(jax.devices()).reshape(size, n_local)
mesh = Mesh(nodes, ("nodes", "tiles"))
log(f"mesh={mesh}")

sharding = NamedSharding(mesh, P("nodes", "tiles"))
# Put a *distinct* value per node so we can see what the reduction actually combined.
local = np.full((1, n_local), float(10 * (rank + 1) + np.arange(n_local)).reshape(1, -1)[0], dtype=np.float32) if False else (np.arange(n_local, dtype=np.float32) + 100 * (rank + 1)).reshape(1, n_local)
log(f"local shard row: {local}")
x = jax.make_array_from_process_local_data(sharding, local, (size, n_local))

@jax.jit
def f(x):
    return shard_map(lambda x: jax.lax.psum(x, "nodes"), mesh=mesh,
                     in_specs=P("nodes", "tiles"), out_specs=P("nodes", "tiles"))(x)
try:
    out = f(x).block_until_ready()
    for s in out.addressable_shards:
        log(f"shard dev={s.device} vals={np.asarray(s.data).ravel()[:4]}")
except Exception as e:
    import traceback
    log(f"FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")

log("DONE")
os._exit(0)
