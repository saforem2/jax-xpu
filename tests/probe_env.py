import os, socket, sys
rank0 = int(os.environ.get("PMI_RANK", os.environ.get("OMPI_COMM_WORLD_RANK", "0")))
log_path = os.environ.get("PROBE_LOG_DIR", ".") + f"/probe-{rank0}.log"
def log(msg):
    with open(log_path, "a") as fh:
        fh.write(str(msg) + "\n")
    print(f"[{rank0}] {msg}", flush=True)

from mpi4py import MPI
comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
log(f"host={socket.gethostname()} size={size}")
coord_host = os.environ.get("COORD_HOST") or socket.gethostbyname(socket.gethostname())
coord_host = comm.bcast(coord_host if rank == 0 else None, root=0)
port = int(os.environ.get("COORD_PORT", "29617"))

# Try enabling oneCCL ATL debug to see what the plugin's oneCCL does
import jax
log(f"jax {jax.__version__}")
jax.distributed.initialize(
    coordinator_address=f"{coord_host}:{port}",
    num_processes=size,
    process_id=rank,
    initialization_timeout=60,
)
log(f"init ok local={len(jax.local_devices())} global={jax.device_count()}")

from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.experimental.shard_map import shard_map
import jax.numpy as jnp
import numpy as np

n_local = len(jax.local_devices())
nodes = np.array(jax.devices()).reshape(size, n_local)
mesh = Mesh(nodes, ("nodes", "tiles"))
sharding = NamedSharding(mesh, P("nodes", "tiles"))
local = np.full((1, n_local), float(rank + 1), dtype=np.float32)
x = jax.make_array_from_process_local_data(sharding, local, (size, n_local))

@jax.jit
def f_nodes(x):
    return shard_map(lambda x: jax.lax.psum(x, "nodes"), mesh=mesh,
                     in_specs=P("nodes", "tiles"), out_specs=P("nodes", "tiles"))(x)

try:
    out = f_nodes(x).block_until_ready()
    vals = [np.asarray(s.data).ravel()[0] for s in out.addressable_shards]
    log(f"nodes: values={vals} expected={float(size * (size + 1) / 2)}")
except Exception as e:
    log(f"nodes FAILED: {type(e).__name__}: {e}")
log("DONE")
sys.stdout.flush()
os._exit(0)
