"""JAX bindings for the oneccl4jax FFI extension (XLA custom call, api_version=1).

Usage:
    import oneccl4jax  # registers the FFI targets on import
    y = oneccl4jax.allreduce(x)   # x: jax array on XPU

Dtypes: f32, f16, bf16 are exercised by the verify script; the handlers are
dtype-generic and pass the XLA element type through to oneCCL.

MPI-aware collective sizing: launched under mpiexec, the output shapes for
allgather/reduce_scatter are derived from PMI_SIZE (Intel MPI),
OMPI_COMM_WORLD_SIZE (Open MPI), MV2_COMM_WORLD_SIZE (MVAPICH2), SLURM_NTASKS or
WORLD_SIZE — whichever is set — which must match the size of the communicator
the C++ side reads via MPI_Comm_size. Absent all of them the wrapper warns and
assumes 1. The C++ side always uses MPI_Comm_size for the collectives themselves.
Broadcast root is fixed at rank 0.
"""
import os
import pathlib
import ctypes

import jax

_HERE = pathlib.Path(__file__).resolve().parent
_CANDIDATES = [_HERE / "_oneccl4jax.so", _HERE / "oneccl4jax.so",
               pathlib.Path("/home/foremans/jax-itex/_oneccl4jax.so")]
_LIB = next(p for p in _CANDIDATES if p.exists())

_lib = ctypes.CDLL(str(_LIB), mode=ctypes.RTLD_GLOBAL)


def _world_size() -> int:
    for k in ("PMI_SIZE", "OMPI_COMM_WORLD_SIZE", "MV2_COMM_WORLD_SIZE",
              "SLURM_NTASKS", "WORLD_SIZE"):
        v = os.environ.get(k)
        if v and v.isdigit():
            return int(v)
    # The collectives read the real size from MPI on the C++ side; these shapes
    # would silently disagree if the launcher exported nothing we recognize.
    import warnings
    warnings.warn(
        "oneccl4jax: no launcher world-size variable found "
        "(PMI_SIZE/OMPI_COMM_WORLD_SIZE/MV2_COMM_WORLD_SIZE/SLURM_NTASKS/WORLD_SIZE); "
        "assuming 1. allgather/reduce_scatter output shapes will be wrong under a "
        "multi-rank launcher that sets none of these.",
        RuntimeWarning,
        stacklevel=2,
    )
    return 1


_WORLD = _world_size()

_TARGETS = ("oneccl_allreduce", "oneccl_allgather",
            "oneccl_reduce_scatter", "oneccl_broadcast")
for name in _TARGETS:
    capsule = jax.ffi.pycapsule(getattr(_lib, name))
    for platform in ("SYCL", "sycl", "oneapi", "ONEAPI", "xpu", "XPU", "gpu"):
        try:
            jax.ffi.register_ffi_target(name, capsule, platform=platform, api_version=1)
        except Exception as e:
            print(f"[oneccl4jax] register platform={platform} for {name}: {type(e).__name__}")


def world_size() -> int:
    return _WORLD


def _call(name, out_spec, x):
    return jax.ffi.ffi_call(name, out_spec, has_side_effect=True)(x)


def allreduce(x):
    return _call("oneccl_allreduce", jax.ShapeDtypeStruct(x.shape, x.dtype), x)


def allgather(x):
    n = _WORLD
    out = jax.ShapeDtypeStruct((x.shape[0] * n,) + x.shape[1:], x.dtype)
    return _call("oneccl_allgather", out, x)


def reduce_scatter(x):
    n = _WORLD
    assert x.shape[0] % n == 0, f"reduce_scatter needs dim0 divisible by world size {n}"
    out = jax.ShapeDtypeStruct((x.shape[0] // n,) + x.shape[1:], x.dtype)
    return _call("oneccl_reduce_scatter", out, x)


def broadcast(x):
    # root fixed at 0 (single communicator)
    return _call("oneccl_broadcast", jax.ShapeDtypeStruct(x.shape, x.dtype), x)
