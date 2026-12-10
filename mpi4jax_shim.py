"""Alias mpi4jax XPU registrations to Intel oneapi plugin platform names.

mpi4jax registers lowerings under platform "xpu" (silently dropped, unknown to
jax) and FFI targets under "SYCL".  The oneapi plugin backend uses platform
"oneapi". Map one to the other BEFORE importing mpi4jax.
"""
import jax
jax.devices()  # register backend before any lowering is requested

import jax.interpreters.mlir as _pub_mlir
_orig_rl = _pub_mlir.register_lowering
def _patched_rl(prim, rule, platform=None, **kw):
    if platform == "xpu":
        platform = "oneapi"
    return _orig_rl(prim, rule, platform=platform, **kw)
_pub_mlir.register_lowering = _patched_rl

# Also patch the private module so both reference the same wrapped function
import jax._src.interpreters.mlir as _priv_mlir
_priv_mlir.register_lowering = _patched_rl

import jaxlib.xla_client as _xc
_orig_reg = _xc.register_custom_call_target
def _patched_reg(name, fn, platform="cpu", api_version=0, **kw):
    if platform == "SYCL":
        platform = "ONEAPI"
    return _orig_reg(name, fn, platform, api_version, **kw)
_xc.register_custom_call_target = _patched_reg
