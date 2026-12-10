# jax-xpu — JAX on Intel PVC (Aurora / Sunspot)

Notes and repro for running [JAX](https://jax.dev) on Intel Data Center GPU Max
(Ponte Vecchio) tiles on ALCF Sunspot/Aurora, via the Intel Extension for OpenXLA
(PJRT plugin). Work in progress.

## Status

| Step | Status |
|---|---|
| Plugin loads, `jax.devices()` shows 12 tiles | ✅ works on Sunspot (see below) |
| Single-process SPMD across 12 tiles (`pjit`/`shard_map`) | ✅ 12-device mesh, sharded matmul OK |
| Single-process collectives (`psum` via `with mesh:`) | ⏳ testing |
| Multi-process (`jax.distributed.initialize` across nodes) | ⏳ untested |
| Multi-node SPMD | ❌ not yet (needs multi-process) |

## TL;DR recipe (Sunspot, verified 2026-12-09)

Sunspot ships `oneapi/release/2026.1.0` (module default) and `frameworks/2026.1.0`
(PyTorch 2.13, no JAX). The Intel OpenXLA plugin wheels do **not** work with it —
use `oneapi/release/2025.3.1` instead. Details and why below.

```bash
module load python/3.12.12
python3 -m venv ~/jax-itex
~/jax-itex/bin/pip install intel-extension-for-openxla==0.7.0 jax==0.5.0 jaxlib==0.5.0
~/jax-itex/bin/pip install "ml_dtypes==0.4.1" "numpy==1.26.4" "scipy==1.11.4"   # plugin constraints
```

Runtime environment for a job:

```bash
module load oneapi/release/2025.3.1          # NOT the default 2026.1.0
export LD_LIBRARY_PATH=/opt/aurora/26.26.0/oneapi/ccl/latest/lib:$LD_LIBRARY_PATH
```

Smoke test (`smoke.py`):

```python
import jax
print(jax.devices())   # [sycl(id=0) ... sycl(id=11)]
```

Output on one node (`x1921c0s7b0n0`, 2026-12-09):

```
jax version: 0.5.0
devices: [sycl(id=0), ..., sycl(id=11)]
device_count: 12
mesh: Mesh('x': 12)
matmul 1024^3 norm=1048576.000 in 2.86s
sharded matmul ok shape=(3072, 512) in 0.06s
```

## Why not the default oneAPI 2026.1.0

`intel-extension-for-openxla` 0.7.0 (latest; repo **archived 2026-11-16**, no more
releases) was built against oneAPI 2025.2.1. With 2026.1.0 loaded:

```
libsycl.so.9: undefined symbol: urBindlessImagesSupportsImportingHandleTypeExp, version LIBUR_LOADER_0.12
```

(or `libsycl.so.9: cannot open shared object file`, depending on `LD_LIBRARY_PATH`
ordering). The 2026.1 tree ships only `libsycl.so.9`; the plugin needs `libsycl.so.8`.
No compatibility shim ships in the 2026.1 toolkit. Options:

1. **Use `oneapi/release/2025.3.1`** (recommended, what this repo uses) — same soname
   generation as the plugin (`libsycl.so.8`, `libmkl_*.so.2/.so.5`, `libccl.so.1/2`).
2. Build the plugin from source against 2026.1 — the repo is archived/read-only,
   untested path.
3. Pip-install the 2025.2 runtime wheels (`mkl==2025.2.0`, `mkl-dpcpp==2025.2.0`,
   `intel-sycl-rt==2025.2.0`, `intel-cmplr-lib-rt/ur==2025.2.0`, `intel-openmp==2025.2.0`).
   This also provides a fully venv-local stack (no module load needed) but is
   larger (~1 GB of wheels) and duplicates the system toolkit.

## Version pins that matter

| Package | Pin | Reason |
|---|---|---|
| `intel-extension-for-openxla` | 0.7.0 | Latest; archived repo |
| `jax` / `jaxlib` | 0.5.0 | Hard-pinned by plugin 0.7.0 |
| `numpy` | 1.26.4 | plugin requires `<2` effectively via scipy pin |
| `scipy` | 1.11.4 | plugin requirement `scipy<1.12` on py3.12 |
| `ml_dtypes` | 0.4.1 | newer (0.7.x) needs numpy 2 |

## Caveats / open questions

- The plugin repo was **archived 2026-11-16**. No fixes are coming; treat the plugin
  as a frozen artifact and pin the whole stack (driver, oneAPI, plugin, jax).
- `jax.jit` works; the `sycl` backend is flagged experimental by JAX.
- `pmap` is deprecated/not usable here; use `shard_map` / `jit` with a `Mesh`.
- Multi-process (`jax.distributed.initialize`) is the path to multi-node; Intel
  calls it "initial integration" with known hangs. Unverified — see TODO.
- `MASTER_ADDR` must resolve over the high-speed fabric (`*.hsn.cm.aurora.alcf.anl.gov`);
  using the wrong interface will hang collectives.
- Aurora vs Sunspot: same stack (both PVC), Sunspot is the safer place to iterate.

## TODO

- [ ] Verify `psum` across 12 tiles (single process)
- [ ] `jax.distributed.initialize` 2-node smoke via PALS (`mpiexec -n 2`)
- [ ] Document multi-node env (`PALS_LOCAL_RANKID`, `MASTER_ADDR`, `xla_flags` if any)
- [ ] Try `shard_map` SPMD across 2 nodes
- [ ] Decide fate of pip-wheel vs system-toolkit stack for reproducibility
