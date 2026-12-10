# jax-xpu — JAX on Intel PVC (Aurora / Sunspot)

Notes and repro for running [JAX](https://jax.dev) on Intel Data Center GPU Max
(Ponte Vecchio) tiles on ALCF Sunspot/Aurora, via the Intel Extension for OpenXLA
(PJRT plugin). Work in progress.

## Status (measured on Sunspot, 2026-12-09)

| Step | Result |
|---|---|
| Plugin loads, `jax.devices()` shows 12 tiles | ✅ works on compute nodes (PBS job) |
| Single-process SPMD across 12 tiles (`shard_map` / sharded matmul) | ✅ correct |
| Single-process collective (`psum` across 12 local tiles) | ✅ correct |
| `jax.distributed.initialize` across 2 nodes (24 devices) | ✅ works, nodes see each other |
| Cross-node collective (`psum` over `nodes` axis) | ❌ wrong result (`8.0` vs expected `3.0`), then hangs; mpiexec/PJRT times out |

## Multi-node results (2 × Sunspot, PBS jobs 12487250–57)

Launch: `mpiexec -n 2 --ppn 1 --hostfile $PBS_NODEFILE` with `mpi4py`,
`jax.distributed.initialize(coordinator_address=<rank0 HSN addr>:29517, num_processes=2, process_id=rank)`.
The HSN address from `$PBS_NODEFILE` is what worked for coordination; the plain
management FQDN did not route for PJRT.

What worked:
- `jax.distributed.initialize` completed; 24 devices visible globally (12 per rank).
- A `shard_map` `psum` over the *local* `tiles` axis returns the expected `12.0` / `24.0` per rank.
- `jax.make_array_from_process_local_data` is required — `jax.device_put` of a global array asserts
  that all processes receive identical bytes and fails with "not the same on each process".

What does **not** work:
- `shard_map(psum, ...)` across the `nodes` axis returned `8.0` on both ranks
  (expected `3.0` for rank-local constants 1 and 2). The value is neither rank-local nor the
  global sum — it looks like an uninitialized/partial reduction.
- Afterwards one rank exits and the other hangs inside the collective until `mpiexec --timeout`
  fires. No useful CCL debug output appears even with `CCL_DEBUG=info`.
- `jax.experimental.multihost_utils.process_allgather` built a global array but its contents were
  wrong when fed by the same broken cross-node collective. Treat any cross-node collective as untrusted.

Conclusion: multi-node SPMD over `oneapi/release/2025.3.1` + `intel-extension-for-openxla 0.7.0`
is **not functional** today. This matches Intel's own release notes (multi-process is "initial
integration… may hang") plus the archived repo status. For real multi-node work on Sunspot/Aurora,
use PyTorch+XCCL (the `frameworks` stack) rather than this JAX path.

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
- Multi-process is documented by Intel as "initial integration … may hang"; measured:
  it initializes, then cross-node collectives return wrong values and then hang. See above.
- Use the HSN fabric address from `$PBS_NODEFILE` (`*-hsn0.hsn.cm.<system>.alcf.anl.gov`) as the
  `jax.distributed.initialize` coordinator, not the management FQDN.
- Unset `http_proxy`/`https_proxy`/`ftp_proxy`/`all_proxy` for the job or `jax.distributed.initialize`
  may stall; the compute-node proxy env is meant for package fetches, not PJRT control traffic.
- `CCL_ATL_TRANSPORT=ofi`, `FI_PROVIDER=cxi,tcp;ofi_rxm`, `CCL_PROCESS_LAUNCHER=pmix` are set by the
  frameworks module and did not rescue the cross-node collective.
- Aurora vs Sunspot: same PVC stack; only Sunspot has been measured so far.

## Open items

- [ ] Decide whether to attempt a source build of the archived plugin against oneAPI 2026.1.0
      (no 2026 branch/tag exists; would be a from-scratch port) or stay on 2025.3.1.
- [ ] If multi-node is a hard requirement, evaluate PyTorch+XCCL on the same nodes as the
      production path; JAX is single-node today.
- [ ] Ask ALCF whether a 2026.1.0-built `intel-extension-for-openxla` is planned.

## Building against oneAPI 2026.1.0 (in progress, 2026-12-10)

Goal: rebuild `intel-extension-for-openxla` from the archived `0.7.0` source against
`oneapi/release/2026.1.0` so the default module stack works without the 2025.3.1 detour.

Progress:
- Repo cloned to `$HOME/jax-itex/openxla-src` (tag `0.7.0`, commit `df7043b9`).
- `bazelisk` (v1.24.0) installed to `~/bin/bazelisk`; `USE_BAZEL_VERSION=6.5.0` (XLA's
  pinned `.bazelversion`). Bazel 9 was rejected by `check_bazel_version_at_least("6.5.0")`.
- `HERMETIC_PYTHON_VERSION=3.12` must be exported or the fetch fails with
  "Could not find requirements_lock.txt … Specified python version: 3.6".
- `configure.py` run non-interactively with `TF_NEED_SYCL=1 TF_NEED_CCL=1`,
  `SYCL_TOOLKIT_PATH=/opt/aurora/26.181.0/oneapi/compiler/latest`,
  `CCL_TOOLKIT_PATH=/opt/aurora/26.181.0/oneapi/ccl/latest`,
  `PYTHON_BIN_PATH=~/jax-itex/bin/python`, `PYTHON_LIB_PATH=~/jax-itex/lib/python3.12/site-packages`.
- Build launched as PBS job `12487264` with `--repo_env=HERMETIC_PYTHON_VERSION=3.12`,
  `CC=icx CXX=icpx`, under `oneapi/release/2026.1.0`. Bazel cache grew 2.1 GB → 4.6 GB in ~10 min.
- Not yet: confirm wheel builds, install into a fresh venv, rerun single-node smoke,
  then 2-node probe. Expect API drift between XLA (pinned Nov 2024 commit
  `20a48259`) and oneAPI 2026.1 — that is the main risk.
