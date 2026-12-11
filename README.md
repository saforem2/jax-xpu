# jax-xpu — JAX on Intel PVC (Aurora / Sunspot)

Running JAX on Intel Data Center GPU Max (Ponte Vecchio) tiles on ALCF
Sunspot/Aurora. Two paths were investigated; only the second works multi-node.

## TL;DR (verified on Sunspot, 2026-12-10)

| Path | Single node | Multi-node |
|---|---|---|
| `jax`/`jax-oneapi-pjrt` 0.12.1 / `intel-extension-for-openxla` 0.7.0 PJRT plugin | ✅ 12 tiles | ❌ collective either hangs or returns garbage (no cross-node clique in XLA for SYCL) |
| **`mpi4jax` + PJRT single-node plugin + Intel MPI** | ✅ | ✅ verified 2026-12-10 (job 12487501) |

Working recipe (2 nodes, 1 process/node, 12 tiles each) is in `mpi4jax_smoke.pbs`
and `mpi4jax_verify.pbs` in this directory; outputs in `~/jax-itex/*.o*` on Sunspot.

## What works (measured)

- Sunspot, `~/venvs/jax-oneapi-0.12.1` (jax/jaxlib 0.12.1, `jax-oneapi-pjrt` 0.12.1,
  `intel-sycl-rt`/`mkl` 2025.1.x): 12 PVC tiles visible, single-tile and 12-tile
  `psum` correct, 1024³ matmul correct. The archived `intel-extension-for-openxla`
  0.7.0 line is not recommended; it works single-node but is unsupported.
- Cross-node `psum` via `mpi4jax` (Intel MPI 2021.18, Cray libfabric 2.7.0 `cxi`):
  rank sums match the analytic value; `jax.jit` preserves it. See
  `mpi4jax_verify.py` output (`RESULT PASS`).
- Two-process/one-node sanity: also passes.

## What does not work

- The PJRT plugin's own multi-process/collective path. `jax.distributed.initialize`
  + `shard_map(psum)` across 2 nodes returns wrong values (first observed `8.0` vs
  expected `3.0`) and then one rank hangs until `mpiexec` times out. This is a
  missing clique-bootstrap in XLA's SYCL collectives, not a transport problem:
  `mpi4py` and `torch`/oneCCL collectives over the same fabric and nodes are correct.
- Intel's oneAPI JAX release notes (`oneapi-jax-v0.12.1-alpha`) list cross-host scale-out as an
  unsupported limitation: collectives spanning more than one process fail with
  `JaxRuntimeError: INTERNAL: For non-local GPU cliques ... clique id callback must be
  passed via execution params`. Single-host multi-GPU collectives via
  `jax.distributed.initialize` are supported; cross-host is not. The symptom we observed
  (garbage first, then hang until mpiexec timeout) is consistent with that, not a transport bug.
- Intel Extension for OpenXLA is archived (superseded by `jax[oneapi]`); pin
  `jax-oneapi-plugin`/`jax-oneapi-pjrt` 0.12.1, not that extension.
- Aurora: no JAX in the `frameworks` module; the Sunspot recipe has not been run there.

## Environment that works (Sunspot)

```bash
module load oneapi/release/2025.3.1          # NOT the default 2026.1.0
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export FI_PROVIDER=cxi
export LD_LIBRARY_PATH=/opt/cray/libfabric/2.7.0/lib64:/opt/aurora/26.181.0/oneapi/mpi/latest/lib:$VENV/lib:$LD_LIBRARY_PATH
# do NOT put /opt/aurora/26.181.0/oneapi/compiler/2026.1/lib on the path (libur_loader mismatch)
$VENV/bin/python your_script.py
```

`$VENV` = `/home/foremans/venvs/jax-oneapi-0.12.1` on Sunspot, built with
`pip install jax[oneapi]==0.12.1` (pulls `jax-oneapi-plugin`/`jax-oneapi-pjrt` 0.12.1,
`impi-rt` 2021.15.0, `intel-sycl-rt`/`mkl` 2025.1.x). Do **not** substitute the archived
`intel-extension-for-openxla` 0.7.0 wheel for this; the 0.12.1 plugin is what was verified.
Note: the earlier failures with `intel-extension-for-openxla` 0.7.0 and with source-built
`jax-oneapi-pjrt` remain valid negative results; they are kept for context, not as the recipe.

For multi-node, add `mpi4py` built against Intel MPI:

```bash
export I_MPI_ROOT=/opt/aurora/26.181.0/oneapi/mpi/2021.18
export MPI4JAX_BUILD_MPICC=$I_MPI_ROOT/bin/mpiicpx
pip install mpi4py --no-binary mpi4py
```

Then build `mpi4jax` against the **2025.3** SYCL compiler so its XPU FFI extension
links the same `libsycl.so.8` the JAX plugin loads (not the 2026.1 `libsycl.so.9`):

```bash
source /opt/aurora/26.26.0/oneapi/compiler/2025.3/env/vars.sh
export CMPLR_ROOT=/opt/aurora/26.26.0/oneapi/compiler/2025.3
pip install --no-build-isolation --no-cache-dir mpi4jax
```

`mpi4jax`'s upstream XPU path assumes `sycl::queue` context matches the XLA buffers and
copies device memory straight to MPI. On Sunspot that segfaulted (USM buffers are not
host-accessible) and, with USM staging alone, produced garbage (`cxil_map: write error` —
the plugin never gives MPI a usable pointer). The working version stages
device → USM host buffer → plain `malloc` → MPI, and takes the `sycl::queue` from
`PlatformStream<sycl::queue*>` instead of creating its own. See the fork at
`/tmp/mpi4jax-src` on Sunspot (also vendored here as `mpi4jax-xpu-usm-staging.patch`) — it is not upstream.
Until that lands upstream, use `mpi4jax_shim.py` in this directory, which registers the
`xpu` lowerings and the `SYCL` FFI targets under the `oneapi` names the plugin uses.

## Known failure modes and causes

| Symptom | Cause | Fix |
|---|---|---|
| `libur_loader.so.0: version 'LIBUR_LOADER_0.11' not found` | 2026.1 compiler on `LD_LIBRARY_PATH` | use 2025.3 / venv `lib` first |
| `plugin … failed to load` + CPU fallback only | above, or missing `intel-cmplr-lib-ur==2025.x` | pin the 2025.x UR wheels |
| `[0] init ok local=1 global=2` with correct hostname, then coordination-service `ALREADY_EXISTS` | both ranks resolved the same `process_id` (PBS `PALS_RANKID` was ignored) | resolve rank from `PALS_RANKID`/HSN hostname, not `socket.gethostname()` |
| 2-node `psum` garbage + hang | PJRT cross-node clique unsupported | use mpi4jax path |
| `NotImplementedError: MLIR translation rule ... 'oneapi'` | mpi4jax registers lowerings/FFI under `xpu`/`SYCL` | `mpi4jax_shim.py` |
| Segfault in `mpi_allreduce_ffi` / `cxil_map: write error` | USM device pointers handed to MPI; wrong or missing `sycl::queue` | patched extension (malloc staging + `PlatformStream` queue) |
| `MPI_Comm_toint` unresolved after pip-installing mpi4py | wheel built for a different MPI | build from source with `I_MPI_ROOT` set |

## Aurora

Not tested. Expect the same constraints (Sunspot and Aurora share the PVC stack,
but Aurora's module names differ). No JAX in the `frameworks` module; nothing about
Aurora is verified.

## Files here

- `smoke.py`, `smoke_oneapi.pbs` — single-node plugin smoke
- `multinode.py`, `multinode.pbs`, `mpi4jax_smoke.pbs` — 2-node tests (PBS, 2 nodes)
- `mpi4jax_test.py` — correctness check (1024-float vector, allreduce == global sum)
- `mpi4jax_verify.py` — same with `jit` and a 4096-element case
- `mpi4jax_shim.py` — registers mpi4jax's `xpu` lowerings/FFI targets under `oneapi`
- `probe_nodes.py` — device/visibility probe
- `mpi4jax-xpu-usm-staging.patch` — the local mpi4jax patch (USM staging via XLA-provided `sycl::queue`, MPI-facing buffers staged through malloc so Cray CXI never sees pinned USM)

Known-good jobs on Sunspot: `12487501` (first pass) and `12487502` (clean-directory rerun of `mpi4jax_verify.pbs` using only the files in this repo). Both print `RESULT PASS` on `x1921c1s0b0n0` + `x1921c1s1b0n0`. Do not set `MPI4JAX_USE_SYCL_MPI`; the extension always stages through host memory because Cray CXI rejects USM pointers. `mpi4jax_cxi.pbs` shows the variant that also sets `FI_PROVIDER=cxi` without `LD_PRELOAD`.
