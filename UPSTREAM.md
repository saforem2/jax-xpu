# Upstream filing map (2026-12-14)

This file separates measured bugs from workarounds and from items that still
need a clean reproducer. Evidence lives in `PLUGIN_REBUILD.md`, `RESULTS.md`,
and `AURORA.md`; job IDs below are on ALCF Sunspot unless noted.

## Filed

### openxla/xla#55322 — oneCCL `InitializeTopology` is unimplemented

- State: **open**, filed 2026-12-12 by `saforem2`.
- Scope: the missing clique-id callback for multi-process oneCCL cliques.
- Local patch: `oneccl_initialize_topology.patch`. It builds and removes the
  callback error, but it is **not a complete multi-node fix**.
- Update posted 2026-12-14: native-control result, successful `oneccl4jax`
  workaround, and the fact that the patch alone still hangs
  (comment `7708323641`). Cross-linked to the oneCCL report below
  (comment `7708336625`).

### uxlfoundation/oneCCL#249 — sequential multi-local-device communicator creation hangs

- State: **open**, filed 2026-12-14 by `saforem2`:
  https://github.com/uxlfoundation/oneCCL/issues/249
- Not a duplicate of `uxlfoundation/oneCCL#225`. That issue covers
  **concurrent** communicator creation from several threads and fails with
  `zesFabricPortGetConfig` / `pthread_create EINVAL` / SIGSEGV. Our reproducer
  creates communicators **sequentially on one thread** and hangs before the
  post-creation print.
- Version: oneCCL **2021.15.2**, C++ API, Intel MPI 2021.18, SYCL 2025.3
  compiler, PVC tiles, 2 nodes, 1 MPI rank/node, CXI/Slingshot.
- Reproducer: `native_oneccl_clique.cpp` + `native_oneccl_clique.pbs`.
  `native_oneccl_clique_mt.cpp` repeats with
  `MPI_Init_thread(..., MPI_THREAD_MULTIPLE, ...)`.
- Result (clean reproducer, job 12487953): 1 device/rank passes; 2 devices/rank
  times out before "all communicators created"; `MPI_THREAD_MULTIPLE` does not
  change it. Original sweep (jobs 12487856/12487859): 2, 4, 6, and 12
  devices/rank all time out at 50 s.
- Workaround: one process per GPU, hence one communicator per process. This is
  what `oneccl4jax` does; it is verified at 24 ranks / 24 GPUs on Sunspot and
  Aurora.
- Do not include the separate Python-finalization hang in this report; that
  needs its own isolation.
- Cross-linked to `openxla/xla#55322` (comment `7708336517`). Related but
  distinct: `uxlfoundation/oneCCL#248` uses one visible GPU per process with
  oneCCL 2022.1.2/2022.2.3 through PyTorch/XCCL; ours uses 2021.15.2 and one
  process per node with all tiles visible (comment `7708353615`).

## Filed or under review

### mpi4jax/mpi4jax#345 — XPU USM staging

- State: **open PR**, filed 2026-12-14 by `saforem2`:
  https://github.com/mpi4jax/mpi4jax/pull/345
- Branch: `saforem2:xpu-usm-staging` at `ed834ac`, based on `mpi4jax/mpi4jax`
  `main` at `64ddc78`.

`mpi4jax-xpu-usm-staging.patch` fixes two real problems in the current XPU
path: XLA buffers are USM in the XLA stream's context, and Cray CXI cannot
consume USM-host registrations. The patch takes the queue from
`PlatformStream<sycl::queue*>` and stages device -> USM host -> `malloc` -> MPI.
It applies cleanly to `mpi4jax/mpi4jax` `main` at `64ddc78`, builds the XPU
extension, and passes the full two-node collective suite (allreduce,
allgather, alltoall, bcast, gather, scatter, reduce, scan, send/recv,
sendrecv, barrier, eager + jit where applicable): both ranks `RESULT PASS`,
job 12487975. PR body: `upstream/03-mpi4jax-pr.md`. The path is host-staged,
not a throughput path.

### jax-ml/jax#43460 — oneAPI bf16 ops fail SPIR-V ingest

- State: **open**, filed 2026-12-14 by `saforem2`:
  https://github.com/jax-ml/jax/issues/43460
- `jnp.full`, `jnp.ones`, `jnp.zeros`, `jnp.arange` and bf16 elementwise add
  all emit `SPV_KHR_bfloat16`, which `jax-oneapi-pjrt` 0.12.1 rejects.
  Host-created bf16 arrays through `jnp.array(...)` and f32 pass. Evidence:
  job 12487962 (separate process per op; the first failure aborts with RC=11).
- This is independent of oneCCL and not a `oneccl4jax` defect.

## Needs a clean reproducer before filing

### Python finalization hang

At 24 ranks, collectives complete but normal Python exit hangs; `os._exit(0)`
exits cleanly (jobs 12487916/12488014). A native C++ oneCCL teardown control with
`CCL_KERNEL_PATH` set passes 24/24 (job 12488013), so this is not a oneCCL
teardown defect — the earlier native abort was a missing `CCL_KERNEL_PATH` in the
launch script. The remaining question is whether plain `import jax` + exit hangs,
or only `MPI_Finalize` ordering / XLA teardown. `oneccl_run.py` forces
`os._exit()`; production launchers should do the same. Next step: 3-leg probe
(import-only / `MPI_Finalize` / XLA teardown) with `CCL_KERNEL_PATH` set, plus an
attached gdb on a hung rank. Do not file against oneCCL.

## Do not file as an upstream bug

### Aurora `tpp.c:83`

The abort is caused by putting the 2025.3 compiler's SYCL/UR runtime stack on
`LD_LIBRARY_PATH` alongside the 2025.1-era venv. The minimal reproducing set is
`libsycl.so.8` + `libur_loader.so.0` + both UR adapters (jobs
9196597/9196624). Keep the 2025.3 compiler lib off the path. This is an
environment/runtime-mixing problem, documented in `AURORA.md`, not a JAX or
oneCCL defect report.

## Local workaround, not an upstream bug

`oneccl4jax` is the supported multi-node path in this repo: one MPI rank per
PVC tile, one oneCCL communicator per process, private SYCL queue/context per
rank. Verified at 24 ranks / 24 GPUs on Sunspot (job 12487902) and Aurora
(capacity job 9203275, `Exit_status=0`). See `RESULTS.md` for correctness and
benchmark tables.
