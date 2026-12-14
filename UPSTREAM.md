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
- Needed update: report the native oneCCL multi-local-device control, the
  successful `oneccl4jax` workaround, and the fact that the patch alone still
  hangs. Do not present the patch as sufficient.

## Ready to file

### uxlfoundation/oneCCL — sequential multi-local-device communicator creation hangs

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

## Needs a clean reproducer before filing

### mpi4jax XPU staging

`mpi4jax-xpu-usm-staging.patch` fixes two real problems in the current XPU
path: XLA buffers are USM in the XLA stream's context, and Cray CXI cannot
consume USM-host registrations. The patch takes the queue from
`PlatformStream<sycl::queue*>` and stages device -> USM host -> `malloc` -> MPI.
It is verified on Sunspot (jobs 12487501/12487552), but it was developed against
a local mpi4jax tree. Rebase it on current `mpi4jax/mpi4jax` main and run its
tests before opening a PR. File the PR with the patch and the measured
correctness/throughput caveat (host-staged, ~8 ms fixed cost per call).

### JAX oneAPI bf16 SPIR-V ingest

`jnp.full(..., dtype=jnp.bfloat16)` can emit `SPV_KHR_bfloat16`, which this
plugin's SPIR-V ingest rejects; constructing the same values through NumPy and
`jnp.array(...)` avoids it. Evidence: jobs 12487686/12487734 versus
12487732/12487735. This is independent of oneCCL, but it needs a minimal
one-device JAX reproducer and a check against current `jax-ml/jax` before
filing. It is not a `oneccl4jax` defect.

### Python finalization hang

At 24 ranks, collectives complete but normal Python exit can hang; `os._exit(0)`
exits cleanly (job 12487916). `oneccl_run.py` is the workaround. Do not file
this against oneCCL until a native (no-JAX, no-Python) teardown control or an
MPI/oneCCL-specific minimal reproducer identifies the owner.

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
