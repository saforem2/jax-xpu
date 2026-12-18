# Upstream filing map (updated 2026-12-16)

Tracks what is filed upstream, what was investigated and deliberately not
filed, and what remains a local workaround. Evidence lives in
`PLUGIN_REBUILD.md`, `RESULTS.md`, and `AURORA.md`; job IDs below are on ALCF
Sunspot unless noted.

## Filed

### openxla/xla#55322 — oneCCL `InitializeTopology` is unimplemented

- State: **open**, filed 2026-12-12 by `saforem2`.
- Scope: the missing clique-id callback for multi-process oneCCL cliques.
- Local patch: `patches/oneccl_initialize_topology.patch`. It builds and removes the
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
- Reproducer: `src/native_oneccl_clique.cpp` + `scripts/native_oneccl_clique.pbs`.
  `src/native_oneccl_clique_mt.cpp` repeats with
  `MPI_Init_thread(..., MPI_THREAD_MULTIPLE, ...)`.
- Result (clean reproducer, job 12487953): 1 device/rank passes; 2 devices/rank
  times out before "all communicators created"; `MPI_THREAD_MULTIPLE` does not
  change it. Original sweep (jobs 12487856/12487859): 2, 4, 6, and 12
  devices/rank all time out at 50 s.
- Workaround: one process per GPU, hence one communicator per process. This is
  what `oneccl4jax` does; it is verified at 24 ranks / 24 GPUs on Sunspot and
  Aurora.
- The separate Python-finalization hang was isolated after this report was
  drafted and is a local shim bug, fixed locally (see "Resolved — do not file"
  below); it was never reported here.
- Cross-linked to `openxla/xla#55322` (comment `7708336517`). Related but
  distinct: `uxlfoundation/oneCCL#248` uses one visible GPU per process with
  oneCCL 2022.1.2/2022.2.3 through PyTorch/XCCL; ours uses 2021.15.2 and one
  process per node with all tiles visible (comment `7708353615`).

## Filed or under review

### mpi4jax/mpi4jax#345 — XPU USM staging

- State: **open PR**, filed 2026-12-14 by `saforem2`:
  https://github.com/mpi4jax/mpi4jax/pull/345
- Branch: `saforem2:xpu-usm-staging` at `ed834ac`, based on `mpi4jax/mpi4jax`
  `main` at `64ddc78`; updated 2026-12-16 with a merge of `main` `740122c`
  and removal of a stray debug block (branch tip `bb2187f`). No rebase;
  mergeable, CI green.

`patches/mpi4jax-xpu-usm-staging.patch` fixes two real problems in the current XPU
path: XLA buffers are USM in the XLA stream's context, and Cray CXI cannot
consume USM-host registrations. The patch takes the queue from
`PlatformStream<sycl::queue*>` and stages device -> USM host -> `malloc` -> MPI.
It applied cleanly to `mpi4jax/mpi4jax` `main` at `64ddc78` and applies cleanly to `740122c`; builds the XPU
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

## Resolved — do not file

### Python finalization hang — local shim bug, fixed

3-leg probe (Sunspot, jobs 12488020/12488021, 24 ranks, `CCL_KERNEL_PATH` set):

- `import jax` + `oneccl4jax` only → RC=0
- jax + XLA add, no collectives → RC=0
- mpi4py init + `MPI_Finalize` → RC=0; init without finalize via mpi4py → RC=0
- collective + explicit `MPI_Finalize` (ctypes) → RC=0 (all 24 ranks rc=0)
- collective + `os._exit(0)` → RC=0
- collective + normal interpreter exit → RC=255, ranks SIGKILLed at timeout

Owner: the shim. `src/oneccl4jax.cc` called `MPI_Init_thread` and never called
`MPI_Finalize`; Intel MPI then never reaches a clean exit and mpiexec kills the
ranks. Every leg that finalizes MPI exits cleanly — including with the leaked
oneCCL communicators — so this is not a oneCCL, MPI, or XLA defect and nothing
should be filed upstream.

Fix: shim now registers an `atexit` handler (only when it did the init itself,
so an embedding app like mpi4py that owns MPI is never double-finalized).
Rebuilt `_oneccl4jax.so` on Sunspot (jobs 12488023/12488024): normal exit now
RC=0 with 24/24 ranks and no `BAD TERMINATION`; 24-rank correctness rerun
(`tests/oneccl_verify_order.py`, `sys.exit(0)` path, job 12488025) PASS 24/24;
re-verified after the `ONECCL4JAX_DEBUG` gating rebuild, job 12488471
(RC=0, 24/24 PASS, all exact checks passed, banner silent by default).
`os._exit()` in `src/oneccl_run.py` is now optional, not required.
(Note: earlier drafts quoted both 283/283 and 286/286 exact checks; the job
log is no longer available to recount, so no check count is asserted here.)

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
