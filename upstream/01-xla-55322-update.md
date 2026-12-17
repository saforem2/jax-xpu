# Update for openxla/xla#55322

I built and tested the `InitializeTopology` patch from the issue body on ALCF
Sunspot and Aurora. It fixes the clique-id error, but there is a second,
independent blocker in oneCCL: **a process cannot create communicators for
multiple local PVC tiles**. XLA's oneAPI backend creates one communicator per
local device, so it hits this on every multi-device/multi-process topology.

## Native oneCCL control (no JAX, XLA, or PJRT plugin)

`src/native_oneccl_clique.cpp` (in `saforem2/jax-xpu`, PR #1) creates one
communicator per local device for a clique spanning 2 nodes, sequentially on one
thread, then runs one allreduce per device. It uses the oneCCL 2021.15.2 C++
API, Intel MPI, and one MPI rank per node.

- 1 local device per process: communicators created; allreduce `RESULT PASS`
  (clean reproducer, job 12487953).
- 2, 4, 6, 12 local devices per process: hangs in the communicator-creation
  loop; the process never reaches the "all communicators created" print and is
  killed by the 50 s timeout (job 12487856). The clean reproducer repeats the
  2-device case at a 45 s timeout (job 12487953).
- Repeating with `MPI_Init_thread(..., MPI_THREAD_MULTIPLE, ...)` gives the same
  result (jobs 12487859 and 12487953).

This is not the concurrent-creation race in `uxlfoundation/oneCCL#225`: our
reproducer creates communicators sequentially on one thread. The failure is in
oneCCL's multi-local-device communicator setup, before any collective runs.

A separate native oneCCL 2021.15.2 allgather/allreduce at one device/process
passes across the same two nodes (job 12487848), so the fabric/CXI path is not
the problem.

## What this means for the patch

- `jax-oneapi-pjrt` 0.12.1 rebuilt from `jax-v0.12.1` + XLA `97b8433b` + this
  patch builds successfully (job 12487756) and one-node smoke passes.
- With the new Intel GPU UMD/IGC (`2026.06.19`, IGC 2.34.4), one-node `psum`
  passes with the rebuilt plugin (job 12487812). The system IGC 2.11.54 fails
  separately while compiling oneCCL kernels.
- Two-node `jax.distributed.initialize` succeeds (`local=12 global=24`) and the
  clique-id callback error is gone, but `shard_map(psum)` still hangs/aborts in
  the same multi-local-device oneCCL path (jobs 12487766/12487767,
  12487813/12487816). The patch is necessary for the clique-id bootstrap but
  not sufficient for multi-node collectives.
- Rebuilding the plugin against oneCCL 2021.15.2 is not an option: that release
  has no C API (`onecclCommInitRankConfig`, `onecclAllReduce`, etc.), which XLA
  requires. The plugin statically links oneCCL 2022.x.

## Working path

The supported path on both systems is an XLA FFI shim, `oneccl4jax`, with one
MPI rank per PVC tile and therefore one oneCCL communicator per process. It is
verified at 24 ranks / 24 GPUs on Sunspot (job 12487902) and Aurora (capacity
job 9203275, `Exit_status=0`) for f32/f16/bf16 allreduce, allgather,
reduce_scatter, and broadcast. All 24 rank-local result files are correct on
both systems.

So the remaining XLA work is: make the oneAPI backend tolerate oneCCL's
multi-local-device limitation (or fix that limitation in oneCCL), in addition
to landing the clique-id `InitializeTopology` implementation.
