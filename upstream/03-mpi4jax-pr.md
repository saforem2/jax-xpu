# mpi4jax PR draft — XPU USM staging

Target: https://github.com/mpi4jax/mpi4jax

Originally verified against upstream `main` at `64ddc78529f2661f79509528561a679105e6fc2d`
(2026-12-13). The branch was merged forward to `740122c` on 2026-12-16 (merge
commit `f16d00f`, no rebase) and a stray debug block was removed afterwards
(`bb2187f`). The XPU bridge itself is unchanged by the merge. The full two-node
XPU collective suite passes with the patched package.

## Title

`xpu: stage USM buffers through malloc and use the XLA stream context`

## Body

The XPU bridge currently treats XLA's device pointers as host-accessible and
calls `std::memcpy` on them. On the oneAPI plugin those buffers are SYCL USM
allocations in XLA's context, so the copy either segfaults or returns garbage.
Cray CXI also cannot register USM-host allocations as MPI buffers.

This change:

- binds `ffi::PlatformStream<sycl::queue*>` on the XPU FFI handlers;
- stages device -> USM host (in the XLA stream's context) -> plain `malloc` ->
  MPI, and reverses the path on receive;
- keeps the queue/context from XLA instead of creating a new one, so the
  copies are valid;
- leaves the MPI-facing buffers as ordinary host memory.

Verified on ALCF Sunspot (2 nodes, one rank/node, Intel MPI 2021.18, oneAPI
2025.3 compiler, `jax-oneapi-pjrt` 0.12.1):

- build: `python setup.py build_ext --inplace`, XPU extension loads with
  `HAS_XPU_EXT=True`;
- correctness: allreduce/allgather/alltoall (eager + jit), bcast, gather,
  scatter, reduce, scan, send/recv, sendrecv, and barrier all `match=True`,
  `RESULT PASS` on both ranks (job 12487975).

The path is host-staged, so it is a correctness fix rather than a throughput
path. The existing measurements show roughly 8 ms fixed host round-trip
overhead per call.

## Notes for the PR

- This is a correctness fix for the current XPU lowering; it does not add
  device-direct MPI or oneCCL support.
- The `src/mpi4jax_shim.py` used in our tests only registers the XPU lowerings
  under the `oneapi` platform name used by the Intel plugin; it is not part of
  this patch.
- The earlier host-staged numbers in `saforem2/jax-xpu` were measured with the
  same staging design, not with this exact upstream-based build; use job
  12487975 as the verification for this patch.
