# oneCCL: sequential creation of communicators for multiple local devices hangs

## Summary

One process cannot create one oneCCL communicator per local PVC tile for a
multi-node clique. With one MPI rank per node and 2+ local devices, the second
`ccl::create_communicator` call hangs; the process never reaches the collective
phase. With one local device per process the same program passes.

This is a native oneCCL reproducer: no JAX, XLA, PyTorch, or PJRT plugin.

This looks distinct from #225. That issue creates communicators
**concurrently from multiple threads** and fails inside
`onecclCommInitRank` with `zesFabricPortGetConfig` /
`pthread_create EINVAL` / SIGSEGV; sequential creation is its workaround. The
reproducer below creates communicators **sequentially on one thread** and
hangs, so there is no concurrent creation to serialize.

## Environment

- oneCCL **2021.15.2** (C++ API, PyPI `oneccl==2021.15.2`)
- Intel MPI 2021.18 (external MPI)
- Compiler: `icpx` 2025.3.1
- Intel GPU UMD/IGC `2026.06.19` (IGC 2.34.4)
- Hardware: ALCF Sunspot, 2 nodes, Intel Data Center GPU Max 1550, 12 PVC
  tiles/node, HPE Slingshot 11 (CXI)
- `ZE_FLAT_DEVICE_HIERARCHY=FLAT`, Cray libfabric 2.7.0

## Reproducer

`src/native_oneccl_clique.cpp` and `scripts/native_oneccl_clique.pbs` are in
`saforem2/jax-xpu` (PR #1, branch `pr/2026-12-12-xpu-results`). The program:

1. Starts one MPI rank per node.
2. Creates a KVS and one SYCL context/queue/device/communicator per selected
   local tile, sequentially on the main thread. The global clique size is
   `nodes * ndev`; local device `i` gets global rank `rank * ndev + i`.
3. Prints after every communicator creation.
4. Runs one allreduce per communicator from one thread per device.

Build and run:

```sh
qsub scripts/native_oneccl_clique.pbs
# or, on an interactive allocation:
./native_oneccl_clique 1   # 1 device/rank
./native_oneccl_clique 2   # 2 devices/rank
```

## Expected

Both cases print `all N communicators created (global 2*N)` and `RESULT PASS`.

## Observed

With one device per rank (job 12487856):

```
[0] 1 comms created (global 2)
[1] 1 comms created (global 2)
[0] comm[0] OK
[1] comm[0] OK
[0] RESULT PASS
[1] RESULT PASS
```

The clean reproducer (job 12487953) confirms the same behavior at a 45 s
timeout. Its 2-device log stops after the first communicator:

```
[0] creating communicator 1/2 for global rank 0
[1] creating communicator 1/2 for global rank 2
```

With 2, 4, 6, or 12 devices per rank in the original sweep (job 12487856), the
log likewise stops before the final creation message. Both ranks block until
the external timeout kills them (RC=137) and there is no oneCCL error message.

Repeating with `MPI_Init_thread(MPI_THREAD_MULTIPLE)` gives the same result
(jobs 12487859 and 12487953): thread level 3 is granted and the 2-device case
still hangs.

A separate native oneCCL allgather/allreduce test at one device/process passes
across the same two nodes (job 12487848), and a transport sweep did not change
the multi-device result (`CCL_ATL_TRANSPORT=ofi`, `ofi`+`rxm`, `mpi`, `shm`,
`FI_PROVIDER=efa`).

## Workaround

Use one process per local device and one communicator per process. Our
`oneccl4jax` shim does this and passes f32/f16/bf16 allreduce, allgather,
reduce_scatter, and broadcast at 24 ranks / 24 GPUs on both Sunspot and Aurora.
XLA's oneAPI backend currently creates one communicator per local device in one
process, so it cannot use that workaround internally.
