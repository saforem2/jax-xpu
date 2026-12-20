# oneCCL FFI shim — working on Sunspot (2026-12-11)

`src/oneccl4jax.{cc,py}` implement the XLA FFI shim approach (option 2 in the README history): XLA FFI handlers calling oneCCL device-side collectives directly on device buffers, registered for the `SYCL` platform with `api_version=1`.

**Plugins/runtimes (all four must match):** jax-oneapi-pjrt/jax 0.12.1 (venv `~/venvs/jax-oneapi-0.12.1`, SYCL 2025.1 ABI) + Intel MPI 2021.18 + oneCCL **2021.15.2** from PyPI (`oneccl==2021.15.2`, extracted to `~/oneccl-2021.15.2`; the system `/opt/aurora/26.26.0/oneapi/ccl` is 2022.x and has the wrong SYCL symbol ABI for the 2025.1 venv; the 2026.1 `ccl/latest` is worse). Build with `scripts/build_oneccl4jax.pbs`; the shim is `oneccl-oneccl-2021.15.2` headers + `libccl.so.1` from the wheel.

**Verified:** `tests/oneccl_verify.py` on 2 nodes. `f32` allgather/allreduce/reduce_scatter/broadcast
(job 12487654 ff.) `max_err=0.0`. `f16` and `bf16` joined on 2026-12-12 (job 12487732): all collectives
bitwise-equal to a rounded reference; bf16 previously read `max_abs_err=5.0e-01` because the harness
summed unrounded f32 inputs against a bf16 result, not because of the shim.

**Benchmarks (2026-12-12, job 12487735):** 2 nodes, 20 iters / 5 warmup. 64 MiB allreduce 11.1 ms
(f32) / 12.0 ms (f16) / 12.4 ms (bf16); bcast ~6.0 ms across dtypes; allgather 14.9 ms (f32/bf16).
Small-message latency ~0.36–0.5 ms. Full per-size tables in `docs/RESULTS.md`.

**allgather staging modes** (`ONECCL4JAX_AG_MODE`, default 1): `0` = no staging (XLA buffers straight
to oneCCL), `1` = private device-USM temporaries with cross-context copies (no host bounce), `2` =
legacy host bounce. f32/f16/bf16 all pass under mode 1.

**bf16 caveat:** `jnp.full(..., dtype=jnp.bfloat16)` emits `SPV_KHR_bfloat16`, which this plugin's
SPIR-V ingest rejects. Build bf16 arrays on the host (`jnp.array(np.full(..., dtype=ml_dtypes.bfloat16))`)
as `tests/oneccl_verify.py` / `bench/bench_oneccl4jax.py` do. FFI collectives themselves never lower bf16
arithmetic to SPIR-V.

**Benchmarks** (2 nodes, 1 rank per node, 1 GPU per rank, f32, job 12487655; mpi4jax baseline 12487656):

| collective | bytes | oneccl4jax ms | torch-ish GB/s | mpi4jax ms |
|---|---|---|---|---|
| allreduce | 4 KiB | 0.470 | 0.009 | 7.838 |
| allreduce | 64 KiB | 0.417 | 0.157 | 7.852 |
| allreduce | 1 MiB | 0.532 | 1.97 | 8.453 |
| allreduce | 16 MiB | 2.742 | 6.12 | 19.749 |
| allreduce | 64 MiB | 12.343 | 5.44 | 61.675 |
| allgather | 4 KiB | 0.629 | 0.007 | 7.968 |
| allgather | 64 MiB | 32.726 | 2.05 | 91.474 |
| reduce_scatter | 64 MiB | 12.627 | 2.66 | n/a |
| bcast | 64 MiB | 6.003 | 11.18 | 50.721 |

Note allgather pays the staging cost; 2026-12-12 numbers use mode 1 (device-USM, no host bounce), which roughly halves it vs the original host-bounce path (32.7 ms → 14.9 ms at 64 MiB). All other collectives pass XLA buffers straight to oneCCL.

**GPU binding (2026-12-14):** `src/oneccl4jax.cc` computes a node-local rank with
`MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, ...)` and constructs
the private queue on `devices[local_rank % visible_gpus]`. If `ZE_AFFINITY_MASK`
has already scoped a rank to one GPU, that modulo indexes the visible list and
keeps the same GPU. `ONECCL4JAX_LOCAL_RANK` overrides the computed rank when the
launcher cannot be trusted. `scripts/oneccl4jax_rank_wrapper.sh` is the Intel MPI launcher
helper (it uses `PMI_RANK % ONECCL4JAX_PPN`, because Intel MPI exports no
local-rank variable). Only one communicator is created per process, so running
one rank per GPU avoids oneCCL's multi-local-device hang entirely.

**Two non-obvious findings, load-bearing:**

1. **XLA's FFI stream cannot be used for oneCCL.** oneCCL reports `zero-size`/`invalid` descriptors or returns rank-1-only payloads/zeros when driven through the XLA-provided `sycl::queue`. The fix: a private `sycl::queue` + `sycl::context` owned by the shim (`private_env()` in `src/oneccl4jax.cc`), communicator bound to that context. This cost hours to find; do not "simplify" it back.
2. **`xla_oneapi_plugin` FFI platform name is `SYCL`, api_version 1.** Registering as `oneapi`/api 4 fails with `No FFI handler registered ... for platform SYCL` or `API version 4 is not supported`. `src/oneccl4jax.py` registers under all plausible spellings; only `SYCL`+v1 is load-bearing.

**I_MPI_OFFLOAD probe (job 12487658/12487659):** with `I_MPI_OFFLOAD=1`, `I_MPI_OFFLOAD_RDMA=1`, `I_MPI_OFFLOAD_CE=1`, mpi4jax reports no MLIR translation rule for `allreduce_mpi`/`allgather_mpi`/`bcast_mpi` on platform `oneapi` — i.e. the SYCL offload path is not wired into mpi4jax on this stack regardless of the env flag. MPI-offloaded XPU collectives are therefore not a usable path today; `oneccl4jax` is the working route.
