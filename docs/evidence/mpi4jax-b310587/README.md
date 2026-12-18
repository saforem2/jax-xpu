# mpi4jax b310587 on Sunspot — 2026-12-17/18

Evidence for the `GPU-aware MPI` work on `mpi4jax/mpi4jax#345` at commit
`b3105870fa2cb367ef520969f4c7479769bb1853` ("xpu: support GPU-aware MPI via
MPI4JAX_USE_SYCL_MPI"), run on 2 Sunspot nodes (2 ranks, 1 rank per PVC tile),
Intel MPI 2021.18, libfabric 2.7.0 `cxi`, Cray PE 9.1.0 (host MPI), InteloneAPI
2026.1 toolchain, `jax-oneapi-pjrt==0.12.1`, Python 3.12.13.

## Layout

- `verify.py` — correctness harness. Confirms `mpi4jax.__file__` resolves under the
  checked-out tree (not the installed wheel), asserts 2 ranks on 2 distinct hosts, and
  runs 25 `allreduce`/`allgather`/`alltoall`/`sendrecv` checks in eager and `jit`
  mode plus a 1 MiB and 16 MiB `allreduce` payload sweep.
- `bench.py` — `allreduce`/`sendrecv` timing at 1/16/256 MiB, 3 warmup + 20 iters,
  `block_until_ready` before sync.
- `hang.py` — `lax.scan` mixing `allreduce` and `allgather` inside `jit`, 100 iters of
  1 Mi float32, used to probe the in-kernel collective deadlock reported in the PR.
- `run-default.pbs`, `run-offload1.pbs`, `run-offload2.pbs` — verification launchers
  (default; `I_MPI_OFFLOAD=1`; `I_MPI_OFFLOAD=2`).
- `bench-host.pbs` (host-staged), `bench-sycl2.pbs` (`SYCL_MPI=1`, `OFFLOAD=2`),
  `bench-sycl1.pbs` (`SYCL_MPI=1`, `OFFLOAD=1`) — benchmark launchers.
- `bench.pbs` — original combined launcher (kept for provenance).
- `build.pbs` — how the in-place extension was built.

## Results

### Correctness (2/2 ranks, `RESULT PASS`, `mpi4jax` imported from the source tree)

| Job | Mode | Env | Result |
|---|---|---|---|
| 12488715 | default (host-staged) | — | PASS (24/24 checks, `match=True`) |
| 12488716 | device-direct | `MPI4JAX_USE_SYCL_MPI=1 I_MPI_OFFLOAD=2` | PASS (24/24 checks, `match=True`) |
| 12488717 | device-direct | `MPI4JAX_USE_SYCL_MPI=1 I_MPI_OFFLOAD=1` | PASS (24/24 checks, `match=True`) |

### Hang stress (`hang.py`, 100 iters, 1 Mi float32, `SYCL_MPI=1`, `OFFLOAD=2`)

Job `12488721`: `HANGTEST ok iters=100 size=1048576 time_s=0.37 checksum=1048576.000000`.
Not a proof of absence of deadlock — only that this configuration did not hang.

### Benchmarks (single run, 2 ranks, per-rank bytes)

| op | mode | 1 MiB | 16 MiB | 256 MiB |
|---|---|---|---|---|
| allreduce | host-staged (125) | 0.0080 s / 0.131 GB/s | 0.0131 s / 1.284 GB/s | 0.1244 s / 2.158 GB/s |
| allreduce | sycl-mpi, OFFLOAD=2 (126) | 0.0079 s / 0.132 GB/s | 0.0095 s / 1.765 GB/s | 0.0339 s / 7.908 GB/s |
| allreduce | sycl-mpi, OFFLOAD=1 (127) | 0.0078 s / 0.135 GB/s | 0.0096 s / 1.740 GB/s | 0.0330 s / 8.128 GB/s |
| sendrecv | host-staged (125) | 0.0085 s / 0.123 GB/s | 0.0101 s / 1.654 GB/s | 0.1042 s / 2.576 GB/s |
| sendrecv | sycl-mpi, OFFLOAD=2 (126) | 0.0080 s / 0.131 GB/s | 0.0090 s / 1.867 GB/s | 0.0848 s / 3.164 GB/s |
| sendrecv | sycl-mpi, OFFLOAD=1 (127) | 0.0083 s / 0.126 GB/s | 0.0090 s / 1.873 GB/s | 0.0831 s / 3.230 GB/s |

Small-size timings are dominated by launch overhead; 256 MiB is where the device-direct
path shows a real win (~3.7x allreduce, ~1.25x sendrecv). Single run, not a median.

## Not covered / caveats

- Cray MPICH 9.1.0 on Sunspot ships only `libmpi_gtl_cuda.so` and `libmpi_gtl_hsa.so`;
  there is no GPU-aware GTL for Intel GPUs. These runs use Intel MPI 2021.18 with
  `I_MPI_OFFLOAD=1|2`, not Cray MPICH.
- `I_MPI_OFFLOAD=2` (mandatory offload) worked here; whether that generalizes beyond
  2× PVC is untested.
- No multi-node >2-rank run; no PyTorch/NCCL comparison; no `sendrecv` halo-exchange
  pattern beyond ping-pong.

## Raw logs

`mpi4jax-b310587.o<job>.log` — verification runs 12488715/12488716/12488717.
`mpi4jax-bench.o<job>.log` — bench runs 12488725/12488726/12488727.
`hang.o12488721.log` — hang stress run.
