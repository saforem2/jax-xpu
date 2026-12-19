# jax-xpu — JAX on Intel PVC (Aurora / Sunspot)

Running JAX on Intel Data Center GPU Max (Ponte Vecchio) tiles on ALCF
Sunspot/Aurora. Three paths have been measured; the recommended multi-node path is `oneccl4jax`.

## TL;DR (verified on Sunspot)

| Path | Single node | Multi-node | Status |
|---|---|---|---|
| **`oneccl4jax`** (XLA FFI → oneCCL 2021.15.2), `f32`/`f16`/`bf16` | ✅ | ✅ verified 2026-12-11/14 (Sunspot 12487654 ff./12487732; 24-GPU jobs 12487902/12487907; Aurora 9203275) | **supported multi-node path** |
| `mpi4jax` + PJRT single-node plugin + Intel MPI | ✅ | ✅ correct (jobs 12487501/12487552) but host-staged, ~8 ms/call fixed cost — correctness only, not throughput | fallback |
| `jax`/`jax-oneapi-pjrt` 0.12.1 PJRT plugin collectives | ✅ 12 tiles | ❌ missing clique-id callback in the stock plugin; the `InitializeTopology` rebuild fixes that but then hangs in oneCCL multi-local-device communicator creation | not working |

Working recipe: build `_oneccl4jax.so` with `scripts/build_oneccl4jax.pbs`, then run
`scripts/oneccl_verify24.pbs` (24 ranks / 24 GPUs, order-invariant all-dtype check) or
`scripts/oneccl4jax_example.pbs` (minimal 2-rank allreduce). `scripts/oneccl_verify.pbs` /
`tests/oneccl_verify.py` is the original 2-rank dtype sweep; `docs/RESULTS.md` explains
which result applies to which topology. The older mpi4jax recipe is in
`scripts/mpi4jax_smoke.pbs` / `scripts/mpi4jax_verify.pbs`.

**Topology matters:** run one process per GPU (one MPI rank per PVC tile), not one
process per node with all tiles visible. oneCCL hangs when a single process
creates communicators for multiple local devices (reproduced with a native oneCCL
control, jobs 12487856/12487859); that is also why XLA's native oneAPI multi-GPU
path hangs. `src/oneccl4jax.cc` now binds each rank to its node-local GPU (MPI
`MPI_Comm_split_type`, with `ONECCL4JAX_LOCAL_RANK` override), and
`scripts/oneccl4jax_rank_wrapper.sh` sets `ZE_AFFINITY_MASK` for Intel MPI, which only
exports a global rank. With that, all 24 rank-local result files report `True`
for `tests/oneccl_verify_order.py` at 24 ranks / 24 GPUs (2 nodes x 12, job 12487902).
The shim finalizes MPI at process exit itself (`atexit` registered only when it
did the `MPI_Init_thread`); `src/oneccl_run.py`'s forced exit is now optional, and
plain `sys.exit(0)` exits cleanly (job 12488025; re-verified after the debug-gating rebuild as 12488471: 24/24 PASS, RC=0). Set
`ONECCL4JAX_DEBUG=1` to print the per-rank device binding. The shim fixes the
broadcast root at rank 0, and `allgather`/`reduce_scatter` output shapes come
from the launcher's world-size variable (`PMI_SIZE`/`OMPI_COMM_WORLD_SIZE`/
`MV2_COMM_WORLD_SIZE`/`SLURM_NTASKS`/`WORLD_SIZE`), so launch with the matching
MPI; the C++ side always reads `MPI_Comm_size`.

## What works (measured)

- Sunspot, `~/venvs/jax-oneapi-0.12.1` (jax/jaxlib 0.12.1, `jax-oneapi-pjrt` 0.12.1,
  `intel-sycl-rt`/`mkl` 2025.1.x): 12 PVC tiles visible, single-tile and 12-tile
  `psum` correct, 1024³ matmul correct. The archived `intel-extension-for-openxla`
  0.7.0 line is not recommended; it works single-node but is unsupported.
- Cross-node collectives via `oneccl4jax` (XLA FFI → oneCCL 2021.15.2, `SYCL` platform,
  `api_version=1`): `f32`/`f16`/`bf16` allreduce/allgather/reduce_scatter/broadcast all
  bitwise-equal to a rounded reference (jobs 12487654 ff., 12487732). Benchmarks in `docs/RESULTS.md`
  (job 12487735): 64 MiB allreduce ~11–12 ms; small-message latency ~0.36–0.5 ms. These original
  runs used 2 ranks (one GPU per node); the per-rank GPU binding in `src/oneccl4jax.cc` now also
  passes the order-invariant all-dtype check at 24 ranks / 24 GPUs (job 12487902). This is the
  supported multi-node path.
- Cross-node `psum` via `mpi4jax` (Intel MPI 2021.18, Cray libfabric 2.7.0 `cxi`):
  correct (jobs 12487501, 12487552, `RESULT PASS`) but host-staged with ~8 ms fixed cost per
  call — usable for correctness, not a throughput path.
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
- Aurora: `jax-oneapi-pjrt` 0.12.1 works single-node in the Aurora venv
  (`jax.devices()` returns 12 `OneapiDevice`s) once the 2025.3 compiler lib is
  off `LD_LIBRARY_PATH` (see `docs/AURORA.md`). Multi-node is verified on Aurora too:
  the same one-rank-per-GPU `oneccl4jax` recipe passes 24 ranks / 24 GPUs
  (job 9203275, `Exit_status=0`), using the Aurora venv, oneCCL 2021.15.2 from
  PyPI, and Cray libfabric 2.3.1.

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
`/tmp/mpi4jax-src` on Sunspot (also vendored here as `patches/mpi4jax-xpu-usm-staging.patch`) — it is not upstream.
Until that lands upstream, use `src/mpi4jax_shim.py`, which registers the
`xpu` lowerings and the `SYCL` FFI targets under the `oneapi` names the plugin uses.

## Known failure modes and causes

| Symptom | Cause | Fix |
|---|---|---|
| `libur_loader.so.0: version 'LIBUR_LOADER_0.11' not found` | 2026.1 compiler on `LD_LIBRARY_PATH` | use 2025.3 / venv `lib` first |
| `plugin … failed to load` + CPU fallback only | above, or missing `intel-cmplr-lib-ur==2025.x` | pin the 2025.x UR wheels |
| `[0] init ok local=1 global=2` with correct hostname, then coordination-service `ALREADY_EXISTS` | both ranks resolved the same `process_id` (PBS `PALS_RANKID` was ignored) | resolve rank from `PALS_RANKID`/HSN hostname, not `socket.gethostname()` |
| 2-node `psum` garbage + hang | PJRT cross-node clique unsupported | use `oneccl4jax` (see its section below); mpi4jax also correct |
| `NotImplementedError: MLIR translation rule ... 'oneapi'` | mpi4jax registers lowerings/FFI under `xpu`/`SYCL` | `src/mpi4jax_shim.py` |
| Segfault in `mpi_allreduce_ffi` / `cxil_map: write error` | USM device pointers handed to MPI; wrong or missing `sycl::queue` | patched extension (malloc staging + `PlatformStream` queue) |
| `MPI_Comm_toint` unresolved after pip-installing mpi4py | wheel built for a different MPI | build from source with `I_MPI_ROOT` set |

## Aurora (2026-12-12)

Aurora is **not** blocked by glibc in general. The earlier `tpp.c:83` abort was
caused by the 2025.3 compiler runtime on `LD_LIBRARY_PATH` (directly, or via
`compiler/2025.3/env/vars.sh`). With the venv env only, `jax.devices()` on a
compute node returns 12 `OneapiDevice`s and exits 0.

```bash
V=/home/foremans/venvs/jax-oneapi-aurora
export LD_LIBRARY_PATH=/opt/aurora/26.181.0/oneapi/mpi/latest/lib:/opt/aurora/26.26.0/oneapi/umf/1.0/lib:$V/lib
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
$V/bin/python -c "import jax; print(jax.devices())"   # 12 devices
```

Do **not** put `/opt/aurora/26.26.0/oneapi/compiler/2025.3/lib` on `LD_LIBRARY_PATH`
and do not `source` its `vars.sh`. 2025.1 compiler env also passes; libfabric 2.3.1 fine.
Full bisect, `ldd` diff, and the still-open per-library narrowing are in `docs/AURORA.md`.
Multi-node on Aurora is verified with `scripts/aurora_oneccl_verify.pbs`: build the shim
against the 2021.15.2 wheel and run 24 ranks / 24 GPUs (jobs 9223823 and 9203275,
24/24 `RESULT PASS`). Sunspot evidence is jobs 12487902/12487907; after the repo
reorganization, `scripts/oneccl_verify24.pbs` re-verified clean on Sunspot as
job 12488632 (24/24 `RESULT PASS`) and on Aurora as 9223823.

## Repository layout

- `src/` — `oneccl4jax` XLA FFI → oneCCL shim (`.cc`/`.py`), `oneccl_run.py` (optional forced-exit runner),
  `src/mpi4jax_shim.py`, and the `src/native_oneccl_clique*.cpp` controls. The built `_oneccl4jax.so` is git-ignored and local.
- `scripts/` — PBS launchers and shell wrappers (`build_*.pbs`, `oneccl_verify*.pbs`, `bench_*.pbs`, `*_rank_wrapper.sh`).
  Launchers must be submitted from the repository root (`qsub scripts/foo.pbs`); the repo root is taken from `$PBS_O_WORKDIR`.
- `tests/` — verification drivers and probes (imported by the PBS scripts).
- `bench/` — benchmark entry points (`bench_oneccl4jax.py`, `bench_xpu.py`).
- `examples/` — minimal 2-node allreduce example.
- `docs/` — `RESULTS.md`, `PLUGIN_REBUILD.md`, `AURORA.md`, `UPSTREAM.md` (upstream filing map).
- `patches/` — local patches not upstreamed (`oneccl_initialize_topology.patch`, `mpi4jax-xpu-usm-staging.patch`).
- `upstream/` — notes for each upstream issue/PR.

PBS launchers set `PYTHONPATH=$ROOT/src` themselves. For direct runs (e.g. `python tests/oneccl_verify.py`), run from the repo root with `PYTHONPATH=src` (the tests import `oneccl4jax` / `mpi4jax_shim` from `src/`).

## Key files

- `tests/smoke.py`, `scripts/smoke.pbs` — single-node plugin smoke (oneAPI module path)
- `tests/smoke_oneapi.py`, `scripts/smoke_oneapi.pbs` — single-node plugin smoke (venv path)
- `tests/multinode.py`, `scripts/multinode.pbs`, `scripts/mpi4jax_smoke.pbs` — 2-node tests (PBS, 2 nodes)
- `tests/mpi4jax_test.py` — correctness check (1024-float vector, allreduce == global sum)
- `tests/mpi4jax_verify.py` — same with `jit` and a 4096-element case
- `src/mpi4jax_shim.py` — registers mpi4jax's `xpu` lowerings/FFI targets under `oneapi`
- `tests/probe_nodes.py` — device/visibility probe
- `src/oneccl4jax.{cc,py}` — XLA FFI → oneCCL shim (`SYCL` platform, `api_version=1`); `tests/oneccl_verify.py`, `bench/bench_oneccl4jax.py` (`--impl oneccl4jax|mpi4jax`), `scripts/build_oneccl4jax.pbs`
- `examples/oneccl4jax_example.py`, `scripts/oneccl4jax_example.pbs` — minimal 2-node allreduce example (supported multi-node path); `tests/oneccl_verify.py` / `scripts/oneccl_verify.pbs` — full f32/f16/bf16 correctness check
- `docs/AURORA.md` — Aurora `tpp.c:83` root cause + working env; `docs/RESULTS.md` — dtype/bench tables (2026-12-12/14)
- `docs/PLUGIN_REBUILD.md`, `patches/oneccl_initialize_topology.patch`, `tests/probe_env.py`, `scripts/probe_env.pbs` — plugin rebuild evidence; the patch builds and fixes the clique-id error but does not fix multi-node collectives
- `docs/UPSTREAM.md` — upstream filing map: xla#55322, oneCCL#249, jax#43460, mpi4jax PR #345 (all open, all by you), plus the finalization-hang post-mortem (resolved locally, not filed)
- `src/native_oneccl_clique.cpp`, `src/native_oneccl_clique_mt.cpp`, `scripts/native_oneccl_clique.pbs` — native oneCCL control (no JAX/XLA) for the multi-local-device communicator-creation hang
- `patches/mpi4jax-xpu-usm-staging.patch` — the local mpi4jax patch (USM staging via XLA-provided `sycl::queue`, MPI-facing buffers staged through malloc so Cray CXI never sees pinned USM)

## Inter-node collectives: JAX/mpi4jax vs PyTorch/xccl (measured)

![Latency per collective vs message size, JAX/mpi4jax vs PyTorch/xccl](docs/assets/collectives-vs-torch.svg)

Bars are per-op mean latency (log scale, lower is better). `reduce_scatter` shows torch only — this mpi4jax build has no `reduce_scatter`.

2 nodes × 12 PVC tiles, 1 process/node, float32, `f32` sizes 4 KB–64 MB, 20 iters after 5 warmup,
job 12487568 on Sunspot (mpi4jax/torch baseline; these are the original host-staged numbers, not the
oneccl4jax per-GPU path) (`x1922c1s0b0n0`, `x1922c1s1b0n0`). Torch side = `frameworks/2026.1.0`
(`torch 2.13.0a0+gitcf30153`, `xpu`, 12 devices, backend `xccl`, launched via `pbsdsh` because
Intel MPI's PMI is rejected by the frameworks MPICH stack).

| collective | bytes | torch mean ms | torch GB/s | jax/mpi4jax mean ms | jax GB/s |
|---|---|---|---|---|---|
| allreduce | 4 KiB | 0.153 | 0.027 | 8.019 | 0.001 |
| allreduce | 64 KiB | 0.143 | 0.459 | 7.799 | 0.008 |
| allreduce | 1 MiB | 0.376 | 2.792 | 8.384 | 0.125 |
| allreduce | 16 MiB | 1.528 | 10.983 | 20.038 | 0.837 |
| allreduce | 64 MiB | 4.369 | 15.360 | 62.720 | 1.070 |
| allgather | 4 KiB | 0.351 | 0.012 | 7.768 | 0.001 |
| allgather | 64 KiB | 0.226 | 0.290 | 7.859 | 0.008 |
| allgather | 1 MiB | 0.240 | 4.362 | 8.714 | 0.120 |
| allgather | 16 MiB | 1.298 | 12.929 | 29.788 | 0.563 |
| allgather | 64 MiB | 5.333 | 12.583 | 88.923 | 0.755 |
| bcast | 4 KiB | 0.140 | 0.029 | 15.418 | 0.000 |
| bcast | 64 KiB | 0.118 | 0.556 | 16.135 | 0.004 |
| bcast | 1 MiB | 0.171 | 6.148 | 16.712 | 0.063 |
| bcast | 16 MiB | 1.427 | 11.757 | 20.320 | 0.826 |
| bcast | 64 MiB | 5.357 | 12.528 | 49.447 | 1.357 |
| reduce_scatter | 4 KiB | 0.204 | 0.010 | n/s | n/s |
| reduce_scatter | 64 KiB | 0.125 | 0.262 | n/s | n/s |
| reduce_scatter | 1 MiB | 0.315 | 1.667 | n/s | n/s |
| reduce_scatter | 16 MiB | 0.713 | 11.764 | n/s | n/s |
| reduce_scatter | 64 MiB | 2.472 | 13.571 | n/s | n/s |

Algorithmic bandwidth (`algbw`) uses the usual ring-collective factor per collective
(allreduce `2(P-1)/P`, allgather `P-1`, bcast `1`); `reduce_scatter` is absent from the
local mpi4jax build, so jax numbers for it are `n/s`. Timings are single runs (20 iters,
5 warmup) on idle nodes — treat as order-of-magnitude, not as a spec.

JAX numbers are **not** comparable in absolute terms yet: every mpi4jax call pays a fixed
~8 ms host round-trip (data is staged XPU → USM → malloc → MPI → back), so the jax curve is
dominated by fixed overhead below ~1 MiB and by staging cost above it. Torch goes through
oneCCL/xccl on-device and is one to two orders of magnitude faster at every size.

Takeaway: mpi4jax is correct (see `tests/mpi4jax_verify_all.py`, job 12487552, `RESULT PASS`) but is
not a performance path for cross-node PVC collectives today. For multi-node JAX use `oneccl4jax`
(jobs 12487654 ff., 12487732, 12487735; see below). For multi-node training without JAX, use
PyTorch/xFSDP (or wait for Intel's upstream oneAPI collectives). Use the mpi4jax path only for JAX
code that needs correctness, not throughput.

Known-good jobs on Sunspot: `12487501` (first pass), `12487502` (clean-directory rerun), `12487552` (`scripts/mpi4jax_verify_all.pbs`: every collective `match=True`, `RESULT PASS`, exit 0), `12487568` (JAX+torch bench), and for `mpi4jax/mpi4jax#345` at `b310587` (`MPI4JAX_USE_SYCL_MPI=1`, Intel MPI 2021.18 + `I_MPI_OFFLOAD=1|2`): `12488715` (host-staged), `12488716`/`12488717` (sycl-mpi) all `RESULT PASS`, `12488725-27` (bench; device-direct ~3.7x allreduce @ 256 MiB), `12488721` (hang stress, `HANGTEST ok`). Raw logs and harness in `docs/evidence/mpi4jax-b310587/`. The earlier "extension always stages through host memory; Cray CXI rejects USM pointers" note applied to the pre-`b310587` build; Cray MPICH 9.1.0 still has no Intel-GPU GTL, so the device-direct path requires Intel MPI `I_MPI_OFFLOAD`, not Cray `gtl`. `scripts/mpi4jax_cxi.pbs` still shows the `FI_PROVIDER=cxi` variant without `LD_PRELOAD`.

## Why JAX is slow here, and what would fix it (2026-12-11)

The jax-oneapi PJRT plugin (`jax_plugins/xla_oneapi/xla_oneapi_plugin.so`, 0.12.1, 458 MiB, byte-identical to PyPI) already contains XLA's oneCCL collective backend — verified by `strings`/`nm`: `onecclCommInitRankConfig`, `onecclCommInitRank`, `onecclCommSplit`, `onecclAllReduce`, `onecclAllGather`, `onecclAllToAll`, `onecclReduceScatter`, `onecclBroadcast`, `onecclSend`/`onecclRecv`, plus the XLA source path `xla/backends/gpu/collectives/oneccl_collectives.cc` and the exact error string `For non-local GPU cliques (cliques that span multiple processes) clique id callback must be passed via execution params`.

XLA's `collective_cliques.cc` installs a clique-id callback through the PJRT client's `InitializeTopology` (NCCL does this via `NcclIdStore`, publishing through the PJRT KV store). The oneCCL backend in the plugin does not implement `InitializeTopology` — grep for it returns only the generic PJRT symbols. Single-node multi-device works through the FFI shim's one-rank-per-GPU model;
the plugin's multi-process path fails with the error above and, after patching
the clique-id callback, with oneCCL's multi-local-device communicator hang.

oneCCL itself is present and functional on Sunspot: `/opt/aurora/26.181.0/oneapi/ccl/latest` is oneCCL 2022.1.0 (`include/oneapi/ccl/types.hpp`: `CCL_MAJOR_VERSION 2022`, `CCL_MINOR_VERSION 1`). `libccl.so.2` exports `onecclGetUniqueId`, `onecclCommInitRankConfig`, `onecclCommInitRank`, `onecclCommSplit`, `onecclCommWindowRegister`, and the collective entry points listed above. The missing piece is a clique-id bootstrap from JAX's distributed runtime into `OnecclCollectives`, not a missing oneCCL.

Status (2026-12-14): option 1 was built and tested. The `InitializeTopology`
patch fixes the clique-id error, but the plugin then hangs in oneCCL whenever a
process creates communicators for multiple local devices — which is exactly what
XLA does. Native oneCCL controls reproduce the hang without XLA (jobs
12487856/12487859), so no plugin rebuild on this oneCCL line will fix it. Option
2 (the FFI shim) is the working path, with one MPI rank per GPU. See
`docs/PLUGIN_REBUILD.md` for the full evidence and `docs/UPSTREAM.md` for filing status.

Upstream status (updated 2026-12-16): `openxla/xla#55322` (clique-id
bootstrap), `uxlfoundation/oneCCL#249` (multi-local-device hang), and
`jax-ml/jax#43460` (bf16 SPIR-V) are open; `mpi4jax/mpi4jax#345` is open for
XPU USM staging (branch merged forward onto `main@740122c`, tip
`bb2187f`, CI green; the Python finalization hang was isolated to the local
shim and fixed here rather than filed upstream). PyPI `jax-oneapi-pjrt` latest
is 0.12.1 (2026-11-21); the Intel extension does not document multi-host
collectives.

## oneCCL FFI shim — working (Sunspot, 2026-12-11)

`src/oneccl4jax.{cc,py}` implement option 2 above: XLA FFI handlers calling oneCCL device-side collectives directly on device buffers, registered for the `SYCL` platform with `api_version=1`.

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


## Plugin rebuild feasibility (2026-12-12)

`docs/PLUGIN_REBUILD.md` + `patches/oneccl_initialize_topology.patch`. The 0.12.1 plugin was built from
`openxla/xla` `97b8433b3ed82b78b742f751d2c7f510e5d78d25` (verified: sha256 of the tarball matches
`archive_override` in jax v0.12.1 `MODULE.bazel`). The patch adds an NCCL-style `OnecclIdStore`
(`InitializeTopology`) and applies cleanly to that tree. It was built in job
12487756 and tested on one node and two nodes: the clique-id error disappears,
but the multi-local-device oneCCL hang remains.

`--xla_gpu_collectives_implementation=oneccl` does **not** help: jobs 12487681/12487683/12487685
all fail with the same `clique id callback must be passed via execution params`. The flag selects
the implementation; it cannot install the missing callback.

The patch was built and tested (job 12487756): it removes the clique-id error
but multi-node `psum` still hangs because oneCCL cannot create communicators for
multiple local devices in one process. Native controls reproduce that hang
without JAX or XLA (jobs 12487856/12487859; `src/native_oneccl_clique.cpp`). The
patch is a useful upstream starting point, not a working multi-node fix.
`oneccl4jax` is the supported path; mpi4jax is a correctness fallback.

See `docs/AURORA.md` for the Aurora env findings, `docs/RESULTS.md` for the dtype/bench
tables, `docs/PLUGIN_REBUILD.md` for the plugin rebuild evidence, and `docs/UPSTREAM.md`
for what is filed upstream and what was investigated but deliberately not filed.
