# OneCCL `InitializeTopology` patch — build feasibility and plan

Date: 2026-12-12
Worktree: `/Users/sam/checkouts/jaxxpu-plugin-rebuild`
Status: patch applies cleanly; plugin was built successfully on Sunspot (job 12487756); one-node smoke passes; multi-node clique path still hangs — see "Build outcome".

## 1. XLA source provenance (what the vendored `src/` was)

> Path note: at the time this was written, the vendored XLA tree lived at
> `src/` **in the `jaxxpu-plugin-rebuild` worktree**, not in this repo. This
> repository's `src/` directory holds the committed `oneccl4jax` shim sources.
> Below, "`src/xla`" always means that vendored tree in the other worktree.

`src/xla/` is a pristine extract of the XLA tree pinned by **JAX 0.12.1**, with
`patches/oneccl_initialize_topology.patch` already applied on top. Verified, not assumed:

- Tarball: `src/xla-src.tar.gz`, single top-level dir `xla-97b8433b3ed82b78b742f751d2c7f510e5d78d25/`.
  - base64(SHA256(tarball)) = `2TjWuHP6FcjwwBe7WNpHV/54kBriZ3rIjSTtWlF2O7I=`
  - This is byte-identical to the `archive_override` integrity in `jax-v0.12.1/MODULE.bazel`:
    `strip_prefix = "xla-97b8433b3ed82b78b742f751d2c7f510e5d78d25"`, same sha256,
    URL `https://github.com/openxla/xla/archive/97b8433b3ed82b78b742f751d2c7f510e5d78d25.tar.gz`.
  - Upstream commit `97b8433b3ed82b78b742f751d2c7f510e5d78d25` ("Update XNNPAK in XLA",
    google-ml-automation, 2026-11-17) exists on `openxla/xla` (verified via GitHub API).
- `diff` of the extracted tarball vs `src/xla/` shows exactly the three files in
  `patches/oneccl_initialize_topology.patch` differ — i.e. `src/xla` = pinned XLA + our patch, nothing else.
- `git apply --reverse --check` of the patch against `src/xla` succeeds (i.e. the patch is exactly
  the tree delta).
- `src/xla` is **not a git repo** and was never committed; do not commit it.
- XLA `.bazelversion` = **8.8.2**; JAX 0.12.1's `.bazelversion` = **9.3.1**. JAX's release CI builds
  JAX (and the plugin) with 9.3.1; XLA's own CI uses 8.8.2.
- JAX 0.12.1 note: `third_party/xla/wsl_vmm_large_allocations.patch` (CVE-ish VMM workaround) is
  already **upstream** at `97b8433b` (patch does not apply; reverse-applies cleanly). So JAX's
  effective source = `97b8433b` unmodified. No extra patch to carry.

Plugin provenance cross-check (Sunspot, `~/venvs/jax-oneapi-0.12.1`):

- `jax-oneapi-pjrt 0.12.1`, wheel built 2026-11-21, ships `jax_plugins/xla_oneapi/xla_oneapi_plugin.so`
  (~479 MB) and `jax_plugins/xla_oneapi/version.py` with `_git_hash = None` (wheel build, not a git tree).
- `jaxlib 0.12.1` `_git_hash = f89b64d60e936e8612f15d8d5dd0c0003d5007fb` = jax `jax-v0.12.1` /
  "Prepare for JAX release 0.12.1" (2026-11-18). Consistent with the XLA pin above.
- Conclusion: the installed plugin was built from the same XLA revision we have. The only deltas are
  the three files in our patch. Rebuilding from this tree is the correct way to regenerate it.

## 2. What the patch does

`patches/oneccl_initialize_topology.patch` (202 lines, 3 files, +133/−5):

| File | Change |
|---|---|
| `xla/backends/gpu/collectives/BUILD` | Adds deps to the `oneccl_collectives` target: `//xla/pjrt/distributed:key_value_store_interface`, `//xla/runtime:device_id`, `//xla/runtime:process_id`, `//xla/tsl/platform:numbers`, `absl/strings`, `absl/strings:{str_format,str_join,string_view}`, `absl/synchronization`, `absl/time`. Drops unused `absl/algorithm:container`. |
| `xla/backends/gpu/collectives/oneccl_collectives.cc` | Adds an anonymous-namespace `OnecclIdStore` mirroring `NcclIdStore`: root process (first root device from `GpuCliqueKey::GetRootDevices(1)`) calls `OnecclCollectives::CreateUniqueCliqueId()` (`onecclGetUniqueId`), publishes via `KeyValueStoreInterface::Set("root_process: %v; clique: devices=[%s]; communication_id=%v; incarnations=[%s]; collectives=oneccl")`, all ranks `Get(..., absl::Minutes(10))`, caches per `GpuCliqueKey`. Implements `OnecclCollectives::InitializeTopology()`: for `num_processes > 1` with a non-null KV store, returns a `CliqueIdCallback` closure; single-process returns `nullptr` (as before). Requires `Topology.kv_store != nullptr`, else `InvalidArgument`. |
| `xla/backends/gpu/collectives/oneccl_collectives.h` | `InitializeTopology` now `final` and declared out-of-line (definition in .cc). |

Semantics match the NCCL path exactly; the known oneCCL difference is documented in a comment
(single-root; `xla_gpu_nccl_init_max_rank_per_root_ratio` does not apply).

Wire-up already exists upstream: `se_gpu_pjrt_client.cc` calls
`gpu_collectives->InitializeTopology({process_id, num_processes, local_device_states.size(), kv_store, device_to_process})`
and passes the returned callback into `GpuExecutableRunOptions::set_clique_id_callback(...)`.
`collective_cliques.cc` uses `params.clique_id_callback` when set, else the local-only default that
throws "clique id callback must be passed via execution params" for non-local cliques — exactly the
error we hit (see §5).

Patch applicability (target: pristine `97b8433b`):
- `git apply --check` → **clean** (verified on a fresh extract of the pinned tarball, and on top of the
  already-applied `src/xla` via `--reverse --check`).
- It does **not** apply to a tree where it is already applied (expected).
- JAX's `wsl_vmm_large_allocations.patch` is already upstream at this revision; nothing to stack.

## 3. Does it fix the observed failure? (analysis before the hardware run)

For the clique-id error, yes, by construction. For multi-node collectives, no:
the build/test below shows a second, independent oneCCL failure.
- Root cause of the Sunspot failure (job 12487685): `oneccl_collectives.cc` had no
  `InitializeTopology` override, so `gpu_executable_run_options->clique_id_callback()` stayed empty
  for cross-process cliques → `collective_cliques.cc` hit the `!gpu_key.is_local()` branch →
  `INTERNAL: For non-local GPU cliques ... clique id callback must be passed via execution params`.
- The patch installs exactly the missing callback through the existing PJRT KV-store path, the same
  path NCCL uses. It does not change any other code path.
- Residual risks (runtime, not compile-time): (a) `device_to_process`/`process_id` come from the PJRT
  distributed runtime — verify they are populated for the SYCL/oneAPI client (they are for CUDA;
  needs a 2-node run to confirm); (b) oneCCL unique-id exchange must happen before `onecclCommInitRankConfig`
  on all ranks — the KV-store `Get(..., 10min)` provides the barrier; (c) 10-minute KV timeout vs slow
  CXI rendezvous — probably fine, watch for it.

## 4. Build feasibility on Sunspot

Host: 52 cores, 1006 GB RAM (~955 free), 968 TB free on `/home`, bazelisk 1.24.0 in `~/bin`
(bazel 9.3.1 fetched and runs; 8.8.2 also reachable). Network OK (github 200, storage.googleapis.com
TLS OK, pypi 200). `/home/foremans/.cache/bazel` = 7.2 GB (from the Intel `openxla-src` build).
gcc 7.5 (too old to drive this build directly; oneapi provides icpx/icx at
`/opt/aurora/26.181.0/oneapi/compiler/latest/bin`). oneAPI 2026.1 and 2025.3.1 modules present;
`/opt/aurora/26.181.0/oneapi/ccl/latest` = oneCCL **2022.1.0** (SYCL 2026 ABI),
`~/oneccl-2021.15.2` = oneCCL 2021.15.2 (what the `jax[oneapi]` venv uses at runtime).

### Dependency fetch estimate
`jax[oneapi]==0.12.1` build pulls: hermetic Python 3.12, llvm-project, oneDNN, oneCCL (built from
`github.com/uxlfoundation/oneCCL` @ `4ceafd15` v1 + `2022.0.0` v2, ~200 MB), MKL, tbb, umf, rules_*,
grpc, protobuf, abseil, plus pip deps. Expect **8–15 GB** of repository/cache downloads and
**15–30 GB** bazel output base. At observed home-filesystem throughput this is 20–60 min just for
fetch, dominated by `llvm-project` and the hermetic oneapi toolchain (`rules_ml_toolchain`
downloads the oneAPI toolkit, multi-GB).

### Build time estimate
`xla_oneapi_plugin.so` is a full XLA:GPU SYCL compile: **2500–3500 actions**, the large majority
SYCL/LLVM codegen. Warm-cache incremental on this machine: 257 s for 7218 actions (observed,
`jax-itex-build.o12487280`, Intel `openxla-src` fork, bazel 6.5). Cold build of the upstream
`jax-v0.12.1` + `--config=oneapi` tree: **1.5–4 h** on 52 cores, with one or more toolchain
adjustments likely (see risks). This exceeds a responsible 2 h unattended budget.

### ABI / version match
- Plugin must match `jaxlib 0.12.1` exactly → must build from the pinned XLA `97b8433b` (which we
  have) with JAX 0.12.1's `build.py --wheels=jax-oneapi-pjrt --config=oneapi`, not from the Intel
  `openxla-src` fork (which pins XLA `20a482597b`, bazel 6.5.0, oneapi 2026.1 — that fork is what
  produced the archived 0.7.0 plugin and is **not** ABI/API-compatible with jax 0.12.1).
- Hermetic toolchain: `--config=oneapi` sets `ONEAPI_VERSION` (default **2025.1**, must match the
  pip wheel's `intel-sycl-rt==2025.1.1` / `impi-rt==2021.15.0`; CI uses `JAXCI_ONEAPI_VERSION=2025.1`).
  Sunspot's system oneapi (2026.1 / 2025.3.1) would produce a different ABI — do **not** substitute;
  the hermetic 2025.1 toolchain is downloaded by bazel, so no system oneapi is needed.
- oneCCL: XLA builds `@oneccl` (v2 2022.0.0 + `@oneccl_v1` 4ceafd15, i.e. oneCCL 2022.x) **from source**
  with `sycl_library`, `alwayslink=True` — statically linked into the plugin; the runtime
  `oneccl 2021.15.2` in the venv is **not** used by the stock plugin. ABI is therefore self-consistent;
  the known 2021.15.2-vs-2022.x skew only affects the standalone `oneccl4jax` FFI shim.
- `patches/oneccl_initialize_topology.patch` compiles against the same `oneccl.h` (C API) already used by
  `oneccl_collectives.cc`; no new external deps beyond what the target already links.

### What a rebuild actually requires
1. A checkout of `jax-ml/jax` at tag `jax-v0.12.1` (network OK).
2. `python build/build.py build --wheels=jax-oneapi-pjrt --bazel_options=--override_repository=xla=<patched XLA> --bazel_options=--config=oneapi --oneapi_version=2025.1 --output_path=dist` … or equivalently `--local_xla_path=<patched XLA>` (build.py maps `--local_xla_path` → `--override_repository`/`--override_module`). Note build.py still wants the full jax tree; the XLA override is the supported mechanism.
3. Bazel 9.3.1 (via bazelisk, already fetches), hermetic oneapi 2025.1 (auto-downloaded), ~30 GB disk, one PBS job (`select=1`, 4 h walltime to be safe, `workq`, `-A datascience`), 52 cores.
4. Post-build: replace `jax_plugins/xla_oneapi/xla_oneapi_plugin.so` in the venv (back it up), `pip install` the rebuilt wheel into a scratch venv first, re-run `tests/probe_env.py` on 2 nodes.

### Risks
- **Hermetic toolchain download size / reliability** — LLVM+oneAPI ~10 GB from Google storage; fine on Sunspot but the most likely stall.
- **Bazel 9.3.1 vs XLA 8.8.2 `.bazelversion`**: JAX CI uses 9.3.1 for the whole build; using the XLA-only 8.8.2 against the jax workspace would be wrong — use 9.3.1.
- **`--config=oneapi` in jax `.bazelrc`** sets `SYCL_BUILD_HERMETIC=1`, `oneapi_version=2025.1`; do not mix with `TF_NEED_SYCL=1` env from the old Intel-fork build.
- **Build time** likely 1.5–4 h; a 2 h PBS slot may be insufficient; use `walltime=04:00:00` on one node (or 2 nodes with `--config=remote` — not available).
- **Runtime correctness unproven**: even a successful build does not prove the clique-id exchange works through Cray CXI; `tests/probe_env.py` must be re-run (expect the `nodes FAILED` line to disappear).
- Aurora is a poor substitute: same plugin aborts in `tpp.c:83` under glibc 2.38 there (job 9191391), unrelated to this patch.

## 5. Evidence that `XLA_FLAGS=--xla_gpu_collectives_implementation=oneccl` does not help

`tests/probe_env.py` + `scripts/probe_env.pbs` (2 nodes, `workq`, jax 0.12.1, plugin 0.12.1), jobs **12487681** (crashed: `Fatal glibc error: tpp.c:83` from `oneapi/release/2025.3.1` on `LD_LIBRARY_PATH`), **12487683** (mpiexec arg error), **12487685** (correct run):

```
export XLA_FLAGS=--xla_gpu_collectives_implementation=oneccl   # or env default
[0] init ok local=12 global=24
[1] init ok local=12 global=24
[0] nodes FAILED: JaxRuntimeError: INTERNAL: For non-local GPU cliques (cliques that span
    multiple processes) clique id callback must be passed via execution params [executable_name='jit_f_nodes']
[1] nodes FAILED: <same>
```
Both ranks. The flag only selects *which* collectives implementation XLA registers; it cannot
supply the missing clique-id callback, which only `InitializeTopology()` can install. Confirmed in
source: `gpu_collectives.cc:58` reads the flag to pick the implementation, while
`collective_cliques.cc:201` raises the error when `params.clique_id_callback` is unset for a
non-local clique. So the flag is necessary-adjacent but never sufficient.
Full logs: `/home/foremans/jax-itex-plugin/jax-plugin-probe*.o1248768*` and `probe-{0,1}.log`.

## 6. Options and recommendation

| Option | Effort | Risk | Notes |
|---|---|---|---|
| (a) Rebuild `jax-oneapi-pjrt` from `jax-v0.12.1` + `--override_repository=xla=<patched 97b8433b>` | 1 node, ~4 h PBS job, ~10–15 GB downloads | Medium (hermetic toolchain, long build, needs CXI re-test) | The only path to a real fix in the plugin |
| (b) Upstream the patch to `openxla/xla` (+ ask Intel to ship in `jax-oneapi-pjrt`) | 1 PR + review latency | Low technical risk; upstream timeline unknown | Correct long-term fix; the patch is small and mirrors NCCL |
| (c) Keep `mpi4jax` (verified 2026-12-10, job 12487501/12487552, `RESULT PASS`) | 0 | None today | Correct but not performant (~2–8× slower than xccl at 1–16 MiB) |
| (d) OneCCL FFI shim (`src/oneccl4jax.cc`, jobs 12487654+, all pass) | 0 | Maintenance of own shim | Fastest correct path today; not SPMD |

**Recommendation: (b) now, (a) only as a deliberate 4-hour PBS job with the recipe in §4, not as an
unattended side quest; keep (c)/(d) as the working path meanwhile.** Do not attempt the rebuild
locally on the login node and do not use the Intel `openxla-src` fork (wrong XLA, wrong ABI).
Given the 2 h budget in this task, the rebuild was **not** started; everything needed to start it is
in §4. The patch itself is ready and verified applicable.

## 7. Files in this commit

- `patches/oneccl_initialize_topology.patch` — the patch (applies cleanly to `97b8433b`).
- `tests/probe_env.py`, `scripts/probe_env.pbs` — reproducer for the multi-node failure; logs on Sunspot at
  `/home/foremans/jax-itex-plugin/`.
- `docs/PLUGIN_REBUILD.md` — this file (formerly `PLUGIN_REBUILD.md` at repo root).
- The 318 MB vendored XLA tree and tarball lived under `src/` in the
  `jaxxpu-plugin-rebuild` worktree only and were **not committed** to this repository.


## Build outcome (2026-12-12, jobs 12487747–12487756, 12487763–12487767)

- Full `jax-oneapi-pjrt` 0.12.1 wheel built on Sunspot from `jax-v0.12.1` + XLA `97b8433b` + patch; `BUILD_EXIT=0` (job 12487756, cache-warm ~10 min after earlier cold-fetch jobs).
- Wheel: `/home/foremans/jax-oneapi-build-2026-12-12/dist/jax_oneapi_pjrt-0.12.1.dev0+selfbuilt-py3-none-manylinux_2_31_x86_64.whl`.
- Fresh venv `/home/foremans/venvs/jax-oneapi-test-2026-12-12`; live venv untouched.
- One-node smoke (job 12487763): 12 `OneapiDevice`s, matmul sum 262144.0. PASS.
- Multi-node rebuilt-plugin probe (jobs 12487766/12487767): `jax.distributed.initialize` succeeds (`local=12 global=24`), but `shard_map(psum)` does **not** complete. The previous `"clique id callback must be passed via execution params"` error is gone; replaced by `rendezvous.cc` timeouts (`thunk initialization completion ... Expected 12 threads ... only 11 arrived`) and a fatal abort after ~30 s. So the patch is necessary but not sufficient; the collectives path still does not work cross-node.
- **IGC version was the single-node blocker.** Re-running the 1-node repro with `LD_LIBRARY_PATH=/opt/aurora/26.181.0/intel-gpu-umd/2026.06.19/lib64:...` (IGC 2.34.4 instead of system `/usr/lib64/libigc.so.2.11.54`) makes the rebuilt plugin pass: `psum ok: [12.0, 12.0, 12.0, 12.0]` (job 12487812). The Stock venv control is job 12487814. Root cause of the "The program was built for 12 devices" abort is IGC choking on oneCCL's JIT'd kernels, not the InitializeTopology patch and not the network.
- 2-node with the same IGC swap (job 12487813): stock venv still fails with `clique id callback must be passed via execution params` (expected, unpatched); rebuilt venv gets past clique-id setup and fails later in `RendezvousAfterInitialization` ("thunk initialization completion ... only 11 of 12 arrived", one rank aborted). So: IGC fixes the local collective; cross-process rendezvous is a separate, remaining bug in the patched path.
- Stock wheel + new IGC, 1-node: hangs (killed at 120s, RC=137) — so new IGC alone does not rescue the stock build; the clique-id patch is still required for any cross-process case.
- Aurora (jobs 9197125/9197137 `debug`, 9197240 `debug-scaling`): `mpi4jax` mode aborts with `FI_PROVIDER=cxi -> fi_getinfo() No data available` because the Aurora venv's vendored `libfabric.so.1` is a 462 KB stub-like build; `/opt/cray/libfabric/2.3.1/lib64` must precede it. `psum` fails with the expected clique-id error on the stock wheel; `init`/`info` are fine. Job 9202878 re-tests all four modes with the Cray libfabric path.
- PR #1 carries the bisect + rebuild outcome and the working `oneccl4jax` path. It does not contain a working multi-node fix for the PJRT plugin itself. Issue: openxla/xla#55322.
- Aurora debug job 9202878 (`debug` queue, Cray libfabric first on `LD_LIBRARY_PATH`): `info` and `init` pass (global=24, local=12), `mpi4jax` fails with `NotImplementedError: MLIR translation rule for primitive 'allreduce_mpi' not found for platform oneapi` (mpi4jax has no oneapi registration at all), `psum` fails with the same clique-id error as Sunspot. Aurora `debug-scaling` (9197240) is no longer useful; it only re-confirmed the stock-wheel failure.
- `TENSORFLOW_USE_SYCL` IS defined when building the plugin (`aquery` on `//xla/service/gpu:ccl_collective_thunks` lists `-DTENSORFLOW_USE_SYCL` and `-DXLA_ENABLE_ONECCL`), so `GetNcclCliqueIdCallback` is compiled in; the rebuilt plugin's clique-id path is live but cross-node rendezvous still never completes.
- Rebuilt plugin 2-node sweep with new IGC (job 12487816): with `ZE_AFFINITY_MASK` restricted to 4, 6, 8, and 12 local devices the result is identical -- `distributed.initialize` succeeds, `psum` hangs, exactly one local thread per node never reaches the rendezvous ("only N-1 of N arrived"), and at 8 devices the GPU faults (`Segmentation fault from GPU ... access: Atomic, level: PML4`). Failure is independent of device count and points at the cross-node collective path, not XLA scheduling.
- Plugin statically links oneCCL 2022.0.0; `libnccl` is absent. `oneccl4jax` (the working path from job 12487732) uses PyPI oneCCL 2021.15.2.
- CCL transport sweep (job 12487818, 2 nodes x 4 GPUs, patched plugin + new IGC; run after the line above was first drafted): `CCL_ATL_TRANSPORT=ofi|ofi+rxm` -> always exactly one local thread short of the rendezvous; `=mpi` or `+I_MPI_FABRICS=shm:ofi` -> GPU `0x0 Atomic` page fault / `IGC: Internal Compiler Error`; `=shm` is rejected (`expected values: ofi, mpi`) and the run dies on `onecclGetUniqueId` / `CCL_ATL_TRANSPORT` parse; `FI_PROVIDER=efa` hangs and is killed at the 100 s timeout. Conclusion: the failure is in the plugin's oneCCL integration itself, not in transport selection or XLA's clique-id callback. The working path remains the `oneccl4jax` FFI shim (PyPI oneCCL 2021.15.2), which is what `RESULTS.md` already recommends.
- Single-node `psum` over the 12 local devices reproduces the same failure mode: oneCCL aborts inside IGC with "The program was built for 12 devices" / "IGC: Internal Compiler Error" (job 12487770 for the rebuilt venv; stock `jax-oneapi-0.12.1` control job 12487781 hung in the same spot and was killed at the 150 s cap). So the 2-node failure is NOT specific to cross-node cliques or to the `InitializeTopology` patch - the SYCL/oneCCL stack cannot compile its kernels for PVC on this node at all in this configuration. Treat the rebuild as unverified, not as a working fix.
- The earlier "560 MB log of longjmp spam" was one runaway process (job 12487777), since removed. One-node runs must use `timeout --signal=KILL` + redirect to file; stdout block-buffering hides progress otherwise.
- Patch fixes folded back into `patches/oneccl_initialize_topology.patch`: `@tsl//tsl/platform:numbers`, drop nonexistent `@com_google_absl//absl/strings:str_join`, and `CliqueIds clique_ids; clique_ids.Add(CliqueId(id_str));`.
- Net: do **not** merge or ship this as a working multi-node path yet. Use mpi4jax/oneccl4jax. The patch remains a starting point for upstream work or a private rebuild with deeper debugging.

## 2026-12-14 root cause and closure (jobs 12487848–12487893)

**Root cause, isolated with native oneCCL controls:** oneCCL 2021.15.2 cannot
create communicators for multiple local devices within one process. A native
oneCCL program using the same clique shape XLA builds (one communicator of size
`nodes * ndev`, created sequentially on one thread) passes at 1 device per
process and hangs in the communicator-creation loop at 2+ devices per process
(job 12487856, hosts `x1921c1s2b0n0`/`x1921c1s3b0n0`). The 2+ device logs stop
before the "all communicators created" print, so this is not a collective-use
or thread-concurrency failure. `MPI_Init_thread(..., MPI_THREAD_MULTIPLE, ...)`
does not fix it (job 12487859). XLA's oneAPI backend creates exactly one
communicator per local device, so it triggers the same failure for every
topology (1, 2, 4, 6, 8, 12 devices/rank; jobs 12487816/12487845–12487847).
Reproducer: `src/native_oneccl_clique.cpp` + `scripts/native_oneccl_clique.pbs`.
Native oneCCL 2021.15.2 allgather/allreduce without JAX works cross-node at
1 device/process (job 12487848), so the fabric and CXI are not the problem.

**Track B result (rebuild against oneCCL 2021.15.2): not viable.** oneCCL
2021.15.2 has no C API (`onecclAllReduce`, `onecclCommInitRankConfig`, ... are
absent from `libccl.so.1` and from the 2021.15.2 source tag; those were added in
the 2022.0.0 v2 C API). XLA's `oneccl_collectives`/`oneccl_communicator` require
the C API, so a plugin rebuilt against 2021.15.2 cannot compile. The plugin
therefore stays on oneCCL 2022.x, whose multi-local-device communicator path is
the buggy one. No further rebuild is warranted for this failure.

**Track A result (oneccl4jax per-rank GPU binding): works.** `src/oneccl4jax.cc` now
computes a node-local rank with `MPI_Comm_split_type` and binds its one private
communicator to `devices[local_rank % visible_gpus]`; `ONECCL4JAX_LOCAL_RANK`
can override it, and `scripts/oneccl4jax_rank_wrapper.sh` sets `ZE_AFFINITY_MASK` for
Intel MPI (which exports no local-rank variable). With one MPI rank per PVC tile
(24 ranks / 24 GPUs across 2 nodes), all 24 rank-local result files report `True`
for f32/f16/bf16 allreduce, allgather, reduce_scatter, and broadcast (job
12487902, `tests/oneccl_verify_order.py`: constant per-rank inputs so reductions are
order-independent). Before this, the shim used one rank/GPU on a node and every
rank collided on GPU 0.

**Exit/teardown (fixed, jobs 12487916/12488013/12488014/12488020-25):** ordinary Python exit used to hang (`mpiexec` RC=255, ranks SIGKILLed; `os._exit(0)` exited cleanly). Not oneCCL: the native control finalizes cleanly (24/24 `MPI_Finalize`, RC=0) once `CCL_KERNEL_PATH` is set — the earlier native abort was a launch-env bug. 3-leg probe (import-only / MPI-finalize / collective without finalize) showed every leg that calls `MPI_Finalize` exits cleanly; only the shim's own `MPI_Init_thread` without a matching finalize hangs. Fixed in `src/oneccl4jax.cc` with an `atexit` finalize registered only when the shim did the init. Rebuilt (job 12488023) and verified: normal exit RC=0 with 24/24 ranks (12488024) and the 24-rank correctness suite passes (`tests/oneccl_verify_order.py` uses plain `sys.exit(0)`; job 12488025, 24/24 PASS). `src/oneccl_run.py`'s `os._exit()` is now belt-and-suspenders, not required.

Net: the original "clique id callback" error is one problem, and the multi-local-
device oneCCL hang is the deeper one. The patched plugin still does not work
multi-node and should not be shipped. The supported multi-node path is the FFI
shim with one rank per GPU.

## Aurora confirmation (2026-12-14, job 9203275)

Same one-rank-per-GPU shim on Aurora `capacity` queue, built against the PyPI
oneCCL 2021.15.2 wheel with the Aurora venv (`/home/foremans/venvs/jax-oneapi-aurora`,
jax/jaxlib 0.12.1, oneAPI 2025.1 ABI) and Cray libfabric 2.3.1:
`Exit_status = 0`, 24/24 rank result files `True` for f32/f16/bf16 allreduce,
allgather, reduce_scatter and broadcast (24 `RESULT PASS`, 0 `RESULT FAIL`).
This is the same verified result as Sunspot job 12487902. Reproduction script:
`scripts/aurora_oneccl_verify.pbs`.

## Upstream filing

Filed as of 2026-12-14 — see `UPSTREAM.md` for the full map:

- `openxla/xla#55322` (clique-id bootstrap): updated with the native-control result.
- `uxlfoundation/oneCCL#249`: sequential multi-local-device communicator-creation hang; distinct from `#225` (concurrent creation) and from `#248` (one-visible-GPU-per-process with torch/XCCL). Comment `7708336517`.
- `jax-ml/jax#43460`: bf16 ops fail SPIR-V ingest on `jax-oneapi-pjrt` 0.12.1 (Sunspot evidence only; Aurora confirmation was not obtained).
- `mpi4jax/mpi4jax#345`: XPU USM staging PR (`saforem2:xpu-usm-staging`), verified on Sunspot job 12487975.

Nothing outstanding to file: the Python finalization hang was isolated to the shim and fixed (jobs 12488020–12488025; re-verified after the debug-gate rebuild as 12488471, 24/24 PASS); see `UPSTREAM.md`.
