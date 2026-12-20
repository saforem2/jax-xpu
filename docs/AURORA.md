# Aurora: JAX oneAPI plugin aborts with 2025.3 compiler libs on LD_LIBRARY_PATH

Date: 2026-12-12. Node: x4502c7s3b0n0 (job 9196148, bisect), jobs 9191391 / 9191264 (original failures).

## TL;DR
`import jax; jax.devices()` on Aurora aborts with

    Fatal glibc error: tpp.c:83 (__pthread_tpp_change_priority): assertion failed:
    new_prio == -1 || (new_prio >= fifo_min_prio && new_prio <= fifo_max_prio)

**iff** `/opt/aurora/26.26.0/oneapi/compiler/2025.3/lib` is on `LD_LIBRARY_PATH`
(directly, or transitively via sourcing `compiler/2025.3/env/vars.sh`).
With the stock venv env (no 2025.3 compiler lib) it works: 12 OneapiDevices, exit 0.
This **contradicts** the earlier "Aurora broken regardless of env" note — the
failures were all jobs that sourced the 2025.3 compiler environment.

## Working recipe (verified, exit 0, 12 devices)

    V=/home/foremans/venvs/jax-oneapi-aurora
    export LD_LIBRARY_PATH=/opt/aurora/26.181.0/oneapi/mpi/latest/lib:/opt/aurora/26.26.0/oneapi/umf/1.0/lib:$V/lib
    export ZE_FLAT_DEVICE_HIERARCHY=FLAT
    export FI_PROVIDER=cxi        # optional; unsetting also fine
    $V/bin/python -c "import jax; print(jax.devices())"

Minimal confirmed-good: just the line above for LD_LIBRARY_PATH. OMP_NUM_THREADS=1
and GLIBC_TUNABLES=glibc.pthread.rseq=0 are NOT required (both also pass, but base passes too).
Unsetting ZE_FLAT_DEVICE_HIERARCHY / FI_PROVIDER also passes — neither is the cause.
2025.1 compiler env (`/opt/aurora/26.181.0/oneapi/compiler/2025.1.1/env/vars.sh`) also passes.
Do NOT add 2025.3 compiler lib, do NOT source its vars.sh.

## Repro / bisect results (jobs 9196148, 9196597, 9196624)

| case | result |
|---|---|
| A: base env | PASS (12 devices) |
| B: base + `/opt/aurora/26.26.0/oneapi/compiler/2025.3/lib` | ABORT (tpp.c:83) |
| C: base + libfabric 2.3.1 | PASS |
| D: source 2025.3 vars.sh | ABORT |
| E: base + OMP_NUM_THREADS=1 | PASS |
| F: base + GLIBC_TUNABLES=glibc.pthread.rseq=0 | PASS |
| G: base, ZE_FLAT unset | PASS |
| H: base, FI_PROVIDER unset | PASS |
| I: base + 2025.1 compiler vars.sh | PASS |

Deterministic across runs; abort happens at plugin/runtime init before devices print.

### Per-library bisect (job 9196597, bisect2.pbs)
Single-lib cases (each symlinked alone onto the base env):

| case | result |
|---|---|
| base | PASS (12 devices) |
| +libiomp5.so only | PASS |
| +libiomp5.so.5 only | PASS |
| +libsycl.so.8 only | plugin load fail: `LIBUR_LOADER_0.12 not found` (venv libur_loader is 0.11-era) |
| +libsycl.so.8.0.0 only | PASS |
| +libur_loader.so.0 only | plugin load fail: `LIBUR_LOADER_0.11 not found` (2025.3 loader is 0.12, venv libsycl needs 0.11) |
| +libhwloc.so.15 only | PASS |
| +libimf.so only | PASS |
| +libintlc.so.5 only | PASS |
| +libOpenCL.so.1 only | PASS |
| +libirc.so only | PASS |
| +libirng.so only | PASS |
| +libsvml.so only | PASS |
| +libur_adapter_level_zero.so.0 only | backend init fail: "No visible GPU devices" (adapter/loader mismatch, NOT tpp abort) |
| +libur_adapter_opencl.so.0 only | PASS |
| iomp5 both (.so + .so.5) | PASS |
| sycl pair (.so.8 + .so.8.0.0) | plugin load fail (same LIBUR_LOADER_0.12) |
| ur_adapter pair (l0 + opencl) | backend init fail: "No visible GPU devices" |
| full 2025.3 compiler lib | ABORT (tpp.c:83) — reproduced |

Combo bisect (job 9196624, bisect3.pbs, sycl+ur stack together):

| case | result |
|---|---|
| ur-stack only (loader+level_zero+opencl adapters) | plugin load fail (`LIBUR_LOADER_0.12` vs venv sycl needing 0.11) — NOT tpp abort |
| sycl+ur stack (sycl .8/.8.0.0 + loader + both adapters) | **ABORT (tpp.c:83)** |
| sycl+ur+iomp5 | **ABORT (tpp.c:83)** |

Conclusion: the tpp.c:83 abort is NOT attributable to any single library.
No single 2025.3 lib reproduces it; the minimal reproducing set found is the
{libsycl.so.8, libur_loader.so.0, libur_adapter_level_zero.so.0,
libur_adapter_opencl.so.0} combination (sycl+ur stack). iomp5 is exonerated.
Mixed-version pairing is itself incoherent (2025.3 sycl requires LIBUR_LOADER_0.12;
venv's libsycl requires LIBUR_LOADER_0.11) — in the full 2025.3 env all four move
together and the pthread-priority assertion fires during plugin init. Root cause is
"mixing/replacing the SYCL+UR runtime stack with 2025.3", not one .so.

## ldd diff (plugin xla_oneapi_plugin.so, good vs 2025.3-prepended)
Overridden by 2025.3: libsycl.so.8, libOpenCL.so.1, libhwloc.so.15, libimf.so,
libintlc.so.5, libirc.so, libirng.so, libsvml.so, libur_loader.so.0,
libur_adapter_level_zero.so.0, libur_adapter_opencl.so.0 (all resolve to 2025.3 instead of venv).

## Root cause
Not a single .so. The tpp.c:83 abort reproduces only when the 2025.3
SYCL+UR runtime stack (libsycl.so.8 + libur_loader.so.0 + libur_adapter_level_zero.so.0
+ libur_adapter_opencl.so.0) is prepended to LD_LIBRARY_PATH together (job 9196624).
Every single-lib and iomp5-inclusive case either passes or fails with a benign
symbol-version mismatch; no individual 2025.3 library triggers the abort.
The venv ships its own libsycl/libimf/libur_* (oneAPI 2025.1-era, matching the venv
build); 2025.3's newer copies move together and the pthread-priority assertion fires
during plugin init — classic old-glibc vs new-libpthread-priority-API mismatch,
triggered by the SYCL/UR runtime pair, not by libimf/libintlc/iomp5/hwloc/OpenCL.

## Original failing jobs explained
- 9191391 (jax-mpi4jax-smoke): script sources 2025.3 vars.sh AND prepends 2025.3 compiler lib
  to LD_LIBRARY_PATH. Fails exactly as predicted.
- 9191264 (jax-mpi4jax-verify-all): `mpi4jax_verify_all_aurora_i0.pbs` sources 2025.3 vars.sh
  and prepends 2025.3 compiler lib. Fails identically (both ranks abort).
- 9191264/9191391 are NOT evidence of an Aurora JAX/plugin defect; fix = drop 2025.3 from env.

## Remaining unknowns
- Whether venv should be rebuilt against 2025.3 instead of avoiding it.
- Whether mpirun-spawned ranks need the same env scrub (yes, per 9191264: both ranks aborted).
- Exact mechanism inside the SYCL/UR pair that raises the pthread-priority
  assertion (e.g. UR adapter spawning threads with SCHED_FIFO under a 2025.3
  runtime on Aurora's glibc); not isolated further — per-library bisect is exhausted.

## oneCCL 2021.15.2 headers must live in the shared tree (2026-12-17)

`scripts/aurora_oneccl_verify.pbs` builds `_oneccl4jax.so` against oneCCL 2021.15.2
(the wheel that ships `lib/libccl.so`). The wheel does **not** ship C++ headers, and the
headers were originally staged in the submitting node's `/tmp/include` — but `/tmp` is
node-local on compute nodes, so the compute node that runs the build never saw them.
The build then silently picked up the compiler-bundled oneCCL 2025.3 headers and the
job (`9223660`) reported `RESULT PASS`. Validating the wrong thing.

Fix / required manual state (not automated):

1. oneCCL 2021.15.2 headers (from the matching upstream release) live in
   `/home/foremans/oneccl-2021.15.2/include/oneapi/` on Aurora (shared home, visible
   to all nodes).
2. `scripts/aurora_oneccl_verify.pbs` hard-fails (`exit 1`) if
   `$ONECCL/include/oneapi/ccl.hpp` is absent — no silent fallback.
3. Do **not** stage headers into `/tmp`; the job would appear to pass while testing
   the wrong oneCCL.

Re-verified after this fix: job 9223823, `BUILD_OK`, `mpiexec RC=0`, 24/24 `RESULT PASS`.
An intermediate job with the node-local `/tmp` failure was 9223734 (`ETXTBSY` on a
freshly-written `mask_wrapper.sh`; fixed by using the committed
`scripts/oneccl4jax_rank_wrapper.sh`).

If `~/oneccl-2021.15.2/include` is ever wiped: restore `include/oneapi/` from the
oneCCL v2021.15.2 source tree (headers only, matching `oneccl-2021.15.2/lib/libccl.so`),
or re-derive them from the Sunspot copy of the unpacked source.

## TL;DR working recipe (moved from README, 2026-12-12)

```bash
V=/home/foremans/venvs/jax-oneapi-aurora
export LD_LIBRARY_PATH=/opt/aurora/26.181.0/oneapi/mpi/latest/lib:/opt/aurora/26.26.0/oneapi/umf/1.0/lib:$V/lib
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
$V/bin/python -c "import jax; print(jax.devices())"   # 12 devices
```

Do **not** put `/opt/aurora/26.26.0/oneapi/compiler/2025.3/lib` on `LD_LIBRARY_PATH`,
and do not `source` its `vars.sh`. 2025.1 compiler env also passes; libfabric 2.3.1 fine.
Multi-node oneCCL verification: `scripts/aurora_oneccl_verify.pbs` (jobs 9223823 and
9203275, 24/24 `RESULT PASS`); Sunspot re-verify with `scripts/oneccl_verify24.pbs`
(job 12488632) and Aurora 9223823 after the 2026-12 reorg.
