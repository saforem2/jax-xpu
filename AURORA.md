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

## Repro / bisect results (job 9196148, bisect2 pending queue slot)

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

## ldd diff (plugin xla_oneapi_plugin.so, good vs 2025.3-prepended)
Overridden by 2025.3: libsycl.so.8, libOpenCL.so.1, libhwloc.so.15, libimf.so,
libintlc.so.5, libirc.so, libirng.so, libsvml.so, libur_loader.so.0,
libur_adapter_level_zero.so.0, libur_adapter_opencl.so.0 (all resolve to 2025.3 instead of venv).

## Root cause (partial)
Not yet narrowed to a single .so; per-library bisect (bisect2.pbs: libiomp5, libsycl.so.8,
libur_loader.so.0, libhwloc.so.15, libimf, libintlc, libOpenCL) is queued behind the
per-user Q-state limit (job 9196499 holds the debug slot; bisect2 not yet run).
The venv ships its own libsycl/libimf/libur_* (oneAPI 2025.1-era, matching venv build);
2025.3's newer copies get picked up and one of them trips glibc's pthread priority
assertion (tpp.c) — classic old-glibc vs new-libpthread-priority-API mismatch.
Most likely single culprit candidates: libiomp5.so (2025.3 build, Dec/Jan dated) or libsycl.so.8.

## Original failing jobs explained
- 9191391 (jax-mpi4jax-smoke): script sources 2025.3 vars.sh AND prepends 2025.3 compiler lib
  to LD_LIBRARY_PATH. Fails exactly as predicted.
- 9191264 (jax-mpi4jax-verify-all): `mpi4jax_verify_all_aurora_i0.pbs` sources 2025.3 vars.sh
  and prepends 2025.3 compiler lib. Fails identically (both ranks abort).
- 9191264/9191391 are NOT evidence of an Aurora JAX/plugin defect; fix = drop 2025.3 from env.

## Remaining unknowns
- Single responsible .so within 2025.3 set (bisect pending queue slot).
- Whether venv should be rebuilt against 2025.3 instead of avoiding it.
- Whether mpirun-spawned ranks need the same env scrub (yes, per 9191264: both ranks aborted).
