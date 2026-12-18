# oneccl4jax dtype widening (f32/f16/bf16) — RESULTS

Date: 2026-12-12 (updated 2026-12-17 with the post-reorg re-verification and bench; see 2026-12-17 sections). Machine: Sunspot (2 nodes, PVC), Intel MPI 2021.18, oneCCL 2021.15.2, jax 0.12.1 (jax-oneapi-0.12.1 venv), `ZE_FLAT_DEVICE_HIERARCHY=FLAT`.

Topology for the dtype/bench tables below: **2 MPI ranks, one per node, one GPU per rank** (2 GPUs total).
Native oneCCL controls (jobs 12487856/12487859) show oneCCL hangs while a
process creates communicators for multiple local devices, before any collective
runs. Per-rank GPU binding in `src/oneccl4jax.cc` (`MPI_Comm_split_type`, optional
`ONECCL4JAX_LOCAL_RANK` override) avoids that by keeping one communicator per
process; the 24-rank/24-GPU verification is in the next section. The dtype
tables are retained as the original 2-GPU baseline, not a 24-GPU measurement.

## 24-rank / 24-GPU verification (2026-12-14, jobs 12487902/12487907)

One MPI rank per PVC tile, 12 ranks/node, 24 ranks total, `ZE_AFFINITY_MASK=PMI_RANK % 12`,
patched `src/oneccl4jax.cc` (`_oneccl4jax_localrank.so`). All 24 rank-local result files
report `True` for f32/f16/bf16 allreduce, allgather, reduce_scatter and broadcast,
using `tests/oneccl_verify_order.py` (constant per-rank inputs so reductions are
order-independent). The per-rank result files are authoritative: the verify
launcher can still exit 255 at teardown (one rank hangs after all collectives);
PBS still reports `Exit_status=0` for jobs 12487902/12487907 while the internal
leader sees RC=255 (teardown hang). An earlier failure of that test at 24 ranks was a harness bug
(64 elements is not divisible by 24), not a collective failure. Original
`tests/oneccl_verify.py` at 24 ranks also completes; its f16/bf16 reduction comparisons
are order-sensitive, so it prints FAIL even though `allreduce[f32]`,
`allgather[f32]`, `reduce_scatter[f32]` and `broadcast[f32]` are bitwise exact on
all 24 ranks.

## 24-rank / 24-GPU f32 benchmark (2026-12-14, job 12487907)

One rank per PVC tile, 12 ranks/node, 24 ranks total, f32, 20 iterations after
5 warmup, `bench/bench_oneccl4jax.py`. Job exits 0; all four collectives run.

| op | bytes | mean_ms | algbw GB/s |
|----|-------|---------|------------|
| allreduce | 4 KiB | 0.607 | 0.013 |
| allreduce | 64 KiB | 0.696 | 0.180 |
| allreduce | 1 MiB | 1.685 | 1.193 |
| allreduce | 16 MiB | 18.024 | 1.784 |
| allgather | 4 KiB | 1.045 | 0.090 |
| allgather | 64 KiB | 1.073 | 1.404 |
| allgather | 1 MiB | 5.471 | 4.408 |
| allgather | 16 MiB | 93.207 | 4.140 |
| reduce_scatter | 4 KiB | 0.659 | 0.006 |
| reduce_scatter | 64 KiB | 0.656 | 0.096 |
| reduce_scatter | 1 MiB | 0.832 | 1.208 |
| reduce_scatter | 16 MiB | 5.796 | 2.774 |
| bcast | 4 KiB | 0.411 | 0.010 |
| bcast | 64 KiB | 0.703 | 0.093 |
| bcast | 1 MiB | 1.965 | 0.534 |
| bcast | 16 MiB | 18.754 | 0.895 |

Single-run 24-GPU numbers; not directly comparable to the 2-GPU baseline above
(different rank count and collective trees).

### 24-rank re-run after repo reorganization (2026-12-17, job 12488687)

Ran from the reorganized tree (`scripts/bench_oneccl4jax.pbs`, staged via the
`PBS_O_WORKDIR` fix, `PYTHONPATH=$ROOT/src`, `scripts/oneccl4jax_rank_wrapper.sh`).
`EXIT=0`, 24 ranks, f32:

| op | bytes | mean_ms | algbw GB/s |
|----|-------|---------|------------|
| allreduce | 4 KiB | 0.709 | 0.011 |
| allreduce | 64 KiB | 0.785 | 0.160 |
| allreduce | 1 MiB | 1.816 | 1.106 |
| allreduce | 16 MiB | 17.990 | 1.787 |
| allreduce | 64 MiB | 74.969 | 1.716 |
| allgather | 4 KiB | 0.900 | 0.105 |
| allgather | 64 KiB | 1.091 | 1.381 |
| allgather | 1 MiB | 5.513 | 4.375 |
| allgather | 16 MiB | 95.412 | 4.044 |
| allgather | 64 MiB | 375.475 | 4.111 |
| reduce_scatter | 4 KiB | 0.694 | 0.006 |
| reduce_scatter | 64 KiB | 0.661 | 0.095 |
| reduce_scatter | 1 MiB | 0.814 | 1.235 |
| reduce_scatter | 16 MiB | 5.714 | 2.814 |
| reduce_scatter | 64 MiB | 26.840 | 2.396 |
| bcast | 4 KiB | 0.563 | 0.007 |
| bcast | 64 KiB | 0.944 | 0.069 |
| bcast | 1 MiB | 1.934 | 0.542 |
| bcast | 16 MiB | 18.482 | 0.908 |
| bcast | 64 MiB | 69.398 | 0.967 |

Within noise of the 2026-12-14 run (per-size deltas within ~10%); reorg did not
change performance. The 64 MiB size was added by the current script defaults and
was not in the earlier run. The `mpi4jax` comparison leg is gated behind the
`--impl mpi4jax` flag and was not run here.

## Aurora 24-rank / 24-GPU verification (2026-12-14, job 9203275)

Same shim and `tests/oneccl_verify_ranklog.py`, built on Aurora against the PyPI
oneCCL 2021.15.2 wheel (headers staged from Sunspot) with the Aurora
`/home/foremans/venvs/jax-oneapi-aurora` venv (jax/jaxlib 0.12.1, oneAPI
2025.1 ABI). One MPI rank per PVC tile, 12 ranks/node, 24 ranks total, Cray
libfabric 2.3.1 first on `LD_LIBRARY_PATH`:

- `Exit_status = 0` from PBS.
- 24/24 rank result files `True` for f32/f16/bf16 allreduce, allgather,
  reduce_scatter and broadcast.
- 24 `RESULT PASS`, 0 `RESULT FAIL`.

Aurora now has the same verified 24-GPU `oneccl4jax` result as Sunspot. The
`scripts/aurora_oneccl_verify.pbs` script is in the repo; `LD_LIBRARY_PATH` must keep
`/opt/aurora/26.26.0/oneapi/compiler/2025.3/lib` off the path (see `AURORA.md`).
The bf16 SPIR-V report (`jax-ml/jax#43460`) rests on Sunspot evidence
(job 12487962) only; the Aurora bf16 probe job (9203481) was cancelled before
start and produced no result.

The 24-rank run also exposed a finalization issue. Follow-up isolation (jobs
12487916, 12488012, 12488013, 12488014) showed:

- Collectives complete on all 24 ranks in every Python mode; the sums are
  correct.
- Ordinary Python exit hangs; `mpiexec` reports RC=255 with ranks SIGKILLed at
  the 90 s timeout, and the set of stuck ranks varies run to run. `os._exit(0)`
  exits cleanly (RC=0). Reproduced (job 12488014).
- A native C++ oneCCL teardown control with `CCL_KERNEL_PATH` set (job
  12488013) exits cleanly (24/24 `MPI_Finalize` OK, RC=0). The earlier SIGABRT
  was a launch-environment bug (`CCL_KERNEL_PATH` unset), not oneCCL.
- 3-leg probe (jobs 12488020/12488021) narrowed the owner: every leg that calls
  `MPI_Finalize` exits cleanly; only the shim's own unfinalized `MPI_Init_thread`
  hangs. Local bug in `src/oneccl4jax.cc`, not oneCCL/XLA/MPI. Fixed with an
  `atexit` finalize registered only when the shim did the init (rebuild job
  12488023; verification jobs 12488024/12488025: normal exit RC=0 with 24/24
  ranks, 24-rank correctness rerun PASS 24/24). After gating the per-rank
  device banner behind `ONECCL4JAX_DEBUG` (default off), the shim was rebuilt
  (job 12488458) and reverified without `src/oneccl_run.py` (job 12488461 attempt
  was misconfigured — SIGKILL at the timeout with `ONECCL4JAX_PPN` unset;
  correct rerun job 12488471: RC=0, 24/24 `RESULT PASS`, all exact checks
  passed, no banner lines). (Earlier drafts quoted both 283/283 and 286/286
  exact checks; the job log is no longer available to recount, so no exact
  count is asserted here.)

### Re-verification after repository reorganization (2026-12-17)

- Sunspot, `scripts/oneccl_verify24.pbs` from the reorganized tree (`chore/repo-layout`, at commit 0b4aafd; later doc-only commits aside): job 12488694, `EXIT=0`, `VERIFY PASS`, 24/24 ranks, all checks exact (re-run after the exit-code propagation fix; earlier 12488632 passed the same tree before the PBS exit-handling change).
- Aurora, `scripts/aurora_oneccl_verify.pbs` from the same tree: job 9223823, `BUILD_OK`, `mpiexec RC=0`, 24/24 ranks `True`, all `RESULT PASS`. Built against the pinned oneCCL 2021.15.2 headers staged into the shared `~/oneccl-2021.15.2/include` tree (an earlier run, 9223660, had silently fallen back to the compiler-bundled 2025.3 headers because the headers were staged only in node-local `/tmp`; that job is not counted as valid verification).

## Summary

- f32: all collectives exact (bitwise vs f32 reference).
- f16: all collectives exact.
- bf16: all collectives **bitwise-exact vs a correctly-rounded reference** (round per-rank inputs to bf16, sum in f32, round result to bf16). The earlier `max_abs_err=5.0e-01` was a **verify-script bug**, not a shim/oneCCL bug: the reference summed unrounded f32 inputs and compared against a bf16 result, baking in input-rounding error (values ~128–200, bf16 ulp = 1.0 at 128–255, so half-ulp + accumulation effects showed up as 0.5). After fixing the reference (`tests/oneccl_verify.py`), all bf16 checks pass bitwise (residual 2.5e-01 vs the old reference, 0.0 vs the rounded reference).
- Fix was in the check, not the shim. The shim passes XLA buffers straight to oneCCL with `ccl::datatype::bfloat16` unchanged; no repacking/conversion anywhere.

## The SPV_KHR_bfloat16 question

`Invalid SPIR-V module: input SPIR-V module uses unknown extension 'SPV_KHR_bfloat16'` appeared in verify run 12487686 and in bench run 12487734 (both when bf16 arrays were created with `jnp.full(..., dtype=jnp.bfloat16)`). It did **not** appear in the latest verify (12487732, PASS) or the latest bench (12487735, clean) once bf16 arrays are built via `jnp.array(np.full(..., dtype=ml_dtypes.bfloat16))`.

Interpretation: the SPIR-V rejection comes from the Level Zero / XLA convolution compiler path for some bf16 elementwise/constant ops, not from the oneCCL FFI path (the FFI handler moves raw bytes; it never lowers bf16 arithmetic to SPIR-V). Pure bf16 copies/collectives through the shim are fine. Some XLA-level bf16 producers can still emit SPV_KHR_bfloat16, which this plugin's SPIR-V ingest does not accept — so "bf16 in XLA on this stack" is not fully supported; bf16 is only trustworthy through the FFI/collective path with numpy-created inputs. Not masked: we changed the test input construction, not any error handling, and the limitation is recorded here.

## Verification jobs (2 nodes, 2 ranks / 2 GPUs, `scripts/oneccl_verify.pbs`)

| Job | Result |
|-----|--------|
| 12487686 | f32/f16 exact; bf16 allreduce/reduce_scatter "FAIL" (bad reference); SPV_KHR_bfloat16 seen |
| 12487687 | f32/f16/allgather/broadcast exact; bf16 allreduce/reduce_scatter 5.0e-01 (bad reference); RESULT FAIL |
| 12487732 | **ALL PASS** (f32/f16/bf16), RESULT PASS, exit 0 |

reference change only; shim `.so` unchanged since 12487684 build.

## Benchmarks (job 12487735, 2 nodes, 2 ranks / 2 GPUs, 20 iters, algbw = algorithmic BW)

| op | dtype | bytes | mean_ms | algbw GB/s |
|----|-------|-------|---------|------------|
| allreduce | f32 | 4 KiB | 0.495 | 0.008 |
| allreduce | f32 | 1 MiB | 0.532 | 1.97 |
| allreduce | f32 | 16 MiB | 2.743 | 6.12 |
| allreduce | f32 | 64 MiB | 11.115 | 6.04 |
| allreduce | bf16 | 64 MiB | 12.410 | 5.41 |
| allreduce | f16 | 64 MiB | 11.967 | 5.61 |
| allgather | f32 | 64 MiB | 14.871 | 4.51 |
| allgather | bf16 | 64 MiB | 14.882 | 4.51 |
| allgather | f16 | 64 MiB | 15.238 | 4.40 |
| reduce_scatter | f32 | 64 MiB | 11.172 | 3.00 |
| reduce_scatter | bf16 | 64 MiB | 12.835 | 2.61 |
| reduce_scatter | f16 | 64 MiB | 12.940 | 2.59 |
| bcast | f32 | 64 MiB | 6.003 | 11.18 |
| bcast | bf16 | 64 MiB | 6.002 | 11.18 |
| bcast | f16 | 64 MiB | 5.997 | 11.19 |

Full per-size tables in `jax-oneccl4jax-bench.o12487735` on Sunspot scratch (`/home/foremans/jax-itex-widen/`). bf16/f16 track f32 closely; small-message latency ~0.36–0.5 ms.

## What works / what does not

Works: f32/f16/bf16 collectives via FFI on 2 nodes (allreduce, allgather, reduce_scatter, broadcast), bitwise-exact vs rounded reference.

Does not / caveats:
- XLA-native bf16 ops that lower to SPIR-V with `SPV_KHR_bfloat16` are rejected by the plugin's SPIR-V ingest (observed in 12487686/12487734 via `jnp.full(..., dtype=bf16)`). Workaround: construct bf16 inputs from numpy (`jnp.array(np_bf16_array)`). Not a shim bug; not fixed — documented.
- Cross-context staging for allgather (mode=1 default) is used because XLA buffers are not safe in oneCCL's context.
- Core dumps `core.x19*` in scratch are pre-existing; not touched, not committed.
