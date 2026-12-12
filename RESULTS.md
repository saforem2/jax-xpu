# oneccl4jax dtype widening (f32/f16/bf16) — RESULTS

Date: 2026-12-12. Machine: Sunspot (2 nodes, PVC), Intel MPI 2021.18, oneCCL 2021.15.2, jax 0.12.1 (jax-oneapi-0.12.1 venv), `ZE_FLAT_DEVICE_HIERARCHY=FLAT`.

## Summary

- f32: all collectives exact (bitwise vs f32 reference).
- f16: all collectives exact.
- bf16: all collectives **bitwise-exact vs a correctly-rounded reference** (round per-rank inputs to bf16, sum in f32, round result to bf16). The earlier `max_abs_err=5.0e-01` was a **verify-script bug**, not a shim/oneCCL bug: the reference summed unrounded f32 inputs and compared against a bf16 result, baking in input-rounding error (values ~128–200, bf16 ulp = 1.0 at 128–255, so half-ulp + accumulation effects showed up as 0.5). After fixing the reference (`oneccl_verify.py`), all bf16 checks pass bitwise (residual 2.5e-01 vs the old reference, 0.0 vs the rounded reference).
- Fix was in the check, not the shim. The shim passes XLA buffers straight to oneCCL with `ccl::datatype::bfloat16` unchanged; no repacking/conversion anywhere.

## The SPV_KHR_bfloat16 question

`Invalid SPIR-V module: input SPIR-V module uses unknown extension 'SPV_KHR_bfloat16'` appeared in verify run 12487686 and in bench run 12487734 (both when bf16 arrays were created with `jnp.full(..., dtype=jnp.bfloat16)`). It did **not** appear in the latest verify (12487732, PASS) or the latest bench (12487735, clean) once bf16 arrays are built via `jnp.array(np.full(..., dtype=ml_dtypes.bfloat16))`.

Interpretation: the SPIR-V rejection comes from the Level Zero / XLA convolution compiler path for some bf16 elementwise/constant ops, not from the oneCCL FFI path (the FFI handler moves raw bytes; it never lowers bf16 arithmetic to SPIR-V). Pure bf16 copies/collectives through the shim are fine. Some XLA-level bf16 producers can still emit SPV_KHR_bfloat16, which this plugin's SPIR-V ingest does not accept — so "bf16 in XLA on this stack" is not fully supported; bf16 is only trustworthy through the FFI/collective path with numpy-created inputs. Not masked: we changed the test input construction, not any error handling, and the limitation is recorded here.

## Verification jobs (2 nodes, `oneccl_verify.pbs`)

| Job | Result |
|-----|--------|
| 12487686 | f32/f16 exact; bf16 allreduce/reduce_scatter "FAIL" (bad reference); SPV_KHR_bfloat16 seen |
| 12487687 | f32/f16/allgather/broadcast exact; bf16 allreduce/reduce_scatter 5.0e-01 (bad reference); RESULT FAIL |
| 12487732 | **ALL PASS** (f32/f16/bf16), RESULT PASS, exit 0 |

reference change only; shim `.so` unchanged since 12487684 build.

## Benchmarks (job 12487735, 2 nodes, 20 iters, algbw = algorithmic BW)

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
