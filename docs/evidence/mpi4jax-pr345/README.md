# mpi4jax PR 345 on Sunspot (earlier runs, pre-b310587)

Superseded by `docs/evidence/mpi4jax-b310587/` (commit `b310587`, `MPI4JAX_USE_SYCL_MPI=1`, Intel MPI `I_MPI_OFFLOAD=1|2`, jobs 12488715/16/17 and bench/hang). Kept for history: these are the shim-free runs behind [the earlier comment on PR #345](https://github.com/mpi4jax/mpi4jax/pull/345#issuecomment-7814143489).


Both jobs used 2 Sunspot nodes with 1 rank per node, Intel PVC, `jax-oneapi-pjrt` 0.12.1, Intel MPI 2021.18, and libfabric 2.7.0 with `cxi`. [mpi4jax PR reply](https://github.com/mpi4jax/mpi4jax/pull/345#issuecomment-7814143489)

| PBS job | mpi4jax commit | PBS exit | Result |
| --- | --- | ---: | --- |
| 12488617 | `cbe8a38544069d9d2d868c9d42ad17396dbf4bd3` | 1 | Missing SYCL FFI handler on both ranks |
| 12488619 | `71d6b7dbd17970cf127ef8566180b4285620cba6` | 0 | 26/26 checks passed on each rank |

The `sunspot-*.pbs` files are the exact PBS script bodies shown by `ezpz submit --dry-run` and submitted with `ezpz` 0.41.1. Both jobs ran [`verify.py`](verify.py) without a shim. It runs the original suite plus eager and JIT allreduce, allgather, and alltoall at 1 MiB and 16 MiB of float32 input per rank.

## Reproduce

1. On Sunspot, create a separate work directory on the shared home filesystem for each run. Clone [`saforem2/mpi4jax`](https://github.com/saforem2/mpi4jax) into `mpi4jax-src` inside it and check out the commit listed above. Place `verify.py` in the work directory alongside `mpi4jax-src`.
2. In `mpi4jax-src`, build with the oneAPI JAX venv from the launcher. The venv needs JAX and the oneAPI plugin at 0.12.1, NumPy, mpi4py built for Intel MPI, nanobind, and setuptools. The Sunspot build used these settings.

   ```bash
   v=/home/foremans/venvs/jax-oneapi-0.12.1
   export CMPLR_ROOT=/opt/aurora/26.26.0/oneapi/compiler/2025.3
   export I_MPI_ROOT=/opt/aurora/26.181.0/oneapi/mpi/latest
   export PATH="$CMPLR_ROOT/bin:$I_MPI_ROOT/bin:$PATH"
   export CC=icx CXX=icpx I_MPI_CC=icpx
   export MPI4JAX_BUILD_MPICC="$I_MPI_ROOT/bin/mpicc"
   export CFLAGS="-I$I_MPI_ROOT/include" LDFLAGS="-L$I_MPI_ROOT/lib"
   export LD_LIBRARY_PATH="$CMPLR_ROOT/lib:$I_MPI_ROOT/lib:$v/lib"
   "$v/bin/python" setup.py build_ext --inplace
   ```

3. Copy the PBS script for the commit you want to run. In the copy, set `cd` to your shared Sunspot work directory and set `v` to your oneAPI JAX venv. Adjust the PBS account if needed. From the host with `ezpz` and SSH access to Sunspot, set `remote_workdir` to that same directory and submit the edited copy.

   ```bash
   ezpz submit ./repro.pbs --remote sunspot --backend ssh --workdir "$remote_workdir" --dry-run
   ezpz submit ./repro.pbs --remote sunspot --backend ssh --workdir "$remote_workdir"
   ```

4. Check the terminal PBS exit status with `qstat -xf <job-id>`. The job writes `verify.<PBS_JOBID>.log` in its work directory. Check the `cxi` provider and both rank results.
