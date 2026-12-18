#!/usr/bin/env bash
# Bind each MPI rank to one local GPU.
#
# Intel MPI (the launcher used by these PBS scripts) exports only the global
# PMI_RANK, not a node-local rank. Set ONECCL4JAX_PPN to ranks per node.
# The shim can also derive the local rank itself via MPI_Comm_split_type;
# this wrapper only scopes ZE_AFFINITY_MASK so each rank sees one GPU.
set -euo pipefail

ppn="${ONECCL4JAX_PPN:-1}"
rank="${PMI_RANK:-${OMPI_COMM_WORLD_RANK:-${SLURM_PROCID:-0}}}"
local_rank=$(( rank % ppn ))

export ZE_AFFINITY_MASK="$local_rank"
exec "$@"
