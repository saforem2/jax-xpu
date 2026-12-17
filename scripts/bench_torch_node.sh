#!/bin/bash
# Per-node launcher for the torch leg of bench/bench_xpu.py under pbsdsh.
# pbsdsh does NOT forward the parent env or PBS_NODEFILE, so the node list is
# passed as arguments: scripts/bench_torch_node.sh NODE0 NODE1 ...
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export FI_PROVIDER=cxi

SPACK=/opt/aurora/26.181.0/spack/unified/1.1.1/install/linux-x86_64
FW=/opt/aurora/26.181.0/frameworks/aurora_frameworks-2026.1.0
export LD_LIBRARY_PATH=/opt/cray/libfabric/2.7.0/lib64:$SPACK/pti-gpu-0.17.0-jjvueym/lib64:$SPACK/pti-gpu-0.17.0-jjvueym/lib:$SPACK/hdf5-1.14.6-h7d6au5/lib:$SPACK/intel-oneapi-runtime-2026.1.0-sesoxjw/lib:$SPACK/gcc-runtime-14.3.0-pzdp6un/lib:/opt/aurora/26.181.0/intel-gpu-umd/2026.06.19/lib64/intel-opencl:/opt/aurora/26.181.0/intel-gpu-umd/2026.06.19/lib64:/opt/aurora/26.181.0/oneapi/mkl/latest/lib:/opt/aurora/26.181.0/oneapi/2026.1/lib
TPY="$FW/bin/python"

NODES=("$@")
export WORLD_SIZE=${#NODES[@]}
HOST=$(hostname)
export RANK=0 LOCAL_RANK=0
key() { local h=${1%%.*}; printf '%s' "${h%%-*}"; }
HOST_K=$(key "$HOST")
for i in "${!NODES[@]}"; do
  NODE_K=$(key "${NODES[$i]}")
  if [[ "$HOST_K" == "$NODE_K" ]]; then RANK=$i; break; fi
done
echo "rank-detect host=$HOST key=$HOST_K"
export MASTER_ADDR=${NODES[0]} MASTER_PORT=${MASTER_PORT:-29517} RANK LOCAL_RANK
echo "host=$HOST RANK=$RANK WORLD_SIZE=$WORLD_SIZE MASTER_ADDR=$MASTER_ADDR nodes=${NODES[*]}"
exec "$TPY" -u "$ROOT/bench/bench_xpu.py" --framework torch
