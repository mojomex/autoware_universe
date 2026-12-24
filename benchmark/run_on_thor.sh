#!/bin/bash
# Runs the benchmarks on a DRIVE Thor, as one exclusive Slurm job, and copies the results back.
#
# Usage: THOR_ENV=<path> THOR_CUDA_ROOT=<path> \
#   ./run_on_thor.sh <ssh host> <autoware_universe checkout> <baseline ref> <candidate ref>
#
# THOR_ENV is a script on the Thor that sets up ROS 2, an Autoware workspace and CUDA, and
# THOR_CUDA_ROOT the CUDA toolkit for CMake. Both are relative to the home directory there.
set -euo pipefail

host=${1:?ssh host}
repo=${2:?path to a checkout of autoware_universe}
baseline_ref=${3:?baseline ref}
candidate_ref=${4:?candidate ref}
thor_env=${THOR_ENV:?environment script on the Thor}
thor_cuda_root=${THOR_CUDA_ROOT:?CUDA toolkit on the Thor}

here=$(cd "$(dirname "$0")" && pwd)
baseline=$("$here/export.sh" "$repo" "$baseline_ref" "$here/build/src-baseline")
candidate=$("$here/export.sh" "$repo" "$candidate_ref" "$here/build/src-candidate")

ssh "$host" mkdir -p dc-benchmark/build
rsync -a --exclude build --exclude results "$here/" "$host:dc-benchmark/"
rsync -a --delete "$here/build/src-baseline" "$here/build/src-candidate" "$host:dc-benchmark/build/"
ssh "$host" "srun --partition=normal --exclusive --time=15 --job-name=dc-benchmark bash -c '
  source ~/$thor_env 2> /dev/null
  export GPU_ARCH=110 OUT=\$HOME/dc-benchmark/results/thor
  export MACHINE=\"NVIDIA DRIVE AGX Thor devkit, CPU and GPU clocks fixed at their maximum\"
  export CMAKE_ARGS=-DCUDA_TOOLKIT_ROOT_DIR=\$HOME/$thor_cuda_root
  ~/dc-benchmark/run.sh - $baseline $candidate 4'"
mkdir -p "$here/results/thor"
rsync -a --delete "$host:dc-benchmark/results/thor/" "$here/results/thor/"
