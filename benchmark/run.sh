#!/bin/bash
# Builds the benchmarks against two versions of the distortion correction and runs both.
#
# Usage: ./run.sh <autoware_universe checkout> <baseline ref> <candidate ref> [core to pin to]
#
# Environment variables:
#   GPU_ARCH    also run the CUDA benchmark, compiled for this architecture (e.g. 120, 110 on Thor)
#   OUT         where the results go (default: results/<host name>)
#   ROUNDS      how often the two versions take turns (default: 3)
#   MACHINE     what to call the machine in the results
#   CMAKE_ARGS  passed to CMake
#
# Needs a sourced ROS 2 environment with an Autoware workspace, see README.md. The two refs are
# exported from the checkout with `git archive`, so the checkout itself is left alone. With `-` for
# the checkout, the sources that run_on_thor.sh has already put into build/ are used.
set -euo pipefail

repo=${1:?path to a checkout of autoware_universe}
baseline_ref=${2:?baseline ref, e.g. the merge base with main}
candidate_ref=${3:?candidate ref, e.g. the head of the pull request}
core=${4:-2}
rounds=${ROUNDS:-3}

here=$(cd "$(dirname "$0")" && pwd)
build="$here/build"
results=${OUT:-$here/results/$(hostname)}
mkdir -p "$build" "$results"
rm -f "$results"/{cpu,cuda}-*.json

read -ra cmake_args <<< "${CMAKE_ARGS:-}"
benchmarks=(cpu)
[ -z "${GPU_ARCH:-}" ] || benchmarks+=(cuda)

declare -A sha
for variant in baseline candidate; do
  ref_name="${variant}_ref"
  if [ "$repo" = - ]; then
    sha[$variant]=${!ref_name}
  else
    sha[$variant]=$("$here/export.sh" "$repo" "${!ref_name}" "$build/src-$variant")
  fi
done

pids=()
for variant in baseline candidate; do
  for benchmark in "${benchmarks[@]}"; do
    source=$here
    [ "$benchmark" = cpu ] || source=$here/cuda
    (
      cmake -S "$source" -B "$build/$benchmark-$variant" -DUNIVERSE_SRC="$build/src-$variant" \
        -DGPU_ARCH="${GPU_ARCH:-}" -DCMAKE_BUILD_TYPE=Release "${cmake_args[@]}" &&
        cmake --build "$build/$benchmark-$variant" -j3
    ) > "$build/$benchmark-$variant.log" 2>&1 &
    pids+=($!)
  done
done
for pid in "${pids[@]}"; do
  wait "$pid" || { echo "A build failed, see $build/*.log" >&2; exit 1; }
done

# The two versions take turns, so that a drift of the machine affects both
for round in $(seq "$rounds"); do
  for variant in baseline candidate; do
    echo "== round $round, $variant (${sha[$variant]})" >&2
    taskset -c "$core" "$build/cpu-$variant/distortion_corrector_benchmark" \
      --label "${sha[$variant]}" --runs 60 --out "$results/cpu-$variant-$round.json" 2> /dev/null
    [ -z "${GPU_ARCH:-}" ] || taskset -c "$core" \
      "$build/cuda-$variant/cuda_undistortion_benchmark" \
      --label "${sha[$variant]}" --runs 300 --out "$results/cuda-$variant-$round.json" 2> /dev/null
  done
done

{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "machine: ${MACHINE:-$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs)}"
  echo "pinned core: $core"
  echo "rounds: $rounds"
  echo "compiler: $(c++ --version | head -1)"
  [ -z "${GPU_ARCH:-}" ] || echo "CUDA compiler: $(nvcc --version | grep release)"
  echo "kernel: $(uname -r)"
} > "$results/environment.txt"

python3 "$here/report.py" "$results" > "$results/results.md"
echo "Wrote $results/results.md" >&2
