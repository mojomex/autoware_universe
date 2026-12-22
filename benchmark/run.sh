#!/bin/bash
# Builds the benchmark against two versions of the distortion corrector and runs both.
#
# Usage: ./run.sh <autoware_universe checkout> <baseline ref> <candidate ref> [core to pin to]
#
# Needs a sourced ROS 2 environment that provides sensor_msgs, geometry_msgs, tf2, tl_expected,
# autoware_point_types, autoware_utils and autoware_utils_math (any Autoware workspace does), and
# Sophus for the baseline. The two refs are exported from the checkout with `git archive`, so the
# checkout itself is left alone. Results are written to results/.
set -euo pipefail

repo=${1:?path to a checkout of autoware_universe}
baseline_ref=${2:?baseline ref, e.g. the merge base with main}
candidate_ref=${3:?candidate ref, e.g. the head of the pull request}
core=${4:-2}
runs=${RUNS:-60}

here=$(cd "$(dirname "$0")" && pwd)
build="$here/build"
results="$here/results"
mkdir -p "$build" "$results"

for variant in baseline candidate; do
  ref_name="${variant}_ref"
  sha=$(git -C "$repo" rev-parse "${!ref_name}^{commit}")
  src="$build/src-$variant"
  rm -rf "$src" && mkdir -p "$src"
  git -C "$repo" archive "$sha" sensing/autoware_pointcloud_preprocessor | tar -x -C "$src"

  cmake -S "$here" -B "$build/$variant" -DUNIVERSE_SRC="$src" -DCMAKE_BUILD_TYPE=Release > /dev/null
  cmake --build "$build/$variant" -j"$(nproc)" > /dev/null

  echo "== $variant ($sha)" >&2
  taskset -c "$core" "$build/$variant/distortion_corrector_benchmark" \
    --label "$sha" --runs "$runs" --out "$results/$variant.json"
done

{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs)"
  echo "pinned core: $core"
  echo "compiler: $(c++ --version | head -1)"
  echo "kernel: $(uname -r)"
} > "$results/environment.txt"

python3 "$here/report.py" "$results" > "$results/results.md"
echo "Wrote $results/results.md" >&2
