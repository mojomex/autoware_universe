#!/bin/bash
# Exports the two pointcloud preprocessor packages of a ref and prints its commit.
# Usage: ./export.sh <autoware_universe checkout> <ref> <target directory>
set -euo pipefail
sha=$(git -C "$1" rev-parse "$2^{commit}")
rm -rf "$3" && mkdir -p "$3"
git -C "$1" archive "$sha" sensing/autoware_pointcloud_preprocessor \
  sensing/autoware_cuda_pointcloud_preprocessor | tar -x -C "$3"
echo "$sha"
