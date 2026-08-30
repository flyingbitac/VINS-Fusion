#!/usr/bin/env bash
set -euo pipefail

image="${VINS_RKGPU_IMAGE:-vins-rkgpu:rk3588}"
output_dir="${VINS_OUTPUT_DIR:-$HOME/.ros/outputs}"
mkdir -p "$output_dir"

exec docker run --rm -it \
    --name vins-rkgpu \
    --hostname "$(hostname)" \
    --network host \
    --privileged \
    -v /dev:/dev \
    -v "$output_dir:/root/.ros/outputs" \
    --entrypoint bash \
    "$image" "$@"
