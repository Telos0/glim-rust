#!/bin/bash
# Regenerates golden/data with the C++ reference image (see golden/Dockerfile).
# usage: generate.sh [dump_golden] [dump_imu] [dump_graph] [dump_smoother] [dump_frontend] [dump_odometry] [dump_ct] [dump_mapping] [dump_sub_mapping] [dump_global_mapping] [dump_pipeline] [dump_gpu] [dump_gpu_odometry]   (default: all)
set -euo pipefail
targets=${*:-dump_golden dump_imu dump_graph dump_smoother dump_frontend dump_odometry dump_ct dump_mapping dump_sub_mapping dump_global_mapping dump_pipeline dump_gpu dump_gpu_odometry}
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$root/golden/data"
docker run --rm --gpus all \
  -v "$root/golden/tool:/tool:ro" \
  -v "$root/data/ros2/os1_128_01_downsampled:/bag:ro" \
  -v "$root/golden/data:/out" \
  glim-ref:master bash -c "
    set -e
    set +u; source /root/ros2_ws/install/setup.bash
    cmake -S /tool -B /tmp/build > /tmp/cmake.log || { cat /tmp/cmake.log; exit 1; }
    for t in $targets; do
      cmake --build /tmp/build --target \$t
      /tmp/build/\$t /root/gtsam_points/data/kitti_07_dump /out
    done
    chown -R $(id -u):$(id -g) /out"
