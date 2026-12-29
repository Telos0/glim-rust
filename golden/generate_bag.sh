#!/bin/bash
# Regenerates golden/data/bag with the ROS2 of the reference image. usage: generate_bag.sh
# The .mcap plugin is not part of the image, so it is installed in the temporary container.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
docker run --rm \
  -v "$root/golden/tool:/tool:ro" \
  -v "$root/data/ros2/os1_128_01_downsampled:/bag:ro" \
  -v "$root/golden/data:/out" \
  glim-ref:master bash -c "
    set -e
    (apt-get update && apt-get install -y ros-humble-rosbag2-storage-mcap) > /dev/null
    rm -rf /out/bag  # ROS2 refuses to overwrite a bag
    source /opt/ros/humble/setup.bash
    python3 /tool/dump_bag.py /bag /out
    python3 /tool/convert_bag.py /bag /out
    chown -R $(id -u):$(id -g) /out/bag"
