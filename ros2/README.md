# ROS2 node of glim-rust

Everything that knows ROS is in this directory. The core (`crates/`) builds and tests without it. The only connection is
the C interface: the library that cargo makes of `crates/ffi`, and its header `crates/ffi/include/glim.h`.

## Build
Needs ROS2, cargo ([rustup.rs](https://rustup.rs)) and a network for the first build. Clone or link the whole glim-rust into
`src/` of a colcon workspace.
```bash
colcon build --packages-select glim_rust_ros
```
| option after `--cmake-args` | |
|---|---|
| `-DGLIM_RUST_DIR=<glim-rust>` | if this package is somewhere else than in `glim-rust/ros2` |
| `-DBUILD_WITH_CUDA=ON` | modules of the GPU preset. The first build takes about 10 minutes longer |
| `-DFETCHCONTENT_SOURCE_DIR_CORROSION=<directory>` | source of [Corrosion](https://github.com/corrosion-rs/corrosion) 0.6.1, if there is no network |

If colcon does not find the package because an extension for cargo takes the `Cargo.toml` at the top for it (not tested),
add `--base-paths src/glim-rust/ros2`.

## Run
```bash
ros2 launch glim_rust_ros glim_rosnode.launch.py config_path:=<config directory> dump_path:=<map directory>
ros2 launch glim_rust_ros glim_rosnode.launch.py config_path:=<config directory> rviz:=true
ros2 run glim_rust_ros glim_rosnode --ros-args -p config_path:=<config directory> -p dump_path:=<map directory>
```
The configuration files are those of GLIM. Topics, QoS and frames are in `config_ros.json`. Ctrl-C ends the node and saves
the map, which can take a while. After an error it saves the map made so far and returns 1.

| published | |
|---|---|
| `/glim_ros/odom` | pose of the IMU in the odometry frame, for every scan, and its velocity in the IMU frame |
| `/glim_ros/pose` | the same in the map frame |
| `/glim_ros/points` | points of the latest scan without the motion of the sensor, in the IMU frame. Only if somebody listens |
| `/glim_ros/map` | all points, at most every 10 seconds and only if somebody listens |
| TF | map → odom → base (or IMU), and IMU → LiDAR |

## Distributions
Tested with Humble only. What differs between distributions is in `src/ros_compatibility.hpp`, and
`ament_target_dependencies` in `CMakeLists.txt`, which newer ones replace with `target_link_libraries`.
