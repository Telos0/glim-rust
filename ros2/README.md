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
ros2 launch glim_rust_ros glim_rosnode.launch.py config_path:=<config directory> map_path:=<map directory> rviz:=true    # finds the robot in a map
ros2 run glim_rust_ros glim_rosnode --ros-args -p config_path:=<config directory> -p dump_path:=<map directory>
```
The configuration files are those of GLIM. Topics, QoS and frames are in `config_ros.json`. Ctrl-C ends the node and saves
the map, which can take a while. After an error it saves the map made so far and returns 1. A localization saves nothing.

| parameter | default | |
|---|---|---|
| `config_path` | needed | directory with the `config.json` of GLIM |
| `dump_path` | `/tmp/dump` | where the map is saved |
| `map_path` | empty | a finished map. If it is given, the node finds the robot in it, and neither makes nor saves a map |
| `auto_global_localization` | `false` | with `map_path`: search the whole map at the start, until the robot is found or somebody clicks. Only for maps with one flat floor |
| `global_localization_retry_interval` | `10.0` | seconds from one attempt to the next |
| `global_localization_max_attempts` | `5` | |

| published | |
|---|---|
| `/glim_ros/odom` | pose of the IMU in the odometry frame, for every scan, and its velocity in the IMU frame |
| `/glim_ros/pose` | the same in the map frame |
| `/glim_ros/points` | points of the latest scan without the motion of the sensor, in the IMU frame. Only if somebody listens |
| `/glim_ros/map` | all points, at most every 10 seconds and only if somebody listens |
| TF | map → odom → base (or IMU), and IMU → LiDAR |

### Localization
With `map_path`, `/glim_ros/pose` and map → odom only come after the robot was found, `/glim_ros/map` is the finished map, once, and there is more:

| published | |
|---|---|
| `/glim_ros/loc_state` | `diagnostic_msgs/DiagnosticStatus`. `level` OK: tracking, WARN: dead reckoning, ERROR: lost, STALE: not located |
| `/glim_ros/loc_score` | `std_msgs/Float32`, how well the last submap fits to the map, 0 to 1 |
| `/glim_ros/reloc_result` | `std_msgs/Float32`, the answer to a click or an automatic attempt: the overlap, or -1 if it was refused |

| read | |
|---|---|
| `/initialpose` | a click, "2D Pose Estimate" in RViz: the pose of the base frame (or LiDAR) in the map |
| `/clicked_point` | "Publish Point" in RViz: a point on the floor. The next click then only searches this storey |
| `/glim_ros/relocalize_point` | `geometry_msgs/Point`, a click without a direction |
| `/glim_ros/load_map` | service `std_srvs/Trigger`. Says that the map is loaded, which happens at the start |

The state is a `DiagnosticStatus`, because this standard message has a level for programs and a text for people. A program that only
wants to know whether it may drive can check `level <= WARN`. If the node ends, `/glim_ros/pose` stops, and the last state stays with those who have it. So check the age of the
pose, too.

How to click, and what the states mean: [README](../README.md#localization-with-ros-2).

## Distributions
Tested with Humble only. What differs between distributions is in `src/ros_compatibility.hpp`, and
`ament_target_dependencies` in `CMakeLists.txt`, which newer ones replace with `target_link_libraries`.
