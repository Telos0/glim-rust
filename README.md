# glim-rust

A port of [GLIM](https://github.com/koide3/glim) to Rust: 3D LiDAR-inertial SLAM, from the driver messages to a globally consistent map. The port includes the libraries that GLIM is built on (gtsam_points, the parts of GTSAM that it needs, CCOLAMD) and the GPU kernels.

![Map made by glim-rust](docs/assets/map.jpg)

*A map made with the GPU preset from 115 s of an Ouster OS1-128: 3.7 million points, colored by height. White: the trajectory, 135 m. Recording: [K. Koide](https://doi.org/10.5281/zenodo.7233945), CC BY 4.0.*

- **Reads GLIM's configuration files** and takes the same topics.
- **No CUDA toolkit, GTSAM, Boost or Eigen.** The core builds with `cargo`. ROS 2 is only needed for the ROS node.
- **CPU and GPU presets.** The GPU version needs an NVIDIA GPU.
- Checked step by step against the C++ version on recorded data, see [Tests](#tests).

This is an independent project and not affiliated with the authors of GLIM. Please report problems with it here, not there.

> **Status.** Early. Whole runs have been compared with the C++ version on five recordings from three kinds of LiDAR (Ouster OS0-128, OS1-128, Livox MID-360; up to 1.1 km) on an x86 PC with a GeForce MX150. The code has not run on a Jetson yet. The CPU part passes its tests for aarch64 in an emulator.

**Contents:** [From GLIM to glim-rust](#from-glim-to-glim-rust) · [Structure](#structure) · [Build](#build) · [Run](#run) · [Topics](#topics) · [Configuration](#configuration) · [Tests](#tests) · [Differences from GLIM](#differences-from-glim) · [License](#license)

## From GLIM to glim-rust

GLIM links against several C++ libraries. Here each of them has become one or more crates of this workspace, or is replaced by a crate from crates.io.

```mermaid
flowchart LR
    subgraph CPP["C++"]
      R2["glim_ros2"]
      G["glim"]
      GP["gtsam_points"]
      GT["GTSAM"]
      CC["CCOLAMD"]
    end
    subgraph RS["glim-rust"]
      ros["ros2/glim_rust_ros, glim-ffi<br/>glim-cli, glim-bag"]
      app["glim-pipeline, glim-config, glim-preprocess<br/>glim-odometry, glim-mapping<br/>glim-gpu-odometry, glim-gpu-mapping"]
      pts["glim-points<br/>glim-gpu"]
      gr["glim-lie, glim-imu<br/>glim-graph, glim-smoother"]
      cco["glim-ccolamd"]
    end
    R2 --> ros
    G --> app
    GP --> pts
    GP -- "iSAM2 extensions, LM" --> gr
    GT --> gr
    CC --> cco
```

**Ported**

| C++ | What it does | Crate |
|---|---|---|
| GTSAM `geometry` | SO(3), SE(3) and their Jacobians | `glim-lie` |
| GTSAM `navigation`, GLIM `common` | IMU preintegration, prediction, deskewing | `glim-imu` |
| GTSAM `linear`, `nonlinear` | Factor graph, noise models, elimination, Levenberg-Marquardt | `glim-graph` |
| GTSAM iSAM2, fixed-lag smoother, their gtsam_points extensions | Incremental smoothing | `glim-smoother` |
| SuiteSparse CCOLAMD | Elimination order | `glim-ccolamd` |
| gtsam_points, CPU | KD-tree, iVox, voxel maps, GICP and VGICP, sampling | `glim-points` |
| gtsam_points, CUDA | GPU voxel maps, VGICP kernels, batching of factors | `glim-gpu` |
| GLIM `preprocess` | Time stamps, filters, downsampling | `glim-preprocess` |
| GLIM `odometry` | Initialization, CPU and CT odometry; GPU odometry | `glim-odometry`; `glim-gpu-odometry` |
| GLIM `mapping` | Submaps, global mapping, saving; the same on the GPU | `glim-mapping`; `glim-gpu-mapping` |
| GLIM `util` | Configuration files | `glim-config` |
| GLIM `Async...` classes | Threads and queues | `glim-pipeline` |
| glim_ros2 `glim_rosbag` | Map from a bag, without ROS | `glim-cli`, `glim-bag` |
| glim_ros2 `glim_rosnode` | ROS 2 node | `glim-ffi`, `ros2/glim_rust_ros` |

**Replaced**

| C++ | Here |
|---|---|
| Eigen | `nalgebra` |
| OpenMP, TBB | `rayon` |
| CUDA, Thrust, CUB, `nvcc` | [`cubecl`](https://github.com/tracel-ai/cubecl): kernels in Rust, compiled with LLVM |
| nlohmann/json | `serde_json` and a small filter for comments |
| rosbag2 | `rusqlite`, `mcap` |
| iridescence | [Rerun](https://rerun.io), optional |
| Boost | the standard library |

**Left out:** the manual loop editor, `glim_ext` and other extension modules (`.so`), camera input, the Dogleg optimizer, and the factors of gtsam_points that GLIM does not use.

## Structure

The core and the ROS 2 package are strictly separate. Nothing in `crates/` knows ROS, and the package in `ros2/` uses only the C interface of the core. So it can also be kept in a repository of its own or be adapted to another distribution.

```
glim-rust/
├── crates/                                    the core, without ROS
│   ├── lie, imu, ccolamd, graph, smoother     optimization
│   ├── points, gpu                            scan matching on the CPU and the GPU
│   ├── preprocess, odometry, gpu_odometry     front end
│   ├── mapping, gpu_mapping                   back end
│   ├── config, pipeline                       everything together
│   ├── ffi                                    C interface for the ROS node
│   ├── cli, bag                               without ROS
│   └── golden                                 for tests only
├── ros2/
│   └── glim_rust_ros/                         ROS 2 package: a C++ node
├── scripts/
│   └── run_mapping.sh                         recording in, map out
├── data/                                      yours, ignored by git
│   ├── bags/                                  recordings
│   ├── config/                                your configuration, the files of GLIM
│   └── maps/                                  the maps
└── golden/                                    reference data from the C++ GLIM, and the programs that make it
```

What happens to a scan:

```mermaid
flowchart LR
    S["IMU, points"] --> P["preprocessing<br/><i>caller's thread</i>"]
    P --> O["odometry<br/><i>thread 1</i>"]
    O -- "frames that left the time window" --> SM["submapping<br/><i>thread 2</i>"]
    SM -- "submaps" --> GM["global mapping<br/><i>thread 3</i>"]
    GM --> M["map"]
```

The three modules are selected by the `so_name` in the configuration files, as in GLIM. Here the name selects a Rust type instead of a shared library.

### ROS 2

```mermaid
flowchart TB
    D["LiDAR and IMU driver"] -- topics --> N
    subgraph process["one process"]
      N["glim_rosnode<br/>C++, rclcpp"] <-- "function calls, C ABI" --> F["glim-ffi<br/>static library"] --> C["glim-pipeline"]
    end
    N -- "TF, odometry, map" --> R["RViz, Nav2, ..."]
```

The node contains no SLAM code. It passes messages on by pointer and publishes the results. `colcon` sees an ordinary `ament_cmake` package that calls `cargo`, so neither `ros2_rust` nor a colcon plugin is needed.

## Build

### Requirements

| | |
|---|---|
| Rust | Edition 2024. Developed with 1.101 |
| C compiler | for the bundled SQLite |
| GPU preset | NVIDIA GPU and driver. The CUDA toolkit is not needed. The first build downloads LLVM and takes about 10 minutes |
| ROS node | ROS 2 Humble |

### Without ROS

```bash
git clone https://github.com/Telos0/glim-rust && cd glim-rust
cargo build --release -p glim-cli                    # CPU
cargo build --release -p glim-cli --features gpu     # CPU and GPU
```

The GPU crates are not part of a plain `cargo build`. `.cargo/config.toml` sets `CUDARC_CUDA_VERSION` to 12.2, the version of JetPack 6. Change it if your driver is older.

### With ROS 2

```bash
cd ~/ros2_ws/src && git clone https://github.com/Telos0/glim-rust
cd ~/ros2_ws && source /opt/ros/humble/setup.bash
colcon build --packages-select glim_rust_ros                                     # CPU
colcon build --packages-select glim_rust_ros --cmake-args -DBUILD_WITH_CUDA=ON   # CPU and GPU
```

The package may also live outside of this repository, see [ros2/README.md](ros2/README.md). Tested with Humble only.

### Jetson

The target is JetPack 6 (Ubuntu 22.04). Build on the Jetson itself: the GPU crates do not cross-compile. **Not tested on a real board yet.**

## Run

### Map from a bag

With the bags in `data/bags` and your configuration in `data/config`, this makes a map of the newest bag:

```bash
scripts/run_mapping.sh                              # the newest bag in data/bags
scripts/run_mapping.sh my_bag                       # data/bags/my_bag, or any path
scripts/run_mapping.sh my_bag --duration 60 --view  # with options of glim-cli
```

The map goes to `data/maps/<name of the bag>`, with all points in `points.ply`. An existing map is not overwritten. `--config` and `--map` select other directories, and `data` may be a link to another disk. The script needs no ROS, does not have to play the bag at its original speed, and builds `glim-cli` itself, with the GPU if the configuration uses it.

It runs these programs, which also work alone:

```bash
target/release/glim-cli <bag> <config directory> <map directory>
```

`<bag>` is a `.db3` or `.mcap` file or the directory of a ROS 2 bag. The map directory must be new or empty. `--duration <seconds>` stops earlier. The map has the layout of GLIM's dumps (`traj_lidar.txt`, one directory per submap), but not `graph.bin` and `values.bin`, so GLIM's offline viewer can not open it. If the processing fails, for example because the GPU runs out of memory, `glim-cli` ends with an error and writes no map.

```bash
target/release/glim-cli export <map directory> points.ply
```

writes all points of a map to one file, for CloudCompare, Open3D and others. It also reads maps of the C++ GLIM.

#### Watch it with Rerun

```bash
pip install rerun-sdk==0.47.0                                 # the viewer, `rerun` has to be in the PATH
cargo build --release -p glim-cli --features gpu,viewer       # or only viewer, without a GPU
target/release/glim-cli <bag> <config directory> <map directory> --view             # opens a window and draws the map while it is made
target/release/glim-cli <bag> <config directory> <map directory> --record map.rrd   # writes a file instead, for a robot without a screen
rerun map.rrd
```

Drag the time line at the bottom to see how the map was made. The timeline `sensor_time` is the time of the bag. A recording takes about 200 MB for 115 s.

![Map and trajectory in Rerun](docs/assets/rerun.png)

### Live

```bash
ros2 launch glim_rust_ros glim_rosnode.launch.py \
  config_path:=/path/to/config dump_path:=/path/to/map rviz:=true
```

![The node with rviz:=true](docs/assets/ros2_rviz.png)

Ctrl-C ends the node, which then finishes the map and writes it to `dump_path`. If the processing fails, the map made so far is saved.

## Topics

### Input

Set the names in `config_ros.json`:

```jsonc
"imu_topic": "/os_cloud_node/imu",
"points_topic": "/os_cloud_node/points",
"imu_qos": { "profile": "sensor_data", "depth": 1000 },
"points_qos": { "profile": "sensor_data" }
```

| Topic | Type | Needs |
|---|---|---|
| `imu_topic` | `sensor_msgs/Imu` | Angular velocity and linear acceleration. The orientation is not used |
| `points_topic` | `sensor_msgs/PointCloud2` | `x`, `y`, `z` as `float32` or `float64`; a time per point in `t`, `time`, `time_stamp` or `timestamp` |

**If it does not work, check these first:**

1. **`T_lidar_imu`** in `config_sensors.json`. It takes a point from the IMU frame to the LiDAR frame, as `[x, y, z, qx, qy, qz, qw]`. The inverse is the most common mistake.
2. **Clocks.** IMU and LiDAR have to share one clock. Correct it in the driver if you can (PTP or hardware synchronization). A constant offset goes into `imu_time_offset` or `points_time_offset`, in seconds, which are added to the stamps. A few milliseconds matter: with the 100 Hz IMU of the test recording, `imu_time_offset: 0.0025` reduced the error of the predicted orientation of the next scan from 1.7 to 0.55 mrad. GLIM's integration uses each sample half a step late, so expect a positive value (half the time between samples) even if the clocks agree.
3. **Unit of the acceleration.** With `acc_scale: 0.0` the first sample decides between g and m/s², so start while the sensor is not accelerating hard. Livox sensors send g: `9.80665`.
4. **Unit of the angular velocity.** rad/s is expected. Hesai sensors send degrees: `ang_scale: 0.017453`.
5. **Times per point.** Without them the motion during a scan can not be removed. The first scan decides whether they are absolute or relative and which unit they have. If the guess is wrong, set `autoconf_perpoint_times: false`, `perpoint_relative_time` and `perpoint_time_scale`.
6. **QoS.** A `reliable` subscription gets nothing from a `best_effort` driver. `sensor_data` works with both, but it is best effort: the middleware may lose messages without an error, also IMU samples. The node warns about gaps in the IMU data and counts them (see below). If the driver publishes reliably, add `"reliability": "reliable"` to `imu_qos` and `points_qos`.
7. **Order.** Messages older than the last one are dropped.
8. **Load.** If the odometry falls behind, the node drops whole scans, but never IMU samples.

The warning about the IMU looks like this:

```
no IMU samples for 60 ms before stamp=..., normally there is one every 10.0 ms (gaps so far: 1). ...
```

It appears if the time between two stamps is more than 2.5 times the usual one and more than 20 ms, at most once per second. The total is printed when the node ends. A single lost sample is not reported. In a test, losing 5 samples in a row (50 ms) moved the odometry by up to 4 cm for a moment.

### Output

The node is called `glim_ros` like the original, so `~` is `/glim_ros`.

| Topic | Type | |
|---|---|---|
| `~/odom` | `nav_msgs/Odometry` | Pose and velocity of the IMU for every scan. Smooth, but drifts. The velocity is in the child frame, as the message type demands and nav2 expects (GLIM: in the odometry frame). The angular velocity is that of the gyroscope at this time without the estimated bias (GLIM: zero). The covariances are not filled in |
| `~/pose` | `geometry_msgs/PoseStamped` | The pose in the map frame, may jump after a loop |
| `~/points` | `sensor_msgs/PointCloud2` | The latest scan without the motion of the sensor, in the IMU frame |
| `~/map` | `sensor_msgs/PointCloud2` | All submaps, at most every 10 seconds |

The point clouds are only made if somebody subscribes. Not published are GLIM's other topics (`~/lidar_odom`, `~/aligned_points`, `~/imu_bias`, ...) and covariances.

TF: `map → odom → base_frame` and `imu → lidar`. If your robot description already contains the transform between IMU and LiDAR, set `publish_imu2lidar: false`. A frame must not have two parents. Frame names come from the messages unless `config_ros.json` sets them. If `base_frame_id` is not the IMU, TF has to provide the transform between the two.

## Configuration

The files are [those of GLIM](https://koide3.github.io/glim/). `config.json` selects a file for each module:

| | CPU preset | GPU preset |
|---|---|---|
| `config_odometry` | `config_odometry_cpu.json` | `config_odometry_gpu.json` |
| `config_sub_mapping` | `config_sub_mapping_passthrough.json` | `config_sub_mapping_gpu.json` |
| `config_global_mapping` | `config_global_mapping_pose_graph.json` | `config_global_mapping_gpu.json` |
| Loop closure | finds loops, then adds relative poses | matches all submaps that overlap |

`config_sub_mapping_cpu.json`, `config_global_mapping_cpu.json` and `config_odometry_ct.json` (LiDAR only) are GLIM's other variants.

The CT odometry does not use an IMU. Combine it with the submapping and global mapping of the CPU preset, or set `enable_imu: false` in the others.

With the CPU preset and its default noise values, a loop hardly corrects the drift: `odom_factor_stddev` is 1 mm. In a test, 1.28 m became 1.03 m. Increase it if your odometry drifts.

A wrong file name or a value of the wrong length is an error. GLIM silently uses a default value.

### Configuration files of GLIM 1.2.2 and older

glim-rust follows a version of GLIM after the tag 1.2.2. **Some settings have the same name as before, but another meaning or default.** Mostly there is no error message, so check them when you bring your own files:

| Setting | GLIM 1.0.4 to 1.2.2 | Here | What to do |
|---|---|---|---|
| `imu_bias_noise` | How much the bias may change per scan | Per square root of a second | Multiply it by √(LiDAR rate in Hz) and write the result to `imu_bias_noise_acc` and `imu_bias_noise_gyro`. For example 1e-3 at 10 Hz: 1e-3 × √10 = 3.16e-3 |
| `imu_bias_noise`, if missing | 1e-3 | 1e-4 for the accelerometer, 1e-5 for the gyroscope | Always write the values |
| `initialization_mode`, if missing | `LOOSE` | `ROBUST` | Use `ROBUST` or `NAIVE`. `LOOSE` is not ported and gives an error |

With the old number of `imu_bias_noise`, the odometry holds the bias 10 times tighter at 10 Hz. On a recording of 1.1 km, the trajectories with the old and with the converted number were about 2.5 m RMSE apart.

## Tests

```bash
cargo test                          # needs nothing else
cargo test -p glim-gpu              # needs an NVIDIA GPU and the generated data
cargo test-orin                     # aarch64 in qemu
```

Most tests compare with intermediate results of the C++ GLIM, from single Jacobians to whole maps. The results for synthetic input are in `golden/data`. The others were computed from KITTI and a recording by the authors of GLIM. They are not in this repository because of their size (430 MB) and the license of KITTI (CC BY-NC-SA). [golden/README.md](golden/README.md) says how to generate them, with a Docker image of the C++ version.

GLIM picks points at random. For the comparison, the feature `recordings` picks the same ones as C++ does, with code derived from GCC's standard library. It is under the GPL and not in this repository, so the tests behind this feature do not compile here. Everything else uses `crates/points/src/random.rs`.

What was compared with C++:

| | Result |
|---|---|
| CPU preset, whole recording (135 m), C++ with one thread and the same random points | same submaps, trajectory equal to 1 µm |
| The same with glim-rust's own random points | 6.4 mm RMSE from the row above. Other random seeds: 6 to 13 mm |
| GPU odometry alone, same input | at most 0.3 mm apart. Two C++ runs: 0.3 mm |
| GPU preset, whole recording, same random points | 1142 frames, 75 submaps and 2771 matching factors in both. After alignment 4 to 10 mm RMSE from two C++ runs, which are 10 mm from each other |
| The same with glim-rust's own random points | 1142 frames, 74 submaps, 2700 factors. After alignment 4 and 8 mm RMSE from the two C++ runs |

![The same recording with GLIM and with glim-rust](docs/assets/map_comparison.jpg)

Other recordings, from the [Newer College Dataset](https://ori-drs.github.io/newer-college-dataset/multi-cam/) ([Zhang et al., 2021](https://arxiv.org/abs/2112.08854)), with GLIM's default configuration. Error against the ground truth after alignment, RMSE in cm, glim-rust / C++:

| | GPU preset | GPU preset with `DISPLACEMENT` | CPU preset |
|---|---|---|---|
| `quad_easy`, 247 m | 6.8 / out of GPU memory (2 GB) | 9.1 / 9.2 | 7.2 / 7.2 |
| `quad_medium`, 260 m | 5.6 / 5.5 | 7.7 / 7.8 | 6.5 / 6.7 |
| `stairs`, 57 m | 184 / 182 | 194 / 186 | 305 / 341 |

On the narrow stairs the default configuration fails in both versions, because it leaves too few points. With a grid of 0.2 m instead of 1 m for the downsampling and voxels of about half the size, the GPU preset has an error of 12.4 / 12.7 cm. This is a good start for small indoor spaces.

A drive of 1.1 km with a Livox MID-360 has no ground truth. With the GPU preset, glim-rust is 15 and 25 cm RMSE from two C++ runs, which are 22 cm from each other. With `DISPLACEMENT` the trajectories differ by up to 2.3 m, those of two C++ runs by up to 2.1 m: it depends on whether the end of the drive is connected to the start.

GLIM's result depends on the scheduling of its threads, so two runs of C++ differ as well. glim-rust gives the same map every time, also on the GPU, where the points of a voxel are summed as integers. The live node is the exception, because it drops scans when it falls behind.

Memory grows by about 3 MB per submap with the GPU preset, which is roughly 8 GB for an hour at 10 Hz (extrapolated from two minutes).

## Differences from GLIM

The aim is to give the same numbers as GLIM. These are the exceptions.

### Fixed here

| GLIM | glim-rust |
|---|---|
| A scan without points stops the CPU odometry with `abort()` | Uses the IMU prediction for this scan |
| After 5 s without IMU data and scans, a null pointer is read ¹ | Goes on without the IMU |
| iSAM2 marginalization can throw for a valid request, and the odometry falls back to a restart | Marginalizes |
| Poses of old keyframes are `f32` on the GPU. 5.8 km from the origin, the Hessian is off by up to 0.6 % | `f64` |
| GPU voxel maps drop up to 0.1 % of the points | Keep all |
| The `ENTROPY` keyframe strategy loses the surface check ¹ | Keeps it |
| Loop search divides by zero if all recent submaps are in one place ¹ | Skips ahead |
| A keyframe without points ends the submap optimization with `abort()` ¹ | Adds no factors for it |
| Recovery of the global optimization can go on forever ¹ | Error after 100 attempts |
| The node publishes the velocity in `~/odom` in the odometry frame | In the child frame (IMU) |
| Warns about IMU data only if there is none for 0.1 s | Compares with the usual rate, and counts the gaps |
| Loop candidates that are left in the queue at the end are never checked (CPU preset) | Checks them before the map is saved. `"loop_candidate_eval_at_end": false` in `config_global_mapping_pose_graph.json` switches this off |
| With a running IMU, the global optimization never runs while the robot stands still | Runs every 5 s without a new submap, until nothing moves any more (ROS2 node) |
| Which points are picked at random depends on the number of threads and the C++ standard library | Always the same ones |

### Options that GLIM does not have

| In `config_odometry_gpu.json` | Default | |
|---|---|---|
| `keyframe_protect_newest` | `false` | Only for `"keyframe_update_strategy": "DISPLACEMENT"`. If there are too many keyframes, GLIM never removes the two oldest ones as long as they are visible. `true` protects the two newest ones instead, as in the paper of this strategy (DSO). On a recording that stays within 34 m of the start, the trajectories differ by 1.7 mm RMSE |

### Known, and kept for now

These are as in GLIM. Changing them would change the results, so they are kept to stay comparable with C++.

| Behavior | Matters if |
|---|---|
| Each IMU sample is applied one step late. At 1 rad/s of roll or pitch and 200 Hz this is about 0.05 m/s² | the sensor shakes, as on a legged robot |
| The last frame of a run is missing in the map | |
| Velocities at the ends of a submap are rotated with the optimized instead of the odometry pose | the drift is large |
| Recovery can hold the wrong variable | a submap has almost no points |
| `ROBUST` initialization hardly estimates the accelerometer bias | the bias is large |
| `BetweenFactor` uses an approximate Jacobian (as GTSAM does by default) | measurements contradict each other strongly |
| `DISPLACEMENT` protects the two oldest keyframes instead of the two newest | this strategy is selected. `keyframe_protect_newest` changes it |

¹ Found by reading the code, not reproduced in C++.

## License

MIT, like GLIM, see [LICENSE](LICENSE). Commercial use and changes are allowed.

This is a derived work. The licenses of the originals still apply to the parts that come from them. Keep [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) if you distribute the source or a binary.

| | License | Copyright |
|---|---|---|
| [GLIM](https://github.com/koide3/glim), [glim_ros2](https://github.com/koide3/glim_ros2), [gtsam_points](https://github.com/koide3/gtsam_points) | MIT | Kenji Koide |
| [GTSAM](https://github.com/borglab/gtsam) | BSD-3-Clause | Georgia Tech Research Corporation |
| [CCOLAMD](https://github.com/DrTimothyAldenDavis/SuiteSparse) | BSD-3-Clause | Timothy A. Davis, Sivasankaran Rajamanickam, Stefan Larimore |
| nanoflann (through the KD-tree of gtsam_points) | BSD-2-Clause | see `crates/points/src/kdtree.rs` |
| Eigen (one file, `crates/points/src/symmetric_eigen.rs`) | MPL-2.0 | Gael Guennebaud, Jitse Niesen |

The pictures in this README show maps computed from the recording `os1_128_01` of this dataset. It is under the [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) license, and so are the pictures.

> Koide, K. (2022). LiDAR-IMU Mapping Test Dataset (OS1-128) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.7233945

If you use this in research, please cite the paper of GLIM:

> Koide et al., "GLIM: 3D Range-Inertial Localization and Mapping with GPU-Accelerated Scan Matching Factors", Robotics and Autonomous Systems, 2024. [DOI](https://doi.org/10.1016/j.robot.2024.104750)
