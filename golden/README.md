# golden

Intermediate results of the C++ GLIM. The Rust tests compute the same from the same input and compare.

| | Directories in `data/` | Size |
|---|---|---|
| In this repository: synthetic input, and GLIM's configuration files | `lie`, `imu`, `graph` (without `registration`), `smoother`, `config` | 13 MB |
| To be generated: too large, and partly under the license of KITTI | `frames`, `vgicp`, `gpu`, `graph/registration` (KITTI 07, CC BY-NC-SA); `bag`, `mapping`, `sub_mapping`, `global_mapping`, `odometry`, `gpu_odometry`, `ct`, `pipeline` (os1_128_01, CC BY 4.0); `frontend` (both) | 430 MB |

## Generating the rest

Needs Docker with the NVIDIA container toolkit, and an NVIDIA GPU.

```bash
# 1. The recording (426 MB), linked in GLIM's documentation
mkdir -p data/ros2
wget -O data/os1_128_01_downsampled.tar.gz "https://zenodo.org/record/7233945/files/os1_128_01_downsampled.tar.gz?download=1"
tar -xzf data/os1_128_01_downsampled.tar.gz -C data/ros2

# 2. The C++ GLIM at fixed versions. CUDA_ARCH: 61 for Pascal, 75 for Turing, 86 for Ampere, 89 for Ada
docker build -t glim-ref:master --build-arg CUDA_ARCH=61 golden

# 3. The data
golden/generate.sh          # or only some: golden/generate.sh dump_golden dump_mapping
golden/generate_bag.sh
```

KITTI needs no download, five frames come with gtsam_points. `check.py` computes the VGICP cases a third time, with numpy.

### What else the tests need

GLIM picks points at random, and which ones depends on the C++ standard library. To compare what comes after that, the feature `recordings` replaces `crates/points/src/random.rs` by the algorithms of GCC's library. That code is under the GPL and therefore not in this repository, so `--features recordings` does not compile here. `cargo test -p glim-gpu` compares without it.

## Accuracy

Threads and the GPU change the last digits of the C++ results, so generated files are not always identical. The tolerances of the tests allow for that.

## Format

All arrays are `.npy`, C order (matrices are row-major), `f64`, `f32` or `i64`. Poses are 4×4 matrices. The programs that write them are in `tool/`.

### `lie/`, `frames/`, `vgicp/` (`dump_golden`)

| Path | Content |
|---|---|
| `lie/xi` | Input tangent vectors [rotation, translation]: ordinary, very small angles, close to π |
| `lie/pose_*`, `lie/rot_*` | `Expmap`, `Logmap`, Jacobians, adjoint matrix, quaternions |
| `lie/compose`, `between`, `retract`, `local_coordinates` | A = Exp(xi[i]), B = Exp(xi[i+1]), after the last comes the first. `retract` is A.retract(xi[i+1]) |
| `lie/inverse`, `transform_from`, `transform_to` | Results and Jacobians for A and `lie/points` |
| `frames/<i>/points`, `knn_indices`, `knn_sq_dists` | Points, and the 10 nearest neighbors by `gtsam_points::KdTree` |
| `frames/<i>/covs`, `normals` | `glim::CloudCovarianceEstimation` (PLANE) |
| `frames/<i>/voxelmap_<resolution>/` | `GaussianVoxelMapCPU`, voxels in the order of insertion |
| `vgicp/` | 120 cases: 20 ordered pairs × 2 resolutions × 3 disturbances of the pose |
| `vgicp/t_target`, `t_source` | World poses at the linearization point |
| `vgicp/t_*_eval` | Poses at which only the error is computed again, with fixed correspondences |
| `vgicp/cpu`, `gpu`, `gpu_surface` | `H`, `b`, `error`, number of inliers. `gpu_surface` with surface validation |

`b` is Σ JᵀΩe. The `g` of a `HessianFactor` is `-b`. The error has no factor ½.

### `imu/` (`dump_imu`)

| Path | Content |
|---|---|
| `imu/steps/` | `retract` and `localCoordinates` of `NavState` with Jacobians; one step of `TangentPreintegration::UpdatePreintegrated` with A, B, C |
| `imu/seq<0-7>/imu`, `start_end` | Input [time, acceleration, angular velocity] and interval. The 10th sample repeats a time stamp |
| `imu/seq*/pim_*`, `bias_corrected*`, `predict_*` | `PreintegratedImuMeasurements`, integrated with `bias_hat`, corrected with `bias` |
| `imu/seq*/factor_*` | Error, Jacobians and whitened `[A b]` of `ImuFactor` |
| `imu/seq*/pred_*`, `found_*`, `cursor_*` | Poses of `glim::IMUIntegration` (with `bias`), results of `find_imu_data`, returned cursors |
| `imu/seq*/deskew*` | Input and output of `glim::CloudDeskewing`, both methods |

Noise (standard deviations): acceleration 0.05, gyroscope 0.02, integration 0.001. Gravity is 9.81 along -z.

### `graph/` (`dump_graph`)

| Path | Content |
|---|---|
| `graph/noise/` | Whitening, loss and `WhitenSystem` for each noise model |
| `graph/factors/` | `error()` and whitened `[A b]` of each factor. For the noise see `dump_factors` |
| `graph/factors/container_*`, `damping_*` | `LinearContainerFactor`, `LinearDampingFactor` |
| `graph/ordering/` | `Ordering::Colamd` and `ColamdConstrained` for 60 graphs |
| `graph/pose_graph/` | 40 poses and 40 velocities: linear system, elimination, log and result of LM, marginal covariances |
| `graph/registration/` | Log and result of LM for 5 KITTI frames connected by VGICP factors |

Columns of `*_log`: outer iteration, inner iteration, error, decrease of the error, λ, whether the linear system was solved. One row for each attempt with a λ.

### `smoother/` (`dump_smoother`)

| Path | Content |
|---|---|
| `smoother/isam2/` | A graph of 60 poses with loops, added one by one to `ISAM2Ext`. Settings: `glim` (threshold 0.1, every update), `thresh0` (threshold 0), `skip10` (threshold 0.1, every 10th update) |
| `smoother/fixed_lag/` | Pose, velocity and bias of 70 frames, 0.1 s apart, added to `IncrementalFixedLagSmootherExt` (2 s) |
| `smoother/fallback/` | The same, but frame 29 lacks constraints. Update 58 (from 0) throws and recovers |

Input:
- `isam2/new_key`: the pose added by each update, -1 for none. `edges`: [update, i, j, robust]. For the noise see `dump_isam2`.
- `fixed_lag`, `fallback`: `imu` is [acceleration, angular velocity] every 0.01 s, 10 for each frame. `pose_factors` is [frame, i, j]; with i = -1 it is a prior on j. Each frame updates twice, with the new factors and without any.

Recorded after each update as `<name>_*`. Items of different lengths are split by `*_offsets`:
- `keys`, `theta` (linearization point), `delta`, `estimate`, in the order of the keys. Pose 4×4, velocity 3, bias 6.
- `cliques`: in the order of the first frontal key, [number of frontals, number of parents, keys...].
- `stats`: `variablesRelinearized`, `variablesReeliminated`, `factorsRecalculated`, `cliques`. `fixed_lag` adds the numbers of factor slots and of factors. `fallback` has [whether it fell back, slots, factors].

`delta` is computed when it is read, so the order of reading affects it. Here it is read after every update.

### `frontend/` (`dump_frontend`)

Values that differ from GLIM's defaults are in `params`, `crop_box` and `t_imu_lidar` of each case. One thread, because the downsampling depends on the number of threads.

| Path | Content |
|---|---|
| `frontend/time/<scenario>/` | `glim::TimeKeeper`: 18 scenarios with 2104 scans |
| `frontend/preprocess/scans/<0-4>/` | Input scans: the first two of the bag; one with NaN, inf and points out of range; one with all points in one voxel; one with 5 points |
| `frontend/preprocess/<case>/<scan>/` | `glim::CloudPreprocessor`. `intensities` holds the original index of each point |
| `frontend/ivox/<0-3>/` | Voxels, points and neighbors of a `gtsam_points::iVox` after 25 KITTI scans. `settings`: [resolution, minimum distance, LRU, number of neighbor voxels] |
| `frontend/gicp/` | 60 cases of `IntegratedGICPFactor_<iVox>`. `eval_error` is the error at `eval_pose` with fixed correspondences |
| `frontend/naive/<case>/` | `NaiveInitialStateEstimation`. `num_samples`: IMU samples until the first state, -1 for never. `given`: state set with `set_init_state` |
| `frontend/robust/<0-2>/` | `RobustInitialStateEstimation` for scans 0-30 (window 3 s), 300-311 (1 s, tilted LiDAR), 600-605 (0.25 s) |

- `naive/*/imu`, `robust/*/imu`: [time, acceleration, angular velocity].
- `robust/*/points`, `times`: preprocessed scans one after the other, split by `num_points`. `num_imu`: IMU samples inserted before the scan, in total.
- `robust/*/t_odom_lidar`, `gyro_bias`: intermediate results. `unconstrained/`, `constrained/`: solution before and after fixing gravity to 9.81.

### `config/`

`input/` is the configuration of a run with the GPU preset, `dumped/` what GLIM saved with the map of that run.

### `bag/` (`generate_bag.sh`)

The recording as read by `rosbag2_py`. For point clouds only a checksum is stored.

| File | Content |
|---|---|
| `order` | For each message the time of reception in ns, and 1 for a point cloud |
| `imu_stamps`, `imu_values` | sec, nanosec / 3 accelerations, 3 angular velocities |
| `points` | sec, nanosec, height, width, point_step, row_step, number of bytes, checksum |
| `fields` | offset, datatype, count of the fields x, y, z, t |
| `mcap_none/`, `mcap_lz4/`, `mcap_zstd/` | The first 330 messages, written as `.mcap` by rosbag2 |

### `gpu/` (`dump_gpu`)

What the GPU results of `dump_golden` do not cover, with voxel maps that keep all points (`target_points_drop_rate = 0`). All 320 factors are computed at once by one `NonlinearFactorSetGPU`.

| Path | Content |
|---|---|
| `gpu/voxelmaps/<frame>_<resolution>/` | `GaussianVoxelMapGPU`, voxels in the order of the buckets |
| `gpu/target`, `source`, `resolution`, `surface`, `t_*` | 160 cases: near the origin and 5.8 km away × surface validation off and on × 2 resolutions × 20 ordered pairs |
| `gpu/binary/` | `H`, `b`, `error`, number of inliers and `eval_error` with both poses variable |
| `gpu/unary/` | The same with the target fixed at `t_target`. Only the blocks of the source (`h_ss`, `b_s`) |
| `gpu/union_overlap` | `overlap_gpu` for each resolution and source, with the first 1 to 4 of the other frames as targets |

### `mapping/` (`dump_mapping`)

The CPU preset. The tests compute the points of a frame from the bag, where they are missing.

| Path | Content |
|---|---|
| `mapping/frames/` | Odometry frames. `scan_ids`: index in the bag. `imu_rate`: [time, position, quaternion xyzw] |
| `mapping/submapping/{default,options}/` | `state`: [keyframes, voxels] for each frame. `created_at`: the frame that completed a submap, -1 for the end. `sums`: of points, normals and covariances |
| `mapping/few/` | 13 submaps with fewer points. Poses: origin, end L, end R |
| `mapping/global/<case>/` | `drift`: errors multiplied from the left to each submap. `found`: [step, target, source]. `evaluated`: [step, target, source, accepted]. `t_world_origin`: all submaps after each step, and after `optimize` |

### The other directories

| Path | Program | Content |
|---|---|---|
| `odometry/` | `dump_odometry` | CPU odometry |
| `gpu_odometry/` | `dump_gpu_odometry` | GPU odometry with the keyframe strategies `overlap`, `displacement`, `entropy`. `_a`, `_b`: two equal runs of the whole bag. `_complete`: voxel maps that keep all points. `_steps`: 150 scans with the state of every step |
| `ct/` | `dump_ct` | Continuous-time odometry |
| `sub_mapping/`, `global_mapping/` | `dump_sub_mapping`, `dump_global_mapping` | Submaps and global mapping with matching factors, CPU and GPU |
| `pipeline/` | `dump_pipeline` | The saved map of the CPU preset, for the whole bag and for its beginning |
