// Derived from glim (sub_mapping.cpp), MIT License.
// Copyright (c) 2024 koide3

use std::mem;
use std::sync::Arc;

use glim_config::GlobalConfig;
use glim_graph::factors::{Between, Prior};
use glim_graph::{
    FactorGraph, Key, LevenbergMarquardt, NoiseModel, Values, Variable, optimize_like_gtsam,
};
use glim_imu::{
    ImuBias, ImuIntegrator, ImuNoise, ImuSample, Integration, NavState, deskew_with_imu_poses,
};
use glim_lie::{Pose3, so3};
use glim_odometry::{EstimationFrame, bias_key, pose_key, velocity_key};
use glim_points::{
    GicpCorrespondences, KdTree, Rng, estimate_covariances, merge_sampling, random_sampling,
};
use glim_smoother::ImuFactor;
use nalgebra::{Vector3, Vector6};
use rayon::prelude::*;

use crate::matching::isometry;
use crate::{CloudMatching, PointCloud, SubMap};

/// Parameters of [`SubMapping`]. GLIM: `SubMappingParams`.
#[derive(Debug, Clone, PartialEq)]
pub struct SubMappingParams {
    /// Smooth the trajectory during each scan, deskew the keyframes with it, and add IMU factors.
    pub enable_imu: bool,
    pub imu_noise: ImuNoise,
    /// If false, the poses of the odometry are final, and there is no graph.
    pub enable_optimization: bool,

    /// A submap is finished when it has this many.
    pub max_num_keyframes: Option<usize>,
    /// A frame without more points than this does not become a keyframe, unless it is the first.
    pub min_num_points: usize,
    pub keyframe_strategy: KeyframeStrategy,
    /// A frame also becomes a keyframe if the last one is older than this, s. Otherwise a robot that stands still never
    /// completes a submap. GLIM does not have it.
    pub max_keyframe_age: Option<f64>,

    /// Factors between consecutive frames (`create_between_factors`, `between_registration_type`).
    pub between_factors: Option<BetweenNoise>,

    /// Fraction of the points of a keyframe that is used (`keyframe_randomsampling_rate`).
    pub sampling_rate: f64,
    /// `keyframe_voxel_resolution`, `_levels` and `_scaling_factor`. There must be at least one.
    pub voxel_resolutions: Vec<f64>,
    /// Which points of a keyframe the voxelmaps are made of (`registration_error_factor_type`).
    pub voxelmap_source: VoxelmapSource,

    /// The submap has one point per voxel of this size,
    pub downsample_resolution: f64,
    /// and at most this many (`submap_target_num_points`).
    pub max_num_points: Option<usize>,
}

/// When a frame becomes a keyframe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KeyframeStrategy {
    /// If a smaller fraction of its points than this falls into the coarsest voxelmap of the last keyframe.
    Overlap(f64),
    /// If it is farther from the last keyframe than one of these, in metres and rad.
    Displacement { distance: f64, rotation: f64 },
}

/// How much a factor between consecutive frames trusts the odometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BetweenNoise {
    /// The same for all: 3 cm and 1.8 degrees (`NONE`).
    Fixed,
    /// As much as the two scans determine their relative pose (`GICP`).
    Gicp,
}

/// GLIM's CPU and GPU variants differ here, probably not on purpose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VoxelmapSource {
    /// All points as the odometry deskewed them, before the registration of the scan (`VGICP`).
    Odometry,
    /// The points after the second deskewing and the sampling, the same that the submap is made of
    /// (`VGICP_GPU`).
    Keyframe,
}

impl SubMappingParams {
    /// Reads `config_sub_mapping` and the IMU noise from `config_sensors`. Where they do not have a
    /// parameter, the default is that of the C++ code.
    pub fn open(config: &GlobalConfig) -> Result<Self, String> {
        const MODULE: &str = "sub_mapping";
        let sensors = config.load("config_sensors")?;
        let noise = |name, default| sensors.get("sensors", name).unwrap_or(default);
        let config = config.load("config_sub_mapping")?;
        let float = |name, default: f64| config.get(MODULE, name).unwrap_or(default);
        let count = |name, default: usize| config.get(MODULE, name).unwrap_or(default);
        let flag = |name| config.get(MODULE, name).unwrap_or(true);
        let text = |name, default: &str| {
            let value: Option<String> = config.get(MODULE, name);
            value.unwrap_or(default.into())
        };
        // Negative values switch a limit off.
        let limit = |name, default: i64| {
            let value = config.get(MODULE, name).unwrap_or(default);
            usize::try_from(value).ok()
        };

        let keyframe_strategy = match text("keyframe_update_strategy", "OVERLAP").as_str() {
            "OVERLAP" => KeyframeStrategy::Overlap(float("max_keyframe_overlap", 0.8)),
            "DISPLACEMENT" => KeyframeStrategy::Displacement {
                distance: float("keyframe_update_interval_trans", 1.0),
                rotation: float("keyframe_update_interval_rot", 3.15),
            },
            other => return Err(format!("keyframe_update_strategy {other} is not supported")),
        };
        let between_noise = match text("between_registration_type", "GICP").as_str() {
            "NONE" => BetweenNoise::Fixed,
            "GICP" => BetweenNoise::Gicp,
            other => {
                return Err(format!(
                    "between_registration_type {other} is not supported"
                ));
            }
        };
        let voxelmap_source = match text("registration_error_factor_type", "VGICP").as_str() {
            "VGICP" => VoxelmapSource::Odometry,
            "VGICP_GPU" => VoxelmapSource::Keyframe,
            other => {
                return Err(format!(
                    "registration_error_factor_type {other} is not supported"
                ));
            }
        };
        let resolution = float("keyframe_voxel_resolution", 0.5);
        let scaling = float("keyframe_voxelmap_scaling_factor", 2.0);
        let levels = 0..count("keyframe_voxelmap_levels", 3);

        Ok(Self {
            enable_imu: flag("enable_imu"),
            imu_noise: ImuNoise {
                accelerometer: noise("imu_acc_noise", 0.01),
                gyroscope: noise("imu_gyro_noise", 0.001),
                integration: noise("imu_int_noise", 0.001),
            },
            enable_optimization: flag("enable_optimization"),
            max_num_keyframes: limit("max_num_keyframes", 15),
            min_num_points: count("keyframe_update_min_points", 500),
            keyframe_strategy,
            max_keyframe_age: config.get(MODULE, "keyframe_update_interval_time"),
            between_factors: flag("create_between_factors").then_some(between_noise),
            sampling_rate: float("keyframe_randomsampling_rate", 0.1),
            voxel_resolutions: levels
                .map(|level| resolution * scaling.powi(level as i32))
                .collect(),
            voxelmap_source,
            downsample_resolution: float("submap_downsample_resolution", 0.25),
            max_num_points: limit("submap_target_num_points", -1),
        })
    }
}

/// Merges the frames of the odometry into submaps, and may correct their poses within the submap.
/// GLIM: `SubMapping`, the default.
///
/// For every frame:
/// 1. Wait for the next one. Now the poses at both ends of the scan are known, and the IMU tells how the
///    sensor moved in between.
/// 2. If the frame sees enough new space, it becomes a keyframe. Its points are deskewed again with this
///    trajectory, which is better than the prediction that the odometry had to use.
/// 3. Only keyframes contribute points. A submap is finished when it has enough of them.
///
/// With `enable_optimization` there is a graph per submap, solved once at the end:
///
/// ```text
/// x0 ── IMU ── x1 ── IMU ── x2 ── IMU ── x3 ...    all frames, with velocity and bias as in the odometry
/// └──────── VGICP ──────────┴── VGICP ───┘         all pairs of keyframes
/// ```
///
/// GLIM's configuration files switch this off, so the poses are those of the odometry.
pub struct SubMapping<M: CloudMatching> {
    params: SubMappingParams,
    matching: M,
    imu: ImuIntegrator,
    rng: Rng,
    num_submaps: usize,
    /// The last frame, until its successor arrives.
    waiting: Option<EstimationFrame>,

    // The unfinished submap:
    /// Without points.
    frames: Vec<EstimationFrame>,
    /// The points of the last one of `frames`.
    last_cloud: PointCloud,
    keyframes: Vec<Keyframe<M>>,
    /// Pose, velocity and bias of each of `frames`. The keys are the positions in the list.
    values: Values,
    /// Empty without `enable_optimization`.
    graph: FactorGraph,
}

pub struct Keyframe<M: CloudMatching> {
    /// Its position among the frames of the submap.
    pub index: usize,
    /// The points for the submap.
    pub cloud: PointCloud,
    /// The same for [`CloudMatching`]. `None` if there are no points or no voxelmaps.
    source: Option<Arc<M::Cloud>>,
    /// From fine to coarse. None if there are no points. Without `enable_optimization` there is only the
    /// coarsest one, and only if the overlap decides about the keyframes.
    pub voxelmaps: Vec<Arc<M::VoxelMap>>,
}

impl<M: CloudMatching> SubMapping<M> {
    pub fn new(params: SubMappingParams, matching: M) -> Self {
        Self {
            imu: ImuIntegrator::new(params.imu_noise),
            params,
            matching,
            rng: Rng::default(),
            num_submaps: 0,
            waiting: None,
            frames: Vec::new(),
            last_cloud: PointCloud::default(),
            keyframes: Vec::new(),
            values: Values::new(),
            graph: FactorGraph::new(),
        }
    }

    pub fn insert_imu(&mut self, sample: ImuSample) {
        if self.params.enable_imu {
            self.imu.insert(sample);
        }
    }

    /// Adds a frame that the odometry will not change any more. The IMU data has to reach until its stamp.
    ///
    /// This processes the frame before. Returns a submap if that one completes it.
    pub fn insert_frame(&mut self, next: &EstimationFrame) -> Option<SubMap> {
        let mut frame = self.waiting.replace(next.clone())?;
        if self.params.enable_imu {
            frame.imu_rate_trajectory = self.smooth_trajectory(&frame, next);
        }
        let cloud = PointCloud {
            points: frame.points.clone(),
            normals: frame.normals.clone(),
            covs: frame.covs.clone(),
        };

        let index = self.frames.len();
        self.values.insert(pose_key(index), frame.t_world_imu);
        if self.params.enable_optimization {
            self.add_pose_factor(&frame, &cloud);
        }
        if self.params.enable_imu {
            self.add_imu_factors(&frame);
        }
        if self.is_keyframe(&frame, &cloud) {
            let keyframe = self.create_keyframe(&frame, &cloud);
            if self.params.enable_optimization {
                self.add_registration_factors(&keyframe);
            }
            self.keyframes.push(keyframe);
        }
        self.frames.push(frame.without_points());
        self.last_cloud = cloud;

        let num_keyframes = self.keyframes.len();
        let max = self.params.max_num_keyframes;
        if max.is_none_or(|max| num_keyframes < max) {
            return None;
        }
        let submap = self.create_submap();
        self.discard_unfinished();
        Some(submap)
    }

    /// Makes a submap of the frames that are left (`submit_end_of_sequence`).
    ///
    /// As in C++, the very last frame is still waiting for its successor and gets lost.
    pub fn finish(&mut self) -> Option<SubMap> {
        let submap = self.submap_so_far();
        self.discard_unfinished();
        submap
    }

    /// Makes a submap of the frames so far, no matter how few, and keeps them: the next submap has them, too, unless
    /// [`Self::discard_unfinished`] is called. `None` if there are no frames.
    ///
    /// A localization needs this if the robot stands still and does not complete a submap. C++:
    /// `submit_end_of_sequence`.
    pub fn submap_so_far(&mut self) -> Option<SubMap> {
        (!self.frames.is_empty()).then(|| self.create_submap())
    }

    /// Forgets the frames of the unfinished submap. The last frame that was inserted still waits for its successor, and
    /// becomes the first one of the next submap.
    pub fn discard_unfinished(&mut self) {
        self.frames.clear();
        self.keyframes.clear();
        self.values = Values::new();
        self.graph = FactorGraph::new();
    }

    /// The frames of the unfinished submap, without points.
    pub fn frames(&self) -> &[EstimationFrame] {
        &self.frames
    }

    /// The keyframes of the unfinished submap.
    pub fn keyframes(&self) -> &[Keyframe<M>] {
        &self.keyframes
    }

    /// The optimization problem of the unfinished submap and its initial values.
    pub fn graph(&self) -> (&FactorGraph, &Values) {
        (&self.graph, &self.values)
    }

    /// `T_world_imu` for every IMU sample between two frames.
    ///
    /// Integrating the IMU from the first frame does not end exactly at the pose of the second one. A small
    /// pose graph holds both ends, and spreads the difference over the steps. Longer steps take more of it: the
    /// variance of a step is `(its part of the time + 0.01)²`.
    fn smooth_trajectory(
        &self,
        frame: &EstimationFrame,
        next: &EstimationFrame,
    ) -> Vec<(f64, Pose3)> {
        let state = NavState::new(&frame.t_world_imu, &frame.v_world_imu);
        let predicted = self
            .imu
            .predict_poses(frame.stamp, next.stamp, &state, &frame.imu_bias);
        let (times, poses) = (predicted.times, predicted.poses);

        let mut values = Values::new();
        for (key, pose) in (0..).zip(&poses) {
            values.insert(key, *pose);
        }
        let last = poses.len() as Key - 1;
        let mut graph = FactorGraph::new();
        let fixed = NoiseModel::isotropic_sigma(6, 1e-5);
        graph.add(Prior::new(0, frame.t_world_imu, fixed.clone()));
        graph.add(Prior::new(last, next.t_world_imu, fixed));
        for (key, (time, pose)) in (0..).zip(times.windows(2).zip(poses.windows(2))) {
            let dt = (time[1] - time[0]) / (next.stamp - frame.stamp);
            let motion = pose[0].between(&pose[1]);
            let noise = NoiseModel::isotropic_sigma(6, dt + 1e-2);
            graph.add(Between::new(key, key + 1, motion, noise));
        }

        let values = optimize_like_gtsam(&mut graph, values, 5, 1e-6);
        let smoothed = (0..).zip(times);
        smoothed
            .map(|(key, time)| (time, *values.pose3(key)))
            .collect()
    }

    /// Holds the first frame in place, and connects each of the others with the one before.
    fn add_pose_factor(&mut self, frame: &EstimationFrame, cloud: &PointCloud) {
        let index = self.frames.len();
        let pose = frame.t_world_imu;
        let Some(last) = self.frames.last() else {
            let noise = NoiseModel::isotropic_precision(6, 1e8);
            self.graph.add(Prior::new(pose_key(0), pose, noise));
            return;
        };
        let Some(noise) = self.params.between_factors else {
            return;
        };

        let motion = last.t_world_imu.between(&pose);
        let fixed = NoiseModel::isotropic_precision(6, 1e3);
        let last_cloud = &self.last_cloud;
        let noise = match noise {
            BetweenNoise::Gicp if last_cloud.points.len() >= 500 && cloud.points.len() >= 500 => {
                // The Hessian of the matching cost says how precisely the scans fix each direction.
                let motion = isometry(&motion);
                let correspondences = GicpCorrespondences::find_in_cloud(
                    &KdTree::new(&last_cloud.points),
                    &last_cloud.covs,
                    &cloud.points,
                    &cloud.covs,
                    1.0,
                    &motion,
                );
                let hessian = correspondences.linearize(&cloud.points, &motion).h_ss;
                // C++ goes on with a meaningless matrix if this is not positive definite.
                NoiseModel::gaussian_information(hessian.as_view()).unwrap_or(fixed)
            }
            _ => fixed,
        };
        let (last_key, key) = (pose_key(index - 1), pose_key(index));
        self.graph.add(Between::new(last_key, key, motion, noise));
    }

    /// Adds the velocity and the bias of a frame, and what the IMU says about the motion since the last one.
    ///
    /// The odometry has used the same IMU data already. The priors keep its results.
    fn add_imu_factors(&mut self, frame: &EstimationFrame) {
        let index = self.frames.len();
        let (velocity, bias) = (velocity_key(index), bias_key(index));
        let bias_value = Variable::Bias(frame.imu_bias.to_vector());
        self.values.insert(velocity, frame.v_world_imu);
        self.values.insert(bias, bias_value);

        let integration = self
            .frames
            .last()
            .map(|last| self.imu.integrate(last.stamp, frame.stamp, &frame.imu_bias));
        self.imu.erase(integration.as_ref().map_or(0, |i| i.cursor));
        if !self.params.enable_optimization {
            return;
        }

        let precision = NoiseModel::isotropic_precision;
        let velocity_prior = Prior::new(velocity, frame.v_world_imu, precision(3, 1e3));
        self.graph.add(velocity_prior);
        let bias_noise = precision(6, 1e6);
        self.graph
            .add(Prior::new(bias, bias_value, bias_noise.clone()));

        let Some(Integration {
            preintegrated,
            num_samples,
            ..
        }) = integration
        else {
            return;
        };
        let last_velocity = velocity_key(index - 1);
        let last_bias = bias_key(index - 1);
        let no_change = Variable::Bias(Vector6::zeros());
        self.graph
            .add(Between::new(last_bias, bias, no_change, bias_noise));
        if num_samples >= 2 {
            let (last_pose, pose) = (pose_key(index - 1), pose_key(index));
            let keys = [last_pose, last_velocity, pose, velocity, last_bias];
            self.graph.add(ImuFactor::new(keys, preintegrated));
        } else {
            let no_change = Vector3::zeros();
            let noise = precision(3, 1.0);
            self.graph
                .add(Between::new(last_velocity, velocity, no_change, noise));
        }
    }

    fn is_keyframe(&self, frame: &EstimationFrame, cloud: &PointCloud) -> bool {
        let Some(last) = self.keyframes.last() else {
            return true;
        };
        if cloud.points.len() <= self.params.min_num_points {
            return false;
        }
        let last_frame = &self.frames[last.index];
        let is_older = |age| frame.stamp - last_frame.stamp > age;
        if self.params.max_keyframe_age.is_some_and(is_older) {
            return true;
        }
        let motion = last_frame.t_world_imu.between(&frame.t_world_imu);
        match self.params.keyframe_strategy {
            KeyframeStrategy::Overlap(max) => last.voxelmaps.last().is_none_or(|map| {
                let source = self.matching.cloud(cloud);
                self.matching.overlap(map, &source, &motion) < max
            }),
            KeyframeStrategy::Displacement { distance, rotation } => {
                motion.translation.norm() > distance || so3::log(&motion.rotation).norm() > rotation
            }
        }
    }

    /// GLIM: `insert_keyframe`
    fn create_keyframe(&mut self, frame: &EstimationFrame, cloud: &PointCloud) -> Keyframe<M> {
        let deskewed = if self.params.enable_imu {
            deskew(frame)
        } else {
            cloud.clone()
        };
        let num_points = deskewed.points.len();
        let indices = random_sampling(num_points, self.params.sampling_rate, &mut self.rng);
        let sampled = deskewed.select(&indices);

        let resolutions = self.used_resolutions();
        let mut source = None;
        let mut voxelmaps = Vec::new();
        if !sampled.points.is_empty() && !resolutions.is_empty() {
            let sampled = self.matching.cloud(&sampled);
            let all;
            let voxelmap_source = match self.params.voxelmap_source {
                VoxelmapSource::Keyframe => &sampled,
                VoxelmapSource::Odometry => {
                    all = self.matching.cloud(cloud);
                    &all
                }
            };
            for &resolution in resolutions {
                let map = self.matching.voxelmap(voxelmap_source, resolution);
                voxelmaps.push(Arc::new(map));
            }
            source = Some(Arc::new(sampled));
        }
        Keyframe {
            index: self.frames.len(),
            cloud: sampled,
            source,
            voxelmaps,
        }
    }

    /// The resolutions at which something will use the voxelmaps of a keyframe. C++ creates all of them.
    fn used_resolutions(&self) -> &[f64] {
        let all = &self.params.voxel_resolutions[..];
        match self.params.keyframe_strategy {
            _ if self.params.enable_optimization => all,
            KeyframeStrategy::Overlap(_) => &all[all.len().saturating_sub(1)..],
            KeyframeStrategy::Displacement { .. } => &[],
        }
    }

    /// Compares a new keyframe with all others, at each resolution.
    fn add_registration_factors(&mut self, new: &Keyframe<M>) {
        let Some(source) = &new.source else {
            return;
        };
        for target in &self.keyframes {
            let keys = [pose_key(target.index), pose_key(new.index)];
            for map in &target.voxelmaps {
                self.graph
                    .add_boxed(self.matching.factor(keys, map, source));
            }
        }
    }

    /// Leaves the frames where they are, with optimized `values`.
    fn create_submap(&mut self) -> SubMap {
        if self.params.enable_optimization {
            let mut optimizer = LevenbergMarquardt {
                max_iterations: 20,
                ..Default::default()
            };
            let values = mem::take(&mut self.values);
            self.values = optimizer.optimize(&mut self.graph, values);
        }

        let values = &self.values;
        let mut frames = self.frames.clone();
        for (i, frame) in frames.iter_mut().enumerate() {
            frame.t_world_imu = *values.pose3(pose_key(i));
            if self.params.enable_imu {
                frame.v_world_imu = *values.vector3(velocity_key(i));
                frame.imu_bias = ImuBias::from_vector(values.bias(bias_key(i)));
            }
        }
        let t_world_origin = frames[frames.len() / 2].t_world_imu;
        let in_origin = |i: usize| t_world_origin.between(&frames[i].t_world_imu);

        self.num_submaps += 1;
        SubMap {
            id: self.num_submaps - 1,
            t_world_origin,
            t_origin_endpoint_l: in_origin(0),
            t_origin_endpoint_r: in_origin(frames.len() - 1),
            cloud: self.merge(in_origin),
            frames,
            odom_frames: self.frames.clone(),
        }
    }

    /// One point per voxel from all keyframes. `pose` gives the pose of a frame in the submap.
    fn merge(&self, pose: impl Fn(usize) -> Pose3) -> PointCloud {
        let keyframes = &self.keyframes;
        let poses: Vec<_> = keyframes.iter().map(|k| pose(k.index)).collect();
        let clouds: Vec<_> = keyframes.iter().map(|k| &k.cloud).collect();
        let points = clouds.iter().map(|cloud| &cloud.points[..]);
        let points: Vec<_> = poses.iter().map(isometry).zip(points).collect();
        let resolution = self.params.downsample_resolution;
        let sampled = merge_sampling(&points, resolution, self.params.max_num_points);

        let transform = |&(i, j): &(usize, usize)| {
            let (cloud, pose) = (&clouds[i], &poses[i]);
            let r = &pose.rotation;
            (
                pose.transform_from(&cloud.points[j]),
                (r * cloud.normals[j], r * cloud.covs[j] * r.transpose()),
            )
        };
        let (points, (normals, covs)): (Vec<_>, (Vec<_>, Vec<_>)) =
            sampled.par_iter().map(transform).unzip();
        PointCloud {
            points: Arc::new(points),
            normals: Arc::new(normals),
            covs: Arc::new(covs),
        }
    }
}

/// Deskews the raw scan with the smoothed trajectory. The result is in the IMU frame.
fn deskew(frame: &EstimationFrame) -> PointCloud {
    let t_imu_lidar = frame.t_lidar_imu.inverse();
    let (times, poses): (Vec<_>, Vec<_>) = frame.imu_rate_trajectory.iter().copied().unzip();
    let raw = &frame.raw;
    let mut points = deskew_with_imu_poses(
        &t_imu_lidar,
        &times,
        &poses,
        raw.stamp,
        &raw.times,
        &raw.points,
    );
    for point in &mut points {
        *point = t_imu_lidar.transform_from(point);
    }
    let (normals, covs) = estimate_covariances(&points, &raw.neighbors);
    PointCloud {
        points: Arc::new(points),
        normals: Arc::new(normals),
        covs: Arc::new(covs),
    }
}
