// Derived from glim (odometry_estimation_gpu.cpp), MIT License.
// Copyright (c) 2024 koide3

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use glim_config::{Config, GlobalConfig};
use glim_gpu::{Gpu, GpuPointCloud, GpuVgicpFactor, GpuVoxelMap};
use glim_graph::{FactorGraph, Values};
use glim_lie::Pose3;
use glim_odometry::{EstimationFrame, ScanMatching, pose_key};
use nalgebra::Vector3;

use crate::keyframes::Keyframes;

pub(crate) const MODULE: &str = "odometry_estimation";

/// Connects every scan with VGICP factors to the last scans and to all keyframes.
///
/// The factors go to the smoother as they are, together with those of the IMU. So LiDAR and IMU are
/// *tightly coupled*: where the scans say little about a direction, as along a corridor, their Hessian is
/// small there and the IMU decides. Later scans can still correct the poses of the earlier ones.
///
/// ```text
///  keyframes that left the time window       keyframes inside of it      last scans
///  ■        ■          ■                        ■          ■              ●    ●
///  └────────┴──────────┴─── fixed poses ───┐    └──────────┴── variables ─┴────┤
///                                          └───────────────────────────────────● new scan
/// ```
pub struct GpuScanMatching {
    gpu: Gpu,
    pub(crate) params: Params,
    /// The scans in the time window and the keyframes, by the id of the frame. Those without points are
    /// left out.
    scans: BTreeMap<usize, Scan>,
    pub(crate) keyframes: Keyframes,
}

/// A scan in GPU memory.
pub(crate) struct Scan {
    stamp: f64,
    /// The latest estimate, or the last one if the scan has left the time window.
    pub(crate) t_world_imu: Pose3,
    pub(crate) cloud: Arc<GpuPointCloud>,
    /// From fine to coarse
    pub(crate) voxelmaps: Vec<Arc<GpuVoxelMap>>,
}

/// GLIM: `OdometryEstimationGPUParams`
pub(crate) struct Params {
    /// Size of the smallest voxels, for scans with a median distance of `voxel_resolution_dmin` or less.
    voxel_resolution: f64,
    /// The same for `voxel_resolution_dmax` or more.
    voxel_resolution_max: f64,
    voxel_resolution_dmin: f64,
    voxel_resolution_dmax: f64,
    voxelmap_levels: i32,
    voxelmap_scaling_factor: f64,
    /// How many of the last scans a new one is connected with
    full_connection_window_size: usize,
    /// seconds
    smoother_lag: f64,
}

impl GpuScanMatching {
    /// Reads `config_odometry`. Where it does not have a parameter, the default is that of the C++ code.
    pub fn new(config: &GlobalConfig, gpu: &Gpu) -> Result<Self, String> {
        let config = config.load("config_odometry")?;
        Ok(Self {
            gpu: gpu.clone(),
            params: Params::new(&config),
            scans: BTreeMap::new(),
            keyframes: Keyframes::new(&config)?,
        })
    }

    /// The ids of the keyframes, oldest first.
    pub fn keyframe_ids(&self) -> &[usize] {
        self.keyframes.ids()
    }

    /// Copies a scan to the GPU and builds its voxelmaps. GLIM: `create_frame`.
    fn upload(&self, frame: &EstimationFrame) -> Scan {
        let cloud = GpuPointCloud::new(&self.gpu, &frame.points, &frame.covs, Some(&frame.normals));
        let resolution = self.params.resolution(&frame.points);
        let levels = 0..self.params.voxelmap_levels;
        let voxelmaps = levels.map(|level| {
            let scale = self.params.voxelmap_scaling_factor.powi(level);
            Arc::new(GpuVoxelMap::new(&cloud, resolution * scale))
        });
        Scan {
            stamp: frame.stamp,
            t_world_imu: frame.t_world_imu,
            voxelmaps: voxelmaps.collect(),
            cloud: Arc::new(cloud),
        }
    }
}

impl Params {
    fn new(config: &Config) -> Self {
        let number = |name, default| config.get::<f64>(MODULE, name).unwrap_or(default);
        let voxel_resolution = number("voxel_resolution", 0.5);
        let window_size = config.get(MODULE, "full_connection_window_size");
        Self {
            voxel_resolution,
            voxel_resolution_max: number("voxel_resolution_max", voxel_resolution),
            voxel_resolution_dmin: number("voxel_resolution_dmin", 4.0),
            voxel_resolution_dmax: number("voxel_resolution_dmax", 12.0),
            voxelmap_levels: config.get(MODULE, "voxelmap_levels").unwrap_or(2),
            voxelmap_scaling_factor: number("voxelmap_scaling_factor", 2.0),
            full_connection_window_size: window_size.unwrap_or(3),
            smoother_lag: number("smoother_lag", 5.0),
        }
    }

    /// Small voxels in a narrow place, large ones where the points are far apart.
    pub(crate) fn resolution(&self, points: &[Vector3<f64>]) -> f64 {
        let (near, far) = (self.voxel_resolution_dmin, self.voxel_resolution_dmax);
        let ratio = ((median_distance(points) - near) / (far - near)).clamp(0.0, 1.0);
        self.voxel_resolution + ratio * (self.voxel_resolution_max - self.voxel_resolution)
    }
}

/// Of about 256 points spread over the scan. gtsam_points: `median_distance`.
fn median_distance(points: &[Vector3<f64>]) -> f64 {
    let step = (points.len() / 256).max(1);
    let mut distances: Vec<f64> = points.iter().step_by(step).map(|p| p.norm()).collect();
    let middle = distances.len() / 2;
    *distances.select_nth_unstable_by(middle, f64::total_cmp).1
}

impl ScanMatching for GpuScanMatching {
    fn create_factors(
        &mut self,
        frames: &mut VecDeque<EstimationFrame>,
        _new_values: &mut Values,
    ) -> FactorGraph {
        let mut factors = FactorGraph::new();
        let current = &frames[frames.len() - 1];
        // Only the IMU connects a scan without points with the others.
        if current.points.is_empty() {
            return factors;
        }
        let new_scan = self.upload(current);

        // One factor for each voxelmap. If the pose of the target is not a variable any more, it is fixed.
        let mut connect = |target_id: usize, target: &Scan, fixed: bool| {
            for voxelmap in &target.voxelmaps {
                let (key, voxelmap) = (pose_key(current.id), voxelmap.clone());
                let source = new_scan.cloud.clone();
                let mut factor = if fixed {
                    GpuVgicpFactor::unary(target.t_world_imu, key, voxelmap, source)
                } else {
                    GpuVgicpFactor::binary(pose_key(target_id), key, voxelmap, source)
                };
                factor.set_surface_validation(true);
                factors.add(factor);
            }
        };

        let oldest_id = frames[0].id;
        let window_size = self.params.full_connection_window_size;
        let window_start = current.id.saturating_sub(window_size);
        for (&id, scan) in self.scans.range(window_start.max(oldest_id)..) {
            connect(id, scan, false);
        }
        for id in self.keyframes.ids() {
            if *id < window_start {
                let keyframe = &self.scans[id];
                // The smoother is about to remove poses that are older than this.
                let is_old = current.stamp - keyframe.stamp > self.params.smoother_lag - 0.1;
                connect(*id, keyframe, is_old || *id < oldest_id);
            }
        }

        self.scans.insert(current.id, new_scan);
        factors
    }

    fn finish_frame(&mut self, frames: &VecDeque<EstimationFrame>, new_factors: FactorGraph) {
        for frame in frames {
            if let Some(scan) = self.scans.get_mut(&frame.id) {
                scan.t_world_imu = frame.t_world_imu;
            }
        }
        if !frames[frames.len() - 1].points.is_empty() {
            self.keyframes.update(&self.scans, frames, new_factors);
        }
        let keyframes = self.keyframes.ids();
        self.scans
            .retain(|id, _| *id >= frames[0].id || keyframes.contains(id));
    }
}
