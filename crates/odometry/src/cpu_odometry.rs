// Derived from glim (odometry_estimation_cpu.cpp), MIT License.
// Copyright (c) 2024 koide3

use std::collections::VecDeque;
use std::sync::Arc;

use glim_config::GlobalConfig;
use glim_graph::factors::{Between, Prior};
use glim_graph::{FactorGraph, LevenbergMarquardt, NoiseModel, Values};
use glim_lie::{Pose3, so3};
use glim_points::{GaussianVoxelMap, IVox, Rng, random_sampling};

use crate::imu_odometry::pose_key;
use crate::{EstimationFrame, GicpFactor, ImuOdometry, ScanMatching, normalize_rotation};

/// The odometry of GLIM's CPU preset. GLIM: `OdometryEstimationCPU`.
pub type CpuOdometry = ImuOdometry<CpuScanMatching>;

/// Aligns every scan with a map of the previous ones, and tells the smoother the resulting pose.
///
/// The IMU gives the starting point, but has no say in the alignment itself, and the smoother can not
/// correct the map. LiDAR and IMU are *loosely coupled*. In a long corridor the alignment slides, and the
/// IMU can only pull against the finished result.
///
/// The map has its own frame, `target`. It is the world frame at the beginning, but the smoother moves its
/// poses afterwards, while the map stays as it is.
pub struct CpuScanMatching {
    params: Params,
    target: Target,
    /// `T_target_imu` of the last scan: where the scan matching saw it, before the smoother.
    t_target_imu: Pose3,
    rng: Rng,
}

/// GLIM: `OdometryEstimationCPUParams`
struct Params {
    max_iterations: usize,
    /// Fraction of the points that is added to the map.
    target_downsampling_rate: f64,
}

/// The map.
enum Target {
    /// `registration_type = "GICP"`
    Points {
        map: Arc<IVox>,
        max_correspondence_distance: f64,
    },
    /// `registration_type = "VGICP"`, with one map per resolution
    Voxels(Vec<Arc<GaussianVoxelMap>>),
}

/// The precision of what the scan matching tells the smoother: 1 / 1000 is the variance in rad² and m², so
/// the standard deviation is 3 cm and 1.8 degrees. It does not depend on how well the scan fits.
const PRECISION: f64 = 1e3;

impl CpuOdometry {
    /// Reads `config_sensors` and `config_odometry`. Where they do not have a parameter, the default is that
    /// of the C++ code.
    pub fn open(config: &GlobalConfig) -> Result<Self, String> {
        Self::new(config, CpuScanMatching::new(config)?)
    }
}

impl CpuScanMatching {
    fn new(config: &GlobalConfig) -> Result<Self, String> {
        const MODULE: &str = "odometry_estimation";
        let config = config.load("config_odometry")?;
        let number = |name| config.get::<f64>(MODULE, name);
        let count = |name| config.get::<usize>(MODULE, name);

        let lru_horizon = count("lru_thresh").unwrap_or(100);
        let registration: Option<String> = config.get(MODULE, "registration_type");
        let target = match registration.as_deref() {
            Some("GICP") => {
                let resolution = number("ivox_resolution").unwrap_or(0.5);
                let min_dist = number("ivox_min_dist").unwrap_or(0.1);
                Target::Points {
                    map: Arc::new(IVox::new(resolution, min_dist, lru_horizon, false)),
                    max_correspondence_distance: 2.0 * resolution,
                }
            }
            Some("VGICP") | None => {
                let resolution = number("vgicp_resolution").unwrap_or(0.2);
                let scaling = number("vgicp_voxelmap_scaling_factor").unwrap_or(2.0);
                let levels = 0..count("vgicp_voxelmap_levels").unwrap_or(2);
                let resolutions = levels.map(|level| resolution * scaling.powi(level as i32));
                let map = |resolution| {
                    Arc::new(GaussianVoxelMap::with_lru_horizon(resolution, lru_horizon))
                };
                Target::Voxels(resolutions.map(map).collect())
            }
            Some(other) => return Err(format!("registration_type {other} is not supported")),
        };
        Ok(Self {
            params: Params {
                max_iterations: count("max_iterations").unwrap_or(5),
                target_downsampling_rate: number("target_downsampling_rate").unwrap_or(0.1),
            },
            target,
            t_target_imu: Pose3::identity(),
            rng: Rng::default(),
        })
    }

    /// Pose of the last scan in the map.
    pub fn t_target_imu(&self) -> &Pose3 {
        &self.t_target_imu
    }

    /// Finds the pose of a frame in the map.
    fn align(&self, frame: &EstimationFrame, predicted: Pose3) -> Pose3 {
        let (points, covs) = (&frame.points, &frame.covs);
        let mut graph = FactorGraph::new();
        match &self.target {
            Target::Points {
                map,
                max_correspondence_distance,
            } => graph.add(GicpFactor::new(
                0,
                map.clone(),
                points.clone(),
                covs.clone(),
                *max_correspondence_distance,
            )),
            Target::Voxels(maps) => {
                for map in maps {
                    let factor =
                        GicpFactor::with_voxels(0, map.clone(), points.clone(), covs.clone());
                    graph.add(factor);
                }
            }
        }
        let mut values = Values::new();
        values.insert(0, predicted);

        let mut last = predicted;
        let mut optimizer = LevenbergMarquardt {
            max_iterations: self.params.max_iterations,
            absolute_error_tolerance: 0.1,
            termination_criterion: Some(Box::new(move |values| {
                let step = last.between(values.pose3(0));
                last = *values.pose3(0);
                let translation = step.translation.norm();
                let rotation = so3::log(&step.rotation).norm();
                // No step at all means that this iteration failed, and not that it converged.
                let failed = translation < 1e-10 && rotation < 1e-10;
                !failed && translation < 1e-3 && rotation < 1e-3_f64.to_radians()
            })),
            ..Default::default()
        };
        *optimizer.optimize(&mut graph, values).pose3(0)
    }

    /// Adds a scan to the map. GLIM: `update_target`.
    fn update_target(&mut self, frame: &EstimationFrame) {
        // The first scans are added completely, so that there is something to align the next ones with.
        let rate = match frame.id {
            0..5 => 1.0,
            _ => self.params.target_downsampling_rate,
        };
        let indices = random_sampling(frame.points.len(), rate, &mut self.rng);
        let pose = &self.t_target_imu;
        let points = indices.iter().map(|&i| &frame.points[i]);
        let points: Vec<_> = points.map(|p| pose.transform_from(p)).collect();
        let covs = indices.iter().map(|&i| &frame.covs[i]);
        let r = &pose.rotation;
        let covs: Vec<_> = covs.map(|c| r * c * r.transpose()).collect();

        // The factors are gone, so these are the only references and nothing is copied.
        match &mut self.target {
            Target::Points { map, .. } => Arc::make_mut(map).insert(&points, &covs),
            Target::Voxels(maps) => {
                for map in maps {
                    Arc::make_mut(map).insert(&points, &covs);
                }
            }
        }
    }
}

impl ScanMatching for CpuScanMatching {
    fn create_factors(
        &mut self,
        frames: &mut VecDeque<EstimationFrame>,
        new_values: &mut Values,
    ) -> FactorGraph {
        let mut factors = FactorGraph::new();
        let current = frames.len() - 1;
        if current == 0 {
            self.t_target_imu = frames[0].t_world_imu;
            self.update_target(&frames[0]);
            return factors;
        }

        let last_pose = frames[current - 1].t_world_imu;
        let predicted_motion = last_pose.between(&frames[current].t_world_imu);
        let predicted = self.t_target_imu.compose(&predicted_motion);
        let t_target_imu = self.align(&frames[current], predicted);

        let mut motion = self.t_target_imu.between(&t_target_imu);
        motion.rotation = normalize_rotation(&motion.rotation);
        frames[current].t_world_imu = last_pose.compose(&motion);

        let (last_key, key) = (
            pose_key(frames[current - 1].id),
            pose_key(frames[current].id),
        );
        new_values.insert(key, frames[current].t_world_imu);
        let noise = NoiseModel::isotropic_precision(6, PRECISION);
        factors.add(Between::new(last_key, key, motion, noise.clone()));
        factors.add(Prior::new(key, t_target_imu, noise));

        self.t_target_imu = t_target_imu;
        self.update_target(&frames[current]);
        factors
    }
}
