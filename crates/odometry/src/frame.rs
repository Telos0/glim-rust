// Derived from glim (estimation_frame.hpp), MIT License.
// Copyright (c) 2024 koide3

use std::sync::Arc;

use glim_imu::ImuBias;
use glim_lie::Pose3;
use glim_preprocess::PreprocessedFrame;
use nalgebra::{Matrix3, Matrix6, Vector3};

/// A scan and what the odometry knows about it. GLIM: `EstimationFrame`.
///
/// Cloning is cheap: the points are shared.
///
/// C++ names the frame of the points explicitly (`frame_id`). Here it is always that of the IMU. The
/// odometry without an IMU sets `t_lidar_imu` to the identity, so that the LiDAR takes its place.
#[derive(Debug, Clone)]
pub struct EstimationFrame {
    pub id: usize,
    pub stamp: f64,
    pub t_lidar_imu: Pose3,
    /// At `stamp`, the beginning of the scan.
    pub t_world_imu: Pose3,
    pub v_world_imu: Vector3<f64>,
    pub imu_bias: ImuBias,
    /// Only if the config asks for it (`compute_covs`).
    pub covariances: Option<Covariances>,
    /// The scan as the odometry received it, in the LiDAR frame and with the motion in it.
    pub raw: Arc<PreprocessedFrame>,
    /// The time and `T_world_imu` for every IMU sample during the scan, as predicted before the
    /// registration. Only if the config asks for it (`save_imu_rate_trajectory`).
    pub imu_rate_trajectory: Vec<(f64, Pose3)>,
    /// Deskewed points in the IMU frame at `stamp`.
    pub points: Arc<Vec<Vector3<f64>>>,
    pub normals: Arc<Vec<Vector3<f64>>>,
    pub covs: Arc<Vec<Matrix3<f64>>>,
}

/// Marginal covariances of the state of a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Covariances {
    /// `[rotation, translation]` in the IMU frame
    pub pose: Matrix6<f64>,
    pub velocity: Matrix3<f64>,
    /// `[accelerometer, gyroscope]`
    pub bias: Matrix6<f64>,
}

impl EstimationFrame {
    pub fn t_world_lidar(&self) -> Pose3 {
        self.t_world_imu.compose(&self.t_lidar_imu.inverse())
    }

    /// A copy that does not keep the scan in memory. GLIM: `clone_wo_points`.
    pub fn without_points(&self) -> Self {
        Self {
            raw: Arc::default(),
            points: Arc::default(),
            normals: Arc::default(),
            covs: Arc::default(),
            ..self.clone()
        }
    }
}
