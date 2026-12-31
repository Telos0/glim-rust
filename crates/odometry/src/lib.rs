//! Front end of GLIM: estimates the pose, velocity and IMU bias for every scan.
//!
//! First it has to find out which way is up and how fast the sensor moves:
//! - [`NaiveInitialization`] assumes that the sensor stands still.
//! - [`RobustInitialization`] also works while it moves, and is GLIM's default.
//! - [`LooseInitialization`] is what older versions of GLIM had instead.
//!
//! Then the odometry takes over:
//! - [`ImuOdometry`] is everything that has to do with the IMU: prediction, deskewing, and the smoother that
//!   combines all measurements of the last seconds.
//! - A [`ScanMatching`] says what a scan tells about the motion. [`CpuScanMatching`] aligns it with a map of
//!   the previous scans, and together they are the [`CpuOdometry`].
//! - [`GicpFactor`] is the registration of a scan against a map, as a factor of a graph.
//!
//! [`CtOdometry`] is another odometry, which needs only a LiDAR. Its [`CtGicpFactor`] aligns a scan that still
//! has the motion of the sensor in it.
//!
//! Ported from GLIM, MIT License, Copyright (c) 2024 koide3.

mod cpu_odometry;
mod ct_gicp_factor;
mod ct_odometry;
mod frame;
mod gicp_factor;
mod imu_odometry;
mod loose_initialization;
mod naive_initialization;
mod robust_initialization;

use glim_imu::ImuBias;
use glim_lie::Pose3;
use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};

pub use cpu_odometry::{CpuOdometry, CpuScanMatching};
pub use ct_gicp_factor::CtGicpFactor;
pub use ct_odometry::{CtOdometry, CtOdometryParams};
pub use frame::{Covariances, EstimationFrame};
pub use gicp_factor::GicpFactor;
pub use imu_odometry::{
    ImuOdometry, OdometryUpdate, ScanMatching, bias_key, pose_key, velocity_key,
};
pub use loose_initialization::LooseInitialization;
pub use naive_initialization::NaiveInitialization;
pub use robust_initialization::{LinearSolution, RobustInitialization};

/// The state that the odometry starts from. The z axis of the world points up.
///
/// GLIM returns an `EstimationFrame`, whose other members follow from these.
#[derive(Debug, Clone, PartialEq)]
pub struct InitialState {
    pub stamp: f64,
    pub t_world_imu: Pose3,
    pub v_world_imu: Vector3<f64>,
    pub imu_bias: ImuBias,
}

/// Removes rounding errors from a rotation matrix with a round trip through a quaternion, as C++ does.
fn normalize_rotation(rotation: &Matrix3<f64>) -> Matrix3<f64> {
    let rotation = Rotation3::from_matrix_unchecked(*rotation);
    let quaternion = UnitQuaternion::from_rotation_matrix(&rotation).into_inner();
    let rotation = UnitQuaternion::new_normalize(quaternion).to_rotation_matrix();
    rotation.into_inner()
}
