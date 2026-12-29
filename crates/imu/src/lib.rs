//! IMU preintegration, state prediction and deskewing.
//!
//! In the order in which GLIM's odometry uses them:
//!
//! 1. [`ImuIntegrator`]: queues samples and integrates them over a time interval.
//! 2. [`PreintegratedImu`]: the motion between two times, summarized so that it does not have to be
//!    integrated again when the optimizer changes the start state or the bias.
//! 3. [`ImuResidual`]: compares two [`NavState`]s with that motion, for the factor graph.
//! 4. [`deskew_with_imu_poses`]: removes the motion during a scan from the points of the scan.
//!
//! The preintegration is ported from GTSAM 4.3a0 (`gtsam/navigation`: `NavState`, `ImuBias`,
//! `PreintegrationBase`, `TangentPreintegration`, `ImuFactor`), Copyright (c) 2010 Georgia Tech
//! Research Corporation, under the BSD license in `LICENSE-GTSAM`. The rest comes from GLIM.
//!
//! Conventions, on top of those of [`glim_lie`]:
//! - 9-vectors are ordered `[rotation, position, velocity]`, bias vectors
//!   `[accelerometer, gyroscope]`.
//! - The world z axis points up. An accelerometer measures `Rᵀ (a - g)`, so it reads `+9.81` on z
//!   when the IMU lies still and level.

mod bias;
mod deskewing;
mod integrator;
mod nav_state;
mod preintegration;
mod residual;

use nalgebra::{Matrix3, SMatrix, SVector, Vector3};

pub use bias::ImuBias;
pub use deskewing::{deskew_with_constant_velocity, deskew_with_imu_poses};
pub use integrator::{ImuIntegrator, ImuSample, ImuSteps, Integration, PredictedPoses};
pub use nav_state::NavState;
pub use preintegration::{ImuNoise, PreintegratedImu, Propagation, propagate};
pub use residual::{ImuLinearization, ImuResidual};

pub type Vector9 = SVector<f64, 9>;
pub type Matrix9 = SMatrix<f64, 9, 9>;
pub type Matrix9x3 = SMatrix<f64, 9, 3>;
pub type Matrix9x6 = SMatrix<f64, 9, 6>;

/// Gravity in the world frame, m/s². GTSAM: `PreintegrationParams::MakeSharedU`.
pub const GRAVITY: Vector3<f64> = Vector3::new(0.0, 0.0, -9.81);

// Offsets of the parts of a 9-vector.
const ROT: usize = 0;
const POS: usize = 3;
const VEL: usize = 6;

/// `[rotation, position, velocity]` to its parts
fn split(v: &Vector9) -> (Vector3<f64>, Vector3<f64>, Vector3<f64>) {
    (
        v.fixed_rows::<3>(ROT).into(),
        v.fixed_rows::<3>(POS).into(),
        v.fixed_rows::<3>(VEL).into(),
    )
}

/// Inverse of [`split`].
fn join(rotation: &Vector3<f64>, position: &Vector3<f64>, velocity: &Vector3<f64>) -> Vector9 {
    let mut v = Vector9::zeros();
    v.fixed_rows_mut::<3>(ROT).copy_from(rotation);
    v.fixed_rows_mut::<3>(POS).copy_from(position);
    v.fixed_rows_mut::<3>(VEL).copy_from(velocity);
    v
}

/// Writes the 3x3 block at `(row, col)`.
fn set_block<const C: usize>(
    m: &mut SMatrix<f64, 9, C>,
    row: usize,
    col: usize,
    block: &Matrix3<f64>,
) {
    m.fixed_view_mut::<3, 3>(row, col).copy_from(block);
}
