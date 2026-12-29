// Derived from glim (cloud_deskewing.cpp), MIT License.
// Copyright (c) 2024 koide3

//! A spinning LiDAR takes about 0.1 s for a scan and moves meanwhile. Deskewing expresses every
//! point in the LiDAR frame at the start of the scan (`lidar0`) instead of the frame at the time of
//! the point (`lidar1`):
//! ```text
//! p_lidar0 = T_lidar_imu * T_imu0_imu1 * T_imu_lidar * p_lidar1
//! ```

use glim_lie::{Pose3, so3};
use nalgebra::{Vector3, Vector6};

/// Points that are closer in time than this share one transformation (0.1 ms).
const TIME_RESOLUTION: f64 = 1e-4;

/// Deskews with IMU poses, usually from
/// [`ImuIntegrator::predict_poses`](crate::ImuIntegrator::predict_poses).
///
/// `times` are the times of the points relative to `stamp`, in ascending order. `imu_poses` are
/// `T_world_imu` at the absolute times `imu_times`. Before the first and after the last pose the IMU
/// is assumed to stand still.
///
/// The pose at the start of the scan is not interpolated, as in GLIM: it is the last one of
/// `imu_poses` before the first point. If the scan starts between two poses, the whole cloud ends up
/// in the frame of the earlier one. GLIM's odometry predicts a pose exactly at `stamp`, where this
/// makes no difference.
///
/// # Panics
/// If `times` and `points`, or `imu_times` and `imu_poses`, differ in length.
pub fn deskew_with_imu_poses(
    t_imu_lidar: &Pose3,
    imu_times: &[f64],
    imu_poses: &[Pose3],
    stamp: f64,
    times: &[f64],
    points: &[Vector3<f64>],
) -> Vec<Vector3<f64>> {
    assert_eq!(imu_times.len(), imu_poses.len());
    if imu_poses.is_empty() {
        return points.to_vec();
    }

    let t_lidar_imu = t_imu_lidar.inverse();
    // Index of the last pose before the current time. The times ascend, so it only moves forward.
    let mut cursor = 0;
    let mut t_imu0_world = None;

    transform_by_time(times, points, |time| {
        let time = stamp + time;
        while cursor + 1 < imu_times.len() && imu_times[cursor + 1] < time {
            cursor += 1;
        }
        let t_imu0_world = *t_imu0_world.get_or_insert_with(|| imu_poses[cursor].inverse());

        let t_world_imu1 = if cursor + 1 == imu_times.len() {
            imu_poses[cursor]
        } else {
            let (t0, t1) = (imu_times[cursor], imu_times[cursor + 1]);
            // Not clamp(): two poses at the same time give 0/0, and min() turns the NaN into 1.
            #[allow(clippy::manual_clamp)]
            let ratio = ((time - t0) / (t1 - t0)).min(1.0).max(0.0);
            interpolate(&imu_poses[cursor], &imu_poses[cursor + 1], ratio)
        };
        t_lidar_imu
            .compose(&t_imu0_world.compose(&t_world_imu1))
            .compose(t_imu_lidar)
    })
}

/// Deskews with a constant velocity.
///
/// The transformation is `T_imu0_imu1 = Exp(t [angular, linear])⁻¹`, exactly as in GLIM, where a
/// comment doubts that it is correct. With the velocity of the IMU in its own frame the motion is
/// `Exp(t [angular, linear])`, without the inverse. So this function removes the motion only if it is
/// given the *negated* velocity, and doubles the distortion otherwise. No GLIM module calls it.
///
/// # Panics
/// If `times` and `points` differ in length.
pub fn deskew_with_constant_velocity(
    t_imu_lidar: &Pose3,
    linear_velocity: &Vector3<f64>,
    angular_velocity: &Vector3<f64>,
    times: &[f64],
    points: &[Vector3<f64>],
) -> Vec<Vector3<f64>> {
    let (v, w) = (linear_velocity, angular_velocity);
    let twist = Vector6::new(w.x, w.y, w.z, v.x, v.y, v.z);
    let t_lidar_imu = t_imu_lidar.inverse();

    transform_by_time(times, points, |time| {
        let t_imu1_imu0 = Pose3::exp(&(time * twist));
        t_lidar_imu
            .compose(&t_imu1_imu0.inverse())
            .compose(t_imu_lidar)
    })
}

/// Applies `transform_at(time)` to every point, but evaluates it only once per
/// [`TIME_RESOLUTION`]. This is GLIM's time table: a point starts a new entry if it is more than
/// 0.1 ms later than the point that started the last one, and otherwise shares its transformation.
fn transform_by_time(
    times: &[f64],
    points: &[Vector3<f64>],
    mut transform_at: impl FnMut(f64) -> Pose3,
) -> Vec<Vector3<f64>> {
    assert_eq!(times.len(), points.len());
    let mut entry: Option<(f64, Pose3)> = None;
    times
        .iter()
        .zip(points)
        .map(|(&time, point)| {
            let (_, transform) = match entry {
                Some(entry) if time - entry.0 <= TIME_RESOLUTION => entry,
                _ => *entry.insert((time, transform_at(time))),
            };
            transform.transform_from(point)
        })
        .collect()
}

/// The pose at `ratio` (0 to 1) between `a` and `b`: linear in the translation, constant angular
/// velocity in the rotation.
///
/// `R = R_a exp(ratio log(R_aᵀ R_b))`. GLIM uses the quaternion slerp of Eigen, which is the same
/// rotation in another notation.
fn interpolate(a: &Pose3, b: &Pose3, ratio: f64) -> Pose3 {
    let step = so3::log(&(a.rotation.transpose() * b.rotation));
    Pose3::new(
        a.rotation * so3::exp(&(ratio * step)),
        (1.0 - ratio) * a.translation + ratio * b.translation,
    )
}
