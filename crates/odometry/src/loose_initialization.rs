// Derived from glim (loose_initial_state_estimation.cpp), MIT License.
// Copyright (c) 2024 koide3

use std::sync::Arc;

use glim_graph::factors::{Between, LinearDamping, PoseTranslationPrior, Prior};
use glim_graph::{FactorGraph, NoiseModel, Values, Variable, optimize_like_gtsam};
use glim_imu::{ImuBias, ImuIntegrator, ImuNoise, ImuSample};
use glim_lie::Pose3;
use glim_points::{IVox, estimate_covariances};
use glim_preprocess::PreprocessedFrame;
use glim_smoother::ImuFactor;
use nalgebra::{Vector3, Vector6};

use crate::robust_initialization::{add_scan, no_bias, rotation_between};
use crate::{InitialState, bias_key, normalize_rotation, pose_key, velocity_key};

/// Estimates pose, velocity and IMU bias while the sensor may be moving, all at once.
/// GLIM: `LooseInitialStateEstimation`, `initialization_mode = "LOOSE"`. It is deprecated there, in favour of
/// [`RobustInitialization`](crate::RobustInitialization).
///
/// 1. [`Self::insert_frame`]: LiDAR odometry without the IMU. Its frame, `odom`, is that of the first scan.
/// 2. [`Self::initial_state`]: a graph like that of the odometry, with the pose, velocity and bias at every
///    scan. The registrations are not in it, only their results:
///
/// ```text
/// b0 ── weak ── b1 ── weak ── b2        and each bias weakly to zero
///   \             \
/// x0 ──┬─ IMU ── x1 ──┬─ IMU ── x2
/// v0   │         v1   │         v2
///      └─ odometry ───┘                 the motion between two scans
/// ```
///
/// Only the relative poses of the odometry are used, so the whole trajectory can turn until gravity, which the
/// IMU factors know, points down. That is where roll and pitch come from. The position and the heading can
/// not be observed. The first position is held at zero, and a damping factor holds the first heading.
///
/// The biases are "loose": a standard deviation of 0.32 m/s² and 0.32 rad/s, which is far more than a real
/// IMU has. They also take up errors of the odometry, whose scans are not deskewed.
#[derive(Clone)]
pub struct LooseInitialization {
    t_lidar_imu: Pose3,
    window_size: f64,
    imu: ImuIntegrator,
    /// All scans so far, in the frame `odom`.
    target: Arc<IVox>,
    odometry: Vec<(f64, Pose3)>,
}

impl LooseInitialization {
    /// `window_size` is `initialization_window_size`: seconds of data to use.
    ///
    /// Like C++, this does not use the bias from the configuration.
    pub fn new(t_lidar_imu: Pose3, window_size: f64, noise: ImuNoise) -> Self {
        Self {
            t_lidar_imu,
            window_size,
            imu: ImuIntegrator::new(noise),
            target: Arc::new(IVox::new(1.0, 0.1, 10, true)),
            odometry: Vec::new(),
        }
    }

    pub fn insert_imu(&mut self, sample: ImuSample) {
        self.imu.insert(sample);
    }

    /// The stamp and `T_odom_lidar` of each scan.
    pub fn odometry(&self) -> &[(f64, Pose3)] {
        &self.odometry
    }

    /// Finds the pose of a scan by registration against all previous ones. Does nothing with fewer than 50
    /// points.
    ///
    /// The search starts where the sensor would be if it repeated the motion between the last two scans, no
    /// matter how much time has passed. The motion during the scan is not removed from the points.
    pub fn insert_frame(&mut self, frame: &PreprocessedFrame) {
        if frame.points.len() < 50 {
            return;
        }
        let predicted = match &self.odometry[..] {
            [] => None,
            [(_, only)] => Some(*only),
            [.., (_, before), (_, last)] => {
                let motion = before.between(last);
                let rotation = normalize_rotation(&motion.rotation);
                Some(last.compose(&Pose3::new(rotation, motion.translation)))
            }
        };
        let (_, covs) = estimate_covariances(&frame.points, &frame.neighbors);
        let t_odom_lidar = add_scan(&mut self.target, predicted, frame.points.clone(), covs);
        self.odometry.push((frame.stamp, t_odom_lidar));
    }

    /// `None` until the scans span the window, or if the IMU data ends less than 0.1 s after the first scan. It
    /// should reach until the last one.
    pub fn initial_state(&self) -> Option<InitialState> {
        let (first_stamp, _) = self.odometry.first()?;
        let (stamp, _) = self.odometry.last()?;
        let last_sample = self.imu.samples().back()?;
        if stamp - first_stamp < self.window_size || last_sample.stamp < first_stamp + 0.1 {
            return None;
        }

        let t_odom_imu: Vec<Pose3> = self
            .odometry
            .iter()
            .map(|(_, t_odom_lidar)| t_odom_lidar.compose(&self.t_lidar_imu))
            .collect();
        let zero_bias = Variable::Bias(Vector6::zeros());

        let mut graph = FactorGraph::new();
        for (i, scans) in self.odometry.windows(2).enumerate() {
            graph.add(Between::new(
                pose_key(i),
                pose_key(i + 1),
                t_odom_imu[i].between(&t_odom_imu[i + 1]),
                NoiseModel::isotropic_precision(6, 1e3),
            ));
            let imu = self.imu.integrate(scans[0].0, scans[1].0, &no_bias());
            let keys = [
                pose_key(i),
                velocity_key(i),
                pose_key(i + 1),
                velocity_key(i + 1),
                bias_key(i),
            ];
            graph.add(ImuFactor::new(keys, imu.preintegrated));
            graph.add(Between::new(
                bias_key(i),
                bias_key(i + 1),
                zero_bias,
                NoiseModel::isotropic_precision(6, 1e1),
            ));
        }
        // Rotations around the z axis of the IMU. This is the heading as long as the sensor is not tilted
        // far.
        let heading = Vector6::new(0.0, 0.0, 1e6, 0.0, 0.0, 0.0);
        graph.add(LinearDamping::new(pose_key(0), heading.as_view()));
        let noise = NoiseModel::isotropic_precision(3, 1e3);
        graph.add(PoseTranslationPrior::new(
            pose_key(0),
            Vector3::zeros(),
            noise,
        ));

        let r_world_odom = self.guess_up(&t_odom_imu);
        let t_world_odom = Pose3::new(r_world_odom, Vector3::zeros());
        let mut values = Values::new();
        for (i, t_odom_imu) in t_odom_imu.iter().enumerate() {
            values.insert(pose_key(i), t_world_odom.compose(t_odom_imu));
            values.insert(velocity_key(i), Vector3::zeros());
            values.insert(bias_key(i), zero_bias);
            let noise = NoiseModel::isotropic_precision(6, 10.0);
            graph.add(Prior::new(bias_key(i), zero_bias, noise));
        }

        let values = optimize_like_gtsam(&mut graph, values, 100, 1e-5);
        let last = t_odom_imu.len() - 1;
        Some(InitialState {
            stamp: *stamp,
            t_world_imu: *values.pose3(pose_key(last)),
            v_world_imu: *values.vector3(velocity_key(last)),
            imu_bias: ImuBias::from_vector(values.bias(bias_key(last))),
        })
    }

    /// A first guess of `R_world_odom`, from the mean direction of the acceleration at the scans. For each scan
    /// this is the first sample that is not before it, or the last one of all.
    ///
    /// Tilts below 8.1 degrees are left to the optimization.
    fn guess_up(&self, t_odom_imu: &[Pose3]) -> nalgebra::Matrix3<f64> {
        let samples = self.imu.samples();
        let mut cursor = 0;
        let up = self
            .odometry
            .iter()
            .zip(t_odom_imu)
            .map(|((stamp, _), pose)| {
                while cursor < samples.len() - 1 && samples[cursor].stamp < *stamp {
                    cursor += 1;
                }
                // Some drivers begin with samples that are zero.
                let up = samples[cursor].acceleration;
                let up = up.try_normalize(0.0).unwrap_or_default();
                pose.rotation * up
            })
            .sum::<Vector3<f64>>()
            .normalize();
        if up.z < 0.99 {
            rotation_between(&up, &Vector3::z())
        } else {
            nalgebra::Matrix3::identity()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glim_lie::so3;

    /// The sensor turns by 1 rad from the first to the last scan. The guess is only right if the acceleration of
    /// each scan is used together with the pose of the same scan.
    #[test]
    fn guess_while_turning() {
        let noise = ImuNoise {
            accelerometer: 0.05,
            gyroscope: 0.02,
            integration: 0.001,
        };
        let mut estimation = LooseInitialization::new(Pose3::identity(), 1.0, noise);
        let r_world_odom = so3::exp(&Vector3::new(0.3, -0.4, 0.0));
        let r_odom_imu = |time: f64| so3::exp(&Vector3::new(0.0, time, 0.0));
        // Starts before the first scan.
        for i in -50..=100 {
            let stamp = f64::from(i) * 0.01;
            estimation.insert_imu(ImuSample {
                stamp,
                acceleration: (r_world_odom * r_odom_imu(stamp)).transpose() * Vector3::z() * 9.81,
                angular_velocity: Vector3::y(),
            });
        }
        let poses: Vec<Pose3> = (0..=10)
            .map(|i| f64::from(i * 10) * 0.01)
            .map(|stamp| {
                let pose = Pose3::new(r_odom_imu(stamp), Vector3::zeros());
                estimation.odometry.push((stamp, pose));
                pose
            })
            .collect();
        let up = estimation.guess_up(&poses) * r_world_odom.transpose() * Vector3::z();
        assert!((up - Vector3::z()).amax() < 1e-9, "{up}");
    }
}
