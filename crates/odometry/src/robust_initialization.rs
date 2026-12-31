// Derived from glim (robust_initial_state_estimation.cpp, robust_initial_state_estimation_odom.cpp,
// robust_initial_state_estimation_estimate.cpp), MIT License.
// Copyright (c) 2024 koide3

use std::sync::Arc;

use glim_graph::factors::Prior;
use glim_graph::{
    Factor, FactorGraph, GaussianFactor, JacobianFactor, Key, LevenbergMarquardt, NoiseModel,
    Values,
};
use glim_imu::{
    ImuBias, ImuIntegrator, ImuNoise, ImuSample, Integration, NavState, deskew_with_imu_poses,
};
use glim_lie::{Pose3, so3};
use glim_points::{IVox, estimate_covariances};
use glim_preprocess::PreprocessedFrame;
use nalgebra::{Matrix3, Quaternion, RowVector3, UnitQuaternion, Vector1, Vector3};

use crate::{GicpFactor, InitialState};

/// m/s²
const GRAVITY_NORM: f64 = 9.81;

/// Names of the variables of the linear system. The order is that of `B(0)`, `G(0)` and `V(i)` in C++.
const ACC_BIAS: Key = 0;
const GRAVITY: Key = 1;
fn velocity(i: usize) -> Key {
    2 + i as Key
}

/// Estimates gravity, velocity and IMU bias while the sensor may be moving.
/// GLIM: `RobustInitialStateEstimation`, `initialization_mode = "ROBUST"`.
///
/// The accelerometer measures gravity plus acceleration, and can not tell one from the other. The LiDAR
/// can: it sees how the sensor moves, but not where down is. So:
///
/// 1. [`Self::insert_frame`]: LiDAR odometry. Its frame, `odom`, is that of the first scan.
/// 2. [`Self::estimate_gyro_bias`]: from the rotations between scans.
/// 3. [`Self::estimate_linear_system`]: gravity, velocities and accelerometer bias from the translations.
/// 4. [`Self::initial_state`]: turn `odom` so that gravity points down.
///
/// C++ can refine the result with a nonlinear optimization, but nothing in GLIM turns that on, and
/// according to its comments it may make the result worse. It is left out here.
#[derive(Clone)]
pub struct RobustInitialization {
    t_lidar_imu: Pose3,
    window_size: f64,
    imu: ImuIntegrator,
    /// All scans so far, in the frame `odom`.
    target: Arc<IVox>,
    odometry: Vec<(f64, Pose3)>,
}

/// Solution of the linear system, in the frame `odom`.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearSolution {
    pub gravity: Vector3<f64>,
    pub acc_bias: Vector3<f64>,
    /// Velocity of the IMU at each scan.
    pub velocities: Vec<Vector3<f64>>,
}

impl RobustInitialization {
    /// `window_size` is `initialization_window_size`: seconds of data to use. It is 1 in GLIM's GPU preset
    /// and 3 in the CPU preset.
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

    /// Finds the pose of a scan by registration against all previous ones. The IMU data has to reach until
    /// the end of the scan. GLIM: `update_odom`.
    ///
    /// Uses only the gyroscope, whose bias changes little over the time of a few scans. The accelerometer
    /// is useless before the direction of gravity is known.
    pub fn insert_frame(&mut self, frame: &PreprocessedFrame) {
        if frame.points.len() < 50 {
            return;
        }

        // Deskew with the rotation only.
        let (at_rest, no_bias) = (
            NavState::new(&Pose3::identity(), &Vector3::zeros()),
            no_bias(),
        );
        let mut predicted =
            self.imu
                .predict_poses(frame.stamp, frame.scan_end_time, &at_rest, &no_bias);
        for pose in &mut predicted.poses {
            pose.translation = Vector3::zeros();
        }
        let points = deskew_with_imu_poses(
            &self.t_lidar_imu.inverse(),
            &predicted.times,
            &predicted.poses,
            frame.stamp,
            &frame.times,
            &frame.points,
        );
        let (_, covs) = estimate_covariances(&points, &frame.neighbors);
        let predicted = (!self.odometry.is_empty()).then(|| self.predict_pose(frame.stamp));
        let t_odom_lidar = add_scan(&mut self.target, predicted, points, covs);
        self.odometry.push((frame.stamp, t_odom_lidar));
    }

    /// The pose at the next scan: the rotation from the gyroscope, the translation from the velocity
    /// between the last two scans.
    fn predict_pose(&self, stamp: f64) -> Pose3 {
        let (last_stamp, last) = self.odometry[self.odometry.len() - 1];

        let last_imu = NavState::new(&last.compose(&self.t_lidar_imu), &Vector3::zeros());
        let integration = self.imu.integrate(last_stamp, stamp, &no_bias());
        let predicted = integration.preintegrated.predict(&last_imu, &no_bias());
        let rotation = predicted.rotation * self.t_lidar_imu.rotation.transpose();

        let mut translation = last.translation;
        if let [.., (stamp0, pose0), (stamp1, pose1)] = &self.odometry[..] {
            let dt = stamp1 - stamp0;
            if dt > 1e-3 {
                let v = (pose1.translation - pose0.translation) / dt;
                translation += v * (stamp - stamp1);
            }
        }
        Pose3::new(rotation, translation)
    }

    /// `None` until the scans span the window and there are at least 6 of them.
    pub fn initial_state(&self) -> Option<InitialState> {
        let (first_stamp, _) = self.odometry.first()?;
        let (stamp, t_odom_lidar) = self.odometry.last()?;
        if stamp - first_stamp < self.window_size || self.imu.samples().is_empty() {
            return None;
        }

        let gyro_bias = self.estimate_gyro_bias();
        let [_, solution] = self.estimate_linear_system(&gyro_bias)?;

        let r_world_odom = rotation_between(&solution.gravity.normalize(), &-Vector3::z());
        let t_world_odom = Pose3::new(r_world_odom, Vector3::zeros());
        let v_odom_imu = solution.velocities[solution.velocities.len() - 1];
        Some(InitialState {
            stamp: *stamp,
            t_world_imu: t_world_odom.compose(&t_odom_lidar.compose(&self.t_lidar_imu)),
            v_world_imu: r_world_odom * v_odom_imu,
            imu_bias: ImuBias::new(solution.acc_bias, gyro_bias),
        })
    }

    /// Between two scans, for each pair of consecutive ones: `T_odom_imu` at both, the time between them,
    /// and the IMU data integrated with the given bias of the gyroscope.
    fn intervals(&self, gyro_bias: Vector3<f64>) -> impl Iterator<Item = Interval> {
        let bias = ImuBias::new(Vector3::zeros(), gyro_bias);
        self.odometry.windows(2).map(move |pair| {
            let [(stamp0, t_odom_lidar0), (stamp1, t_odom_lidar1)] = pair else {
                unreachable!()
            };
            Interval {
                pose0: t_odom_lidar0.compose(&self.t_lidar_imu),
                pose1: t_odom_lidar1.compose(&self.t_lidar_imu),
                dt: stamp1 - stamp0,
                imu: self.imu.integrate(*stamp0, *stamp1, &bias),
            }
        })
    }

    /// The bias with which the integrated angular velocity fits best to the rotations of the odometry.
    pub fn estimate_gyro_bias(&self) -> Vector3<f64> {
        let mut graph = FactorGraph::new();
        for interval in self.intervals(Vector3::zeros()) {
            let preintegrated = &interval.imu.preintegrated;
            let covariance = match interval.imu.num_samples {
                0 | 1 => Matrix3::identity(),
                _ => preintegrated.covariance().fixed_view::<3, 3>(0, 0).into(),
            };
            graph.add(RotationBiasFactor {
                key: [0],
                integrated: so3::exp(&preintegrated.delta().fixed_rows::<3>(0).into()),
                measured: interval.pose0.rotation.transpose() * interval.pose1.rotation,
                bias_jacobian: preintegrated
                    .bias_jacobian()
                    .fixed_view::<3, 3>(0, 3)
                    .into(),
                noise: NoiseModel::gaussian_covariance(covariance.as_view())
                    .expect("covariances are positive definite"),
            });
        }
        let mut values = Values::new();
        values.insert(0, Vector3::zeros());
        *optimize(&mut graph, values).vector3(0)
    }

    /// With the rotations known, the motion between two scans is linear in the gravity `g`, the bias of the
    /// accelerometer `b` and the velocities `v`:
    ///
    /// ```text
    /// p1 = p0 + dt v0 + ½ dt² g + R0 (Δp + H_p b)
    /// v1 = v0 + dt g + R0 (Δv + H_v b)
    /// ```
    ///
    /// Returns the solution of this system, and that with the additional condition `|g| = 9.81`, which GLIM
    /// uses. `None` for fewer than 6 scans.
    ///
    /// `b` stays practically zero (below 1e-6 m/s² in the test data). The prior pulls it
    /// to zero with a standard deviation of 0.01 m/s², while the positions have one of 1 m and could only
    /// contradict it with an error of that size.
    pub fn estimate_linear_system(&self, gyro_bias: &Vector3<f64>) -> Option<[LinearSolution; 2]> {
        if self.odometry.len() < 6 {
            return None;
        }

        let mut graph = FactorGraph::new();
        let bias_noise = NoiseModel::isotropic_sigma(3, 0.01);
        graph.add(Prior::new(ACC_BIAS, Vector3::zeros(), bias_noise));
        let one = Matrix3::identity();
        for (i, interval) in self.intervals(*gyro_bias).enumerate() {
            let Interval {
                pose0,
                pose1,
                dt,
                imu,
            } = interval;
            let (delta, jacobian) = (imu.preintegrated.delta(), imu.preintegrated.bias_jacobian());
            let (r0, v0, v1) = (pose0.rotation, velocity(i), velocity(i + 1));
            graph.add(LinearFactor {
                keys: vec![GRAVITY, ACC_BIAS, v0],
                jacobians: vec![
                    0.5 * dt * dt * one,
                    r0 * jacobian.fixed_view::<3, 3>(3, 0),
                    dt * one,
                ],
                constant: pose0.translation + r0 * delta.fixed_rows::<3>(3) - pose1.translation,
                noise: NoiseModel::isotropic_sigma(3, 1.0),
            });
            graph.add(LinearFactor {
                keys: vec![GRAVITY, ACC_BIAS, v0, v1],
                jacobians: vec![dt * one, r0 * jacobian.fixed_view::<3, 3>(6, 0), one, -one],
                constant: r0 * delta.fixed_rows::<3>(6),
                noise: NoiseModel::isotropic_sigma(3, 1e-3),
            });
        }

        let num_scans = self.odometry.len();
        let mut initial = Values::new();
        for key in [ACC_BIAS, GRAVITY]
            .into_iter()
            .chain((0..num_scans).map(velocity))
        {
            initial.insert(key, Vector3::zeros());
        }
        let unconstrained = optimize(&mut graph, initial);
        graph.add(NormFactor {
            key: [GRAVITY],
            norm: GRAVITY_NORM,
            noise: NoiseModel::isotropic_sigma(1, 1e-3),
        });
        let constrained = optimize(&mut graph, unconstrained.clone());

        Some([unconstrained, constrained].map(|values| {
            LinearSolution {
                gravity: *values.vector3(GRAVITY),
                acc_bias: *values.vector3(ACC_BIAS),
                velocities: (0..num_scans)
                    .map(|i| *values.vector3(velocity(i)))
                    .collect(),
            }
        }))
    }
}

/// Finds the pose of a scan by registration against `target`, all previous scans, and adds it to them.
/// `predicted` is where to start from, `None` for the first scan. Its pose is the identity.
pub(crate) fn add_scan(
    target: &mut Arc<IVox>,
    predicted: Option<Pose3>,
    points: Vec<Vector3<f64>>,
    covs: Vec<Matrix3<f64>>,
) -> Pose3 {
    let (points, covs) = (Arc::new(points), Arc::new(covs));
    let mut t_target_scan = Pose3::identity();
    if let Some(predicted) = predicted {
        let mut values = Values::new();
        values.insert(0, predicted);
        let mut graph = FactorGraph::new();
        graph.add(GicpFactor::new(
            0,
            target.clone(),
            points.clone(),
            covs.clone(),
            1.0,
        ));
        let mut optimizer = LevenbergMarquardt {
            max_iterations: 10,
            ..Default::default()
        };
        t_target_scan = *optimizer.optimize(&mut graph, values).pose3(0);
    }

    let r = &t_target_scan.rotation;
    let points: Vec<_> = points
        .iter()
        .map(|p| t_target_scan.transform_from(p))
        .collect();
    let covs: Vec<_> = covs.iter().map(|c| r * c * r.transpose()).collect();
    // The graph is gone, so this is the only reference and nothing is copied.
    Arc::make_mut(target).insert(&points, &covs);
    t_target_scan
}

struct Interval {
    pose0: Pose3,
    pose1: Pose3,
    dt: f64,
    imu: Integration,
}

pub(crate) fn no_bias() -> ImuBias {
    ImuBias::new(Vector3::zeros(), Vector3::zeros())
}

/// C++ uses the optimizer of GTSAM here and that of gtsam_points for the registration. They differ in when
/// they stop: this one always takes a second iteration, GTSAM's stops if the first one improved the
/// cost by less than 1e-5.
fn optimize(graph: &mut FactorGraph, initial: Values) -> Values {
    LevenbergMarquardt::default().optimize(graph, initial)
}

/// The shortest rotation from the unit vector `a` to `b`. Eigen: `Quaternion::FromTwoVectors`.
///
/// Half of the rotation goes from `a` to `a + b`, so `w = cos(θ/2) = |a + b| / 2`.
pub(crate) fn rotation_between(a: &Vector3<f64>, b: &Vector3<f64>) -> Matrix3<f64> {
    let s = (2.0 * (1.0 + a.dot(b))).sqrt();
    let quaternion = Quaternion::from_parts(s / 2.0, a.cross(b) / s);
    UnitQuaternion::new_unchecked(quaternion)
        .to_rotation_matrix()
        .into_inner()
}

/// `e = Log(measuredᵀ integrated Exp(H b))` for the gyroscope bias `b`
#[derive(Clone)]
struct RotationBiasFactor {
    key: [Key; 1],
    integrated: Matrix3<f64>,
    measured: Matrix3<f64>,
    /// `H`
    bias_jacobian: Matrix3<f64>,
    noise: NoiseModel,
}

impl RotationBiasFactor {
    fn error_vector(&self, values: &Values) -> Vector3<f64> {
        let correction = so3::exp(&(self.bias_jacobian * values.vector3(self.key[0])));
        so3::log(&(self.measured.transpose() * (self.integrated * correction)))
    }
}

impl Factor for RotationBiasFactor {
    fn keys(&self) -> &[Key] {
        &self.key
    }

    fn error(&self, values: &Values) -> f64 {
        self.noise.loss(self.error_vector(values).as_view())
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        let e = self.error_vector(values);
        let correction = self.bias_jacobian * values.vector3(self.key[0]);
        let j = so3::log_jacobian(&e) * so3::exp_jacobian(&correction) * self.bias_jacobian;
        JacobianFactor::new(&[(self.key[0], j.as_view())], e.as_view(), &self.noise).into()
    }
}

/// `e = Σ J_i x_i + constant`. C++: `LinearPositionFactor` and `LinearVelocityFactor`.
#[derive(Clone)]
struct LinearFactor {
    keys: Vec<Key>,
    jacobians: Vec<Matrix3<f64>>,
    constant: Vector3<f64>,
    noise: NoiseModel,
}

impl LinearFactor {
    fn error_vector(&self, values: &Values) -> Vector3<f64> {
        let terms = self.keys.iter().zip(&self.jacobians);
        terms.fold(self.constant, |e, (&key, j)| e + j * values.vector3(key))
    }
}

impl Factor for LinearFactor {
    fn keys(&self) -> &[Key] {
        &self.keys
    }

    fn error(&self, values: &Values) -> f64 {
        self.noise.loss(self.error_vector(values).as_view())
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        let jacobians = self.keys.iter().zip(&self.jacobians);
        let jacobians: Vec<_> = jacobians.map(|(&key, j)| (key, j.as_view())).collect();
        let e = self.error_vector(values);
        JacobianFactor::new(&jacobians, e.as_view(), &self.noise).into()
    }
}

/// `e = |x| - norm`. C++: `VectorNormFactor`.
#[derive(Clone)]
struct NormFactor {
    key: [Key; 1],
    norm: f64,
    noise: NoiseModel,
}

impl Factor for NormFactor {
    fn keys(&self) -> &[Key] {
        &self.key
    }

    fn error(&self, values: &Values) -> f64 {
        let e = Vector1::new(values.vector3(self.key[0]).norm() - self.norm);
        self.noise.loss(e.as_view())
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        let x = values.vector3(self.key[0]);
        let e = Vector1::new(x.norm() - self.norm);
        // The direction of a zero vector is undefined.
        let j = match x.norm() {
            norm if norm < 1e-6 => RowVector3::zeros(),
            norm => x.transpose() / norm,
        };
        JacobianFactor::new(&[(self.key[0], j.as_view())], e.as_view(), &self.noise).into()
    }
}
