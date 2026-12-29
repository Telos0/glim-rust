//! Compares every file in `golden/data/imu` with this crate. The files hold the output of GTSAM and
//! GLIM. Run with `--nocapture` to see the worst error of each file.
//!
//! Errors are relative to the largest entry of each matrix.

use std::collections::BTreeMap;

use glim_golden::{load_f64, load_i64, load_matrices, load_vectors};
use glim_imu::*;
use glim_lie::Pose3;
use nalgebra::SMatrix;

/// A few units in the last place. Looser tolerances are explained where they are defined.
const TOL: f64 = 4e-15;
/// The poses A and B are up to 3.05 rad apart, where `log` amplifies rounding by 1/sin²θ = 120.
const LOG_TOL: f64 = 2e-13;
/// The residual is a difference of about 0.1 or less between positions and velocities of about 10, so
/// it loses two digits. The same absolute error ends up in the right-hand side and the cost.
const DIFFERENCE_TOL: f64 = 2e-13;
/// Whitening inverts and factorizes the covariance, whose entries are correlated and span several
/// orders of magnitude. That costs another digit.
const WHITENING_TOL: f64 = 3e-14;

/// Collects the worst error per quantity over all test cases.
#[derive(Default)]
struct Report(BTreeMap<String, f64>);

impl Report {
    fn check<const R: usize, const C: usize>(
        &mut self,
        name: &str,
        tolerance: f64,
        actual: &SMatrix<f64, R, C>,
        expected: &SMatrix<f64, R, C>,
    ) {
        let scale = expected.amax();
        let difference = actual - expected;
        let error = difference.amax() / scale;
        // Not `error <= tolerance`: amax() ignores NaN.
        assert!(
            difference.iter().all(|d| d.abs() <= tolerance * scale),
            "{name}: relative error {error:e}\nexpected {expected}actual {actual}"
        );
        let worst = self.0.entry(name.to_string()).or_default();
        *worst = worst.max(error);
    }
}

impl Drop for Report {
    fn drop(&mut self) {
        for (name, worst) in &self.0 {
            println!("{name:<28} worst {worst:.1e}");
        }
    }
}

/// The files of one directory of `golden/data/imu`.
struct Dir(String);

impl Dir {
    fn path(&self, file: &str) -> String {
        format!("imu/{}/{file}.npy", self.0)
    }
    fn matrices<const R: usize, const C: usize>(&self, file: &str) -> Vec<SMatrix<f64, R, C>> {
        load_matrices(&self.path(file))
    }
    fn vectors<const N: usize>(&self, file: &str) -> Vec<SMatrix<f64, N, 1>> {
        load_vectors(&self.path(file))
    }
    fn scalars(&self, file: &str) -> Vec<f64> {
        load_f64(&self.path(file)).data
    }
    fn integers(&self, file: &str) -> Vec<usize> {
        let data = load_i64(&self.path(file)).data;
        data.into_iter().map(|i| i as usize).collect()
    }
    fn poses(&self, file: &str) -> Vec<Pose3> {
        self.matrices(file).iter().map(Pose3::from_matrix).collect()
    }

    // Files with a single entry
    fn matrix<const R: usize, const C: usize>(&self, file: &str) -> SMatrix<f64, R, C> {
        single(self.matrices(file))
    }
    fn vector<const N: usize>(&self, file: &str) -> SMatrix<f64, N, 1> {
        single(self.vectors(file))
    }
    fn scalar(&self, file: &str) -> f64 {
        single(self.scalars(file))
    }
    fn pose(&self, file: &str) -> Pose3 {
        single(self.poses(file))
    }
}

fn single<T>(values: Vec<T>) -> T {
    assert_eq!(values.len(), 1);
    values.into_iter().next().unwrap()
}

/// One recorded sequence with its inputs.
struct Sequence {
    dir: Dir,
    integrator: ImuIntegrator,
    start: f64,
    end: f64,
    bias_hat: ImuBias,
    bias: ImuBias,
    state_i: NavState,
}

fn sequences() -> impl Iterator<Item = Sequence> {
    (0..8).map(|i| {
        let dir = Dir(format!("seq{i}"));
        let mut integrator = ImuIntegrator::new(ImuNoise {
            accelerometer: 0.05,
            gyroscope: 0.02,
            integration: 0.001,
        });
        for row in dir.vectors::<7>("imu") {
            integrator.insert(ImuSample {
                stamp: row[0],
                acceleration: row.fixed_rows::<3>(1).into(),
                angular_velocity: row.fixed_rows::<3>(4).into(),
            });
        }
        let start_end = dir.scalars("start_end");
        Sequence {
            integrator,
            start: start_end[0],
            end: start_end[1],
            bias_hat: ImuBias::from_vector(&dir.vector("bias_hat")),
            bias: ImuBias::from_vector(&dir.vector("bias")),
            state_i: NavState::new(&dir.pose("pose_i"), &dir.vector("vel_i")),
            dir,
        }
    })
}

impl Sequence {
    fn preintegrate(&self) -> PreintegratedImu {
        self.integrator
            .integrate(self.start, self.end, &self.bias_hat)
            .preintegrated
    }
}

#[test]
fn nav_state() {
    let dir = Dir("steps".into());
    let states = |pose: &str, velocity: &str| -> Vec<NavState> {
        let velocities = dir.vectors::<3>(velocity);
        let poses = dir.poses(pose);
        poses
            .iter()
            .zip(&velocities)
            .map(|(p, v)| NavState::new(p, v))
            .collect()
    };
    let a = states("a_pose", "a_vel");
    let b = states("b_pose", "b_vel");
    let retracted = states("retract_pose", "retract_vel");
    let xi = dir.vectors::<9>("xi");
    let retract_jstate = dir.matrices("retract_jstate");
    let retract_jxi = dir.matrices("retract_jxi");
    let local = dir.vectors("local_a_b");
    let local_ja = dir.matrices("local_ja");
    let local_jb = dir.matrices("local_jb");

    let mut report = Report::default();
    for i in 0..a.len() {
        let (state, j_state, j_xi) = a[i].retract_with_jacobians(&xi[i]);
        let (actual, expected) = (state.pose().to_matrix(), retracted[i].pose().to_matrix());
        report.check("retract_pose", TOL, &actual, &expected);
        let (actual, expected) = (state.velocity, retracted[i].velocity);
        report.check("retract_vel", TOL, &actual, &expected);
        report.check("retract_jstate", TOL, &j_state, &retract_jstate[i]);
        report.check("retract_jxi", TOL, &j_xi, &retract_jxi[i]);

        let (xi_ab, j_a, j_b) = a[i].local_coordinates_with_jacobians(&b[i]);
        report.check("local_a_b", LOG_TOL, &xi_ab, &local[i]);
        report.check("local_ja", LOG_TOL, &j_a, &local_ja[i]);
        report.check("local_jb", LOG_TOL, &j_b, &local_jb[i]);
    }
}

#[test]
fn preintegration_step() {
    let dir = Dir("steps".into());
    let zeta = dir.vectors("update_zeta");
    let acc = dir.vectors("update_acc");
    let gyro = dir.vectors("update_gyro");
    let dt = dir.scalars("update_dt");
    let result = dir.vectors("update_result");
    let a = dir.matrices("update_a");
    let b = dir.matrices("update_b");
    let c = dir.matrices("update_c");

    let mut report = Report::default();
    for i in 0..zeta.len() {
        let step = propagate(&zeta[i], &acc[i], &gyro[i], dt[i]);
        report.check("update_result", TOL, &step.delta, &result[i]);
        report.check("update_a", TOL, &step.a, &a[i]);
        report.check("update_b", TOL, &step.b, &b[i]);
        report.check("update_c", TOL, &step.c, &c[i]);
    }
}

#[test]
fn sample_selection() {
    for s in sequences() {
        let found = s.integrator.find(s.start, s.end);
        let expected_samples = s.dir.vectors::<7>("found_imu");
        let expected_dt = s.dir.scalars("found_dt");
        assert_eq!(found.steps.len(), expected_samples.len());
        for (i, (dt, sample)) in found.steps.iter().enumerate() {
            assert_eq!(*dt, expected_dt[i]);
            let mut row = SMatrix::<f64, 7, 1>::zeros();
            row[0] = sample.stamp;
            row.fixed_rows_mut::<3>(1).copy_from(&sample.acceleration);
            row.fixed_rows_mut::<3>(4)
                .copy_from(&sample.angular_velocity);
            assert_eq!(row, expected_samples[i]);
        }

        let integration = s.integrator.integrate(s.start, s.end, &s.bias_hat);
        let prediction = s
            .integrator
            .predict_poses(s.start, s.end, &s.state_i, &s.bias);
        assert_eq!(
            vec![
                prediction.cursor,
                integration.cursor,
                integration.num_samples
            ],
            s.dir.integers("cursor_poses_cursor_num_integrated")
        );
        assert_eq!(found.cursor, integration.cursor);
    }
}

#[test]
fn preintegration() {
    let mut report = Report::default();
    for s in sequences() {
        let pim = s.preintegrate();
        assert_eq!(pim.delta_time(), s.dir.scalar("pim_delta_t"));
        report.check(
            "pim_preintegrated",
            TOL,
            pim.delta(),
            &s.dir.vector("pim_preintegrated"),
        );
        let j = pim.bias_jacobian();
        report.check(
            "pim_h_bias_acc",
            TOL,
            &j.fixed_columns::<3>(0).into(),
            &s.dir.matrix::<9, 3>("pim_h_bias_acc"),
        );
        report.check(
            "pim_h_bias_gyro",
            TOL,
            &j.fixed_columns::<3>(3).into(),
            &s.dir.matrix::<9, 3>("pim_h_bias_gyro"),
        );

        // The variances span orders of magnitude, so compare the correlations Σ_ij / (σ_i σ_j).
        let expected = s.dir.matrix::<9, 9>("pim_cov");
        let inv_sigmas = Matrix9::from_diagonal(&expected.diagonal().map(|v| 1.0 / v.sqrt()));
        report.check(
            "pim_cov (as correlation)",
            TOL,
            &(inv_sigmas * pim.covariance() * inv_sigmas),
            &(inv_sigmas * expected * inv_sigmas),
        );
    }
}

#[test]
fn bias_correction_and_prediction() {
    let mut report = Report::default();
    for s in sequences() {
        let pim = s.preintegrate();
        report.check(
            "bias_corrected",
            TOL,
            &pim.bias_corrected_delta(&s.bias),
            &s.dir.vector("bias_corrected"),
        );
        report.check(
            "bias_corrected_jbias",
            TOL,
            pim.bias_jacobian(),
            &s.dir.matrix("bias_corrected_jbias"),
        );

        let (state, j_state, j_bias) = pim.predict_with_jacobians(&s.state_i, &s.bias);
        assert_eq!(state, pim.predict(&s.state_i, &s.bias));
        report.check(
            "predict_pose",
            TOL,
            &state.pose().to_matrix(),
            &s.dir.matrix("predict_pose"),
        );
        report.check(
            "predict_vel",
            TOL,
            &state.velocity,
            &s.dir.vector("predict_vel"),
        );
        report.check(
            "predict_jstate",
            TOL,
            &j_state,
            &s.dir.matrix("predict_jstate"),
        );
        report.check(
            "predict_jbias",
            TOL,
            &j_bias,
            &s.dir.matrix("predict_jbias"),
        );
    }
}

#[test]
fn residual() {
    let mut report = Report::default();
    for s in sequences() {
        let residual = ImuResidual::new(s.preintegrate());
        let (pose_i, velocity_i) = (s.state_i.pose(), s.state_i.velocity);
        let (pose_j, velocity_j) = (s.dir.pose("pose_j"), s.dir.vector("vel_j"));

        let l = residual.linearize(&pose_i, &velocity_i, &pose_j, &velocity_j, &s.bias);
        assert_eq!(
            l.error,
            residual.error(&pose_i, &velocity_i, &pose_j, &velocity_j, &s.bias)
        );
        report.check(
            "factor_error_vector",
            DIFFERENCE_TOL,
            &l.error,
            &s.dir.vector("factor_error_vector"),
        );
        report.check(
            "factor_j_pose_i",
            TOL,
            &l.j_pose_i,
            &s.dir.matrix("factor_j_pose_i"),
        );
        report.check(
            "factor_j_vel_i",
            TOL,
            &l.j_velocity_i,
            &s.dir.matrix("factor_j_vel_i"),
        );
        report.check(
            "factor_j_pose_j",
            TOL,
            &l.j_pose_j,
            &s.dir.matrix("factor_j_pose_j"),
        );
        report.check(
            "factor_j_vel_j",
            TOL,
            &l.j_velocity_j,
            &s.dir.matrix("factor_j_vel_j"),
        );
        report.check(
            "factor_j_bias",
            TOL,
            &l.j_bias,
            &s.dir.matrix("factor_j_bias"),
        );

        let whitened = residual.whiten(&l);
        let error = SMatrix::<f64, 1, 1>::new(0.5 * whitened.error.norm_squared());
        let expected = SMatrix::<f64, 1, 1>::new(s.dir.scalar("factor_error"));
        report.check("factor_error", DIFFERENCE_TOL, &error, &expected);

        // [A b] with the columns pose_i, vel_i, pose_j, vel_j, bias, -error
        let expected = s.dir.matrix::<9, 25>("factor_augmented_jacobian");
        let w = &whitened;
        report.check(
            "whitened_error",
            DIFFERENCE_TOL,
            &-w.error,
            &columns(&expected, 24),
        );
        report.check(
            "whitened_j_pose_i",
            WHITENING_TOL,
            &w.j_pose_i,
            &columns(&expected, 0),
        );
        report.check(
            "whitened_j_vel_i",
            WHITENING_TOL,
            &w.j_velocity_i,
            &columns(&expected, 6),
        );
        report.check(
            "whitened_j_pose_j",
            WHITENING_TOL,
            &w.j_pose_j,
            &columns(&expected, 9),
        );
        report.check(
            "whitened_j_vel_j",
            WHITENING_TOL,
            &w.j_velocity_j,
            &columns(&expected, 15),
        );
        report.check(
            "whitened_j_bias",
            WHITENING_TOL,
            &w.j_bias,
            &columns(&expected, 18),
        );
    }
}

/// The `C` columns starting at `first`
fn columns<const C: usize>(m: &SMatrix<f64, 9, 25>, first: usize) -> SMatrix<f64, 9, C> {
    m.fixed_columns::<C>(first).into()
}

#[test]
fn pose_prediction() {
    let mut report = Report::default();
    for s in sequences() {
        let predicted = s
            .integrator
            .predict_poses(s.start, s.end, &s.state_i, &s.bias);
        assert_eq!(predicted.times, s.dir.scalars("pred_times"));
        let expected = s.dir.matrices::<4, 4>("pred_poses");
        assert_eq!(predicted.poses.len(), expected.len());
        for (pose, expected) in predicted.poses.iter().zip(&expected) {
            report.check("pred_poses", TOL, &pose.to_matrix(), expected);
        }
    }
}

#[test]
fn deskewing() {
    let mut report = Report::default();
    for s in sequences() {
        let t_imu_lidar = Pose3::from_matrix(&s.dir.matrix::<4, 4>("deskew_t_imu_lidar"));
        let times = s.dir.scalars("deskew_times");
        let points = s.dir.vectors::<3>("deskew_points");

        let actual = deskew_with_imu_poses(
            &t_imu_lidar,
            &s.dir.scalars("pred_times"),
            &s.dir.poses("pred_poses"),
            s.dir.scalar("deskew_stamp"),
            &times,
            &points,
        );
        let expected = s.dir.vectors::<3>("deskewed_imu_poses");
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(&expected) {
            report.check("deskewed_imu_poses", TOL, a, e);
        }

        let actual = deskew_with_constant_velocity(
            &t_imu_lidar,
            &s.dir.vector("deskew_linear_vel"),
            &s.dir.vector("deskew_angular_vel"),
            &times,
            &points,
        );
        let expected = s.dir.vectors::<3>("deskewed_const_vel");
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(&expected) {
            report.check("deskewed_const_vel", TOL, a, e);
        }
    }
}
