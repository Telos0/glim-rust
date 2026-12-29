//! Checks the math without the C++ data: Jacobians against numerical differentiation, integration
//! and deskewing against motions with a known closed form.

use glim_imu::*;
use glim_lie::{Pose3, so3};
use nalgebra::{Matrix3, SMatrix, SVector, Vector3, Vector6};

const NOISE: ImuNoise = ImuNoise {
    accelerometer: 0.05,
    gyroscope: 0.02,
    integration: 0.001,
};

/// Central differences at zero of `f(d)`, the change of a result caused by the perturbation `d`.
fn differentiate<const R: usize, const C: usize>(
    f: impl Fn(&SVector<f64, C>) -> SVector<f64, R>,
) -> SMatrix<f64, R, C> {
    const H: f64 = 1e-5;
    let mut jacobian = SMatrix::<f64, R, C>::zeros();
    for i in 0..C {
        let mut d = SVector::<f64, C>::zeros();
        d[i] = H;
        jacobian.set_column(i, &((f(&d) - f(&-d)) / (2.0 * H)));
    }
    jacobian
}

/// Truncation costs about H² = 1e-10 times the third derivative, rounding about 1e-15 / H = 1e-10.
const TOL: f64 = 2e-9;

fn assert_close<const R: usize, const C: usize>(
    actual: &SMatrix<f64, R, C>,
    expected: &SMatrix<f64, R, C>,
    tolerance: f64,
) {
    assert!(
        (actual - expected).iter().all(|d| d.abs() <= tolerance),
        "error {:e}\nactual {actual}expected {expected}",
        (actual - expected).amax()
    );
}

fn vector9(r: [f64; 3], p: [f64; 3], v: [f64; 3]) -> Vector9 {
    Vector9::from_iterator(r.into_iter().chain(p).chain(v))
}

fn state(r: [f64; 3], p: [f64; 3], v: [f64; 3]) -> NavState {
    NavState {
        rotation: so3::exp(&r.into()),
        position: p.into(),
        velocity: v.into(),
    }
}

fn add_bias(bias: &ImuBias, d: &Vector6<f64>) -> ImuBias {
    ImuBias::from_vector(&(bias.to_vector() + d))
}

/// Preintegrates half a second of a motion that excites all axes.
fn preintegrate(bias_hat: &ImuBias) -> PreintegratedImu {
    let mut pim = PreintegratedImu::new(NOISE, *bias_hat);
    for i in 0..100 {
        let s = 0.08 * i as f64;
        let acceleration = Vector3::new(2.0 * s.sin(), 1.0 - s.cos(), 9.81 + (2.0 * s).sin());
        let angular_velocity = Vector3::new(s.cos(), 0.8 * s.sin(), 1.5 - 0.1 * s);
        pim.integrate(&acceleration, &angular_velocity, 0.005);
    }
    pim
}

fn biases() -> (ImuBias, ImuBias) {
    let bias_hat = ImuBias::new(
        Vector3::new(0.1, -0.2, 0.05),
        Vector3::new(0.01, 0.02, -0.01),
    );
    let d = Vector6::new(0.03, 0.02, -0.04, 0.002, -0.003, 0.001);
    (bias_hat, add_bias(&bias_hat, &d))
}

#[test]
fn nav_state_jacobians() {
    let a = state([0.5, -0.8, 1.1], [3.0, -2.0, 1.0], [1.0, 2.0, -0.5]);
    let b = state([-0.3, 0.2, 0.9], [2.0, 1.0, 4.0], [-1.0, 0.5, 2.0]);
    for scale in [0.0, 1e-4, 1.0] {
        let d = scale * vector9([0.4, 1.0, -0.7], [2.0, -1.0, 0.5], [0.3, 0.8, -2.0]);
        let (result, j_state, j_d) = a.retract_with_jacobians(&d);
        assert_eq!(result, a.retract(&d));
        assert_close(&a.local_coordinates(&result), &d, 1e-14);
        assert_close(
            &j_state,
            &differentiate(|x| result.local_coordinates(&a.retract(x).retract(&d))),
            TOL,
        );
        assert_close(
            &j_d,
            &differentiate(|x| result.local_coordinates(&a.retract(&(d + x)))),
            TOL,
        );
    }

    let (local, j_a, j_b) = a.local_coordinates_with_jacobians(&b);
    assert_eq!(local, a.local_coordinates(&b));
    assert_close(
        &j_a,
        &differentiate(|x| a.retract(x).local_coordinates(&b)),
        TOL,
    );
    assert_close(
        &j_b,
        &differentiate(|x| a.local_coordinates(&b.retract(x))),
        TOL,
    );
}

/// `dt = 1` instead of 5 ms, so that no block of the Jacobians is hidden by a small factor.
#[test]
fn propagation_jacobians() {
    let (acc, gyro, dt) = (
        Vector3::new(1.0, -2.0, 9.0),
        Vector3::new(0.5, 1.5, -1.0),
        1.0,
    );
    // Both sides of the Taylor threshold of glim-lie (1e-3), and a large rotation
    for angle in [0.0, 0.9e-3, 1.1e-3, 0.5, 2.5] {
        let theta: Vector3<f64> = angle * Vector3::new(0.48, -0.6, 0.64);
        let delta = vector9(theta.into(), [1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]);
        let step = propagate(&delta, &acc, &gyro, dt);
        // The entries reach 10, and Jr⁻¹ curves more strongly at 2.5 rad.
        let tolerance = 1e-8;
        assert_close(
            &step.a,
            &differentiate(|x| propagate(&(delta + x), &acc, &gyro, dt).delta),
            tolerance,
        );
        assert_close(
            &step.b,
            &differentiate(|x| propagate(&delta, &(acc + x), &gyro, dt).delta),
            tolerance,
        );
        assert_close(
            &step.c,
            &differentiate(|x| propagate(&delta, &acc, &(gyro + x), dt).delta),
            tolerance,
        );
    }
}

/// The accumulated bias Jacobian is the derivative of the whole integration, not only of one step.
#[test]
fn bias_jacobian_of_the_integration() {
    let (bias_hat, _) = biases();
    let numerical = differentiate(|x| *preintegrate(&add_bias(&bias_hat, x)).delta());
    assert_close(preintegrate(&bias_hat).bias_jacobian(), &numerical, TOL);
}

#[test]
fn prediction_jacobians() {
    let (bias_hat, bias) = biases();
    let pim = preintegrate(&bias_hat);
    let start = state([0.5, -0.8, 1.1], [3.0, -2.0, 1.0], [1.0, 2.0, -0.5]);

    let (end, j_state, j_bias) = pim.predict_with_jacobians(&start, &bias);
    assert_close(
        &j_state,
        &differentiate(|x| end.local_coordinates(&pim.predict(&start.retract(x), &bias))),
        TOL,
    );
    assert_close(
        &j_bias,
        &differentiate(|x| end.local_coordinates(&pim.predict(&start, &add_bias(&bias, x)))),
        TOL,
    );
}

#[test]
fn residual_jacobians() {
    let (bias_hat, bias) = biases();
    let residual = ImuResidual::new(preintegrate(&bias_hat));
    let start = state([0.5, -0.8, 1.1], [3.0, -2.0, 1.0], [1.0, 2.0, -0.5]);
    let end = residual.preintegrated.predict(&start, &bias);
    let (pose_i, v_i) = (start.pose(), start.velocity);
    let xi = Vector6::new(0.2, -0.1, 0.3, 0.5, -0.4, 0.2);
    let (pose_j, v_j) = (
        end.pose().retract(&xi),
        end.velocity + Vector3::new(0.1, 0.2, -0.3),
    );

    let l = residual.linearize(&pose_i, &v_i, &pose_j, &v_j, &bias);
    let whitened = residual.whiten(&l);

    let check = |whiten: bool| {
        let error = |pose_i: &Pose3,
                     v_i: &Vector3<f64>,
                     pose_j: &Pose3,
                     v_j: &Vector3<f64>,
                     b: &ImuBias| {
            let e = residual.error(pose_i, v_i, pose_j, v_j, b);
            if whiten {
                residual.sqrt_information * e
            } else {
                e
            }
        };
        let (l, tolerance) = if whiten {
            // Whitening multiplies by up to 1/σ, and the numerical error with it.
            (&whitened, TOL * residual.sqrt_information.amax())
        } else {
            (&l, TOL)
        };
        assert_close(&l.error, &error(&pose_i, &v_i, &pose_j, &v_j, &bias), 0.0);
        let numerical = differentiate(|x| error(&pose_i.retract(x), &v_i, &pose_j, &v_j, &bias));
        assert_close(&l.j_pose_i, &numerical, tolerance);
        let numerical = differentiate(|x| error(&pose_i, &(v_i + x), &pose_j, &v_j, &bias));
        assert_close(&l.j_velocity_i, &numerical, tolerance);
        let numerical = differentiate(|x| error(&pose_i, &v_i, &pose_j.retract(x), &v_j, &bias));
        assert_close(&l.j_pose_j, &numerical, tolerance);
        let numerical = differentiate(|x| error(&pose_i, &v_i, &pose_j, &(v_j + x), &bias));
        assert_close(&l.j_velocity_j, &numerical, tolerance);
        let numerical = differentiate(|x| error(&pose_i, &v_i, &pose_j, &v_j, &add_bias(&bias, x)));
        assert_close(&l.j_bias, &numerical, tolerance);
    };
    check(false);
    check(true);

    // Nothing is left if the states agree with the prediction.
    let zero = residual.error(&pose_i, &v_i, &end.pose(), &end.velocity, &bias);
    assert_close(&zero, &Vector9::zeros(), 1e-14);
}

#[test]
fn sqrt_information_inverts_the_covariance() {
    let residual = ImuResidual::new(preintegrate(&ImuBias::default()));
    let w = residual.sqrt_information;
    assert_eq!(w, w.upper_triangle());
    let covariance = residual.preintegrated.covariance();
    assert_close(
        &(w * covariance * w.transpose()),
        &Matrix9::identity(),
        1e-10,
    );
}

/// GTSAM drops correlations below 1e-9. Here `σ_a² dt² / 2` is 2e-9 and 5e-10.
#[test]
fn tiny_correlations_are_dropped() {
    for (dt, is_diagonal) in [(1.3e-3, false), (0.6e-3, true)] {
        let mut pim = PreintegratedImu::new(NOISE, ImuBias::default());
        pim.integrate(&Vector3::new(0.0, 0.0, 9.81), &Vector3::zeros(), dt);
        let w = ImuResidual::new(pim).sqrt_information;
        assert_eq!(w == Matrix9::from_diagonal(&w.diagonal()), is_diagonal);
    }
}

/// Constant acceleration in the world frame while turning at a constant rate about a tilted axis:
/// ```text
/// R(t) = R₀ exp(ω t)    p(t) = p₀ + v₀ t + a t²/2    v(t) = v₀ + a t
/// ```
/// Gravity and the acceleration keep changing their direction in the body frame.
struct Motion {
    start: NavState,
    acceleration: Vector3<f64>,
    angular_velocity: Vector3<f64>,
}

impl Motion {
    fn new() -> Self {
        Self {
            start: state([0.3, -0.2, 0.5], [1.0, 2.0, 3.0], [2.0, -1.0, 0.5]),
            acceleration: Vector3::new(1.0, 0.5, -0.7),
            angular_velocity: Vector3::new(0.4, -0.3, 1.2),
        }
    }

    fn state(&self, t: f64) -> NavState {
        NavState {
            rotation: self.start.rotation * so3::exp(&(t * self.angular_velocity)),
            position: self.start.position
                + t * self.start.velocity
                + 0.5 * t * t * self.acceleration,
            velocity: self.start.velocity + t * self.acceleration,
        }
    }

    /// What an ideal IMU with the bias `bias` measures: `Rᵀ (a - g)` and `ω`.
    fn measure(&self, t: f64, bias: &ImuBias) -> ImuSample {
        ImuSample {
            stamp: t,
            acceleration: self.state(t).rotation.transpose() * (self.acceleration - GRAVITY)
                + bias.accelerometer,
            angular_velocity: self.angular_velocity + bias.gyroscope,
        }
    }
}

/// Error of the predicted state after `DURATION`, as the norms of `[rotation, position, velocity]`.
///
/// `offset` tells when a sample is taken within the step that it stands for: 0 is the start and 1 the
/// end, as in [`ImuIntegrator`].
fn integration_error(rate: usize, offset: f64) -> [f64; 3] {
    let motion = Motion::new();
    let (bias, _) = biases();
    let dt = 1.0 / rate as f64;
    let mut pim = PreintegratedImu::new(NOISE, bias);
    for i in 0..rate * DURATION as usize {
        let sample = motion.measure((i as f64 + offset) * dt, &bias);
        pim.integrate(&sample.acceleration, &sample.angular_velocity, dt);
    }
    let predicted = pim.predict(&motion.start, &bias);
    let error = motion.state(DURATION).local_coordinates(&predicted);
    [0, 3, 6].map(|i| error.fixed_rows::<3>(i).norm())
}

/// seconds
const DURATION: f64 = 2.0;

#[test]
fn integration_reproduces_an_analytic_motion() {
    // A step rotates its sample with the orientation at the start of the step. If the sample was
    // taken at that time, this gives the true acceleration in the world frame, which is constant
    // here. So even 100 Hz leaves nothing but rounding.
    for error in integration_error(100, 0.0) {
        assert!(error < 1e-12, "{error:e}");
    }

    // ImuIntegrator holds samples backwards, so they are taken at the end of the step. By then the
    // body has turned by ω dt, and the acceleration a - g is off by dt |ω × (a - g)|.
    let motion = Motion::new();
    let world_rate = motion.start.rotation * motion.angular_velocity;
    let rate = 1000;
    let acceleration_error =
        world_rate.cross(&(motion.acceleration - GRAVITY)).norm() / rate as f64;
    let [rotation, position, velocity] = integration_error(rate, 1.0);
    println!("samples at the end of the step: {position:.1e} m, {velocity:.1e} m/s");
    assert!(rotation < 1e-12);
    let expected = acceleration_error * DURATION;
    assert!((velocity / expected - 1.0).abs() < 0.01);
    let expected = 0.5 * acceleration_error * DURATION * DURATION;
    assert!((position / expected - 1.0).abs() < 0.01);
}

/// With a changing axis `theta` is no longer parallel to ω, and `Jr⁻¹` matters. Turning by ω₁ and
/// then by ω₂ gives `exp(ω₁) exp(ω₂)`, up to the error of the Euler steps, which is linear in dt.
#[test]
fn integration_of_a_changing_rotation_axis() {
    let rates = [Vector3::new(0.9, 0.2, -0.3), Vector3::new(-0.2, 0.7, 0.8)];
    let error = |steps: usize| {
        let mut pim = PreintegratedImu::new(NOISE, ImuBias::default());
        for rate in &rates {
            for _ in 0..steps {
                pim.integrate(&Vector3::zeros(), rate, 1.0 / steps as f64);
            }
        }
        let theta: Vector3<f64> = pim.delta().fixed_rows::<3>(0).into();
        let expected = so3::exp(&rates[0]) * so3::exp(&rates[1]);
        so3::log(&(expected.transpose() * so3::exp(&theta))).norm()
    };
    let (coarse, fine) = (error(100), error(1000));
    println!("changing axis: {coarse:.1e} rad at 100 Hz, {fine:.1e} rad at 1 kHz");
    assert!(fine < 1e-3);
    assert!((9.5..10.5).contains(&(coarse / fine)));
}

fn integrator(motion: &Motion, rate: f64, duration: f64) -> ImuIntegrator {
    let mut integrator = ImuIntegrator::new(NOISE);
    for i in 0..=(duration * rate) as usize {
        integrator.insert(motion.measure(i as f64 / rate, &ImuBias::default()));
    }
    integrator
}

/// Integrating two intervals in a row, with erased samples in between, equals one integration.
#[test]
fn consecutive_intervals() {
    let motion = Motion::new();
    let mut integrator = integrator(&motion, 200.0, 1.0);
    let bias = ImuBias::default();
    let (t0, t1, t2) = (0.0, 0.5024, 0.9);

    let whole = integrator.integrate(t0, t2, &bias);
    let first = integrator.integrate(t0, t1, &bias);
    assert_eq!((first.num_samples, first.cursor), (100, 101));
    integrator.erase(first.cursor);
    assert_eq!(integrator.samples()[0].stamp, 0.505);
    let second = integrator.integrate(t1, t2, &bias);

    let state = first.preintegrated.predict(&motion.start, &bias);
    let state = second.preintegrated.predict(&state, &bias);
    let expected = whole.preintegrated.predict(&motion.start, &bias);
    // Splitting a step is exact up to the rotation within the step.
    assert_close(&expected.local_coordinates(&state), &Vector9::zeros(), 1e-4);
}

/// The last sample before the interval is still known after it was erased.
#[test]
fn measurements_between_samples() {
    let sample = |stamp: f64| ImuSample {
        stamp,
        acceleration: Vector3::new(10.0 * stamp, 0.0, 9.81),
        angular_velocity: Vector3::new(0.0, stamp, 0.0),
    };
    let mut integrator = ImuIntegrator::new(NOISE);
    assert_eq!(integrator.measurement_at(0.0), None);
    for stamp in [1.0, 2.0, 3.0] {
        integrator.insert(sample(stamp));
    }
    assert_eq!(integrator.measurement_at(0.5), Some(sample(1.0)));
    assert_eq!(integrator.measurement_at(1.25), Some(sample(1.25)));
    assert_eq!(integrator.measurement_at(2.0), Some(sample(2.0)));
    assert_eq!(integrator.measurement_at(3.5), Some(sample(3.0)));
    integrator.erase(2);
    assert_eq!(integrator.measurement_at(2.5), Some(sample(2.5)));
    integrator.erase(0);
    integrator.erase(1);
    assert_eq!(integrator.measurement_at(4.0), Some(sample(3.0)));
}

#[test]
fn gaps_and_empty_queues() {
    let motion = Motion::new();
    let bias = ImuBias::default();
    let empty = ImuIntegrator::new(NOISE);
    assert_eq!(empty.find(0.0, 1.0).steps, []);
    assert_eq!(
        empty.integrate(0.0, 1.0, &bias).preintegrated.delta_time(),
        0.0
    );
    let predicted = empty.predict_poses(0.0, 1.0, &motion.start, &bias);
    assert_eq!(predicted.times, [0.0, 1.0]);
    assert_eq!(predicted.poses, [motion.start.pose(); 2]);

    let integrator = integrator(&motion, 10.0, 1.0);
    let newest = *integrator.samples().back().unwrap();
    // No sample has arrived since the start: the newest one is used, but does not count.
    let found = integrator.find(1.5, 2.0);
    assert_eq!(found.steps, [(0.5, newest)]);
    assert_eq!((found.num_samples, found.cursor), (0, 11));
    // Empty or reversed interval
    assert_eq!(integrator.find(0.5, 0.5).steps, []);
    assert_eq!(integrator.find(0.5, 0.2).steps, []);
}

const T_IMU_LIDAR: ([f64; 3], [f64; 3]) = ([0.1, -0.4, 0.2], [0.1, 0.05, -0.2]);

fn t_imu_lidar() -> Pose3 {
    Pose3::new(so3::exp(&T_IMU_LIDAR.0.into()), T_IMU_LIDAR.1.into())
}

/// A static world seen from a moving LiDAR: the world points, and the same points in the LiDAR frame
/// at `times`, given the pose of the IMU over time.
fn scan(
    times: &[f64],
    t_world_imu: impl Fn(f64) -> Pose3,
) -> (Vec<Vector3<f64>>, Vec<Vector3<f64>>) {
    times
        .iter()
        .enumerate()
        .map(|(i, &time)| {
            let angle = 0.7 * i as f64;
            let world = Vector3::new(20.0 * angle.cos(), 20.0 * angle.sin(), 0.01 * i as f64);
            let t_world_lidar = t_world_imu(time).compose(&t_imu_lidar());
            (world, t_world_lidar.transform_to(&world))
        })
        .unzip()
}

fn worst_distance(a: &[Vector3<f64>], b: &[Vector3<f64>]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0, f64::max)
}

#[test]
fn deskewing_with_imu_poses_restores_a_static_world() {
    let motion = Motion::new();
    let pose = |t: f64| motion.state(t).pose();
    // Poses at 200 Hz over a scan of 0.1 s. The points are 0.2 ms apart, so each has its own entry.
    let imu_times: Vec<f64> = (0..=20).map(|i| 0.005 * i as f64).collect();
    let imu_poses: Vec<Pose3> = imu_times.iter().map(|&t| pose(t)).collect();
    let times: Vec<f64> = (0..500).map(|i| 2e-4 * i as f64).collect();
    let (world, points) = scan(&times, pose);

    // What the LiDAR would have seen, had it stopped at the start of the scan.
    let ideal = |t: f64| -> Vec<Vector3<f64>> {
        let t_world_lidar = pose(t).compose(&t_imu_lidar());
        world
            .iter()
            .map(|p| t_world_lidar.transform_to(p))
            .collect()
    };
    let deskew = |points: &[Vector3<f64>], stamp: f64, times: &[f64]| {
        deskew_with_imu_poses(&t_imu_lidar(), &imu_times, &imu_poses, stamp, times, points)
    };
    // Rotation is interpolated exactly. The translation misses a dt²/8 = 4e-6 m between two poses.
    assert!(worst_distance(&deskew(&points, 0.0, &times), &ideal(0.0)) < 1e-5);
    assert!(worst_distance(&points, &ideal(0.0)) > 1.0);

    // A scan that starts at 3 ms, between two poses, ends up in the frame of the pose before it.
    let late = &points[15..];
    let late_times: Vec<f64> = times[15..].iter().map(|t| t - 0.003).collect();
    let deskewed = deskew(late, 0.003, &late_times);
    assert!(worst_distance(&deskewed, &ideal(0.0)[15..]) < 1e-5);
    assert!(worst_distance(&deskewed, &ideal(0.003)[15..]) > 0.05);
}

/// Not a goal but a record: GLIM inverts the motion, so the correction goes the wrong way unless the
/// velocity is negated.
#[test]
fn constant_velocity_deskewing_expects_a_negated_velocity() {
    let (w, v) = (Vector3::new(0.1, 0.2, 1.5), Vector3::new(3.0, -1.0, 0.5));
    let twist = Vector6::new(w.x, w.y, w.z, v.x, v.y, v.z);
    let times: Vec<f64> = (0..500).map(|i| 2e-4 * i as f64).collect();
    let (world, points) = scan(&times, |t| Pose3::exp(&(t * twist)));
    let ideal: Vec<_> = world
        .iter()
        .map(|p| t_imu_lidar().transform_to(p))
        .collect();

    let deskewed = deskew_with_constant_velocity(&t_imu_lidar(), &-v, &-w, &times, &points);
    assert!(worst_distance(&deskewed, &ideal) < 1e-13);

    let distortion = worst_distance(&points, &ideal);
    let deskewed = deskew_with_constant_velocity(&t_imu_lidar(), &v, &w, &times, &points);
    let ratio = worst_distance(&deskewed, &ideal) / distortion;
    assert!((1.9..2.1).contains(&ratio), "{ratio}");
}

/// Points share the transformation of the first point of their 0.1 ms bin.
#[test]
fn points_within_a_time_bin_share_a_transformation() {
    let v = Vector3::new(1.0, 0.0, 0.0);
    let times = [0.0, 0.5e-4, 0.9e-4, 1.1e-4, 2.0e-4, 2.2e-4];
    let points = [Vector3::zeros(); 6];
    let deskewed =
        deskew_with_constant_velocity(&Pose3::identity(), &-v, &Vector3::zeros(), &times, &points);
    let x: Vec<f64> = deskewed.iter().map(|p| p.x).collect();
    assert_eq!(x, [0.0, 0.0, 0.0, 1.1e-4, 1.1e-4, 2.2e-4]);
}

/// Two poses at the same time, which [`ImuIntegrator::predict_poses`] returns for an empty queue and
/// an empty interval, must not turn the cloud into NaN.
#[test]
fn deskewing_survives_a_pose_interval_of_zero_length() {
    let p = [Vector3::new(1.0, 2.0, 3.0)];
    let poses = [Pose3::new(Matrix3::identity(), Vector3::new(5.0, 0.0, 0.0)); 2];
    let deskewed = deskew_with_imu_poses(&t_imu_lidar(), &[1.0, 1.0], &poses, 1.0, &[0.0], &p);
    assert_close(&deskewed[0], &p[0], 1e-14);
}
