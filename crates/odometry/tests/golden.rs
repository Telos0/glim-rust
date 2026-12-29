//! Comparison with `golden/data/frontend/{naive,robust}` from C++.

use glim_golden::{load_f64, load_i64, load_matrices, load_vectors};
use glim_imu::{ImuBias, ImuNoise, ImuSample};
use glim_lie::Pose3;
use glim_odometry::{InitialState, LinearSolution, NaiveInitialization, RobustInitialization};
use glim_points::find_neighbors;
use glim_preprocess::PreprocessedFrame;
use nalgebra::{Vector3, Vector6};

/// Prints the difference (see it with `--nocapture`) and checks it.
fn check(name: &str, tolerance: f64, error: f64) {
    println!("{name:<44} {error:.1e}  tolerance {tolerance:.0e}");
    // Also fails for NaN.
    assert!(error <= tolerance, "{name}: {error:e} > {tolerance:e}");
}

fn load_pose(name: &str) -> Pose3 {
    Pose3::from_matrix(&load_matrices(name)[0])
}

fn load_imu(name: &str) -> Vec<ImuSample> {
    let sample = |v: &nalgebra::SVector<f64, 7>| ImuSample {
        stamp: v[0],
        acceleration: v.fixed_rows::<3>(1).into(),
        angular_velocity: v.fixed_rows::<3>(4).into(),
    };
    load_vectors::<7>(name).iter().map(sample).collect()
}

fn check_state(dir: &str, tolerance: f64, state: &InitialState) {
    let file = |name: &str| format!("{dir}/{name}.npy");
    assert_eq!(state.stamp, load_f64(&file("state_stamp")).data[0]);
    let pose = state.t_world_imu.to_matrix() - load_matrices::<4, 4>(&file("t_world_imu"))[0];
    check(&format!("{dir} pose [rad, m]"), tolerance, pose.amax());
    let velocity = state.v_world_imu - load_vectors::<3>(&file("v_world_imu"))[0];
    check(&format!("{dir} velocity [m/s]"), tolerance, velocity.amax());
    let bias = state.imu_bias.to_vector() - load_vectors::<6>(&file("imu_bias"))[0];
    check(&format!("{dir} bias"), tolerance, bias.amax());
}

const NAIVE_CASES: [&str; 10] = [
    "bag_1s",
    "bag_3s",
    "tilt_10",
    "tilt_25",
    "tilt_26",
    "tilt_450",
    "tilt_1200",
    "tilt_1799",
    "upside_down",
    "free_fall",
];

fn naive_bias() -> ImuBias {
    ImuBias::from_vector(&Vector6::new(0.1, 0.2, 0.3, 0.01, 0.02, 0.03))
}

#[test]
fn naive() {
    for case in NAIVE_CASES {
        let dir = format!("frontend/naive/{case}");
        let window = load_f64(&format!("{dir}/window.npy")).data[0];
        let num_samples = load_i64(&format!("{dir}/num_samples.npy")).data[0];
        let mut estimation = NaiveInitialization::new(window, naive_bias());
        for (i, sample) in load_imu(&format!("{dir}/imu.npy")).iter().enumerate() {
            estimation.insert_imu(sample);
            let ready = num_samples > 0 && i as i64 + 1 >= num_samples;
            assert_eq!(estimation.initial_state().is_some(), ready, "{case} {i}");
        }
        if let Some(state) = estimation.initial_state() {
            check_state(&dir, 1e-15, &state);
        }
    }
}

#[test]
fn naive_given_state() {
    let pose = load_pose("frontend/naive/given/given_t_world_imu.npy");
    let mut estimation = NaiveInitialization::new(1.0, naive_bias());
    estimation.set_initial_state(&pose, &Vector3::new(0.4, 0.5, 0.6));
    let state = estimation.initial_state().unwrap();
    check_state("frontend/naive/given", 1e-15, &state);
}

/// Scans 0 to 30 with a window of 3 s, scans from 300 with 1 s and a LiDAR that is mounted at an angle, and
/// scans from 600 with 0.25 s, which has to wait for the 6th scan.
///
/// Scan by scan the odometry agrees to 2e-13, except where rounding decides about the last step of the
/// optimizer. The cost, about 3000, then changes by 1e-12, and the step is taken if that is a decrease. It
/// moves the pose by about 1e-9. This happens in the first sequence, at scan 19 and 23: a change of
/// 1e-15 in the initial guess makes the result jump between that of C++ and the other one.
#[test]
fn robust() {
    let noise = ImuNoise {
        accelerometer: 0.05,
        gyroscope: 0.02,
        integration: 0.001,
    };
    for (i, (expected_scans, tolerance)) in [(31, 5e-9), (12, 1e-12), (6, 1e-12)]
        .into_iter()
        .enumerate()
    {
        let dir = format!("frontend/robust/{i}");
        let file = |name: &str| format!("{dir}/{name}.npy");
        let floats = |name: &str| load_f64(&file(name)).data;
        let t_lidar_imu = load_pose(&file("t_lidar_imu"));
        let mut estimation = RobustInitialization::new(t_lidar_imu, floats("window")[0], noise);

        let imu = load_imu(&file("imu"));
        let num_imu = load_i64(&file("num_imu")).data;
        let num_points = load_i64(&file("num_points")).data;
        assert_eq!(num_points.len(), expected_scans);
        let (stamps, scan_end_times) = (floats("stamps"), floats("scan_end_times"));
        let mut times = floats("times").into_iter();
        let mut points = load_vectors::<3>(&file("points")).into_iter();
        let mut num_inserted = 0;
        for (j, &n) in num_points.iter().enumerate() {
            assert_eq!(estimation.initial_state(), None, "{dir} before scan {j}");
            for sample in &imu[num_inserted..num_imu[j] as usize] {
                estimation.insert_imu(*sample);
            }
            num_inserted = num_imu[j] as usize;
            let points: Vec<Vector3<f64>> = points.by_ref().take(n as usize).collect();
            estimation.insert_frame(&PreprocessedFrame {
                stamp: stamps[j],
                scan_end_time: scan_end_times[j],
                times: times.by_ref().take(n as usize).collect(),
                intensities: Vec::new(),
                neighbors: find_neighbors(&points, 10),
                points,
            });
        }

        let odometry = estimation.odometry().iter();
        let expected = load_matrices::<4, 4>(&file("t_odom_lidar"));
        assert_eq!(odometry.len(), expected.len());
        let errors = odometry
            .zip(expected)
            .map(|((_, pose), e)| (pose.to_matrix() - e).amax());
        check(
            &format!("{dir} odometry [rad, m]"),
            tolerance,
            errors.fold(0.0, f64::max),
        );

        let gyro_bias = load_vectors::<3>(&file("gyro_bias"))[0];
        let error = estimation.estimate_gyro_bias() - gyro_bias;
        check(&format!("{dir} gyro bias [rad/s]"), 1e-11, error.amax());

        // From the C++ gyro bias, to test this step on its own.
        let solutions = estimation.estimate_linear_system(&gyro_bias).unwrap();
        for (name, solution) in ["unconstrained", "constrained"].iter().zip(solutions) {
            let vectors = |v: &str| load_vectors::<3>(&file(&format!("{name}/{v}")));
            let LinearSolution {
                gravity,
                acc_bias,
                velocities,
            } = solution;
            let error = (gravity - vectors("gravity")[0]).amax();
            check(&format!("{dir} {name} gravity"), 1e-9, error);
            let error = (acc_bias - vectors("acc_bias")[0]).amax();
            check(&format!("{dir} {name} acc bias"), 1e-9, error);
            let expected = vectors("velocities");
            assert_eq!(velocities.len(), expected.len());
            let errors = velocities.iter().zip(expected).map(|(v, e)| (v - e).amax());
            let error = errors.fold(0.0, f64::max);
            check(&format!("{dir} {name} velocities"), 1e-9, error);
        }

        check_state(&dir, 1e-9, &estimation.initial_state().unwrap());
    }
}
