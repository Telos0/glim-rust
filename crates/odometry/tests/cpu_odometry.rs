//! The CPU odometry on the os1_128 bag, compared with `golden/data/odometry` from C++, and on data that
//! C++ can not handle. The whole bag takes about a minute:
//! ```text
//! cargo test --release -p glim-odometry --test cpu_odometry -- --ignored --nocapture
//! ```

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use glim_config::GlobalConfig;
use glim_golden::{load_i64, load_matrices, load_vectors};
use glim_imu::ImuSample;
use glim_lie::Pose3;
use glim_odometry::{CpuOdometry, EstimationFrame};
use glim_points::find_neighbors;
use glim_preprocess::PreprocessedFrame;
use nalgebra::Vector3;

/// Poses, velocities and biases from C++, one after the other.
struct States {
    poses: Vec<nalgebra::Matrix4<f64>>,
    velocities: Vec<Vector3<f64>>,
    biases: Vec<nalgebra::Vector6<f64>>,
}

impl States {
    fn load(prefix: &str) -> Self {
        Self {
            poses: load_matrices(&format!("{prefix}_t_world_imu.npy")),
            velocities: load_vectors(&format!("{prefix}_v_world_imu.npy")),
            biases: load_vectors(&format!("{prefix}_imu_bias.npy")),
        }
    }

    /// The largest difference in rad, m, m/s, m/s² or rad/s.
    fn error(&self, i: usize, frame: &EstimationFrame) -> f64 {
        let pose = (frame.t_world_imu.to_matrix() - self.poses[i]).amax();
        let velocity = (frame.v_world_imu - self.velocities[i]).amax();
        let bias = (frame.imu_bias.to_vector() - self.biases[i]).amax();
        pose.max(velocity).max(bias)
    }
}

/// Prints the difference (see it with `--nocapture`) and checks it.
fn check(name: &str, tolerance: f64, error: f64) {
    println!("{name:<32} {error:.1e}  tolerance {tolerance:.0e}");
    // Also fails for NaN.
    assert!(error <= tolerance, "{name}: {error:e} > {tolerance:e}");
}

/// `imu_gap`: scans without IMU data
fn compare(case: &str, num_scans: usize, imu_gap: (usize, usize), tolerance: f64) {
    let file = |name: &str| format!("odometry/{case}/{name}.npy");
    let ints = |name: &str| load_i64(&file(name)).data;
    let states = |name: &str| States::load(&format!("odometry/{case}/{name}"));
    let (scan_ids, num_points) = (ints("scan_ids"), ints("num_points"));
    let (marginalized_ids, marginalized_at) = (ints("marginalized_ids"), ints("marginalized_at"));
    let (updated, old) = (states("updated"), states("marginalized"));
    let t_target_imu = load_matrices::<4, 4>(&file("t_target_imu"));

    // Deskewed points of a few frames
    let mut points = Vec::new();
    let mut points_of_frame = BTreeMap::new();
    if case == "gicp" {
        points = load_vectors::<3>(&file("points"));
        let mut start = 0;
        for (id, n) in ints("points_ids").into_iter().zip(ints("points_num")) {
            points_of_frame.insert(id, start..start + n as usize);
            start += n as usize;
        }
    }

    let [mut alignment, mut estimate, mut marginalized, mut deskewed] = [0.0f64; 4];
    let mut milliseconds = [0.0; 2];
    let (mut num_frames, mut num_old) = (0, 0);
    let config = common::root().join(format!("golden/data/odometry/{case}/config"));
    let odometry = CpuOdometry::open(&GlobalConfig::open(&config).unwrap()).unwrap();
    let odometry = common::run(odometry, num_scans, imu_gap, |step| {
        let frame = &step.update.frame;
        assert_eq!(frame.id, num_frames);
        assert_eq!(step.scan as i64, scan_ids[frame.id]);
        assert_eq!(frame.points.len() as i64, num_points[frame.id]);
        let pose = step.odometry.scan_matching().t_target_imu().to_matrix();
        alignment = alignment.max((pose - t_target_imu[frame.id]).amax());
        estimate = estimate.max(updated.error(frame.id, frame));
        for frame in &step.update.marginalized {
            assert_eq!(frame.id as i64, marginalized_ids[num_old]);
            assert_eq!(step.update.frame.id as i64, marginalized_at[num_old]);
            marginalized = marginalized.max(old.error(num_old, frame));
            num_old += 1;
        }
        if let Some(range) = points_of_frame.remove(&(frame.id as i64)) {
            let expected = &points[range];
            assert_eq!(frame.points.len(), expected.len());
            let errors = frame.points.iter().zip(expected);
            let errors = errors.map(|(p, e)| (p - e).amax());
            deskewed = errors.fold(deskewed, f64::max);
        }
        if let Some(covariances) = &frame.covariances {
            let pose = load_matrices::<6, 6>(&file("pose_cov"))[frame.id];
            let velocity = load_matrices::<3, 3>(&file("vel_cov"))[frame.id];
            let bias = load_matrices::<6, 6>(&file("bias_cov"))[frame.id];
            for error in [
                (covariances.pose - pose).norm() / pose.norm(),
                (covariances.velocity - velocity).norm() / velocity.norm(),
                (covariances.bias - bias).norm() / bias.norm(),
            ] {
                assert!(error < 1e-6, "covariance of frame {}: {error:e}", frame.id);
            }
        }
        for (sum, time) in milliseconds.iter_mut().zip(step.time) {
            *sum += time.as_secs_f64() * 1e3;
        }
        num_frames += 1;
    });
    let [preprocessing, odometry_time] = milliseconds.map(|sum| sum / num_frames as f64);
    println!(
        "{case}: preprocessing {preprocessing:.1} ms, odometry {odometry_time:.1} ms per scan"
    );

    check(&format!("{case} alignment"), tolerance, alignment);
    check(&format!("{case} estimate"), tolerance, estimate);
    check(&format!("{case} marginalized"), tolerance, marginalized);
    if !points.is_empty() {
        check(&format!("{case} deskewed points"), tolerance, deskewed);
    }
    // The rest of the frames, if this is where C++ stopped.
    if num_frames == scan_ids.len() {
        let remaining = odometry.into_remaining_frames();
        assert_eq!(num_old + remaining.len(), marginalized_ids.len());
        let errors = remaining
            .iter()
            .zip(num_old..)
            .map(|(f, i)| old.error(i, f));
        check(
            &format!("{case} remaining"),
            tolerance,
            errors.fold(0.0, f64::max),
        );
    } else {
        assert_eq!(num_frames + scan_ids[0] as usize, num_scans);
    }
}

/// The CPU preset: GICP, initialization with `ROBUST`.
#[test]
fn preset() {
    compare("gicp", 45, (0, 0), 1e-9);
}

/// VGICP with two resolutions, initialization with `NAIVE`, a fixed bias, and covariances.
#[test]
fn other_options() {
    compare("options", 90, (0, 0), 1e-9);
}

/// GICP, and no IMU data between scan 40 and 43.
#[test]
fn imu_gap() {
    compare("gaps", 90, (40, 43), 1e-9);
}

/// The errors grow slowly, because every scan is aligned with a map of all the previous ones.
#[test]
#[ignore = "takes about a minute, with --release"]
fn whole_bag() {
    compare("gicp", usize::MAX, (0, 0), 1e-8);
    compare("vgicp", usize::MAX, (0, 0), 1e-8);
}

/// Points on the walls, the floor and the ceiling of a room, seen from a sensor that does not move.
fn room(stamp: f64) -> PreprocessedFrame {
    let mut points = Vec::new();
    for i in -20..=20 {
        for j in -20..=20 {
            let (a, b) = (f64::from(i) * 0.25, f64::from(j) * 0.25);
            points.extend([Vector3::new(5.0, a, b), Vector3::new(-6.0, a, b)]);
            points.extend([Vector3::new(a, 5.5, b), Vector3::new(a, -7.0, b)]);
            points.extend([Vector3::new(a, b, 3.0), Vector3::new(a, b, -1.0)]);
        }
    }
    frame(stamp, points)
}

fn frame(stamp: f64, points: Vec<Vector3<f64>>) -> PreprocessedFrame {
    PreprocessedFrame {
        stamp,
        scan_end_time: stamp,
        times: vec![0.0; points.len()],
        intensities: Vec::new(),
        neighbors: find_neighbors(&points, 10),
        points,
    }
}

/// C++ aborts at a scan without points, for example when something covers the LiDAR, and crashes when there
/// is no data for longer than the time window.
#[test]
fn survives_missing_scans() {
    let config = common::root().join("golden/data/odometry/gaps/config");
    let mut odometry = CpuOdometry::open(&GlobalConfig::open(&config).unwrap()).unwrap();
    let insert_imu = |odometry: &mut CpuOdometry, first: i32, end: i32| {
        for i in first..end {
            odometry.insert_imu(ImuSample {
                stamp: 100.0 + f64::from(i) * 0.01,
                acceleration: Vector3::new(0.0, 0.0, 9.81),
                angular_velocity: Vector3::zeros(),
            });
        }
    };
    let check = |odometry: &mut CpuOdometry, id: usize, scan: PreprocessedFrame| {
        let update = odometry.insert_frame(Arc::new(scan)).unwrap().unwrap();
        assert_eq!(update.frame.id, id);
        let error = (update.frame.t_world_imu.to_matrix() - Pose3::identity().to_matrix()).amax();
        assert!(error < 1e-3, "frame {id}: {error:e}");
        update.marginalized.len()
    };

    // More than the one second that the initialization needs.
    insert_imu(&mut odometry, 0, 151);
    for id in 0..5 {
        let stamp = 101.0 + id as f64 * 0.1;
        check(&mut odometry, id, room(stamp));
    }
    insert_imu(&mut odometry, 151, 171);
    check(&mut odometry, 5, frame(101.5, Vec::new()));
    check(&mut odometry, 6, room(101.6));
    // Now 20 seconds without any data. All other frames leave the time window.
    assert_eq!(check(&mut odometry, 7, room(121.6)), 7);
    check(&mut odometry, 8, room(121.7));
}
