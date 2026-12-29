//! The GPU odometry on the os1_128 bag, compared with `golden/data/gpu_odometry` from C++, and on data that
//! C++ can not handle. The whole bag takes half a minute for each strategy:
//! ```text
//! cargo test --release -p glim-gpu-odometry --test whole_bag -- --ignored --nocapture --test-threads=1
//! ```

#[path = "../../odometry/tests/common/mod.rs"]
mod common;

use std::sync::Arc;

use glim_config::GlobalConfig;
use glim_golden::{load_f64, load_i64, load_matrices};
use glim_gpu::Gpu;
use glim_gpu_odometry::{GpuOdometry, GpuScanMatching};
use glim_imu::ImuSample;
use glim_lie::{Pose3, so3};
use glim_points::find_neighbors;
use glim_preprocess::PreprocessedFrame;
use nalgebra::Vector3;

fn open(case: &str) -> GpuOdometry {
    let config = common::root().join(format!("golden/data/gpu_odometry/{case}/config"));
    let config = GlobalConfig::open(&config).unwrap();
    let matching = GpuScanMatching::new(&config, &Gpu::new()).unwrap();
    GpuOdometry::new(&config, matching).unwrap()
}

/// A run in C++: the poses, and after every frame the ids of the keyframes.
struct Run {
    name: String,
    poses: Vec<Pose3>,
    keyframes: Vec<Vec<usize>>,
    milliseconds: Vec<f64>,
}

impl Run {
    fn load(name: String) -> Self {
        let file = |array: &str| format!("gpu_odometry/{name}/{array}.npy");
        let mut ids = load_i64(&file("keyframe_ids")).data.into_iter();
        let num = load_i64(&file("keyframe_num")).data.into_iter();
        let mut take = |n: i64| {
            ids.by_ref()
                .take(n as usize)
                .map(|id| id as usize)
                .collect()
        };
        let poses = load_matrices::<4, 4>(&file("updated_t_world_imu"));
        Self {
            poses: poses.iter().map(Pose3::from_matrix).collect(),
            keyframes: num.map(&mut take).collect(),
            milliseconds: load_f64(&file("ms"))
                .data
                .chunks(2)
                .map(|ms| ms[1])
                .collect(),
            name,
        }
    }

    /// Prints the differences and returns the largest one between two positions, in metres.
    fn compare(&self, other: &Self) -> f64 {
        assert_eq!(self.poses.len(), other.poses.len());
        let (mut sum, mut position, mut rotation) = (0.0, 0.0f64, 0.0f64);
        for (a, b) in self.poses.iter().zip(&other.poses) {
            let difference = a.between(b);
            sum += difference.translation.norm_squared();
            position = position.max(difference.translation.norm());
            rotation = rotation.max(so3::log(&difference.rotation).norm());
        }
        let rmse = (sum / self.poses.len() as f64).sqrt();
        let mut keyframes = self.keyframes.iter().zip(&other.keyframes);
        println!(
            "{} and {}: positions RMSE {:.2} mm, max {:.2} mm, rotation max {:.2} mrad, first difference in \
             the keyframes after frame {:?}",
            self.name,
            other.name,
            rmse * 1e3,
            position * 1e3,
            rotation * 1e3,
            keyframes.position(|(a, b)| a != b),
        );
        position
    }
}

fn median(values: &[f64]) -> f64 {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// `tolerance`: metres
fn compare(strategy: &str, tolerance: f64) {
    let [a, b, complete] = ["a", "b", "complete"].map(|run| Run::load(format!("{strategy}_{run}")));
    let mut rust = Run {
        name: "Rust".into(),
        poses: Vec::new(),
        keyframes: Vec::new(),
        milliseconds: Vec::new(),
    };
    let first_scan = load_i64(&format!("gpu_odometry/{}/scan_ids.npy", a.name)).data[0];
    common::run(open(&a.name), usize::MAX, (0, 0), |step| {
        assert_eq!(step.update.frame.id, rust.poses.len());
        assert_eq!(step.scan as i64, first_scan + step.update.frame.id as i64);
        rust.poses.push(step.update.frame.t_world_imu);
        rust.keyframes
            .push(step.odometry.scan_matching().keyframe_ids().to_vec());
        rust.milliseconds.push(step.time[1].as_secs_f64() * 1e3);
    });
    println!(
        "{strategy}: median {:.1} ms per scan, C++ {:.1} ms",
        median(&rust.milliseconds),
        median(&a.milliseconds)
    );
    a.compare(&b);
    a.compare(&complete);
    rust.compare(&a);
    let error = rust.compare(&complete);
    assert!(error < tolerance, "{error} m");
}

/// The preset
#[test]
#[ignore = "takes half a minute, with --release"]
fn overlap() {
    compare("overlap", 0.01);
}

#[test]
#[ignore = "takes half a minute, with --release"]
fn displacement() {
    compare("displacement", 0.01);
}

#[test]
#[ignore = "takes half a minute, with --release"]
fn entropy() {
    compare("entropy", 0.01);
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

/// Scans without points, also as the first one, and no data for longer than the time window.
#[test]
fn survives_missing_scans() {
    for strategy in ["overlap", "displacement", "entropy"] {
        let mut odometry = open(&format!("{strategy}_steps"));
        let insert_imu = |odometry: &mut GpuOdometry, first: i32, end: i32| {
            for i in first..end {
                odometry.insert_imu(ImuSample {
                    stamp: 100.0 + f64::from(i) * 0.01,
                    acceleration: Vector3::new(0.0, 0.0, 9.81),
                    angular_velocity: Vector3::zeros(),
                });
            }
        };
        let check = |odometry: &mut GpuOdometry, id: usize, scan: PreprocessedFrame| {
            let update = odometry.insert_frame(Arc::new(scan)).unwrap().unwrap();
            assert_eq!(update.frame.id, id);
            let error =
                (update.frame.t_world_imu.to_matrix() - Pose3::identity().to_matrix()).amax();
            assert!(error < 1e-3, "{strategy}, frame {id}: {error:e}");
            update.marginalized.len()
        };

        // More than the one second that the initialization needs.
        insert_imu(&mut odometry, 0, 151);
        check(&mut odometry, 0, frame(101.0, Vec::new()));
        for id in 1..5 {
            check(&mut odometry, id, room(101.0 + id as f64 * 0.1));
        }
        insert_imu(&mut odometry, 151, 171);
        check(&mut odometry, 5, frame(101.5, Vec::new()));
        check(&mut odometry, 6, room(101.6));
        // Now 20 seconds without any data. All other frames leave the time window.
        assert_eq!(check(&mut odometry, 7, room(121.6)), 7);
        check(&mut odometry, 8, room(121.7));
        let keyframes = odometry.scan_matching().keyframe_ids();
        assert!(!keyframes.is_empty(), "{strategy}");
        let is_empty = |id: &usize| [0, 5].contains(id);
        assert!(!keyframes.iter().any(is_empty), "{strategy}: {keyframes:?}");
    }
}
