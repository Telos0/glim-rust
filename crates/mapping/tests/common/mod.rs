//! The frames of the C++ odometry, for all tests of the mapping.
//!
//! Their points would take 1 GB. So they are computed again from the bag, with the poses that the C++ odometry
//! estimated.

// Not every test file uses everything.
#![allow(dead_code)]

pub mod global_case;

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use glim_bag::{Message, read_bag};
use glim_config::GlobalConfig;
use glim_golden::{load_f64, load_i64, load_matrices, load_vectors};
use glim_imu::{ImuBias, ImuSample, deskew_with_imu_poses};
use glim_lie::Pose3;
use glim_mapping::PointCloud;
use glim_odometry::EstimationFrame;
use glim_points::estimate_covariances;
use glim_preprocess::{
    CloudPreprocessor, CloudPreprocessorParams, PerPointTimeSettings, RawPoints, TimeKeeper,
};
use nalgebra::{Matrix3, Matrix4, Quaternion, SVector, UnitQuaternion, Vector3, Vector6};

/// Prints the difference (see it with `--nocapture`) and checks it.
pub fn check(name: &str, tolerance: f64, error: f64) {
    println!("{name:<52} {error:.1e}  tolerance {tolerance:.0e}");
    // Also fails for NaN.
    assert!(error <= tolerance, "{name}: {error:e} > {tolerance:e}");
}

/// The largest difference between corresponding elements.
pub fn max_error<const N: usize>(a: &[SVector<f64, N>], b: &[SVector<f64, N>]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).amax())
        .fold(0.0, f64::max)
}

pub fn pose_error(pose: &Pose3, expected: &Matrix4<f64>) -> f64 {
    (pose.to_matrix() - expected).amax()
}

pub fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden/data/mapping")
}

/// The pose in `[time, position, quaternion xyzw]`
pub fn imu_rate_pose(v: &SVector<f64, 8>) -> Pose3 {
    let q = UnitQuaternion::new_normalize(Quaternion::new(v[7], v[4], v[5], v[6]));
    let rotation = q.to_rotation_matrix().into_inner();
    Pose3::new(rotation, Vector3::new(v[1], v[2], v[3]))
}

/// The odometry frames without their points.
pub fn load_frames() -> Vec<EstimationFrame> {
    let file = |name: &str| format!("mapping/frames/{name}.npy");
    let config = GlobalConfig::open(&golden_dir().join("config")).unwrap();
    let sensors = config.load("config_sensors").unwrap();
    let t_lidar_imu = sensors.get_pose("sensors", "T_lidar_imu").unwrap();

    let stamps = load_f64(&file("stamps")).data;
    let poses = load_matrices::<4, 4>(&file("t_world_imu"));
    let velocities = load_vectors::<3>(&file("v_world_imu"));
    let biases = load_vectors::<6>(&file("imu_bias"));
    let imu_rate = load_vectors::<8>(&file("imu_rate"));
    let mut imu_rate = imu_rate.iter().map(|v| (v[0], imu_rate_pose(v)));
    let imu_rate_num = load_i64(&file("imu_rate_num")).data;
    (0..stamps.len())
        .map(|i| EstimationFrame {
            id: i,
            stamp: stamps[i],
            t_lidar_imu,
            t_world_imu: Pose3::from_matrix(&poses[i]),
            v_world_imu: velocities[i],
            imu_bias: ImuBias::from_vector(&biases[i]),
            covariances: None,
            raw: Arc::default(),
            imu_rate_trajectory: imu_rate.by_ref().take(imu_rate_num[i] as usize).collect(),
            points: Arc::default(),
            normals: Arc::default(),
            covs: Arc::default(),
        })
        .collect()
}

pub enum Input {
    Imu(ImuSample),
    Frame(Box<EstimationFrame>),
}

/// Passes the IMU data and the first `num_frames` odometry frames with their points to `visit`. A frame comes
/// when its scan is complete, so all IMU data until its stamp has come before.
pub fn visit_bag(num_frames: usize, mut visit: impl FnMut(Input)) {
    let scan_ids = load_i64("mapping/frames/scan_ids.npy").data;
    let mut frames = load_frames().into_iter().take(num_frames).zip(scan_ids);
    let mut next = frames.next();

    let mut time_keeper = TimeKeeper::new(PerPointTimeSettings::default());
    let mut preprocessor = CloudPreprocessor::new(CloudPreprocessorParams::default());
    let mut scan_id = 0;
    let bag = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ros2/os1_128_01_downsampled");
    let (imu, points) = ("/os_cloud_node/imu", "/os_cloud_node/points");
    read_bag(&bag, imu, points, |_, message| {
        let message = match message {
            Message::Points(message) => message,
            Message::Imu(message) => {
                let stamp = message.stamp.to_sec();
                if time_keeper.validate_imu_stamp(stamp) {
                    visit(Input::Imu(ImuSample {
                        stamp,
                        acceleration: message.linear_acceleration.into(),
                        angular_velocity: message.angular_velocity.into(),
                    }));
                }
                return ControlFlow::Continue(());
            }
        };
        // Four f32: x, y, z, t
        assert_eq!(message.point_step, 16);
        let values = message.data.as_chunks::<4>().0.as_chunks::<4>().0;
        let values = values.iter().map(|v| v.map(f32::from_le_bytes));
        let mut raw = RawPoints {
            stamp: message.stamp.to_sec(),
            times: values.clone().map(|v| v[3].into()).collect(),
            intensities: Vec::new(),
            points: values
                .map(|v| Vector3::new(v[0], v[1], v[2]).cast())
                .collect(),
        };
        assert!(time_keeper.process(&mut raw));
        // Also before the odometry starts, for the sake of the random numbers.
        let scan = preprocessor.preprocess(&raw);

        if let Some((mut frame, _)) = next.take_if(|(_, id)| *id == scan_id) {
            assert_eq!(frame.stamp, scan.stamp);
            let t_imu_lidar = frame.t_lidar_imu.inverse();
            let (times, poses): (Vec<_>, Vec<_>) =
                frame.imu_rate_trajectory.iter().copied().unzip();
            let deskewed = deskew_with_imu_poses(
                &t_imu_lidar,
                &times,
                &poses,
                scan.stamp,
                &scan.times,
                &scan.points,
            );
            let points = deskewed.iter().map(|p| t_imu_lidar.transform_from(p));
            let points: Vec<_> = points.collect();
            let (normals, covs) = estimate_covariances(&points, &scan.neighbors);
            frame.points = Arc::new(points);
            frame.normals = Arc::new(normals);
            frame.covs = Arc::new(covs);
            frame.raw = Arc::new(scan);
            visit(Input::Frame(Box::new(frame)));
            next = frames.next();
        }
        scan_id += 1;
        match next {
            Some(_) => ControlFlow::Continue(()),
            None => ControlFlow::Break(()),
        }
    })
    .unwrap();
    assert!(next.is_none(), "the bag has fewer frames");
}

/// `xx xy xz yy yz zz`
pub fn upper_triangle(c: &Matrix3<f64>) -> Vector6<f64> {
    Vector6::new(c.m11, c.m12, c.m13, c.m22, c.m23, c.m33)
}

pub fn load_cloud(prefix: &str) -> PointCloud {
    let covs = load_vectors::<6>(&format!("{prefix}covs.npy"));
    let matrix = |c: &Vector6<f64>| {
        let [xx, xy, xz, yy, yz, zz] = (*c).into();
        Matrix3::new(xx, xy, xz, xy, yy, yz, xz, yz, zz)
    };
    PointCloud {
        points: Arc::new(load_vectors(&format!("{prefix}points.npy"))),
        normals: Arc::new(load_vectors(&format!("{prefix}normals.npy"))),
        covs: Arc::new(covs.iter().map(matrix).collect()),
    }
}
