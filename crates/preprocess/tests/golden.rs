//! Comparison with `golden/data/frontend/{time,preprocess}` from C++.

use glim_golden::{load_f64, load_i64, load_matrices, load_vectors};
use glim_lie::Pose3;
use glim_preprocess::{
    CloudPreprocessor, CloudPreprocessorParams, CropBox, PerPointTimeSettings, RawPoints,
    TimeKeeper,
};
use nalgebra::Vector3;

const SCENARIOS: [&str; 18] = [
    "relative",
    "relative_late_start",
    "relative_nanoseconds",
    "absolute",
    "absolute_prefer_frame",
    "livox_nanoseconds",
    "negative",
    "negative_prefer_frame",
    "negative_stamp",
    "manual_relative_nanoseconds",
    "manual_absolute_microseconds",
    "convention_changes",
    "wrong_count",
    "rewind",
    "missing",
    "missing_rewind",
    "missing_200hz",
    "missing_10hz_1005_scans",
];

/// The arithmetic is the same as in C++, so everything has to be equal, not just close.
#[test]
fn time_keeper() {
    let mut num_scans = 0;
    for scenario in SCENARIOS {
        let floats = |name: &str| load_f64(&format!("frontend/time/{scenario}/{name}.npy")).data;
        let ints = |name: &str| load_i64(&format!("frontend/time/{scenario}/{name}.npy")).data;
        let settings = floats("autoconf_prefer_relative_scale");
        let mut keeper = TimeKeeper::new(PerPointTimeSettings {
            autoconf: settings[0] == 1.0,
            prefer_frame_time: settings[1] == 1.0,
            relative_time: settings[2] == 1.0,
            point_time_scale: settings[3],
        });

        let (num_points, num_times) = (ints("num_points"), ints("num_times"));
        let (stamps, stamps_out) = (floats("stamps"), floats("stamps_out"));
        let mut times = floats("times").into_iter();
        let mut times_out = floats("times_out").into_iter();
        for (i, valid) in ints("valid").iter().enumerate() {
            let mut points = RawPoints {
                stamp: stamps[i],
                times: times.by_ref().take(num_times[i] as usize).collect(),
                points: vec![Vector3::zeros(); num_points[i] as usize],
                ..Default::default()
            };
            let name = format!("{scenario} scan {i}");
            assert_eq!(keeper.process(&mut points), *valid == 1, "{name}");
            assert_eq!(points.stamp, stamps_out[i], "{name}");
            let expected: Vec<f64> = times_out.by_ref().take(points.points.len()).collect();
            assert_eq!(points.times, expected, "{name}");
            num_scans += 1;
        }
    }
    println!("time_keeper: {num_scans} scans are equal");
}

#[test]
fn imu_stamps() {
    let mut keeper = TimeKeeper::new(PerPointTimeSettings::default());
    let stamps = load_f64("frontend/time/imu_stamps.npy").data;
    let valid = load_i64("frontend/time/imu_valid.npy").data;
    for (stamp, valid) in stamps.iter().zip(valid) {
        assert_eq!(keeper.validate_imu_stamp(*stamp), valid == 1, "{stamp}");
    }
}

fn load_scan(i: usize) -> RawPoints {
    let file = |name: &str| format!("frontend/preprocess/scans/{i}/{name}.npy");
    let points: Vec<Vector3<f64>> = load_vectors(&file("points"));
    RawPoints {
        stamp: load_f64(&file("stamp")).data[0],
        times: load_f64(&file("times")).data,
        // Shows which points were picked.
        intensities: (0..points.len()).map(|i| i as f64).collect(),
        points,
    }
}

fn load_params(case: &str) -> CloudPreprocessorParams {
    let file = |name: &str| format!("frontend/preprocess/{case}/{name}.npy");
    let p = load_f64(&file("params")).data;
    let crop_box = (p[10] == 1.0).then(|| {
        let corners = load_vectors::<3>(&file("crop_box"));
        CropBox {
            min: corners[0],
            max: corners[1],
            t_box_lidar: Pose3::from_matrix(&load_matrices(&file("t_imu_lidar"))[0]),
        }
    });
    CloudPreprocessorParams {
        distance_near_thresh: p[0],
        distance_far_thresh: p[1],
        global_shutter: p[2] == 1.0,
        use_random_grid_downsampling: p[3] == 1.0,
        downsample_resolution: p[4],
        downsample_target: p[5] as usize,
        downsample_rate: p[6],
        enable_outlier_removal: p[7] == 1.0,
        outlier_removal_k: p[8] as usize,
        outlier_std_mul_factor: p[9],
        crop_box,
        k_correspondences: p[12] as usize,
    }
}

/// Two real scans, one with invalid points, one within a single voxel and one with 5 points. Everything is
/// equal, including which points the random sampling picks and the order of points with equal times.
fn check_preprocess(case: &str, num_scans: usize) {
    let mut preprocessor = CloudPreprocessor::new(load_params(case));
    for i in 0..num_scans {
        let frame = preprocessor.preprocess(&load_scan(i));
        let file = |name: &str| format!("frontend/preprocess/{case}/{i}/{name}.npy");
        let name = format!("{case} scan {i}");
        let stamps = load_f64(&file("stamp_scan_end")).data;
        assert_eq!([frame.stamp, frame.scan_end_time], stamps[..], "{name}");
        let intensities = load_f64(&file("intensities")).data;
        assert_eq!(frame.intensities, intensities, "{name}");
        assert_eq!(frame.times, load_f64(&file("times")).data, "{name}");
        assert!(
            frame.points == load_vectors::<3>(&file("points")),
            "{name}: points"
        );
        let neighbors = load_i64(&file("neighbors")).data;
        assert!(
            frame.neighbors.iter().map(|&n| n as i64).eq(neighbors),
            "{name}: neighbors"
        );
        println!("{name}: {} points are equal", frame.points.len());
    }
}

#[test]
fn default_params() {
    assert_eq!(load_params("default"), CloudPreprocessorParams::default());
    check_preprocess("default", 5);
}

#[test]
fn sampling_rate() {
    check_preprocess("rate", 5);
}

#[test]
fn no_sampling() {
    check_preprocess("no_sampling", 5);
}

#[test]
fn voxelgrid() {
    check_preprocess("voxelgrid", 5);
}

#[test]
fn outlier_removal() {
    // C++ reads out of bounds for the last scan, which has fewer points than neighbors.
    check_preprocess("outlier_removal", 4);
}

#[test]
fn crop_box_in_lidar_frame_and_global_shutter() {
    check_preprocess("crop_lidar", 5);
}

#[test]
fn crop_box_in_imu_frame() {
    check_preprocess("crop_imu", 5);
}
