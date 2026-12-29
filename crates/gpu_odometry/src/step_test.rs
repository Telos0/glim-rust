//! Every step of the scan matching, repeated from the state that C++ had there. So the differences do not add
//! up, and a wrong keyframe can be traced to the step that chose it.

use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;

use glim_bag::{Message, read_bag};
use glim_config::GlobalConfig;
use glim_golden::{load_f64, load_i64, load_matrices, load_vectors};
use glim_gpu::Gpu;
use glim_graph::{Factor, FactorGraph, GaussianFactor, HessianFactor, Key, Values};
use glim_imu::ImuBias;
use glim_lie::Pose3;
use glim_odometry::{EstimationFrame, ScanMatching, pose_key};
use glim_points::estimate_covariances;
use glim_preprocess::{CloudPreprocessor, CloudPreprocessorParams, PreprocessedFrame, TimeKeeper};
use nalgebra::{Matrix6, Vector3, Vector6};

use crate::GpuScanMatching;

/// Stands for the factors that do not come from the scans.
#[derive(Clone)]
struct Information([Key; 1], Matrix6<f64>);

impl Factor for Information {
    fn keys(&self) -> &[Key] {
        &self.0
    }
    fn error(&self, _: &Values) -> f64 {
        0.0
    }
    fn linearize(&mut self, _: &Values) -> GaussianFactor {
        let linear = Vector6::zeros();
        HessianFactor::new(&[(self.0[0], 6)], self.1.as_view(), linear.as_view(), 0.0).into()
    }
}

/// Scans `first..end` of the bag with 3000 points each.
fn read_scans(first: usize, end: usize, mut visit: impl FnMut(PreprocessedFrame)) {
    let mut time_keeper = TimeKeeper::new(Default::default());
    let mut preprocessor = CloudPreprocessor::new(CloudPreprocessorParams {
        downsample_target: 3000,
        ..Default::default()
    });
    let bag = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ros2/os1_128_01_downsampled");
    let mut scan = 0;
    let topics = ["/os_cloud_node/imu", "/os_cloud_node/points"];
    read_bag(&bag, topics[0], topics[1], |_, message| {
        if let Message::Points(cloud) = message {
            let mut raw = cloud.to_raw_points("intensity").unwrap();
            assert!(time_keeper.process(&mut raw));
            // Also the first ones, because the random numbers go on from scan to scan.
            let frame = preprocessor.preprocess(&raw);
            if scan >= first {
                visit(frame);
            }
            scan += 1;
        }
        if scan < end {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    })
    .unwrap();
}

/// `H` of the newest pose, from the factors between scans.
fn matching_information(
    factors: &mut FactorGraph,
    frames: &VecDeque<EstimationFrame>,
) -> Matrix6<f64> {
    let mut values = Values::new();
    for frame in frames {
        values.insert(pose_key(frame.id), frame.t_world_imu);
    }
    let newest = pose_key(frames[frames.len() - 1].id);
    let dense = factors.linearize(&values).to_dense();
    let mut columns = dense.columns().iter();
    let start = columns.find(|(key, _)| *key == newest).unwrap().1.start;
    dense.hessian().fixed_view::<6, 6>(start, start).into()
}

/// `tolerance`: for the median of the relative errors of `H`
fn compare(case: &str, tolerance: f64) {
    let file = |name: &str| format!("gpu_odometry/{case}/{name}.npy");
    let ints = |name: &str| load_i64(&file(name)).data;
    let numbers = |name: &str| load_f64(&file(name)).data;
    let poses = |name: &str| -> Vec<Pose3> {
        let matrices = load_matrices::<4, 4>(&file(name)).into_iter();
        matrices.map(|m| Pose3::from_matrix(&m)).collect()
    };

    let config = format!("golden/data/gpu_odometry/{case}/config");
    let config = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(config);
    let mut matching =
        GpuScanMatching::new(&GlobalConfig::open(&config).unwrap(), &Gpu::new()).unwrap();

    let first_scan = ints("scan_ids")[0] as usize;
    let num_points = ints("num_points");
    let (predicted, active) = (poses("predicted_t_world_imu"), poses("active_t_world_imu"));
    let active_num = ints("active_num");
    let mut points = load_vectors::<3>(&file("points")).into_iter();
    let mut active = active.into_iter();
    let factor_num = ints("factor_num");
    let factor_keys = ints("factor_keys");
    let mut factor_keys = factor_keys.chunks(2);
    let resolutions = numbers("resolutions");
    let keyframe_num = ints("keyframe_num");
    let mut keyframe_ids = ints("keyframe_ids").into_iter();
    let matching_h = load_matrices::<6, 6>(&file("matching_information"));
    let other_h = load_matrices::<6, 6>(&file("other_information"));
    let averages = numbers("entropy_average");

    let mut frames = VecDeque::new();
    let (mut h_errors, mut average_error) = (Vec::new(), 0.0f64);
    let mut id = 0;
    read_scans(first_scan, first_scan + num_points.len(), |raw| {
        assert_eq!(raw.points.len(), num_points[id] as usize);
        let points: Vec<Vector3<f64>> = points.by_ref().take(raw.points.len()).collect();
        let (normals, covs) = estimate_covariances(&points, &raw.neighbors);
        frames.push_back(EstimationFrame {
            id,
            stamp: raw.stamp,
            t_lidar_imu: Pose3::identity(),
            t_world_imu: predicted[id],
            v_world_imu: Vector3::zeros(),
            imu_bias: ImuBias::default(),
            covariances: None,
            raw: Arc::new(raw),
            imu_rate_trajectory: Vec::new(),
            points: Arc::new(points),
            normals: Arc::new(normals),
            covs: Arc::new(covs),
        });

        let mut factors = matching.create_factors(&mut frames, &mut Values::new());
        let resolution = matching.params.resolution(&frames[frames.len() - 1].points);
        assert!(
            (resolution - resolutions[id]).abs() < 1e-7,
            "resolution of frame {id}"
        );
        let expected = factor_keys.by_ref().take(factor_num[id] as usize);
        let expected: Vec<Vec<Key>> = expected
            .map(|keys| {
                keys.iter()
                    .filter(|&&i| i >= 0)
                    .map(|&i| pose_key(i as usize))
                    .collect()
            })
            .collect();
        let keys: Vec<_> = factors
            .factors()
            .iter()
            .map(|factor| factor.keys())
            .collect();
        assert_eq!(keys, expected, "factors of frame {id}");

        while frames.len() > active_num[id] as usize {
            frames.pop_front();
        }
        for frame in &mut frames {
            frame.t_world_imu = active.next().unwrap();
        }
        if id > 0 {
            let h = matching_information(&mut factors, &frames);
            h_errors.push((h - matching_h[id]).norm() / matching_h[id].norm());
        }
        factors.add(Information([pose_key(id)], other_h[id]));
        matching.finish_frame(&frames, factors);

        let expected: Vec<usize> = keyframe_ids
            .by_ref()
            .take(keyframe_num[id] as usize)
            .map(|id| id as usize)
            .collect();
        assert_eq!(
            matching.keyframe_ids(),
            expected,
            "keyframes after frame {id}"
        );
        if let Some(average) = matching.keyframes.entropy_average() {
            assert!(
                (average - averages[id]).abs() < 1e-3,
                "entropy after frame {id}"
            );
            average_error = average_error.max((average - averages[id]).abs());
        }
        id += 1;
    });
    assert_eq!(id, num_points.len());
    h_errors.sort_by(f64::total_cmp);
    let (median, worst) = (h_errors[h_errors.len() / 2], h_errors[h_errors.len() - 1]);
    println!("{case}: H median {median:.1e}, max {worst:.1e}");
    if case == "entropy_steps" {
        println!("average entropy {average_error:.1e}");
    }
    // f32. In 9 of 278 frames one of the 3000 points is within a few µm of the face of a voxel, and falls
    // on different sides in C++ and here. If the new pose is moved by up to 4 µm, these also agree to 3.2e-7.
    assert!(median < tolerance && worst < 2e-3);
}

#[test]
fn overlap() {
    compare("overlap_steps", 1e-6);
}

#[test]
fn displacement() {
    compare("displacement_steps", 1e-6);
}

/// With small voxels, so that every keyframe that is removed is one that the newest one does not see any more.
/// Fewer points find a voxel: `H` is 1/108 of the one in `displacement_steps`, so the rounding of f32 averages
/// out less.
#[test]
fn displacement_hidden() {
    compare("displacement_hidden_steps", 5e-6);
}

#[test]
fn entropy() {
    compare("entropy_steps", 1e-6);
}
