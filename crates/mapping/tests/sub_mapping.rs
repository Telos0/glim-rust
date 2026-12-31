//! Comparison of the default submapping with `golden/data/sub_mapping` from C++.
//!
//! The cases `gpu_*` have the configuration of GLIM's GPU preset. They run without a GPU: both here and in C++
//! the voxelmaps and factors of the CPU take the place of those of the GPU.

mod common;

use std::sync::Arc;

use common::*;
use glim_config::GlobalConfig;
use glim_golden::{load_f64, load_i64, load_matrices, load_vectors};
use glim_graph::{Factor, Key};
use glim_imu::ImuSample;
use glim_lie::Pose3;
use glim_mapping::{
    CloudMatching, CpuCloudMatching, Keyframe, PointCloud, SubMap, SubMapping, SubMappingParams,
    VoxelmapSource,
};
use glim_odometry::EstimationFrame;
use glim_points::GaussianVoxelMap;
use nalgebra::{Matrix3, SVector, Vector3, Vector6};

/// Runs one configuration and compares its state after every frame.
struct Case {
    name: &'static str,
    mapping: SubMapping<CpuCloudMatching>,
    params: SubMappingParams,
    waiting: Option<EstimationFrame>,
    /// `[frames, keyframes, factors]` after each inserted frame
    state: Vec<i64>,
    overlap: Vec<f64>,
    /// Cost of the factors that each frame adds. Only with an optimization.
    added_error: Vec<f64>,
    /// `[index, points, voxels of each level]`
    keyframes: Vec<i64>,
    keyframe_sums: Vec<SVector<f64, 12>>,
    voxel_sums: Vec<SVector<f64, 9>>,
    num_keyframes: usize,
    /// The number of the frame that completed each submap
    created_at: Vec<i64>,
    submaps: Vec<SubMap>,
    max_added_error: f64,
    max_keyframe_error: CloudError,
    max_voxel_error: CloudError,
}

impl Case {
    fn new(name: &'static str) -> Self {
        let directory = golden_dir().join("../sub_mapping").join(name);
        let config = GlobalConfig::open(&directory).unwrap();
        let params = SubMappingParams::open(&config).unwrap();
        let file = |file: &str| format!("sub_mapping/{name}/{file}.npy");
        Self {
            name,
            mapping: SubMapping::new(params.clone(), CpuCloudMatching),
            waiting: None,
            state: load_i64(&file("state")).data,
            overlap: load_f64(&file("overlap")).data,
            added_error: if params.enable_optimization {
                load_f64(&file("added_error")).data
            } else {
                Vec::new()
            },
            params,
            keyframes: load_i64(&file("keyframes")).data,
            keyframe_sums: load_vectors(&file("keyframe_sums")),
            voxel_sums: load_vectors(&file("voxel_sums")),
            num_keyframes: 0,
            created_at: Vec::new(),
            submaps: Vec::new(),
            max_added_error: 0.0,
            max_keyframe_error: CloudError::default(),
            max_voxel_error: CloudError::default(),
        }
    }

    fn insert_imu(&mut self, sample: ImuSample) {
        self.mapping.insert_imu(sample);
    }

    fn insert(&mut self, frame: &EstimationFrame) {
        let at = format!("{} frame {}", self.name, frame.id);
        let overlap = self.overlap_of_waiting_frame();
        assert_eq!(overlap, self.overlap[frame.id], "{at}");

        let num_keyframes = self.mapping.keyframes().len();
        let num_factors = self.mapping.graph().0.factors().len();
        let processed = self.waiting.replace(frame.clone());
        if let Some(submap) = self.mapping.insert_frame(frame) {
            self.created_at.push(frame.id as i64);
            self.submaps.push(submap);
            // The keyframe that completed the submap
            self.num_keyframes += 1;
        }

        let (graph, values) = self.mapping.graph();
        let state = [
            self.mapping.frames().len() as i64,
            self.mapping.keyframes().len() as i64,
            graph.factors().len() as i64,
        ];
        let expected = &self.state[3 * frame.id..][..3];
        // C++ also builds the graph if it is not used.
        let n = if self.params.enable_optimization {
            3
        } else {
            2
        };
        assert_eq!(state[..n], expected[..n], "{at}");
        assert!(n == 3 || state[2] == 0);

        if self.params.enable_optimization {
            let added = graph.factors().iter().skip(num_factors);
            let error: f64 = added.map(|factor| factor.error(values)).sum();
            let expected = self.added_error[frame.id];
            let difference = (error - expected).abs() / expected.max(1.0);
            self.max_added_error = self.max_added_error.max(difference);
        }
        if let [.., keyframe] = self.mapping.keyframes()
            && self.mapping.keyframes().len() > num_keyframes
        {
            let i = self.num_keyframes;
            let mut voxelmaps = keyframe.voxelmaps.clone();
            if !self.params.enable_optimization {
                // C++ also creates the finer voxelmaps, which nothing uses.
                let cloud = match self.params.voxelmap_source {
                    VoxelmapSource::Keyframe => &keyframe.cloud,
                    VoxelmapSource::Odometry => &cloud_of(&processed.unwrap()),
                };
                assert_eq!(voxelmaps.len(), 1);
                let (_, finer) = self.params.voxel_resolutions.split_last().unwrap();
                let finer = finer.iter().map(|&r| CpuCloudMatching.voxelmap(cloud, r));
                voxelmaps.splice(..0, finer.map(Arc::new));
            }
            let (integers, sums, voxel_sums) = summarize(keyframe, &voxelmaps);
            assert_eq!(
                integers,
                self.keyframes[integers.len() * i..][..integers.len()]
            );
            self.max_keyframe_error
                .add(&(sums - self.keyframe_sums[i]), integers[1] as f64);
            let num_voxels: i64 = integers[2..].iter().sum();
            self.max_voxel_error
                .add(&(voxel_sums - self.voxel_sums[i]), num_voxels as f64);
            self.num_keyframes += 1;
        }
    }

    /// The overlap that decides whether the frame becomes a keyframe, or -1.
    fn overlap_of_waiting_frame(&self) -> f64 {
        let ([.., last], Some(waiting)) = (self.mapping.keyframes(), &self.waiting) else {
            return -1.0;
        };
        let last_pose = &self.mapping.frames()[last.index].t_world_imu;
        CpuCloudMatching.overlap(
            last.voxelmaps.last().unwrap(),
            &cloud_of(waiting),
            &last_pose.between(&waiting.t_world_imu),
        )
    }

    /// The frame before the last one that was inserted, with its smoothed trajectory.
    fn processed_frame(&self) -> &EstimationFrame {
        let completed = self.submaps.last().map(|s| &s.odom_frames[..]);
        let frames = self.mapping.frames();
        frames
            .last()
            .or(completed.unwrap_or_default().last())
            .unwrap()
    }

    /// Compares the submaps so far. `clouds`: those with all points in the golden data.
    fn check(&self, clouds: &[usize]) {
        let name = self.name;
        let file = |file: &str| format!("sub_mapping/{name}/{file}.npy");
        let ints = |name: &str| load_i64(&file(name)).data;
        let n = self.submaps.len();
        let num_points = self.submaps.iter().map(|s| s.cloud.points.len() as i64);
        let num_frames = self.submaps.iter().map(|s| s.frames.len() as i64);
        assert_eq!(self.created_at, ints("created_at")[..n], "{name}");
        assert_eq!(num_frames.collect::<Vec<_>>(), ints("num_frames")[..n]);
        assert_eq!(num_points.collect::<Vec<_>>(), ints("num_points")[..n]);
        println!("{name}: {n} submaps, {} keyframes", self.num_keyframes);

        let t = if self.params.enable_optimization {
            &OPTIMIZED
        } else {
            &ROUNDING
        };
        self.max_keyframe_error
            .check(&format!("{name} keyframes"), ROUNDING.points);
        self.max_voxel_error
            .check(&format!("{name} voxels"), ROUNDING.points);
        if self.params.enable_optimization {
            check(
                &format!("{name} new factors"),
                t.factors,
                self.max_added_error,
            );
            self.check_frames(t);
        } else {
            for submap in &self.submaps {
                for (a, b) in submap.frames.iter().zip(&submap.odom_frames) {
                    assert_eq!(a.t_world_imu, b.t_world_imu);
                    assert_eq!(a.v_world_imu, b.v_world_imu);
                    assert_eq!(a.imu_bias, b.imu_bias);
                }
            }
        }

        type GetPose = fn(&SubMap) -> &Pose3;
        let members: [(&str, GetPose); 3] = [
            ("t_world_origin", |s| &s.t_world_origin),
            ("t_origin_endpoint_l", |s| &s.t_origin_endpoint_l),
            ("t_origin_endpoint_r", |s| &s.t_origin_endpoint_r),
        ];
        for (member, get) in members {
            let expected = load_matrices::<4, 4>(&file(member));
            let errors = self.submaps.iter().zip(&expected);
            let errors = errors.map(|(s, e)| pose_error(get(s), e));
            check(
                &format!("{name} {member}"),
                t.poses,
                errors.fold(0.0, f64::max),
            );
        }
        let expected = load_vectors::<12>(&file("sums"));
        let mut error = CloudError::default();
        for (submap, expected) in self.submaps.iter().zip(&expected) {
            let cloud = &submap.cloud;
            error.add(&(cloud_sums(cloud) - expected), cloud.points.len() as f64);
        }
        error.check(&format!("{name} submaps"), t.points);

        for &i in clouds {
            let cloud = &self.submaps[i].cloud;
            let expected = load_cloud(&format!("sub_mapping/{name}/{i}_"));
            let error = max_error(&cloud.points, &expected.points);
            check(&format!("{name} points {i} [m]"), 2e-12, error);
            let error = max_error(&cloud.normals, &expected.normals);
            check(&format!("{name} normals {i}"), 5e-9, error);
            let covs = cloud.covs.iter().zip(expected.covs.iter());
            let error = covs.map(|(a, b)| (a - b).amax()).fold(0.0, f64::max);
            check(&format!("{name} covs {i} [m²]"), 5e-9, error);
        }
    }

    /// The optimized poses, velocities and biases of all frames.
    fn check_frames(&self, tolerance: &Tolerance) {
        let name = self.name;
        let file = |file: &str| format!("sub_mapping/{name}/{file}.npy");
        let mut poses = load_matrices::<4, 4>(&file("t_world_imu")).into_iter();
        let mut velocities = load_vectors::<3>(&file("v_world_imu")).into_iter();
        let mut biases = load_vectors::<6>(&file("imu_bias")).into_iter();
        let (mut pose, mut velocity, mut bias) = (0.0_f64, 0.0_f64, 0.0_f64);
        for submap in &self.submaps {
            let (mut error, mut moved) = (0.0_f64, 0.0_f64);
            for (frame, odom_frame) in submap.frames.iter().zip(&submap.odom_frames) {
                error = error.max(pose_error(&frame.t_world_imu, &poses.next().unwrap()));
                let step = frame.t_world_imu.translation - odom_frame.t_world_imu.translation;
                moved = moved.max(step.norm());
                let difference = frame.v_world_imu - velocities.next().unwrap();
                velocity = velocity.max(difference.amax());
                let difference = frame.imu_bias.to_vector() - biases.next().unwrap();
                bias = bias.max(difference.amax());
            }
            println!(
                "{name} submap {}: moved {moved:.1e} m, error {error:.1e}",
                submap.id
            );
            pose = pose.max(error);
        }
        check(&format!("{name} poses [rad, m]"), tolerance.poses, pose);
        check(
            &format!("{name} velocities [m/s]"),
            tolerance.velocities,
            velocity,
        );
        check(&format!("{name} biases"), tolerance.poses, bias);
    }

    fn finish(&mut self) {
        if let Some(submap) = self.mapping.finish() {
            self.created_at.push(-1);
            self.submaps.push(submap);
        }
        assert_eq!(self.num_keyframes, self.keyframe_sums.len());
    }
}

/// The largest difference of the points, normals and covariances of a cloud.
///
/// Normals and covariances are far more sensitive than the points. If the neighbours of a point are spread
/// almost equally in two directions, rounding decides about its normal. In four keyframes of the whole bag
/// (frames 138, 674, 681, 801) moving all points by up to 1e-14 or 1e-13 m changes the sum of the normals by up
/// to 5e-7, nearly all of it from a single point. The differences to C++ are of the same size. So the limit is
/// one for the sum: it is one point that differs, no matter how many others there are.
#[derive(Default)]
struct CloudError {
    mean_point: f64,
    sum_of_normals_and_covs: f64,
}

impl CloudError {
    /// `difference` between two sums over `n` elements, which start with the position
    fn add<const N: usize>(&mut self, difference: &SVector<f64, N>, n: f64) {
        let max = |values: &[f64]| values.iter().fold(0.0, |max, x| f64::max(max, x.abs()));
        let (points, rest) = difference.as_slice().split_at(3);
        self.mean_point = self.mean_point.max(max(points) / n);
        self.sum_of_normals_and_covs = self.sum_of_normals_and_covs.max(max(rest));
    }

    fn check(&self, name: &str, points: f64) {
        check(&format!("{name}, mean point [m]"), points, self.mean_point);
        let error = self.sum_of_normals_and_covs;
        check(&format!("{name}, sum of normals, covariances"), 1e-6, error);
    }
}

struct Tolerance {
    /// Relative
    factors: f64,
    poses: f64,
    velocities: f64,
    /// Mean of the points of a submap, in metres. The optimized poses move them, so the mean can only agree as
    /// well as the poses.
    points: f64,
}

/// Without an optimization
const ROUNDING: Tolerance = Tolerance {
    factors: 0.0,
    poses: 1e-13,
    velocities: 1e-13,
    points: 2e-12,
};

/// The cost of the new factors differs by 1.2e-9 in one frame of the whole bag (449, `gpu_optimized`), and by less
/// than 2e-10 in all others. Moving the input points by up to 1e-14 m changes the difference in this frame to
/// 1.6e-9, by 1e-13 m to 4e-10. So it is rounding, probably of a normal as in [`CloudError`].
///
/// The poses differ by less than 3e-11, except for submap 52 of `gpu_optimized` with 5.3e-10. This is the length of
/// the last step of the optimizer, which C++ takes and this port does not. The linear model predicts that the cost of
/// 1684.8 changes by 7e-13, three units in the last place, and the step is only tried if that is a decrease. The
/// velocities (1.1e-9 m/s) are more sensitive, because the frames are only 0.1 s apart.
const OPTIMIZED: Tolerance = Tolerance {
    factors: 1e-8,
    poses: 1e-9,
    velocities: 2e-9,
    points: 1e-9,
};

fn cloud_of(frame: &EstimationFrame) -> PointCloud {
    PointCloud {
        points: frame.points.clone(),
        normals: frame.normals.clone(),
        covs: frame.covs.clone(),
    }
}

fn cloud_sums(cloud: &PointCloud) -> SVector<f64, 12> {
    let points: Vector3<f64> = cloud.points.iter().sum();
    let normals: Vector3<f64> = cloud.normals.iter().sum();
    let covs: Vector6<f64> = cloud.covs.iter().map(upper_triangle).sum();
    let sums = points.iter().chain(&normals).chain(&covs).copied();
    SVector::from_iterator(sums)
}

/// `[index, points, voxels of each level]`, and sums over the points and the voxels of all levels
fn summarize(
    keyframe: &Keyframe<CpuCloudMatching>,
    voxelmaps: &[Arc<GaussianVoxelMap>],
) -> (Vec<i64>, SVector<f64, 12>, SVector<f64, 9>) {
    let mut integers = vec![keyframe.index as i64, keyframe.cloud.points.len() as i64];
    let (mut mean, mut cov) = (Vector3::zeros(), Matrix3::zeros());
    for map in voxelmaps {
        integers.push(map.voxels().len() as i64);
        for voxel in map.voxels() {
            mean += voxel.mean;
            cov += voxel.cov;
        }
    }
    let cov = upper_triangle(&cov);
    let voxel_sums = SVector::from_iterator(mean.iter().chain(&cov).copied());
    (integers, cloud_sums(&keyframe.cloud), voxel_sums)
}

/// Runs all cases on the same frames. The smoothed trajectories are compared for the first case, which needs
/// `enable_imu`. They are the same in all others.
fn run(num_frames: usize, cases: &mut [Case]) {
    let file = |name: &str| format!("sub_mapping/gpu_default/{name}.npy");
    let imu_rate_num = load_i64(&file("imu_rate_num")).data;
    let mut imu_rate = load_vectors::<8>(&file("imu_rate")).into_iter();
    let (mut max_time, mut max_pose) = (0.0_f64, 0.0_f64);
    visit_bag(num_frames, |input| match input {
        Input::Imu(sample) => cases.iter_mut().for_each(|case| case.insert_imu(sample)),
        Input::Frame(frame) => {
            for case in &mut *cases {
                case.insert(&frame);
            }
            if frame.id > 0 {
                let trajectory = &cases[0].processed_frame().imu_rate_trajectory;
                assert_eq!(trajectory.len() as i64, imu_rate_num[frame.id - 1]);
                for (time, pose) in trajectory {
                    let expected = imu_rate.next().unwrap();
                    max_time = max_time.max((time - expected[0]).abs());
                    let expected = imu_rate_pose(&expected).to_matrix();
                    max_pose = max_pose.max(pose_error(pose, &expected));
                }
            }
        }
    });
    check("smoothed trajectories, times [s]", 0.0, max_time);
    check("smoothed trajectories, poses [rad, m]", 1e-13, max_pose);
}

/// Runs the first submaps of the bag.
fn check_start(names: &[&'static str]) {
    let mut cases: Vec<_> = names.iter().map(|name| Case::new(name)).collect();
    run(100, &mut cases);
    for case in cases {
        case.check(&[]);
    }
}

#[test]
fn submapping() {
    check_start(&[
        "gpu_default",
        "cpu_default",
        "cpu_optimized",
        "gpu_optimized",
        "displacement",
        "no_imu",
        "no_imu_default",
    ]);
}

/// Optimizes with all points instead of every tenth.
#[test]
#[ignore = "takes half a minute"]
fn all_points() {
    check_start(&["gpu_optimized_full", "cpu_optimized_full"]);
}

/// `cargo test --release -p glim-mapping --test sub_mapping -- --ignored --nocapture`
#[test]
#[ignore = "takes minutes"]
fn whole_bag() {
    let names = [
        "gpu_default",
        "cpu_default",
        "cpu_optimized",
        "gpu_optimized",
        "displacement",
        "no_imu",
        "no_imu_default",
    ];
    let mut cases = names.map(Case::new);
    run(usize::MAX, &mut cases);
    for case in &mut cases {
        case.finish();
        let clouds: &[usize] = match case.name {
            "gpu_default" => &[0],
            "cpu_default" => &[1],
            _ => &[],
        };
        case.check(clouds);
    }
}

/// The sensor is covered. [`CloudMatching`] must never see an empty cloud, the one of the GPU would panic.
#[test]
fn scans_without_points() {
    struct NoMatching;
    impl CloudMatching for NoMatching {
        type Cloud = ();
        type VoxelMap = ();
        const FACTOR_TYPE: &'static str = "none";
        const VOXELIZE_ALL_POINTS: bool = false;
        fn cloud(&self, _: &PointCloud) {
            panic!("no points");
        }
        fn voxelmap(&self, _: &(), _: f64) {
            unreachable!();
        }
        fn overlap_union(&self, _: &[(&(), Pose3)], _: &()) -> f64 {
            unreachable!();
        }
        fn factor(&self, _: [Key; 2], _: &Arc<()>, _: &Arc<()>) -> Box<dyn Factor> {
            unreachable!();
        }
        fn factor_to_fixed(&self, _: &Pose3, _: Key, _: &Arc<()>, _: &Arc<()>) -> Box<dyn Factor> {
            unreachable!();
        }
    }

    let directory = golden_dir().join("../sub_mapping/gpu_optimized");
    let params = SubMappingParams::open(&GlobalConfig::open(&directory).unwrap()).unwrap();
    let mut mapping = SubMapping::new(params, NoMatching);
    // There is no IMU data either.
    for frame in &load_frames()[..4] {
        assert!(mapping.insert_frame(frame).is_none());
    }
    let submap = mapping.finish().unwrap();
    assert_eq!(submap.frames.len(), 3);
    assert!(submap.cloud.points.is_empty());
    for (frame, odom_frame) in submap.frames.iter().zip(&submap.odom_frames) {
        let step = odom_frame.t_world_imu.between(&frame.t_world_imu);
        assert!(step.log().amax() < 1e-2, "{step:?}");
    }
}
