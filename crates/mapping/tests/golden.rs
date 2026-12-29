//! Comparison with `golden/data/mapping` from C++.

mod common;

use std::path::{Path, PathBuf};

use common::*;
use glim_config::Config;
use glim_golden::{load_f64, load_i64, load_matrices, load_vectors};
use glim_lie::Pose3;
use glim_mapping::{
    LoopEvaluation, PassthroughSubMapping, PassthroughSubMappingParams, PoseGraphMapping,
    PoseGraphMappingParams, SubMap,
};
use glim_odometry::EstimationFrame;
use nalgebra::{SVector, Vector3, Vector6};

fn read_config(path: &str) -> Config {
    Config::read(&golden_dir().join(path)).unwrap()
}

/// Passes the first `num_frames` odometry frames with their points to `visit`.
fn visit_frames(num_frames: usize, mut visit: impl FnMut(EstimationFrame)) {
    visit_bag(num_frames, |input| {
        if let Input::Frame(frame) = input {
            visit(*frame);
        }
    });
}

/// Runs a submapping and compares its state after every frame.
struct SubMappingTest {
    dir: String,
    mapping: PassthroughSubMapping,
    /// `[keyframes, voxels]`
    states: Vec<i64>,
    /// The number of the frame that completed each submap
    created_at: Vec<i64>,
    submaps: Vec<SubMap>,
}

impl SubMappingTest {
    fn new(name: &str, config: &str) -> Self {
        let params = PassthroughSubMappingParams::from_config(&read_config(config));
        Self {
            dir: format!("mapping/submapping/{name}"),
            mapping: PassthroughSubMapping::new(params),
            states: load_i64(&format!("mapping/submapping/{name}/state.npy")).data,
            created_at: Vec::new(),
            submaps: Vec::new(),
        }
    }

    fn insert(&mut self, frame: &EstimationFrame) {
        if let Some(submap) = self.mapping.insert_frame(frame) {
            self.created_at.push(frame.id as i64);
            self.submaps.push(submap);
        }
        let (keyframes, voxels) = self.mapping.progress();
        let expected = &self.states[2 * frame.id..][..2];
        let state = [keyframes as i64, voxels as i64];
        assert_eq!(state, expected, "{} frame {}", self.dir, frame.id);
    }

    fn finish(&mut self) {
        if let Some(submap) = self.mapping.finish() {
            self.created_at.push(-1);
            self.submaps.push(submap);
        }
    }

    /// Compares the submaps so far. `clouds`: those with all points in the golden data.
    ///
    /// The points of the odometry frames are recomputed here and differ from C++ by up to 3e-13 m. Where the
    /// neighbours of a point are spread almost equally in two directions, its normal is very sensitive:
    /// moving all points of the first 100 frames by up to 1e-14 m changes the worst normal by 5e-10, and
    /// 1e-13 m by 2e-9.
    fn check(&self, clouds: &[usize]) {
        let dir = &self.dir;
        let ints = |name: &str| load_i64(&format!("{dir}/{name}.npy")).data;
        let poses = |name: &str| load_matrices::<4, 4>(&format!("{dir}/{name}.npy"));
        let n = self.submaps.len();
        let num_points = self.submaps.iter().map(|s| s.cloud.points.len() as i64);
        let num_frames = self.submaps.iter().map(|s| s.frames.len() as i64);
        assert_eq!(self.created_at, ints("created_at")[..n], "{dir}");
        assert_eq!(num_points.collect::<Vec<_>>(), ints("num_points")[..n]);
        assert_eq!(num_frames.collect::<Vec<_>>(), ints("num_frames")[..n]);

        type GetPose = fn(&SubMap) -> &Pose3;
        let members: [(&str, GetPose); 3] = [
            ("t_world_origin", |s| &s.t_world_origin),
            ("t_origin_endpoint_l", |s| &s.t_origin_endpoint_l),
            ("t_origin_endpoint_r", |s| &s.t_origin_endpoint_r),
        ];
        for (name, get) in members {
            let expected = poses(name);
            let errors = self.submaps.iter().zip(&expected);
            let errors = errors.map(|(s, e)| pose_error(get(s), e));
            check(&format!("{dir} {name}"), 1e-13, errors.fold(0.0, f64::max));
        }

        // All other submaps are compared by the mean of their points, normals and covariances.
        let sums = load_vectors::<12>(&format!("{dir}/sums.npy"));
        let errors = self.submaps.iter().zip(&sums).map(|(submap, expected)| {
            assert!(submap.id < n);
            let cloud = &submap.cloud;
            let points: Vector3<f64> = cloud.points.iter().sum();
            let normals: Vector3<f64> = cloud.normals.iter().sum();
            let covs: Vector6<f64> = cloud.covs.iter().map(upper_triangle).sum();
            let sums = points.iter().chain(&normals).chain(&covs).copied();
            let sums = SVector::<f64, 12>::from_iterator(sums);
            (sums - expected).amax() / cloud.points.len() as f64
        });
        let error = errors.fold(0.0, f64::max);
        check(&format!("{dir} means of {n} submaps"), 1e-11, error);

        for &i in clouds {
            let cloud = &self.submaps[i].cloud;
            let expected = load_cloud(&format!("{dir}/{i}_"));
            let error = max_error(&cloud.points, &expected.points);
            check(&format!("{dir} points {i} [m]"), 2e-12, error);
            let error = max_error(&cloud.normals, &expected.normals);
            check(&format!("{dir} normals {i}"), 5e-9, error);
            let covs = cloud.covs.iter().zip(expected.covs.iter());
            let error = covs.map(|(a, b)| (a - b).amax()).fold(0.0, f64::max);
            check(&format!("{dir} covs {i} [m²]"), 5e-9, error);
        }
    }
}

/// The first submaps of the bag, with the default parameters and with others.
#[test]
fn submapping() {
    let mut default = SubMappingTest::new("default", "config/config_sub_mapping_passthrough.json");
    let mut options = SubMappingTest::new(
        "options",
        "submapping/options/config_sub_mapping_passthrough.json",
    );
    visit_frames(100, |frame| {
        default.insert(&frame);
        options.insert(&frame);
    });
    default.check(&[0, 2]);
    options.finish();
    options.check(&[]);
}

/// Runs the global mapping and compares everything after each submap.
///
/// Most registrations agree to 1e-12. In some, rounding decides whether the optimizer takes its last step,
/// which moves the pose by 4e-9 to 8e-9. Changing the initial guess by 1e-15 makes these jump between the
/// result of C++ and the other one: `few_gicp` 2-6, `few_drift` 2-11 and `few_vgicp` 5-12. Up to 6e-10 of
/// that arrives in the poses of the submaps, because a loop factor is much weaker than the odometry.
fn check_global_mapping(case: &str, submaps: &[SubMap]) -> PoseGraphMapping {
    let dir = format!("mapping/global/{case}");
    let file = |name: &str| format!("{dir}/{name}.npy");
    let config = read_config(&format!(
        "global/{case}/config_global_mapping_pose_graph.json"
    ));
    let mut mapping = PoseGraphMapping::new(PoseGraphMappingParams::from_config(&config));

    let found = load_i64(&file("found")).data;
    let found = found.as_chunks::<3>().0;
    let init = load_matrices::<4, 4>(&file("init_t_target_source"));
    let evaluated = load_i64(&file("evaluated")).data;
    let evaluated = evaluated.as_chunks::<4>().0;
    let inlier_fractions = load_f64(&file("inlier_fractions")).data;
    let results = load_matrices::<4, 4>(&file("t_target_source"));
    let mut poses = load_matrices::<4, 4>(&file("t_world_origin")).into_iter();
    let mut poses_error = |mapping: &PoseGraphMapping| {
        let errors = mapping.submaps().iter().zip(poses.by_ref());
        let errors = errors.map(|(submap, e)| pose_error(&submap.t_world_origin, &e));
        errors.fold(0.0, f64::max)
    };

    let (mut max_init, mut max_result, mut max_pose): (f64, f64, f64) = (0.0, 0.0, 0.0);
    let (mut num_evaluated, mut num_jumps) = (0, 0);
    for (step, drift) in load_matrices::<4, 4>(&file("drift")).iter().enumerate() {
        let drift = Pose3::from_matrix(drift);
        let mut submap = submaps[step].clone();
        submap.t_world_origin = drift.compose(&submap.t_world_origin);
        for frame in &mut submap.frames {
            frame.t_world_imu = drift.compose(&frame.t_world_imu);
        }

        let evaluations = mapping.insert_submap(submap);
        let error = poses_error(&mapping);
        max_pose = max_pose.max(error);

        // Every candidate that Rust knows is one that C++ found.
        let known = evaluations.iter().map(|e| &e.candidate);
        for candidate in known.chain(mapping.waiting_candidates()) {
            let ids = [candidate.target as i64, candidate.source as i64];
            let i = found.iter().position(|f| f[1..] == ids).unwrap();
            assert!(found[i][0] <= step as i64);
            max_init = max_init.max(pose_error(&candidate.init_t_target_source, &init[i]));
        }

        let expected = evaluated.iter().filter(|e| e[0] == step as i64).count();
        assert_eq!(evaluations.len(), expected, "{case} step {step}");
        for LoopEvaluation {
            candidate,
            t_target_source,
            inlier_fraction,
            accepted,
        } in evaluations
        {
            let i = num_evaluated;
            num_evaluated += 1;
            let ids = [candidate.target as i64, candidate.source as i64];
            assert_eq!(ids, evaluated[i][1..3], "{case} step {step}");
            assert_eq!(accepted, evaluated[i][3] == 1);
            assert_eq!(inlier_fraction, inlier_fractions[i], "{case} {ids:?}");
            let error = pose_error(&t_target_source, &results[i]);
            println!("{case} {ids:?} {inlier_fraction:.3} {accepted} {error:.1e}");
            max_result = max_result.max(error);
            num_jumps += usize::from(error > 1e-11);
        }
    }
    mapping.optimize();
    max_pose = max_pose.max(poses_error(&mapping));
    assert!(poses.next().is_none());

    assert_eq!(num_evaluated, evaluated.len());
    let num_dropped = found.len() - num_evaluated - mapping.waiting_candidates().len();
    println!(
        "{case}: {} found, {num_evaluated} evaluated, {} waiting, {num_dropped} dropped",
        found.len(),
        mapping.waiting_candidates().len()
    );
    check(&format!("{case} candidates [rad, m]"), 2e-9, max_init);
    check(&format!("{case} registration [rad, m]"), 2e-8, max_result);
    check(&format!("{case} submap poses [rad, m]"), 2e-9, max_pose);
    assert!(num_jumps <= 2, "{case}: {num_jumps} registrations differ");
    mapping
}

/// Checks the last step, which C++ does not have: the candidates that are still waiting. `mapping` is as
/// [`check_global_mapping`] left it, and `submaps` are those of the odometry, without the drift of the case.
/// Returns the error before and after, in metres.
fn check_finish(case: &str, mut mapping: PoseGraphMapping, submaps: &[SubMap]) -> [f64; 2] {
    let odometry = |target: usize, source: usize| {
        let target = &submaps[target].t_world_origin;
        target.between(&submaps[source].t_world_origin)
    };
    // From the second submap to the last one.
    let error = |mapping: &PoseGraphMapping| {
        let last = submaps.len() - 1;
        let [a, b] = [1, last].map(|i| &mapping.submaps()[i].t_world_origin);
        (a.between(b).translation - odometry(1, last).translation).norm()
    };
    let before = error(&mapping);
    let waiting = mapping.waiting_candidates().to_vec();
    assert!(!waiting.is_empty());

    let evaluations = mapping.finish();
    let after = error(&mapping);
    println!(
        "{case}: {} at the end, {before:.4} -> {after:.4} m",
        waiting.len()
    );

    let evaluated = evaluations.iter().map(|evaluation| evaluation.candidate);
    assert!(evaluated.eq(waiting));
    assert!(mapping.waiting_candidates().is_empty());
    for evaluation in evaluations.iter().filter(|e| e.accepted) {
        let candidate = &evaluation.candidate;
        let expected = odometry(candidate.target, candidate.source);
        let error = |pose: &Pose3| pose.local_coordinates(&expected).norm();
        let (init, result) = (
            error(&candidate.init_t_target_source),
            error(&evaluation.t_target_source),
        );
        let ids = [candidate.target, candidate.source];
        println!("{case} {ids:?} {init:.3} -> {result:.3} [rad, m]");
        assert!(result < 0.1);
    }
    // They have an effect at once.
    assert!(evaluations.iter().any(|e| e.accepted) && after != before);
    [before, after]
}

/// 13 thinned submaps from the places that the bag visits more than once.
fn load_few_submaps() -> Vec<SubMap> {
    let frames = load_frames();
    let poses = load_matrices::<4, 4>("mapping/few/poses.npy");
    let poses: Vec<_> = poses.iter().map(Pose3::from_matrix).collect();
    let frame_ids = load_i64("mapping/few/frame_ids.npy").data;
    let submaps = poses.as_chunks::<3>().0.iter();
    submaps
        .zip(frame_ids.as_chunks::<3>().0)
        .enumerate()
        .map(|(id, (poses, frame_ids))| SubMap {
            id,
            t_world_origin: poses[0],
            t_origin_endpoint_l: poses[1],
            t_origin_endpoint_r: poses[2],
            cloud: load_cloud(&format!("mapping/few/{id}_")),
            frames: frame_ids.map(|i| frames[i as usize].clone()).to_vec(),
            odom_frames: frame_ids.map(|i| frames[i as usize].clone()).to_vec(),
        })
        .collect()
}

#[test]
fn global_mapping() {
    let submaps = load_few_submaps();
    for case in [
        "few_gicp",
        "few_drift",
        "few_drift_gicp",
        "few_buffer",
        "few_disabled",
    ] {
        let mapping = check_global_mapping(case, &submaps);
        match case {
            "few_drift" => {
                let [before, after] = check_finish(case, mapping, &submaps);
                assert!(after < before - 0.01);
            }
            // The candidates that were dropped stay dropped.
            "few_buffer" => {
                check_finish(case, mapping, &submaps);
            }
            _ => {}
        }
    }

    let mapping = check_global_mapping("few_vgicp", &submaps);
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("few_vgicp");
    mapping.save(&directory).unwrap();
    check_dump(&directory, &golden_dir().join("global/few_vgicp/dump"));
}

/// Compares all files in a directory of C++.
fn check_dump(actual: &Path, expected: &Path) {
    for entry in std::fs::read_dir(expected).unwrap() {
        let path = entry.unwrap().path();
        let actual = actual.join(path.file_name().unwrap());
        if path.is_dir() {
            check_dump(&actual, &path);
            continue;
        }
        let (a, b) = (
            std::fs::read(&actual).unwrap(),
            std::fs::read(&path).unwrap(),
        );
        assert!(
            a == b,
            "{} differs from {}",
            actual.display(),
            path.display()
        );
    }
}

/// The whole bag through both stages:
/// `cargo test --release -p glim-mapping -- --ignored --nocapture`
#[test]
#[ignore = "takes half a minute"]
fn whole_bag() {
    let mut test = SubMappingTest::new("default", "config/config_sub_mapping_passthrough.json");
    visit_frames(usize::MAX, |frame| test.insert(&frame));
    test.finish();
    test.check(&[0, 2]);
    for case in ["bag_vgicp", "bag_gicp", "bag_drift"] {
        let mapping = check_global_mapping(case, &test.submaps);
        let [before, after] = check_finish(case, mapping, &test.submaps);
        if case == "bag_drift" {
            assert!(before > 1.0 && after < 0.97);
        }
    }
}
