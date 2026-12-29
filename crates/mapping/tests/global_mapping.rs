//! Comparison of the global mapping by matching cost with `golden/data/global_mapping` from C++, and a map
//! that is saved and loaded in between.
//!
//! C++ ran with VGICP on the CPU also for the GPU preset, `config_global_mapping_gpu.json`.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::global_case::{Case, load_submap};
use common::{check, golden_dir, pose_error};
use glim_golden::{load_i64, load_matrices, load_vectors};
use glim_graph::{Key, Variable};
use glim_lie::Pose3;
use glim_mapping::{
    CpuCloudMatching, GlobalMapping, Information, MapFactor, PointCloud, SubMap, read_points,
};
use glim_smoother::{symbol, symbol_letter};
use nalgebra::SVector;

type Mapping = GlobalMapping<CpuCloudMatching>;

/// A key as the dump tool writes it.
fn key_number(key: Key) -> i64 {
    let letter = symbol_letter(key);
    1000 * letter as i64 + (key - symbol(letter, 0)) as i64
}

/// `[kind, keys]`, as the dump tool writes them, with one row for each voxelmap.
fn factor_rows(factors: &[MapFactor], levels: usize) -> Vec<[i64; 6]> {
    let rows = factors.iter().flat_map(|factor| {
        let (kind, count) = match factor {
            MapFactor::Damping { .. } => (0, 1),
            MapFactor::Between { .. } => (1, 1),
            MapFactor::Prior { .. } => (2, 1),
            MapFactor::RotateVector { .. } => (3, 1),
            MapFactor::Imu { .. } => (4, 1),
            MapFactor::Matching { .. } => (5, levels),
        };
        let mut row = [kind, 0, 0, 0, 0, 0];
        for (number, key) in row[1..].iter_mut().zip(factor.keys()) {
            *number = key_number(key);
        }
        std::iter::repeat_n(row, count)
    });
    rows.collect()
}

/// The largest allowed differences: poses after each step, variables at the end, relative pose from GICP and
/// its information matrix (relative).
struct Tolerances {
    poses: f64,
    variables: f64,
    registration: f64,
    information: f64,
}

/// Runs a case like the dump tool and compares with C++ after each step.
fn check_case(name: &str, tolerances: &Tolerances) -> Mapping {
    let case = Case::load(name);
    let mut poses = load_matrices::<4, 4>(&case.file("t_world_origin")).into_iter();
    let num_factors = load_i64(&case.file("num_factors")).data;
    let factors = load_i64(&case.file("factors")).data;
    let factors = factors.as_chunks::<6>().0;

    let start = std::time::Instant::now();
    let mut mapping = case.start(CpuCloudMatching);
    let mut max_pose: f64 = 0.0;
    let mut max_relative: f64 = 0.0;
    let mut worst_step = 0;
    let mut steps = num_factors.iter().enumerate();
    let mut compare = |mapping: &Mapping| {
        let (step, &num_factors) = steps.next().unwrap();
        let rows = factor_rows(mapping.factors(), case.params.submap_voxelmap_levels);
        assert_eq!(rows.len(), num_factors as usize, "{name} step {step}");
        assert_eq!(rows, factors[..rows.len()], "{name} step {step}");
        let mut first: Option<Pose3> = None;
        for submap in mapping.submaps() {
            let expected = poses.next().unwrap();
            let expected_pose = Pose3::from_matrix(&expected);
            let expected_first = first.get_or_insert(expected_pose);
            let relative = mapping.submaps()[0]
                .t_world_origin
                .between(&submap.t_world_origin);
            let expected_relative = expected_first.between(&expected_pose).to_matrix();
            max_relative = max_relative.max(pose_error(&relative, &expected_relative));
            let error = pose_error(&submap.t_world_origin, &expected);
            if error > max_pose {
                (max_pose, worst_step) = (error, step);
            }
        }
    };
    for submap in &case.submaps {
        mapping.insert_submap(submap.clone()).unwrap();
        compare(&mapping);
    }
    for _ in 0..3 {
        mapping.optimize().unwrap();
        compare(&mapping);
    }
    mapping
        .find_overlapping_submaps(case.params.min_implicit_loop_overlap)
        .unwrap();
    compare(&mapping);
    mapping.optimize().unwrap();
    compare(&mapping);
    println!("{name}: {:.1?}, worst step {worst_step}", start.elapsed());
    check(
        &format!("{name} poses [rad, m]"),
        tolerances.poses,
        max_pose,
    );

    let keys = load_i64(&case.file("keys")).data;
    let values = load_vectors::<12>(&case.file("values"));
    let estimate = mapping.calculate_estimate().unwrap();
    assert_eq!(estimate.len(), keys.len());
    let expected = keys.iter().zip(&values);
    let errors = estimate.iter().zip(expected).map(|((key, value), e)| {
        assert_eq!(key_number(key), *e.0);
        let mut numbers = SVector::<f64, 12>::zeros();
        match value {
            Variable::Pose3(pose) => {
                let rows = pose.to_matrix().fixed_rows::<3>(0).transpose();
                numbers.copy_from_slice(rows.as_slice());
            }
            Variable::Vector3(v) => numbers.fixed_rows_mut::<3>(0).copy_from(v),
            Variable::Bias(bias) => numbers.fixed_rows_mut::<6>(0).copy_from(bias),
        }
        (numbers - e.1).amax()
    });
    let error = errors.fold(0.0, f64::max);
    check(&format!("{name} variables"), tolerances.variables, error);

    check_relative_poses(&case, &mapping, tolerances);
    if case.submaps.len() == 38 {
        print_drift(&case, &mapping);
    }
    mapping
}

/// Compares the measured poses between two submaps, or a submap and its ends.
fn check_relative_poses(case: &Case, mapping: &Mapping, tolerances: &Tolerances) {
    let measured = load_matrices::<4, 4>(&case.file("between_measured"));
    let information = load_matrices::<6, 6>(&case.file("between_information"));
    let mut expected = measured.iter().zip(&information);
    let (mut max_pose, mut max_information): (f64, f64) = (0.0, 0.0);
    for factor in mapping.factors() {
        if let MapFactor::Between {
            measured: Variable::Pose3(pose),
            information,
            ..
        } = factor
        {
            let (expected_pose, expected_information) = expected.next().unwrap();
            max_pose = max_pose.max(pose_error(pose, expected_pose));
            let information = match information {
                Information::Isotropic(p) => nalgebra::Matrix6::identity() * *p,
                Information::Full(m) => **m,
            };
            let error = (information - expected_information).amax() / expected_information.amax();
            max_information = max_information.max(error);
        }
    }
    assert!(expected.next().is_none());
    let name = &case.name;
    let tolerance = tolerances.registration;
    check(&format!("{name} relative poses"), tolerance, max_pose);
    let tolerance = tolerances.information;
    check(&format!("{name} information"), tolerance, max_information);
}

/// How far submap 37 is from where the undisturbed odometry sees it, relative to submap 1. The sensor passes
/// both at the same place.
fn print_drift(case: &Case, mapping: &Mapping) {
    fn error<C>(submaps: &[SubMap<C>]) -> f64 {
        let motion = |a: &Pose3, b: &Pose3| a.between(b).translation;
        let truth = [1, 37].map(|i| load_submap(i).t_world_origin);
        let result = [1, 37].map(|i| submaps[i].t_world_origin);
        (motion(&result[0], &result[1]) - motion(&truth[0], &truth[1])).norm()
    }
    println!(
        "{}: submaps 1-37 off by {:.4} m before, {:.4} m after",
        case.name,
        error(&case.submaps),
        error(mapping.submaps())
    );
}

/// All tolerances are for rounding.
const TOLERANCES: Tolerances = Tolerances {
    poses: 1e-10,
    variables: 1e-10,
    registration: 1e-10,
    information: 1e-12,
};

/// All submaps of the bag with GLIM's default configuration, but with VGICP on the CPU. Each has 4000 points
/// left, since C++ needs 136 bytes per point and factor. `gpu_preset_dense` are 10 submaps with all points.
#[test]
fn gpu_preset() {
    check_case("gpu_preset_dense", &TOLERANCES);
    let mut mapping = check_case("gpu_preset", &TOLERANCES);

    // The files. C++ calls `optimize` when it saves a map.
    mapping.optimize().unwrap();
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("gpu_preset");
    mapping.save(&directory).unwrap();
    let expected = golden_dir().join("../global_mapping/cases/gpu_preset");
    let read =
        |directory: &Path, file: &str| std::fs::read_to_string(directory.join(file)).unwrap();
    for file in ["odom_lidar", "odom_imu", "traj_lidar", "traj_imu"].map(|f| format!("{f}.txt")) {
        assert!(read(&directory, &file) == read(&expected, &file), "{file}");
    }
    // C++ writes the pairs in the order of a hash map.
    let sorted_lines = |directory: &Path| {
        let text = read(directory, "graph.txt");
        let mut lines: Vec<String> = text.lines().map(String::from).collect();
        lines.sort();
        lines
    };
    assert_eq!(sorted_lines(&directory), sorted_lines(&expected));
}

#[test]
fn cpu_preset() {
    check_case("cpu_preset", &TOLERANCES);
}

/// With a drift of 11 degrees and 2 m, the same as `bag_drift` of the pose graph.
#[test]
fn drift() {
    check_case("drift", &TOLERANCES);
    check_case("drift_cpu", &TOLERANCES);
}

#[test]
fn other_settings() {
    for name in [
        "no_imu",
        "small_overlap",
        "between_none",
        "options",
        "disabled",
    ] {
        check_case(name, &TOLERANCES);
    }
}

/// The linear system can not be solved, because nothing holds the first submap.
///
/// After the recovery, only a damping of 1e3 holds the map as a whole. That is little compared with the
/// matching cost, so rounding moves all submaps together. Relative to the first one they agree to 3e-12.
#[test]
fn recovery_at_the_first_submap() {
    let common_motion = Tolerances {
        poses: 5e-9,
        variables: 5e-9,
        ..TOLERANCES
    };
    let mapping = check_case("undamped", &common_motion);
    assert_eq!(num_dampings(&mapping), 2);
}

/// Submaps with only two points, which leave one direction of the third submap open.
///
/// Only the first three can be compared. With the fourth, another submap than the damped one is open, because
/// GTSAM names the first variable of the clique, not the one that failed. The matrix stays singular whatever
/// the damping (smallest eigenvalue ±1e-6, largest 1e10), and rounding decides after how many attempts
/// Cholesky passes: 5 in C++, more than 20 here.
#[test]
fn recovery_in_the_middle() {
    let case = Case::load("recovery");
    let poses = load_matrices::<4, 4>(&case.file("t_world_origin"));
    let factors = load_i64(&case.file("factors")).data;
    let num_factors = load_i64(&case.file("num_factors")).data;

    let mut mapping = case.start(CpuCloudMatching);
    for submap in &case.submaps[..3] {
        mapping.insert_submap(submap.clone()).unwrap();
    }
    assert_eq!(num_dampings(&mapping), 2);
    let rows = factor_rows(mapping.factors(), 1);
    assert_eq!(rows.len(), num_factors[2] as usize);
    assert_eq!(rows, factors.as_chunks::<6>().0[..rows.len()]);
    // Those after the first submap and after the second come before.
    let pairs = mapping.submaps().iter().zip(&poses[1 + 2..]);
    let errors = pairs.map(|(submap, expected)| pose_error(&submap.t_world_origin, expected));
    let error = errors.fold(0.0, f64::max);
    check("recovery poses [rad, m]", 1e-10, error);
}

/// The factors are linearized in parallel, and the points of each factor too.
#[test]
fn does_not_depend_on_the_number_of_threads() {
    let mut case = Case::load("gpu_preset_dense");
    case.submaps.truncate(6);
    let run = |num_threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(num_threads);
        pool.build().unwrap().install(|| {
            let mut mapping = case.start(CpuCloudMatching);
            for submap in &case.submaps {
                mapping.insert_submap(submap.clone()).unwrap();
            }
            let estimate = mapping.calculate_estimate().unwrap();
            let values = estimate.iter().map(|(key, value)| (key, *value));
            values.collect::<Vec<_>>()
        })
    };
    let expected = run(1);
    for num_threads in [2, 3, 8] {
        // For floats without NaN this is a bitwise comparison.
        assert!(run(num_threads) == expected, "{num_threads} threads");
    }
}

/// The sensor is covered for a while. The submap stays where the odometry puts it.
#[test]
fn submap_without_points() {
    let mut case = Case::load("gpu_preset");
    case.submaps.truncate(4);
    case.submaps[2].cloud = PointCloud::default();
    let expected: Vec<_> = case.submaps.iter().map(|s| s.t_world_origin).collect();
    let mut mapping = case.start(CpuCloudMatching);
    for submap in &case.submaps {
        mapping.insert_submap(submap.clone()).unwrap();
    }
    mapping.find_overlapping_submaps(0.2).unwrap();
    let pairs = mapping.factors().iter().filter_map(|factor| match factor {
        MapFactor::Matching { target, source } => Some((*target, *source)),
        _ => None,
    });
    assert_eq!(pairs.collect::<Vec<_>>(), [(0, 1), (0, 3), (1, 3)]);
    for (submap, expected) in mapping.submaps().iter().zip(&expected) {
        let error = pose_error(&submap.t_world_origin, &expected.to_matrix());
        assert!(error < 0.05, "submap {}: {error}", submap.id);
    }
}

fn num_dampings(mapping: &Mapping) -> usize {
    let factors = mapping.factors().iter();
    factors
        .filter(|f| matches!(f, MapFactor::Damping { .. }))
        .count()
}

/// Saves a map in the middle of a case, loads it, and gives the rest of the submaps to both.
fn check_loaded_map(case: &Case, num_before: usize, tolerance: f64) {
    let name = &case.name;
    let mut original = case.start(CpuCloudMatching);
    for submap in &case.submaps[..num_before] {
        original.insert_submap(submap.clone()).unwrap();
    }
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("saved_{name}"));
    original.save(&directory).unwrap();

    let mut loaded = Mapping::load(case.params.clone(), CpuCloudMatching, &directory).unwrap();
    // No digit is lost.
    assert_eq!(loaded.factors(), original.factors());
    assert_eq!(loaded.linearization_point(), original.linearization_point());
    for (a, b) in loaded.submaps().iter().zip(original.submaps()) {
        assert!(a.cloud.points == b.cloud.points && a.cloud.normals == b.cloud.normals);
        assert!(a.cloud.covs == b.cloud.covs);
        for (a, b) in a.frames.iter().zip(&b.frames) {
            assert_eq!(a.stamp, b.stamp);
            assert_eq!(a.t_world_imu, b.t_world_imu);
        }
    }

    // The poses in `data.txt` have six digits.
    let points = read_points(&directory).unwrap();
    let expected = original.export_points();
    assert_eq!(points.len(), expected.len());
    let errors = points.iter().zip(&expected).map(|(a, b)| (a - b).norm());
    check("points of the saved map", 1e-3, errors.fold(0.0, f64::max));

    let last = &case.submaps[num_before - 1].frames;
    let end = last[last.len() - 1].stamp;
    for sample in case.imu.iter().filter(|sample| sample.stamp > end) {
        loaded.insert_imu(*sample);
    }
    let difference = |a: &Mapping, b: &Mapping| {
        let pairs = a.submaps().iter().zip(b.submaps());
        let errors =
            pairs.map(|(a, b)| pose_error(&a.t_world_origin, &b.t_world_origin.to_matrix()));
        errors.fold(0.0, f64::max)
    };
    let mut errors = vec![difference(&loaded, &original)];
    for submap in &case.submaps[num_before..] {
        original.insert_submap(submap.clone()).unwrap();
        loaded.insert_submap(submap.clone()).unwrap();
        errors.push(difference(&loaded, &original));
    }
    assert_eq!(loaded.factors().len(), original.factors().len());
    let same = loaded.factors().iter().zip(original.factors());
    assert!(same.clone().all(|(a, b)| a.keys() == b.keys()));
    let texts: Vec<String> = errors.iter().map(|e| format!("{e:.0e}")).collect();
    println!("{name}: {}", texts.join(" "));
    let error = errors.into_iter().fold(0.0, f64::max);
    check(&format!("{name} loaded and continued"), tolerance, error);
}

#[test]
fn loaded_map_continues() {
    // The points of the golden data are f32 from the beginning, so the file has them exactly.
    let mut case = Case::load("drift");
    check_loaded_map(&case, 20, 1e-10);

    // Others are rounded, by up to 2e-6 m at 30 m. A few of the 5 million pairs of a point and a voxel change
    // with it, because the point is at the border. Moving the points in memory by 1e-6 m does the same
    // (1.7e-5), while 1e-9 m is too little for that (5e-11).
    for submap in &mut case.submaps {
        let moved = submap.cloud.points.iter().map(|p| p.add_scalar(1.0 / 3.0));
        submap.cloud.points = Arc::new(moved.collect());
    }
    case.name = "drift, f64 points".into();
    check_loaded_map(&case, 20, 5e-5);
}

#[test]
fn damaged_file_is_refused() {
    let case = Case::load("between_none");
    let mut mapping = case.start(CpuCloudMatching);
    for submap in &case.submaps[..2] {
        mapping.insert_submap(submap.clone()).unwrap();
    }
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("damaged");
    mapping.save(&directory).unwrap();
    let file = directory.join("state.txt");
    let text = std::fs::read_to_string(&file).unwrap();
    let load = || Mapping::load(case.params.clone(), CpuCloudMatching, &directory);
    assert!(load().is_ok());

    // Cut off in the middle of a line
    std::fs::write(&file, &text[..text.len() - 20]).unwrap();
    let error = load().err().unwrap();
    assert!(error.to_string().contains("state.txt, line"), "{error}");
}
