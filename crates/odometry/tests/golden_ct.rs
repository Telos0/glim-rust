//! Comparison of the continuous-time odometry with `golden/data/ct` from C++.

use std::path::Path;
use std::sync::Arc;

use glim_config::GlobalConfig;
use glim_golden::{load_f64, load_i64, load_matrices, load_vectors};
use glim_graph::{Factor, GaussianFactor, HessianFactor, Values};
use glim_lie::Pose3;
use glim_odometry::{CtGicpFactor, CtOdometry, CtOdometryParams};
use glim_points::{IVox, find_neighbors};
use glim_preprocess::PreprocessedFrame;
use nalgebra::{Matrix3, SVector, Vector3, Vector6};

/// Prints the difference (see it with `--nocapture`) and checks it.
fn check(name: &str, tolerance: f64, error: f64) {
    println!("{name:<44} {error:.1e}  tolerance {tolerance:.0e}");
    // Also fails for NaN.
    assert!(error <= tolerance, "{name}: {error:e} > {tolerance:e}");
}

fn load_poses(name: &str) -> Vec<Pose3> {
    let matrices = load_matrices(name);
    matrices.iter().map(Pose3::from_matrix).collect()
}

fn max(errors: impl Iterator<Item = f64>) -> f64 {
    errors.fold(0.0, f64::max)
}

fn values(begin: Pose3, end: Pose3) -> Values {
    let mut values = Values::new();
    values.insert(0, begin);
    values.insert(1, end);
    values
}

fn hessian(factor: &mut CtGicpFactor, values: &Values) -> HessianFactor {
    match factor.linearize(values) {
        GaussianFactor::Hessian(factor) => factor,
        GaussianFactor::Jacobian(_) => unreachable!(),
    }
}

/// A scan and a map of the last three scans.
fn load_factor(dir: &str) -> CtGicpFactor {
    let file = |name: &str| format!("{dir}/{name}.npy");
    let mut map = IVox::new(1.0, 0.1, 200, false);
    let points: Vec<Vector3<f64>> = load_vectors(&file("target_points"));
    let covs: Vec<Matrix3<f64>> = load_matrices(&file("target_covs"));
    let mut begin = 0;
    for n in load_i64(&file("target_num")).data {
        let range = begin..begin + n as usize;
        map.insert(&points[range.clone()], &covs[range.clone()]);
        begin = range.end;
    }
    CtGicpFactor::new(
        [0, 1],
        Arc::new(map),
        Arc::new(load_vectors(&file("source_points"))),
        Arc::new(load_matrices(&file("source_covs"))),
        &load_f64(&file("source_times")).data,
        2.0,
    )
}

/// 15 pairs of poses for each of two scans: the result of the registration, no motion (cases 1 and 2),
/// almost none (3 and 4), and random changes of about 0.02 rad and 0.1 m (5 to 10) or 0.3 rad and 0.5 m.
#[test]
fn factor() {
    for i in 0..2 {
        let dir = format!("ct/factor/{i}");
        let file = |name: &str| format!("{dir}/{name}.npy");
        let factor = load_factor(&dir);
        let [t_begin, t_end, eval_begin, eval_end] =
            ["t_begin", "t_end", "eval_begin", "eval_end"].map(|name| load_poses(&file(name)));
        let num_correspondences = load_i64(&file("num_correspondences")).data;
        let expected_h = load_matrices::<12, 12>(&file("h"));
        let expected_g = load_vectors::<12>(&file("g"));
        let error = load_f64(&file("error")).data;
        let eval_error = load_f64(&file("eval_error")).data;
        let deskewed = load_vectors::<3>(&file("deskewed"));
        let deskewed: Vec<_> = deskewed.chunks_exact(deskewed.len() / 15).collect();

        let mut worst = [0.0_f64; 5];
        for case in 0..15 {
            // Without the correspondences of the last case
            let mut factor = factor.clone();
            let at = values(t_begin[case], t_end[case]);
            let error_before = factor.error(&at);
            let linearized = hessian(&mut factor, &at);
            assert_eq!(
                factor.num_correspondences() as i64,
                num_correspondences[case],
                "{dir} {case}"
            );
            assert!((error_before / linearized.constant() - 1.0).abs() < 1e-14);

            let (h, g) = (&expected_h[case], &expected_g[case]);
            let moved = values(eval_begin[case], eval_end[case]);
            let points = factor.deskewed_source_points(&t_begin[case], &t_end[case]);
            let points = points.iter().step_by(10).zip(deskewed[case]);
            let errors = [
                (linearized.hessian() - h).norm() / h.norm(),
                (linearized.linear() - g).norm() / g.norm(),
                (linearized.constant() / error[case] - 1.0).abs(),
                (factor.error(&moved) / eval_error[case] - 1.0).abs(),
                max(points.map(|(p, e)| (p - e).amax())),
            ];
            for (worst, error) in worst.iter_mut().zip(errors) {
                *worst = worst.max(error);
            }
        }
        for (name, error) in ["H", "b", "error", "error after a step", "deskewed [m]"]
            .iter()
            .zip(worst)
        {
            check(&format!("{dir} {name}"), 1e-12, error);
        }
    }
}

/// The work is divided among the threads by slots, but the results are added in a fixed order.
#[test]
fn factor_does_not_depend_on_number_of_threads() {
    let dir = "ct/factor/0";
    let factor = load_factor(dir);
    let [begin, end, eval_begin, eval_end] = ["t_begin", "t_end", "eval_begin", "eval_end"]
        .map(|name| load_poses(&format!("{dir}/{name}.npy")));
    for case in 0..15 {
        let results = [1, 2, 3, 4, 8].map(|num_threads| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(num_threads);
            pool.build().unwrap().install(|| {
                let mut factor = factor.clone();
                let linearized = hessian(&mut factor, &values(begin[case], end[case]));
                let error = factor.error(&values(eval_begin[case], eval_end[case]));
                (linearized.augmented_information().clone(), error)
            })
        });
        for result in &results {
            assert_eq!(result, &results[0], "case {case}");
        }
    }
}

/// The gradient of the cost is `2 b`, as there is no factor ½. `H` can not be checked in this way: it leaves
/// out the second derivatives of the residuals, like every Gauss-Newton method.
///
/// `error()` keeps the correspondences and `Ω` of the linearization, so that the one part of the derivative
/// that is left out, that of `Ω`, does not show up here.
#[test]
fn factor_gradient() {
    let dir = "ct/factor/0";
    let mut factor = load_factor(dir);
    let begin = load_poses(&format!("{dir}/t_begin.npy"));
    let end = load_poses(&format!("{dir}/t_end.npy"));
    for case in 0..15 {
        let (begin, end) = (begin[case], end[case]);
        let linearized = hessian(&mut factor, &values(begin, end));
        // The numerical derivative is wrong by O(STEP²). That is 1e-9 here, and 1e-5 for 1e-4.
        const STEP: f64 = 1e-6;
        let numerical = SVector::<f64, 12>::from_fn(|i, _| {
            let error = |step: f64| {
                let mut xi = Vector6::zeros();
                xi[i % 6] = step;
                let moved = if i < 6 {
                    values(begin.retract(&xi), end)
                } else {
                    values(begin, end.retract(&xi))
                };
                factor.error(&moved)
            };
            (error(STEP) - error(-STEP)) / (2.0 * STEP)
        });
        let analytical = -2.0 * linearized.linear();
        let error = (analytical - numerical).norm() / numerical.norm();
        check(&format!("gradient {case}"), 1e-8, error);
    }
}

/// Runs the odometry on the scans that were dumped with it, and compares everything that it returns.
///
/// Rounding differences do not grow here: a pose that is off by 1e-13 m moves the points in the map, but
/// the next scans still find the same correspondences.
fn check_odometry(dir: &str, expected_scans: usize) {
    let file = |name: &str| format!("{dir}/{name}.npy");
    let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden/data");
    let config = GlobalConfig::open(&config.join(dir).join("config")).unwrap();
    let params = CtOdometryParams::from_config(&config.load("config_odometry").unwrap());
    let mut odometry = CtOdometry::new(params.clone());

    let stamps = load_f64(&file("stamps")).data;
    let num_points = load_i64(&file("num_points")).data;
    assert_eq!(num_points.len(), expected_scans);
    let mut scan_points = load_vectors::<3>(&file("scan_points")).into_iter();
    let mut scan_times = load_f64(&file("scan_times")).data.into_iter();

    let mut frames = Vec::new();
    let mut ends = Vec::new();
    let mut marginalized = Vec::new();
    for (stamp, n) in stamps.into_iter().zip(num_points) {
        let points: Vec<_> = scan_points.by_ref().take(n as usize).collect();
        let times: Vec<_> = scan_times.by_ref().take(n as usize).collect();
        let (frame, old) = odometry.insert_frame(Arc::new(PreprocessedFrame {
            stamp,
            scan_end_time: stamp + times[times.len() - 1],
            times,
            intensities: Vec::new(),
            neighbors: find_neighbors(&points, 10),
            points,
        }));
        ends.push(odometry.end_pose());
        marginalized.extend(old.into_iter().map(|old| (frame.id, old)));
        frames.push(frame);
    }

    let check = |name: &str, tolerance, error| check(&format!("{dir} {name}"), tolerance, error);
    let check_poses = |name: &str, poses: Vec<Pose3>| {
        let expected = load_matrices::<4, 4>(&file(name));
        assert_eq!(poses.len(), expected.len());
        let errors = poses.iter().zip(expected);
        let errors = errors.map(|(pose, e)| (pose.to_matrix() - e).amax());
        check(&format!("{name} [rad, m]"), 1e-11, max(errors));
    };
    let check_velocities = |name: &str, velocities: Vec<Vector3<f64>>| {
        let expected = load_vectors::<3>(&file(name));
        assert_eq!(velocities.len(), expected.len());
        let errors = velocities.iter().zip(expected).map(|(v, e)| (v - e).amax());
        check(&format!("{name} [m/s]"), 1e-10, max(errors));
    };
    let poses: Vec<_> = frames.iter().map(|frame| frame.t_world_imu).collect();
    // The smoother does not change what the registration found, neither here nor in C++.
    for name in ["t_world_begin", "updated_begin"] {
        check_poses(name, poses.clone());
    }
    for name in ["t_world_end", "updated_end"] {
        check_poses(name, ends.clone());
    }
    check_velocities("velocity", frames.iter().map(|f| f.v_world_imu).collect());

    let ids = |ids: Vec<usize>| ids.into_iter().map(|id| id as i64).collect::<Vec<_>>();
    let at = ids(marginalized.iter().map(|(at, _)| *at).collect());
    assert_eq!(at, load_i64(&file("marginalized_at")).data);
    let old_ids = ids(marginalized.iter().map(|(_, old)| old.id).collect());
    assert_eq!(old_ids, load_i64(&file("marginalized_ids")).data);
    let old = marginalized.iter().map(|(_, old)| old);
    check_poses(
        "marginalized_begin",
        old.clone().map(|f| f.t_world_imu).collect(),
    );
    check_velocities(
        "marginalized_velocity",
        old.map(|f| f.v_world_imu).collect(),
    );
    let active = odometry.active_frames().count();
    assert_eq!(marginalized.len() + active, expected_scans);

    let points: Vec<Vector3<f64>> = load_vectors(&file("points"));
    let normals: Vec<Vector3<f64>> = load_vectors(&file("normals"));
    let covs: Vec<Matrix3<f64>> = load_matrices(&file("covs"));
    let mut begin = 0;
    for id in load_i64(&file("points_ids")).data {
        let frame = &frames[id as usize];
        let end = begin + frame.points.len();
        let error =
            max((frame.points.iter().zip(&points[begin..end])).map(|(a, b)| (a - b).amax()));
        check(&format!("points {id} [m]"), 1e-11, error);
        let error =
            max((frame.normals.iter().zip(&normals[begin..end])).map(|(a, b)| (a - b).amax()));
        check(&format!("normals {id}"), 1e-9, error);
        // One neighbourhood in ct/gap, 39 m away, is almost a line: its two smaller eigenvalues are only
        // 2.6e-4 m² apart. Rounding in the 1e-13 m² range then turns the normal by 1e-9.
        let error = max((frame.covs.iter().zip(&covs[begin..end])).map(|(a, b)| (a - b).amax()));
        check(&format!("covs {id}"), 5e-9, error);
        begin = end;
    }
    assert_eq!(begin, points.len());

    if params.compute_covs {
        let expected = load_matrices::<6, 6>(&file("pose_cov"));
        assert_eq!(expected.len(), expected_scans);
        let errors = frames.iter().zip(expected).map(|(frame, expected)| {
            let pose = frame.covariances.as_ref().unwrap().pose;
            (pose - expected).norm() / expected.norm()
        });
        check("pose_cov, relative", 1e-9, max(errors));
    }
}

/// The first 30 scans of the bag.
#[test]
fn odometry() {
    check_odometry("ct/start", 30);
}

/// 12 scans, 1.1 s without any, and 12 more. That is longer than the time window, so the last but one scan is
/// not available to predict the motion. This run also computes covariances.
#[test]
fn odometry_with_gap() {
    check_odometry("ct/gap", 24);
}
