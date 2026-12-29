//! Compares every file in `golden/data/lie` with this crate. The files hold the output of GTSAM.
//! Run with `--nocapture` to see the worst error of each file.

use glim_golden::{load_matrices, load_vectors};
use glim_lie::{Pose3, so3};
use nalgebra::{Rotation3, SMatrix, UnitQuaternion, Vector3, Vector4, Vector6};

fn check<const R: usize, const C: usize>(
    file: &str,
    tolerance: f64,
    expected: &[SMatrix<f64, R, C>],
    actual: impl ExactSizeIterator<Item = SMatrix<f64, R, C>>,
) {
    assert_eq!(expected.len(), actual.len(), "{file}");
    let mut worst = (0.0, 0);
    for (i, (e, a)) in expected.iter().zip(actual).enumerate() {
        let error = (a - e).amax();
        // Not `error <= tolerance`: amax() ignores NaN.
        let ok = (a - e).iter().all(|d| d.abs() <= tolerance);
        assert!(ok, "{file}[{i}]: error {error:e}\nexpected {e}actual {a}");
        if error > worst.0 {
            worst = (error, i);
        }
    }
    println!("{file:<28} worst {:.1e} at {}", worst.0, worst.1);
}

fn check_matrices<const R: usize, const C: usize>(
    file: &str,
    tolerance: f64,
    actual: impl ExactSizeIterator<Item = SMatrix<f64, R, C>>,
) {
    check(
        file,
        tolerance,
        &load_matrices(&format!("lie/{file}.npy")),
        actual,
    );
}

fn check_vectors<const N: usize>(
    file: &str,
    tolerance: f64,
    actual: impl ExactSizeIterator<Item = SMatrix<f64, N, 1>>,
) {
    check(
        file,
        tolerance,
        &load_vectors(&format!("lie/{file}.npy")),
        actual,
    );
}

fn load_xi() -> Vec<Vector6<f64>> {
    load_vectors("lie/xi.npy")
}

/// The poses `A = Exp(xi[i])` and `B = Exp(xi[i + 1])` of the binary operations.
fn load_pairs() -> Vec<(Pose3, Pose3)> {
    let poses: Vec<Pose3> = load_xi().iter().map(Pose3::exp).collect();
    (0..poses.len())
        .map(|i| (poses[i], poses[(i + 1) % poses.len()]))
        .collect()
}

/// A few units in the last place: the largest entries are around 20. No exception is needed close
/// to π. `log` is inaccurate there, but in the same way as GTSAM's.
const TOL: f64 = 5e-15;

#[test]
fn rotation() {
    let omegas: Vec<Vector3<f64>> = load_xi()
        .iter()
        .map(|xi| xi.fixed_rows::<3>(0).into())
        .collect();
    let rotations: Vec<_> = omegas.iter().map(so3::exp).collect();
    let logs: Vec<_> = rotations.iter().map(so3::log).collect();

    check_matrices("rot_exp", TOL, rotations.iter().copied());
    check_matrices(
        "rot_exp_jacobian",
        TOL,
        omegas.iter().map(so3::exp_jacobian),
    );
    check_vectors("rot_log", TOL, logs.iter().copied());
    check_matrices("rot_log_jacobian", TOL, logs.iter().map(so3::log_jacobian));

    // The crate has no quaternion conversion of its own. This shows that nalgebra's can be used:
    // it agrees with Eigen's, including the choice between q and -q.
    let quaternions = rotations.iter().map(|r| -> Vector4<f64> {
        UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(*r)).coords
    });
    check_vectors("rot_quaternion_xyzw", TOL, quaternions);
}

#[test]
fn pose_exp_and_log() {
    let xis = load_xi();
    let (poses, exp_jacobians): (Vec<_>, Vec<_>) = xis.iter().map(Pose3::exp_with_jacobian).unzip();
    let (logs, log_jacobians): (Vec<_>, Vec<_>) =
        poses.iter().map(Pose3::log_with_jacobian).unzip();

    check_matrices("pose_exp", TOL, poses.iter().map(Pose3::to_matrix));
    check_matrices("pose_exp_jacobian", TOL, exp_jacobians.into_iter());
    check_vectors("pose_log", TOL, logs.iter().copied());
    check_matrices("pose_log_jacobian", TOL, log_jacobians.into_iter());
    check_matrices("pose_adjoint", TOL, poses.iter().map(Pose3::adjoint));

    // The variants without a Jacobian are separate code paths.
    for ((xi, pose), log) in xis.iter().zip(&poses).zip(&logs) {
        assert_eq!(Pose3::exp(xi), *pose);
        assert_eq!(pose.log(), *log);
        assert_eq!(Pose3::from_matrix(&pose.to_matrix()), *pose);
    }
}

#[test]
fn compose_between_inverse() {
    let pairs = load_pairs();

    let compose: Vec<_> = pairs
        .iter()
        .map(|(a, b)| a.compose_with_jacobians(b))
        .collect();
    check_matrices("compose", TOL, compose.iter().map(|c| c.0.to_matrix()));
    check_matrices("compose_j1", TOL, compose.iter().map(|c| c.1));
    check_matrices("compose_j2", 0.0, compose.iter().map(|c| c.2));

    let between: Vec<_> = pairs
        .iter()
        .map(|(a, b)| a.between_with_jacobians(b))
        .collect();
    check_matrices("between", TOL, between.iter().map(|b| b.0.to_matrix()));
    check_matrices("between_j1", TOL, between.iter().map(|b| b.1));
    check_matrices("between_j2", 0.0, between.iter().map(|b| b.2));

    let inverse: Vec<_> = pairs
        .iter()
        .map(|(a, _)| a.inverse_with_jacobian())
        .collect();
    check_matrices("inverse", TOL, inverse.iter().map(|i| i.0.to_matrix()));
    check_matrices("inverse_jacobian", TOL, inverse.iter().map(|i| i.1));
}

#[test]
fn retract_and_local_coordinates() {
    let xis = load_xi();
    let pairs = load_pairs();

    let retract = pairs
        .iter()
        .enumerate()
        .map(|(i, (a, _))| a.retract(&xis[(i + 1) % xis.len()]));
    check_matrices("retract", TOL, retract.map(|t| t.to_matrix()));
    let local = pairs.iter().map(|(a, b)| a.local_coordinates(b));
    check_vectors("local_coordinates", TOL, local);
}

#[test]
fn transform_points() {
    let points = load_vectors::<3>("lie/points.npy");
    let pairs = load_pairs();
    let inputs = || pairs.iter().map(|(a, _)| a).zip(&points);

    let from: Vec<_> = inputs()
        .map(|(a, p)| a.transform_from_with_jacobians(p))
        .collect();
    check_vectors("transform_from", TOL, from.iter().map(|f| f.0));
    check_matrices("transform_from_jpose", TOL, from.iter().map(|f| f.1));
    check_matrices("transform_from_jpoint", TOL, from.iter().map(|f| f.2));

    let to: Vec<_> = inputs()
        .map(|(a, p)| a.transform_to_with_jacobians(p))
        .collect();
    check_vectors("transform_to", TOL, to.iter().map(|t| t.0));
    check_matrices("transform_to_jpose", TOL, to.iter().map(|t| t.1));
    check_matrices("transform_to_jpoint", TOL, to.iter().map(|t| t.2));
}
