//! Checks the math without the C++ data: Jacobians against numerical differentiation, `log`
//! against `exp`, and how far off GTSAM's approximations near π are.

use std::f64::consts::PI;

use glim_lie::{Pose3, so3};
use nalgebra::{Matrix3, SMatrix, SVector, Vector3, Vector6};

/// Both sides of the Taylor threshold (1e-3), and up to the edge of `log_near_pi` (3.110). Beyond
/// it `log` is approximate and cannot be compared with its exact derivative.
const ANGLES: [f64; 9] = [0.0, 1e-4, 0.9e-3, 1.1e-3, 0.1, 1.0, 2.0, 3.0, 3.1];

fn axes() -> [Vector3<f64>; 5] {
    [
        Vector3::new(1.0, 0.0, 0.0),
        Vector3::new(0.0, -1.0, 0.0),
        Vector3::new(0.2, 0.3, 0.9).normalize(),
        Vector3::new(-0.7, 0.5, 0.1).normalize(),
        Vector3::new(0.6, -0.8, -0.7).normalize(),
    ]
}

fn omegas() -> impl Iterator<Item = Vector3<f64>> {
    axes()
        .into_iter()
        .flat_map(|axis| ANGLES.map(|angle| axis * angle))
}

fn xis() -> impl Iterator<Item = Vector6<f64>> {
    omegas().map(|w| Vector6::new(w.x, w.y, w.z, 1.5, -0.4, 0.8))
}

fn other_pose() -> Pose3 {
    Pose3::exp(&Vector6::new(0.3, -0.5, 0.4, -2.0, 1.0, 0.5))
}

/// Central differences at zero of `f(d)`, the change of a result caused by the perturbation `d`.
fn differentiate<const R: usize, const C: usize>(
    f: impl Fn(&SVector<f64, C>) -> SVector<f64, R>,
) -> SMatrix<f64, R, C> {
    const H: f64 = 1e-5;
    let mut jacobian = SMatrix::<f64, R, C>::zeros();
    for i in 0..C {
        let mut d = SVector::<f64, C>::zeros();
        d[i] = H;
        jacobian.set_column(i, &((f(&d) - f(&-d)) / (2.0 * H)));
    }
    jacobian
}

/// Truncation costs about H² = 1e-10, more for the points and translations far from the origin.
const TOL: f64 = 1e-9;
/// At θ = 3.1, `log` amplifies rounding by 1/sin²θ to about 4e-13. Divided by H that is 4e-8.
const LOG_TOL: f64 = 4e-8;

fn assert_close<const R: usize, const C: usize>(
    actual: &SMatrix<f64, R, C>,
    expected: &SMatrix<f64, R, C>,
    tolerance: f64,
) {
    assert!(
        (actual - expected).iter().all(|d| d.abs() <= tolerance),
        "error {:e}\nactual {actual}expected {expected}",
        (actual - expected).amax()
    );
}

#[test]
fn hat_is_the_cross_product() {
    let (a, b) = (Vector3::new(1.0, 2.0, 3.0), Vector3::new(-4.0, 0.5, 2.0));
    assert_eq!(so3::hat(&a) * b, a.cross(&b));
    assert_eq!(so3::vee(&so3::hat(&a)), a);
}

#[test]
fn rotation_jacobians() {
    for omega in omegas() {
        let r = so3::exp(&omega);
        let numerical = differentiate(|d| so3::log(&(r.transpose() * so3::exp(&(omega + d)))));
        assert_close(&so3::exp_jacobian(&omega), &numerical, TOL);
        let numerical = differentiate(|d| so3::log(&(r * so3::exp(d))));
        assert_close(&so3::log_jacobian(&omega), &numerical, LOG_TOL);
    }
}

#[test]
fn pose_exp_and_log_jacobians() {
    for xi in xis() {
        let (t, j_exp) = Pose3::exp_with_jacobian(&xi);
        assert_close(
            &j_exp,
            &differentiate(|d| t.local_coordinates(&Pose3::exp(&(xi + d)))),
            TOL,
        );
        let (_, j_log) = t.log_with_jacobian();
        assert_close(&j_log, &differentiate(|d| t.retract(d).log()), LOG_TOL);
    }
}

#[test]
fn group_operation_jacobians() {
    let b = other_pose();
    for a in xis().map(|xi| Pose3::exp(&xi)) {
        let (ab, j1, j2) = a.compose_with_jacobians(&b);
        assert_close(
            &j1,
            &differentiate(|d| ab.local_coordinates(&a.retract(d).compose(&b))),
            TOL,
        );
        assert_close(
            &j2,
            &differentiate(|d| ab.local_coordinates(&a.compose(&b.retract(d)))),
            TOL,
        );

        let (ab, j1, j2) = a.between_with_jacobians(&b);
        assert_close(
            &j1,
            &differentiate(|d| ab.local_coordinates(&a.retract(d).between(&b))),
            TOL,
        );
        assert_close(
            &j2,
            &differentiate(|d| ab.local_coordinates(&a.between(&b.retract(d)))),
            TOL,
        );

        let (inverse, j) = a.inverse_with_jacobian();
        assert_close(
            &j,
            &differentiate(|d| inverse.local_coordinates(&a.retract(d).inverse())),
            TOL,
        );
    }
}

#[test]
fn transform_jacobians() {
    let p = Vector3::new(4.0, -7.0, 2.0);
    for t in xis().map(|xi| Pose3::exp(&xi)) {
        let (_, j_pose, j_point) = t.transform_from_with_jacobians(&p);
        assert_close(
            &j_pose,
            &differentiate(|d| t.retract(d).transform_from(&p)),
            TOL,
        );
        assert_close(
            &j_point,
            &differentiate(|d| t.transform_from(&(p + d))),
            TOL,
        );

        let (q, j_pose, j_point) = t.transform_to_with_jacobians(&p);
        assert_close(
            &j_pose,
            &differentiate(|d| t.retract(d).transform_to(&p)),
            TOL,
        );
        assert_close(&j_point, &differentiate(|d| t.transform_to(&(p + d))), TOL);
        assert_close(&t.transform_from(&q), &p, 1e-14);
    }
}

#[test]
fn adjoint_moves_a_twist_to_the_other_side() {
    let twist = Vector6::new(0.1, -0.2, 0.3, 0.4, 0.5, -0.6);
    for t in xis().map(|xi| Pose3::exp(&xi)) {
        let left = Pose3::exp(&(t.adjoint() * twist)).compose(&t);
        assert_close(&t.retract(&twist).to_matrix(), &left.to_matrix(), 1e-14);
    }
}

#[test]
fn log_inverts_exp() {
    for xi in xis() {
        let t = Pose3::exp(&xi);
        assert_close(&t.log(), &xi, 1e-12);
        assert_close(
            &Pose3::identity().retract(&t.log()).to_matrix(),
            &t.to_matrix(),
            1e-12,
        );
    }
}

/// Not a goal but a record: within 0.0316 rad of π, `log` is only as good as GTSAM's
/// approximation. If this fails because the error got smaller, the port no longer matches GTSAM.
#[test]
fn log_near_pi_is_approximate() {
    let worst_error = |delta: f64| {
        let omegas = axes().map(|axis| axis * (PI - delta));
        omegas
            .map(|w| (so3::log(&so3::exp(&w)) - w).norm())
            .into_iter()
            .fold(0.0, f64::max)
    };
    assert!((1.0e-3..1.4e-3).contains(&worst_error(0.0315)));
    assert!((1.0e-4..1.4e-4).contains(&worst_error(0.01)));
    // Quadratic in delta, so it disappears at π itself.
    assert!(worst_error(1e-7) < 1e-13);
}

/// `log_jacobian` has three regimes above θ = 3: closed form, expansion at π, matrix inverse.
#[test]
fn log_jacobian_inverts_exp_jacobian_around_pi() {
    // The expansion leaves out a term of 5.5e-3 delta² in `d`, which is 4.4e-8 after `d W²`.
    for (angle, tolerance) in [
        (PI - 0.01, 1e-14),
        (PI - 0.9e-3, 5e-8),
        (PI, 1e-14),
        (4.0, 1e-14),
    ] {
        for axis in axes() {
            let product = so3::exp_jacobian(&(axis * angle)) * so3::log_jacobian(&(axis * angle));
            assert_close(&product, &Matrix3::identity(), tolerance);
        }
    }
}

#[test]
fn orthonormalize_removes_small_errors() {
    let r = so3::exp(&Vector3::new(0.3, -0.5, 0.8));
    assert_eq!(so3::orthonormalize(&r), r);
    let noise = Matrix3::new(1.0, -2.0, 0.5, 0.7, 1.5, -0.3, -1.2, 0.4, 2.0);
    // What is left grows with the square of the error, since the expansion is of first order.
    for size in [1e-3, 1e-5, 1e-7] {
        let fixed = so3::orthonormalize(&(r + size * noise));
        let tolerance = 50.0 * size * size + 1e-15;
        assert_close(
            &(fixed * fixed.transpose()),
            &Matrix3::identity(),
            tolerance,
        );
        assert_close(&fixed, &r, 5.0 * size);
    }
}
