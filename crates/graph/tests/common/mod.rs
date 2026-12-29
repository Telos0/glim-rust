// Each test file uses a different part of this module.
#![allow(dead_code)]

use glim_graph::LevenbergMarquardtStatus;
use nalgebra::{DMatrixView, Vector6};

/// The largest error in `actual`, relative to the largest element of `expected`.
pub fn relative_error(actual: DMatrixView<f64>, expected: DMatrixView<f64>) -> f64 {
    assert_eq!(actual.shape(), expected.shape());
    let errors = actual.iter().zip(expected.iter()).map(|(a, e)| {
        assert!(a.is_finite(), "actual {actual}");
        (a - e).abs()
    });
    let error = errors.fold(0.0, f64::max);
    if error == 0.0 {
        0.0
    } else {
        error / expected.amax()
    }
}

/// Collects the errors of one quantity and checks the largest. Run the tests with `--nocapture` to
/// see it.
pub fn check(name: &str, tolerance: f64, errors: impl IntoIterator<Item = f64>) {
    let errors: Vec<f64> = errors.into_iter().collect();
    assert!(!errors.is_empty());
    let worst = errors.iter().copied().fold(0.0, f64::max);
    println!("{name:<44} worst {worst:.1e}");
    for (i, error) in errors.iter().enumerate() {
        // `error > tolerance` would let NaN through.
        assert!(
            error <= &tolerance,
            "{name}[{i}]: error {error:e}, worst {worst:e}"
        );
    }
}

/// Compares what the optimizer did with the status messages of the C++ optimizer. Each row is
/// `[iterations, total inner iterations, error, cost change, λ, solve success]`.
pub fn check_log(
    name: &str,
    tolerance: f64,
    log: &[LevenbergMarquardtStatus],
    expected: &[Vector6<f64>],
) {
    assert_eq!(log.len(), expected.len(), "{name}: number of trials");
    let mut errors = Vec::new();
    let mut changes = Vec::new();
    for (status, expected) in log.iter().zip(expected) {
        assert_eq!(status.iterations as f64, expected[0]);
        assert_eq!(status.total_inner_iterations as f64, expected[1]);
        assert!((status.lambda / expected[4] - 1.0).abs() < 1e-14);
        assert_eq!(f64::from(status.solve_success), expected[5]);

        let (error, change) = (expected[2], expected[3]);
        errors.push((status.error - error).abs() / error);
        // A difference of two costs, so its error is relative to the larger one of them.
        changes.push((status.cost_change - change).abs() / error.max(error - change));
    }
    check(&format!("{name} error"), tolerance, errors);
    check(&format!("{name} cost change"), tolerance, changes);
}
