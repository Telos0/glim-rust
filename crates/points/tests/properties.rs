//! Checks that need no reference values: numerical differentiation and determinism.

mod common;

use common::*;
use glim_points::{
    GaussianVoxelMap, Linearization, Rng, VgicpFactor, estimate_covariances, find_neighbors,
    overlap, overlap_union, randomgrid_sampling,
};
use nalgebra::{
    IsometryMatrix3, Matrix3, Rotation3, SMatrix, SVector, Translation3, Vector3, Vector6,
};
use rayon::prelude::*;

type Matrix12 = SMatrix<f64, 12, 12>;
type Vector12 = SVector<f64, 12>;

/// `T_target⁻¹ T_source` after `T_target Exp(ξ_t)` and `T_source Exp(ξ_s)`, with `ξ = [ξ_t, ξ_s]`.
///
/// `(Exp(ω), v)` stands in for `Exp([ω, v])`. The two agree to first order in ξ, and the derivatives
/// that are tested below do not depend on the higher orders.
fn perturb(pose: &IsometryMatrix3<f64>, xi: &Vector12) -> IsometryMatrix3<f64> {
    let exp = |xi: Vector6<f64>| {
        IsometryMatrix3::from_parts(
            Translation3::new(xi[3], xi[4], xi[5]),
            Rotation3::new(Vector3::new(xi[0], xi[1], xi[2])),
        )
    };
    let xi_target = xi.fixed_rows::<6>(0).into_owned();
    let xi_source = xi.fixed_rows::<6>(6).into_owned();
    exp(xi_target).inverse() * pose * exp(xi_source)
}

/// `[H_tt H_ts; H_tsᵀ H_ss]` and `[b_t; b_s]`
fn assemble(l: &Linearization) -> (Matrix12, Vector12) {
    let mut h = Matrix12::zeros();
    h.fixed_view_mut::<6, 6>(0, 0).copy_from(&l.h_tt);
    h.fixed_view_mut::<6, 6>(0, 6).copy_from(&l.h_ts);
    h.fixed_view_mut::<6, 6>(6, 0)
        .copy_from(&l.h_ts.transpose());
    h.fixed_view_mut::<6, 6>(6, 6).copy_from(&l.h_ss);
    let mut b = Vector12::zeros();
    b.fixed_rows_mut::<6>(0).copy_from(&l.b_t);
    b.fixed_rows_mut::<6>(6).copy_from(&l.b_s);
    (h, b)
}

/// The cost has no factor ½, so its gradient is `Σ 2 Jᵀ Ω e = 2 b`.
#[test]
fn gradient_is_twice_b() {
    let mut gradient_error = Worst::new("gradient vs 2 b", 1e-7);
    // Every tenth case covers both resolutions and all noise levels.
    for case in cases().iter().step_by(10) {
        let target = voxelmap(case.target, case.resolution);
        let source = &FRAMES[case.source];
        let factor = VgicpFactor {
            target: &target,
            source_points: &source.points,
            source_covs: &source.covs,
            t_target_source: case.pose,
        };
        let linearized = factor.linearize();
        assert!((factor.error_at(&case.pose) / linearized.error - 1.0).abs() < 1e-14);

        let h = 1e-5;
        let gradient = Vector12::from_fn(|i, _| {
            let step = Vector12::ith(i, h);
            let forward = factor.error_at(&perturb(&case.pose, &step));
            let backward = factor.error_at(&perturb(&case.pose, &-step));
            (forward - backward) / (2.0 * h)
        });
        gradient_error.update(relative_error(&gradient, &(2.0 * assemble(&linearized).1)));
    }
    check_all(&[&gradient_error]);
}

/// Gauss-Newton drops the term `2 Σ eᵀ Ω ∂²e` from the second derivative of the cost, so `2 H` equals
/// the true second derivative only where all residuals vanish. This test builds such a case from real
/// data: the source points are the voxel means, moved into the source frame.
///
/// There, `cost(ξ) = ξᵀ H ξ + O(ξ³)`. The combination of four costs below isolates `8 h² H_ij` and
/// cancels the cubic terms.
#[test]
fn hessian_without_residuals_is_twice_h() {
    let mut hessian_error = Worst::new("second derivative vs 2 H", 1e-8);
    for case in cases().iter().step_by(50) {
        let target = voxelmap(case.target, case.resolution);
        let to_source = case.pose.inverse();
        let points: Vec<Vector3<f64>> = target
            .voxels()
            .iter()
            .map(|voxel| to_source.rotation * voxel.mean + to_source.translation.vector)
            .collect();
        let covs: Vec<Matrix3<f64>> = FRAMES[case.target].covs[..points.len()].to_vec();
        let factor = VgicpFactor {
            target: &target,
            source_points: &points,
            source_covs: &covs,
            t_target_source: case.pose,
        };
        let linearized = factor.linearize();
        assert!(linearized.error < 1e-20);

        let h = 1e-5;
        let cost = |xi: Vector12| factor.error_at(&perturb(&case.pose, &xi));
        let hessian = Matrix12::from_fn(|i, j| {
            let (a, b) = (Vector12::ith(i, h), Vector12::ith(j, h));
            (cost(a + b) + cost(-a - b) - cost(a - b) - cost(b - a)) / (8.0 * h * h)
        });
        hessian_error.update(relative_error(&hessian, &assemble(&linearized).0));
    }
    check_all(&[&hessian_error]);
}

/// Runs all stages on frames 0 and 1, and linearizes factors in parallel on top.
fn run_all_stages(num_threads: usize) -> impl PartialEq {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .unwrap();
    pool.install(|| {
        let sampled = randomgrid_sampling(&FRAMES[0].points, 0.5, 0.3, &mut Rng::default());
        let neighbors = [0, 1].map(|i| find_neighbors(&FRAMES[i].points, 10));
        let estimates = [0, 1].map(|i| estimate_covariances(&FRAMES[i].points, &neighbors[i]));

        let mut target = GaussianVoxelMap::new(0.5);
        target.insert(&FRAMES[0].points, &estimates[0].1);

        let cases: Vec<Case> = cases()
            .into_iter()
            .filter(|case| case.target == 0 && case.source == 1)
            .collect();
        let factors: Vec<VgicpFactor> = cases
            .iter()
            .map(|case| VgicpFactor {
                target: &target,
                source_points: &FRAMES[1].points,
                source_covs: &estimates[1].1,
                t_target_source: case.pose,
            })
            .collect();
        let linearized: Vec<Linearization> =
            factors.par_iter().map(VgicpFactor::linearize).collect();
        assert!(linearized.iter().all(|l| l.num_inliers > 0));
        let errors: Vec<f64> = factors
            .iter()
            .zip(&cases)
            .map(|(f, case)| f.error_at(&case.eval_pose))
            .collect();
        let overlaps: Vec<f64> = factors
            .iter()
            .map(|f| overlap(&target, f.source_points, &f.t_target_source))
            .collect();
        (
            sampled,
            neighbors,
            estimates,
            target.voxels().to_vec(),
            linearized,
            errors,
            overlaps,
        )
    })
}

/// `==` on floats is a bitwise comparison here: there are no NaNs, and 0.0 == -0.0 does not matter.
#[test]
fn results_do_not_depend_on_the_number_of_threads() {
    let reference = run_all_stages(1);
    for num_threads in [2, 3, 8, 8] {
        assert!(
            run_all_stages(num_threads) == reference,
            "{num_threads} threads"
        );
    }
}

/// A point counts once, no matter how many targets it is in.
#[test]
fn overlap_with_several_targets() {
    let shift = |x| IsometryMatrix3::translation(x, 0.0, 0.0);
    // The first three of the points and the last two, in frames that are shifted by 10 m and -10 m
    let map = |points: &[Vector3<f64>]| {
        let mut map = GaussianVoxelMap::new(1.0);
        map.insert(points, &vec![Matrix3::identity(); points.len()]);
        map
    };
    let point = |x| Vector3::new(x, 0.5, 0.5);
    let a = map(&[0.5, 1.5, 2.5].map(|x| point(x + 10.0)));
    let b = map(&[2.5, 3.5].map(|x| point(x - 10.0)));
    let points = [0.5, 1.5, 2.5, 3.5, 4.5].map(point);
    assert_eq!(overlap(&a, &points, &shift(10.0)), 0.6);
    assert_eq!(overlap(&b, &points, &shift(-10.0)), 0.4);
    let both = [(&a, shift(10.0)), (&b, shift(-10.0))];
    assert_eq!(overlap_union(&both, &points), 0.8);
}
