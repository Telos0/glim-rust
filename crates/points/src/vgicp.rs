// Derived from gtsam_points (integrated_vgicp_factor_impl.hpp, gaussian_voxelmap_cpu_funcs.cpp).
// Copyright (c) 2021 Kenji Koide (k.koide@aist.go.jp)
// SPDX-License-Identifier: MIT

//! Voxelized GICP: the distribution-to-distribution cost between a voxelmap and a point cloud.

use std::ops::AddAssign;

use nalgebra::{IsometryMatrix3, Matrix3, Matrix3x6, Matrix6, Vector3, Vector6};

use crate::parallel::sum_chunks;
use crate::voxelmap::{GaussianVoxel, GaussianVoxelMap};

/// VGICP cost between a target voxelmap and a source cloud
/// (`gtsam_points::IntegratedVGICPFactor`), together with its linearization point.
///
/// With the relative pose `T = (R, t) = T_target⁻¹ T_source`, a source point `(a, C_A)` and the voxel
/// `(μ_B, C_B)` that `T a` falls into:
///
/// ```text
/// e    = μ_B - T a
/// Ω    = (C_B + R C_A Rᵀ)⁻¹
/// cost = Σ eᵀ Ω e           (no factor ½, and points without a voxel do not contribute)
/// ```
///
/// This is a plain view of borrowed data without any cached state, so many factors are linearized
/// with `factors.par_iter().map(VgicpFactor::linearize).collect()`.
#[derive(Clone, Copy)]
pub struct VgicpFactor<'a> {
    pub target: &'a GaussianVoxelMap,
    pub source_points: &'a [Vector3<f64>],
    pub source_covs: &'a [Matrix3<f64>],
    /// Relative pose at which the correspondences and `Ω` are computed.
    pub t_target_source: IsometryMatrix3<f64>,
}

/// The quadratic approximation of a [`VgicpFactor`] around its linearization point.
///
/// Both poses are perturbed on the right, `T' = T Exp(ξ)` with `ξ = [rotation, translation]`, and `J`
/// is `∂e/∂ξ`. For a perturbation of both poses:
///
/// ```text
/// cost(ξ_t, ξ_s) ≈ error + 2 (b_tᵀ ξ_t + b_sᵀ ξ_s) + ξ_tᵀ H_tt ξ_t + 2 ξ_tᵀ H_ts ξ_s + ξ_sᵀ H_ss ξ_s
/// ```
///
/// so the Gauss-Newton step solves `H ξ = -b`. GTSAM's `HessianFactor` stores `g = -b`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Linearization {
    /// `Σ J_tᵀ Ω J_t`
    pub h_tt: Matrix6<f64>,
    /// `Σ J_tᵀ Ω J_s`
    pub h_ts: Matrix6<f64>,
    /// `Σ J_sᵀ Ω J_s`
    pub h_ss: Matrix6<f64>,
    /// `Σ J_tᵀ Ω e`
    pub b_t: Vector6<f64>,
    /// `Σ J_sᵀ Ω e`
    pub b_s: Vector6<f64>,
    /// `Σ eᵀ Ω e`
    pub error: f64,
    /// Number of source points that fall into a voxel.
    pub num_inliers: usize,
}

impl AddAssign for Linearization {
    fn add_assign(&mut self, other: Self) {
        self.h_tt += other.h_tt;
        self.h_ts += other.h_ts;
        self.h_ss += other.h_ss;
        self.b_t += other.b_t;
        self.b_s += other.b_s;
        self.error += other.error;
        self.num_inliers += other.num_inliers;
    }
}

impl Linearization {
    /// Adds the source point `a` with `ta = T a`, `rotation = R`, `e = μ_B - T a` and `Ω`.
    pub(crate) fn add(
        &mut self,
        a: &Vector3<f64>,
        ta: &Vector3<f64>,
        rotation: &Matrix3<f64>,
        e: &Vector3<f64>,
        omega: &Matrix3<f64>,
    ) {
        // Moving the target by Exp(ω, v) moves T a to T a - ω × (T a) - v to first order, so
        //   J_t = [ -[T a]ₓ   I ]
        let mut j_t = Matrix3x6::zeros();
        j_t.fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&-ta.cross_matrix());
        j_t.fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&Matrix3::identity());

        // Moving the source by Exp(ω, v) moves T a to T a + R (ω × a + v), so
        //   J_s = [ R [a]ₓ   -R ]
        let mut j_s = Matrix3x6::zeros();
        j_s.fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&(rotation * a.cross_matrix()));
        j_s.fixed_view_mut::<3, 3>(0, 3).copy_from(&-rotation);

        // The dependence of Ω on the pose is neglected.
        let jt_omega = j_t.transpose() * omega;
        let js_omega = j_s.transpose() * omega;
        self.h_tt += jt_omega * j_t;
        self.h_ts += jt_omega * j_s;
        self.h_ss += js_omega * j_s;
        self.b_t += jt_omega * e;
        self.b_s += js_omega * e;
        self.error += e.dot(&(omega * e));
        self.num_inliers += 1;
    }
}

impl<'a> VgicpFactor<'a> {
    /// `IntegratedVGICPFactor_::evaluate` with derivatives.
    pub fn linearize(&self) -> Linearization {
        let rotation = self.t_target_source.rotation.matrix();

        sum_chunks(self.source_points.len(), |range| {
            let mut sum = Linearization::default();
            for i in range {
                let a = &self.source_points[i];
                let ta = transform(&self.t_target_source, a);
                let Some((voxel, omega)) = self.correspondence(i, &ta) else {
                    continue;
                };
                sum.add(a, &ta, rotation, &(voxel.mean - ta), &omega);
            }
            sum
        })
    }

    /// The cost at another relative pose, with the correspondences and `Ω` frozen at the
    /// linearization point (`IntegratedMatchingCostFactor::error`).
    ///
    /// This is the function that the linearization approximates, so an optimizer compares it with
    /// [`Linearization::error`] to decide whether to accept a step. The frozen values are computed
    /// again instead of being stored, which is `FusedCovCacheMode::NONE` in C++ (the default there is
    /// `FULL`). Storing `Ω` would take 72 bytes per point and factor.
    pub fn error_at(&self, t_target_source: &IsometryMatrix3<f64>) -> f64 {
        sum_chunks(self.source_points.len(), |range| {
            let mut sum = 0.0;
            for i in range {
                let a = &self.source_points[i];
                let ta = transform(&self.t_target_source, a);
                let Some((voxel, omega)) = self.correspondence(i, &ta) else {
                    continue;
                };
                let e = voxel.mean - transform(t_target_source, a);
                sum += e.dot(&(omega * e));
            }
            sum
        })
    }

    /// The voxel that source point `i` falls into and `Ω = (C_B + R C_A Rᵀ)⁻¹`, given the point in
    /// target coordinates (`IntegratedVGICPFactor_::update_correspondences`).
    fn correspondence(
        &self,
        i: usize,
        transformed: &Vector3<f64>,
    ) -> Option<(&'a GaussianVoxel, Matrix3<f64>)> {
        let voxel = self.target.lookup(&self.target.voxel_coord(transformed))?;
        let rotation = self.t_target_source.rotation.matrix();
        let fused_cov = voxel.cov + rotation * self.source_covs[i] * rotation.transpose();
        let omega = fused_cov
            .try_inverse()
            .expect("covariances are positive definite");
        Some((voxel, omega))
    }
}

/// Fraction of the source points that fall into an occupied voxel of the target
/// (`gtsam_points::overlap`). NaN for an empty source, as in C++.
pub fn overlap(
    target: &GaussianVoxelMap,
    source_points: &[Vector3<f64>],
    t_target_source: &IsometryMatrix3<f64>,
) -> f64 {
    overlap_union(&[(target, *t_target_source)], source_points)
}

/// Fraction of the source points that fall into an occupied voxel of at least one target, given the
/// pose `T_target_source` of each.
pub fn overlap_union(
    targets: &[(&GaussianVoxelMap, IsometryMatrix3<f64>)],
    source_points: &[Vector3<f64>],
) -> f64 {
    let num_inliers = sum_chunks(source_points.len(), |range| {
        source_points[range]
            .iter()
            .filter(|a| {
                targets.iter().any(|(target, t_target_source)| {
                    target
                        .lookup(&target.voxel_coord(&transform(t_target_source, a)))
                        .is_some()
                })
            })
            .count()
    });
    num_inliers as f64 / source_points.len() as f64
}

/// `T a = R a + t`. Written out because nalgebra applies only the rotation when an isometry is
/// multiplied with a `Vector3`.
pub(crate) fn transform(t: &IsometryMatrix3<f64>, a: &Vector3<f64>) -> Vector3<f64> {
    t.rotation * a + t.translation.vector
}
