// Derived from gtsam_points (integrated_gicp_factor_impl.hpp).
// SPDX-License-Identifier: MIT
// Copyright (c) 2021  Kenji Koide (k.koide@aist.go.jp)

//! Generalized ICP: the distribution-to-distribution cost between two point clouds.

use nalgebra::{IsometryMatrix3, Matrix3, Vector3};
use rayon::prelude::*;

use crate::ivox::IVox;
use crate::kdtree::KdTree;
use crate::parallel::sum_chunks;
use crate::vgicp::{Linearization, transform};
use crate::voxelmap::GaussianVoxelMap;

/// GICP cost between a target map and a source cloud (`gtsam_points::IntegratedGICPFactor_`) with fixed
/// correspondences.
///
/// The cost is that of [`VgicpFactor`](crate::VgicpFactor), but `(μ_B, C_B)` is the target point closest to
/// `T a` instead of a voxel:
///
/// ```text
/// e    = μ_B - T a
/// Ω    = (C_B + R C_A Rᵀ)⁻¹
/// cost = Σ eᵀ Ω e           (no factor ½, and points without a correspondence do not contribute)
/// ```
///
/// `μ_B` and `Ω` stay the same until the next [`Self::find`]. They are stored, because the search takes
/// most of the time and an optimizer evaluates the cost several times in between.
#[derive(Clone)]
pub struct GicpCorrespondences(
    /// `(μ_B, Ω)` for each source point
    Vec<Option<(Vector3<f64>, Matrix3<f64>)>>,
);

impl GicpCorrespondences {
    /// Searches the closest target point of every source point at the relative pose `T_target⁻¹ T_source`
    /// (`update_correspondences`). Points without one closer than `max_distance` get no correspondence.
    ///
    /// GLIM's CPU odometry passes twice the voxel size, but lets the map search only the voxel that the
    /// point is in. The actual limit there is the diagonal of the voxel, `√3` times its size.
    pub fn find(
        target: &IVox,
        source_points: &[Vector3<f64>],
        source_covs: &[Matrix3<f64>],
        max_distance: f64,
        t_target_source: &IsometryMatrix3<f64>,
    ) -> Self {
        Self::find_with(source_points, source_covs, t_target_source, |ta| {
            let nearest = target.knn_search(ta, 1, max_distance * max_distance);
            Some(target.point(nearest.first()?.index))
        })
    }

    /// The same with a cloud that does not change as the target. `target_covs` belong to the points of
    /// the tree.
    pub fn find_in_cloud(
        target: &KdTree,
        target_covs: &[Matrix3<f64>],
        source_points: &[Vector3<f64>],
        source_covs: &[Matrix3<f64>],
        max_distance: f64,
        t_target_source: &IsometryMatrix3<f64>,
    ) -> Self {
        Self::find_with(source_points, source_covs, t_target_source, |ta| {
            let (index, point) = target.nearest(ta, max_distance * max_distance)?;
            Some((point, &target_covs[index]))
        })
    }

    /// The same for VGICP: every source point corresponds to the voxel that it falls into.
    ///
    /// [`VgicpFactor`](crate::VgicpFactor) does not store the correspondences, which is better if the cost
    /// is evaluated only once.
    pub fn find_voxels(
        target: &GaussianVoxelMap,
        source_points: &[Vector3<f64>],
        source_covs: &[Matrix3<f64>],
        t_target_source: &IsometryMatrix3<f64>,
    ) -> Self {
        Self::find_with(source_points, source_covs, t_target_source, |ta| {
            let voxel = target.lookup(&target.voxel_coord(ta))?;
            Some((&voxel.mean, &voxel.cov))
        })
    }

    /// `lookup` returns `(μ_B, C_B)` for `T a`.
    fn find_with<'a>(
        source_points: &[Vector3<f64>],
        source_covs: &[Matrix3<f64>],
        t_target_source: &IsometryMatrix3<f64>,
        lookup: impl Fn(&Vector3<f64>) -> Option<(&'a Vector3<f64>, &'a Matrix3<f64>)> + Sync,
    ) -> Self {
        let rotation = t_target_source.rotation.matrix();
        let find = |(a, cov_a): (&Vector3<f64>, &Matrix3<f64>)| {
            let (mean_b, cov_b) = lookup(&transform(t_target_source, a))?;
            let omega = (cov_b + rotation * cov_a * rotation.transpose())
                .try_inverse()
                .expect("covariances are positive definite");
            Some((*mean_b, omega))
        };
        Self(
            source_points
                .par_iter()
                .zip(source_covs)
                .map(find)
                .collect(),
        )
    }

    /// The fraction of the source points that have a correspondence (`inlier_fraction`).
    pub fn inlier_fraction(&self) -> f64 {
        let num_inliers = self.0.iter().flatten().count();
        num_inliers as f64 / self.0.len() as f64
    }

    /// The cost and its derivatives. `source_points` are those that were given to [`Self::find`].
    pub fn linearize(
        &self,
        source_points: &[Vector3<f64>],
        t_target_source: &IsometryMatrix3<f64>,
    ) -> Linearization {
        let rotation = t_target_source.rotation.matrix();
        sum_chunks(self.0.len(), |range| {
            let mut sum = Linearization::default();
            for i in range {
                if let Some((mean_b, omega)) = &self.0[i] {
                    let a = &source_points[i];
                    let ta = transform(t_target_source, a);
                    sum.add(a, &ta, rotation, &(mean_b - ta), omega);
                }
            }
            sum
        })
    }

    /// The cost only.
    pub fn error(
        &self,
        source_points: &[Vector3<f64>],
        t_target_source: &IsometryMatrix3<f64>,
    ) -> f64 {
        sum_chunks(self.0.len(), |range| {
            let mut sum = 0.0;
            for i in range {
                if let Some((mean_b, omega)) = &self.0[i] {
                    let e = mean_b - transform(t_target_source, &source_points[i]);
                    sum += e.dot(&(omega * e));
                }
            }
            sum
        })
    }
}
