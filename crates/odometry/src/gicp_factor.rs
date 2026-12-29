// Derived from gtsam_points (integrated_matching_cost_factor.cpp).
// SPDX-License-Identifier: MIT
// Copyright (c) 2021  Kenji Koide (k.koide@aist.go.jp)

use std::sync::Arc;

use glim_graph::{Factor, GaussianFactor, HessianFactor, Key, Values};
use glim_lie::Pose3;
use glim_points::{GaussianVoxelMap, GicpCorrespondences, IVox, KdTree};
use nalgebra::{IsometryMatrix3, Matrix3, Rotation3, Vector3};

/// Aligns a scan with a map: the GICP or VGICP cost as a function of the pose of the scan in the map.
/// gtsam_points: `IntegratedGICPFactor_` and `IntegratedVGICPFactor` with a fixed target pose, which is
/// always the identity in GLIM.
///
/// Each linearization searches new correspondences, and [`Factor::error`] uses those of the last one. So
/// this is a different function in every iteration of the optimizer.
#[derive(Clone)]
pub struct GicpFactor {
    key: [Key; 1],
    target: Target,
    source_points: Arc<Vec<Vector3<f64>>>,
    source_covs: Arc<Vec<Matrix3<f64>>>,
    correspondences: Option<GicpCorrespondences>,
}

#[derive(Clone)]
enum Target {
    Points {
        map: Arc<IVox>,
        max_correspondence_distance: f64,
    },
    Cloud {
        tree: Arc<KdTree>,
        covs: Arc<Vec<Matrix3<f64>>>,
        max_correspondence_distance: f64,
    },
    Voxels(Arc<GaussianVoxelMap>),
}

impl GicpFactor {
    /// GICP. `key` is the pose `T_target_source`. The default of gtsam_points for the last parameter is 1 m.
    pub fn new(
        key: Key,
        target: Arc<IVox>,
        source_points: Arc<Vec<Vector3<f64>>>,
        source_covs: Arc<Vec<Matrix3<f64>>>,
        max_correspondence_distance: f64,
    ) -> Self {
        let target = Target::Points {
            map: target,
            max_correspondence_distance,
        };
        Self::with_target(key, target, source_points, source_covs)
    }

    /// GICP with a cloud that does not change as the target. `target_covs` belong to the points of the tree.
    pub fn with_cloud(
        key: Key,
        target: Arc<KdTree>,
        target_covs: Arc<Vec<Matrix3<f64>>>,
        source_points: Arc<Vec<Vector3<f64>>>,
        source_covs: Arc<Vec<Matrix3<f64>>>,
        max_correspondence_distance: f64,
    ) -> Self {
        let target = Target::Cloud {
            tree: target,
            covs: target_covs,
            max_correspondence_distance,
        };
        Self::with_target(key, target, source_points, source_covs)
    }

    /// VGICP. `key` is the pose `T_target_source`.
    pub fn with_voxels(
        key: Key,
        target: Arc<GaussianVoxelMap>,
        source_points: Arc<Vec<Vector3<f64>>>,
        source_covs: Arc<Vec<Matrix3<f64>>>,
    ) -> Self {
        Self::with_target(key, Target::Voxels(target), source_points, source_covs)
    }

    fn with_target(
        key: Key,
        target: Target,
        source_points: Arc<Vec<Vector3<f64>>>,
        source_covs: Arc<Vec<Matrix3<f64>>>,
    ) -> Self {
        Self {
            key: [key],
            target,
            source_points,
            source_covs,
            correspondences: None,
        }
    }

    /// The fraction of the source points that had a correspondence in the last linearization. `None` before
    /// the first one.
    pub fn inlier_fraction(&self) -> Option<f64> {
        let correspondences = self.correspondences.as_ref()?;
        Some(correspondences.inlier_fraction())
    }

    fn find_correspondences(&self, pose: &IsometryMatrix3<f64>) -> GicpCorrespondences {
        let (points, covs) = (&self.source_points, &self.source_covs);
        match &self.target {
            Target::Points {
                map,
                max_correspondence_distance,
            } => GicpCorrespondences::find(map, points, covs, *max_correspondence_distance, pose),
            Target::Cloud {
                tree,
                covs: target_covs,
                max_correspondence_distance: max_distance,
            } => GicpCorrespondences::find_in_cloud(
                tree,
                target_covs,
                points,
                covs,
                *max_distance,
                pose,
            ),
            Target::Voxels(map) => GicpCorrespondences::find_voxels(map, points, covs, pose),
        }
    }
}

impl Factor for GicpFactor {
    fn keys(&self) -> &[Key] {
        &self.key
    }

    /// Without the factor ½, like in C++.
    fn error(&self, values: &Values) -> f64 {
        let pose = isometry(values.pose3(self.key[0]));
        match &self.correspondences {
            Some(correspondences) => correspondences.error(&self.source_points, &pose),
            None => self
                .find_correspondences(&pose)
                .error(&self.source_points, &pose),
        }
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        let pose = isometry(values.pose3(self.key[0]));
        let correspondences = self.find_correspondences(&pose);
        let l = correspondences.linearize(&self.source_points, &pose);
        self.correspondences = Some(correspondences);
        let variables = [(self.key[0], 6)];
        HessianFactor::new(&variables, l.h_ss.as_view(), (-l.b_s).as_view(), l.error).into()
    }
}

pub(crate) fn isometry(pose: &Pose3) -> IsometryMatrix3<f64> {
    IsometryMatrix3::from_parts(
        pose.translation.into(),
        Rotation3::from_matrix_unchecked(pose.rotation),
    )
}
