// Derived from gtsam_points (integrated_vgicp_factor.cpp, integrated_matching_cost_factor.cpp), MIT License.
// Copyright (c) 2021 Kenji Koide

use std::sync::Arc;

use glim_graph::{Factor, GaussianFactor, HessianFactor, Key, Values};
use glim_lie::Pose3;
use glim_points::{GaussianVoxelMap, VgicpFactor, overlap_union};
use nalgebra::{IsometryMatrix3, Rotation3, SMatrix, SVector};
use rayon::prelude::*;

use crate::PointCloud;

/// Voxelmaps and matching costs. This is the part of [`SubMapping`](crate::SubMapping) and
/// [`GlobalMapping`](crate::GlobalMapping) that runs on the CPU or on a GPU.
///
/// The clouds always have points.
///
/// The implementation for the CPU is [`CpuCloudMatching`].
pub trait CloudMatching {
    /// The points of a keyframe or a submap, in the memory in which they are needed.
    type Cloud;
    /// One Gaussian for each occupied voxel.
    type VoxelMap;

    /// Name of the factors in `graph.txt`.
    const FACTOR_TYPE: &'static str;
    /// If the global mapping only uses a random part of the points (`randomsampling_rate`): whether the
    /// voxelmaps still get all of them. In C++ they do on the GPU, but not on the CPU.
    const VOXELIZE_ALL_POINTS: bool;

    fn cloud(&self, cloud: &PointCloud) -> Self::Cloud;

    fn voxelmap(&self, cloud: &Self::Cloud, resolution: f64) -> Self::VoxelMap;

    /// The fraction of the points of `source` that are in an occupied voxel of `target`.
    fn overlap(
        &self,
        target: &Self::VoxelMap,
        source: &Self::Cloud,
        t_target_source: &Pose3,
    ) -> f64 {
        self.overlap_union(&[(target, *t_target_source)], source)
    }

    /// [`Self::overlap`] at each of several poses `T_target_source`. Usually faster than one by one.
    fn overlaps(&self, target: &Self::VoxelMap, source: &Self::Cloud, poses: &[Pose3]) -> Vec<f64> {
        let overlaps = poses.iter().map(|t| self.overlap(target, source, t));
        overlaps.collect()
    }

    /// The fraction of the points of `source` that are in an occupied voxel of at least one target. Each comes
    /// with its `T_target_source`.
    fn overlap_union(&self, targets: &[(&Self::VoxelMap, Pose3)], source: &Self::Cloud) -> f64;

    /// The VGICP cost between two clouds. `keys` are the poses of the target and the source.
    ///
    /// [`Factor::error`] is `Σ eᵀΩe`, like in C++, but [`Factor::linearize`] approximates `½ Σ eᵀΩe`.
    fn factor(
        &self,
        keys: [Key; 2],
        target: &Arc<Self::VoxelMap>,
        source: &Arc<Self::Cloud>,
    ) -> Box<dyn Factor>;

    /// The same cost with a fixed pose of the target, so that only the source moves.
    fn factor_to_fixed(
        &self,
        t_world_target: &Pose3,
        source_key: Key,
        target: &Arc<Self::VoxelMap>,
        source: &Arc<Self::Cloud>,
    ) -> Box<dyn Factor>;
}

/// [`CloudMatching`] without a GPU. GLIM: `registration_error_factor_type` is `VGICP`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuCloudMatching;

impl CloudMatching for CpuCloudMatching {
    type Cloud = PointCloud;
    type VoxelMap = GaussianVoxelMap;

    const FACTOR_TYPE: &'static str = "vgicp";
    const VOXELIZE_ALL_POINTS: bool = false;

    fn cloud(&self, cloud: &PointCloud) -> PointCloud {
        cloud.clone()
    }

    fn voxelmap(&self, cloud: &PointCloud, resolution: f64) -> GaussianVoxelMap {
        let mut voxels = GaussianVoxelMap::new(resolution);
        voxels.insert(&cloud.points, &cloud.covs);
        voxels
    }

    /// One thread for each pose is twice as fast as several for its points.
    fn overlaps(
        &self,
        target: &GaussianVoxelMap,
        source: &PointCloud,
        poses: &[Pose3],
    ) -> Vec<f64> {
        let overlaps = poses.par_iter().map(|t| self.overlap(target, source, t));
        overlaps.collect()
    }

    fn overlap_union(&self, targets: &[(&GaussianVoxelMap, Pose3)], source: &PointCloud) -> f64 {
        let targets = targets.iter().map(|(target, t)| (*target, isometry(t)));
        overlap_union(&targets.collect::<Vec<_>>(), &source.points)
    }

    fn factor(
        &self,
        keys: [Key; 2],
        target: &Arc<GaussianVoxelMap>,
        source: &Arc<PointCloud>,
    ) -> Box<dyn Factor> {
        Box::new(CpuVgicpFactor {
            keys: keys.to_vec(),
            fixed_target_pose: None,
            target: target.clone(),
            source: source.clone(),
            linearization_point: None,
        })
    }

    fn factor_to_fixed(
        &self,
        t_world_target: &Pose3,
        source_key: Key,
        target: &Arc<GaussianVoxelMap>,
        source: &Arc<PointCloud>,
    ) -> Box<dyn Factor> {
        Box::new(CpuVgicpFactor {
            keys: vec![source_key],
            fixed_target_pose: Some(*t_world_target),
            target: target.clone(),
            source: source.clone(),
            linearization_point: None,
        })
    }
}

/// [`VgicpFactor`] as a function of the poses of both clouds, or only of the source. gtsam_points:
/// `IntegratedVGICPFactor`.
///
/// C++ stores the correspondences, 136 bytes for each point and factor. Here they are found again when they
/// are needed.
#[derive(Clone)]
struct CpuVgicpFactor {
    /// Target and source, or only the source.
    keys: Vec<Key>,
    fixed_target_pose: Option<Pose3>,
    target: Arc<GaussianVoxelMap>,
    source: Arc<PointCloud>,
    /// `T_target_source` at the last linearization, which determines the correspondences.
    linearization_point: Option<IsometryMatrix3<f64>>,
}

impl CpuVgicpFactor {
    fn at(&self, t_target_source: IsometryMatrix3<f64>) -> VgicpFactor<'_> {
        VgicpFactor {
            target: &self.target,
            source_points: &self.source.points,
            source_covs: &self.source.covs,
            t_target_source,
        }
    }

    fn relative_pose(&self, values: &Values) -> IsometryMatrix3<f64> {
        let source = values.pose3(self.keys[self.keys.len() - 1]);
        let target = match &self.fixed_target_pose {
            Some(target) => target,
            None => values.pose3(self.keys[0]),
        };
        isometry(&target.between(source))
    }
}

impl Factor for CpuVgicpFactor {
    fn keys(&self) -> &[Key] {
        &self.keys
    }

    fn is_expensive(&self) -> bool {
        true
    }

    /// Without the factor ½, like in C++.
    fn error(&self, values: &Values) -> f64 {
        let pose = self.relative_pose(values);
        self.at(self.linearization_point.unwrap_or(pose))
            .error_at(&pose)
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        let pose = self.relative_pose(values);
        self.linearization_point = Some(pose);
        let l = self.at(pose).linearize();

        // GTSAM stores the gradient with the opposite sign.
        if let &[source] = &self.keys[..] {
            let linear = -l.b_s;
            return HessianFactor::new(&[(source, 6)], l.h_ss.as_view(), linear.as_view(), l.error)
                .into();
        }
        let mut hessian = SMatrix::<f64, 12, 12>::zeros();
        hessian.fixed_view_mut::<6, 6>(0, 0).copy_from(&l.h_tt);
        hessian.fixed_view_mut::<6, 6>(0, 6).copy_from(&l.h_ts);
        hessian.fixed_view_mut::<6, 6>(6, 0).tr_copy_from(&l.h_ts);
        hessian.fixed_view_mut::<6, 6>(6, 6).copy_from(&l.h_ss);
        let mut linear = SVector::<f64, 12>::zeros();
        linear.fixed_rows_mut::<6>(0).copy_from(&-l.b_t);
        linear.fixed_rows_mut::<6>(6).copy_from(&-l.b_s);
        let variables = [(self.keys[0], 6), (self.keys[1], 6)];
        HessianFactor::new(&variables, hessian.as_view(), linear.as_view(), l.error).into()
    }
}

pub(crate) fn isometry(pose: &Pose3) -> IsometryMatrix3<f64> {
    IsometryMatrix3::from_parts(
        pose.translation.into(),
        Rotation3::from_matrix_unchecked(pose.rotation),
    )
}
