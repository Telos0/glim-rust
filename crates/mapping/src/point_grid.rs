// Derived from gtsam_points (incremental_voxelmap.hpp, incremental_voxelmap_impl.hpp,
// flat_container.hpp).
// SPDX-FileCopyrightText: Copyright 2024 Kenji Koide
// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::sync::Arc;

use nalgebra::{Matrix3, Vector3};

use crate::PointCloud;

/// Collects points and leaves out those that are close to one that is already there.
/// gtsam_points: `IncrementalVoxelMap<FlatContainer>`.
///
/// [`IVox`](glim_points::IVox) does the same for the odometry. That one also finds neighbours and forgets
/// old voxels, but it has no normals.
pub(crate) struct PointGrid {
    inv_leaf_size: f64,
    min_sq_dist: f64,
    max_points_per_voxel: usize,
    voxels: Vec<Voxel>,
    /// Position of each voxel in `voxels`.
    index: HashMap<Vector3<i32>, usize>,
}

#[derive(Default)]
struct Voxel {
    points: Vec<Vector3<f64>>,
    normals: Vec<Vector3<f64>>,
    covs: Vec<Matrix3<f64>>,
}

impl PointGrid {
    /// A point is not added if its voxel has another one that is closer than `min_dist`, or has
    /// `max_points_per_voxel` points already.
    pub fn new(leaf_size: f64, min_dist: f64, max_points_per_voxel: usize) -> Self {
        Self {
            inv_leaf_size: 1.0 / leaf_size,
            min_sq_dist: min_dist * min_dist,
            max_points_per_voxel,
            voxels: Vec::new(),
            index: HashMap::new(),
        }
    }

    pub fn insert(&mut self, cloud: &PointCloud) {
        for (i, point) in cloud.points.iter().enumerate() {
            let coord = point.map(|x| (x * self.inv_leaf_size).floor() as i32);
            let index = *self.index.entry(coord).or_insert_with(|| {
                self.voxels.push(Voxel::default());
                self.voxels.len() - 1
            });
            let voxel = &mut self.voxels[index];
            let too_close = |p: &Vector3<f64>| (p - point).norm_squared() < self.min_sq_dist;
            if voxel.points.len() < self.max_points_per_voxel && !voxel.points.iter().any(too_close)
            {
                voxel.points.push(*point);
                voxel.normals.push(cloud.normals[i]);
                voxel.covs.push(cloud.covs[i]);
            }
        }
    }

    pub fn num_voxels(&self) -> usize {
        self.voxels.len()
    }

    pub fn clear(&mut self) {
        self.voxels.clear();
        self.index.clear();
    }

    /// All points, voxel by voxel in the order in which the voxels were created. C++: `voxel_data`.
    pub fn cloud(&self) -> PointCloud {
        let voxels = &self.voxels;
        PointCloud {
            points: Arc::new(voxels.iter().flat_map(|v| &v.points).copied().collect()),
            normals: Arc::new(voxels.iter().flat_map(|v| &v.normals).copied().collect()),
            covs: Arc::new(voxels.iter().flat_map(|v| &v.covs).copied().collect()),
        }
    }
}
