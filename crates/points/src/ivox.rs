// Derived from gtsam_points (incremental_voxelmap.hpp, incremental_voxelmap_impl.hpp,
// flat_container.hpp).
// SPDX-FileCopyrightText: Copyright 2024 Kenji Koide
// SPDX-License-Identifier: MIT

//! iVox: a voxel grid of points that grows scan by scan and forgets old places.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;

use nalgebra::{Matrix3, Vector3};

use crate::kdtree::{KnnResult, Neighbor};
use crate::voxelmap::{CoordHasher, LRU_CLEAR_CYCLE, fast_floor};

/// More points than this are not added to a voxel. The default of gtsam_points, which GLIM keeps.
const MAX_POINTS_PER_VOXEL: usize = 20;
/// In a point index, the voxel comes above this many bits for the point within the voxel.
const POINT_ID_BITS: u32 = 32;

/// Map for the registration of the next scan (`gtsam_points::iVox`).
///
/// Adding a scan costs only as much as the scan has points, while a [`KdTree`](crate::KdTree) would have
/// to be built again for the whole map.
#[derive(Clone)]
pub struct IVox {
    inv_leaf_size: f64,
    min_sq_dist: f64,
    lru_horizon: usize,
    search_adjacent: bool,
    voxels: Vec<IVoxVoxel>,
    /// Position of each voxel in `voxels`.
    index: HashMap<Vector3<i32>, usize, BuildHasherDefault<CoordHasher>>,
    num_insertions: usize,
}

/// The points in one voxel (`VoxelInfo` and `FlatContainer`).
#[derive(Clone, Debug)]
pub struct IVoxVoxel {
    pub coord: Vector3<i32>,
    /// Number of the last insertion that had a point in this voxel.
    pub last_used: usize,
    pub points: Vec<Vector3<f64>>,
    pub covs: Vec<Matrix3<f64>>,
}

impl IVox {
    /// - `leaf_size`: size of the voxels in metres.
    /// - `min_dist`: a point is not added if its voxel has another one that is closer than this.
    /// - `lru_horizon`: voxels without a new point in this many insertions are removed.
    /// - `search_adjacent`: look for neighbours in the 6 voxels next to that of the query as well. C++:
    ///   `set_neighbor_voxel_mode(7)` for true and `(1)` for false.
    pub fn new(leaf_size: f64, min_dist: f64, lru_horizon: usize, search_adjacent: bool) -> Self {
        Self {
            inv_leaf_size: 1.0 / leaf_size,
            min_sq_dist: min_dist * min_dist,
            lru_horizon,
            search_adjacent,
            voxels: Vec::new(),
            index: HashMap::default(),
            num_insertions: 0,
        }
    }

    /// Adds a scan with one covariance per point. This changes the indices of the points in the map.
    pub fn insert(&mut self, points: &[Vector3<f64>], covs: &[Matrix3<f64>]) {
        assert_eq!(points.len(), covs.len());
        for (point, cov) in points.iter().zip(covs) {
            let coord = self.voxel_coord(point);
            let index = *self.index.entry(coord).or_insert_with(|| {
                self.voxels.push(IVoxVoxel {
                    coord,
                    last_used: 0,
                    points: Vec::new(),
                    covs: Vec::new(),
                });
                self.voxels.len() - 1
            });
            let voxel = &mut self.voxels[index];
            // Also if the point is not added.
            voxel.last_used = self.num_insertions;

            let too_close = |p: &Vector3<f64>| (p - point).norm_squared() < self.min_sq_dist;
            if voxel.points.len() < MAX_POINTS_PER_VOXEL && !voxel.points.iter().any(too_close) {
                voxel.points.push(*point);
                voxel.covs.push(*cov);
            }
        }

        self.num_insertions += 1;
        if self.num_insertions.is_multiple_of(LRU_CLEAR_CYCLE) {
            self.voxels
                .retain(|voxel| voxel.last_used + self.lru_horizon >= self.num_insertions);
            let coords = self.voxels.iter().map(|voxel| voxel.coord);
            self.index = coords.zip(0..).collect();
        }
    }

    /// Finds up to `k` points that are closer to `query` than `sqrt(max_sq_dist)`, closest first.
    ///
    /// Only looks into the voxel of the query and, with `search_adjacent`, those that share a face with
    /// it. So it can miss points that are farther than the distance to the border of these voxels.
    pub fn knn_search(&self, query: &Vector3<f64>, k: usize, max_sq_dist: f64) -> Vec<Neighbor> {
        const OFFSETS: [[i32; 3]; 7] = [
            [0, 0, 0],
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ];
        let num_offsets = if self.search_adjacent { 7 } else { 1 };
        let center = self.voxel_coord(query);
        let mut result = KnnResult::new(k, max_sq_dist);
        for &offset in &OFFSETS[..num_offsets] {
            if let Some(&voxel) = self.index.get(&(center + Vector3::from(offset))) {
                for (i, point) in self.voxels[voxel].points.iter().enumerate() {
                    result.push(Neighbor {
                        index: (voxel << POINT_ID_BITS) | i,
                        sq_dist: (point - query).norm_squared(),
                    });
                }
            }
        }
        result.neighbors
    }

    /// The point and its covariance at an index from [`Self::knn_search`].
    pub fn point(&self, index: usize) -> (&Vector3<f64>, &Matrix3<f64>) {
        let voxel = &self.voxels[index >> POINT_ID_BITS];
        let i = index & ((1 << POINT_ID_BITS) - 1);
        (&voxel.points[i], &voxel.covs[i])
    }

    /// All voxels in the order in which they were created.
    pub fn voxels(&self) -> &[IVoxVoxel] {
        &self.voxels
    }

    fn voxel_coord(&self, point: &Vector3<f64>) -> Vector3<i32> {
        point.map(|x| fast_floor(x * self.inv_leaf_size))
    }
}
