// Derived from gtsam_points (gaussian_voxelmap_cpu.cpp, incremental_voxelmap_impl.hpp, fast_floor.hpp).
// SPDX-FileCopyrightText: Copyright 2021, 2024 Kenji Koide
// SPDX-License-Identifier: MIT

//! Voxel grid with one Gaussian per occupied voxel.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use nalgebra::{Matrix3, Vector3};

/// Old voxels are removed at every 10th insertion. The default of gtsam_points, which GLIM keeps.
pub(crate) const LRU_CLEAR_CYCLE: usize = 10;

/// The Gaussian of one voxel (`gtsam_points::GaussianVoxel`).
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianVoxel {
    pub coord: Vector3<i32>,
    pub num_points: usize,
    /// Mean of the points.
    pub mean: Vector3<f64>,
    /// Mean of the covariances of the points. This is not the scatter of the points around `mean`,
    /// so a voxel with a single point has a usable covariance, too.
    pub cov: Matrix3<f64>,
    /// Number of the last insertion that had a point in this voxel.
    last_used: usize,
    /// `mean` and `cov` hold sums while this is false, which is only the case during `insert`.
    finalized: bool,
}

impl GaussianVoxel {
    fn new(coord: Vector3<i32>) -> Self {
        Self {
            coord,
            num_points: 0,
            mean: Vector3::zeros(),
            cov: Matrix3::zeros(),
            last_used: 0,
            finalized: false,
        }
    }

    fn add(&mut self, point: &Vector3<f64>, cov: &Matrix3<f64>) {
        if self.finalized {
            self.finalized = false;
            self.mean *= self.num_points as f64;
            self.cov *= self.num_points as f64;
        }
        self.num_points += 1;
        self.mean += point;
        self.cov += cov;
    }

    fn finalize(&mut self) {
        if !self.finalized {
            self.mean /= self.num_points as f64;
            self.cov /= self.num_points as f64;
            self.finalized = true;
        }
    }
}

/// `gtsam_points::GaussianVoxelMapCPU`
#[derive(Clone)]
pub struct GaussianVoxelMap {
    inv_resolution: f64,
    lru_horizon: usize,
    num_insertions: usize,
    voxels: Vec<GaussianVoxel>,
    /// Position of each voxel in `voxels`.
    index: HashMap<Vector3<i32>, usize, BuildHasherDefault<CoordHasher>>,
}

impl GaussianVoxelMap {
    /// Creates an empty map with voxels of `resolution` metres that keeps everything.
    pub fn new(resolution: f64) -> Self {
        Self::with_lru_horizon(resolution, usize::MAX)
    }

    /// Creates an empty map that removes voxels without a new point in `lru_horizon` insertions.
    pub fn with_lru_horizon(resolution: f64, lru_horizon: usize) -> Self {
        Self {
            inv_resolution: 1.0 / resolution,
            lru_horizon,
            num_insertions: 0,
            voxels: Vec::new(),
            index: HashMap::default(),
        }
    }

    /// Adds a point cloud with one covariance per point.
    pub fn insert(&mut self, points: &[Vector3<f64>], covs: &[Matrix3<f64>]) {
        assert_eq!(points.len(), covs.len());
        for (point, cov) in points.iter().zip(covs) {
            let coord = self.voxel_coord(point);
            let index = *self.index.entry(coord).or_insert_with(|| {
                self.voxels.push(GaussianVoxel::new(coord));
                self.voxels.len() - 1
            });
            self.voxels[index].last_used = self.num_insertions;
            self.voxels[index].add(point, cov);
        }

        self.num_insertions += 1;
        if self.num_insertions.is_multiple_of(LRU_CLEAR_CYCLE) {
            self.voxels.retain(|voxel| {
                voxel.last_used.saturating_add(self.lru_horizon) >= self.num_insertions
            });
            let coords = self.voxels.iter().map(|voxel| voxel.coord);
            self.index = coords.zip(0..).collect();
        }
        for voxel in &mut self.voxels {
            voxel.finalize();
        }
    }

    /// The voxel that contains `point`: `floor(point / resolution)`.
    pub fn voxel_coord(&self, point: &Vector3<f64>) -> Vector3<i32> {
        point.map(|x| fast_floor(x * self.inv_resolution))
    }

    pub fn lookup(&self, coord: &Vector3<i32>) -> Option<&GaussianVoxel> {
        self.index.get(coord).map(|&i| &self.voxels[i])
    }

    /// All voxels in the order in which they were created.
    pub fn voxels(&self) -> &[GaussianVoxel] {
        &self.voxels
    }
}

/// `floor(x)` as an integer. The cast rounds towards zero, which is one too high for negative
/// non-integers. Without the correction the voxels around zero would be twice as wide.
pub(crate) fn fast_floor(x: f64) -> i32 {
    let truncated = x as i32;
    truncated - i32::from(x < f64::from(truncated))
}

/// Multiplicative hash for voxel coordinates.
///
/// The voxel lookup is in the inner loop of VGICP, and the default hasher of `HashMap` pays for a
/// resistance against malicious keys that is not needed here. C++ uses `XORVector3iHash`. The hash
/// function affects speed only, because the map is never iterated.
#[derive(Default)]
pub(crate) struct CoordHasher(u64);

impl Hasher for CoordHasher {
    fn write_i32(&mut self, x: i32) {
        // 2^64 / golden ratio, which spreads consecutive integers evenly.
        self.0 = (self.0.rotate_left(5) ^ u64::from(x as u32)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    /// nalgebra also hashes the number of rows and columns, which is the same for all keys.
    fn write_usize(&mut self, _: usize) {}

    fn write(&mut self, _: &[u8]) {
        unreachable!("Vector3<i32> hashes only its shape and its elements");
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_floor_rounds_down() {
        for x in [-2.0, -1.5, -1e-9, -0.0, 0.0, 0.3, 1.0, 1.999] {
            assert_eq!(fast_floor(x), x.floor() as i32, "{x}");
        }
    }

    #[test]
    fn forgets_old_voxels() {
        let at = |x: f64| [Vector3::new(x, 0.5, 0.5)];
        let mut map = GaussianVoxelMap::with_lru_horizon(1.0, 5);
        map.insert(&at(0.5), &[Matrix3::identity()]);
        for _ in 1..10 {
            assert_eq!(map.lookup(&Vector3::zeros()).unwrap().num_points, 1);
            map.insert(&at(1.5), &[Matrix3::identity()]);
        }
        assert_eq!(map.lookup(&Vector3::zeros()), None);
        assert_eq!(map.lookup(&Vector3::new(1, 0, 0)).unwrap().num_points, 9);
    }

    #[test]
    fn second_insert_updates_the_mean() {
        let points = [0.1, 0.3, 0.8].map(|x| Vector3::new(x, 0.5, 0.5));
        let covs = [1.0, 2.0, 6.0].map(|s| Matrix3::identity() * s);
        let mut map = GaussianVoxelMap::new(1.0);
        map.insert(&points[..2], &covs[..2]);
        map.insert(&points[2..], &covs[2..]);

        let voxel = map.lookup(&Vector3::new(0, 0, 0)).unwrap();
        assert_eq!(voxel.num_points, 3);
        assert!((voxel.mean - Vector3::new(0.4, 0.5, 0.5)).amax() < 1e-15);
        assert!((voxel.cov - Matrix3::identity() * 3.0).amax() < 1e-15);
        assert_eq!(map.lookup(&Vector3::new(-1, 0, 0)), None);
    }
}
