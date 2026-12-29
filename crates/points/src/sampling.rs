// Derived from gtsam_points (point_cloud_cpu_funcs.cpp).
// SPDX-License-Identifier: MIT
// Copyright (c) 2021  Kenji Koide (k.koide@aist.go.jp)

//! Downsampling and outlier removal.
//!
//! These functions return point indices, so the caller applies them to all attributes of the points.

use nalgebra::{IsometryMatrix3, Vector3};
use rayon::prelude::*;

use crate::kdtree::KdTree;
use crate::random::{Rng, par_sort, sample, shuffle, sort};
use crate::vgicp::transform;

/// Bits per axis of a voxel key.
const COORD_BITS: u32 = 21;
/// Key of points that are not finite or do not fit into [`COORD_BITS`]. Comes after all others.
const INVALID_KEY: u64 = u64::MAX;
/// C++ handles this many points per task. The size changes the result, see [`groups`].
const BLOCK_SIZE: usize = 1024;

/// Identifies the voxel that contains the point, or [`INVALID_KEY`].
fn voxel_key(point: &Vector3<f64>, inv_resolution: f64) -> u64 {
    let mut key = 0;
    for axis in 0..3 {
        // The offset makes the coordinates positive.
        let offset = f64::from(1 << (COORD_BITS - 1));
        let coord = (point[axis] * inv_resolution).floor() + offset;
        // False for NaN
        if !(0.0..f64::from(1 << COORD_BITS)).contains(&coord) {
            return INVALID_KEY;
        }
        key |= (coord as u64) << (COORD_BITS * axis as u32);
    }
    key
}

/// The points `(key, index)`, sorted by the key of the voxel that they are in.
fn sort_by_voxel(points: &[Vector3<f64>], resolution: f64) -> Vec<(u64, usize)> {
    let inv_resolution = 1.0 / resolution;
    let key = |point| voxel_key(point, inv_resolution);
    let keys = points.par_iter().enumerate().map(|(i, p)| (key(p), i));
    let mut keys: Vec<_> = keys.collect();
    par_sort(&mut keys, |a, b| a.0.cmp(&b.0));
    keys
}

/// The points of each voxel.
///
/// C++ cuts the sorted points into blocks and handles each block on its own. A voxel that lies across
/// the boundary of two blocks therefore gives two groups.
fn groups(sorted: &[(u64, usize)]) -> impl Iterator<Item = &[(u64, usize)]> {
    let blocks = sorted.chunks(BLOCK_SIZE);
    blocks.flat_map(|block| block.chunk_by(|a, b| a.0 == b.0))
}

/// Groups of points to be replaced by their average (`gtsam_points::voxelgrid_sampling`).
///
/// Invalid points form groups, too. Their average is not finite or very far away.
pub fn voxelgrid_groups(points: &[Vector3<f64>], resolution: f64) -> Vec<Vec<usize>> {
    let sorted = sort_by_voxel(points, resolution);
    groups(&sorted)
        .map(|group| group.iter().map(|&(_, i)| i).collect())
        .collect()
}

/// Picks about `sampling_rate * points.len()` points at random, spread evenly over the voxels
/// (`gtsam_points::randomgrid_sampling`). Returns their indices in ascending order.
///
/// Every voxel gives the same number of points, or all of them if it has fewer. In contrast to an
/// average, a picked point keeps its exact time, which deskewing needs.
///
/// In C++ every thread has a random generator of its own, and the scheduler decides which voxels it is used
/// for. So with more than one thread (GLIM's default is 2) the result of C++ changes from run to run. This
/// function always uses one thread for the random part. With the feature `libstdcxx` the result is that of C++
/// with `num_threads = 1`.
pub fn randomgrid_sampling(
    points: &[Vector3<f64>],
    resolution: f64,
    sampling_rate: f64,
    rng: &mut Rng,
) -> Vec<usize> {
    if sampling_rate >= 0.99 {
        return (0..points.len()).collect();
    }
    let sorted = sort_by_voxel(points, resolution);

    // C++ counts the boundaries between voxels, which is one less than the number of voxels
    // (point_cloud_cpu_funcs.cpp:438).
    let num_boundaries = sorted.windows(2).filter(|w| w[0].0 != w[1].0).count();
    let num_wanted = sampling_rate * points.len() as f64;
    let points_per_voxel = if num_boundaries == 0 {
        // With all points in one voxel, C++ divides by zero and casts the infinity to an integer. That is
        // undefined, and gives zero on x86-64. So nothing is left of such a scan.
        0
    } else {
        (num_wanted / num_boundaries as f64).ceil() as usize
    };
    let max_num_points = (num_wanted * 1.2) as usize;

    let mut thread_rng = Rng::new(rng.next_u32());
    let mut sampled = Vec::new();
    for group in groups(&sorted).filter(|group| group[0].0 != INVALID_KEY) {
        let group: Vec<usize> = group.iter().map(|&(_, i)| i).collect();
        if group.len() < points_per_voxel {
            sampled.extend(group);
        } else {
            sampled.extend(sample(&group, points_per_voxel, &mut thread_rng));
        }
    }
    if sampled.len() > max_num_points {
        sampled = sample(&sampled, max_num_points, rng);
    }
    sampled.sort_unstable();
    sampled
}

/// Picks `sampling_rate * num_points` points at random (`gtsam_points::random_sampling`). Returns their
/// indices in ascending order.
pub fn random_sampling(num_points: usize, sampling_rate: f64, rng: &mut Rng) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..num_points).collect();
    if sampling_rate >= 0.99 {
        return indices;
    }
    shuffle(&mut indices, rng);
    indices.truncate((num_points as f64 * sampling_rate) as usize);
    indices.sort_unstable();
    indices
}

/// Merges clouds that overlap: picks one random point from every voxel (`gtsam_points::merge_frames`), and
/// at most `max_num_points` of these. Returns `(cloud, point)` indices, ordered by voxel.
///
/// The clouds are given with their poses. The voxels are aligned with the frame of the first one. If only
/// invalid points are left, C++ reads a point that does not exist. Here the result is empty.
pub fn merge_sampling(
    clouds: &[(IsometryMatrix3<f64>, &[Vector3<f64>])],
    resolution: f64,
    max_num_points: Option<usize>,
) -> Vec<(usize, usize)> {
    let inv_resolution = 1.0 / resolution;
    let mut sorted: Vec<(u64, u32, u32)> = Vec::new();
    for (i, (pose, points)) in (0..).zip(clouds) {
        let relative = clouds[0].0.inv_mul(pose);
        let key = |point| voxel_key(&transform(&relative, point), inv_resolution);
        let keys = points.par_iter().enumerate();
        sorted.par_extend(keys.map(|(j, point)| (key(point), i, j as u32)));
    }
    sorted.retain(|&(key, ..)| key != INVALID_KEY);
    sort(&mut sorted, |a, b| a.0.cmp(&b.0));

    let mut rng = Rng::default();
    let mut sampled = Vec::new();
    for voxel in sorted.chunk_by(|a, b| a.0 == b.0) {
        // Reservoir sampling: the n-th point takes the place of the chosen one with probability 1 / n.
        let mut chosen = voxel[0];
        for (n, &point) in (1..).zip(voxel).skip(1) {
            if rng.below(n) == 0 {
                chosen = point;
            }
        }
        sampled.push((chosen.1 as usize, chosen.2 as usize));
    }
    match max_num_points {
        Some(max) if sampled.len() > max => {
            let all: Vec<usize> = (0..sampled.len()).collect();
            let picked = sample(&all, max, &mut rng);
            picked.into_iter().map(|i| sampled[i]).collect()
        }
        _ => sampled,
    }
}

/// Statistical outlier removal (`gtsam_points::remove_outliers`): keeps the points whose mean distance to
/// their `k` nearest neighbours is below `mean + std_thresh * standard deviation` of all points.
///
/// The nearest neighbour is the point itself, with distance zero.
///
/// In a cloud of fewer than `k` points C++ reads out of bounds (point_cloud_cpu_funcs.cpp:721 copies
/// indices that were not found). Here the missing neighbours count as distance zero.
pub fn find_inlier_points(points: &[Vector3<f64>], k: usize, std_thresh: f64) -> Vec<usize> {
    let tree = KdTree::new(points);
    let mean_distance = |p| {
        let neighbors = tree.knn_search(p, k);
        neighbors.iter().map(|n| n.sq_dist.sqrt()).sum::<f64>() / k as f64
    };
    let distances: Vec<f64> = points.par_iter().map(mean_distance).collect();

    let n = points.len() as f64;
    let mean = distances.iter().sum::<f64>() / n;
    let variance = distances.iter().map(|d| d * d).sum::<f64>() / n - mean * mean;
    let threshold = mean + variance.sqrt() * std_thresh;
    (0..points.len())
        .filter(|&i| distances[i] < threshold)
        .collect()
}
