// Derived from gtsam_points (small_kdtree.hpp), which is itself derived from small_gicp.
// SPDX-FileCopyrightText: Copyright 2024 Kenji Koide
// SPDX-License-Identifier: MIT AND BSD-2-Clause
//
// The original is heavily inspired by nanoflann and carries nanoflann's license:
//
// Software License Agreement (BSD License)
//
// Copyright 2008-2009  Marius Muja (mariusm@cs.ubc.ca). All rights reserved.
// Copyright 2008-2009  David G. Lowe (lowe@cs.ubc.ca). All rights reserved.
// Copyright 2011-2024  Jose Luis Blanco (joseluisblancoc@gmail.com).
//   All rights reserved.
//
// THE BSD LICENSE
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//
// 1. Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR
// IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
// OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
// IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT,
// INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT
// NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
// THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

//! k-nearest-neighbour search with a KD-tree.

use nalgebra::Vector3;
use rayon::prelude::*;

/// Nodes with at most this many points are not split further.
const MAX_LEAF_SIZE: usize = 20;
/// The split axis is chosen from roughly this many points of a node.
const MAX_SCAN_COUNT: usize = 128;
/// Subtrees with at most this many points are built without spawning tasks.
const MIN_PARALLEL_SIZE: usize = 512;

/// One result of a nearest-neighbour search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Neighbor {
    /// Index into the points that the tree was built from.
    pub index: usize,
    pub sq_dist: f64,
}

/// KD-tree (`gtsam_points::KdTree`).
///
/// It has a copy of the points, sorted so that those of a leaf are next to each other in memory. C++
/// looks every point up through its index in the original cloud, which is slower.
pub struct KdTree {
    points: Vec<Vector3<f64>>,
    /// The index that each of `points` has in the original cloud.
    indices: Vec<usize>,
    root: Node,
}

enum Node {
    /// The points `points[first..last]`.
    Leaf { first: usize, last: usize },
    /// `p[axis] <= threshold` for all points on the left, `>=` for all points on the right.
    Split {
        axis: usize,
        threshold: f64,
        left: Box<Node>,
        right: Box<Node>,
    },
}

impl KdTree {
    pub fn new(points: &[Vector3<f64>]) -> Self {
        let mut indices: Vec<usize> = (0..points.len()).collect();
        let root = build_node(points, &mut indices, 0);
        Self {
            points: indices.iter().map(|&i| points[i]).collect(),
            indices,
            root,
        }
    }

    /// Finds the `k` points closest to `query`, closest first. Returns fewer than `k` only if the
    /// tree holds fewer points.
    pub fn knn_search(&self, query: &Vector3<f64>, k: usize) -> Vec<Neighbor> {
        assert!(k > 0);
        let mut result = KnnResult::new(k, f64::MAX);
        self.search_node(&self.root, query, &mut result);
        for neighbor in &mut result.neighbors {
            neighbor.index = self.indices[neighbor.index];
        }
        result.neighbors
    }

    /// Finds the point closest to `query`, if there is one closer than `sqrt(max_sq_dist)`. Returns its
    /// index and the point itself.
    pub fn nearest(
        &self,
        query: &Vector3<f64>,
        max_sq_dist: f64,
    ) -> Option<(usize, &Vector3<f64>)> {
        let mut result = KnnResult::new(1, max_sq_dist);
        self.search_node(&self.root, query, &mut result);
        let i = result.neighbors.pop()?.index;
        Some((self.indices[i], &self.points[i]))
    }

    /// `UnsafeKdTree::knn_search`. The result has indices into `self.points`.
    fn search_node(&self, node: &Node, query: &Vector3<f64>, result: &mut KnnResult) {
        match node {
            Node::Leaf { first, last } => {
                for (index, point) in (*first..).zip(&self.points[*first..*last]) {
                    let sq_dist = (point - query).norm_squared();
                    result.push(Neighbor { index, sq_dist });
                }
            }
            Node::Split {
                axis,
                threshold,
                left,
                right,
            } => {
                let diff = query[*axis] - threshold;
                let (near, far) = if diff < 0.0 {
                    (left, right)
                } else {
                    (right, left)
                };

                self.search_node(near, query, result);
                // Every point on the far side is at least |diff| away from the query, so the far
                // side matters only if the current k-th neighbour is farther away than that.
                if result.worst_sq_dist() > diff * diff {
                    self.search_node(far, query, result);
                }
            }
        }
    }
}

/// `KdTreeBuilderOMP::create_node`. `indices` is the part of the permutation that this node covers,
/// starting at `offset`.
fn build_node(points: &[Vector3<f64>], indices: &mut [usize], offset: usize) -> Node {
    let n = indices.len();
    if n <= MAX_LEAF_SIZE {
        return Node::Leaf {
            first: offset,
            last: offset + n,
        };
    }

    // Partition around the median (std::nth_element), which keeps the tree balanced. How the other
    // elements are ordered depends on the standard library, so the trees of C++ and Rust differ
    // below this point. The search is exact for any such tree, so its results do not.
    let axis = largest_variance_axis(points, indices);
    let median = n / 2;
    indices.select_nth_unstable_by(median, |&i, &j| points[i][axis].total_cmp(&points[j][axis]));
    let threshold = points[indices[median]][axis];

    let (left, right) = indices.split_at_mut(median);
    let mut build_left = || Box::new(build_node(points, left, offset));
    let mut build_right = || Box::new(build_node(points, right, offset + median));
    let (left, right) = if n > MIN_PARALLEL_SIZE {
        rayon::join(build_left, build_right)
    } else {
        (build_left(), build_right())
    };
    Node::Split {
        axis,
        threshold,
        left,
        right,
    }
}

/// `AxisAlignedProjection::find_axis`: the axis with the largest `Σx² - (Σx)²/n`, which is n times
/// the variance, over an evenly strided subset of the points.
fn largest_variance_axis(points: &[Vector3<f64>], indices: &[usize]) -> usize {
    let step = (indices.len() / MAX_SCAN_COUNT).max(1);
    let num_samples = indices.len() / step;

    let mut sum = Vector3::zeros();
    let mut sum_sq = Vector3::zeros();
    for &index in indices.iter().step_by(step).take(num_samples) {
        let p = points[index];
        sum += p;
        sum_sq += p.component_mul(&p);
    }
    let mean = sum / num_samples as f64;
    (sum_sq - mean.component_mul(&sum)).imax()
}

/// The best `k` candidates so far, closest first (`gtsam_points::KnnResult`).
pub(crate) struct KnnResult {
    k: usize,
    /// Candidates have to be closer than this.
    max_sq_dist: f64,
    pub(crate) neighbors: Vec<Neighbor>,
}

impl KnnResult {
    pub(crate) fn new(k: usize, max_sq_dist: f64) -> Self {
        Self {
            k,
            max_sq_dist,
            neighbors: Vec::with_capacity(k),
        }
    }

    /// The distance that a new candidate has to beat.
    fn worst_sq_dist(&self) -> f64 {
        if self.neighbors.len() < self.k {
            self.max_sq_dist
        } else {
            self.neighbors[self.k - 1].sq_dist
        }
    }

    pub(crate) fn push(&mut self, candidate: Neighbor) {
        if candidate.sq_dist >= self.worst_sq_dist() {
            return;
        }
        if self.neighbors.len() == self.k {
            self.neighbors.pop();
        }
        let position = self
            .neighbors
            .partition_point(|n| n.sq_dist <= candidate.sq_dist);
        self.neighbors.insert(position, candidate);
    }
}

/// Finds the `k` nearest neighbours of every point within its own cloud, so the first neighbour of a
/// point is the point itself (`glim::CloudPreprocessor::find_neighbors`).
///
/// Returns `k` indices per point, one point after the other. A cloud with fewer than `k` points
/// gives `points.len()` indices per point.
pub fn find_neighbors(points: &[Vector3<f64>], k: usize) -> Vec<usize> {
    let tree = KdTree::new(points);
    points
        .par_iter()
        .flat_map_iter(|p| {
            tree.knn_search(p, k)
                .into_iter()
                .map(|neighbor| neighbor.index)
        })
        .collect()
}
