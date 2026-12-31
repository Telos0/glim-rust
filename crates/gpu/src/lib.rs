// Derived from gtsam_points. Copyright (c) 2021 Kenji Koide (k.koide@aist.go.jp)
// SPDX-License-Identifier: MIT

//! Scan matching of gtsam_points on an NVIDIA GPU. The kernels are written in Rust with CubeCL.
//!
//! 1. [`GpuPointCloud`]: a frame in GPU memory.
//! 2. [`GpuVoxelMap`]: the target frame as one Gaussian per voxel, in a hash table.
//! 3. [`GpuVgicpFactor`]: the cost between a voxelmap and a frame, as a factor for
//!    [`glim_graph::FactorGraph`]. All factors of a graph are computed in one batch.
//! 4. [`overlap`]: how much of a frame is covered by voxelmaps. [`overlaps`]: the same at many poses.
//!
//! `glim_points` has the same algorithms for the CPU and explains the cost function. The differences:
//!
//! - The GPU computes with `f32`. World poses stay in `f64` on the CPU, and the GPU only sees the
//!   relative pose of two frames, so the distance from the origin does not matter.
//! - The results are the same in every run, in spite of the parallel sums. In C++ the last digits change.

mod factor;
mod gaussian;
mod memory;
mod point_cloud;
mod vgicp;
mod voxelmap;

pub use factor::GpuVgicpFactor;
pub use memory::Gpu;
pub use point_cloud::GpuPointCloud;
pub use voxelmap::{GpuVoxel, GpuVoxelMap, overlap, overlaps};

use std::sync::Arc;

use glim_graph::{Factor, Values};
use glim_lie::Pose3;
use nalgebra::{Matrix3, Vector3};

impl Gpu {
    /// Compiles all kernels. Otherwise each is compiled when it is used first, which takes half a second
    /// altogether. Meanwhile a LiDAR makes 5 scans.
    pub fn compile_kernels(&self) {
        let cloud = GpuPointCloud::new(self, &[Vector3::zeros()], &[Matrix3::identity()], None);
        let cloud = Arc::new(cloud);
        let map = Arc::new(GpuVoxelMap::new(&cloud, 1.0));
        overlap(&[(&map, Pose3::identity())], &cloud);
        overlaps(&map, &cloud, &[Pose3::identity()]);
        let mut factor = GpuVgicpFactor::unary(Pose3::identity(), 0, map, cloud);
        let mut values = Values::new();
        values.insert(0, Pose3::identity());
        factor.linearize(&values);
        factor.error(&values);
    }
}
