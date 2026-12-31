//! CPU scan matching core of gtsam_points.
//!
//! The stages in the order in which a LiDAR frame passes through them:
//!
//! 1. [`find_neighbors`]: the k nearest neighbours of every point ([`KdTree`]).
//! 2. [`estimate_covariances`]: a disk-shaped covariance and a normal per point.
//! 3. [`GaussianVoxelMap`]: the target frame as one Gaussian per voxel.
//! 4. [`VgicpFactor`]: the cost between a voxelmap and a source frame, and its linearization.
//!
//! Registration against a map that grows scan by scan uses [`IVox`] instead of 3, which keeps the points
//! themselves, and [`GicpCorrespondences`] instead of 4.
//!
//! [`voxelgrid_groups`], [`randomgrid_sampling`] and [`find_inlier_points`] thin out a raw scan before all
//! of this.
//!
//! Everything runs in the current rayon thread pool, and every result is bitwise identical for any
//! number of threads.

mod covariance;
mod gicp;
mod ivox;
mod kdtree;
mod parallel;
#[cfg(not(feature = "libstdcxx"))]
mod random;
// The same interface with the algorithms of GCC's standard library. That file is GPL and not published.
#[cfg(feature = "libstdcxx")]
mod random {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../compat/random.rs"
    ));
}
mod sampling;
mod symmetric_eigen;
mod vgicp;
mod voxelmap;

pub use covariance::estimate_covariances;
pub use gicp::GicpCorrespondences;
pub use ivox::{IVox, IVoxVoxel};
pub use kdtree::{KdTree, Neighbor, find_neighbors};
pub use random::{Rng, shuffle, sort};
pub use sampling::{
    find_inlier_points, merge_sampling, random_sampling, randomgrid_sampling, voxelgrid_groups,
};
pub use vgicp::{Linearization, VgicpFactor, overlap, overlap_union};
pub use voxelmap::{GaussianVoxel, GaussianVoxelMap};
