// Derived from glim (sub_map.hpp), MIT License.
// Copyright (c) 2024 koide3

use std::sync::Arc;

use glim_lie::Pose3;
use glim_odometry::EstimationFrame;
use nalgebra::{Matrix3, Vector3};

/// A few seconds of the trajectory with one merged point cloud. GLIM: `SubMap`.
///
/// From here on the submap is rigid: the global mapping only changes `t_world_origin`. It keeps the submaps
/// with a [`CompactCloud`], see [`Self::compact`].
#[derive(Debug, Clone)]
pub struct SubMap<C = PointCloud> {
    pub id: usize,
    /// The origin is the pose of the frame in the middle, see [`Self::origin_frame`].
    pub t_world_origin: Pose3,
    /// Pose of the first frame.
    pub t_origin_endpoint_l: Pose3,
    /// Pose of the last frame.
    pub t_origin_endpoint_r: Pose3,
    /// The merged points in the frame of the origin. C++: `frame`.
    pub cloud: C,
    /// The frames without their points. An optimization within the submap may have changed their poses.
    pub frames: Vec<EstimationFrame>,
    /// The same frames with the poses that the odometry gave them.
    pub odom_frames: Vec<EstimationFrame>,
}

impl<C> SubMap<C> {
    pub fn origin_frame(&self) -> &EstimationFrame {
        &self.frames[self.frames.len() / 2]
    }
}

impl SubMap {
    pub fn compact(self) -> SubMap<CompactCloud> {
        SubMap {
            id: self.id,
            t_world_origin: self.t_world_origin,
            t_origin_endpoint_l: self.t_origin_endpoint_l,
            t_origin_endpoint_r: self.t_origin_endpoint_r,
            cloud: CompactCloud::new(&self.cloud),
            frames: self.frames,
            odom_frames: self.odom_frames,
        }
    }
}

/// Points with a normal and a covariance each. Cloning is cheap.
#[derive(Debug, Clone, Default)]
pub struct PointCloud {
    pub points: Arc<Vec<Vector3<f64>>>,
    pub normals: Arc<Vec<Vector3<f64>>>,
    pub covs: Arc<Vec<Matrix3<f64>>>,
}

impl PointCloud {
    /// gtsam_points: `transform`
    pub(crate) fn transformed(&self, pose: &Pose3) -> Self {
        let r = &pose.rotation;
        let points = self.points.iter().map(|p| pose.transform_from(p));
        let normals = self.normals.iter().map(|n| r * n);
        let covs = self.covs.iter().map(|cov| r * cov * r.transpose());
        Self {
            points: Arc::new(points.collect()),
            normals: Arc::new(normals.collect()),
            covs: Arc::new(covs.collect()),
        }
    }

    /// gtsam_points: `sample`
    pub(crate) fn select(&self, indices: &[usize]) -> Self {
        Self {
            points: Arc::new(indices.iter().map(|&i| self.points[i]).collect()),
            normals: Arc::new(indices.iter().map(|&i| self.normals[i]).collect()),
            covs: Arc::new(indices.iter().map(|&i| self.covs[i]).collect()),
        }
    }
}

/// A [`PointCloud`] with the precision of the files of a map. Cloning is cheap.
///
/// The global mapping keeps the points of all submaps until the end. This takes 48 bytes per point instead
/// of 120, and 192 in C++. The registration has its own data.
#[derive(Debug, Clone, Default)]
pub struct CompactCloud {
    pub points: Arc<Vec<Vector3<f32>>>,
    pub normals: Arc<Vec<Vector3<f32>>>,
    /// `[xx, xy, xz, yy, yz, zz]`
    pub covs: Arc<Vec<[f32; 6]>>,
}

impl CompactCloud {
    fn new(cloud: &PointCloud) -> Self {
        let upper = |c: &Matrix3<f64>| [c.m11, c.m12, c.m13, c.m22, c.m23, c.m33].map(|x| x as f32);
        Self {
            points: Arc::new(cloud.points.iter().map(|p| p.cast()).collect()),
            normals: Arc::new(cloud.normals.iter().map(|n| n.cast()).collect()),
            covs: Arc::new(cloud.covs.iter().map(upper).collect()),
        }
    }

    pub(crate) fn to_f64(&self) -> PointCloud {
        let symmetric = |c: &[f32; 6]| {
            let [xx, xy, xz, yy, yz, zz] = c.map(f64::from);
            Matrix3::new(xx, xy, xz, xy, yy, yz, xz, yz, zz)
        };
        PointCloud {
            points: Arc::new(self.points.iter().map(|p| p.cast()).collect()),
            normals: Arc::new(self.normals.iter().map(|n| n.cast()).collect()),
            covs: Arc::new(self.covs.iter().map(symmetric).collect()),
        }
    }
}
