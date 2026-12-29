use nalgebra::{Matrix3, Vector3};

use crate::gaussian::{GAUSSIAN_CELLS, pack};
use crate::memory::{Gpu, Region};

/// A point cloud in GPU memory: points, covariances and normals. gtsam_points: `PointCloudGPU`.
pub struct GpuPointCloud {
    pub(crate) gpu: Gpu,
    /// One Gaussian per point, with the normal as the extra values.
    pub(crate) region: Region,
    pub(crate) len: u32,
    pub(crate) has_normals: bool,
}

impl GpuPointCloud {
    /// Only [`crate::GpuVgicpFactor::set_surface_validation`] needs the normals.
    ///
    /// # Panics
    /// If there are no points, or not one covariance and normal per point.
    pub fn new(
        gpu: &Gpu,
        points: &[Vector3<f64>],
        covs: &[Matrix3<f64>],
        normals: Option<&[Vector3<f64>]>,
    ) -> Self {
        assert!(!points.is_empty(), "no points");
        assert_eq!(points.len(), covs.len());
        assert!(normals.is_none_or(|normals| normals.len() == points.len()));

        let normal = |i: usize| normals.map_or(Vector3::zeros(), |normals| normals[i]);
        let data = (0..points.len()).map(|i| pack(&points[i], &covs[i], &normal(i)));
        let len = points.len() as u32;
        let region = gpu.allocate(len * GAUSSIAN_CELLS);
        region.write(gpu, data.collect());
        Self {
            gpu: gpu.clone(),
            region,
            len,
            has_normals: normals.is_some(),
        }
    }
}
