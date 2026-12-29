//! The submapping and the global mapping of GLIM's GPU preset.
//!
//! [`GpuCloudMatching`] compares points on the GPU, and [`glim_mapping`] does the rest.
//!
//! This is not part of `glim-mapping`, so that the CPU version does not need the GPU libraries.
//!
//! Ported from GLIM, MIT License, Copyright (c) 2024 koide3.

use std::sync::Arc;

use glim_gpu::{Gpu, GpuPointCloud, GpuVgicpFactor, GpuVoxelMap};
use glim_graph::{Factor, Key};
use glim_lie::Pose3;
use glim_mapping::{CloudMatching, PointCloud};

/// [`CloudMatching`] on a GPU. GLIM: `registration_error_factor_type` is `VGICP_GPU`.
pub struct GpuCloudMatching {
    gpu: Gpu,
}

impl GpuCloudMatching {
    pub fn new(gpu: Gpu) -> Self {
        Self { gpu }
    }
}

impl CloudMatching for GpuCloudMatching {
    type Cloud = GpuPointCloud;
    type VoxelMap = GpuVoxelMap;

    const FACTOR_TYPE: &'static str = "vgicp_gpu";
    const VOXELIZE_ALL_POINTS: bool = true;

    fn cloud(&self, cloud: &PointCloud) -> GpuPointCloud {
        GpuPointCloud::new(&self.gpu, &cloud.points, &cloud.covs, None)
    }

    fn voxelmap(&self, cloud: &GpuPointCloud, resolution: f64) -> GpuVoxelMap {
        GpuVoxelMap::new(cloud, resolution)
    }

    fn overlap(&self, target: &GpuVoxelMap, source: &GpuPointCloud, pose: &Pose3) -> f64 {
        glim_gpu::overlap(&[(target, *pose)], source)
    }

    fn factor(
        &self,
        [target_key, source_key]: [Key; 2],
        target: &Arc<GpuVoxelMap>,
        source: &Arc<GpuPointCloud>,
    ) -> Box<dyn Factor> {
        let (target, source) = (target.clone(), source.clone());
        Box::new(GpuVgicpFactor::binary(
            target_key, source_key, target, source,
        ))
    }
}
