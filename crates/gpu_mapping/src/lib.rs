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

    fn overlaps(&self, target: &GpuVoxelMap, source: &GpuPointCloud, poses: &[Pose3]) -> Vec<f64> {
        glim_gpu::overlaps(target, source, poses)
    }

    fn overlap_union(&self, targets: &[(&GpuVoxelMap, Pose3)], source: &GpuPointCloud) -> f64 {
        glim_gpu::overlap(targets, source)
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

    fn factor_to_fixed(
        &self,
        t_world_target: &Pose3,
        source_key: Key,
        target: &Arc<GpuVoxelMap>,
        source: &Arc<GpuPointCloud>,
    ) -> Box<dyn Factor> {
        let (target, source) = (target.clone(), source.clone());
        Box::new(GpuVgicpFactor::unary(
            *t_world_target,
            source_key,
            target,
            source,
        ))
    }
}
