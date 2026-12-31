//! The registration of `glim-localization` on the GPU, compared with the CPU, in a made up place.

#[path = "../../localization/tests/common/mod.rs"]
mod common;

use std::sync::Arc;

use common::{check, cloud, distance_and_angle, level_pose, map_submap, pose};
use glim_gpu::Gpu;
use glim_gpu_mapping::GpuCloudMatching;
use glim_lie::Pose3;
use glim_localization::{MapSubmap, Up, register, register_jointly};
use glim_mapping::{CloudMatching, CpuCloudMatching};

/// The poses in the world and the overlaps, for one submap and for all, without and with the vertical.
fn register_all<M: CloudMatching>(matching: &M) -> Vec<(Pose3, f64)> {
    let tilt = pose([0.25, -0.15, 0.6, 0.0, 0.0, 0.0]);
    let origins = [level_pose(-3.0, 1.0, 0.3), level_pose(4.0, -2.0, 0.9)];
    let map = origins.iter().enumerate();
    let map: Vec<MapSubmap<M>> = map
        .map(|(i, origin)| map_submap(matching, i, origin.compose(&tilt)))
        .collect();
    let targets: Vec<_> = map.iter().collect();

    let truth = level_pose(-1.0, 0.0, 0.5).compose(&tilt);
    let init = truth.compose(&pose([0.03, -0.02, 0.1, 0.3, -0.25, 0.1]));
    let source = Arc::new(matching.cloud(&cloud(&truth, 0.08)));
    let mut results = Vec::new();
    for up in [None, Some(Up::in_frame(&truth))] {
        let origin = &map[0].t_world_origin;
        let single = register(matching, &map[0], &source, &origin.between(&init), up);
        let t_world_source = origin.compose(&single.t_target_source);
        results.push((t_world_source, single.overlap));
        let joint = register_jointly(matching, &targets, &source, &init, up);
        results.push((joint.t_world_source, joint.overlap));
    }
    results
}

#[test]
fn registration() {
    let cpu = register_all(&CpuCloudMatching);
    let gpu = register_all(&GpuCloudMatching::new(Gpu::new()));
    for (gpu, cpu) in gpu.iter().zip(&cpu) {
        let (distance, angle) = distance_and_angle(&gpu.0, &cpu.0);
        check("GPU - CPU, pose [m, rad]", 1e-4, distance.max(angle));
        // Points at the edge of a voxel
        check("GPU - CPU, overlap", 1e-3, (gpu.1 - cpu.1).abs());
    }
}
