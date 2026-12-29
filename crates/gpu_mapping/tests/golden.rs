//! The mapping with the GPU, compared with the golden data of `glim-mapping`. C++ computed those on the CPU with
//! `f64`, so the differences are those between `f32` and `f64`.
//!
//! ```text
//! cargo test -p glim-gpu-mapping -- --nocapture
//! ```

#[path = "../../mapping/tests/common/mod.rs"]
mod common;

use common::global_case::Case;
use common::{Input, check, golden_dir, pose_error, visit_bag};
use glim_config::GlobalConfig;
use glim_golden::{load_i64, load_matrices};
use glim_gpu::Gpu;
use glim_gpu_mapping::GpuCloudMatching;
use glim_mapping::{MapFactor, SubMap, SubMapping, SubMappingParams};

/// Inserts all submaps of a case and compares the poses after each.
fn check_global_mapping(name: &str, tolerance: f64) {
    let case = Case::load(name);
    let expected = load_matrices::<4, 4>(&case.file("t_world_origin"));
    let mut expected = expected.iter();
    let num_factors = load_i64(&case.file("num_factors")).data;
    let levels = case.params.submap_voxelmap_levels;

    let mut mapping = case.start(GpuCloudMatching::new(Gpu::new()));
    let mut error: f64 = 0.0;
    for (submap, num_factors) in case.submaps.iter().zip(num_factors) {
        mapping.insert_submap(submap.clone()).unwrap();
        // C++ has a factor for each voxelmap.
        let count = |factor: &MapFactor| match factor {
            MapFactor::Matching { .. } => levels,
            _ => 1,
        };
        let count: usize = mapping.factors().iter().map(count).sum();
        assert_eq!(count as i64, num_factors, "{name}");
        for submap in mapping.submaps() {
            let expected = expected.next().unwrap();
            error = error.max(pose_error(&submap.t_world_origin, expected));
        }
    }
    check(&format!("{name} poses [rad, m]"), tolerance, error);
}

#[test]
fn global_mapping() {
    check_global_mapping("gpu_preset_dense", 1e-4);
    check_global_mapping("drift", 1e-4);
}

/// The first submaps of the bag, with and without the optimization inside a submap.
#[test]
fn submapping() {
    let gpu = Gpu::new();
    for name in ["gpu_default", "gpu_optimized"] {
        let directory = golden_dir().join("../sub_mapping").join(name);
        let config = GlobalConfig::open(&directory).unwrap();
        let params = SubMappingParams::open(&config).unwrap();
        let mut mapping = SubMapping::new(params, GpuCloudMatching::new(gpu.clone()));
        let mut submaps: Vec<SubMap> = Vec::new();
        visit_bag(100, |input| match input {
            Input::Imu(sample) => mapping.insert_imu(sample),
            Input::Frame(frame) => submaps.extend(mapping.insert_frame(&frame)),
        });

        let file = |file: &str| format!("sub_mapping/{name}/{file}.npy");
        let num_frames = submaps.iter().map(|s| s.frames.len() as i64);
        let num_frames: Vec<_> = num_frames.collect();
        assert!(!submaps.is_empty());
        assert_eq!(
            num_frames,
            load_i64(&file("num_frames")).data[..submaps.len()]
        );
        let expected = load_matrices::<4, 4>(&file("t_world_origin"));
        let errors = submaps.iter().zip(&expected);
        let errors = errors.map(|(s, e)| pose_error(&s.t_world_origin, e));
        let error = errors.fold(0.0, f64::max);
        check(&format!("{name} poses [rad, m]"), 1e-4, error);
        let expected = load_matrices::<4, 4>(&file("t_origin_endpoint_r"));
        let errors = submaps.iter().zip(&expected);
        let errors = errors.map(|(s, e)| pose_error(&s.t_origin_endpoint_r, e));
        let error = errors.fold(0.0, f64::max);
        check(&format!("{name} last frame [rad, m]"), 1e-4, error);
    }
}
