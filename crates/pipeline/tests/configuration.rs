//! What happens with configurations and data that do not lead to a map.

use std::path::{Path, PathBuf};

use glim_config::{Config, GlobalConfig};
use glim_pipeline::{Execution, Pipeline};
use glim_preprocess::{PointCloud2, PointField, Stamp};
use nalgebra::Vector3;

/// A copy of GLIM's configuration with other parameters: `(file, module, name, value)`.
fn config(test: &str, changes: &[(&str, &str, &str, &str)]) -> GlobalConfig {
    let original = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden/data/config/input");
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(test);
    std::fs::create_dir_all(&directory).unwrap();
    for entry in std::fs::read_dir(original).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap();
        let mut config = Config::read(&path).unwrap();
        for (file, module, parameter, value) in changes {
            if name == *file {
                if let Ok(value) = value.parse::<bool>() {
                    config.set(module, parameter, value);
                } else if let Ok(value) = value.parse::<i64>() {
                    config.set(module, parameter, value);
                } else {
                    config.set(module, parameter, *value);
                }
            }
        }
        config.write(&directory.join(name)).unwrap();
    }
    GlobalConfig::open(&directory).unwrap()
}

const CPU_PRESET: [(&str, &str, &str, &str); 3] = [
    (
        "config.json",
        "global",
        "config_odometry",
        "config_odometry_cpu.json",
    ),
    (
        "config.json",
        "global",
        "config_sub_mapping",
        "config_sub_mapping_passthrough.json",
    ),
    (
        "config.json",
        "global",
        "config_global_mapping",
        "config_global_mapping_pose_graph.json",
    ),
];

#[cfg(not(feature = "gpu"))]
fn open_error(config: &GlobalConfig) -> String {
    Pipeline::open(config, Execution::ThreadPerStage)
        .err()
        .unwrap()
}

/// The odometry without an IMU
const CT_PRESET: [(&str, &str, &str, &str); 3] = [
    (
        "config.json",
        "global",
        "config_odometry",
        "config_odometry_ct.json",
    ),
    CPU_PRESET[1],
    CPU_PRESET[2],
];

/// The default modules of both mappings, without a GPU
const DEFAULT_MAPPING: [(&str, &str, &str, &str); 3] = [
    CPU_PRESET[0],
    (
        "config.json",
        "global",
        "config_sub_mapping",
        "config_sub_mapping_cpu.json",
    ),
    (
        "config.json",
        "global",
        "config_global_mapping",
        "config_global_mapping_cpu.json",
    ),
];

/// One after the other of the three modules of the GPU preset
#[cfg(not(feature = "gpu"))]
#[test]
fn names_a_module_that_is_missing() {
    for (name, missing, hint) in [
        (
            "odometry",
            "libodometry_estimation_gpu.so",
            "Available: lib",
        ),
        ("sub_mapping", "VGICP_GPU", "--features gpu"),
        ("global_mapping", "VGICP_GPU", "--features gpu"),
    ] {
        let is_other = |change: &&(&str, &str, &str, &str)| change.2 != format!("config_{name}");
        let changes: Vec<_> = CPU_PRESET.iter().filter(is_other).copied().collect();
        let error = open_error(&config(&format!("missing_{name}"), &changes));
        assert!(error.contains(missing), "{error}");
        assert!(error.contains(hint), "{error}");
    }
}

/// A scan of `num_points` points on a circle
fn scan(stamp: f64, num_points: u32) -> PointCloud2 {
    let field = |name: &str, offset| PointField {
        name: name.into(),
        offset,
        datatype: 7,
        count: 1,
    };
    let point = |i| {
        let (sin, cos) = (i as f32 * 0.1).sin_cos();
        [5.0 * cos, 5.0 * sin, 0.0].map(f32::to_le_bytes)
    };
    PointCloud2 {
        stamp: Stamp {
            sec: stamp as i32,
            nanosec: (stamp.fract() * 1e9) as u32,
        },
        frame_id: String::new(),
        height: 1,
        width: num_points,
        fields: vec![field("x", 0), field("y", 4), field("z", 8)],
        is_bigendian: false,
        point_step: 12,
        row_step: 12 * num_points,
        data: (0..num_points).flat_map(point).flatten().collect(),
    }
}

const EXECUTIONS: [Execution; 2] = [Execution::ThreadPerStage, Execution::OneThread];

/// Returns the number of frames in the map.
fn run_standing_still(config: &GlobalConfig, execution: Execution, num_points: u32) -> usize {
    let mut pipeline = Pipeline::open(config, execution).unwrap();
    stand_still(&mut pipeline, 10, num_points);
    let mapping = pipeline.finish().unwrap().mapping;
    mapping
        .submaps()
        .iter()
        .map(|submap| submap.frames.len())
        .sum()
}

/// The data of a sensor that does not move
fn stand_still(pipeline: &mut Pipeline, seconds: u32, num_points: u32) {
    for i in 0..100 * seconds {
        let stamp = 100.0 + f64::from(i) * 0.01;
        // In g, to be detected
        let acceleration = Vector3::new(0.0, 0.0, 1.0);
        pipeline
            .insert_imu(stamp, acceleration, Vector3::zeros())
            .unwrap();
        if i % 10 == 0 {
            // Stamps that go back
            let old = scan(stamp - 1.0, num_points);
            assert_eq!(pipeline.insert_points(&scan(stamp, num_points)), Ok(true));
            assert_eq!(pipeline.insert_points(&old), Ok(false));
            assert_eq!(
                pipeline.insert_imu(stamp - 1.0, acceleration, Vector3::zeros()),
                Ok(false)
            );
        }
    }
}

/// The corrections of a localization come with the submaps, so there have to be some. A map gets a single one of all frames.
#[test]
fn only_a_localization_makes_submaps_while_standing_still() {
    for (name, preset, sub_mapping) in [
        ("submaps", CPU_PRESET, "config_sub_mapping_passthrough.json"),
        (
            "submaps_default",
            DEFAULT_MAPPING,
            "config_sub_mapping_cpu.json",
        ),
    ] {
        let mut changes = preset.to_vec();
        for (name, value) in [
            ("max_num_keyframes", "3"),
            ("keyframe_update_min_points", "0"),
            // The odometry drifts, because the scan is a circle.
            ("max_keyframe_overlap", "0"),
            ("keyframe_update_interval_trans", "100"),
            ("keyframe_update_interval_rot", "100"),
        ] {
            changes.push((sub_mapping, "sub_mapping", name, value));
        }
        let config = config(name, &changes);
        let mut pipeline = Pipeline::open(&config, Execution::OneThread).unwrap();
        stand_still(&mut pipeline, 25, 500);
        let mapping = pipeline.finish().unwrap().mapping;
        assert_eq!(mapping.submaps().len(), 1, "{name}");
        let map = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}_map"));
        mapping.save(&map).unwrap();

        let mut pipeline =
            Pipeline::open_localization(&config, &map, None, Execution::OneThread).unwrap();
        stand_still(&mut pipeline, 25, 500);
        let live = pipeline.live().unwrap().clone();
        pipeline.finish().unwrap();
        let reports = std::iter::from_fn(|| live.take_report());
        // Every 5 s a keyframe, every 10 s a submap, and the rest
        assert_eq!(reports.count(), 3, "{name}");
    }
}

#[test]
fn standing_still_with_scans_that_have_points_or_not() {
    let mut configs = vec![
        config("still", &CPU_PRESET),
        config("still_default", &DEFAULT_MAPPING),
        config("still_ct", &CT_PRESET),
    ];
    if cfg!(feature = "gpu") {
        configs.push(config("still_gpu", &[]));
    }
    for config in &configs {
        for execution in EXECUTIONS {
            assert!(run_standing_still(config, execution, 500) > 60);
            run_standing_still(config, execution, 0);
        }
    }
}

#[test]
fn modules_that_are_switched_off() {
    for name in ["enable_local_mapping", "enable_global_mapping"] {
        let mut changes = CPU_PRESET.to_vec();
        changes.push(("config_ros.json", "glim_ros", name, "false"));
        let config = config(name, &changes);
        for execution in EXECUTIONS {
            assert_eq!(run_standing_still(&config, execution, 500), 0);
        }
    }
}

#[test]
fn scans_without_an_imu() {
    let mut pipeline =
        Pipeline::open(&config("only_scans", &CT_PRESET), Execution::OneThread).unwrap();
    for i in 0..100 {
        let scan = scan(100.0 + f64::from(i) * 0.1, 500);
        assert_eq!(pipeline.insert_points(&scan), Ok(true));
    }
    let mapping = pipeline.finish().unwrap().mapping;
    let num_frames = mapping.submaps().iter().map(|submap| submap.frames.len());
    assert_eq!(num_frames.sum::<usize>(), 100);
}

#[test]
fn no_messages() {
    for config in [
        config("no_messages", &CPU_PRESET),
        config("no_messages_default", &DEFAULT_MAPPING),
    ] {
        for execution in [EXECUTIONS[0], EXECUTIONS[1], Execution::Live] {
            let finished = Pipeline::open(&config, execution).unwrap().finish();
            assert!(finished.unwrap().mapping.submaps().is_empty());
        }
    }
}

#[test]
fn no_imu_data_is_an_error_and_not_a_hang() {
    let config = config("no_imu", &CPU_PRESET);
    for execution in EXECUTIONS {
        let mut pipeline = Pipeline::open(&config, execution).unwrap();
        // With a thread the error comes a bit later.
        let error = (0..1000)
            .find_map(|i| {
                pipeline
                    .insert_points(&scan(100.0 + f64::from(i) * 0.1, 50))
                    .err()
            })
            .unwrap();
        assert!(error.contains("no IMU data"), "{error}");
        let error = pipeline.insert_points(&scan(1000.0, 50)).unwrap_err();
        assert!(error.contains("has stopped"), "{error}");
        assert!(pipeline.finish().is_err());
    }
}
