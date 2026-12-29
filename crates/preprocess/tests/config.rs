//! Reads the parameters from GLIM's configuration files.

use std::path::Path;

use glim_config::Config;
use glim_preprocess::{CloudPreprocessorParams, PerPointTimeSettings};
use nalgebra::Vector3;
use serde_json::json;

/// A file of GLIM itself
fn read(name: &str) -> Config {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden/data/config/input");
    Config::read(&directory.join(name)).unwrap()
}

#[test]
fn the_defaults_are_those_of_the_files() {
    let (preprocess, sensors) = (read("config_preprocess.json"), read("config_sensors.json"));
    assert_eq!(
        CloudPreprocessorParams::from_config(&preprocess, &sensors),
        Ok(CloudPreprocessorParams::default())
    );
    assert_eq!(
        PerPointTimeSettings::from_config(&sensors),
        PerPointTimeSettings::default()
    );
}

/// Every parameter has another value than in the file and in the C++ code.
#[test]
fn all_parameters_are_read() {
    let mut preprocess = Config::parse("{}").unwrap();
    for (name, value) in [
        ("distance_near_thresh", json!(2.0)),
        ("distance_far_thresh", json!(3.0)),
        ("use_random_grid_downsampling", json!(true)),
        ("downsample_resolution", json!(4.0)),
        ("random_downsample_target", json!(5)),
        ("random_downsample_rate", json!(0.6)),
        ("enable_outlier_removal", json!(true)),
        ("outlier_removal_k", json!(7)),
        ("outlier_std_mul_factor", json!(8.0)),
        ("enable_cropbox_filter", json!(true)),
        ("crop_bbox_frame", json!("imu")),
        ("crop_bbox_min", json!([1.0, 2.0, 3.0])),
        ("crop_bbox_max", json!([4.0, 5.0, 6.0])),
        ("k_correspondences", json!(9)),
    ] {
        preprocess.set("preprocess", name, value);
    }
    let mut sensors = Config::parse("{}").unwrap();
    for (name, value) in [
        ("global_shutter_lidar", json!(true)),
        ("T_lidar_imu", json!([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])),
        ("autoconf_perpoint_times", json!(false)),
        ("autoconf_prefer_frame_time", json!(true)),
        ("perpoint_relative_time", json!(false)),
        ("perpoint_time_scale", json!(1e-6)),
    ] {
        sensors.set("sensors", name, value);
    }

    let mut params = CloudPreprocessorParams::from_config(&preprocess, &sensors).unwrap();
    let crop_box = params.crop_box.take().unwrap();
    assert_eq!(crop_box.min, Vector3::new(1.0, 2.0, 3.0));
    assert_eq!(crop_box.max, Vector3::new(4.0, 5.0, 6.0));
    // p_imu = p_lidar - t
    assert_eq!(
        crop_box.t_box_lidar.translation,
        Vector3::new(-1.0, -2.0, -3.0)
    );
    assert_eq!(
        params,
        CloudPreprocessorParams {
            distance_near_thresh: 2.0,
            distance_far_thresh: 3.0,
            global_shutter: true,
            use_random_grid_downsampling: true,
            downsample_resolution: 4.0,
            downsample_target: 5,
            downsample_rate: 0.6,
            enable_outlier_removal: true,
            outlier_removal_k: 7,
            outlier_std_mul_factor: 8.0,
            crop_box: None,
            k_correspondences: 9,
        }
    );
    assert_eq!(
        PerPointTimeSettings::from_config(&sensors),
        PerPointTimeSettings {
            autoconf: false,
            prefer_frame_time: true,
            relative_time: false,
            point_time_scale: 1e-6,
        }
    );

    preprocess.set("preprocess", "crop_bbox_frame", "camera");
    assert!(CloudPreprocessorParams::from_config(&preprocess, &sensors).is_err());
    preprocess.set("preprocess", "crop_bbox_frame", "lidar");
    preprocess.set("preprocess", "crop_bbox_min", json!([9.0, 2.0, 3.0]));
    assert!(CloudPreprocessorParams::from_config(&preprocess, &sensors).is_err());
}
