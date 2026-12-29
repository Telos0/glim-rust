//! `golden/data/config` holds the configuration files of a run of the C++ GLIM and the copies that
//! GLIM itself wrote next to its map (`GlobalConfig::dump`).

use std::path::{Path, PathBuf};

use glim_config::{Config, GlobalConfig};
use nalgebra::Vector3;

fn golden(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../golden/data/config")
        .join(name)
}

#[test]
fn dump_matches_glim() {
    let mut global = GlobalConfig::open(&golden("input")).unwrap();
    // What GLIM's ROS wrapper fills in, and the directory the C++ run saw
    global.config.set("global", "config_path", "/out/config");
    global.config.set("meta", "imu_frame_id", "os_imu");
    global.config.set("meta", "lidar_frame_id", "os_sensor");

    let out = std::env::temp_dir().join(format!("glim-config-test-{}", std::process::id()));
    global.dump(&out).unwrap();
    let files = |directory: &Path| {
        let mut names: Vec<_> = std::fs::read_dir(directory)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        names.sort();
        names
    };
    let expected = files(&golden("dumped"));
    assert_eq!(expected.len(), 9);
    assert_eq!(files(&out), expected);
    for file in expected {
        assert_eq!(
            Config::read(&out.join(&file)).unwrap(),
            Config::read(&golden("dumped").join(&file)).unwrap(),
            "{file:?}"
        );
    }
    std::fs::remove_dir_all(out).unwrap();
}

#[test]
fn every_glim_config_parses() {
    let mut count = 0;
    for entry in std::fs::read_dir(golden("input")).unwrap() {
        Config::read(&entry.unwrap().path()).unwrap();
        count += 1;
    }
    assert_eq!(count, 15);
}

#[test]
fn typed_values() {
    let global = GlobalConfig::open(&golden("input")).unwrap();
    let odometry = global.load("config_odometry").unwrap();
    let get = |name| odometry.get::<f64>("odometry_estimation", name);
    assert_eq!(get("smoother_lag"), Some(5.0));
    assert_eq!(get("no_such_parameter"), None);
    assert_eq!(odometry.get::<bool>("no_such_module", "x"), None);

    let sensors = global.load("config_sensors").unwrap();
    let pose = sensors.get_pose("sensors", "T_lidar_imu").unwrap();
    assert_eq!(pose.translation, Vector3::new(-0.006, 0.012, -0.008));
    assert_eq!(pose.rotation, nalgebra::Matrix3::identity());
}

/// `[x, y, z, w]` order and normalization: this is a quarter turn around z, twice as long.
#[test]
fn pose_quaternion() {
    let s = 2f64.sqrt();
    let config = Config::parse(&format!(r#"{{"m": {{"T": [1, 2, 3, 0, 0, {s}, {s}]}}}}"#)).unwrap();
    let pose = config.get_pose("m", "T").unwrap();
    assert!((pose.rotation * Vector3::x() - Vector3::y()).amax() < 1e-15);
}

#[test]
fn comments() {
    let text = "{ // a \" quote\n \"m\": { /* \"x\": 1,\n */ \"url\": \"http://a/*b*/\\\"//\\\\\", \"n\": 4 /*/ */ } } // end";
    let config = Config::parse(text).unwrap();
    assert_eq!(
        config.get::<String>("m", "url").unwrap(),
        r#"http://a/*b*/"//\"#
    );
    assert_eq!(config.get::<i32>("m", "n"), Some(4));
    assert!(Config::parse("{ / }").is_err());
    // The error is on line 3 also when a comment spans lines
    let error = Config::parse("{ /* \n */\n oops }").unwrap_err();
    assert!(error.contains("line 3"), "{error}");
}

#[test]
#[should_panic(expected = "config parameter m/T")]
fn pose_with_missing_entry() {
    let config = Config::parse(r#"{"m": {"T": [0, 0, 0, 0, 0, 1]}}"#).unwrap();
    config.get_pose("m", "T");
}
