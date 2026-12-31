//! A robot that drives through a made up yard: clicks, corrections, and what the reports say about them.

mod common;

use std::sync::Arc;

use common::{check, cloud, distance_and_angle, level_pose, map_submap, pose};
use glim_config::Config;
use glim_imu::ImuBias;
use glim_lie::Pose3;
use glim_localization::{
    Budget, Click, ClickRefusal, Decision, GlobalInitializationFailure, Limits, Localization,
    LocalizationParams, LocalizationState, MapMatchingParams, RelocalizationFailure,
    RelocalizationParams, Report, StopReason, SubmapRefusal,
};
use glim_mapping::{CpuCloudMatching, PointCloud, SubMap};
use glim_odometry::EstimationFrame;
use nalgebra::{Vector3, Vector6};

const CONFIG: &str = r#"{
  "global_mapping": {
    "submap_voxel_resolution": 0.5,
    "max_implicit_loop_distance": 50.0,
    "min_implicit_loop_overlap": 0.2
  },
  "localization": {
    "max_submap_distance": 30.0,
    "max_correction_dist": 2.0,
    "min_relocalization_overlap": 0.7,
    "relocalization_max_targets": 1,
    "relocalization_multi_start": 1,
    "linear_search_window": 2.0,
    "angular_search_window": 1.05,
    "matching_dist_penalty": 0.01,
    "global_min_overlap": 0.7,
    "max_unmatched_distance": 5.0
  }
}"#;

fn params(change: impl Fn(&mut Config)) -> Result<LocalizationParams, String> {
    let mut config = Config::parse(CONFIG).unwrap();
    change(&mut config);
    LocalizationParams::from_config(&config)
}

fn localization() -> Localization<CpuCloudMatching> {
    let origins = [
        level_pose(-3.0, 1.0, 0.3),
        level_pose(4.0, -2.0, 0.9),
        level_pose(0.5, 4.0, -1.2),
    ];
    let map = origins.iter().enumerate();
    // Their numbers are not their places in the list.
    let map = map.map(|(i, origin)| map_submap(&CpuCloudMatching, 10 + i, *origin));
    Localization::new(CpuCloudMatching, params(|_| {}).unwrap(), map.collect())
}

/// The odometry begins somewhere else, turned, but level.
fn t_map_odom() -> Pose3 {
    pose([0.0, 0.0, 2.0, 30.0, -20.0, 5.0])
}

fn x(x: f64) -> Pose3 {
    pose([0.0, 0.0, 0.0, x, 0.0, 0.0])
}

fn frame(stamp: f64, t_world_imu: Pose3) -> EstimationFrame {
    EstimationFrame {
        id: 0,
        stamp,
        t_lidar_imu: Pose3::identity(),
        t_world_imu,
        v_world_imu: Vector3::zeros(),
        imu_bias: ImuBias::from_vector(&Vector6::zeros()),
        covariances: None,
        raw: Arc::default(),
        imu_rate_trajectory: Vec::new(),
        points: Arc::default(),
        normals: Arc::default(),
        covs: Arc::default(),
    }
}

/// Two scans, 2 s and 2 m apart, and what the sensor sees at the second one. The first is at `time`.
///
/// The robot drives from (-5, 0) along x with 1 m/s. `error` is that of the odometry, from the left and in the axes of the map.
fn submap(time: f64, error: &Pose3) -> SubMap {
    let truth = |time: f64| level_pose(-5.0 + time, 0.0, 0.1);
    let frames = [time, time + 2.0];
    let frames = frames.map(|time| {
        let t_odom_imu = t_map_odom().between(&error.compose(&truth(time)));
        frame(time, t_odom_imu)
    });
    let origin = frames[1].t_world_imu;
    SubMap {
        id: 0,
        t_world_origin: origin,
        t_origin_endpoint_l: origin.between(&frames[0].t_world_imu),
        t_origin_endpoint_r: Pose3::identity(),
        cloud: cloud(&truth(time + 2.0), 0.08),
        frames: frames.to_vec(),
        odom_frames: frames.to_vec(),
    }
}

/// The odometry of the scans of a submap. It has to come first.
fn insert_scans(localization: &mut Localization<CpuCloudMatching>, submap: &SubMap) {
    for frame in &submap.odom_frames {
        localization.insert_odometry(frame.stamp, frame.t_world_imu);
    }
}

fn insert(localization: &mut Localization<CpuCloudMatching>, submap: &SubMap) -> Report {
    insert_scans(localization, submap);
    localization.insert_submap(submap)
}

/// A click at the last scan of a submap. `error` is that of the click.
fn click(submap: &SubMap, error: &Pose3) -> Click {
    let t_odom_imu = submap.odom_frames[1].t_world_imu;
    Click {
        t_map_imu: t_map_odom().compose(&t_odom_imu).compose(error),
        t_odom_imu,
        floor_height: None,
    }
}

fn insert_click(
    localization: &mut Localization<CpuCloudMatching>,
    submap: &SubMap,
    error: &Pose3,
) -> Vec<Report> {
    insert_scans(localization, submap);
    localization.relocalize(&click(submap, error), submap)
}

/// `error` is that of the odometry, which the localization has to find.
fn assert_right(report: &Report, error: &Pose3) {
    let expected = error.inverse().compose(&t_map_odom());
    let (distance, angle) = distance_and_angle(&report.t_map_odom.unwrap(), &expected);
    // The lever from the origin of the odometry to the robot is 40 m.
    check("T_map_odom [m]", 0.1, distance);
    check("T_map_odom [rad]", 2e-3, angle);
}

const NONE: [f64; 6] = [0.0; 6];
/// Farther than the search radius, m
const FAR: f64 = 45.0;

fn is_same(a: &Report, b: &Report) -> bool {
    let without_time = |report: &Report| Report {
        duration: Default::default(),
        ..report.clone()
    };
    without_time(a) == without_time(b)
}

#[test]
fn a_click_and_the_corrections_after_it() {
    let right = pose(NONE);
    let mut localization = localization();
    let refused = localization.refuse(ClickRefusal::NoOdometry);
    assert_eq!(refused.stamp, None);
    assert_eq!(refused.state, LocalizationState::NotLocated);

    // Nobody knows where to look for the first submap.
    let report = insert(&mut localization, &submap(0.0, &right));
    assert_eq!(report.decision, Decision::NotLocated);
    assert_eq!((report.t_map_odom, report.stamp), (None, Some(2.0)));

    // A wrong click. The submap that was closed for it has its own report.
    let reports = insert_click(&mut localization, &submap(2.1, &right), &x(FAR));
    let [refused, not_located] = &reports[..] else {
        panic!("{reports:?}")
    };
    let failure = ClickRefusal::Search(RelocalizationFailure::NoSubmapNearby);
    assert_eq!(refused.decision, Decision::Click(Err(failure)));
    assert_eq!(not_located.decision, Decision::NotLocated);
    assert_eq!(not_located.state, LocalizationState::NotLocated);

    let error = pose([0.0, 0.0, 0.2, 0.5, -0.3, 0.0]);
    let reports = insert_click(&mut localization, &submap(4.2, &right), &error);
    let [accepted] = &reports[..] else {
        panic!("{reports:?}")
    };
    assert_eq!(accepted.decision, Decision::Click(Ok(())));
    assert_eq!(accepted.state, LocalizationState::Tracking);
    assert!(accepted.overlap.unwrap() > 0.7 && accepted.target.unwrap() >= 10);
    let pull = (accepted.pull.unwrap() - 0.5f64.hypot(0.3)).abs();
    check("way from the click [m]", 0.02, pull);
    assert_right(accepted, &right);

    // The odometry has drifted.
    let drift = x(0.3);
    let report = insert(&mut localization, &submap(6.3, &drift));
    assert_eq!(report.decision, Decision::Submap(Ok(())));
    check("pull [m]", 0.02, (report.pull.unwrap() - 0.3).abs());
    assert_eq!(report.stamp, Some(8.3));
    assert_right(&report, &drift);
}

/// Neither the pose nor the next correction
#[test]
fn a_refused_click_costs_nothing() {
    let run = |with_click: bool| {
        let mut localization = localization();
        insert_click(&mut localization, &submap(0.0, &pose(NONE)), &pose(NONE));
        let second = submap(2.1, &x(0.1));
        let mut reports = if with_click {
            insert_click(&mut localization, &second, &x(FAR))
        } else {
            vec![insert(&mut localization, &second)]
        };
        reports.push(insert(&mut localization, &submap(4.2, &x(0.2))));
        reports
    };
    let (expected, mut reports) = (run(false), run(true));
    let refused = reports.remove(0);
    assert!(matches!(refused.decision, Decision::Click(Err(_))));
    assert_eq!(refused.state, LocalizationState::Tracking);
    assert_eq!(expected.len(), 2);
    for (a, b) in reports.iter().zip(&expected) {
        assert_eq!(b.decision, Decision::Submap(Ok(())));
        assert!(is_same(a, b), "{a:?}\n{b:?}");
    }
}

/// The robot moves 2.1 m per submap, and is lost after 5 m and two submaps.
#[test]
fn every_state() {
    let mut localization = localization();
    insert_click(&mut localization, &submap(0.0, &pose(NONE)), &pose(NONE));

    let without_points = |time: f64| SubMap {
        cloud: PointCloud::default(),
        ..submap(time, &pose(NONE))
    };
    // Two of three points are where the map has nothing.
    let changed = |time: f64| {
        let submap = submap(time, &pose(NONE));
        let points = submap.cloud.points.iter().enumerate();
        let points = points.map(|(i, p)| match i % 3 {
            0 => *p,
            _ => p + Vector3::new(0.0, 0.0, 6.0),
        });
        SubMap {
            cloud: PointCloud {
                points: Arc::new(points.collect()),
                ..submap.cloud
            },
            ..submap
        }
    };
    let report = insert(&mut localization, &without_points(2.1));
    let refused = |reason| Decision::Submap(Err(reason));
    assert_eq!(report.decision, refused(SubmapRefusal::NoCandidate));
    assert_eq!((report.overlap, report.target), (None, None));
    let LocalizationState::DeadReckoning { distance, time } = report.state else {
        panic!("{report}")
    };
    check("way since then [m]", 1e-9, (distance - 2.1).abs());
    check("time since then [s]", 1e-9, (time - 2.1).abs());

    let report = insert(&mut localization, &changed(4.2));
    println!("{report}");
    assert_eq!(report.decision, refused(SubmapRefusal::OverlapTooLow));
    assert!(matches!(
        report.state,
        LocalizationState::DeadReckoning { .. }
    ));

    // After 6.3 m
    let report = insert(&mut localization, &without_points(6.3));
    let LocalizationState::Lost { distance, time } = report.state else {
        panic!("{report}")
    };
    check("way since then [m]", 1e-9, (distance - 6.3).abs());
    check("time since then [s]", 1e-9, (time - 6.3).abs());

    // The state only reports. If the map fits again, all is well.
    let report = insert(&mut localization, &submap(8.4, &pose(NONE)));
    assert_eq!(report.decision, Decision::Submap(Ok(())));
    assert_eq!(report.state, LocalizationState::Tracking);
}

/// The odometry jumps by 3 m, more than a match may correct. The map fits, but this does not help any more.
#[test]
fn a_jump_of_the_odometry() {
    let mut localization = localization();
    insert_click(&mut localization, &submap(0.0, &pose(NONE)), &pose(NONE));
    let jump = x(3.0);
    let report = insert(&mut localization, &submap(2.1, &jump));
    println!("{report}");
    assert_eq!(
        report.decision,
        Decision::Submap(Err(SubmapRefusal::PullTooFar))
    );
    assert!(report.overlap.unwrap() > 0.6 && report.pull.unwrap() > 2.0);
    // The jump counts as a part of the way, but one submap is not enough.
    let LocalizationState::DeadReckoning { distance, .. } = report.state else {
        panic!("{report}")
    };
    check("way with the jump [m]", 0.01, (distance - 5.1).abs());
    let report = insert(&mut localization, &submap(4.2, &jump));
    assert!(matches!(report.state, LocalizationState::Lost { .. }));

    // A click helps.
    let reports = insert_click(&mut localization, &submap(6.3, &jump), &x(-3.0));
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].state, LocalizationState::Tracking);
    assert_right(&reports[0], &jump);
}

#[test]
fn without_a_click() {
    let mut localization = localization();
    // Much of the yard looks the same after half a turn, but not its corner. The robot stands there.
    let corner = |time: f64, end: f64| {
        let truth = level_pose(7.0, -5.0, 2.2);
        let t_odom_imu = t_map_odom().between(&truth);
        let frames = [time, end].map(|time| frame(time, t_odom_imu));
        SubMap {
            id: 0,
            t_world_origin: t_odom_imu,
            t_origin_endpoint_l: Pose3::identity(),
            t_origin_endpoint_r: Pose3::identity(),
            cloud: cloud(&truth, 0.08),
            frames: frames.to_vec(),
            odom_frames: frames.to_vec(),
        }
    };
    let unfinished = corner(0.0, 3.0);
    insert_scans(&mut localization, &unfinished);
    let stopped = localization.start(&unfinished, || false).unwrap();
    let failure = GlobalInitializationFailure::Stopped(StopReason::Cancelled);
    assert_eq!(stopped.decision, Decision::Start(Err(failure)));
    assert_eq!(stopped.state, LocalizationState::NotLocated);

    let found = localization.start(&unfinished, || true).unwrap();
    println!("{found}");
    assert_eq!(found.decision, Decision::Start(Ok(())));
    assert!(found.target.is_some() && found.overlap.unwrap() > 0.7);
    assert_right(&found, &pose(NONE));
    assert!(localization.start(&unfinished, || true).is_none());

    // The same submap again, now complete. It is not too old for a correction.
    localization.insert_odometry(9.0, unfinished.odom_frames[0].t_world_imu);
    let report = localization.insert_submap(&corner(0.0, 9.0));
    assert_eq!(report.decision, Decision::Submap(Ok(())));
    assert_right(&report, &pose(NONE));
    // But this one is.
    let report = localization.insert_submap(&corner(0.0, 9.0));
    assert_eq!(report.decision, Decision::Submap(Err(SubmapRefusal::Old)));
}

/// GLIM's files do not have the module `localization`.
#[test]
fn default_parameters() {
    let config = r#"{ "global_mapping": { "max_implicit_loop_distance": 100.0 } }"#;
    let params = LocalizationParams::from_config(&Config::parse(config).unwrap()).unwrap();
    assert_eq!(params.resolutions, [0.5, 1.0, 2.0]);
    let matching = MapMatchingParams {
        max_distance: 20.0,
        min_coarse_overlap: 0.1,
        distance_penalty: 0.02,
        max_tilt: 2f64.to_radians(),
        max_overlap_loss: 0.02,
        min_overlap: 0.6,
        max_correction: 5.0,
    };
    assert_eq!(params.matching, matching);
    let relocalization = RelocalizationParams {
        max_distance: 20.0,
        linear_window: 4.0,
        angular_window: 90f64.to_radians(),
        min_coarse_overlap: 0.6,
        rescore_margin: 0.1,
        max_targets: 6,
        max_starts: 3,
        max_tilt: 2f64.to_radians(),
        level_overlap_margin: 0.02,
        min_overlap: 0.8,
    };
    assert_eq!(params.relocalization, relocalization);
    let initialization = &params.initialization;
    assert_eq!(initialization.search.min_score, 0.6);
    assert_eq!(initialization.min_overlap, 0.65);
    assert_eq!(initialization.min_overlap_margin, 0.08);
    assert_eq!(initialization.max_floor_spread, 0.75);
    assert_eq!(params.max_unmatched_distance, 30.0);
}

#[test]
fn parameters() {
    let set = |name: &'static str, value: f64| {
        params(move |config| config.set("localization", name, value))
    };
    let default = params(|_| {}).unwrap();
    assert_eq!(default.resolutions, [0.5, 1.0, 2.0]);
    assert_eq!(default.matching.max_distance, 30.0);
    assert_eq!(default.relocalization.max_distance, 30.0);
    assert_eq!(default.matching.min_coarse_overlap, 0.2);
    assert_eq!(default.relocalization.min_coarse_overlap, 0.6);
    // The one of a click does not depend on the number of submaps, and is another one than that of the automatic start.
    for max_targets in [1, 6] {
        let strict = params(|config| {
            config.set("localization", "relocalization_max_targets", max_targets);
            config.set("localization", "min_relocalization_overlap", 0.9);
        });
        let strict = strict.unwrap();
        assert_eq!(strict.relocalization.min_overlap, 0.9);
        assert_eq!(strict.initialization, default.initialization);
    }

    // Zero switches the check of the tilt off.
    let max_tilt = set("reloc_max_tilt_deg", 0.0).unwrap().matching.max_tilt;
    assert!(max_tilt >= std::f64::consts::PI);

    assert!(matches!(
        default.initialization.search.budget,
        Budget::Auto { .. }
    ));
    let fixed = params(|config| {
        config.set("localization", "global_search_auto_budget", false);
        config.set("localization", "global_search_max_evaluations", 7000);
        config.set("localization", "global_search_timeout", 3.0);
    });
    let limits = Limits {
        evaluations: 7000,
        time: 3.0,
    };
    let budget = fixed.unwrap().initialization.search.budget;
    assert_eq!(budget, Budget::Fixed(limits));

    for (name, wrong) in [
        ("global_search_resolution", [0.009, -1.0]),
        ("global_search_yaw_step", [0.004, 3.2]),
        ("global_search_min_score", [0.0, 1.01]),
        ("global_search_timeout", [0.0, -1.0]),
        ("global_search_max_evaluations", [0.0, -1.0]),
        ("global_search_max_grid_cells", [8.0, -1.0]),
        ("global_search_budget_ratio", [0.0, -1.0]),
        ("global_search_evaluations_per_second", [0.0, -1.0]),
        ("global_search_timeout_margin", [-0.1, -1.0]),
        ("global_min_overlap", [0.0, 1.01]),
        ("global_score_margin", [0.0, 1.01]),
        ("global_min_height", [-0.1, 1.8]),
        ("global_max_height", [0.3, 0.2]),
        ("global_max_floor_spread", [0.0, -1.0]),
        ("submap_voxelmap_levels", [0.0, 0.0]),
    ] {
        for value in wrong {
            let result = if name == "submap_voxelmap_levels" {
                params(|config| config.set("localization", name, 0))
            } else {
                set(name, value)
            };
            assert!(result.is_err(), "{name} = {value}");
        }
    }
}
