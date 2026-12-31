//! The choice of the submap and the decisions about a match, in a made up place.

mod common;

use std::f64::consts::FRAC_PI_2;
use std::sync::Arc;

use common::{check, cloud, distance_and_angle, level_pose, map_submap, pose};
use glim_lie::Pose3;
use glim_localization::{
    MapDecision, MapMatch, MapMatchingParams, MapRegistration, MapSubmap, match_to_map,
};
use glim_mapping::CpuCloudMatching;
use nalgebra::Vector3;

const PARAMS: MapMatchingParams = MapMatchingParams {
    max_distance: 100.0,
    min_coarse_overlap: 0.2,
    distance_penalty: 0.02,
    max_tilt: 0.035,
    max_overlap_loss: 0.02,
    min_overlap: 0.6,
    max_correction: 2.0,
};

/// With a rotation of all origins.
fn map(rotation: &Pose3) -> Vec<MapSubmap<CpuCloudMatching>> {
    let origins = [
        level_pose(-3.0, 1.0, 0.3),
        level_pose(4.0, -2.0, 0.9),
        level_pose(0.5, 4.0, -1.2),
    ];
    let origins = origins.iter().enumerate();
    origins
        .map(|(i, origin)| map_submap(&CpuCloudMatching, i, origin.compose(rotation)))
        .collect()
}

fn truth() -> Pose3 {
    level_pose(-1.0, 0.0, 0.5)
}

/// Matches a cloud from [`truth`] whose predicted pose is off by `error`, in the axes of the cloud. The odometry has the
/// right roll and pitch.
fn match_with_error(error: [f64; 6], params: &MapMatchingParams) -> MapMatch {
    match_in_frame(&Pose3::identity(), &Pose3::identity(), error, params)
}

/// The same with other rotations of the origins of the map and the cloud. The pose in the result does not have it.
fn match_in_frame(
    map_rotation: &Pose3,
    rotation: &Pose3,
    error: [f64; 6],
    params: &MapMatchingParams,
) -> MapMatch {
    let source = Arc::new(cloud(&truth().compose(rotation), 0.08));
    let t_map = truth().compose(&pose(error)).compose(rotation);
    let t_odom = pose([0.0, 0.0, 2.2, 7.0, 3.0, 0.5])
        .compose(&truth())
        .compose(rotation);
    let map = map(map_rotation);
    let mut result = match_to_map(&CpuCloudMatching, &map, &source, &t_map, &t_odom, params);
    if let MapDecision::Accepted(r) | MapDecision::OverlapTooLow(r) | MapDecision::PullTooFar(r) =
        &mut result.decision
    {
        r.t_map_cloud = r.t_map_cloud.compose(&rotation.inverse());
    }
    result
}

fn accepted(result: &MapMatch) -> &MapRegistration {
    match &result.decision {
        MapDecision::Accepted(registered) => registered,
        other => panic!("{other:?}"),
    }
}

const OFF: [f64; 6] = [0.0, 0.0, 0.1, 0.3, -0.25, 0.1];

#[test]
fn accepts_the_right_pose() {
    let result = match_with_error(OFF, &PARAMS);
    let registered = accepted(&result);
    let (distance, angle) = distance_and_angle(&registered.t_map_cloud, &truth());
    check("distance to the truth [m]", 0.02, distance);
    check("angle to the truth [rad]", 0.003, angle);
    let predicted = truth().compose(&pose(OFF));
    let pull = truth().translation - predicted.translation;
    check("pull [m]", 0.02, (registered.pull - pull).norm());
    assert_eq!(result.accepted_pose(), Some(&registered.t_map_cloud));
    assert_eq!(result.candidates.len(), 3);
    assert_eq!(registered.tilt_guard, None);
}

/// More overlap counts, but a submap that is farther away needs a lead. The second one was made 5.5 m above the cloud, so it
/// sees much of the same.
#[test]
fn chooses_the_target() {
    let above = Pose3::new(truth().rotation, truth().translation + 5.5 * Vector3::z());
    let map = [level_pose(4.0, -2.0, 0.9), above];
    let map = map.map(|origin| map_submap(&CpuCloudMatching, 0, origin));
    let source = Arc::new(cloud(&truth(), 0.08));
    let choice = |distance_penalty| {
        let params = MapMatchingParams {
            distance_penalty,
            ..PARAMS
        };
        match_to_map(
            &CpuCloudMatching,
            &map,
            &source,
            &truth(),
            &truth(),
            &params,
        )
    };
    let result = choice(0.0);
    let [a, b] = result.candidates[..] else {
        panic!("{result:?}")
    };
    println!("{a:?} {b:?}");
    assert_eq!([a.target, b.target], [0, 1]);
    check("distance [m]", 1e-12, (a.distance - 29f64.sqrt()).abs());
    check("distance [m]", 1e-12, (b.distance - 5.5).abs());
    // The penalty at which both are equally good
    let equal = (b.coarse_overlap - a.coarse_overlap) / (b.distance - a.distance);
    assert!(equal > 0.0);
    assert_eq!(accepted(&result).target, 1);
    assert_eq!(accepted(&choice(0.9 * equal)).target, 1);
    assert_eq!(accepted(&choice(1.1 * equal)).target, 0);
}

#[test]
fn no_candidate() {
    let is_empty = |result: &MapMatch| {
        assert!(matches!(result.decision, MapDecision::NoCandidate));
        assert_eq!(result.accepted_pose(), None);
        result.candidates.is_empty()
    };
    // Out of the radius
    let params = MapMatchingParams {
        max_distance: 1.0,
        ..PARAMS
    };
    assert!(is_empty(&match_with_error(OFF, &params)));
    // Within the radius, but nothing overlaps.
    let far = [0.0, 0.0, 0.0, 60.0, 0.0, 0.0];
    assert!(!is_empty(&match_with_error(far, &PARAMS)));
    let params = MapMatchingParams {
        min_coarse_overlap: 1.1,
        ..PARAMS
    };
    assert!(!is_empty(&match_with_error(OFF, &params)));
}

/// Even a perfect registration is rejected if it is too far from the prediction, and the result says so.
#[test]
fn rejections() {
    let params = MapMatchingParams {
        max_correction: 0.3,
        ..PARAMS
    };
    let result = match_with_error(OFF, &params);
    let MapDecision::PullTooFar(registered) = &result.decision else {
        panic!("{result:?}")
    };
    assert!(registered.overlap > 0.8 && registered.pull.norm() > 0.3);
    assert_eq!(result.accepted_pose(), None);

    let result = match_with_error(
        OFF,
        &MapMatchingParams {
            min_overlap: 0.99,
            ..params
        },
    );
    assert!(matches!(result.decision, MapDecision::OverlapTooLow(_)));
    assert_eq!(result.accepted_pose(), None);
}

/// The prediction is tilted by 4°. The points say so, and the guard compares both.
#[test]
fn tilt_guard() {
    let error = [0.07, 0.0, 0.0, 0.0, 0.0, 0.0];
    let result = match_with_error(error, &PARAMS);
    let free = accepted(&result);
    let guard = free.tilt_guard.unwrap();
    println!("{guard:?}");
    assert!(!guard.is_held);
    check(
        "tilt of the free one [rad]",
        3e-3,
        (guard.free_tilt - 0.07).abs(),
    );
    assert!(guard.held_tilt < 0.01 && guard.held_overlap < guard.free_overlap - 0.02);
    let (_, angle) = distance_and_angle(&free.t_map_cloud, &truth());
    check("angle to the truth [rad]", 0.003, angle);

    let tolerant = MapMatchingParams {
        max_overlap_loss: 0.5,
        min_overlap: 0.5,
        ..PARAMS
    };
    let result = match_with_error(error, &tolerant);
    let held = accepted(&result);
    let guard = held.tilt_guard.unwrap();
    assert!(guard.is_held);
    assert_eq!(held.overlap, guard.held_overlap);
    let (_, angle) = distance_and_angle(&held.t_map_cloud, &truth());
    assert!(angle > 0.06, "{angle}");
}

/// The same place in the world, no matter in which frames the clouds are written.
#[test]
fn does_not_depend_on_the_rotation_of_the_origins() {
    let upright = Pose3::identity();
    let tilt = pose([0.25, -0.15, 0.6, 0.0, 0.0, 0.0]);
    // Its voxels have the same edges as those of the upright submap.
    let quarter = pose([FRAC_PI_2, 0.0, 0.0, 0.0, 0.0, 0.0]);
    // The second one only turns by 0.2 rad. This moves the z axis of a tilted cloud by 0.06 rad, but does not tilt it.
    for error in [
        OFF,
        [0.0, 0.0, 0.2, 0.1, 0.0, 0.0],
        [0.07, 0.0, 0.0, 0.1, 0.0, 0.0],
    ] {
        let expected = match_with_error(error, &PARAMS);
        let expected = accepted(&expected);
        assert_eq!(expected.tilt_guard.is_some(), error[0] != 0.0);
        for (name, map_rotation, rotation, tolerance) in [
            ("tilted cloud", &upright, &tilt, 1e-10),
            ("quarter turn of the map", &quarter, &upright, 1e-10),
            // Other voxels, so a slightly different cost
            ("all tilted", &tilt, &tilt, 5e-3),
        ] {
            let result = match_in_frame(map_rotation, rotation, error, &PARAMS);
            let result = accepted(&result);
            assert_eq!(result.target, expected.target, "{name}");
            assert_eq!(result.tilt_guard.is_some(), expected.tilt_guard.is_some());
            let (distance, angle) = distance_and_angle(&result.t_map_cloud, &expected.t_map_cloud);
            check(&format!("{name} [m, rad]"), tolerance, distance.max(angle));
        }
    }
}
