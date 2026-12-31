//! Finding the pose near a guess in a made up place, where the right answer is known.

mod common;

use common::{
    SENSOR_HEIGHT, check, cloud, distance_and_angle, level_pose, map_submap, pose, stairs_cloud,
    submap_of, way_up_the_stairs,
};
use glim_lie::Pose3;
use glim_localization::{
    Click, MapSubmap, Relocalization, RelocalizationFailure, RelocalizationParams, relocalize,
};
use glim_mapping::CpuCloudMatching;
use nalgebra::Vector3;

/// Smaller than usual, to save time.
fn params() -> RelocalizationParams {
    RelocalizationParams {
        max_distance: 30.0,
        linear_window: 2.0,
        angular_window: 60.0f64.to_radians(),
        min_coarse_overlap: 0.6,
        rescore_margin: 0.1,
        max_targets: 2,
        max_starts: 2,
        max_tilt: 2.0f64.to_radians(),
        level_overlap_margin: 0.02,
        min_overlap: 0.8,
    }
}

/// A tilt of 17°, with a turn
fn tilt() -> Pose3 {
    pose([0.25, -0.15, 0.6, 0.0, 0.0, 0.0])
}

type Map = Vec<MapSubmap<CpuCloudMatching>>;

/// Three submaps with tilted origins. The whole place is `height` above the ground, m.
fn storey(height: f64) -> Map {
    let origins = [
        level_pose(-3.0, 1.0, 0.3),
        level_pose(4.0, -2.0, 0.9),
        level_pose(0.5, 4.0, -1.2),
    ];
    let origins = origins.iter().enumerate();
    let submap = |(i, origin): (usize, &Pose3)| {
        let origin = origin.compose(&tilt());
        let above = pose([0.0, 0.0, 0.0, 0.0, 0.0, height]).compose(&origin);
        let cloud = cloud(&origin, 0.0);
        submap_of(&CpuCloudMatching, i, above, above, cloud)
    };
    origins.map(submap).collect()
}

/// The pose of the odometry in the map: somewhere else, turned, but level.
fn t_world_odom() -> Pose3 {
    pose([0.0, 0.0, 2.0, 30.0, -20.0, 5.0])
}

/// The true pose of the query without its tilt.
fn truth() -> Pose3 {
    level_pose(-1.0, 0.0, 0.5)
}

/// 0.7 m and 13° away from the truth
fn guess() -> Pose3 {
    level_pose(-0.6, 0.6, 0.73)
}

/// The query is tilted by `tilt` around its origin.
fn run(
    map: &Map,
    params: &RelocalizationParams,
    tilt: &Pose3,
    floor: Option<f64>,
) -> Relocalization {
    let truth = truth().compose(tilt);
    let t_odom_query = t_world_odom().between(&truth);
    let query = cloud(&truth, 0.08);
    let click = Click {
        t_map_imu: guess().compose(tilt),
        t_odom_imu: t_odom_query,
        floor_height: floor,
    };
    relocalize(
        &CpuCloudMatching,
        map,
        params,
        &query,
        &t_odom_query,
        &click,
    )
}

/// The submaps that were searched, if there was only one height.
fn searched(result: &Relocalization) -> Vec<usize> {
    let [searches] = &result.searches[..] else {
        panic!("{} heights", result.searches.len())
    };
    searches.iter().map(|search| search.submap).collect()
}

fn assert_at(result: &Relocalization, expected: &Pose3) {
    let pose = result.t_world_query.as_ref().unwrap();
    let (distance, angle) = distance_and_angle(pose, expected);
    check("distance to the truth [m]", 0.02, distance);
    check("angle to the truth [rad]", 0.003, angle);
}

#[test]
fn finds_the_pose() {
    let result = run(&storey(0.0), &params(), &tilt(), None);
    assert_at(&result, &truth().compose(&tilt()));
    assert_eq!(searched(&result), [0, 1, 2]);
    let [at_height] = &result.results[..] else {
        panic!("{:?}", result.results)
    };
    assert!(result.overlap > 0.9 && at_height.leveling.is_none());
    assert_eq!((at_height.targets.len(), at_height.starts.len()), (2, 2));

    // The grid is symmetric around the guess, which is one of the cells, and as high as the mapping was.
    let cells = &result.searches[0][0].cells;
    assert_eq!(cells.len(), 5 * 5 * 7);
    let [first, middle, last] = [0, cells.len() / 2, cells.len() - 1].map(|i| cells[i]);
    let guess = guess();
    for (cell, offset, degrees) in [
        (first, -1.0, -30.0f64),
        (middle, 0.0, 0.0),
        (last, 1.0, 30.0),
    ] {
        let position = cell.position - guess.translation;
        assert!(
            (position.xy().add_scalar(-offset)).amax() < 1e-9,
            "{cell:?}"
        );
        // The guess turns the query by 0.23, and the odometry is turned by 2 against the map.
        let yaw = cell.yaw - 2.23;
        assert!((yaw - degrees.to_radians()).abs() < 1e-9, "{cell:?}");
        assert!(position.z.abs() < 1e-9, "{cell:?}");
    }
    // Only the cells close to the best one were compared again.
    let best = cells.iter().map(|cell| cell.overlap).fold(0.0, f64::max);
    for cell in cells {
        assert_eq!(cell.score.is_some(), cell.overlap >= (best - 0.1).max(0.6));
    }
}

/// The same points, written in the frame of a tilted origin, end up at the same place.
#[test]
fn does_not_depend_on_the_rotation_of_the_query() {
    let map = storey(0.0);
    let level = run(&map, &params(), &Pose3::identity(), None);
    let tilted = run(&map, &params(), &tilt(), None);
    assert_eq!(level.results[0].targets, tilted.results[0].targets);
    for (a, b) in level.searches[0].iter().zip(&tilted.searches[0]) {
        assert_eq!(a.best, b.best);
        for (a, b) in a.cells.iter().zip(&b.cells) {
            assert!((a.overlap - b.overlap).abs() < 1e-3, "{a:?} {b:?}");
        }
    }
    let pose = tilted.t_world_query.unwrap().compose(&tilt().inverse());
    let (distance, angle) = distance_and_angle(&pose, &level.t_world_query.unwrap());
    check("level and tilted query [m, rad]", 1e-6, distance.max(angle));
}

#[test]
fn failures() {
    let map = storey(0.0);
    let failure = |params: &RelocalizationParams| {
        let result = run(&map, params, &tilt(), None);
        (result.t_world_query.unwrap_err(), result)
    };
    let near = RelocalizationParams {
        max_distance: 1.0,
        ..params()
    };
    let (reason, result) = failure(&near);
    assert_eq!(reason, RelocalizationFailure::NoSubmapNearby);
    assert!(result.searches.is_empty() && result.overlap == 0.0);

    let strict = RelocalizationParams {
        min_coarse_overlap: 1.01,
        ..params()
    };
    let (reason, result) = failure(&strict);
    assert_eq!(reason, RelocalizationFailure::NoCandidate);
    assert!(searched(&result).len() == 3 && result.results.is_empty() && result.overlap == 0.0);

    let strict = RelocalizationParams {
        min_overlap: 1.01,
        ..params()
    };
    let (reason, result) = failure(&strict);
    assert_eq!(reason, RelocalizationFailure::LowOverlap);
    assert!(result.overlap > 0.9);
}

/// The same place twice, one 4 m above the other. The query cannot tell them apart, the height of the floor does.
#[test]
fn floor_of_a_building() {
    let mut map = storey(0.0);
    map.extend(storey(4.0));
    let above = pose([0.0, 0.0, 0.0, 0.0, 0.0, 4.0]).compose(&truth());
    // The height may be wrong by about 1 m.
    for (floor, expected) in [(0.0, truth()), (4.0, above), (0.9, truth()), (3.1, above)] {
        let result = run(&map, &params(), &tilt(), Some(floor));
        assert_at(&result, &expected.compose(&tilt()));
        assert_eq!(result.searches.len(), 1);
    }
    let failure = |floor| {
        let result = run(&map, &params(), &tilt(), floor);
        result.t_world_query.unwrap_err()
    };
    assert_eq!(failure(Some(2.2)), RelocalizationFailure::NoSubmapNearby);
    assert_eq!(failure(None), RelocalizationFailure::AmbiguousHeight);
}

/// If the mapping was only on the given floor, the height changes nothing.
#[test]
fn floor_only_chooses_the_height() {
    let map = storey(0.0);
    let without = run(&map, &params(), &tilt(), None);
    let with = run(&map, &params(), &tilt(), Some(0.0));
    assert_eq!(without.t_world_query, with.t_world_query);
    assert_eq!(without.overlap, with.overlap);
}

/// One submap has the whole staircase, and its floor is that of the landing in the middle. The robot has moved since the
/// query began, so it is lower or higher than the origin of the query.
#[test]
fn stairs() {
    let at = |x: f64, y: f64, floor: f64| {
        let position = Vector3::new(x, y, floor + SENSOR_HEIGHT);
        Pose3::new(tilt().rotation, position)
    };
    let origin = at(7.0, 2.0, 3.0);
    let points = stairs_cloud(&origin, 0.0, 11.0);
    let mut submap = submap_of(&CpuCloudMatching, 0, origin, origin, points);
    submap.trajectory = way_up_the_stairs();
    let map = vec![submap];
    // The robot at the click, its floor, and the origin of the query
    for (robot, floor, origin) in [
        (at(1.2, 0.9, 0.0), 0.0, at(4.0, 1.0, 1.5)),
        (at(6.8, 1.6, 3.0), 3.0, at(4.0, 3.0, 4.5)),
        (at(1.2, 3.0, 6.0), 6.0, at(1.2, 3.0, 6.0)),
    ] {
        let query = stairs_cloud(&origin, 0.08, 4.0);
        let t_odom_query = t_world_odom().between(&origin);
        for floor_height in [None, Some(floor)] {
            // Like a click in RViz: level, and with the height 0
            let mut t_map_imu = level_pose(robot.translation.x + 0.4, robot.translation.y, 0.8);
            t_map_imu.translation.z = 0.0;
            let click = Click {
                t_map_imu,
                t_odom_imu: t_world_odom().between(&robot),
                floor_height,
            };
            let result = relocalize(
                &CpuCloudMatching,
                &map,
                &params(),
                &query,
                &t_odom_query,
                &click,
            );
            assert_at(&result, &origin);
        }
    }
}

/// The odometry is tilted by 1.7° against the map, so there is a contradiction between the points and the vertical.
#[test]
fn prefers_a_level_result() {
    let map: Map = vec![map_submap(&CpuCloudMatching, 0, level_pose(-3.0, 1.0, 0.3))];
    let truth = truth();
    let query = cloud(&truth, 0.08);
    let wrong = pose([0.025, 0.015, 0.0, 0.0, 0.0, 0.0]);
    let t_odom_query = wrong.compose(&truth);
    let run = |max_tilt: f64, level_overlap_margin: f64| {
        let params = RelocalizationParams {
            max_tilt,
            level_overlap_margin,
            min_overlap: 0.5,
            ..params()
        };
        let click = Click {
            t_map_imu: guess(),
            t_odom_imu: t_odom_query,
            floor_height: None,
        };
        relocalize(
            &CpuCloudMatching,
            &map,
            &params,
            &query,
            &t_odom_query,
            &click,
        )
    };
    let tilt = |result: &Relocalization| {
        let r = result.t_world_query.as_ref().unwrap().rotation * t_odom_query.rotation.transpose();
        r.m33.acos()
    };

    // Within the limit: the points decide.
    let free = run(0.035, 0.0);
    assert!(free.results[0].leveling.is_none());
    check(
        "tilt that the points say [rad]",
        1e-3,
        (tilt(&free) - 0.0292).abs(),
    );

    // The level result may lose this much overlap: the odometry decides.
    let level = run(0.01, 0.5);
    let leveling = level.results[0].leveling.as_ref().unwrap();
    // Aligned freely again, it tilts again.
    assert!(leveling.used && !leveling.free_is_level);
    check("tilt of the level result [rad]", 5e-3, tilt(&level));
    assert!(level.overlap < free.overlap);

    // It may not lose any: the points decide again.
    let kept = run(0.01, 0.0);
    assert!(!kept.results[0].leveling.as_ref().unwrap().used);
    assert_eq!(kept.t_world_query, free.t_world_query);
    assert_eq!(kept.overlap, free.overlap);
}
