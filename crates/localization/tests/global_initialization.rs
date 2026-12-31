//! Finding the pose without a guess in a made up place, where the right answer is known.

mod common;

use std::ops::ControlFlow;

use common::{check, cloud, distance_and_angle, filter, level_pose, pose, submap_of};
use glim_lie::Pose3;
use glim_localization::{
    Budget, GlobalInitialization, GlobalInitializationFailure as Failure,
    GlobalInitializationParams, GlobalSearchParams, Limits, MapSubmap, StopReason,
    initialize_globally,
};
use glim_mapping::{CpuCloudMatching, PointCloud};

fn params() -> GlobalInitializationParams {
    GlobalInitializationParams {
        max_floor_spread: 0.5,
        min_height: 0.3,
        max_height: 2.0,
        search: GlobalSearchParams {
            resolution: 0.3,
            yaw_step: 5.0f64.to_radians(),
            levels: 5,
            max_grid_cells: 100_000,
            max_points: 300,
            min_score: 0.6,
            max_candidates: 4,
            distinct_distance: 2.0,
            distinct_angle: 0.5,
            budget: Budget::Fixed(Limits {
                evaluations: usize::MAX,
                time: f64::INFINITY,
            }),
        },
        min_coarse_overlap: 0.5,
        min_overlap: 0.7,
        min_overlap_margin: 0.1,
    }
}

/// A tilt of 17°, with a turn
fn tilt() -> Pose3 {
    pose([0.25, -0.15, 0.6, 0.0, 0.0, 0.0])
}

type Map = Vec<MapSubmap<CpuCloudMatching>>;

/// Three submaps with tilted origins. The whole place is moved by `offset`, m.
fn map(offset: [f64; 3]) -> Map {
    let origins = [
        level_pose(-3.0, 1.0, 0.3),
        level_pose(4.0, -2.0, 0.9),
        level_pose(0.5, 4.0, -1.2),
    ];
    let [x, y, z] = offset;
    let origins = origins.iter().enumerate();
    let submap = |(i, origin): (usize, &Pose3)| {
        let origin = origin.compose(&tilt());
        let moved = pose([0.0, 0.0, 0.0, x, y, z]).compose(&origin);
        submap_of(&CpuCloudMatching, i, moved, moved, cloud(&origin, 0.0))
    };
    origins.map(submap).collect()
}

/// The true pose of the query, without its tilt. Much of the yard looks the same after half a turn, but not this part.
fn truth() -> Pose3 {
    level_pose(7.0, -5.0, 2.2)
}

/// With a query that is tilted by `tilt` around its origin
fn run(map: &Map, params: &GlobalInitializationParams, tilt: &Pose3) -> GlobalInitialization {
    run_with(
        map,
        params,
        tilt,
        |cloud, _| cloud,
        ControlFlow::Continue(()),
    )
}

fn run_with(
    map: &Map,
    params: &GlobalInitializationParams,
    tilt: &Pose3,
    change: impl Fn(PointCloud, &Pose3) -> PointCloud,
    progress: ControlFlow<()>,
) -> GlobalInitialization {
    let truth = truth().compose(tilt);
    // The odometry is somewhere else, turned, but level.
    let t_odom_query = pose([0.0, 0.0, 2.0, 30.0, -20.0, 5.0]).compose(&truth);
    let query = change(cloud(&truth, 0.08), &truth);
    initialize_globally(
        &CpuCloudMatching,
        map,
        params,
        &query,
        &t_odom_query,
        |_| progress,
    )
}

#[test]
fn finds_the_pose() {
    let map = map([0.0; 3]);
    let level = run(&map, &params(), &Pose3::identity());
    let tilted = run(&map, &params(), &tilt());
    for (result, tilt) in [(&level, Pose3::identity()), (&tilted, tilt())] {
        let pose = result.t_world_query.unwrap();
        let (distance, angle) = distance_and_angle(&pose, &truth().compose(&tilt));
        check("distance to the truth [m]", 0.02, distance);
        check("angle to the truth [rad]", 0.003, angle);
        assert!(result.overlap > 0.7 && result.overlap - result.runner_up >= 0.1);
        assert!(!result.checks.is_empty());
    }
    let pose = tilted.t_world_query.unwrap().compose(&tilt().inverse());
    let (distance, angle) = distance_and_angle(&pose, &level.t_world_query.unwrap());
    check("level and tilted query [m, rad]", 1e-6, distance.max(angle));
}

#[test]
fn two_equal_places() {
    let mut map = map([0.0; 3]);
    map.extend(self::map([40.0, 0.0, 0.0]));
    let result = run(&map, &params(), &tilt());
    assert_eq!(result.t_world_query, Err(Failure::Ambiguous));
    assert!(result.overlap > 0.7 && result.overlap - result.runner_up < 0.1);
}

#[test]
fn maps_that_are_not_level() {
    let refuse = |map: &Map| {
        let result = run(map, &params(), &tilt());
        assert!(result.search.is_none() && result.checks.is_empty() && result.overlap == 0.0);
        result.t_world_query.unwrap_err()
    };
    // A second storey
    let mut storeys = map([0.0; 3]);
    storeys.extend(map([0.0, 0.0, 4.0]));
    let Failure::SeveralFloors { spread } = refuse(&storeys) else {
        panic!("accepted two storeys");
    };
    assert!((spread - 4.0).abs() < 0.051, "{spread}");

    // The mapping has tilted one submap against its odometry. A tilted origin alone is no problem, see above.
    let origin = map([0.0; 3])[1].t_world_origin;
    for (angle, refused) in [(0.19, false), (0.21, true)] {
        let mut map = map([0.0; 3]);
        let mut wrong = pose([angle, 0.0, 0.0, 0.0, 0.0, 0.0]).compose(&origin);
        wrong.translation = origin.translation;
        map[1] = submap_of(&CpuCloudMatching, 1, wrong, origin, cloud(&origin, 0.0));
        if refused {
            let Failure::TiltedMap { submap: 1, tilt } = refuse(&map) else {
                panic!("accepted a tilted submap");
            };
            assert!((tilt - angle).abs() < 1e-9, "{tilt}");
        } else {
            assert!(run(&map, &params(), &tilt()).search.is_some());
        }
    }

    let mut unknown = map([0.0; 3]);
    let walls = filter(&cloud(&origin, 0.0), &origin, |p| p.z > 0.0);
    unknown[1] = submap_of(&CpuCloudMatching, 1, origin, origin, walls);
    assert_eq!(refuse(&unknown), Failure::NoMapFloor { submap: 1 });
}

#[test]
fn queries_that_say_too_little() {
    let map = map([0.0; 3]);
    let run = |keep: fn(f64) -> bool| {
        let change = |cloud: PointCloud, pose: &Pose3| filter(&cloud, pose, |p| keep(p.z));
        run_with(&map, &params(), &tilt(), change, ControlFlow::Continue(()))
    };
    let walls = run(|z| z > 0.0);
    assert_eq!(walls.t_world_query, Err(Failure::NoQueryFloor));
    let floor = run(|z| z < -1.5);
    assert_eq!(floor.t_world_query, Err(Failure::TooFewPoints));
    assert!(floor.search.is_none());
}

#[test]
fn no_grid() {
    let map = map([0.0; 3]);
    let mut high = params();
    (high.min_height, high.max_height) = (50.0, 60.0);
    let mut small = params();
    small.search.max_grid_cells = 100;
    for params in [high, small] {
        let result = run(&map, &params, &tilt());
        assert_eq!(result.t_world_query, Err(Failure::BadGrid));
    }
}

#[test]
fn stopped_searches() {
    let map = map([0.0; 3]);
    let mut short = params();
    short.search.budget = Budget::Fixed(Limits {
        evaluations: 10,
        time: f64::INFINITY,
    });
    let result = run(&map, &short, &tilt());
    let reason = Failure::Stopped(StopReason::Evaluations);
    assert_eq!(result.t_world_query, Err(reason));
    assert!(result.search.is_some() && result.checks.is_empty());

    let cancelled = run_with(
        &map,
        &params(),
        &tilt(),
        |cloud, _| cloud,
        ControlFlow::Break(()),
    );
    let reason = Failure::Stopped(StopReason::Cancelled);
    assert_eq!(cancelled.t_world_query, Err(reason));
}

#[test]
fn weak_matches() {
    let map = map([0.0; 3]);
    let change = |change: fn(&mut GlobalInitializationParams)| {
        let mut params = params();
        change(&mut params);
        run(&map, &params, &tilt())
    };
    // Nothing found from above
    let result = change(|p| p.search.min_score = 1.01);
    assert_eq!(result.t_world_query, Err(Failure::NoCandidate));
    assert!(result.checks.is_empty());
    // Found from above, but it does not fit in 3D
    let result = change(|p| p.min_coarse_overlap = 1.01);
    assert_eq!(result.t_world_query, Err(Failure::NoCandidate));
    assert!(result.checks.iter().all(|c| c.registration.is_none()) && !result.checks.is_empty());
    // It has moved away from the candidate
    let result = change(|p| p.search.distinct_distance = 1e-6);
    assert_eq!(result.t_world_query, Err(Failure::NoCandidate));
    assert!(result.checks.iter().any(|c| c.registration.is_some()));
    // Not good enough
    let result = change(|p| p.min_overlap = 1.01);
    assert_eq!(result.t_world_query, Err(Failure::LowOverlap));
    assert!(result.overlap > 0.7);
}
