//! The height of the floor, also for tilted sensors.

mod common;

use common::{SENSOR_HEIGHT, cloud, disc, level_pose, map_submap, pose, submap_of};
use glim_lie::Pose3;
use glim_localization::{Up, floor_height};
use glim_mapping::CpuCloudMatching;
use nalgebra::Vector3;

/// Writes level points in the frame of a tilted origin.
fn floor_with_tilt(level: &[Vector3<f64>], t_world_origin: &Pose3) -> Option<f64> {
    let r = t_world_origin.rotation.transpose();
    let points: Vec<_> = level.iter().map(|p| r * p).collect();
    floor_height(&points, t_world_origin)
}

fn assert_floor(level: &[Vector3<f64>], expected: Option<f64>) {
    // Upright, a tilt of 17° with a turn, and upside down
    for t_world_origin in [
        Pose3::identity(),
        pose([0.25, -0.15, 1.3, 5.0, -3.0, 40.0]),
        pose([3.0, 0.4, 0.0, 0.0, 0.0, -7.0]),
    ] {
        let floor = floor_with_tilt(level, &t_world_origin);
        let same = match (floor, expected) {
            (Some(a), Some(b)) => (a - b).abs() < 1e-12,
            (None, None) => true,
            _ => false,
        };
        assert!(
            same,
            "{floor:?} instead of {expected:?}, {t_world_origin:?}"
        );
    }
}

#[test]
fn middle_of_the_fullest_bin() {
    assert_floor(&disc(500, 3.9, -1.23), Some(-1.225));
    // The floor and a table
    let mut points = disc(300, 3.9, -1.23);
    points.extend(disc(200, 0.5, -0.41));
    assert_floor(&points, Some(-1.225));
}

#[test]
fn lowest_of_equal_bins() {
    let mut points = disc(150, 3.9, -0.52);
    points.extend(disc(150, 3.9, -1.52));
    assert_floor(&points, Some(-1.525));
}

#[test]
fn too_few_points() {
    assert_floor(&[], None);
    assert_floor(&disc(99, 3.9, -1.23), None);
    assert_floor(&disc(100, 3.9, -1.23), Some(-1.225));
    // Too low, too high
    assert_floor(&disc(500, 3.9, -3.01), None);
    assert_floor(&disc(500, 3.9, -0.04), None);
    // Too far away
    let far: Vec<_> = disc(500, 1.0, -1.23)
        .iter()
        .map(|p| p + Vector3::x() * 5.1)
        .collect();
    assert_floor(&far, None);
}

#[test]
fn limits_and_bad_points() {
    let check = |p: Vector3<f64>, expected: Option<f64>| {
        let floor = floor_height(&[p; 100], &Pose3::identity());
        assert_eq!(floor.is_some(), expected.is_some(), "{p}");
        assert!((floor.unwrap_or(0.0) - expected.unwrap_or(0.0)).abs() < 1e-12);
    };
    check(Vector3::new(4.0, 0.0, -1.0), Some(-0.975));
    check(Vector3::new(0.0, 0.0, -3.0), Some(-2.975));
    check(Vector3::new(0.0, 0.0, -0.05), None);
    // The next number below the limit. It must not end up in a bin behind the last one.
    check(Vector3::new(0.0, 0.0, (-0.05f64).next_down()), Some(-0.075));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        check(Vector3::new(0.0, 0.0, bad), None);
        check(Vector3::new(0.0, bad, -1.0), None);
    }
}

/// The same place seen by a level and by a tilted sensor.
#[test]
fn floor_of_a_submap() {
    let level = level_pose(-1.0, 1.0, 0.4);
    let tilted = level.compose(&pose([0.3, -0.2, 0.0, 0.0, 0.0, 0.0]));
    for t_world_origin in [level, tilted] {
        let submap = map_submap(&CpuCloudMatching, 0, t_world_origin);
        let floor = submap.floor_height.unwrap();
        assert!((floor + SENSOR_HEIGHT).abs() <= 0.025, "{floor}");
        let points: Vec<_> = submap.points_and_heights().collect();
        let lowest = points.iter().map(|(_, h)| *h).fold(f64::MAX, f64::min);
        assert!((lowest + SENSOR_HEIGHT).abs() < 1e-5, "{lowest}");
        let same = |(p, h): &(Vector3<f64>, f64)| (p.z - t_world_origin.translation.z - h).abs();
        assert!(points.iter().map(same).fold(0.0, f64::max) < 1e-12);

        // If the mapping has tilted the submap, the odometry still knows the height above the floor.
        let wrong = pose([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]).compose(&t_world_origin);
        let cloud = cloud(&t_world_origin, 0.0);
        let submap = submap_of(&CpuCloudMatching, 0, wrong, t_world_origin, cloud);
        assert_eq!(submap.floor_height, Some(floor));
        assert!((submap.tilt - 0.1).abs() < 1e-9);
        assert!(
            points
                .iter()
                .map(|(_, h)| *h)
                .eq(submap.points_and_heights().map(|(_, h)| h))
        );
    }
    // Without the rotation, the floor would be wrong.
    let points = cloud(&tilted, 0.0).points;
    let wrong = floor_height(&points, &Pose3::identity()).unwrap();
    assert!((wrong + SENSOR_HEIGHT).abs() > 0.1, "{wrong}");
}

#[test]
fn up_depends_on_roll_and_pitch_only() {
    let up = Up::in_frame(&level_pose(3.0, 4.0, 2.0));
    assert!((up.direction() - Vector3::z()).norm() < 1e-15);
    let tilted = pose([0.3, -0.2, 0.9, 1.0, 2.0, 3.0]);
    let up = Up::in_frame(&tilted);
    assert!((tilted.rotation * up.direction() - Vector3::z()).norm() < 1e-15);
    let turned = level_pose(0.0, 0.0, 1.0).compose(&tilted);
    assert!((Up::in_frame(&turned).direction() - up.direction()).norm() < 1e-15);
}
