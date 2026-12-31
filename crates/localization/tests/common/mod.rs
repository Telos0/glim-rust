//! A made up place: a yard of 24 m x 18 m with walls, two sheds and a ramp. Clouds of it, seen from different poses.

// Not every test file uses everything.
#![allow(dead_code)]

use std::sync::Arc;

use glim_lie::Pose3;
use glim_localization::MapSubmap;
use glim_mapping::{CloudMatching, PointCloud, SavedSubMap, SubMap};
use nalgebra::{Matrix3, Vector2, Vector3, Vector6};

/// Height of the sensor over the floor, m.
pub const SENSOR_HEIGHT: f64 = 1.62;
pub const RESOLUTIONS: [f64; 3] = [0.5, 1.0, 2.0];

/// `[rotation vector, position]`
pub fn pose(elements: [f64; 6]) -> Pose3 {
    Pose3::exp(&Vector6::from(elements))
}

/// At a position in the yard, level, with a given yaw.
pub fn level_pose(x: f64, y: f64, yaw: f64) -> Pose3 {
    let rotation = pose([0.0, 0.0, yaw, 0.0, 0.0, 0.0]).rotation;
    Pose3::new(rotation, Vector3::new(x, y, SENSOR_HEIGHT))
}

/// Points and their normals
type Surfaces = Vec<(Vector3<f64>, Vector3<f64>)>;

/// A parallelogram with the sides `u` and `v`. `shift` moves the points within it, m.
fn rectangle(shift: f64, corner: [f64; 3], u: [f64; 3], v: [f64; 3]) -> Surfaces {
    const STEP: f64 = 0.17;
    let [corner, u, v] = [corner, u, v].map(Vector3::from);
    let normal = u.cross(&v).normalize();
    let steps = |side: &Vector3<f64>| (side.norm() / STEP) as usize;
    let along = |side: &Vector3<f64>, i: usize| side.normalize() * (i as f64 * STEP + shift);
    let rows = (0..steps(&u)).map(|i| corner + along(&u, i));
    rows.flat_map(|row| (0..steps(&v)).map(move |j| (row + along(&v, j), normal)))
        .collect()
}

/// The yard. The floor is at `z = 0`.
fn yard(shift: f64) -> Surfaces {
    let mut points = Vec::new();
    let mut rectangle = |corner, u, v| points.extend(rectangle(shift, corner, u, v));
    rectangle([-12.0, -9.0, 0.0], [24.0, 0.0, 0.0], [0.0, 18.0, 0.0]);
    for (corner, length, width, height) in [
        ([-12.0, -9.0, 0.0], 24.0, 18.0, 4.0),
        ([3.0, 2.0, 0.0], 3.0, 2.2, 2.5),
        ([-6.5, -5.0, 0.0], 1.4, 4.0, 3.0),
    ] {
        let [x, y, z] = corner;
        let up = [0.0, 0.0, height];
        rectangle(corner, [length, 0.0, 0.0], up);
        rectangle(corner, [0.0, width, 0.0], up);
        rectangle([x, y + width, z], [length, 0.0, 0.0], up);
        rectangle([x + length, y, z], [0.0, width, 0.0], up);
    }
    rectangle([5.0, -8.0, 0.0], [4.0, 0.0, 0.9], [0.0, 3.0, 0.0]);
    points
}

/// A staircase of 8 m x 4 m: up along x, back above the ground, with landings at 3 m and 6 m.
fn staircase(shift: f64) -> Surfaces {
    let mut points = Vec::new();
    let mut rectangle = |corner, u, v| points.extend(rectangle(shift, corner, u, v));
    rectangle([0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [0.0, 4.0, 0.0]);
    rectangle([2.0, 0.0, 0.0], [4.0, 0.0, 3.0], [0.0, 2.0, 0.0]);
    rectangle([6.0, 0.0, 3.0], [2.0, 0.0, 0.0], [0.0, 4.0, 0.0]);
    rectangle([2.0, 2.0, 6.0], [4.0, 0.0, -3.0], [0.0, 2.0, 0.0]);
    rectangle([0.0, 0.0, 6.0], [2.0, 0.0, 0.0], [0.0, 4.0, 0.0]);
    let up = [0.0, 0.0, 9.0];
    rectangle([0.0, 0.0, 0.0], [8.0, 0.0, 0.0], up);
    rectangle([0.0, 4.0, 0.0], [8.0, 0.0, 0.0], up);
    rectangle([0.0, 0.0, 0.0], [0.0, 4.0, 0.0], up);
    rectangle([8.0, 0.0, 0.0], [0.0, 4.0, 0.0], up);
    points
}

/// The way of the sensor up the staircase
pub fn way_up_the_stairs() -> Vec<Vector3<f64>> {
    let corners = [
        [1.0, 1.0, 0.0],
        [2.0, 1.0, 0.0],
        [6.0, 1.0, 3.0],
        [7.0, 2.0, 3.0],
        [6.0, 3.0, 3.0],
        [2.0, 3.0, 6.0],
        [1.0, 3.0, 6.0],
    ];
    let corners = corners.map(|[x, y, floor]| Vector3::new(x, y, floor + SENSOR_HEIGHT));
    let sides = corners.windows(2);
    let points =
        sides.flat_map(|side| (0..10).map(|i| side[0].lerp(&side[1], f64::from(i) / 10.0)));
    points.chain([corners[6]]).collect()
}

/// What is within 11 m of a pose in the yard, in its frame.
pub fn cloud(t_world_origin: &Pose3, shift: f64) -> PointCloud {
    seen_from(t_world_origin, yard(shift), 11.0)
}

/// The same in the staircase.
pub fn stairs_cloud(t_world_origin: &Pose3, shift: f64, distance: f64) -> PointCloud {
    seen_from(t_world_origin, staircase(shift), distance)
}

fn seen_from(t_world_origin: &Pose3, surfaces: Surfaces, distance: f64) -> PointCloud {
    let near =
        |(p, _): &(Vector3<f64>, Vector3<f64>)| (p - t_world_origin.translation).norm() < distance;
    let surfaces = surfaces.into_iter().filter(near);
    let r = t_world_origin.rotation.transpose();
    let (points, covs) = surfaces
        .map(|(p, n)| {
            // Flat, as GLIM estimates it from the neighbors of a point.
            let n = r * n;
            let cov = Matrix3::identity() - (1.0 - 1e-3) * n * n.transpose();
            (t_world_origin.transform_to(&p), cov)
        })
        .unzip();
    PointCloud {
        points: Arc::new(points),
        normals: Arc::default(),
        covs: Arc::new(covs),
    }
}

/// The submap of a map whose origin has this pose.
pub fn map_submap<M: CloudMatching>(
    matching: &M,
    id: usize,
    t_world_origin: Pose3,
) -> MapSubmap<M> {
    let cloud = cloud(&t_world_origin, 0.0);
    submap_of(matching, id, t_world_origin, t_world_origin, cloud)
}

/// The submap of a map, with any cloud. `t_odom_origin` is its pose in the odometry. The mapping was only at its origin.
pub fn submap_of<M: CloudMatching>(
    matching: &M,
    id: usize,
    t_world_origin: Pose3,
    t_odom_origin: Pose3,
    cloud: PointCloud,
) -> MapSubmap<M> {
    let submap = SubMap {
        id,
        t_world_origin,
        t_origin_endpoint_l: Pose3::identity(),
        t_origin_endpoint_r: Pose3::identity(),
        cloud,
        frames: Vec::new(),
        odom_frames: Vec::new(),
    };
    let submap = SavedSubMap {
        id,
        t_world_origin,
        t_odom_origin,
        t_origin_endpoint_l: Pose3::identity(),
        t_origin_endpoint_r: Pose3::identity(),
        stamps: [0.0; 2],
        trajectory: vec![Vector3::zeros()],
        cloud: submap.compact().cloud,
    };
    MapSubmap::new(matching, &submap, &RESOLUTIONS)
}

/// m and rad
pub fn distance_and_angle(a: &Pose3, b: &Pose3) -> (f64, f64) {
    let twist = a.local_coordinates(b);
    let angle = twist.fixed_rows::<3>(0).norm();
    ((a.translation - b.translation).norm(), angle)
}

/// Prints the difference (see it with `--nocapture`) and checks it.
pub fn check(name: &str, tolerance: f64, error: f64) {
    println!("{name:<52} {error:.1e}  tolerance {tolerance:.0e}");
    // Also fails for NaN.
    assert!(error <= tolerance, "{name}: {error:e} > {tolerance:e}");
}

/// Points of a level disc around the vertical through the origin, at a height, in level axes.
pub fn disc(num_points: usize, radius: f64, height: f64) -> Vec<Vector3<f64>> {
    let point = |i: usize| {
        // Evenly spread, by the golden angle.
        let (r, angle) = (
            ((i as f64 + 0.5) / num_points as f64).sqrt(),
            i as f64 * 2.399963,
        );
        let p = Vector2::new(angle.cos(), angle.sin()) * r * radius;
        Vector3::new(p.x, p.y, height)
    };
    (0..num_points).map(point).collect()
}

/// The points for which `keep` is true. It gets their positions relative to the origin in level axes, if `t_world_cloud`
/// is the pose of the cloud.
pub fn filter(
    cloud: &PointCloud,
    t_world_cloud: &Pose3,
    keep: impl Fn(&Vector3<f64>) -> bool,
) -> PointCloud {
    let points = cloud.points.iter().zip(&*cloud.covs);
    let kept = points.filter(|(p, _)| keep(&(t_world_cloud.rotation * *p)));
    let (points, covs) = kept.unzip();
    PointCloud {
        points: Arc::new(points),
        normals: Arc::default(),
        covs: Arc::new(covs),
    }
}
