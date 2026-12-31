//! The pose in the map between the corrections, without any points.

use std::sync::Arc;

use glim_imu::ImuBias;
use glim_lie::Pose3;
use glim_localization::{Localizer, MapDecision, MapMatch, MapRegistration};
use glim_mapping::SubMap;
use glim_odometry::EstimationFrame;
use nalgebra::{Vector3, Vector6};

/// `[rotation vector, position]`
fn pose(elements: [f64; 6]) -> Pose3 {
    Pose3::exp(&Vector6::from(elements))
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

/// A submap whose frames have these stamps and poses in the odometry. The origin is that of the first frame, turned by
/// `tilt`.
fn submap(frames: &[(f64, Pose3)], tilt: &Pose3) -> SubMap<()> {
    let origin = frames[0].1.compose(tilt);
    let frames: Vec<_> = frames.iter().map(|(t, pose)| frame(*t, *pose)).collect();
    SubMap {
        id: 0,
        t_world_origin: origin,
        t_origin_endpoint_l: origin.between(&frames[0].t_world_imu),
        t_origin_endpoint_r: origin.between(&frames[frames.len() - 1].t_world_imu),
        cloud: (),
        odom_frames: frames.clone(),
        frames,
    }
}

fn registered(t_map_cloud: Pose3) -> MapRegistration {
    MapRegistration {
        target: 0,
        t_map_cloud,
        overlap: 0.9,
        pull: Vector3::zeros(),
        tilt_guard: None,
    }
}

fn map_match(decision: MapDecision) -> MapMatch {
    MapMatch {
        candidates: Vec::new(),
        decision,
    }
}

fn accepted(pose: Pose3) -> MapMatch {
    map_match(MapDecision::Accepted(registered(pose)))
}

fn assert_pose(a: &Pose3, b: &Pose3) {
    let error = (a.to_matrix() - b.to_matrix()).amax();
    assert!(error < 1e-12, "{a:?} {b:?}");
}

/// A robot that drives along x, 1 m/s. A scan each second.
fn drive(localizer: &mut Localizer, seconds: std::ops::Range<usize>) {
    for t in seconds {
        localizer.insert_odometry(t as f64, x(t as f64));
    }
}

fn straight(start: usize, end: usize) -> SubMap<()> {
    let frames: Vec<_> = (start..=end).map(|t| (t as f64, x(t as f64))).collect();
    submap(&frames, &Pose3::identity())
}

/// The map is 5 m ahead of the odometry, which then drifts.
#[test]
fn matches_correct_the_odometry() {
    let mut localizer = Localizer::default();
    drive(&mut localizer, 0..40);
    assert!(!localizer.is_located());

    localizer.relocalize(&straight(0, 2), &x(5.0));
    assert!(localizer.is_located());
    assert_pose(localizer.t_map_odom(), &x(5.0));

    // Predicted 5 + 12 = 17, found at 17.3
    let result = localizer.insert_submap(&straight(12, 14), |predicted| {
        assert_pose(predicted, &x(17.0));
        accepted(x(17.3))
    });
    assert_pose(&result.unwrap().t_map_origin, &x(17.3));
    assert_pose(localizer.t_map_odom(), &x(5.3));

    // Found 7.2 m away, which is not to be believed
    let result = localizer.insert_submap(&straight(24, 26), |predicted| {
        assert_pose(predicted, &x(29.3));
        map_match(MapDecision::PullTooFar(registered(x(36.5))))
    });
    assert_pose(&result.unwrap().t_map_origin, &x(29.3));
    assert_pose(localizer.t_map_odom(), &x(5.3));

    // Nothing there to match with
    let result =
        localizer.insert_submap(&straight(27, 29), |_| map_match(MapDecision::NoCandidate));
    assert_pose(&result.unwrap().t_map_origin, &x(32.3));

    let result = localizer.insert_submap(&straight(36, 38), |predicted| {
        assert_pose(predicted, &x(41.3));
        accepted(x(41.1))
    });
    assert_pose(&result.unwrap().t_map_origin, &x(41.1));
    assert_pose(localizer.t_map_odom(), &x(5.1));
}

/// Before the first relocalization nothing is matched, and the map is where the odometry is.
#[test]
fn follows_the_odometry_at_first() {
    let mut localizer = Localizer::default();
    drive(&mut localizer, 0..20);
    for start in [0, 6, 12] {
        let submap = straight(start, start + 5);
        let result = localizer.insert_submap(&submap, |_| panic!("not located"));
        let result = result.unwrap();
        assert!(result.map_match.is_none());
        assert_pose(&result.t_map_origin, &submap.t_world_origin);
        assert_pose(localizer.t_map_odom(), &Pose3::identity());
    }
    assert!(!localizer.is_located());
}

/// Submaps with a time that goes back are ignored, bit by bit, but can be relocalized.
#[test]
fn old_submaps() {
    let mut localizer = Localizer::default();
    drive(&mut localizer, 0..20);
    localizer.relocalize(&straight(0, 10), &x(5.0));
    let before = localizer.clone();
    // Frames from before the relocalization
    let old = straight(8, 12);
    let result = localizer.insert_submap(&old, |_| panic!("too old"));
    assert!(result.is_none());
    assert_eq!(localizer, before);

    // Neighbors may share a little.
    let result = localizer.insert_submap(&straight(9, 11), |predicted| accepted(*predicted));
    assert!(result.is_some());

    // A new search for its place has succeeded, so its age does not matter.
    localizer.relocalize(&old, &x(13.5));
    assert_pose(localizer.t_map_odom(), &x(5.5));
    // It has moved the limit.
    assert!(
        localizer
            .insert_submap(&straight(10, 14), |_| panic!())
            .is_none()
    );
    // An even older one does not move it back.
    localizer.relocalize(&straight(10, 11), &x(15.5));
    assert!(
        localizer
            .insert_submap(&straight(10, 14), |_| panic!())
            .is_none()
    );
}

/// The scans of an old submap are no longer there, but it has their poses.
#[test]
fn relocalizes_with_an_old_submap() {
    let mut localizer = Localizer::default();
    drive(&mut localizer, 0..40);
    localizer.relocalize(&straight(20, 30), &x(25.0));
    localizer.relocalize(&straight(0, 3), &x(7.0));
    assert_pose(localizer.t_map_odom(), &x(7.0));
}

/// A relocalization forgets the submaps before, whether they were found or not.
#[test]
fn relocalizes_again() {
    let later = |localizer: &mut Localizer| {
        localizer.relocalize(&straight(12, 14), &x(20.0));
        let submap = straight(15, 18);
        let result = localizer.insert_submap(&submap, |_| map_match(MapDecision::NoCandidate));
        assert_pose(&result.unwrap().t_map_origin, &x(23.0));
    };
    let mut first = Localizer::default();
    drive(&mut first, 0..20);
    let mut second = first.clone();
    second.relocalize(&straight(0, 5), &pose([0.1, 0.2, 2.0, -7.0, 3.0, 1.0]));
    second.insert_submap(&straight(6, 11), |_| accepted(x(3.0)));
    later(&mut first);
    later(&mut second);
    assert_eq!(first, second);
}

/// The submaps have other poses than the odometry gave out at first. `t_map_odom` is for the latter. The rotation of the
/// origins makes no difference.
#[test]
fn improved_poses_and_tilted_origins() {
    let t_map_odom = pose([0.02, -0.01, 1.1, 30.0, -12.0, 0.4]);
    let truth = |t: usize| {
        let t = t as f64;
        pose([0.1 * t.sin(), 0.2, 0.1 * t, 0.9 * t, 0.2 * t, 0.3 * t.cos()])
    };
    let run = |tilt: &Pose3| {
        let mut localizer = Localizer::default();
        for t in 0..12 {
            // The odometry gives out poses that are a little off.
            let noise = pose([0.01, 0.0, -0.02, 0.05, 0.03, 0.01 * t as f64]);
            localizer.insert_odometry(t as f64, truth(t).compose(&noise));
        }
        let frames: Vec<_> = (0..12).map(|t| (t as f64, truth(t))).collect();
        let first = submap(&frames[..6], tilt);
        localizer.relocalize(&first, &t_map_odom.compose(&first.t_world_origin));
        let second = submap(&frames[6..], tilt);
        let expected = t_map_odom.compose(&second.t_world_origin);
        let correction = pose([0.0, 0.0, 0.01, 0.2, -0.1, 0.0]);
        localizer.insert_submap(&second, |predicted| {
            assert_pose(predicted, &expected);
            accepted(correction.compose(predicted))
        });
        *localizer.t_map_odom()
    };
    let result = run(&Pose3::identity());
    let noise = pose([0.01, 0.0, -0.02, 0.05, 0.03, 0.11]);
    let correction = pose([0.0, 0.0, 0.01, 0.2, -0.1, 0.0]);
    let expected = correction.compose(&t_map_odom).compose(&truth(11));
    assert_pose(&result.compose(&truth(11).compose(&noise)), &expected);
    assert_pose(&run(&pose([0.3, -0.2, 2.0, 0.0, 0.0, 0.0])), &result);
}
