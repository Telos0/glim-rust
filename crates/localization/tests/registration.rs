//! The registration in a made up place, where the right answer is known.

mod common;

use std::sync::Arc;

use common::{check, cloud, distance_and_angle, level_pose, map_submap, pose};
use glim_lie::Pose3;
use glim_localization::{MapSubmap, Up, register, register_jointly};
use glim_mapping::CpuCloudMatching;

/// 0.4 m, 6° of yaw and 2° of tilt
fn disturbance() -> Pose3 {
    pose([0.03, -0.02, 0.1, 0.3, -0.25, 0.1])
}

/// A tilt of 17°, with a turn
fn tilt() -> Pose3 {
    pose([0.25, -0.15, 0.6, 0.0, 0.0, 0.0])
}

fn map(rotation: &Pose3) -> Vec<MapSubmap<CpuCloudMatching>> {
    let origins = [
        level_pose(-3.0, 1.0, 0.3),
        level_pose(4.0, -2.0, 0.9),
        level_pose(0.5, 4.0, -1.2),
    ];
    let origins = origins
        .into_iter()
        .map(|origin| origin.compose(rotation))
        .enumerate();
    origins
        .map(|(i, origin)| map_submap(&CpuCloudMatching, i, origin))
        .collect()
}

/// Aligns a cloud whose true pose is `t_world_source` with the first submap, and with all. Returns both poses in the
/// world, and the overlaps.
fn register_both(
    map: &[MapSubmap<CpuCloudMatching>],
    t_world_source: &Pose3,
    init_t_world_source: &Pose3,
    up: Option<Up>,
) -> [(Pose3, f64); 2] {
    let source = Arc::new(cloud(t_world_source, 0.08));
    let target = &map[0];
    let init = target.t_world_origin.between(init_t_world_source);
    let single = register(&CpuCloudMatching, target, &source, &init, up);
    let targets: Vec<_> = map.iter().collect();
    let joint = register_jointly(
        &CpuCloudMatching,
        &targets,
        &source,
        init_t_world_source,
        up,
    );
    [
        (
            target.t_world_origin.compose(&single.t_target_source),
            single.overlap,
        ),
        (joint.t_world_source, joint.overlap),
    ]
}

#[test]
fn finds_the_pose() {
    let map = map(&Pose3::identity());
    let truth = level_pose(-1.0, 0.0, 0.5);
    let init = truth.compose(&disturbance());
    let results = register_both(&map, &truth, &init, None);
    for (name, (pose, _)) in ["single", "joint"].iter().zip(results) {
        let (distance, angle) = distance_and_angle(&pose, &truth);
        check(
            &format!("{name}, distance to the truth [m]"),
            0.02,
            distance,
        );
        check(&format!("{name}, angle to the truth [rad]"), 0.003, angle);
    }
    // The first submap does not reach as far as all of them.
    let [(_, single), (_, joint)] = results;
    assert!(
        single > 0.8 && single < joint && joint > 0.97,
        "{single} {joint}"
    );
}

/// Roll and pitch stay as given, even if they are wrong. The submaps and the cloud are tilted.
///
/// The points pull with a finite weight, and the 17,000 perfect ones of this place are strong: they move the vertical
/// by 1.5 of the 22 mrad (0.16 with ten times the weight of the constraint, 9.9 with a tenth).
#[test]
fn keeps_the_vertical() {
    let map = map(&tilt());
    let truth = level_pose(-1.0, 0.0, 0.5).compose(&pose([-0.2, 0.3, 0.0, 0.0, 0.0, 0.0]));
    let wrong = pose([0.02, 0.01, 0.0, 0.0, 0.0, 0.0]).compose(&truth);
    let up = Up::in_frame(&wrong);
    let init = wrong.compose(&pose([0.0, 0.0, 0.0, 0.3, -0.25, 0.1]));
    for (pose, _) in register_both(&map, &truth, &init, Some(up)) {
        let result = Up::in_frame(&pose);
        let error = (result.direction() - up.direction()).norm();
        check("deviation from the given vertical [rad]", 2e-3, error);
        let (distance, angle) = distance_and_angle(&pose, &truth);
        assert!(angle > 0.02 && distance < 0.15, "{angle} {distance}");
    }
}

/// The map does not give way if the given vertical contradicts the points. Then it makes no difference which function aligns
/// the cloud with a single submap.
#[test]
fn does_not_move_the_map() {
    let map = &map(&tilt())[..1];
    let truth = level_pose(-1.0, 0.0, 0.5);
    let wrong = pose([0.03, 0.02, 0.0, 0.0, 0.0, 0.0]).compose(&truth);
    let up = Up::in_frame(&wrong);
    let [(single, _), (joint, _)] = register_both(map, &truth, &wrong, Some(up));
    let (distance, angle) = distance_and_angle(&single, &joint);
    check("one submap, both ways [m, rad]", 1e-6, distance.max(angle));
}

/// Also if the given vertical contradicts the points, the optimizer has to get to the minimum, wherever it starts. The costs
/// of the two only fit together with the factor ½. Without it, the results are up to 5 mm apart.
#[test]
fn finds_the_minimum_with_a_wrong_vertical() {
    let map = map(&Pose3::identity());
    let truth = level_pose(-1.0, 0.0, 0.5);
    let wrong = pose([-0.04, 0.04, 0.0, 0.0, 0.0, 0.0]).compose(&truth);
    let up = Some(Up::in_frame(&wrong));
    let expected = register_both(&map, &truth, &wrong, up);
    for start in [
        disturbance(),
        pose([0.0, 0.0, 0.1, 0.3, -0.25, 0.1]),
        pose([0.0, 0.0, -0.15, -0.4, 0.4, 0.0]),
    ] {
        let results = register_both(&map, &truth, &wrong.compose(&start), up);
        for ((pose, _), (expected, _)) in results.iter().zip(&expected) {
            let (distance, angle) = distance_and_angle(pose, expected);
            check("another start [m, rad]", 1e-6, distance.max(angle));
        }
    }
}

/// The same clouds, written in the frames of tilted origins, have to end up at the same place in the world.
#[test]
fn does_not_depend_on_the_rotation_of_the_origins() {
    let truth = level_pose(-1.0, 0.0, 0.5);
    let init = truth.compose(&disturbance());
    // Its voxels have the same edges as those of the upright submap.
    let quarter = pose([std::f64::consts::FRAC_PI_2, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let upright = map(&Pose3::identity());
    for up in [false, true] {
        let register = |map: &[_], rotation: &Pose3| {
            let up = up.then(|| Up::in_frame(&truth.compose(rotation)));
            let result = register_both(map, &truth.compose(rotation), &init.compose(rotation), up);
            result.map(|(pose, overlap)| (pose.compose(&rotation.inverse()), overlap))
        };
        let expected = register(&upright, &Pose3::identity());
        for (name, map, rotation, tolerance) in [
            ("tilted source", &upright, tilt(), 1e-12),
            (
                "quarter turn of the targets",
                &map(&quarter),
                Pose3::identity(),
                1e-12,
            ),
            // Other voxels, so a slightly different cost
            ("tilted targets", &map(&tilt()), Pose3::identity(), 5e-3),
            ("all tilted", &map(&tilt()), tilt(), 5e-3),
        ] {
            for ((pose, _), (expected, _)) in register(map, &rotation).iter().zip(&expected) {
                let (distance, angle) = distance_and_angle(pose, expected);
                check(
                    &format!("{name}, up {up} [m, rad]"),
                    tolerance,
                    distance.max(angle),
                );
            }
        }
    }
}
