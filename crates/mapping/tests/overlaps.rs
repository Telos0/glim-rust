//! The overlap at many poses is exactly the same as one call for each.

use std::sync::Arc;

use glim_lie::Pose3;
use glim_mapping::{CloudMatching, CpuCloudMatching, PointCloud};
use nalgebra::{Matrix3, Vector3, Vector6};

fn cloud(n: usize) -> PointCloud {
    let point = |i: usize| {
        let i = i as f64;
        Vector3::new((0.37 * i).sin() * 10.0, (0.73 * i).cos() * 10.0, 0.01 * i)
    };
    PointCloud {
        points: Arc::new((0..n).map(point).collect()),
        normals: Arc::default(),
        covs: Arc::new(vec![Matrix3::identity(); n]),
    }
}

#[test]
fn overlaps_at_many_poses() {
    let matching = CpuCloudMatching;
    let map = matching.voxelmap(&cloud(700), 1.0);
    let pose = |i: usize| {
        let i = i as f64;
        let turn = Pose3::exp(&Vector6::new(0.0, 0.0, 0.1 * i, 0.0, 0.0, 0.0));
        Pose3::new(turn.rotation, Vector3::new(0.2 * i, 0.0, 0.0))
    };
    let poses: Vec<Pose3> = (0..150).map(pose).collect();
    // More than one chunk of points
    let source = cloud(600);
    let one_by_one = poses.iter().map(|t| matching.overlap(&map, &source, t));
    let one_by_one: Vec<f64> = one_by_one.collect();
    assert!(one_by_one[0] == 1.0 && one_by_one.contains(&0.0));
    for n in [0, 1, 150] {
        assert_eq!(
            matching.overlaps(&map, &source, &poses[..n]),
            one_by_one[..n]
        );
    }

    // 0 of 0 points, as for a single pose
    let empty = matching.overlaps(&map, &cloud(0), &poses[..2]);
    assert!(empty.len() == 2 && empty.iter().all(|overlap| overlap.is_nan()));
}
