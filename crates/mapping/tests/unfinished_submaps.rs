//! Submaps that are made before they are complete, and frames that are dropped, in a made up corridor.

use std::sync::Arc;

use glim_imu::{ImuBias, ImuNoise, ImuSample};
use glim_lie::Pose3;
use glim_mapping::{
    BetweenNoise, CpuCloudMatching, KeyframeStrategy, PassthroughSubMapping,
    PassthroughSubMappingParams, SubMap, SubMapping, SubMappingParams, VoxelmapSource,
};
use glim_odometry::EstimationFrame;
use nalgebra::{Matrix3, Vector3, Vector6};

/// Every third frame becomes a keyframe, and four of them a submap.
fn params(enable_optimization: bool) -> SubMappingParams {
    SubMappingParams {
        enable_imu: false,
        imu_noise: ImuNoise {
            accelerometer: 0.01,
            gyroscope: 0.001,
            integration: 0.001,
        },
        enable_optimization,
        max_num_keyframes: Some(4),
        min_num_points: 100,
        keyframe_strategy: KeyframeStrategy::Displacement {
            distance: 0.5,
            rotation: 3.0,
        },
        max_keyframe_age: None,
        between_factors: Some(BetweenNoise::Fixed),
        sampling_rate: 1.0,
        voxel_resolutions: vec![0.5, 1.0],
        voxelmap_source: VoxelmapSource::Keyframe,
        downsample_resolution: 0.2,
        max_num_points: Some(3000),
    }
}

/// 0.2 m farther along the corridor than the one before, but the odometry says 5 % more.
fn frame(id: usize) -> EstimationFrame {
    let truth = Vector3::new(0.2 * id as f64, 0.0, 0.0);
    let drift = Vector6::new(0.0, 0.0, 0.001, 0.01, 0.002, 0.0) * id as f64;
    let mut points = Vec::new();
    let mut normals = Vec::new();
    for i in 0..60 {
        for j in 0..20 {
            // The scan does not hit the same points again.
            let along = -4.0 + 0.15 * i as f64 + 0.01 * (id % 7) as f64;
            let across = 0.15 * j as f64;
            // Floor, side, and pillars every 3 m
            points.push(Vector3::new(along, across - 1.4, -1.2));
            normals.push(Vector3::z());
            points.push(Vector3::new(along, 1.3, across - 1.2));
            normals.push(Vector3::y());
            let pillar = 3.0 * (i / 6) as f64 - 11.8;
            points.push(Vector3::new(
                pillar - truth.x,
                -1.4 + 0.1 * (i % 6) as f64,
                across - 1.2,
            ));
            normals.push(Vector3::x());
        }
    }
    let covs = normals.iter();
    let covs = covs.map(|n| Matrix3::identity() - 0.999 * n * n.transpose());
    EstimationFrame {
        id,
        stamp: 0.1 * id as f64,
        t_lidar_imu: Pose3::identity(),
        t_world_imu: Pose3::new(Matrix3::identity(), truth).compose(&Pose3::exp(&drift)),
        v_world_imu: Vector3::new(2.0, 0.0, 0.0),
        imu_bias: ImuBias::from_vector(&Vector6::zeros()),
        covariances: None,
        raw: Arc::default(),
        imu_rate_trajectory: Vec::new(),
        covs: Arc::new(covs.collect()),
        points: Arc::new(points),
        normals: Arc::new(normals),
    }
}

fn insert(mapping: &mut SubMapping<CpuCloudMatching>, ids: std::ops::Range<usize>) -> Vec<SubMap> {
    ids.filter_map(|id| mapping.insert_frame(&frame(id)))
        .collect()
}

fn ids(submap: &SubMap) -> std::ops::RangeInclusive<usize> {
    let frames = &submap.odom_frames;
    assert!(frames.windows(2).all(|pair| pair[0].id + 1 == pair[1].id));
    assert_eq!(frames.len(), submap.frames.len());
    frames[0].id..=frames[frames.len() - 1].id
}

/// The largest difference of the poses of the frames
fn pose_difference(a: &SubMap, b: &SubMap) -> f64 {
    assert_eq!(ids(a), ids(b));
    let poses = a.frames.iter().zip(&b.frames);
    let differences =
        poses.map(|(a, b)| (a.t_world_imu.to_matrix() - b.t_world_imu.to_matrix()).amax());
    differences.fold(0.0, f64::max)
}

fn assert_same(a: &SubMap, b: &SubMap) {
    assert_eq!(pose_difference(a, b), 0.0);
    assert_eq!(a.t_world_origin, b.t_world_origin);
    assert_eq!(a.cloud.points, b.cloud.points);
    assert_eq!(a.cloud.covs, b.cloud.covs);
}

/// It has the frames so far, and the next submap is the same as without it.
#[test]
fn submap_so_far_keeps_the_frames() {
    for enable_optimization in [false, true] {
        let new = || SubMapping::new(params(enable_optimization), CpuCloudMatching);
        let mut mapping = new();
        assert!(mapping.submap_so_far().is_none());
        // The last one waits for its successor.
        assert!(insert(&mut mapping, 0..6).is_empty());
        let early = mapping.submap_so_far().unwrap();
        assert_eq!((early.id, ids(&early)), (0, 0..=4));
        let [submap] = &insert(&mut mapping, 6..12)[..] else {
            panic!("one submap");
        };
        assert_eq!((submap.id, ids(submap)), (1, 0..=9));

        let mut other = new();
        let other = &insert(&mut other, 0..12)[0];
        let end = submap.frames[9].t_world_imu.translation;
        if enable_optimization {
            assert!((end - Vector3::new(1.8, 0.0, 0.0)).norm() < 1e-3, "{end}");
            // It started from the poses of the early submap, so it does not stop at exactly the same ones: 1.4e-5 m. The
            // optimizer stops as soon as the cost changes little.
            let difference = pose_difference(submap, other);
            println!("difference with and without an early submap: {difference:.1e}");
            assert!(difference > 0.0 && difference < 1e-4);
        } else {
            assert_same(submap, other);
        }

        let mut finished = new();
        insert(&mut finished, 0..6);
        assert_same(&early, &finished.finish().unwrap());
    }
}

/// The frame that waits becomes the first of the next submap, as in C++. Nothing older gets into it.
#[test]
fn discarding() {
    for enable_optimization in [false, true] {
        let mut mapping = SubMapping::new(params(enable_optimization), CpuCloudMatching);
        insert(&mut mapping, 0..9);
        mapping.discard_unfinished();
        assert!(mapping.submap_so_far().is_none());
        assert!(mapping.keyframes().is_empty());
        let submaps = insert(&mut mapping, 9..21);
        assert_eq!(ids(&submaps[0]), 8..=17);

        let mut fresh = SubMapping::new(params(enable_optimization), CpuCloudMatching);
        let expected = insert(&mut fresh, 8..21);
        assert_same(&submaps[0], &expected[0]);
        assert_eq!(submaps[0].id, 0);
    }
}

/// The IMU data goes on after frames were dropped.
#[test]
fn discarding_with_imu() {
    let run = |first: usize, discard: Option<usize>| {
        let mut params = params(true);
        params.enable_imu = true;
        let mut mapping = SubMapping::new(params, CpuCloudMatching);
        for i in 0..230 {
            mapping.insert_imu(ImuSample {
                stamp: 0.01 * i as f64,
                acceleration: Vector3::new(0.0, 0.0, 9.80665),
                angular_velocity: Vector3::zeros(),
            });
        }
        let mut submaps = Vec::new();
        for id in first..21 {
            submaps.extend(mapping.insert_frame(&frame(id)));
            if discard == Some(id) {
                mapping.discard_unfinished();
            }
        }
        submaps.remove(0)
    };
    assert_same(&run(0, Some(8)), &run(8, None));
}

/// A robot that stands still also gets submaps, but only if it is asked for.
#[test]
fn keyframes_by_time() {
    // The ids of the frames of the first submap, of 10 s
    let first_submap = |insert_frame: &mut dyn FnMut(&EstimationFrame) -> Option<SubMap>| {
        let mut standing = (0..100).map(|id| EstimationFrame {
            id,
            stamp: 0.1 * id as f64,
            ..frame(0)
        });
        standing
            .find_map(|frame| insert_frame(&frame))
            .as_ref()
            .map(ids)
    };
    let displacement = params(false).keyframe_strategy;
    for (max_keyframe_age, expected) in [(None, None), (Some(1.05), Some(0..=33))] {
        for keyframe_strategy in [displacement, KeyframeStrategy::Overlap(0.6)] {
            let mut mapping = SubMapping::new(
                SubMappingParams {
                    keyframe_strategy,
                    max_keyframe_age,
                    ..params(false)
                },
                CpuCloudMatching,
            );
            // Keyframes are the frames 0, 11, 22, and 33.
            let submap = first_submap(&mut |frame| mapping.insert_frame(frame));
            assert_eq!(submap, expected);
        }
        let mut mapping = PassthroughSubMapping::new(PassthroughSubMappingParams {
            max_keyframe_age,
            ..passthrough_params()
        });
        let submap = first_submap(&mut |frame| mapping.insert_frame(frame));
        assert_eq!(submap, expected);
    }
}

fn passthrough_params() -> PassthroughSubMappingParams {
    PassthroughSubMappingParams {
        keyframe_rotation: 3.0,
        keyframe_distance: 0.5,
        max_keyframe_age: None,
        max_num_keyframes: Some(4),
        max_num_voxels: None,
        max_voxel_growth: None,
        target_num_points: None,
        voxel_resolution: 0.5,
        min_dist_in_voxel: 0.1,
        max_num_points_in_voxel: 100,
    }
}

/// The one that does not change the poses, too, keeps its frames or drops them.
#[test]
fn unfinished_passthrough_submaps() {
    let new = || PassthroughSubMapping::new(passthrough_params());
    let insert = |mapping: &mut PassthroughSubMapping, ids: std::ops::Range<usize>| {
        let submaps = ids.filter_map(|id| mapping.insert_frame(&frame(id)));
        submaps.collect::<Vec<_>>()
    };
    let expected = &insert(&mut new(), 0..12)[0];

    let mut mapping = new();
    assert!(mapping.submap_so_far().is_none());
    assert!(insert(&mut mapping, 0..6).is_empty());
    assert_eq!(ids(&mapping.submap_so_far().unwrap()), 0..=5);
    let submap = &insert(&mut mapping, 6..12)[0];
    assert_eq!(submap.id, 1);
    assert_same(submap, expected);

    let mut mapping = new();
    insert(&mut mapping, 0..5);
    mapping.discard_unfinished();
    assert!(mapping.submap_so_far().is_none());
    assert_same(
        &insert(&mut mapping, 5..17)[0],
        &insert(&mut new(), 5..17)[0],
    );
}
