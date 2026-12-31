//! Checks that need no data from C++: the CPU crate as reference, batches, large maps, threads.

mod common;

use std::collections::HashMap;
use std::sync::Arc;

use common::*;
use glim_gpu::{Gpu, GpuPointCloud, GpuVgicpFactor, GpuVoxelMap, overlap, overlaps};
use glim_graph::{Factor, GaussianFactor, Values, linearize};
use glim_lie::Pose3;
use glim_points::{GaussianVoxelMap, VgicpFactor};
use nalgebra::{Matrix3, Matrix6, SMatrix, SVector, Vector3, Vector6};

/// The part of a frame for which `keep` is true.
fn filter(frame: &Frame, keep: impl Fn(&Vector3<f64>, &Vector3<f64>) -> bool) -> Frame {
    let kept = |i: &usize| keep(&frame.points[*i], &frame.normals[*i]);
    let indices: Vec<usize> = (0..frame.points.len()).filter(kept).collect();
    Frame {
        points: indices.iter().map(|&i| frame.points[i]).collect(),
        covs: indices.iter().map(|&i| frame.covs[i]).collect(),
        normals: indices.iter().map(|&i| frame.normals[i]).collect(),
    }
}

/// Whether rounding could move the point to another voxel.
fn near_voxel_face(p: &Vector3<f64>, resolution: f64) -> bool {
    p.iter().any(|x| {
        let x = x / resolution;
        (x - x.round()).abs() * resolution < 1e-4
    })
}

/// Without the points for which f32 and f64 might choose different voxels, only rounding errors are
/// left. These are also the 120 cases of `vgicp` in golden.rs, so this shows that the larger errors
/// there come from such points. Also checks surface validation against a filter on the CPU.
#[test]
fn points_away_from_voxel_faces() {
    let frames = GpuFrames::new();
    // The terms of the rotation-translation blocks of H and of b have both signs and cancel in part,
    // so the same rounding is larger in relation to the sum.
    let mut e = [
        Errors::new("H, rotation or translation", 1e-5, 1e-6),
        Errors::new("H, rotation-translation", 5e-5, 1e-5),
        Errors::new("b", 2e-4, 1e-5),
        Errors::new("error", 2e-5, 1e-6),
        Errors::new("eval_error", 2e-5, 1e-6),
    ];
    let mut rejected = 0;
    for case in cases("gpu").into_iter().chain(cases("vgicp")) {
        let pose = case.t_target.between(&case.t_source);
        let eval_pose = case.t_target_eval.between(&case.t_source_eval);
        let cos = |p: &Vector3<f64>, normal: &Vector3<f64>| {
            let q = pose.transform_from(p);
            q.normalize().dot(&(pose.rotation * normal))
        };
        let source = filter(&FRAMES[case.source], |p, normal| {
            !near_voxel_face(&pose.transform_from(p), case.resolution)
                && (cos(p, normal) - 0.174).abs() > 1e-5
        });
        let visible = filter(&source, |p, normal| {
            !case.surface_validation || cos(p, normal) < 0.174
        });
        rejected += source.points.len() - visible.points.len();

        let map = frames.map(case.target, case.resolution);
        let mut factor = GpuVgicpFactor::binary(0, 1, map.clone(), source.upload(&frames.gpu));
        factor.set_surface_validation(case.surface_validation);
        let (h, b, c) = hessian::<12>(&factor.linearize(&case.values()));
        let eval = factor.error(&case.eval_values());

        let map = FRAMES[case.target].cpu_voxelmap(case.resolution);
        let expected = VgicpFactor {
            target: &map,
            source_points: &visible.points,
            source_covs: &visible.covs,
            t_target_source: isometry(&pose),
        };
        let l = expected.linearize();
        let mut expected_h = SMatrix::<f64, 12, 12>::zeros();
        expected_h.fixed_view_mut::<6, 6>(0, 0).copy_from(&l.h_tt);
        expected_h.fixed_view_mut::<6, 6>(0, 6).copy_from(&l.h_ts);
        expected_h
            .fixed_view_mut::<6, 6>(6, 0)
            .tr_copy_from(&l.h_ts);
        expected_h.fixed_view_mut::<6, 6>(6, 6).copy_from(&l.h_ss);
        let expected_b = SVector::<f64, 12>::from_iterator(l.b_t.iter().chain(&l.b_s).copied());
        assert_eq!(factor.num_inliers(), l.num_inliers);
        for (row, column) in (0..4).flat_map(|row| (0..4).map(move |column| (row, column))) {
            let block = |h: &SMatrix<f64, 12, 12>| -> Matrix3<f64> {
                h.fixed_view::<3, 3>(row * 3, column * 3).into()
            };
            let error = relative_error(&block(&h), &block(&expected_h));
            e[(row + column) % 2].push(error);
        }
        e[2].push(relative_error(&b, &expected_b));
        e[3].push((c / l.error - 1.0).abs());
        e[4].push((eval / expected.error_at(&isometry(&eval_pose)) - 1.0).abs());
    }
    println!("surface validation rejected {rejected} points");
    assert!(rejected > 0);
    check_all(&mut e);
}

/// Only relative poses reach the GPU, so moving the whole world changes almost nothing.
#[test]
fn far_from_the_origin() {
    let frames = GpuFrames::new();
    let mut e = [
        Errors::new("moved by 5.8 km, H", 1e-5, 1e-6),
        Errors::new("moved by 5.8 km, b", 1e-3, 1e-5),
        Errors::new("moved by 5.8 km, error", 1e-5, 1e-6),
    ];
    let offset = Vector3::new(5000.0, -3000.0, 50.0);
    let moved = |pose: &Pose3| Pose3::new(pose.rotation, pose.translation + offset);
    for case in cases("gpu").iter().take(80) {
        let pose = case.t_target.between(&case.t_source);
        let source = filter(&FRAMES[case.source], |p, _| {
            !near_voxel_face(&pose.transform_from(p), case.resolution)
        });
        let source = source.upload(&frames.gpu);
        let map = frames.map(case.target, case.resolution);
        let [near, far] = [case.t_target, moved(&case.t_target)].map(|t_target| {
            let mut values = Values::new();
            let t_source = if t_target == case.t_target {
                case.t_source
            } else {
                moved(&case.t_source)
            };
            values.insert(1, t_source);
            let mut factor = GpuVgicpFactor::unary(t_target, 1, map.clone(), source.clone());
            hessian::<6>(&factor.linearize(&values))
        });
        e[0].push(relative_error(&far.0, &near.0));
        e[1].push(relative_error(&far.1, &near.1));
        e[2].push((far.2 / near.2 - 1.0).abs());
    }
    check_all(&mut e);
}

/// A unary factor is the source part of a binary one.
#[test]
fn unary_and_binary_factors_agree() {
    let frames = GpuFrames::new();
    for case in cases("vgicp").iter().step_by(10) {
        let map = frames.map(case.target, case.resolution);
        let source = &frames.clouds[case.source];
        let mut binary = GpuVgicpFactor::binary(0, 1, map.clone(), source.clone());
        let mut unary = GpuVgicpFactor::unary(case.t_target, 1, map.clone(), source.clone());
        let (h, b, c) = hessian::<12>(&binary.linearize(&case.values()));
        let (h_ss, b_s, c_s) = hessian::<6>(&unary.linearize(&case.values()));
        assert_eq!(h_ss, Matrix6::from(h.fixed_view::<6, 6>(6, 6)));
        assert_eq!(b_s, Vector6::from(b.fixed_rows::<6>(6)));
        assert_eq!(c_s, c);
        // Before the first linearization `error` finds its own correspondences.
        assert_eq!(unary.clone().error(&case.values()), c);
        let fresh = GpuVgicpFactor::binary(0, 1, map.clone(), source.clone());
        assert_eq!(fresh.error(&case.values()), c);
    }
}

/// The factors of the first 40 golden cases with their own keys.
fn many_factors(frames: &GpuFrames) -> (Vec<GpuVgicpFactor>, Values) {
    let mut values = Values::new();
    let factors = (0..)
        .zip(cases("gpu").into_iter().take(40))
        .map(|(n, case)| {
            values.insert(2 * n, case.t_target);
            values.insert(2 * n + 1, case.t_source);
            let target = frames.map(case.target, case.resolution).clone();
            let source = frames.clouds[case.source].clone();
            GpuVgicpFactor::binary(2 * n, 2 * n + 1, target, source)
        });
    (factors.collect(), values)
}

fn linearize_batch(factors: &mut [GpuVgicpFactor], values: &Values) -> Vec<GaussianFactor> {
    linearize(factors.iter_mut().map(|f| f as _).collect(), values)
}

/// Batches and threads change the time, but not a single bit of the results.
#[test]
fn batches_and_threads_give_identical_results() {
    let frames = GpuFrames::new();
    let (mut factors, values) = many_factors(&frames);
    let one_by_one: Vec<_> = factors.iter_mut().map(|f| f.linearize(&values)).collect();
    assert_eq!(linearize_batch(&mut factors, &values), one_by_one);

    std::thread::scope(|scope| {
        for thread in 0..4 {
            let (frames, values, one_by_one) = (&frames, &values, &one_by_one);
            let mut factors = factors[thread * 10..][..10].to_vec();
            scope.spawn(move || {
                for i in 0..20 {
                    // Other threads move data in and out of the memory at the same time.
                    let cloud = FRAMES[(thread + i) % NUM_FRAMES].upload(&frames.gpu);
                    let map = GpuVoxelMap::new(&cloud, 1.0);
                    let linear = linearize_batch(&mut factors, values);
                    assert_eq!(linear, one_by_one[thread * 10..][..10]);
                    assert!(overlap(&[(&map, Pose3::identity())], &cloud) == 1.0);
                }
            });
        }
    });
}

/// One launch only reaches one block of memory for the sources and one for the targets. This puts the
/// factors into several blocks.
#[test]
fn factors_in_several_blocks_of_memory() {
    let frames = GpuFrames::new();
    let (mut factors, values) = many_factors(&frames);
    let expected = linearize_batch(&mut factors, &values);
    // 48 bytes per point, so each of these fills more than half of a block of 64 MiB.
    let points = vec![Vector3::zeros(); 800_000];
    let covs = vec![Matrix3::identity(); points.len()];
    let filler = || GpuPointCloud::new(&frames.gpu, &points, &covs, None);
    let _fillers = [filler(), filler()];
    let clouds: Vec<_> = FRAMES.iter().map(|f| f.upload(&frames.gpu)).collect();

    for (case, factor) in cases("gpu").iter().zip(&mut factors).step_by(2) {
        let target = frames.map(case.target, case.resolution).clone();
        let keys = [factor.keys()[0], factor.keys()[1]];
        *factor = GpuVgicpFactor::binary(keys[0], keys[1], target, clouds[case.source].clone());
    }
    assert_eq!(linearize_batch(&mut factors, &values), expected);
}

/// Many poses in one launch, in several, and none: exactly the same as one call for each.
#[test]
fn overlaps_at_many_poses() {
    let frames = GpuFrames::new();
    let poses = |n: usize| {
        let pose = |i: usize| {
            let i = i as f64;
            let turn = Pose3::exp(&Vector6::new(0.01, -0.02, 0.2 * i, 0.0, 0.0, 0.0));
            // Up to 200 m away, where nothing overlaps
            Pose3::new(turn.rotation, Vector3::new(i, i.sin(), 0.1 * i.cos()))
        };
        (0..n).map(pose).collect::<Vec<_>>()
    };
    let gpu = &frames.gpu;
    let point = GpuPointCloud::new(gpu, &FRAMES[1].points[..1], &FRAMES[1].covs[..1], None);
    let clouds = [&*frames.clouds[1], &*frames.clouds[3], &point];
    for (cloud, resolution) in clouds.into_iter().zip([0.5, 1.0, 1.0]) {
        let map = &**frames.map(0, resolution);
        let one_by_one = poses(200);
        let one_by_one = one_by_one.iter().map(|t| overlap(&[(map, *t)], cloud));
        let one_by_one: Vec<f64> = one_by_one.collect();
        assert!(one_by_one.contains(&0.0) && one_by_one[0] > 0.0);
        for n in [0, 1, 63, 64, 65, 128, 200] {
            assert_eq!(overlaps(map, cloud, &poses(n)), one_by_one[..n]);
        }
    }
}

/// The points of a voxel are added in a random order.
#[test]
fn same_points_give_the_same_map() {
    let gpu = Gpu::new();
    let points = &FRAMES[0].points;
    let covs = &FRAMES[0].covs;
    let build = |resolution| {
        let cloud = GpuPointCloud::new(&gpu, points, covs, None);
        let mut voxels = GpuVoxelMap::new(&cloud, resolution).voxels();
        voxels.sort_by_key(|v| <[i32; 3]>::from(v.coord));
        voxels
    };
    for resolution in [0.5, 4.0] {
        let first = build(resolution);
        for _ in 0..5 {
            assert!(build(resolution) == first);
        }
    }
}

/// A dense map with 1.5 million points in 1 million voxels, 70 times more than a frame.
#[test]
fn large_map_keeps_all_points() {
    let gpu = Gpu::new();
    // Weyl sequence: evenly spread, and no two points are close to each other.
    let coordinate = |i: usize, step: f64, size: f64| ((i as f64 * step).fract() - 0.5) * size;
    let points: Vec<Vector3<f64>> = (0..1_500_000)
        .map(|i| {
            Vector3::new(
                coordinate(i, 0.819_172_513_396_164_4, 150.0),
                coordinate(i, 0.671_043_606_703_789_3, 150.0),
                coordinate(i, 0.549_700_477_901_970_3, 10.0),
            )
        })
        .map(|p| p.map(|x| f64::from(x as f32)))
        .collect();
    let covs = vec![Matrix3::identity(); points.len()];
    let cloud = GpuPointCloud::new(&gpu, &points, &covs, None);
    let map = GpuVoxelMap::new(&cloud, 0.5);

    let mut expected = GaussianVoxelMap::new(0.5);
    expected.insert(&points, &covs);
    println!("{} voxels", map.len());
    assert_eq!(map.len(), expected.voxels().len());
    let voxels = map.voxels();
    assert_eq!(
        voxels.iter().map(|v| v.num_points).sum::<usize>(),
        points.len()
    );
    let voxels: HashMap<_, _> = voxels.iter().map(|v| (v.coord, v)).collect();
    for e in expected.voxels() {
        let voxel = voxels[&e.coord];
        assert_eq!(voxel.num_points, e.num_points);
        assert!((voxel.mean - e.mean).amax() < 3e-5);
    }
    assert_eq!(overlap(&[(&map, Pose3::identity())], &cloud), 1.0);
}

#[test]
#[should_panic(expected = "no normals")]
fn surface_validation_needs_normals() {
    let gpu = Gpu::new();
    let cloud = GpuPointCloud::new(&gpu, &[Vector3::zeros()], &[Matrix3::identity()], None);
    let cloud = Arc::new(cloud);
    let map = Arc::new(GpuVoxelMap::new(&cloud, 1.0));
    GpuVgicpFactor::binary(0, 1, map, cloud).set_surface_validation(true);
}
