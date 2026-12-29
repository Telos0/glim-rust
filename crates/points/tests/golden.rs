//! Comparison with the values dumped from C++ (see golden/README.md).

mod common;

use common::*;
use glim_golden::{load_f64, load_i64, load_matrices, load_vectors};
use glim_points::{KdTree, VgicpFactor, estimate_covariances, find_neighbors, overlap};
use nalgebra::{Matrix3, Matrix6, Vector3, Vector6};

const K: usize = 10;
const RESOLUTIONS: [&str; 2] = ["0.5", "1.0"];

fn neighbor_indices(frame: usize) -> Vec<usize> {
    let indices = load_i64(&format!("frames/{frame:06}/knn_indices.npy"));
    assert_eq!(indices.shape[1], K);
    indices.data.iter().map(|&i| i as usize).collect()
}

#[test]
fn knn() {
    // Not zero because Eigen adds the squares of a Vector4d in the order (x² + z²) + (y² + w²).
    let mut sq_dist = Worst::new("knn sq_dist (relative)", 1e-15);
    for (i, frame) in FRAMES.iter().enumerate() {
        let expected_indices = neighbor_indices(i);
        let expected_sq_dists = load_f64(&format!("frames/{i:06}/knn_sq_dists.npy")).data;
        assert_eq!(find_neighbors(&frame.points, K), expected_indices);

        let tree = KdTree::new(&frame.points);
        for (j, point) in frame.points.iter().enumerate() {
            let neighbors = tree.knn_search(point, K);
            assert_eq!(neighbors.len(), K);
            for (n, neighbor) in neighbors.iter().enumerate() {
                assert_eq!(neighbor.index, expected_indices[j * K + n]);
                let expected = expected_sq_dists[j * K + n];
                // The distance of a point to itself is zero.
                sq_dist.update((neighbor.sq_dist - expected).abs() / expected.max(1e-12));
            }
        }
    }
    check_all(&[&sq_dist]);
}

#[test]
fn covariances() {
    // On x86-64 the normals are bitwise identical. On aarch64 the sin, cos and atan2 of glibc may
    // round differently in the last digit.
    let mut normal = Worst::new("normal", 1e-15);
    let mut cov = Worst::new("covariance", 1e-15);
    for (i, frame) in FRAMES.iter().enumerate() {
        let expected_normals: Vec<Vector3<f64>> =
            load_vectors(&format!("frames/{i:06}/normals.npy"));
        let (normals, covs) = estimate_covariances(&frame.points, &neighbor_indices(i));
        assert_eq!(normals.len(), expected_normals.len());
        assert_eq!(covs.len(), frame.covs.len());
        for j in 0..normals.len() {
            normal.update((normals[j] - expected_normals[j]).amax());
            cov.update((covs[j] - frame.covs[j]).amax());
        }
    }
    check_all(&[&normal, &cov]);
}

#[test]
fn voxelmaps() {
    // The same additions in the same order, so there is nothing to tolerate.
    let mut mean = Worst::new("voxel mean", 0.0);
    let mut cov = Worst::new("voxel covariance", 0.0);
    for i in 0..NUM_FRAMES {
        for resolution in RESOLUTIONS {
            let file = |name: &str| format!("frames/{i:06}/voxelmap_{resolution}/{name}.npy");
            let coords = load_i64(&file("coords")).data;
            let num_points = load_i64(&file("num_points")).data;
            let means: Vec<Vector3<f64>> = load_vectors(&file("means"));
            let covs: Vec<Matrix3<f64>> = load_matrices(&file("covs"));

            // The voxels are in the order of insertion on both sides.
            let map = voxelmap(i, resolution.parse().unwrap());
            assert_eq!(map.voxels().len(), num_points.len());
            for (j, voxel) in map.voxels().iter().enumerate() {
                assert_eq!(voxel.coord.map(i64::from).as_slice(), &coords[j * 3..][..3]);
                assert_eq!(voxel.num_points as i64, num_points[j]);
                assert_eq!(map.lookup(&voxel.coord), Some(voxel));
                mean.update((voxel.mean - means[j]).amax());
                cov.update((voxel.cov - covs[j]).amax());
            }
        }
    }
    check_all(&[&mean, &cov]);
}

#[test]
fn vgicp() {
    let matrices =
        |name: &str| -> Vec<Matrix6<f64>> { load_matrices(&format!("vgicp/cpu/{name}.npy")) };
    let vectors =
        |name: &str| -> Vec<Vector6<f64>> { load_vectors(&format!("vgicp/cpu/{name}.npy")) };
    let scalars = |name: &str| load_f64(&format!("vgicp/{name}.npy")).data;
    let (h_tt, h_ts, h_ss) = (matrices("h_tt"), matrices("h_ts"), matrices("h_ss"));
    let (b_t, b_s) = (vectors("b_t"), vectors("b_s"));
    let (error, eval_error) = (scalars("cpu/error"), scalars("cpu/eval_error"));
    let (num_inliers, overlaps) = (scalars("cpu/num_inliers"), scalars("overlap"));

    // C++ adds the points one after the other, Rust in chunks, so the sums round differently. b loses
    // about one more digit than H because its terms have both signs and largely cancel.
    let mut worst_h_tt = Worst::new("H_tt", 5e-14);
    let mut worst_h_ts = Worst::new("H_ts", 5e-14);
    let mut worst_h_ss = Worst::new("H_ss", 5e-14);
    let mut worst_b_t = Worst::new("b_t", 5e-13);
    let mut worst_b_s = Worst::new("b_s", 5e-13);
    let mut worst_error = Worst::new("error", 5e-14);
    let mut worst_eval_error = Worst::new("eval_error", 5e-14);

    for (n, case) in cases().iter().enumerate() {
        let target = voxelmap(case.target, case.resolution);
        let source = &FRAMES[case.source];
        let factor = VgicpFactor {
            target: &target,
            source_points: &source.points,
            source_covs: &source.covs,
            t_target_source: case.pose,
        };
        let actual = factor.linearize();

        worst_h_tt.update(relative_error(&actual.h_tt, &h_tt[n]));
        worst_h_ts.update(relative_error(&actual.h_ts, &h_ts[n]));
        worst_h_ss.update(relative_error(&actual.h_ss, &h_ss[n]));
        worst_b_t.update(relative_error(&actual.b_t, &b_t[n]));
        worst_b_s.update(relative_error(&actual.b_s, &b_s[n]));
        worst_error.update((actual.error / error[n] - 1.0).abs());
        worst_eval_error.update((factor.error_at(&case.eval_pose) / eval_error[n] - 1.0).abs());
        assert_eq!(actual.num_inliers as f64, num_inliers[n]);
        assert_eq!(overlap(&target, &source.points, &case.pose), overlaps[n]);
    }
    check_all(&[
        &worst_h_tt,
        &worst_h_ts,
        &worst_h_ss,
        &worst_b_t,
        &worst_b_s,
        &worst_error,
        &worst_eval_error,
    ]);
}
