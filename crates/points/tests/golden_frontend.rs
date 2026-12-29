//! iVox and GICP, compared with `golden/data/frontend` from C++. The sampling is tested in
//! `glim-preprocess`.

#[allow(dead_code)]
mod common;

use common::*;
use glim_golden::{load_f64, load_i64, load_matrices, load_vectors};
use glim_points::{GicpCorrespondences, IVox};
use nalgebra::{IsometryMatrix3, Matrix4, Matrix6, Rotation3, Vector6};

fn load_poses(name: &str) -> Vec<IsometryMatrix3<f64>> {
    let isometry = |m: &Matrix4<f64>| {
        IsometryMatrix3::from_parts(
            m.fixed_view::<3, 1>(0, 3).into_owned().into(),
            Rotation3::from_matrix_unchecked(m.fixed_view::<3, 3>(0, 0).into_owned()),
        )
    };
    let matrices = load_matrices::<4, 4>(&format!("frontend/{name}.npy"));
    matrices.iter().map(isometry).collect()
}

#[test]
fn ivox() {
    let poses = load_poses("ivox/poses");
    // T p is added up in another order, and the points are up to 170 m away.
    let mut point_error = Worst::new("ivox point [m]", 5e-14);
    let mut cov_error = Worst::new("ivox covariance", 1e-15);
    let mut sq_dist_error = Worst::new("ivox knn sq_dist", 1e-15);

    for setting in 0..4 {
        let file = |name: &str| format!("frontend/ivox/{setting}/{name}.npy");
        let settings = load_f64(&file("settings")).data;
        let mut ivox = IVox::new(
            settings[0],
            settings[1],
            settings[2] as usize,
            settings[3] == 7.0,
        );
        for (i, expected) in load_i64(&file("num_voxels")).data.iter().enumerate() {
            let (pose, frame) = (&poses[i], &FRAMES[i % NUM_FRAMES]);
            let r = pose.rotation.matrix();
            let points = frame.points.iter().step_by(5);
            let points: Vec<_> = points.map(|p| r * p + pose.translation.vector).collect();
            let covs = frame.covs.iter().step_by(5);
            let covs: Vec<_> = covs.map(|c| r * c * r.transpose()).collect();
            ivox.insert(&points, &covs);
            assert_eq!(ivox.voxels().len() as i64, *expected, "insertion {i}");
        }

        let coords = load_i64(&file("coords")).data;
        let last_used = load_i64(&file("lru")).data;
        let num_points = load_i64(&file("num_points")).data;
        let mut points = load_vectors::<3>(&file("points")).into_iter();
        let mut covs = load_matrices::<3, 3>(&file("covs")).into_iter();
        for (i, voxel) in ivox.voxels().iter().enumerate() {
            assert_eq!(voxel.coord.map(i64::from).as_slice(), &coords[i * 3..][..3]);
            assert_eq!(voxel.last_used as i64, last_used[i]);
            assert_eq!(voxel.points.len() as i64, num_points[i]);
            for (point, cov) in voxel.points.iter().zip(&voxel.covs) {
                point_error.update((point - points.next().unwrap()).amax());
                cov_error.update((cov - covs.next().unwrap()).amax());
            }
        }

        let indices = load_i64(&file("knn_indices")).data;
        let sq_dists = load_f64(&file("knn_sq_dists")).data;
        let num_found = load_i64(&file("knn_num_found")).data;
        for (i, query) in load_vectors::<3>(&file("queries")).iter().enumerate() {
            let neighbors = ivox.knn_search(query, 5, 1.0);
            assert_eq!(neighbors.len() as i64, num_found[i]);
            for (j, neighbor) in neighbors.iter().enumerate() {
                assert_eq!(neighbor.index as i64, indices[i * 5 + j]);
                sq_dist_error.update((neighbor.sq_dist - sq_dists[i * 5 + j]).abs());
            }
        }
    }
    check_all(&[&point_error, &cov_error, &sq_dist_error]);
}

#[test]
fn gicp() {
    let matrices =
        |name: &str| -> Vec<Matrix6<f64>> { load_matrices(&format!("frontend/gicp/{name}.npy")) };
    let vectors =
        |name: &str| -> Vec<Vector6<f64>> { load_vectors(&format!("frontend/gicp/{name}.npy")) };
    let scalars = |name: &str| load_f64(&format!("frontend/gicp/{name}.npy")).data;
    let (h_tt, h_ts, h_ss) = (matrices("h_tt"), matrices("h_ts"), matrices("h_ss"));
    let (b_t, b_s) = (vectors("b_t"), vectors("b_s"));
    let (error, eval_error) = (scalars("error"), scalars("eval_error"));
    let num_inliers = load_i64("frontend/gicp/num_inliers.npy").data;
    let max_distance = scalars("max_distance");
    let (poses, eval_poses) = (load_poses("gicp/pose"), load_poses("gicp/eval_pose"));
    let cases = load_i64("frontend/gicp/neighbor_voxels_target_source.npy").data;

    // As for VGICP, C++ adds up the points in another order.
    let mut worst_h_tt = Worst::new("H_tt", 5e-14);
    let mut worst_h_ts = Worst::new("H_ts", 5e-14);
    let mut worst_h_ss = Worst::new("H_ss", 5e-14);
    let mut worst_b_t = Worst::new("b_t", 5e-13);
    let mut worst_b_s = Worst::new("b_s", 5e-13);
    let mut worst_error = Worst::new("error", 5e-14);
    let mut worst_eval_error = Worst::new("eval_error", 5e-14);

    assert_eq!(cases.len(), 60 * 3);
    for (n, case) in cases.chunks(3).enumerate() {
        let (target, source) = (&FRAMES[case[1] as usize], &FRAMES[case[2] as usize]);
        let mut ivox = IVox::new(1.0, 0.1, 10, case[0] == 7);
        ivox.insert(&target.points, &target.covs);
        let (points, covs) = (&source.points, &source.covs);
        let correspondences =
            GicpCorrespondences::find(&ivox, points, covs, max_distance[n], &poses[n]);
        let actual = correspondences.linearize(points, &poses[n]);

        assert_eq!(actual.num_inliers as i64, num_inliers[n]);
        worst_h_tt.update(relative_error(&actual.h_tt, &h_tt[n]));
        worst_h_ts.update(relative_error(&actual.h_ts, &h_ts[n]));
        worst_h_ss.update(relative_error(&actual.h_ss, &h_ss[n]));
        worst_b_t.update(relative_error(&actual.b_t, &b_t[n]));
        worst_b_s.update(relative_error(&actual.b_s, &b_s[n]));
        worst_error.update((actual.error / error[n] - 1.0).abs());
        let e = correspondences.error(points, &poses[n]);
        worst_error.update((e / error[n] - 1.0).abs());
        let e = correspondences.error(points, &eval_poses[n]);
        worst_eval_error.update((e / eval_error[n] - 1.0).abs());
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
