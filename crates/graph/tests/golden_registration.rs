//! Aligns five KITTI submaps with VGICP factors between all pairs and compares with
//! `golden/data/graph/registration`. The factors deliver Hessians and change their correspondences
//! in every iteration.

mod common;

use std::sync::Arc;

use common::{check, check_log};
use glim_golden::{load_f64, load_matrices, load_vectors};
use glim_graph::factors::Prior;
use glim_graph::{
    Factor, FactorGraph, GaussianFactor, HessianFactor, Key, LevenbergMarquardt, NoiseModel, Values,
};
use glim_lie::Pose3;
use glim_points::{GaussianVoxelMap, VgicpFactor};
use nalgebra::{IsometryMatrix3, Matrix3, Rotation3, SMatrix, SVector, Vector3};

struct Submap {
    points: Vec<Vector3<f64>>,
    covs: Vec<Matrix3<f64>>,
    voxelmap: GaussianVoxelMap,
}

/// `gtsam_points::IntegratedVGICPFactor` between two poses.
#[derive(Clone)]
struct Vgicp {
    keys: [Key; 2],
    target: Arc<Submap>,
    source: Arc<Submap>,
    /// Relative pose at the last linearization, which determines the correspondences.
    linearization_point: Option<IsometryMatrix3<f64>>,
}

impl Vgicp {
    /// `T_target⁻¹ T_source`
    fn relative_pose(&self, values: &Values) -> IsometryMatrix3<f64> {
        let [target, source] = self.keys.map(|key| values.pose3(key));
        let relative = target.between(source);
        IsometryMatrix3::from_parts(
            relative.translation.into(),
            Rotation3::from_matrix_unchecked(relative.rotation),
        )
    }

    fn at(&self, t_target_source: IsometryMatrix3<f64>) -> VgicpFactor<'_> {
        VgicpFactor {
            target: &self.target.voxelmap,
            source_points: &self.source.points,
            source_covs: &self.source.covs,
            t_target_source,
        }
    }
}

impl Factor for Vgicp {
    fn keys(&self) -> &[Key] {
        &self.keys
    }

    /// Without the factor ½, like in C++.
    fn error(&self, values: &Values) -> f64 {
        let pose = self.relative_pose(values);
        self.at(self.linearization_point.unwrap_or(pose))
            .error_at(&pose)
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        let pose = self.relative_pose(values);
        self.linearization_point = Some(pose);
        let l = self.at(pose).linearize();

        let mut hessian = SMatrix::<f64, 12, 12>::zeros();
        hessian.fixed_view_mut::<6, 6>(0, 0).copy_from(&l.h_tt);
        hessian.fixed_view_mut::<6, 6>(0, 6).copy_from(&l.h_ts);
        hessian.fixed_view_mut::<6, 6>(6, 0).tr_copy_from(&l.h_ts);
        hessian.fixed_view_mut::<6, 6>(6, 6).copy_from(&l.h_ss);
        let mut linear = SVector::<f64, 12>::zeros();
        linear.fixed_rows_mut::<6>(0).copy_from(&-l.b_t);
        linear.fixed_rows_mut::<6>(6).copy_from(&-l.b_s);
        let variables = self.keys.map(|key| (key, 6));
        HessianFactor::new(&variables, hessian.as_view(), linear.as_view(), l.error).into()
    }
}

fn load_poses(name: &str) -> Vec<Pose3> {
    let matrices = load_matrices::<4, 4>(&format!("graph/registration/{name}.npy"));
    matrices.iter().map(Pose3::from_matrix).collect()
}

#[test]
fn registration() {
    let submaps: Vec<Arc<Submap>> = (0..5)
        .map(|i| {
            let points = load_vectors(&format!("frames/{i:06}/points.npy"));
            let covs = load_matrices(&format!("frames/{i:06}/covs.npy"));
            let mut voxelmap = GaussianVoxelMap::new(1.0);
            voxelmap.insert(&points, &covs);
            Arc::new(Submap {
                points,
                covs,
                voxelmap,
            })
        })
        .collect();

    let mut initial = Values::new();
    for (key, pose) in (0..5).zip(load_poses("initial_poses")) {
        initial.insert(key, pose);
    }
    let mut graph = FactorGraph::new();
    let noise = NoiseModel::isotropic_precision(6, 1e6);
    graph.add(Prior::new(0, initial[0], noise));
    for i in 0..5 {
        for j in i + 1..5 {
            graph.add(Vgicp {
                keys: [i as Key, j as Key],
                target: submaps[i].clone(),
                source: submaps[j].clone(),
                linearization_point: None,
            });
        }
    }

    let mut log = Vec::new();
    let mut optimizer = LevenbergMarquardt {
        status_callback: Some(Box::new(|status, _| log.push(*status))),
        ..Default::default()
    };
    let result = optimizer.optimize(&mut graph, initial);
    drop(optimizer);

    let expected = load_vectors::<6>("graph/registration/lm_default_log.npy");
    check_log("registration", 5e-14, &log, &expected);
    // The correspondences are still the ones of the last iteration, as in C++.
    let final_error = load_f64("graph/registration/lm_default_final_error.npy").data[0];
    let error = (graph.error(&result) - final_error).abs() / final_error;
    check("registration final error", 1e-14, [error]);
    let poses = (0..5).zip(load_poses("lm_default_poses"));
    let poses = poses.map(|(key, e)| (result.pose3(key).to_matrix() - e.to_matrix()).amax());
    check("registration poses [rad, m]", 1e-13, poses);
}
