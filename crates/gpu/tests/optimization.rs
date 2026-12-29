//! The optimizers with GPU factors.

mod common;

use common::*;
use glim_golden::{load_f64, load_matrices, load_vectors};
use glim_gpu::GpuVgicpFactor;
use glim_graph::factors::Prior;
use glim_graph::{FactorGraph, Key, LevenbergMarquardt, NoiseModel, Values};
use glim_lie::Pose3;
use glim_smoother::{Isam2, Isam2Params, Isam2UpdateParams};
use nalgebra::Vector6;

fn load_poses(name: &str) -> Vec<Pose3> {
    let matrices = load_matrices::<4, 4>(&format!("graph/registration/{name}.npy"));
    matrices.iter().map(Pose3::from_matrix).collect()
}

/// The factors between frame `source` and all earlier ones.
fn factors_to_earlier_frames(frames: &GpuFrames, source: usize) -> FactorGraph {
    let mut graph = FactorGraph::new();
    for target in 0..source {
        graph.add(GpuVgicpFactor::binary(
            target as Key,
            source as Key,
            frames.map(target, 1.0).clone(),
            frames.clouds[source].clone(),
        ));
    }
    graph
}

fn pose_errors(result: &Values, expected: &[Pose3]) -> f64 {
    let errors = (0..).zip(expected).map(|(key, expected)| {
        let difference = expected.local_coordinates(result.pose3(key));
        difference.amax()
    });
    errors.fold(0.0, f64::max)
}

/// The same problem as in glim-graph/tests/golden_registration.rs, where C++ and the CPU crate agree
/// to 14 digits. The optimizer has to take the same steps, and to end at the same poses.
///
/// Close to the minimum a step changes the cost by less than the rounding error of the f32 sums, and
/// it is a matter of luck if the step is accepted. Here this begins with step 8 of 11. The poses are
/// 3e-5 away from the ones of C++ if the last steps are rejected, and less than 1e-6 otherwise.
#[test]
fn levenberg_marquardt() {
    let frames = GpuFrames::new();
    let initial = load_poses("initial_poses");
    let mut graph = FactorGraph::new();
    let noise = NoiseModel::isotropic_precision(6, 1e6);
    graph.add(Prior::new(0, initial[0], noise));
    let mut values = Values::new();
    for (i, &pose) in initial.iter().enumerate() {
        values.insert(i as Key, pose);
        for factor in factors_to_earlier_frames(&frames, i).into_factors() {
            graph.add_boxed(factor);
        }
    }

    let mut log = Vec::new();
    let mut optimizer = LevenbergMarquardt {
        status_callback: Some(Box::new(|status, _| log.push(*status))),
        ..Default::default()
    };
    let result = optimizer.optimize(&mut graph, values);
    drop(optimizer);

    let expected = load_vectors::<6>("graph/registration/lm_default_log.npy");
    let significant = |row: &&Vector6<f64>| row[3] > 1e-6 * row[2];
    let expected: Vec<_> = expected.iter().take_while(significant).collect();
    assert_eq!(expected.len(), 8);
    let mut costs = Errors::new("cost per step", 1e-5, 1e-5);
    for (status, expected) in log.iter().zip(expected) {
        assert_eq!(status.iterations as f64, expected[0]);
        assert_eq!(status.total_inner_iterations as f64, expected[1]);
        costs.push((status.error / expected[2] - 1.0).abs());
    }
    let mut poses = Errors::new("poses [rad, m]", 5e-5, 5e-5);
    poses.push(pose_errors(&result, &load_poses("lm_default_poses")));
    let mut cost = Errors::new("final cost", 1e-5, 1e-5);
    let expected = load_f64("graph/registration/lm_default_final_error.npy").data[0];
    cost.push((graph.error(&result) / expected - 1.0).abs());
    check_all([&mut costs, &mut poses, &mut cost]);
}

/// Adds one frame after the other. After some updates without input, every variable is at its
/// optimum, which is the one of Levenberg-Marquardt.
#[test]
fn isam2() {
    let frames = GpuFrames::new();
    let initial = load_poses("initial_poses");
    let mut isam = Isam2::new(Isam2Params {
        relinearize_threshold: 0.0,
        relinearize_skip: 1,
    });
    for (i, &pose) in initial.iter().enumerate() {
        let mut graph = factors_to_earlier_frames(&frames, i);
        if i == 0 {
            let noise = NoiseModel::isotropic_precision(6, 1e6);
            graph.add(Prior::new(0, pose, noise));
        }
        let mut values = Values::new();
        values.insert(i as Key, pose);
        isam.update(graph, values, &Isam2UpdateParams::default())
            .unwrap();
    }
    for _ in 0..10 {
        isam.update(
            FactorGraph::new(),
            Values::new(),
            &Isam2UpdateParams::default(),
        )
        .unwrap();
    }
    let mut poses = Errors::new("poses [rad, m]", 1e-5, 1e-5);
    let estimate = isam.calculate_estimate().unwrap();
    poses.push(pose_errors(&estimate, &load_poses("lm_default_poses")));
    check_all([&mut poses]);
}
