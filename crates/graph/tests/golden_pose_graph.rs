//! Solves the pose graph of `golden/data/graph/pose_graph` and compares every step with GTSAM: 40
//! poses on two laps of a circle, connected by odometry and robust loop closures (some of them
//! outliers), and 40 velocities.

mod common;

use std::collections::BTreeSet;

use common::{check, check_log, relative_error};
use glim_golden::{load_f64, load_i64, load_matrices, load_vectors};
use glim_graph::factors::{Between, LinearDamping, RotateVector3};
use glim_graph::{
    FactorGraph, GaussianBayesNet, Key, LevenbergMarquardt, NoiseModel, Values, VectorValues,
    colamd,
};
use glim_lie::Pose3;
use nalgebra::{DMatrix, DVector, Vector3};

const N: u64 = 40;

fn path(name: &str) -> String {
    format!("graph/pose_graph/{name}.npy")
}

fn load_poses(name: &str) -> Vec<Pose3> {
    let matrices = load_matrices::<4, 4>(&path(name));
    matrices.iter().map(Pose3::from_matrix).collect()
}

fn load_keys(name: &str) -> Vec<Key> {
    let keys = load_i64(&path(name)).data;
    keys.into_iter().map(|key| key as Key).collect()
}

fn load_scalar(name: &str) -> f64 {
    load_f64(&path(name)).data[0]
}

/// The factors in the same order as in `dump_pose_graph`.
fn graph() -> FactorGraph {
    let mut graph = FactorGraph::new();
    graph.add(LinearDamping::isotropic(0, 6, 1e10));
    let measured = load_poses("between_z");
    let robust = load_i64(&path("between_robust")).data;
    let keys = load_keys("between_i")
        .into_iter()
        .zip(load_keys("between_j"));
    for (((i, j), z), robust) in keys.zip(measured).zip(robust) {
        let noise = if robust == 1 {
            NoiseModel::isotropic_precision(6, 1e2).with_huber(1.0)
        } else {
            NoiseModel::isotropic_precision(6, 1e4)
        };
        graph.add(Between::new(i, j, z, noise));
    }
    let local_velocities = load_vectors::<3>(&path("local_velocity"));
    for (i, v) in (0..N).zip(local_velocities) {
        graph.add(RotateVector3::new(
            i,
            100 + i,
            v,
            NoiseModel::isotropic_precision(3, 1e3),
        ));
        if i > 0 {
            let noise = NoiseModel::isotropic_precision(3, 1.0);
            graph.add(Between::new(99 + i, 100 + i, Vector3::zeros(), noise));
        }
    }
    graph
}

fn initial_values(poses: &str) -> Values {
    let mut values = Values::new();
    for (i, pose) in (0..N).zip(load_poses(poses)) {
        values.insert(i, pose);
    }
    for (i, v) in (0..N).zip(load_vectors::<3>(&path("initial_velocities"))) {
        values.insert(100 + i, v);
    }
    values
}

fn eliminate(graph: &mut FactorGraph, values: &Values) -> GaussianBayesNet {
    let ordering = colamd(&graph.variable_index());
    let linear = graph.linearize(values);
    linear.eliminate_sequential(&ordering).unwrap()
}

/// Largest error of the matrix `m`, where element `(i, j)` is measured in units of
/// `sqrt(e_ii e_jj)`. The diagonal elements differ by ten orders of magnitude.
fn scaled_error(m: &DMatrix<f64>, e: &DMatrix<f64>) -> f64 {
    let scale = e.diagonal().map(f64::sqrt);
    let scaled = (m - e).component_div(&(&scale * scale.transpose()));
    assert!(scaled.iter().all(|v| v.is_finite()));
    scaled.amax()
}

#[test]
fn ordering_and_linear_system() {
    let mut graph = graph();
    let values = initial_values("initial_poses");
    assert_eq!(
        colamd(&graph.variable_index()),
        load_keys("ordering_colamd")
    );

    let error = load_scalar("initial_error");
    check(
        "initial error",
        2e-15,
        [(graph.error(&values) - error).abs() / error],
    );

    let dense = graph.linearize(&values).to_dense();
    let hessian = DMatrix::from_row_slice(360, 360, &load_f64(&path("hessian")).data);
    let rhs = DVector::from_vec(load_f64(&path("hessian_rhs")).data);
    check(
        "H (scaled)",
        2e-15,
        [scaled_error(&dense.hessian().into(), &hessian)],
    );
    check(
        "b",
        5e-15,
        [relative_error(dense.linear().as_view(), rhs.as_view())],
    );
}

#[test]
fn elimination() {
    let mut graph = graph();
    let bayes_net = eliminate(&mut graph, &initial_values("initial_poses"));

    // GTSAM eliminates one branch of the elimination tree after the other, not in the order of the
    // list, and the file does not tell which variable a conditional belongs to. So look for the most
    // similar one with the same parents, and check that none is used twice.
    let parents = load_keys("conditional_parents");
    let parent_offsets = load_i64(&path("conditional_parent_offsets")).data;
    let matrices = load_f64(&path("conditional_matrices")).data;
    let matrix_offsets = load_i64(&path("conditional_matrix_offsets")).data;
    let mut matched = BTreeSet::new();
    let mut r_and_s = Vec::new();
    let mut d = Vec::new();
    for (offsets, matrix) in parent_offsets.windows(2).zip(matrix_offsets.windows(2)) {
        let parents = &parents[offsets[0] as usize..offsets[1] as usize];
        let matrix = &matrices[matrix[0] as usize..matrix[1] as usize];
        let candidates = bayes_net
            .conditionals
            .iter()
            .filter(|c| c.parents() == parents && c.augmented_jacobian().len() == matrix.len());
        let errors = candidates.map(|c| {
            let actual = c.augmented_jacobian();
            let expected = DMatrix::from_row_slice(actual.nrows(), actual.ncols(), matrix);
            let n = actual.ncols() - 1;
            let error = |start: usize, n: usize| {
                relative_error(actual.columns(start, n), expected.columns(start, n))
            };
            (error(0, n), error(n, 1), c.frontals()[0])
        });
        let best = errors.min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
        r_and_s.push(best.0);
        d.push(best.1);
        matched.insert(best.2);
    }
    assert_eq!(matched.len(), bayes_net.conditionals.len());
    check("conditionals [R S]", 1e-12, r_and_s);
    check("conditionals d", 5e-12, d);

    let expected = load_scalar("bayes_net_log_determinant");
    let error = (bayes_net.log_determinant() - expected).abs() / expected.abs();
    check("log determinant", 2e-15, [error]);

    // Sorted by key, like the C++ vector.
    let stack = |x: &VectorValues| {
        let elements = x.values().flat_map(|v| v.iter().copied());
        DVector::from_iterator(360, elements)
    };
    let delta = stack(&bayes_net.solve().unwrap());
    for name in ["delta_sequential", "delta_multifrontal"] {
        let expected = DVector::from_vec(load_f64(&path(name)).data);
        check(
            name,
            2e-12,
            [relative_error(delta.as_view(), expected.as_view())],
        );
    }
}

/// Runs the optimizer and compares the log and the final poses with the files `lm_<name>_*`.
fn optimize(
    name: &str,
    initial: &str,
    settings: LevenbergMarquardt<'static>,
    tolerances: Tolerances,
) -> Values {
    let mut log = Vec::new();
    let mut optimizer: LevenbergMarquardt = settings;
    optimizer.status_callback = Some(Box::new(|s, _| log.push(*s)));
    let mut graph = graph();
    let result = optimizer.optimize(&mut graph, initial_values(initial));
    drop(optimizer);

    let expected = load_vectors::<6>(&path(&format!("lm_{name}_log")));
    check_log(&format!("lm_{name}"), tolerances.error, &log, &expected);
    let final_error = load_scalar(&format!("lm_{name}_final_error"));
    let error = (graph.error(&result) - final_error).abs() / final_error;
    check(&format!("lm_{name} final error"), tolerances.error, [error]);
    let poses = (0..N).zip(load_poses(&format!("lm_{name}_poses")));
    let poses = poses.map(|(i, e)| (result.pose3(i).to_matrix() - e.to_matrix()).amax());
    check(&format!("lm_{name} poses [rad, m]"), tolerances.pose, poses);
    result
}

struct Tolerances {
    /// Relative.
    error: f64,
    /// Absolute.
    pose: f64,
}

#[test]
fn lm_default() {
    let tolerances = Tolerances {
        error: 5e-12,
        pose: 2e-13,
    };
    let result = optimize(
        "default",
        "initial_poses",
        LevenbergMarquardt::default(),
        tolerances,
    );
    let velocities = load_vectors::<3>(&path("lm_default_velocities"));
    let velocities = (0..N).zip(&velocities);
    let velocities = velocities.map(|(i, e)| (result.vector3(100 + i) - e).amax());
    check("lm_default velocities [m/s]", 5e-14, velocities);

    let bayes_net = eliminate(&mut graph(), &result);
    let covariances = load_matrices::<6, 6>(&path("marginal_covariances"));
    let errors = (0..N).zip(&covariances).map(|(i, expected)| {
        let expected = DMatrix::from_column_slice(6, 6, expected.as_slice());
        scaled_error(&bayes_net.marginal_covariance(i), &expected)
    });
    check("marginal covariances (scaled)", 1e-11, errors);
}

#[test]
fn lm_diagonal() {
    let optimizer = LevenbergMarquardt {
        diagonal_damping: true,
        ..Default::default()
    };
    let tolerances = Tolerances {
        error: 1e-12,
        pose: 2e-13,
    };
    optimize("diagonal", "initial_poses", optimizer, tolerances);
}

#[test]
fn lm_lambda1e3_iter10() {
    let optimizer = LevenbergMarquardt {
        initial_lambda: 1e3,
        max_iterations: 10,
        ..Default::default()
    };
    let tolerances = Tolerances {
        error: 5e-14,
        pose: 1e-13,
    };
    optimize("lambda1e3_iter10", "initial_poses", optimizer, tolerances);
}

/// From far away, the optimizer takes the same 34 steps with the same `λ`, but the costs agree to
/// fewer digits (3.6e-10) than in the other runs. This is amplified rounding, not a different
/// algorithm: changing the initial poses by one unit in the last place changes the costs of this
/// implementation by up to 2.4e-10 and the final poses by 1.2e-11. The deviation peaks in iterations
/// 6 to 8, where the cost drops by a factor of 365, and is down to 1e-14 at the end.
#[test]
fn lm_far() {
    let tolerances = Tolerances {
        error: 1e-9,
        pose: 5e-11,
    };
    optimize(
        "far",
        "far_initial_poses",
        LevenbergMarquardt::default(),
        tolerances,
    );
}
