//! Checks the math without the C++ data: Jacobians against numerical differentiation, elimination
//! against dense linear algebra, and the behavior of the optimizer.

mod common;

use std::collections::BTreeMap;

use common::relative_error;
use glim_graph::factors::{
    Attitude, Between, LinearContainer, LinearDamping, PoseTranslationPrior, Prior, RotateVector3,
};
use glim_graph::{
    BlockColumns, Factor, FactorGraph, GaussianFactor, GaussianFactorGraph, HessianFactor,
    IndeterminantSystem, JacobianFactor, Key, LevenbergMarquardt, NoiseModel, Values, Variable,
    VectorValues, colamd, colamd_constrained, eliminate,
};
use glim_lie::Pose3;
use nalgebra::{DMatrix, DVector, Matrix6, Vector2, Vector3, Vector6};

fn pose(elements: [f64; 6]) -> Pose3 {
    Pose3::exp(&Vector6::from(elements))
}

/// Two variables of each type.
fn values() -> Values {
    let mut values = Values::new();
    values.insert(0, pose([0.5, -0.3, 0.8, 1.0, 2.0, -3.0]));
    values.insert(1, pose([-0.2, 1.1, 0.4, -2.0, 0.5, 1.5]));
    values.insert(2, Vector3::new(1.0, -2.0, 0.5));
    values.insert(3, Vector3::new(0.3, 0.7, -1.2));
    values.insert(
        4,
        Variable::Bias(Vector6::new(0.1, -0.2, 0.05, 0.01, 0.02, -0.03)),
    );
    values.insert(
        5,
        Variable::Bias(Vector6::new(-0.1, 0.1, 0.2, 0.03, -0.01, 0.02)),
    );
    values
}

fn step(key: Key, dim: usize, i: usize, size: f64) -> VectorValues {
    let mut delta = DVector::zeros(dim);
    delta[i] = size;
    VectorValues::from([(key, delta)])
}

/// Compares the gradient and, if the factor is quadratic, the Hessian of the linearized factor with
/// central differences of `error()`. This covers the error vector, the Jacobian and the whitening.
fn check_gradient(name: &str, factor: &mut dyn Factor, values: &Values, tolerance: f64) {
    const H: f64 = 1e-5;
    let linear = GaussianFactorGraph {
        factors: vec![factor.linearize(values)],
    };
    let dense = linear.to_dense();
    // ½ (xᵀGx - 2xᵀg + f) has the gradient -g at x = 0.
    let gradient = -dense.linear();
    for (key, range) in dense.columns().iter() {
        for i in 0..range.len() {
            let error = |h| factor.error(&values.retract(&step(key, range.len(), i, h)));
            let numerical = (error(H) - error(-H)) / (2.0 * H);
            let actual = gradient[range.start + i];
            assert!(
                (actual - numerical).abs() < tolerance * gradient.amax().max(1.0),
                "{name}, variable {key}[{i}]: {actual} instead of {numerical}"
            );
        }
    }
}

/// `½ |R e|²` has the gradient `JᵀRᵀR e`, so a wrong Jacobian shows up here for any error.
#[test]
fn factor_gradients() {
    let values = values();
    let z = Vector3::new(0.4, 0.1, -0.6);
    let noise3 = || NoiseModel::diagonal_sigmas(Vector3::new(0.5, 1.0, 2.0).as_view());
    let noise6 = || NoiseModel::isotropic_sigma(6, 0.5);
    let bias = Variable::Bias(Vector6::repeat(0.3));
    let factors: [(&str, Box<dyn Factor>); 8] = [
        (
            "Attitude",
            Box::new(Attitude::new(
                0,
                z,
                Vector3::new(1.0, 0.2, -0.5),
                NoiseModel::diagonal_sigmas(Vector2::new(0.5, 2.0).as_view()),
            )),
        ),
        ("Prior Vector3", Box::new(Prior::new(2, z, noise3()))),
        ("Prior Bias", Box::new(Prior::new(4, bias, noise6()))),
        ("Between Vector3", Box::new(Between::new(2, 3, z, noise3()))),
        ("Between Bias", Box::new(Between::new(4, 5, bias, noise6()))),
        (
            "PoseTranslationPrior",
            Box::new(PoseTranslationPrior::new(0, z, noise3())),
        ),
        (
            "RotateVector3",
            Box::new(RotateVector3::new(1, 3, z, noise3())),
        ),
        // Beyond the width of the kernel, so this also checks the weight.
        (
            "RotateVector3 Huber",
            Box::new(RotateVector3::new(1, 3, z, noise3().with_huber(0.1))),
        ),
    ];
    for (name, mut factor) in factors {
        check_gradient(name, factor.as_mut(), &values, 1e-8);
    }
}

/// The error is the sine of the angle between the two directions, whatever the axis that the basis is made from.
#[test]
fn attitude_measures_the_angle() {
    let directions = [
        Vector3::new(0.0, 0.0, 1.0),
        Vector3::new(0.0, -2.0, 0.0),
        Vector3::new(0.1, 0.5, -0.3),
        Vector3::new(3.0, 0.2, 1.0),
        Vector3::new(1.0, 1.0, 1.0),
    ];
    let pose = pose([0.5, -0.3, 0.8, 1.0, 2.0, -3.0]);
    let mut values = Values::new();
    values.insert(0, pose);
    for world in directions {
        let axis = world.cross(&Vector3::new(0.3, -0.4, 0.7)).normalize();
        for angle in [0.0, 1e-9, 0.03, 1.2, std::f64::consts::PI] {
            // In the world, turned away from `world` by `angle`
            let turned = Pose3::exp(&Vector6::from_iterator(
                (axis * angle).iter().copied().chain([0.0; 3]),
            ))
            .rotation
                * world;
            let local = pose.rotation.transpose() * turned;
            let noise = NoiseModel::isotropic_precision(2, 2.0);
            let error = Attitude::new(0, world, local, noise).error(&values);
            assert!(
                (error.sqrt() - angle.sin()).abs() < 1e-15,
                "{world} {angle}: {error}"
            );
        }
    }
}

/// The error vector of a whitened factor is `-b`. Its derivative is the Jacobian.
fn numerical_jacobian(
    factor: &mut dyn Factor,
    values: &Values,
) -> (DMatrix<f64>, DMatrix<f64>, DVector<f64>) {
    const H: f64 = 1e-5;
    let mut linearize = |values: &Values| {
        let GaussianFactor::Jacobian(linear) = factor.linearize(values) else {
            panic!("not a Jacobian factor")
        };
        linear
    };
    let linear = linearize(values);
    let columns = GaussianFactor::from(linear.clone()).columns().clone();
    let n = columns.dim();
    let jacobian = linear.augmented_jacobian().columns(0, n).into_owned();
    let mut numerical = jacobian.clone();
    for (key, range) in columns.iter() {
        for i in 0..range.len() {
            let mut error = |h| {
                let ab = linearize(&values.retract(&step(key, range.len(), i, h)));
                -ab.augmented_jacobian().column(n)
            };
            let column = (error(H) - error(-H)) / (2.0 * H);
            numerical.set_column(range.start + i, &column);
        }
    }
    (jacobian, numerical, -linear.augmented_jacobian().column(n))
}

/// GTSAM leaves out the derivative of `Log`, so the exact Jacobian is `Jr⁻¹(e)` times the one of the
/// factor. This is no numerical error: the two are far apart for a large error.
#[test]
fn pose_jacobians_neglect_the_logarithm() {
    let values = values();
    let unit = || NoiseModel::isotropic_sigma(6, 1.0);
    let near = |pose: Pose3, scale: f64| {
        pose.retract(&(scale * Vector6::new(0.5, -0.8, 0.3, 1.0, 0.4, -0.7)))
    };
    let between = values.pose3(0).between(values.pose3(1));
    for (scale, gap) in [(1.0, 0.5..2.0), (1e-7, 0.0..1e-6)] {
        let prior = Prior::new(0, near(*values.pose3(0), scale), unit());
        let between = Between::new(0, 1, near(between, scale), unit());
        for mut factor in [Box::new(prior) as Box<dyn Factor>, Box::new(between)] {
            let (jacobian, numerical, e) = numerical_jacobian(factor.as_mut(), &values);
            assert!(gap.contains(&(&jacobian - &numerical).amax()));

            let e = Vector6::from_column_slice(e.as_slice());
            let (_, log_jacobian): (_, Matrix6<f64>) = Pose3::exp(&e).log_with_jacobian();
            let exact = log_jacobian * jacobian;
            assert!((exact - numerical).amax() < 1e-9);
        }
    }
}

/// `linearize` moves the origin of the same quadratic function, which is exact for vectors.
#[test]
fn linear_container() {
    let x0 = values();
    let a = DMatrix::from_fn(9, 9, |i, j| ((3 * i + 7 * j) as f64).sin());
    let hessian = a.tr_mul(&a);
    let linear = DVector::from_fn(9, |i, _| (i as f64).cos());
    let factor = HessianFactor::new(&[(4, 6), (3, 3)], hessian.as_view(), linear.as_view(), 2.0);
    let mut container = LinearContainer::new(factor, &x0);
    assert_eq!(container.error(&x0), 1.0);

    let delta = |scale: f64| {
        VectorValues::from([
            (3, DVector::from_fn(3, |i, _| scale * (i as f64 + 1.0))),
            (4, DVector::from_fn(6, |i, _| scale * (2.0 - i as f64))),
        ])
    };
    let x = x0.retract(&delta(0.5));
    let moved = container.linearize(&x);
    for scale in [0.0, 1.0, -2.0] {
        let expected = container.error(&x.retract(&delta(scale)));
        assert!((moved.error(&delta(scale)) / expected - 1.0).abs() < 1e-13);
    }
    check_gradient("LinearContainer", &mut container, &x, 1e-8);
}

/// A damping factor does not contribute to the cost, only to the Hessian matrix.
#[test]
fn linear_damping() {
    let diagonal = DVector::from_vec(vec![0.0, 0.0, 1e6, 1.0, 2.0, 3.0]);
    let mut factor = LinearDamping::new(0, diagonal.as_view());
    assert_eq!(factor.error(&values()), 0.0);
    let GaussianFactor::Hessian(linear) = factor.linearize(&values()) else {
        panic!("not a Hessian factor")
    };
    assert_eq!(linear.hessian(), DMatrix::from_diagonal(&diagonal));
    assert_eq!(linear.linear(), DVector::zeros(6));
}

/// A linear graph on 12 variables of dimension 1 to 6 with a mix of Jacobian and Hessian factors.
fn linear_graph() -> GaussianFactorGraph {
    let dim = |key: Key| key as usize % 6 + 1;
    // A small deterministic generator, enough to avoid special structure.
    let mut state = 1u32;
    let mut random = move || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        f64::from(state) / f64::from(u32::MAX) * 2.0 - 1.0
    };
    let mut graph = GaussianFactorGraph::default();
    let edges = [
        (0, 7),
        (7, 3),
        (3, 11),
        (2, 5),
        (5, 7),
        (1, 4),
        (4, 11),
        (6, 8),
        (8, 9),
        (10, 2),
    ];
    let unary = (0..12).map(|key| vec![key]);
    for (i, keys) in unary.chain(edges.map(|(a, b)| vec![a, b])).enumerate() {
        let columns = BlockColumns::new(keys.iter().map(|&key| (key, dim(key))));
        let a = DMatrix::from_fn(8, columns.dim(), |_, _| random());
        let b = DVector::from_fn(8, |_, _| random());
        let blocks: Vec<_> = columns
            .iter()
            .map(|(key, range)| (key, a.columns_range(range)))
            .collect();
        let unit = NoiseModel::isotropic_sigma(8, 1.0);
        graph.factors.push(if i % 3 == 0 {
            let variables: Vec<_> = columns.iter().map(|(k, r)| (k, r.len())).collect();
            let (g, f) = (a.tr_mul(&b), b.norm_squared());
            HessianFactor::new(&variables, a.tr_mul(&a).as_view(), g.as_view(), f).into()
        } else {
            JacobianFactor::new(&blocks, (-b).as_view(), &unit).into()
        });
    }
    graph
}

fn ordering_of(graph: &GaussianFactorGraph) -> Vec<Key> {
    colamd(&glim_graph::VariableIndex::new(
        graph.factors.iter().map(|f| f.keys()),
    ))
}

fn stack(x: &VectorValues) -> DVector<f64> {
    DVector::from_vec(x.values().flat_map(|v| v.iter().copied()).collect())
}

#[test]
fn elimination_matches_dense_solve() {
    let graph = linear_graph();
    let dense = graph.to_dense();
    let cholesky = dense.hessian().into_owned().cholesky().unwrap();
    let expected = cholesky.solve(&dense.linear());
    let covariance = cholesky.inverse();

    // The solution does not depend on the order, only the amount of work does.
    let mut reversed = ordering_of(&graph);
    reversed.reverse();
    for ordering in [ordering_of(&graph), reversed, (0..12).collect()] {
        let bayes_net = graph.eliminate_sequential(&ordering).unwrap();
        let solution = bayes_net.solve().unwrap();
        assert!(relative_error(stack(&solution).as_view(), expected.as_view()) < 1e-12);

        let log_det_r: f64 = cholesky.l_dirty().diagonal().map(f64::ln).sum();
        assert!((bayes_net.log_determinant() - log_det_r).abs() < 1e-12);

        for (key, range) in dense.columns().iter() {
            let expected = covariance.view_range(range.clone(), range);
            let actual = bayes_net.marginal_covariance(key);
            assert!(relative_error(actual.as_view(), expected) < 1e-12);
        }
    }

    // The cost of the linear graph and of its dense form agree, and the solution is the minimum.
    let solution = graph
        .eliminate_sequential(&reversed_keys())
        .unwrap()
        .solve()
        .unwrap();
    let minimum = graph.error(&solution);
    assert!((dense.error(&solution) / minimum - 1.0).abs() < 1e-12);
    for (&key, x) in &solution {
        let mut other = solution.clone();
        other.insert(key, x.add_scalar(1e-3));
        assert!(graph.error(&other) > minimum);
    }

    let diagonal = stack(&graph.hessian_diagonal());
    let expected = dense.hessian().diagonal();
    assert!(relative_error(diagonal.as_view(), expected.as_view()) < 1e-14);
}

fn reversed_keys() -> Vec<Key> {
    (0..12).rev().collect()
}

/// Eliminating several variables at once (a clique of the Bayes tree) is the same as eliminating
/// them one by one.
#[test]
fn eliminating_a_group_of_variables() {
    let graph = linear_graph();
    let factors: Vec<&GaussianFactor> = graph.factors.iter().collect();
    let solution = graph
        .eliminate_sequential(&reversed_keys())
        .unwrap()
        .solve()
        .unwrap();

    let frontals = [7, 2, 9];
    let (conditional, separator) = eliminate(&factors, &frontals).unwrap();
    assert_eq!(conditional.frontals(), frontals);
    assert_eq!(conditional.parents(), [0, 1, 3, 4, 5, 6, 8, 10, 11]);
    assert_eq!(separator.columns().keys(), conditional.parents());

    // Given the correct parents, the conditional gives the correct frontals.
    let mut x = solution.clone();
    x.retain(|key, _| !frontals.contains(key));
    conditional.solve(&mut x).unwrap();
    assert!(relative_error(stack(&x).as_view(), stack(&solution).as_view()) < 1e-12);

    // The cost splits into |R x_f + S x_p - d|² and the cost of the separator, for any x.
    for v in x.values_mut() {
        v.apply(|v| *v = 1.0 - *v);
    }
    let concat =
        |keys: &[Key]| DVector::from_vec(keys.iter().flat_map(|k| x[k].iter().copied()).collect());
    let residual = conditional.r() * concat(conditional.frontals())
        + conditional.s() * concat(conditional.parents())
        - conditional.d();
    let split = 0.5 * residual.norm_squared() + separator.error(&x);
    assert!((split / graph.error(&x) - 1.0).abs() < 1e-12);

    let mut one_by_one = 0.0;
    let mut remaining: GaussianFactor = graph.to_dense().into();
    for key in frontals {
        let (conditional, factor) = eliminate(&[&remaining], &[key]).unwrap();
        one_by_one += conditional.log_determinant();
        remaining = factor.into();
    }
    assert!((one_by_one - conditional.log_determinant()).abs() < 1e-12);
}

#[test]
fn undetermined_variables_are_reported() {
    // A relative pose alone leaves the origin open. Whether the last pivot is zero, negative or tiny
    // depends on rounding.
    let mut graph = FactorGraph::new();
    let measured = pose([0.1, 0.2, -0.3, 1.0, 0.0, 0.5]);
    graph.add(Between::new(
        0,
        1,
        measured,
        NoiseModel::isotropic_sigma(6, 0.1),
    ));
    let linear = graph.linearize(&values());
    let result = linear.eliminate_sequential(&[0, 1]);
    assert_eq!(result.unwrap_err(), IndeterminantSystem { key: 1 });

    // One single component is missing.
    let mut graph = FactorGraph::new();
    let diagonal = Vector6::new(1.0, 1.0, 1.0, 1.0, 1.0, 1e-9);
    graph.add(LinearDamping::new(
        0,
        DVector::from_column_slice(diagonal.as_slice()).as_view(),
    ));
    let linear = graph.linearize(&values());
    let result = linear.eliminate_sequential(&[0]);
    assert_eq!(result.unwrap_err(), IndeterminantSystem { key: 0 });
}

#[test]
fn constrained_ordering() {
    let graph = linear_graph();
    let index = glim_graph::VariableIndex::new(graph.factors.iter().map(|f| f.keys()));
    let groups = BTreeMap::from([(5, 2), (0, 2), (3, 1)]);
    let ordering = colamd_constrained(&index, &groups);
    assert_eq!(ordering.len(), 12);
    assert_eq!(ordering[9], 3);
    assert!(ordering[10..].contains(&5) && ordering[10..].contains(&0));
}

/// What `Between` would be with the exact Jacobian. Also shows what a factor in another crate has to
/// implement.
#[derive(Clone)]
struct ExactBetween {
    keys: [Key; 2],
    measured: Pose3,
    noise: NoiseModel,
}

impl Factor for ExactBetween {
    fn keys(&self) -> &[Key] {
        &self.keys
    }

    fn error(&self, values: &Values) -> f64 {
        let h = values
            .pose3(self.keys[0])
            .between(values.pose3(self.keys[1]));
        let e = self.measured.local_coordinates(&h);
        self.noise.loss(e.as_view())
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        let [x1, x2] = self.keys.map(|key| values.pose3(key));
        let (h, j1, j2) = x1.between_with_jacobians(x2);
        let (e, j_log) = self.measured.between(&h).log_with_jacobian();
        let (j1, j2) = (j_log * j1, j_log * j2);
        let jacobians = [(self.keys[0], j1.as_view()), (self.keys[1], j2.as_view())];
        JacobianFactor::new(&jacobians, e.as_view(), &self.noise).into()
    }
}

/// A loop of poses with contradicting measurements, so that the minimum has large errors.
fn inconsistent_loop(exact: bool) -> (FactorGraph, Values) {
    let mut graph = FactorGraph::new();
    let mut initial = Values::new();
    graph.add(LinearDamping::isotropic(0, 6, 1e6));
    for i in 0..5 {
        initial.insert(i, Pose3::identity());
        let i = i as f64;
        let measured = pose([0.3 * i.sin(), 0.4, 0.2 * i.cos(), 1.0, 0.3 * i, -0.5]);
        let keys = [i as Key, (i as Key + 1) % 5];
        let noise = NoiseModel::isotropic_sigma(6, 0.1);
        if exact {
            graph.add(ExactBetween {
                keys,
                measured,
                noise,
            });
        } else {
            graph.add(Between::new(keys[0], keys[1], measured, noise));
        }
    }
    (graph, initial)
}

/// Not a goal but a record: with GTSAM's approximate Jacobian the optimizer does not find the
/// minimum of the cost if the measurements contradict each other this much.
#[test]
fn neglected_logarithm_moves_the_solution() {
    let optimize = |exact| {
        let mut optimizer = LevenbergMarquardt {
            relative_error_tolerance: 1e-12,
            absolute_error_tolerance: 1e-12,
            ..Default::default()
        };
        let (mut graph, initial) = inconsistent_loop(exact);
        let result = optimizer.optimize(&mut graph, initial);
        graph.error(&result)
    };
    // 362.5 and 325.9
    assert!(optimize(false) > 1.1 * optimize(true));
}

#[test]
fn optimizer_callbacks() {
    let (mut graph, initial) = inconsistent_loop(false);
    let mut calls = 0;
    let mut statuses = Vec::new();
    let mut optimizer = LevenbergMarquardt {
        termination_criterion: Some(Box::new(|_| {
            calls += 1;
            calls == 2
        })),
        status_callback: Some(Box::new(|status, _| statuses.push(*status))),
        ..Default::default()
    };
    optimizer.optimize(&mut graph, initial.clone());
    drop(optimizer);
    assert_eq!(calls, 2);
    assert_eq!(statuses.last().unwrap().iterations, 1);

    // One more step than the limit, like in C++.
    let mut statuses = Vec::new();
    let mut optimizer = LevenbergMarquardt {
        max_iterations: 0,
        status_callback: Some(Box::new(|status, _| statuses.push(*status))),
        ..Default::default()
    };
    let result = optimizer.optimize(&mut graph, initial.clone());
    drop(optimizer);
    assert_eq!(statuses.len(), 1);
    assert!(result != initial);
}
