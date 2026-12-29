//! Checks that do not need C++: the results have to agree with solving the whole problem at once.

mod common;

use std::collections::BTreeSet;

use common::{check_tree, cliques};
use glim_graph::factors::{Between, LinearDamping, Prior};
use glim_graph::{
    Factor, FactorGraph, GaussianFactorGraph, HessianFactor, JacobianFactor, Key, NoiseModel,
    Values, VectorValues, colamd,
};
use glim_imu::{ImuBias, ImuNoise, PreintegratedImu};
use glim_lie::Pose3;
use glim_smoother::{
    BayesTree, FixedLagSmoother, ImuFactor, Isam2, Isam2Params, Isam2UpdateParams, Timestamps,
    keys_to_reeliminate, symbol, symbol_letter,
};
use nalgebra::{DMatrix, DVector, Vector3, Vector6};

/// Xorshift random numbers, so that the tests always do the same.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 32) as usize % n
    }

    /// Between -1 and 1.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn vector(&mut self, scale: f64) -> Vector3<f64> {
        Vector3::from_fn(|_, _| scale * self.unit())
    }

    fn pose(&mut self, rotation: f64, translation: f64) -> Pose3 {
        let (r, t) = (self.vector(rotation), self.vector(translation));
        Pose3::exp(&Vector6::new(r.x, r.y, r.z, t.x, t.y, t.z))
    }
}

/// `H = Λ` and `Λ x` of the least-squares problem that the conditionals stand for.
fn tree_to_dense(tree: &BayesTree, values: &Values) -> HessianFactor {
    let mut graph = GaussianFactorGraph::default();
    for id in tree.top_down() {
        let c = &tree[id].conditional;
        let keys = c.frontals().iter().chain(c.parents());
        let mut offset = 0;
        let blocks: Vec<_> = keys
            .map(|&key| {
                let dim = values[key].dim();
                offset += dim;
                (key, c.augmented_jacobian().columns(offset - dim, dim))
            })
            .collect();
        let noise = NoiseModel::isotropic_sigma(c.d().len(), 1.0);
        let error = -c.d();
        graph
            .factors
            .push(JacobianFactor::new(&blocks, error.as_view(), &noise).into());
    }
    graph.to_dense()
}

fn clone_graph(isam: &Isam2) -> FactorGraph {
    let mut graph = FactorGraph::new();
    for factor in isam.factor_slots().flatten() {
        graph.add_boxed(factor.clone_box());
    }
    graph
}

fn assert_close(name: &str, a: &DMatrix<f64>, b: &DMatrix<f64>, tolerance: f64) {
    let error = (a - b).amax() / b.amax().max(1.0);
    assert!(error < tolerance, "{name}: relative error {error:e}");
}

fn dense_solution(graph: &mut FactorGraph, values: &Values) -> VectorValues {
    let ordering = colamd(&graph.variable_index());
    let linear = graph.linearize(values);
    let bayes_net = linear.eliminate_sequential(&ordering).unwrap();
    bayes_net.solve().unwrap()
}

/// A linear problem has a single solution, whatever the linearization points, the elimination order
/// and the marginalized variables are. So after every update, the smoother has to agree with a
/// least-squares solution over the complete history.
#[test]
fn linear_problem_with_random_marginalization() {
    let mut n_marginalized = 0;
    let mut n_split_cliques = 0;
    for seed in 1..=40 {
        let mut random = Random(seed * 0x9e37_79b9_7f4a);
        let mut isam = Isam2::new(Isam2Params {
            relinearize_threshold: 0.1,
            relinearize_skip: 1 + random.below(3),
        });
        let mut history = FactorGraph::new();
        let mut all_values = Values::new();
        let mut alive: Vec<Key> = Vec::new();

        for step in 0..40 {
            let mut graph = FactorGraph::new();
            let mut values = Values::new();
            if step == 0 {
                let noise = NoiseModel::isotropic_sigma(3, 0.5);
                graph.add(Prior::new(0, random.vector(1.0), noise));
            }
            // Variables are not in the order of time.
            let key = (step * 17) % 40;
            values.insert(key, random.vector(5.0));
            // Connected with the last variable, and sometimes with others.
            for i in 0..random.below(3) + 1 {
                if !alive.is_empty() {
                    let newest = alive.len() - 1;
                    let other = alive[if i == 0 {
                        newest
                    } else {
                        random.below(newest + 1)
                    }];
                    let noise = NoiseModel::isotropic_sigma(3, 0.1 + 0.05 * i as f64);
                    graph.add(Between::new(other, key, random.vector(2.0), noise));
                }
            }
            for factor in graph.factors() {
                history.add_boxed(factor.clone());
            }
            all_values.insert(key, values[key]);

            let leaves: BTreeSet<Key> = if step % 3 == 2 {
                let old = alive.iter().filter(|_| random.below(4) == 0);
                old.copied().collect()
            } else {
                BTreeSet::new()
            };
            let mut params = Isam2UpdateParams::default();
            if !leaves.is_empty() {
                let keys = alive.iter().chain([&key]);
                let groups = keys.map(|&k| (k, usize::from(!leaves.contains(&k))));
                params.constrained_keys = Some(groups.collect());
                params.extra_reeliminated_keys = keys_to_reeliminate(isam.tree(), &leaves);
            }
            alive.push(key);
            isam.update(graph, values, &params).unwrap();
            check_tree(isam.tree(), isam.linearization_point());

            if !leaves.is_empty() {
                // The remaining problem is the Schur complement of the old one.
                let before = clone_graph(&isam)
                    .linearize(isam.linearization_point())
                    .to_dense();
                // How many frontals of each clique are removed.
                let cliques = isam.tree().top_down().into_iter();
                let cliques: Vec<(usize, usize)> = cliques
                    .map(|id| isam.tree()[id].conditional.frontals())
                    .map(|f| (f.iter().filter(|k| leaves.contains(k)).count(), f.len()))
                    .collect();
                let n_kept = cliques.iter().filter(|(removed, n)| removed < n).count();
                let split = cliques
                    .iter()
                    .filter(|(removed, n)| *removed > 0 && removed < n);
                n_split_cliques += split.count();
                n_marginalized += leaves.len();
                let expected = schur_complement(&before, &leaves);

                isam.marginalize_leaves(&leaves).unwrap();
                check_tree(isam.tree(), isam.linearization_point());
                assert_eq!(isam.tree().top_down().len(), n_kept);
                alive.retain(|key| !leaves.contains(key));

                let after = clone_graph(&isam)
                    .linearize(isam.linearization_point())
                    .to_dense();
                assert_eq!(after.columns().keys(), expected.columns().keys());
                let (a, b) = (
                    after.hessian().into_owned(),
                    expected.hessian().into_owned(),
                );
                assert_close("marginal information", &a, &b, 1e-10);
                let (a, b) = (
                    after.linear().clone_owned(),
                    expected.linear().clone_owned(),
                );
                assert!((&a - &b).amax() / b.amax().max(1.0) < 1e-10);
            }

            // The tree and the factors describe the same quadratic function.
            let from_factors = clone_graph(&isam)
                .linearize(isam.linearization_point())
                .to_dense();
            let from_tree = tree_to_dense(isam.tree(), isam.linearization_point());
            let (a, b) = (from_tree.hessian().into(), from_factors.hessian().into());
            assert_close("tree and factors", &a, &b, 1e-10);

            // The solution is that of the complete history.
            let delta = dense_solution(&mut history, &all_values);
            let expected = all_values.retract(&delta);
            let covariance = history.linearize(&all_values).to_dense();
            let columns = covariance.columns().clone();
            let covariance = covariance.hessian().into_owned().try_inverse().unwrap();
            let best = isam.clone().calculate_best_estimate().unwrap();
            let estimate = isam.calculate_estimate().unwrap();
            assert_eq!(best.len(), alive.len());
            for (key, best) in best.iter() {
                let error = expected[key].local_coordinates(best).amax();
                assert!(error < 1e-9, "variable {key}: {error:e}");
                // Wildfire stops at changes below 1e-3, which can add up a little.
                let error = expected[key].local_coordinates(&estimate[key]).amax();
                assert!(error < 5e-3, "variable {key} with wildfire: {error:e}");

                let (_, range) = columns.iter().find(|(k, _)| *k == key).unwrap();
                let block = covariance.view_range(range.clone(), range).into_owned();
                assert_close("covariance", &isam.marginal_covariance(key), &block, 1e-9);
            }
        }
    }
    println!("{n_marginalized} variables marginalized, {n_split_cliques} times part of a clique");
    assert!(n_marginalized > 500 && n_split_cliques > 50);
}

/// The tree in the documentation of the crate, before and after a new factor on `d` and `e`.
#[test]
fn example_in_the_documentation() {
    let noise = NoiseModel::isotropic_sigma(3, 0.1);
    let [a, b, c, d, e] = [0, 1, 2, 3, 4];
    let mut graph = FactorGraph::new();
    let mut values = Values::new();
    graph.add(Prior::new(a, Vector3::zeros(), noise.clone()));
    for (i, j) in [(a, b), (b, c), (c, d), (d, e)] {
        graph.add(Between::new(i, j, Vector3::zeros(), noise.clone()));
    }
    for key in [a, b, c, d, e] {
        values.insert(key, Vector3::zeros());
    }
    let mut isam = Isam2::new(Isam2Params {
        relinearize_threshold: 0.1,
        relinearize_skip: 1,
    });
    let params = Isam2UpdateParams {
        constrained_keys: Some([(a, 0), (e, 1), (b, 2), (c, 3), (d, 4)].into()),
        ..Default::default()
    };
    isam.update(graph, values, &params).unwrap();
    let expected = [
        (vec![a], vec![b]),
        (vec![b], vec![c]),
        (vec![c, d], vec![]),
        (vec![e], vec![d]),
    ];
    assert_eq!(cliques(isam.tree()), expected);

    let unchanged = [a, b].map(|key| isam.tree().clique_of(key));
    let mut graph = FactorGraph::new();
    graph.add(Between::new(d, e, Vector3::zeros(), noise));
    isam.update(graph, Values::new(), &Isam2UpdateParams::default())
        .unwrap();
    assert_eq!([a, b].map(|key| isam.tree().clique_of(key)), unchanged);
    check_tree(isam.tree(), isam.linearization_point());
}

/// GTSAM fails here with "Asking to remove variables from the variable index that are not unused".
/// Variable 3 is in the root clique with 5 and 6, which stay. Variable 1 is in a clique below that
/// only depends on 5 and 6.
#[test]
fn marginalizes_below_a_split_clique() {
    let noise = NoiseModel::isotropic_sigma(3, 0.1);
    let mut graph = FactorGraph::new();
    graph.add(Prior::new(6, Vector3::zeros(), noise.clone()));
    for (i, j) in [(3, 5), (3, 6), (5, 6), (1, 5), (1, 6)] {
        graph.add(Between::new(i, j, Vector3::zeros(), noise.clone()));
    }
    let mut values = Values::new();
    for key in [1, 3, 5, 6] {
        values.insert(key, Vector3::zeros());
    }
    let leaves = BTreeSet::from([1, 3]);
    let params = Isam2UpdateParams {
        constrained_keys: Some([(1, 0), (3, 0), (5, 1), (6, 1)].into()),
        ..Default::default()
    };
    let mut isam = Isam2::new(Isam2Params {
        relinearize_threshold: 0.1,
        relinearize_skip: 1,
    });
    isam.update(graph, values, &params).unwrap();
    assert!(keys_to_reeliminate(isam.tree(), &leaves).is_empty());

    let before = clone_graph(&isam)
        .linearize(isam.linearization_point())
        .to_dense();
    isam.marginalize_leaves(&leaves).unwrap();
    check_tree(isam.tree(), isam.linearization_point());
    let after = tree_to_dense(isam.tree(), isam.linearization_point());
    let expected = schur_complement(&before, &leaves);
    let (a, b) = (after.hessian().into(), expected.hessian().into());
    assert_close("marginal information", &a, &b, 1e-12);
}

/// Eliminates variables from a dense system `H x = g`: `H_bb - H_ba H_aa⁻¹ H_ab`.
fn schur_complement(system: &HessianFactor, remove: &BTreeSet<Key>) -> HessianFactor {
    let info = system.augmented_information();
    let n = system.columns().dim();
    let indices = |removed: bool| {
        let columns = system.columns().iter();
        let columns = columns.filter(move |(key, _)| remove.contains(key) == removed);
        columns.flat_map(|(_, range)| range).collect::<Vec<usize>>()
    };
    let a = indices(true);
    let mut b = indices(false);
    b.push(n);
    let block = |rows: &[usize], columns: &[usize]| info.select_rows(rows).select_columns(columns);
    let inverse = block(&a, &a).try_inverse().unwrap();
    let result = block(&b, &b) - block(&b, &a) * inverse * block(&a, &b);

    let columns = system
        .columns()
        .iter()
        .filter(|(key, _)| !remove.contains(key));
    let variables: Vec<(Key, usize)> = columns.map(|(key, range)| (key, range.len())).collect();
    let n = b.len() - 1;
    HessianFactor::new(
        &variables,
        result.view((0, 0), (n, n)),
        result.view((0, n), (n, 1)).column(0).into_owned().as_view(),
        result[(n, n)],
    )
}

/// Gauss-Newton on the whole graph and iSAM2 without a relinearization threshold end up in the same
/// minimum.
#[test]
fn converges_to_batch_solution() {
    let mut random = Random(7);
    let n: usize = 30;
    let truth: Vec<Pose3> = (0..n)
        .scan(Pose3::identity(), |pose, _| {
            *pose = pose.compose(&Pose3::exp(&Vector6::new(0.05, 0.0, 0.4, 1.0, 0.0, 0.1)));
            Some(*pose)
        })
        .collect();
    let noise = NoiseModel::isotropic_precision(6, 1e4);
    let mut batch_graph = FactorGraph::new();
    let mut initial = Values::new();
    let mut isam = Isam2::new(Isam2Params {
        relinearize_threshold: 0.0,
        relinearize_skip: 1,
    });

    for i in 0..n {
        let mut graph = FactorGraph::new();
        let mut values = Values::new();
        if i == 0 {
            graph.add(Prior::new(0, truth[0], noise.clone()));
        }
        // The previous poses, and some from the last lap.
        for lag in [1, 2, 16] {
            if let Some(j) = i.checked_sub(lag) {
                let z = truth[j]
                    .between(&truth[i])
                    .compose(&random.pose(0.02, 0.05));
                graph.add(Between::new(j as Key, i as Key, z, noise.clone()));
            }
        }
        values.insert(i as Key, truth[i].compose(&random.pose(0.05, 0.2)));
        initial.insert(i as Key, values[i as Key]);
        for factor in graph.factors() {
            batch_graph.add_boxed(factor.clone());
        }
        isam.update(graph, values, &Isam2UpdateParams::default())
            .unwrap();
        check_tree(isam.tree(), isam.linearization_point());
    }
    let mut batch = initial;
    for _ in 0..20 {
        batch = batch.retract(&dense_solution(&mut batch_graph, &batch));
        isam.update(
            FactorGraph::new(),
            Values::new(),
            &Isam2UpdateParams::default(),
        )
        .unwrap();
    }
    let estimate = isam.calculate_best_estimate().unwrap();
    for (key, expected) in batch.iter() {
        let error = expected.local_coordinates(&estimate[key]).amax();
        assert!(error < 1e-10, "pose {key}: {error:e}");
    }
}

/// On a linear problem, the time window costs no accuracy at all.
#[test]
fn fixed_lag_smoother_agrees_with_full_history() {
    let mut random = Random(3);
    let params = Isam2Params {
        relinearize_threshold: 0.1,
        relinearize_skip: 1,
    };
    let mut smoother = FixedLagSmoother::new(1.0, params);
    let mut history = FactorGraph::new();
    let mut all_values = Values::new();
    for i in 0..60_u64 {
        let mut graph = FactorGraph::new();
        if i == 0 {
            let noise = NoiseModel::isotropic_sigma(3, 0.1);
            graph.add(Prior::new(0, random.vector(1.0), noise));
        }
        for j in [1, 2, 3 + random.below(6) as u64] {
            if j <= i {
                let noise = NoiseModel::isotropic_sigma(3, 0.1 * j as f64);
                graph.add(Between::new(i - j, i, random.vector(1.0), noise));
            }
        }
        for factor in graph.factors() {
            history.add_boxed(factor.clone());
        }
        let mut values = Values::new();
        values.insert(i, random.vector(1.0));
        all_values.insert(i, values[i]);

        // Times that floating point can represent exactly.
        let times = Timestamps::from([(i, i as f64 * 0.125)]);
        smoother.update(graph, values, &times).unwrap();
        check_tree(smoother.tree(), smoother.linearization_point());

        let expected = all_values.retract(&dense_solution(&mut history, &all_values));
        let estimate = smoother.calculate_estimate().unwrap();
        // The variables of the last second, including the one that is exactly one second old.
        let keys: Vec<Key> = estimate.iter().map(|(key, _)| key).collect();
        assert_eq!(keys, (i.saturating_sub(8)..=i).collect::<Vec<Key>>());
        let error = expected[i].local_coordinates(&estimate[i]).amax();
        assert!(error < 5e-3, "variable {i}: {error:e}");
    }
}

/// The neighbor of a marginalized variable keeps its linearization point, since the marginal factor
/// is only valid there. All others move in every update when the threshold is zero.
#[test]
fn neighbors_of_marginalized_variables_are_fixed() {
    let mut random = Random(5);
    let params = Isam2Params {
        relinearize_threshold: 0.0,
        relinearize_skip: 1,
    };
    let mut smoother = FixedLagSmoother::new(1.0, params);
    let noise = NoiseModel::isotropic_precision(6, 1e4);
    for i in 0..20_u64 {
        let mut graph = FactorGraph::new();
        graph.add(Prior::new(i, random.pose(0.5, 1.0), noise.clone()));
        if i > 0 {
            graph.add(Between::new(i - 1, i, random.pose(0.5, 1.0), noise.clone()));
        }
        let mut values = Values::new();
        values.insert(i, random.pose(0.5, 1.0));
        let times = Timestamps::from([(i, i as f64 * 0.25)]);
        smoother.update(graph, values, &times).unwrap();

        let before = smoother.linearization_point().clone();
        smoother
            .update(FactorGraph::new(), Values::new(), &Timestamps::new())
            .unwrap();
        let after = smoother.linearization_point();
        let oldest = i.saturating_sub(4);
        for (key, value) in after.iter() {
            let is_fixed = i > 4 && key == oldest;
            assert_eq!(*value == before[key], is_fixed, "step {i}, variable {key}");
        }
    }
}

/// Without enough factors, the update returns an error instead of a wrong solution.
#[test]
fn undetermined_variable() {
    let mut graph = FactorGraph::new();
    let mut values = Values::new();
    graph.add(LinearDamping::isotropic(0, 3, 1.0));
    graph.add(LinearDamping::isotropic(1, 3, 0.0));
    values.insert(0, Vector3::zeros());
    values.insert(1, Vector3::zeros());
    let mut isam = Isam2::new(Isam2Params {
        relinearize_threshold: 0.1,
        relinearize_skip: 1,
    });
    let error = isam
        .update(graph, values, &Isam2UpdateParams::default())
        .unwrap_err();
    assert_eq!(error.key, 1);
}

/// The cost at the linearization point is the same before and after the linearization.
#[test]
fn imu_factor_cost() {
    let noise = ImuNoise {
        accelerometer: 0.05,
        gyroscope: 0.02,
        integration: 0.001,
    };
    let mut pim = PreintegratedImu::new(noise, ImuBias::default());
    for _ in 0..10 {
        let (acc, gyro) = (Vector3::new(0.1, 0.2, 9.8), Vector3::new(0.3, -0.1, 0.5));
        pim.integrate(&acc, &gyro, 0.01);
    }
    let mut random = Random(11);
    let keys = [
        symbol('x', 0),
        symbol('v', 0),
        symbol('x', 1),
        symbol('v', 1),
        symbol('b', 0),
    ];
    let mut values = Values::new();
    values.insert(keys[0], random.pose(1.0, 1.0));
    values.insert(keys[1], random.vector(1.0));
    values.insert(keys[2], random.pose(1.0, 1.0));
    values.insert(keys[3], random.vector(1.0));
    let bias = random.pose(0.1, 0.1).log();
    values.insert(keys[4], glim_graph::Variable::Bias(bias));

    let mut factor = ImuFactor::new(keys, pim);
    let zero = keys.map(|key| (key, DVector::zeros(values[key].dim())));
    let linear_error = factor.linearize(&values).error(&zero.into());
    let error = factor.error(&values);
    assert!(error > 1.0);
    assert!((error / linear_error - 1.0).abs() < 1e-13);
}

#[test]
fn symbols() {
    assert_eq!(symbol('x', 12), 0x7800_0000_0000_000c);
    assert_eq!(symbol_letter(symbol('b', 5)), 'b');
    assert!(symbol('b', 1000) < symbol('e', 0) && symbol('v', 1000) < symbol('x', 0));
}
