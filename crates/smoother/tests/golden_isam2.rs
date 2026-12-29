//! Replays `golden/data/smoother/isam2` and compares every update with gtsam_points' `ISAM2Ext`: 60
//! poses on two laps of a circle, added one by one, with robust loop closures (some of them outliers).

mod common;

use common::{Checker, Log, check_tree, cliques, load_poses};
use glim_golden::{load_i64, load_matrices};
use glim_graph::factors::{Between, LinearDamping};
use glim_graph::{FactorGraph, Key, NoiseModel, Values};
use glim_smoother::{Isam2, Isam2Params, Isam2UpdateParams};

fn path(name: &str) -> String {
    format!("smoother/isam2/{name}")
}

/// The input of each update, as in `dump_isam2`.
fn load_updates() -> Vec<(FactorGraph, Values)> {
    let new_keys = load_i64(&path("new_key.npy")).data;
    let edges = load_i64(&path("edges.npy")).data;
    let measured = load_poses(&path("edge_z.npy"));
    let initial = load_poses(&path("initial_poses.npy"));

    let mut updates = Vec::new();
    for (update, new_key) in new_keys.into_iter().enumerate() {
        let mut graph = FactorGraph::new();
        let mut values = Values::new();
        if update == 0 {
            graph.add(LinearDamping::isotropic(0, 6, 1e10));
        }
        if let Ok(key) = usize::try_from(new_key) {
            values.insert(key as Key, initial[key]);
        }
        for (edge, z) in edges.chunks(4).zip(&measured) {
            let [step, i, j, robust] = edge.try_into().unwrap();
            if step as usize == update {
                let noise = if robust == 1 {
                    NoiseModel::isotropic_precision(6, 1e2).with_huber(1.0)
                } else {
                    NoiseModel::isotropic_precision(6, 1e4)
                };
                graph.add(Between::new(i as Key, j as Key, *z, noise));
            }
        }
        updates.push((graph, values));
    }
    updates
}

fn replay(name: &str, relinearize_threshold: f64, relinearize_skip: usize) {
    let prefix = path(name);
    let mut log = Log::load(&prefix, [2e-11; 3]);
    let expected_cliques = log.load_cliques();
    let updates = load_updates();
    assert_eq!(updates.len(), log.len());

    let mut isam = Isam2::new(Isam2Params {
        relinearize_threshold,
        relinearize_skip,
    });
    for (update, (graph, values)) in updates.into_iter().enumerate() {
        let params = Isam2UpdateParams::default();
        let result = isam.update(graph, values, &params).unwrap();
        let theta = isam.linearization_point().clone();
        let stats = [
            result.variables_relinearized,
            result.variables_reeliminated,
            result.factors_recalculated,
            // Called `cliques` in C++, but it counts the variables in all cliques.
            theta.len(),
        ];
        let mut expected: Vec<usize> = log.stats(update).to_vec();
        if expected[1] == 0 {
            // Nothing was eliminated. C++ does not initialize `factorsRecalculated` and returns what
            // happens to be in memory, here the number of the previous update.
            expected[2] = 0;
        }
        assert_eq!(stats, *expected, "update {update}: statistics");
        assert_eq!(
            cliques(isam.tree()),
            expected_cliques(update),
            "update {update}: cliques"
        );
        check_tree(isam.tree(), &theta);

        let delta = isam.delta().unwrap().clone();
        let estimate = isam.calculate_estimate().unwrap();
        log.check_values(update, &theta, &delta, &estimate);
    }

    let last = log.len() - 1;
    let best = isam.calculate_best_estimate().unwrap();
    let mut checker = Checker::new(&format!("isam2/{name} best estimate"), 2e-11);
    let expected = load_poses(&format!("{prefix}_best_estimate.npy"));
    for ((key, pose), expected) in best.iter().zip(expected) {
        let expected = common::to_numbers(&expected.into());
        checker.check(last, key, &common::to_numbers(pose), &expected);
    }
    let mut checker = Checker::new(&format!("isam2/{name} covariance (relative)"), 2e-11);
    let expected = load_matrices::<6, 6>(&format!("{prefix}_marginal_covariances.npy"));
    for ((key, _), expected) in best.iter().zip(expected) {
        let error = (isam.marginal_covariance(key) - expected).amax() / expected.amax();
        checker.check_error(last, key, error);
    }
}

#[test]
fn glim_settings() {
    replay("glim", 0.1, 1);
}

#[test]
fn relinearize_everything() {
    replay("thresh0", 0.0, 1);
}

#[test]
fn relinearize_every_tenth_update() {
    replay("skip10", 0.1, 10);
}
