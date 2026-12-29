//! Replays the odometry graphs of `golden/data/smoother/{fixed_lag,fallback}` and compares every
//! update with gtsam_points: 70 frames with IMU factors, relative poses as from scan matching, and a
//! time window of 2 s. Every frame causes two updates, the second one without input.

mod common;

use common::{Checker, Log, check_tree, cliques, load_poses};
use glim_golden::{load_i64, load_matrices, load_vectors};
use glim_graph::factors::{Between, LinearDamping, PoseTranslationPrior, Prior};
use glim_graph::{FactorGraph, Key, NoiseModel, Values, Variable};
use glim_imu::{ImuBias, ImuNoise, PreintegratedImu};
use glim_smoother::{
    FixedLagSmoother, FixedLagSmootherWithFallback, ImuFactor, Isam2Params, Timestamps, symbol,
};
use nalgebra::{DMatrix, DMatrixView, SMatrix, Vector6};

const LAG: f64 = 2.0;
const PARAMS: Isam2Params = Isam2Params {
    relinearize_threshold: 0.1,
    relinearize_skip: 1,
};
/// In the fallback scenario, this frame only has a pose, and nothing measures its rotation.
const BROKEN_FRAME: i64 = 29;

fn x(frame: i64) -> Key {
    symbol('x', frame as u64)
}
fn v(frame: i64) -> Key {
    symbol('v', frame as u64)
}
fn b(frame: i64) -> Key {
    symbol('b', frame as u64)
}

struct Input {
    graph: FactorGraph,
    values: Values,
    timestamps: Timestamps,
}

/// The input of the first update of each frame, as in `dump_odometry`.
///
/// The initial values and the bias for the preintegration come from the file. C++ computed them from
/// the estimates, so they would hide errors in this test if they were computed again.
fn load_frames(scenario: &str, broken: bool) -> Vec<(i64, Input)> {
    let path = |name: &str| format!("smoother/{scenario}/{name}.npy");
    let frames = load_i64(&path("frames")).data;
    let imu = load_vectors::<6>(&path("imu"));
    let poses = load_poses(&path("initial_poses"));
    let velocities = load_vectors::<3>(&path("initial_velocities"));
    let biases = load_vectors::<6>(&path("initial_biases"));
    let measurements = load_i64(&path("pose_factors")).data;
    let measured = load_poses(&path("pose_factor_z"));

    let mut inputs = Vec::new();
    for (n, &k) in frames.iter().enumerate() {
        let mut graph = FactorGraph::new();
        if n == 0 {
            let noise = NoiseModel::isotropic_precision(3, 1.0);
            graph.add(LinearDamping::isotropic(x(0), 6, 1e10));
            graph.add(Prior::new(v(0), velocities[0], noise));
            graph.add(LinearDamping::isotropic(b(0), 6, 1e6));
        } else {
            let last = frames[n - 1];
            let sigmas = Vector6::new(1e-2, 1e-2, 1e-2, 1e-3, 1e-3, 1e-3);
            let noise = NoiseModel::diagonal_sigmas(sigmas.as_view());
            let no_change = Variable::Bias(Vector6::zeros());
            graph.add(Between::new(b(last), b(k), no_change, noise));

            let noise = ImuNoise {
                accelerometer: 0.05,
                gyroscope: 0.02,
                integration: 0.001,
            };
            let mut pim = PreintegratedImu::new(noise, ImuBias::from_vector(&biases[n]));
            for sample in &imu[last as usize * 10..k as usize * 10] {
                let (acc, gyro) = (sample.fixed_rows::<3>(0), sample.fixed_rows::<3>(3));
                pim.integrate(&acc.into(), &gyro.into(), 0.01);
            }
            graph.add(ImuFactor::new([x(last), v(last), x(k), v(k), b(last)], pim));

            let noise = NoiseModel::isotropic_precision(6, 1e4);
            for (row, z) in measurements.chunks(3).zip(&measured) {
                match row {
                    [frame, -1, j] if *frame == k => {
                        graph.add(Prior::new(x(*j), *z, noise.clone()))
                    }
                    [frame, i, j] if *frame == k => {
                        graph.add(Between::new(x(*i), x(*j), *z, noise.clone()));
                    }
                    _ => {}
                }
            }
        }

        let mut values = Values::new();
        values.insert(x(k), poses[n]);
        values.insert(v(k), velocities[n]);
        values.insert(b(k), Variable::Bias(biases[n]));
        let time = |k: i64| k as f64 * 0.1;
        let mut timestamps = Timestamps::from([x(k), v(k), b(k)].map(|key| (key, time(k))));

        if broken && k == BROKEN_FRAME + 1 {
            let pose = load_poses(&path("broken_pose"))[0];
            let noise = NoiseModel::isotropic_precision(3, 1e4);
            let key = x(BROKEN_FRAME);
            graph.add(PoseTranslationPrior::new(key, pose.translation, noise));
            values.insert(key, pose);
            timestamps.insert(key, time(BROKEN_FRAME));
        }
        inputs.push((
            k,
            Input {
                graph,
                values,
                timestamps,
            },
        ));
    }
    inputs
}

/// What the golden data has for each frame, after its second update.
struct CovarianceCheck {
    poses: Vec<SMatrix<f64, 6, 6>>,
    velocities: Vec<SMatrix<f64, 3, 3>>,
    biases: Vec<SMatrix<f64, 6, 6>>,
    checker: Checker,
}

impl CovarianceCheck {
    fn load(scenario: &str, tolerance: f64) -> Self {
        let path = |name: &str| format!("smoother/{scenario}/{name}_covariances.npy");
        Self {
            poses: load_matrices(&path("pose")),
            velocities: load_matrices(&path("velocity")),
            biases: load_matrices(&path("bias")),
            checker: Checker::new(&format!("{scenario} covariance (relative)"), tolerance),
        }
    }

    fn check(&mut self, n: usize, frame: i64, covariance: impl Fn(Key) -> DMatrix<f64>) {
        let expected: [(Key, DMatrixView<f64>); 3] = [
            (x(frame), self.poses[n].as_view()),
            (v(frame), self.velocities[n].as_view()),
            (b(frame), self.biases[n].as_view()),
        ];
        for (key, expected) in expected {
            let error = (covariance(key) - expected).amax() / expected.amax();
            self.checker.check_error(2 * n + 1, key, error);
        }
    }
}

#[test]
fn fixed_lag() {
    let mut log = Log::load("smoother/fixed_lag/log", [2e-13; 3]);
    let expected_cliques = log.load_cliques();
    let mut covariances = CovarianceCheck::load("fixed_lag", 1e-12);

    let mut smoother = FixedLagSmoother::new(LAG, PARAMS);
    let mut update = 0;
    for (n, (frame, input)) in load_frames("fixed_lag", false).into_iter().enumerate() {
        let no_input = (FactorGraph::new(), Values::new(), Timestamps::new());
        for input in [(input.graph, input.values, input.timestamps), no_input] {
            let result = smoother.update(input.0, input.1, &input.2).unwrap();
            let slots: Vec<bool> = smoother.factor_slots().map(|slot| slot.is_some()).collect();
            let stats = log.stats(update);
            let actual = [
                result.variables_relinearized,
                result.variables_reeliminated,
                result.factors_recalculated,
            ];
            assert_eq!(actual, stats[..3], "update {update}: statistics");
            let n_factors = slots.iter().filter(|used| **used).count();
            assert_eq!(
                [slots.len(), n_factors],
                stats[4..],
                "update {update}: factors"
            );
            let expected = expected_cliques(update);
            assert_eq!(
                cliques(smoother.tree()),
                expected,
                "update {update}: cliques"
            );

            let theta = smoother.linearization_point().clone();
            check_tree(smoother.tree(), &theta);
            let estimate = smoother.calculate_estimate().unwrap();
            log.check_values(update, &theta, smoother.delta().unwrap(), &estimate);
            update += 1;
        }
        covariances.check(n, frame, |key| smoother.marginal_covariance(key));
    }
    assert_eq!(update, log.len());
}

#[test]
fn fallback() {
    let mut log = Log::load("smoother/fallback/log", [2e-13; 3]);
    let mut covariances = CovarianceCheck::load("fallback", 1e-12);

    let mut smoother = FixedLagSmootherWithFallback::new(LAG, PARAMS);
    let mut update = 0;
    let mut fallbacks = Vec::new();
    for (n, (frame, input)) in load_frames("fallback", true).into_iter().enumerate() {
        let no_input = (FactorGraph::new(), Values::new(), Timestamps::new());
        for input in [(input.graph, input.values, input.timestamps), no_input] {
            smoother.update(input.0, input.1, &input.2).unwrap();
            if smoother.fallback_cause().is_some() {
                fallbacks.push(update);
            }
            let slots = smoother.smoother().factor_slots();
            let stats = [
                usize::from(smoother.fallback_cause().is_some()),
                slots.len(),
                slots.flatten().count(),
            ];
            assert_eq!(stats, log.stats(update), "update {update}: statistics");

            let theta = smoother.smoother().linearization_point().clone();
            check_tree(smoother.smoother().tree(), &theta);
            // One by one, which refreshes the values for a restart.
            let mut estimate = Values::new();
            for (key, _) in theta.iter() {
                estimate.insert(key, smoother.calculate_estimate_of(key).unwrap());
            }
            log.check_values(update, &theta, smoother.delta().unwrap(), &estimate);
            update += 1;
        }
        covariances.check(n, frame, |key| smoother.marginal_covariance(key));
    }
    assert_eq!(update, log.len());
    assert_eq!(fallbacks, [58]);
}
