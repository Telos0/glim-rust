use std::collections::{BTreeMap, BTreeSet};

use glim_graph::factors::{LinearDamping, Prior};
use glim_graph::{
    Factor, FactorGraph, IndeterminantSystem, Key, NoiseModel, Values, Variable, VariableIndex,
    VectorValues,
};
use nalgebra::DMatrix;

use crate::fixed_lag::{FixedLagSmoother, Timestamps};
use crate::isam2::Isam2Params;
use crate::symbol::symbol_letter;

/// After a restart, the variables of this many seconds from the oldest one are held in place.
const FIXATION_DURATION: f64 = 1.0;
/// How strongly, as the diagonal of the information matrix.
const FIXATION_PRECISION: f64 = 1e6;
/// After a restart, no variable is marginalized for this many seconds.
const MIN_REMAINING_TIME: f64 = 0.5;

/// A [`FixedLagSmoother`] that restarts itself when the linear system becomes indeterminate.
/// gtsam_points: `IncrementalFixedLagSmootherExtWithFallback`.
///
/// This happens if a variable is not sufficiently constrained, for example after scan matching found
/// no overlap. A robot can not stop because of that. So this class keeps a copy of all factors and
/// values within the time window. When the smoother fails, a new one is built from
/// - the factors and variables that are connected with the newest variables, and
/// - priors that hold the oldest second in place. They replace the marginal factors, which are lost.
///
/// The variables have to be named with [`crate::symbol`]. Those called `x` have to be poses.
#[derive(Clone)]
pub struct FixedLagSmootherWithFallback {
    smoother: FixedLagSmoother,
    /// The factors that do not involve marginalized variables, without marginal factors.
    factors: Vec<Box<dyn Factor>>,
    /// Where to restart from: the initial values, or the estimates that were read last.
    values: Values,
    timestamps: Timestamps,
    newest_time: f64,
    fallback_cause: Option<IndeterminantSystem>,
}

impl FixedLagSmootherWithFallback {
    pub fn new(lag: f64, params: Isam2Params) -> Self {
        Self {
            smoother: FixedLagSmoother::new(lag, params),
            factors: Vec::new(),
            values: Values::new(),
            timestamps: Timestamps::new(),
            newest_time: 0.0,
            fallback_cause: None,
        }
    }

    /// See [`FixedLagSmoother::update`]. Only returns an error if the restarted smoother fails too.
    pub fn update(
        &mut self,
        new_factors: FactorGraph,
        new_values: Values,
        timestamps: &Timestamps,
    ) -> Result<(), IndeterminantSystem> {
        self.fallback_cause = None;
        // These copies are never linearized, so they contain no correspondences or other results.
        self.factors.extend(new_factors.factors().iter().cloned());
        for (key, &value) in new_values.iter() {
            self.values.insert(key, value);
        }
        self.timestamps.extend(timestamps);
        self.newest_time = timestamps
            .values()
            .copied()
            .fold(self.newest_time, f64::max);

        if let Err(cause) = self.smoother.update(new_factors, new_values, timestamps) {
            self.restart(cause)?;
            let no_input = (FactorGraph::new(), Values::new(), Timestamps::new());
            self.smoother.update(no_input.0, no_input.1, &no_input.2)?;
        }
        self.forget_old_variables();
        Ok(())
    }

    /// Why the smoother was restarted since the beginning of the last update, if it was.
    /// gtsam_points: `fallbackHappened`.
    pub fn fallback_cause(&self) -> Option<IndeterminantSystem> {
        self.fallback_cause
    }

    /// The current estimate of all variables. Unlike [`Self::calculate_estimate_of`], this does not
    /// refresh the values for a restart.
    pub fn calculate_estimate(&mut self) -> Result<Values, IndeterminantSystem> {
        self.smoother.calculate_estimate().or_else(|cause| {
            self.restart(cause)?;
            self.smoother.calculate_estimate()
        })
    }

    /// The current estimate of one variable. A restart will begin from the value that was read last,
    /// so this should be called for every variable after each update.
    ///
    /// # Panics
    /// If the variable does not exist.
    pub fn calculate_estimate_of(&mut self, key: Key) -> Result<Variable, IndeterminantSystem> {
        let estimate = self.smoother.calculate_estimate_of(key).or_else(|cause| {
            self.restart(cause)?;
            self.smoother.calculate_estimate_of(key)
        })?;
        if self.values.get(key).is_some() {
            self.values.insert(key, estimate);
        }
        Ok(estimate)
    }

    /// The smoother that does the work, to look at its state.
    pub fn smoother(&self) -> &FixedLagSmoother {
        &self.smoother
    }

    /// See [`crate::Isam2::delta`].
    pub fn delta(&mut self) -> Result<&VectorValues, IndeterminantSystem> {
        self.smoother.delta()
    }

    /// See [`crate::Isam2::marginal_covariance`].
    pub fn marginal_covariance(&self, key: Key) -> DMatrix<f64> {
        self.smoother.marginal_covariance(key)
    }

    /// Drops the variables that left the time window, and their factors.
    /// gtsam_points: `update_fallback_state`.
    fn forget_old_variables(&mut self) {
        let window_start = self.newest_time - self.smoother.lag();
        let old = self.timestamps.iter();
        let old = old.filter(|&(_, &time)| time < window_start);
        let old: Vec<Key> = old.map(|(&key, _)| key).collect();
        for key in old {
            self.values.remove(key);
            self.timestamps.remove(&key);
            self.factors.retain(|factor| !factor.keys().contains(&key));
        }
    }

    /// Replaces the smoother. gtsam_points: `fallback_smoother`.
    fn restart(&mut self, cause: IndeterminantSystem) -> Result<(), IndeterminantSystem> {
        self.fallback_cause = Some(cause);

        // The time of the oldest variable of each kind, and the variable with the highest number.
        let mut oldest: BTreeMap<char, f64> = BTreeMap::new();
        let mut last: BTreeMap<char, Key> = BTreeMap::new();
        for (key, _) in self.values.iter() {
            if let Some(&time) = self.timestamps.get(&key) {
                let oldest = oldest.entry(symbol_letter(key)).or_insert(time);
                *oldest = oldest.min(time);
                last.insert(symbol_letter(key), key);
            }
        }

        // Only keep what is connected with the last variables.
        let connected = self.connected_variables(last.into_values());
        let values = std::mem::take(&mut self.values);
        for (key, &value) in values.iter().filter(|(key, _)| connected.contains(key)) {
            self.values.insert(key, value);
        }
        self.timestamps.retain(|key, _| connected.contains(key));
        self.factors.retain(|factor| {
            let mut keys = factor.keys().iter();
            keys.all(|&key| self.values.get(key).is_some())
        });

        let mut graph = FactorGraph::new();
        for factor in &self.factors {
            graph.add_boxed(factor.clone());
        }
        for (key, value) in self.values.iter() {
            let letter = symbol_letter(key);
            let time = self.timestamps.get(&key);
            if time.is_none_or(|&time| time > oldest[&letter] + FIXATION_DURATION) {
                continue;
            }
            graph.add(LinearDamping::isotropic(
                key,
                value.dim(),
                FIXATION_PRECISION,
            ));
            if letter == 'x' {
                let noise = NoiseModel::isotropic_precision(value.dim(), FIXATION_PRECISION);
                graph.add(Prior::new(key, *value, noise));
            }
        }

        let window_start = self.newest_time - self.smoother.lag();
        let earliest = window_start + MIN_REMAINING_TIME;
        let timestamps = self.timestamps.iter();
        let timestamps = timestamps.map(|(&key, &time)| (key, time.max(earliest)));

        self.smoother = FixedLagSmoother::new(self.smoother.lag(), self.smoother.params());
        self.smoother
            .update(graph, self.values.clone(), &timestamps.collect())?;
        Ok(())
    }

    /// The variables that can be reached from `start` through factors.
    fn connected_variables(&self, start: impl Iterator<Item = Key>) -> BTreeSet<Key> {
        let index = VariableIndex::new(self.factors.iter().map(|factor| factor.keys()));
        let mut stack: Vec<Key> = start.filter(|&k| !index.factors(k).is_empty()).collect();
        let mut connected = BTreeSet::new();
        while let Some(key) = stack.pop() {
            if connected.insert(key) {
                for &i in index.factors(key) {
                    stack.extend(self.factors[i].keys());
                }
            }
        }
        connected
    }
}
