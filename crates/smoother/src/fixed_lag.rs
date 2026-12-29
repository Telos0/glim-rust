use std::collections::{BTreeMap, BTreeSet};

use glim_graph::{Factor, FactorGraph, IndeterminantSystem, Key, Values, Variable, VectorValues};
use nalgebra::DMatrix;

use crate::bayes_tree::BayesTree;
use crate::isam2::{Isam2, Isam2Params, Isam2Result, Isam2UpdateParams};
use crate::marginalization::keys_to_reeliminate;

/// The time of each variable, in seconds. GTSAM: `FixedLagSmootherKeyTimestampMap`.
pub type Timestamps = BTreeMap<Key, f64>;

/// An [`Isam2`] that only keeps the variables of the last few seconds, so that an update always takes
/// about the same time. Older ones are marginalized.
/// gtsam_points: `IncrementalFixedLagSmootherExt`.
#[derive(Clone)]
pub struct FixedLagSmoother {
    /// In seconds.
    lag: f64,
    isam: Isam2,
    timestamps: Timestamps,
}

impl FixedLagSmoother {
    pub fn new(lag: f64, params: Isam2Params) -> Self {
        Self {
            lag,
            isam: Isam2::new(params),
            timestamps: Timestamps::new(),
        }
    }

    /// Adds factors and variables, and marginalizes the variables that are more than `lag` older than
    /// the newest one. Without input, this only improves the linearization points.
    ///
    /// `timestamps` are the times of the new variables. Those of known variables can be changed.
    /// Variables without a time are kept forever.
    ///
    /// # Panics
    /// Like [`Isam2::update`].
    pub fn update(
        &mut self,
        new_factors: FactorGraph,
        new_values: Values,
        timestamps: &Timestamps,
    ) -> Result<Isam2Result, IndeterminantSystem> {
        self.timestamps.extend(timestamps);
        let newest = self.timestamps.values().copied().fold(f64::MIN, f64::max);
        let old = self.timestamps.iter();
        let old = old.filter(|&(_, &time)| time < newest - self.lag);
        let old: BTreeSet<Key> = old.map(|(&key, _)| key).collect();

        let mut params = Isam2UpdateParams::default();
        if !old.is_empty() {
            // Eliminate the old variables first, which makes them leaves of the tree.
            let keys = self.timestamps.keys();
            let groups = keys.map(|&key| (key, usize::from(!old.contains(&key))));
            params.constrained_keys = Some(groups.collect());
            params.extra_reeliminated_keys = keys_to_reeliminate(self.isam.tree(), &old);
        }
        let result = self.isam.update(new_factors, new_values, &params)?;

        if !old.is_empty() {
            self.isam.marginalize_leaves(&old)?;
            self.timestamps.retain(|key, _| !old.contains(key));
        }
        Ok(result)
    }

    pub fn lag(&self) -> f64 {
        self.lag
    }

    pub fn params(&self) -> Isam2Params {
        self.isam.params()
    }

    pub fn tree(&self) -> &BayesTree {
        self.isam.tree()
    }

    /// See [`Isam2::factor_slots`].
    pub fn factor_slots(&self) -> impl ExactSizeIterator<Item = Option<&dyn Factor>> {
        self.isam.factor_slots()
    }

    pub fn linearization_point(&self) -> &Values {
        self.isam.linearization_point()
    }

    /// See [`Isam2::delta`].
    pub fn delta(&mut self) -> Result<&VectorValues, IndeterminantSystem> {
        self.isam.delta()
    }

    /// See [`Isam2::calculate_estimate`].
    pub fn calculate_estimate(&mut self) -> Result<Values, IndeterminantSystem> {
        self.isam.calculate_estimate()
    }

    /// See [`Isam2::calculate_estimate_of`].
    pub fn calculate_estimate_of(&mut self, key: Key) -> Result<Variable, IndeterminantSystem> {
        self.isam.calculate_estimate_of(key)
    }

    /// See [`Isam2::marginal_covariance`].
    pub fn marginal_covariance(&self, key: Key) -> DMatrix<f64> {
        self.isam.marginal_covariance(key)
    }
}
