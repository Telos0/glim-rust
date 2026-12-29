use std::collections::{BTreeMap, BTreeSet};

use glim_graph::{
    Factor, FactorGraph, GaussianFactor, IndeterminantSystem, Key, Values, Variable, VariableIndex,
    VectorValues, colamd_constrained, linearize, marginal_covariance,
};
use nalgebra::{DMatrix, DVector};

use crate::bayes_tree::{BayesTree, CliqueId};
use crate::elimination::{eliminate_clusters, plan};

/// Redo the whole tree if at least this fraction of the variables is affected. A new elimination
/// order for all of them is better than one that has to respect the subtrees that stay.
const BATCH_FRACTION: f64 = 0.65;
/// Back substitution stops where the solution changes by less than this. The default of
/// `ISAM2GaussNewtonParams::wildfireThreshold`, which GLIM uses.
const WILDFIRE_THRESHOLD: f64 = 1e-3;

/// GTSAM: `ISAM2Params`, the part that GLIM sets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Isam2Params {
    /// Linearize a variable again once any component of its `δ` reaches this. In rad and m for a
    /// pose, m/s for a velocity.
    pub relinearize_threshold: f64,
    /// Only check this in every n-th update.
    pub relinearize_skip: usize,
}

/// Options for a single update. GTSAM: `ISAM2UpdateParams`.
#[derive(Debug, Clone, Default)]
pub struct Isam2UpdateParams {
    /// The group of each variable, see [`colamd_constrained`]. If given, this replaces the default of
    /// putting the variables of the new factors last.
    pub constrained_keys: Option<BTreeMap<Key, usize>>,
    /// Variables to eliminate again even if nothing about them changed, to give them a new place in
    /// the elimination order.
    pub extra_reeliminated_keys: BTreeSet<Key>,
}

/// How much work an update was. GTSAM: `ISAM2Result`.
///
/// These are the numbers that C++ reports, and they are not always what their names say.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Isam2Result {
    /// Variables that got a new linearization point, those that share a clique with them below, and
    /// those of the new factors. Zero if relinearization was not due.
    pub variables_relinearized: usize,
    /// Known variables that also appear in a new factor count twice, unless the whole tree was redone.
    pub variables_reeliminated: usize,
    /// The number of factors that went into the elimination, whether they were linearized again or
    /// not. Counts empty slots if the whole tree was redone.
    pub factors_recalculated: usize,
}

/// A place in the list of factors.
#[derive(Clone)]
struct Slot {
    factor: Box<dyn Factor>,
    /// The factor linearized at the current linearization point. `None` if that is outdated.
    linear: Option<GaussianFactor>,
}

/// Incremental smoothing and mapping. gtsam_points: `ISAM2Ext`.
///
/// See the [crate] documentation for how it works.
///
/// After an [`IndeterminantSystem`] error the internal state is inconsistent, and the object can only
/// be dropped. [`crate::FixedLagSmootherWithFallback`] shows how to recover.
#[derive(Clone)]
pub struct Isam2 {
    params: Isam2Params,
    update_count: usize,

    /// Removing a factor leaves an empty slot, so that the others keep their numbers.
    slots: Vec<Option<Slot>>,
    /// Which slots involve each variable.
    index: VariableIndex,
    pub(crate) tree: BayesTree,

    /// The linearization point. GTSAM: `theta_`.
    linearization_point: Values,
    /// The solution of the linear system. The estimate is `linearization_point ⊞ delta`.
    delta: VectorValues,
    /// Variables that were eliminated again since `delta` was computed.
    replaced: BTreeSet<Key>,
    /// Variables whose linearization point must not change, because a marginal factor depends on it.
    /// GTSAM: `fixedVariables_`.
    fixed: BTreeSet<Key>,
}

impl Isam2 {
    /// # Panics
    /// If `relinearize_skip` is zero.
    pub fn new(params: Isam2Params) -> Self {
        assert!(params.relinearize_skip > 0, "relinearize_skip is zero");
        Self {
            params,
            update_count: 0,
            slots: Vec::new(),
            index: VariableIndex::default(),
            tree: BayesTree::default(),
            linearization_point: Values::new(),
            delta: VectorValues::new(),
            replaced: BTreeSet::new(),
            fixed: BTreeSet::new(),
        }
    }

    pub fn params(&self) -> Isam2Params {
        self.params
    }

    pub fn tree(&self) -> &BayesTree {
        &self.tree
    }

    pub fn linearization_point(&self) -> &Values {
        &self.linearization_point
    }

    /// The factors, including the empty slots of removed ones. GTSAM: `getFactorsUnsafe`.
    pub fn factor_slots(&self) -> impl ExactSizeIterator<Item = Option<&dyn Factor>> {
        self.slots
            .iter()
            .map(|slot| slot.as_ref().map(|slot| &*slot.factor))
    }

    /// Adds factors and variables, and updates the Bayes tree. Without input, this only improves the
    /// linearization points.
    ///
    /// `new_values` are the initial values of the variables that are not known yet.
    ///
    /// # Panics
    /// If a factor refers to an unknown variable, or a new variable exists already.
    pub fn update(
        &mut self,
        new_factors: FactorGraph,
        new_values: Values,
        params: &Isam2UpdateParams,
    ) -> Result<Isam2Result, IndeterminantSystem> {
        self.update_count += 1;
        let relinearize = self
            .update_count
            .is_multiple_of(self.params.relinearize_skip);
        let mut result = Isam2Result::default();

        for (key, &value) in new_values.iter() {
            let exists = self.linearization_point.get(key).is_some();
            assert!(!exists, "variable {key} exists already");
            self.linearization_point.insert(key, value);
            self.delta.insert(key, DVector::zeros(value.dim()));
        }

        // The variables that the new factors tell something about.
        let mut observed = params.extra_reeliminated_keys.clone();
        for factor in new_factors.into_factors() {
            observed.extend(factor.keys());
            self.add_factor(factor, None);
        }

        // All variables whose cliques have to be eliminated again.
        let mut marked = observed.clone();
        if relinearize {
            // This is the δ from before the new factors, so they never cause a relinearization.
            self.update_delta(false)?;
            let moving = self.keys_above_threshold();
            marked.extend(&moving);
            self.mark_dependent_cliques(&moving, &mut marked);
            self.move_linearization_point(&moving);
            result.variables_relinearized = marked.len();
        }
        self.linearize_outdated_factors();

        if !marked.is_empty() {
            self.recalculate(&marked, &observed, params, &mut result)?;
        }
        Ok(result)
    }

    /// Puts a factor into the first empty slot, or at the end. GTSAM: `add_factors`.
    pub(crate) fn add_factor(&mut self, factor: Box<dyn Factor>, linear: Option<GaussianFactor>) {
        let empty = self.slots.iter().position(Option::is_none);
        let i = empty.unwrap_or(self.slots.len());
        if i == self.slots.len() {
            self.slots.push(None);
        }
        self.index.insert(i, factor.keys());
        self.slots[i] = Some(Slot { factor, linear });
    }

    /// GTSAM: `CheckRelinearizationFull`.
    fn keys_above_threshold(&self) -> BTreeSet<Key> {
        let threshold = self.params.relinearize_threshold;
        let above = self.delta.iter().filter(|(_, d)| d.amax() >= threshold);
        let above: BTreeSet<Key> = above.map(|(&key, _)| key).collect();
        &above - &self.fixed
    }

    /// Marks the frontal variables of all cliques with a parent in `moving`.
    /// GTSAM: `ISAM2Clique::findAll`, called "fluid" in the paper.
    ///
    /// A factor of a moving variable `x` is stored in the clique where its first variable is frontal.
    /// `x` is either frontal there too, or a parent. So these are exactly the cliques whose own
    /// factors change.
    fn mark_dependent_cliques(&self, moving: &BTreeSet<Key>, marked: &mut BTreeSet<Key>) {
        for id in self.tree.top_down() {
            let conditional = &self.tree[id].conditional;
            if conditional.parents().iter().any(|p| moving.contains(p)) {
                marked.extend(conditional.frontals());
            }
        }
    }

    /// Makes the current estimate of some variables their new linearization point. `delta` stays as it
    /// is, it will be replaced after the elimination.
    fn move_linearization_point(&mut self, moving: &BTreeSet<Key>) {
        for &key in moving {
            let moved = self.linearization_point[key].retract(self.delta[&key].as_view());
            self.linearization_point.insert(key, moved);
            for &i in self.index.factors(key) {
                self.slots[i].as_mut().expect("indexed").linear = None;
            }
        }
    }

    /// All factors are linearized here, in one batch. That can run in parallel or on the GPU, see
    /// [`linearize`].
    ///
    /// C++ linearizes everything again when it redoes the whole tree, although a factor whose
    /// variables have not moved gives the same result.
    fn linearize_outdated_factors(&mut self) {
        let slots = self.slots.iter_mut().flatten();
        let (factors, linear): (Vec<_>, Vec<_>) = slots
            .filter(|slot| slot.linear.is_none())
            .map(|slot| (&mut *slot.factor as &mut dyn Factor, &mut slot.linear))
            .unzip();
        let results = linearize(factors, &self.linearization_point);
        for (linear, result) in linear.into_iter().zip(results) {
            *linear = Some(result);
        }
    }

    /// Replaces the cliques of the variables `marked` and everything above.
    /// GTSAM: `ISAM2::recalculate`.
    fn recalculate(
        &mut self,
        marked: &BTreeSet<Key>,
        observed: &BTreeSet<Key>,
        params: &Isam2UpdateParams,
        result: &mut Isam2Result,
    ) -> Result<(), IndeterminantSystem> {
        let (removed, mut orphans) = self.tree.remove_top(marked);
        let batch = removed.len() as f64 >= self.linearization_point.len() as f64 * BATCH_FRACTION;

        let index;
        let mut factors: Vec<Option<&GaussianFactor>>;
        if batch {
            self.tree.clear();
            orphans.clear();
            index = self.index.clone();
            factors = self.slots.iter().map(|slot| linear(slot)).collect();
            result.variables_reeliminated = index.keys().count();
            result.factors_recalculated = factors.len();
        } else {
            // All factors that only involve affected variables. The others are part of the orphans.
            let affected: BTreeSet<Key> = removed.iter().chain(observed).copied().collect();
            let candidates = affected.iter().flat_map(|&key| self.index.factors(key));
            let candidates: BTreeSet<usize> = candidates.copied().collect();
            factors = candidates
                .into_iter()
                .map(|i| linear(&self.slots[i]))
                .filter(|f| f.is_some_and(|f| f.keys().iter().all(|key| affected.contains(key))))
                .collect();
            result.variables_reeliminated = removed.len() + observed.len();
            result.factors_recalculated = factors.len();

            // What the orphans say about the affected variables.
            let separator_factors = orphans.iter().map(|&id| &self.tree[id].separator_factor);
            factors.extend(separator_factors.clone().map(Some));

            // C++ adds a second, symbolic factor for each orphan. It makes no difference for the
            // solution, but `colamd` sees it and finds these variables more expensive.
            let linear = factors.iter().flatten().copied();
            let keys = linear.chain(separator_factors).map(|factor| factor.keys());
            index = VariableIndex::new(keys);
            factors.resize(factors.len() + orphans.len(), None);
        }

        let ordering = match &params.constrained_keys {
            Some(groups) => colamd_constrained(&index, groups),
            None => {
                // The variables that were just observed will probably be observed again. The closer
                // they are to the root, the less has to be redone.
                let group = usize::from(observed.len() < index.keys().count());
                let groups = observed.iter().map(|&key| (key, group)).collect();
                colamd_constrained(&index, &groups)
            }
        };
        let clusters = plan(&factors, &index, &ordering);
        let eliminated = eliminate_clusters(&clusters, &factors)?;

        // Turn the clusters into cliques. An orphan becomes a child of the clique that uses its
        // separator factor.
        let first_orphan = factors.len() - 2 * orphans.len();
        let first_id = self.tree.next_id();
        for (cluster, (conditional, separator_factor)) in clusters.iter().zip(eliminated) {
            let children = cluster.children.iter().map(|&child| first_id + child);
            let adopted = cluster.factors.iter();
            let adopted = adopted.filter_map(|&i| orphans.get(i.checked_sub(first_orphan)?));
            let adopted = adopted.copied();
            let children: Vec<CliqueId> = children.chain(adopted).collect();
            self.replaced.extend(conditional.frontals());
            self.tree.add(conditional, separator_factor, children);
        }
        Ok(())
    }

    /// Solves the Bayes tree for `delta`, from the roots down. GTSAM: `updateDelta`.
    ///
    /// With `full`, every clique is solved. Otherwise this is the *wildfire* algorithm: a clique is
    /// only solved if it is new, or if one of its parents changed by at least
    /// [`WILDFIRE_THRESHOLD`]. Where the fire dies out, everything below keeps its old solution.
    ///
    /// A clique whose change is too small to go on keeps the new solution nevertheless. GTSAM means to
    /// restore the old one, but `restoreFromOriginals` in `ISAM2Clique.cpp` only writes to a copy.
    fn update_delta(&mut self, full: bool) -> Result<(), IndeterminantSystem> {
        let mut changed: BTreeSet<Key> = BTreeSet::new();
        let mut stack = self.tree.roots().to_vec();
        while let Some(id) = stack.pop() {
            let clique = &self.tree[id];
            let (frontals, parents) = (clique.conditional.frontals(), clique.conditional.parents());
            // All frontal variables of a clique are replaced at once.
            let replaced = self.replaced.contains(&frontals[0]);
            if !(full || replaced || parents.iter().any(|p| changed.contains(p))) {
                continue;
            }

            let old: Vec<DVector<f64>> = frontals.iter().map(|f| self.delta[f].clone()).collect();
            clique.conditional.solve(&mut self.delta)?;
            let mut steps = frontals
                .iter()
                .zip(&old)
                .map(|(f, old)| &self.delta[f] - old);
            if replaced || steps.any(|step| step.amax() >= WILDFIRE_THRESHOLD) {
                changed.extend(frontals);
            }
            stack.extend(&clique.children);
        }
        self.replaced.clear();
        Ok(())
    }

    /// The step from the linearization point to the estimate. GTSAM: `getDelta`.
    ///
    /// Computed when it is needed, hence `&mut self`. How often this is called can influence the
    /// result slightly: the wildfire threshold applies to the change since the last call. With
    /// `relinearize_skip = 1` it makes no difference, since every update calls it.
    pub fn delta(&mut self) -> Result<&VectorValues, IndeterminantSystem> {
        if !self.replaced.is_empty() {
            self.update_delta(false)?;
        }
        Ok(&self.delta)
    }

    /// The current estimate of all variables.
    pub fn calculate_estimate(&mut self) -> Result<Values, IndeterminantSystem> {
        self.delta()?;
        Ok(self.linearization_point.retract(&self.delta))
    }

    /// The current estimate of one variable, faster than all of them.
    ///
    /// # Panics
    /// If the variable does not exist.
    pub fn calculate_estimate_of(&mut self, key: Key) -> Result<Variable, IndeterminantSystem> {
        self.delta()?;
        Ok(self.linearization_point[key].retract(self.delta[&key].as_view()))
    }

    /// The estimate without the wildfire approximation. It still depends on the linearization points.
    pub fn calculate_best_estimate(&mut self) -> Result<Values, IndeterminantSystem> {
        self.update_delta(true)?;
        self.calculate_estimate()
    }

    /// Covariance matrix of a single variable, see [`marginal_covariance`]. Only the cliques between
    /// the variable and the root are involved.
    ///
    /// # Panics
    /// If the variable does not exist.
    pub fn marginal_covariance(&self, key: Key) -> DMatrix<f64> {
        let path = self.tree.clique_of(key).into_iter();
        let path = path.flat_map(|clique| self.tree.path_to_root(clique));
        marginal_covariance(path.map(|id| &self.tree[id].conditional), key)
    }

    /// The linearized factor in slot `i`.
    pub(crate) fn linear_factor(&self, i: usize) -> &GaussianFactor {
        linear(&self.slots[i]).expect("the slot is in use")
    }

    /// The slots of the factors that involve a variable.
    pub(crate) fn slots_of(&self, key: Key) -> &[usize] {
        self.index.factors(key)
    }

    pub(crate) fn remove_factor(&mut self, i: usize) {
        let slot = self.slots[i].take().expect("the slot is in use");
        self.index.remove(i, slot.factor.keys());
    }

    /// Keeps the linearization point of these variables from now on.
    pub(crate) fn fix_linearization_point(&mut self, keys: &[Key]) {
        self.fixed.extend(keys);
    }

    /// Forgets a variable that is not in the tree or in a factor any more.
    pub(crate) fn remove_variable(&mut self, key: Key) {
        self.index.remove_variable(key);
        self.linearization_point.remove(key);
        self.delta.remove(&key);
        self.replaced.remove(&key);
        self.fixed.remove(&key);
    }
}

fn linear(slot: &Option<Slot>) -> Option<&GaussianFactor> {
    let slot = slot.as_ref()?;
    Some(slot.linear.as_ref().expect("all factors are linearized"))
}
