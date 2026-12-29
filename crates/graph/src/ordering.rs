use std::collections::BTreeMap;

use glim_ccolamd::ccolamd;

use crate::values::Key;

/// The factors that each variable is involved in. GTSAM: `VariableIndex`.
#[derive(Debug, Clone, Default)]
pub struct VariableIndex {
    factors: BTreeMap<Key, Vec<usize>>,
    n_factors: usize,
}

impl VariableIndex {
    /// From the keys of each factor.
    pub fn new<'a>(factors: impl IntoIterator<Item = &'a [Key]>) -> Self {
        let mut index = Self::default();
        for (i, keys) in factors.into_iter().enumerate() {
            index.insert(i, keys);
        }
        index
    }

    /// Adds factor number `factor`. GTSAM: `augment`.
    pub fn insert(&mut self, factor: usize, keys: &[Key]) {
        for &key in keys {
            self.factors.entry(key).or_default().push(factor);
        }
        self.n_factors = self.n_factors.max(factor + 1);
    }

    /// Removes factor number `factor`, which has these keys. The other factors keep their numbers.
    pub fn remove(&mut self, factor: usize, keys: &[Key]) {
        for key in keys {
            if let Some(factors) = self.factors.get_mut(key) {
                factors.retain(|&i| i != factor);
            }
        }
    }

    /// Forgets a variable that no factor depends on any more. GTSAM: `removeUnusedVariables`.
    pub fn remove_variable(&mut self, key: Key) {
        self.factors.remove(&key);
    }

    /// The factors of a variable, in the order in which they were added.
    pub fn factors(&self, key: Key) -> &[usize] {
        self.factors.get(&key).map_or(&[], Vec::as_slice)
    }

    /// All variables, sorted.
    pub fn keys(&self) -> impl Iterator<Item = Key> {
        self.factors.keys().copied()
    }
}

/// An elimination order that keeps the factorization sparse. GTSAM: `Ordering::Colamd`.
pub fn colamd(index: &VariableIndex) -> Vec<Key> {
    colamd_constrained(index, &BTreeMap::new())
}

/// Like [`colamd`], but the variables are eliminated group by group in increasing order. Variables
/// without an entry are in group 0. GTSAM: `Ordering::ColamdConstrained`.
///
/// Incremental smoothing uses this to put the newest variables last, where they are cheap to change,
/// and the ones to marginalize first.
///
/// # Panics
/// If a group is larger than the number of variables.
pub fn colamd_constrained(index: &VariableIndex, groups: &BTreeMap<Key, usize>) -> Vec<Key> {
    let keys: Vec<Key> = index.keys().collect();
    let columns = index.factors.values().cloned().collect();
    let groups: Vec<usize> = keys
        .iter()
        .map(|key| groups.get(key).copied().unwrap_or(0))
        .collect();
    let order = ccolamd(index.n_factors, columns, &groups);
    order.into_iter().map(|column| keys[column]).collect()
}
