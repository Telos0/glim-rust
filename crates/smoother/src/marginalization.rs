use std::collections::{BTreeMap, BTreeSet};

use glim_graph::factors::LinearContainer;
use glim_graph::{GaussianFactor, HessianFactor, IndeterminantSystem, Key, eliminate};

use crate::bayes_tree::{BayesTree, CliqueId};
use crate::isam2::Isam2;

impl Isam2 {
    /// Removes variables, and replaces their factors by *marginal factors* on their neighbors.
    ///
    /// Eliminating a variable splits the cost into its conditional and a factor on its separator. The
    /// conditional can be dropped, because nobody asks for the variable any more. So nothing has to be
    /// computed for a clique that disappears as a whole: its marginal factor is the
    /// `separator_factor` that it already has.
    ///
    /// A marginal factor is a quadratic function around the current linearization point. This point
    /// can not change any more, so the variables of marginal factors are *fixed*: they still get
    /// better estimates, but are never linearized again.
    ///
    /// # Panics
    /// If the variables are not *leaves*, that is if another variable was eliminated before them and
    /// depends on them. [`keys_to_reeliminate`] and an ordering constraint prevent this.
    pub fn marginalize_leaves(
        &mut self,
        leaves: &BTreeSet<Key>,
    ) -> Result<(), IndeterminantSystem> {
        // By the first variable of the clique that they belong to.
        let mut marginals: BTreeMap<Key, Vec<GaussianFactor>> = BTreeMap::new();
        let is_leaf = |key: &Key| leaves.contains(key);

        for &key in leaves {
            // Start at the highest clique with something to remove, which can be above the one of `key`.
            // If that is split and the clique of `key` does not depend on the removed part, it is still
            // there afterwards, hence the loop. C++ does not check this and throws an exception later
            // (`removeUnusedVariables`), although the request was valid.
            while let Some(mut id) = self.tree.clique_of(key) {
                while let Some(parent) = self.tree[id].parent
                    && is_leaf(&self.tree[parent].conditional.frontals()[0])
                {
                    id = parent;
                }

                let clique = &self.tree[id];
                let frontals = clique.conditional.frontals();
                let first = frontals[0];
                let n = frontals.iter().take_while(|key| is_leaf(key)).count();
                assert!(n > 0, "variable {key} is not a leaf");

                if n == frontals.len() {
                    if let Some(parent) = clique.parent {
                        let marginal = clique.separator_factor.clone();
                        let parent = self.tree[parent].conditional.frontals()[0];
                        marginals.entry(parent).or_default().push(marginal);
                    }
                    self.remove_leaf_subtree(id, leaves);
                } else {
                    let marginal = self.marginalize_first_frontals(id, n, leaves)?;
                    marginals.entry(first).or_default().push(marginal.into());
                }
            }
        }

        // The factors of the removed variables are now part of the marginal factors.
        let summarized = leaves.iter().flat_map(|&key| self.slots_of(key));
        for i in summarized.copied().collect::<BTreeSet<usize>>() {
            self.remove_factor(i);
        }
        for marginal in marginals.into_values().flatten() {
            let GaussianFactor::Hessian(hessian) = &marginal else {
                unreachable!("elimination returns Hessian factors");
            };
            self.fix_linearization_point(marginal.keys());
            let factor = LinearContainer::new(hessian.clone(), self.linearization_point());
            self.add_factor(Box::new(factor), Some(marginal));
        }
        for &key in leaves {
            self.remove_variable(key);
        }
        Ok(())
    }

    /// Removes the first `n` of several frontal variables of a clique, together with the subtrees that
    /// depend on them. Returns the marginal factor.
    ///
    /// The conditional of the other variables remains valid. But there is no stored factor for this
    /// case, so the first variables are eliminated once more on their own. That takes all factors that
    /// involve them, where those of the subtrees are represented by the separator factors.
    fn marginalize_first_frontals(
        &mut self,
        id: CliqueId,
        n: usize,
        leaves: &BTreeSet<Key>,
    ) -> Result<HessianFactor, IndeterminantSystem> {
        let clique = &self.tree[id];
        let removed = clique.conditional.frontals()[..n].to_vec();
        let children = clique.children.iter().copied();
        let dependent: Vec<CliqueId> = children
            .filter(|&child| depends_on(&self.tree, child, leaves))
            .collect();

        let mut own_factors: BTreeSet<usize> = BTreeSet::new();
        for &key in &removed {
            own_factors.extend(self.slots_of(key));
        }
        let mut factors = Vec::new();
        for child in dependent {
            factors.push(self.tree[child].separator_factor.clone());
            for key in self.remove_leaf_subtree(child, leaves) {
                for i in self.slots_of(key) {
                    own_factors.remove(i);
                }
            }
        }
        let own_factors = own_factors.into_iter().map(|i| self.linear_factor(i));
        let factors: Vec<&GaussianFactor> = factors.iter().chain(own_factors).collect();
        let (_, marginal) = eliminate(&factors, &removed)?;

        self.tree.remove_first_frontals(id, n);
        Ok(marginal)
    }

    /// Removes a clique and everything below from the tree. Returns the frontal variables.
    fn remove_leaf_subtree(&mut self, id: CliqueId, leaves: &BTreeSet<Key>) -> Vec<Key> {
        let mut removed = Vec::new();
        for clique in self.tree.remove_subtree(id) {
            removed.extend(clique.conditional.frontals());
        }
        for key in &removed {
            assert!(
                leaves.contains(key),
                "variable {key} depends on a variable that is marginalized"
            );
        }
        removed
    }
}

/// The variables that have to be eliminated again before `leaves` can be marginalized. With the
/// constraint to eliminate `leaves` first, they will really become leaves.
/// GTSAM: `BayesTreeMarginalizationHelper::gatherAdditionalKeysToReEliminate`.
///
/// Such a constraint only has an effect on variables that are eliminated again, and most of the tree
/// normally stays as it is. A clique with variables to remove is in the way if
/// - variables that stay come before variables to remove, or
/// - a child depends on a variable to remove, and there are variables that stay in the subtree of
///   that child. Then the cliques on the way to those have to be redone as well.
///
/// The result of GTSAM can depend on the memory addresses of the cliques, which determine the order in
/// which it visits them. Here the order is that of the keys.
pub fn keys_to_reeliminate(tree: &BayesTree, leaves: &BTreeSet<Key>) -> BTreeSet<Key> {
    // Cliques with variables that stay, in themselves or below.
    let mut stays: BTreeSet<CliqueId> = BTreeSet::new();
    for id in tree.top_down().into_iter().rev() {
        let clique = &tree[id];
        let mut frontals = clique.conditional.frontals().iter();
        if frontals.any(|key| !leaves.contains(key))
            || clique.children.iter().any(|child| stays.contains(child))
        {
            stays.insert(id);
        }
    }

    let mut cliques: BTreeSet<CliqueId> = BTreeSet::new();
    for id in leaves.iter().filter_map(|&key| tree.clique_of(key)) {
        if cliques.contains(&id) {
            continue;
        }
        let clique = &tree[id];
        let frontals = clique.conditional.frontals();
        let first_that_stays = frontals.iter().position(|key| !leaves.contains(key));
        let last_leaf = frontals.iter().rposition(|key| leaves.contains(key));
        let wrong_order = first_that_stays.is_some_and(|first| Some(first) < last_leaf);

        let own_leaves: BTreeSet<Key> = frontals.iter().copied().collect();
        let own_leaves = &own_leaves & leaves;
        let mut children = clique.children.iter();
        if wrong_order || children.any(|&c| stays.contains(&c) && depends_on(tree, c, &own_leaves))
        {
            cliques.insert(id);
            let children = clique.children.iter().copied();
            let mut stack: Vec<CliqueId> =
                children.filter(|&c| depends_on(tree, c, leaves)).collect();
            while let Some(id) = stack.pop() {
                if stays.contains(&id) && cliques.insert(id) {
                    stack.extend(&tree[id].children);
                }
            }
        }
    }
    let conditionals = cliques.iter().map(|&id| &tree[id].conditional);
    conditionals
        .flat_map(|conditional| conditional.frontals())
        .copied()
        .collect()
}

/// Whether one of `keys` is a parent variable of the clique.
fn depends_on(tree: &BayesTree, clique: CliqueId, keys: &BTreeSet<Key>) -> bool {
    let parents = tree[clique].conditional.parents();
    parents.iter().any(|key| keys.contains(key))
}
