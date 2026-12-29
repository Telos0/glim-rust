use std::collections::BTreeMap;
use std::ops::Index;

use glim_graph::{GaussianConditional, GaussianFactor, Key};

/// Identifies a clique as long as it exists. Never reused.
pub type CliqueId = usize;

/// Variables that were eliminated together, and what that produced. GTSAM: `ISAM2Clique`.
#[derive(Debug, Clone)]
pub struct Clique {
    /// The solution of the *frontal* variables as a function of the *parents* (also called the
    /// *separator*). The parents are variables of the cliques above.
    pub conditional: GaussianConditional,
    /// What the whole subtree below and including this clique says about the parents. This is the
    /// message that was passed upwards during the elimination. GTSAM: `cachedFactor`.
    ///
    /// As long as nothing changes in the subtree, this factor replaces it when the cliques above are
    /// eliminated again.
    pub separator_factor: GaussianFactor,
    pub parent: Option<CliqueId>,
    pub children: Vec<CliqueId>,
}

/// The result of an elimination, as a forest of cliques. GTSAM: `BayesTree`.
///
/// The cliques refer to each other by number, which avoids reference counting and lets different
/// threads read the tree.
#[derive(Debug, Clone, Default)]
pub struct BayesTree {
    cliques: BTreeMap<CliqueId, Clique>,
    /// The clique in which each variable is frontal.
    clique_of: BTreeMap<Key, CliqueId>,
    roots: Vec<CliqueId>,
    next_id: CliqueId,
}

impl Index<CliqueId> for BayesTree {
    type Output = Clique;

    fn index(&self, id: CliqueId) -> &Clique {
        &self.cliques[&id]
    }
}

impl BayesTree {
    /// The clique in which the variable is frontal. Every variable has exactly one, unless no factor
    /// involves it.
    pub fn clique_of(&self, key: Key) -> Option<CliqueId> {
        self.clique_of.get(&key).copied()
    }

    /// There are several roots if the graph is not connected.
    pub fn roots(&self) -> &[CliqueId] {
        &self.roots
    }

    /// All cliques, each one after its parent.
    pub fn top_down(&self) -> Vec<CliqueId> {
        self.descendants(self.roots.clone())
    }

    /// `cliques` and everything below, each one after its parent.
    fn descendants(&self, mut cliques: Vec<CliqueId>) -> Vec<CliqueId> {
        let mut next = 0;
        while next < cliques.len() {
            cliques.extend(&self[cliques[next]].children);
            next += 1;
        }
        cliques
    }

    /// The clique, its parent, and so on up to the root.
    pub fn path_to_root(&self, clique: CliqueId) -> impl Iterator<Item = CliqueId> {
        std::iter::successors(Some(clique), |&id| self[id].parent)
    }

    /// Adds a clique as a new root above `children`, which must not have a parent yet.
    pub(crate) fn add(
        &mut self,
        conditional: GaussianConditional,
        separator_factor: GaussianFactor,
        children: Vec<CliqueId>,
    ) {
        let id = self.next_id;
        self.next_id += 1;

        self.roots.retain(|root| !children.contains(root));
        self.roots.push(id);
        for child in &children {
            self.get_mut(*child).parent = Some(id);
        }
        for &key in conditional.frontals() {
            self.clique_of.insert(key, id);
        }
        let clique = Clique {
            conditional,
            separator_factor,
            parent: None,
            children,
        };
        self.cliques.insert(id, clique);
    }

    /// The number that the next clique will get.
    pub(crate) fn next_id(&self) -> CliqueId {
        self.next_id
    }

    /// Removes all cliques.
    pub(crate) fn clear(&mut self) {
        self.cliques.clear();
        self.clique_of.clear();
        self.roots.clear();
    }

    /// Removes the cliques of the given variables and everything above them. GTSAM: `removeTop`.
    ///
    /// Returns the variables of these cliques, and the *orphans*: the subtrees that hung below them
    /// and are not changed. They stay stored but have no parent, until [`Self::add`] attaches them
    /// again.
    pub(crate) fn remove_top<'a>(
        &mut self,
        keys: impl IntoIterator<Item = &'a Key>,
    ) -> (Vec<Key>, Vec<CliqueId>) {
        let mut removed = Vec::new();
        let mut orphans: Vec<CliqueId> = Vec::new();
        for &key in keys {
            // The clique is already gone if it was above another one.
            let Some(clique) = self.clique_of(key) else {
                continue;
            };
            let path: Vec<CliqueId> = self.path_to_root(clique).collect();
            for id in path.into_iter().rev() {
                // Its parent has just been removed, so it is an orphan or a root.
                orphans.retain(|&orphan| orphan != id);
                self.roots.retain(|&root| root != id);
                let clique = self.remove(id);
                for &child in &clique.children {
                    self.get_mut(child).parent = None;
                }
                orphans.splice(0..0, clique.children);
                removed.extend(clique.conditional.frontals());
            }
        }
        (removed, orphans)
    }

    /// Removes a clique and everything below. GTSAM: `removeSubtree`.
    pub(crate) fn remove_subtree(&mut self, root: CliqueId) -> Vec<Clique> {
        match self[root].parent {
            Some(parent) => {
                let siblings = &mut self.get_mut(parent).children;
                siblings.retain(|&child| child != root);
            }
            None => self.roots.retain(|&id| id != root),
        }
        let subtree = self.descendants(vec![root]);
        subtree.into_iter().map(|id| self.remove(id)).collect()
    }

    /// Removes the first `n` frontal variables of a clique. No conditional below may depend on them.
    pub(crate) fn remove_first_frontals(&mut self, id: CliqueId, n: usize) {
        let clique = self.cliques.get_mut(&id).expect("the clique exists");
        for key in &clique.conditional.frontals()[..n] {
            self.clique_of.remove(key);
        }
        clique.conditional = clique.conditional.without_first_frontals(n);
    }

    /// Forgets a clique without updating its neighbors.
    fn remove(&mut self, id: CliqueId) -> Clique {
        let clique = self.cliques.remove(&id).expect("the clique exists");
        for key in clique.conditional.frontals() {
            self.clique_of.remove(key);
        }
        clique
    }

    fn get_mut(&mut self, id: CliqueId) -> &mut Clique {
        self.cliques.get_mut(&id).expect("the clique exists")
    }
}
