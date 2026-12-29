use std::collections::{BTreeMap, BTreeSet};

use glim_graph::{
    GaussianConditional, GaussianFactor, IndeterminantSystem, Key, VariableIndex, eliminate,
};

/// Variables that will be eliminated together, a clique before its elimination.
/// GTSAM: `ClusterTree::Cluster`.
#[derive(Debug, Default)]
pub(crate) struct Cluster {
    /// In elimination order.
    pub frontals: Vec<Key>,
    /// The factors that no cluster below has used.
    pub factors: Vec<usize>,
    /// The clusters whose separator factors go into this one.
    pub children: Vec<usize>,
}

/// Plans the elimination: which variables to eliminate together, and what depends on what. Children
/// come before their parents in the result.
/// GTSAM: the constructors of `EliminationTree` and `JunctionTree`.
///
/// 1. *Elimination tree*, one node per variable. A factor belongs to the first of its variables in
///    the elimination order. Eliminating a variable leaves a new factor on its *separator*, all other
///    variables that it shares a factor with. The first one of these takes over the new factor and
///    becomes the parent.
/// 2. *Junction tree*. If the separator of a child consists of just its parent and the separator of
///    the parent, then eliminating both at once does not make the matrix denser. They are merged,
///    since one large dense step is faster than two small ones.
///
/// Only the sparsity pattern is used. `index` tells which of the `factors` involve a variable. The
/// order in which it lists them determines the order of the children, and with it the order of merged
/// variables within a clique.
pub(crate) fn plan(
    factors: &[Option<&GaussianFactor>],
    index: &VariableIndex,
    ordering: &[Key],
) -> Vec<Cluster> {
    let n = ordering.len();
    let mut parents: Vec<Option<usize>> = vec![None; n];
    // The variable that was the last to use each factor.
    let mut last_use: Vec<Option<usize>> = vec![None; factors.len()];
    let mut separators: Vec<BTreeSet<Key>> = Vec::with_capacity(n);
    // `None` if merged into the parent.
    let mut clusters: Vec<Option<Cluster>> = Vec::with_capacity(n);

    for (j, &key) in ordering.iter().enumerate() {
        let mut cluster = Cluster::default();
        let mut separator = BTreeSet::new();
        let mut children = Vec::new();
        for &i in index.factors(key) {
            match last_use[i].replace(j) {
                None => {
                    cluster.factors.push(i);
                    separator.extend(factors[i].map_or(&[][..], |factor| factor.keys()));
                }
                Some(user) => {
                    // The factor is part of what the subtree of its last user leaves over.
                    let mut root = user;
                    while let Some(parent) = parents[root] {
                        root = parent;
                    }
                    if root != j {
                        parents[root] = Some(j);
                        children.push(root);
                        separator.extend(&separators[root]);
                    }
                }
            }
        }
        separator.remove(&key);

        // At most one child is merged: two children do not depend on each other, so in a common dense
        // matrix the block between them would be zero.
        let mut merged = false;
        for child in children {
            if !merged && separators[child].len() == 1 + separator.len() {
                let child = clusters[child].take().expect("has only one parent");
                cluster.frontals = child.frontals;
                cluster.factors.extend(child.factors);
                cluster.children.extend(child.children);
                merged = true;
            } else {
                cluster.children.push(child);
            }
        }
        cluster.frontals.push(key);

        separators.push(separator);
        clusters.push(Some(cluster));
    }

    // Close the gaps that the merged clusters left.
    let mut new_position = BTreeMap::new();
    let mut result = Vec::new();
    for (j, cluster) in clusters.into_iter().enumerate() {
        if let Some(mut cluster) = cluster {
            for child in &mut cluster.children {
                *child = new_position[child];
            }
            new_position.insert(j, result.len());
            result.push(cluster);
        }
    }
    result
}

/// Does the dense linear algebra for each cluster: adds up its factors and those that its children
/// left over, and eliminates its frontal variables. Returns the conditional and the remaining factor
/// on the separator. GTSAM: `EliminatableClusterTree::eliminate`.
///
/// Clusters of different subtrees are independent, but there is nothing to gain from running them in
/// parallel: the graphs of GLIM are chains, so most of the time (93 % in the odometry) goes into the
/// longest path from a leaf to the root. A cluster takes about 10 µs.
pub(crate) fn eliminate_clusters(
    clusters: &[Cluster],
    factors: &[Option<&GaussianFactor>],
) -> Result<Vec<(GaussianConditional, GaussianFactor)>, IndeterminantSystem> {
    let mut results: Vec<(GaussianConditional, GaussianFactor)> =
        Vec::with_capacity(clusters.len());
    for cluster in clusters {
        let own_factors = cluster.factors.iter().filter_map(|&i| factors[i]);
        let from_children = cluster.children.iter().map(|&child| &results[child].1);
        let gathered: Vec<&GaussianFactor> = own_factors.chain(from_children).collect();
        let (conditional, remaining) = eliminate(&gathered, &cluster.frontals)?;
        results.push((conditional, remaining.into()));
    }
    Ok(results)
}
