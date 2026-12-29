use std::collections::BTreeMap;

use nalgebra::DVector;

use crate::conditional::GaussianBayesNet;
use crate::gaussian_factor::{GaussianFactor, HessianFactor, IndeterminantSystem, eliminate};
use crate::values::{Key, VectorValues};

/// The sum of linear factors, a sparse linear least-squares problem. GTSAM: `GaussianFactorGraph`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GaussianFactorGraph {
    pub factors: Vec<GaussianFactor>,
}

impl GaussianFactorGraph {
    /// Sum of the costs at `x`.
    pub fn error(&self, x: &VectorValues) -> f64 {
        self.factors.iter().map(|factor| factor.error(x)).sum()
    }

    /// The whole system as a single dense factor, with the variables sorted by key. Its Gauss-Newton
    /// step solves `G x = g`. GTSAM: `augmentedHessian`.
    pub fn to_dense(&self) -> HessianFactor {
        HessianFactor::sum(&self.factors.iter().collect::<Vec<_>>(), &[])
    }

    /// The diagonal of the Hessian matrix, by variable. GTSAM: `hessianDiagonal`.
    pub fn hessian_diagonal(&self) -> VectorValues {
        let mut diagonal = VectorValues::new();
        for factor in &self.factors {
            for (key, range) in factor.columns().iter() {
                let block: DVector<f64> = match factor {
                    GaussianFactor::Jacobian(f) => {
                        let columns = f.augmented_jacobian().columns_range(range);
                        DVector::from_iterator(
                            columns.ncols(),
                            columns.column_iter().map(|column| column.norm_squared()),
                        )
                    }
                    GaussianFactor::Hessian(f) => f.hessian().diagonal().rows_range(range).into(),
                };
                diagonal
                    .entry(key)
                    .and_modify(|sum| *sum += &block)
                    .or_insert(block);
            }
        }
        diagonal
    }

    /// Eliminates all variables in the given order. GTSAM: `eliminateSequential`.
    ///
    /// Eliminating a variable replaces its factors by a new factor on their other variables. Whoever
    /// comes next among those, in elimination order, has to wait for the new factor and takes it over.
    /// "Takes over from" makes a tree, GTSAM's `EliminationTree`. Independent branches could be
    /// eliminated in parallel, and a change of one factor only affects the path from its first
    /// variable to the root. The latter is the idea behind iSAM2.
    ///
    /// # Panics
    /// If `ordering` does not contain exactly the variables of the graph.
    pub fn eliminate_sequential(
        &self,
        ordering: &[Key],
    ) -> Result<GaussianBayesNet, IndeterminantSystem> {
        let position: BTreeMap<Key, usize> = ordering.iter().copied().zip(0..).collect();
        // The first variable that will be eliminated from a factor.
        let first = |keys: &[Key]| keys.iter().map(|key| position[key]).min();

        let mut own_factors = vec![Vec::new(); ordering.len()];
        for factor in &self.factors {
            if let Some(i) = first(factor.keys()) {
                own_factors[i].push(factor);
            }
        }
        // The factors left over by the children in the elimination tree.
        let mut child_factors: Vec<Vec<GaussianFactor>> = vec![Vec::new(); ordering.len()];

        let mut conditionals = Vec::with_capacity(ordering.len());
        for (i, &key) in ordering.iter().enumerate() {
            let mut factors = std::mem::take(&mut own_factors[i]);
            let from_children = std::mem::take(&mut child_factors[i]);
            factors.extend(&from_children);

            let (conditional, remaining) = eliminate(&factors, &[key])?;
            if let Some(parent) = first(conditional.parents()) {
                child_factors[parent].push(remaining.into());
            }
            conditionals.push(conditional);
        }
        Ok(GaussianBayesNet { conditionals })
    }
}
