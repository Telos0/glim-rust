use std::collections::BTreeMap;

use nalgebra::{DMatrix, DMatrixView, DVectorView, Dyn, U1};

use crate::gaussian_factor::{BlockColumns, IndeterminantSystem};
use crate::values::{Key, VectorValues};

/// The solution for some variables (the *frontals*) as a function of others (the *parents*):
/// `R x_f + S x_p = d` with an upper triangular `R`. GTSAM: `GaussianConditional`.
///
/// As a probability density it is `p(x_f | x_p) ∝ exp(-½ |R x_f + S x_p - d|²)`.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianConditional {
    /// Frontals first, then parents.
    columns: BlockColumns,
    n_frontals: usize,
    /// `[R S d]`
    rsd: DMatrix<f64>,
}

impl GaussianConditional {
    pub(crate) fn new(columns: BlockColumns, n_frontals: usize, rsd: DMatrix<f64>) -> Self {
        Self {
            columns,
            n_frontals,
            rsd,
        }
    }

    pub fn frontals(&self) -> &[Key] {
        &self.columns.keys()[..self.n_frontals]
    }

    pub fn parents(&self) -> &[Key] {
        &self.columns.keys()[self.n_frontals..]
    }

    /// `[R S d]`
    pub fn augmented_jacobian(&self) -> &DMatrix<f64> {
        &self.rsd
    }

    pub fn r(&self) -> DMatrixView<'_, f64> {
        self.rsd.columns(0, self.rsd.nrows())
    }

    pub fn s(&self) -> DMatrixView<'_, f64> {
        let nf = self.rsd.nrows();
        self.rsd.columns(nf, self.columns.dim() - nf)
    }

    pub fn d(&self) -> DVectorView<'_, f64> {
        let (nf, n) = (self.rsd.nrows(), self.columns.dim());
        self.rsd.generic_view((0, n), (Dyn(nf), U1))
    }

    /// Back substitution: `x_f = R⁻¹ (d - S x_p)`. Reads the parents from `x` and adds the frontals.
    ///
    /// # Panics
    /// If a parent is missing in `x`.
    pub fn solve(&self, x: &mut VectorValues) -> Result<(), IndeterminantSystem> {
        let (frontals, parents) = self.columns.split_at(self.n_frontals);
        let mut x_f = self.d() - self.s() * parents.stack(x);
        let solved = self.r().solve_upper_triangular_mut(&mut x_f);
        if !solved || x_f.iter().any(|v| v.is_nan()) {
            return Err(IndeterminantSystem {
                key: self.columns.keys()[0],
            });
        }
        x.extend(frontals.unstack(&x_f));
        Ok(())
    }

    /// The conditional of the remaining variables without the first `n` frontals, which are the ones
    /// eliminated first.
    ///
    /// `R` is triangular, so the lower rows do not involve the dropped variables at all.
    pub fn without_first_frontals(&self, n: usize) -> Self {
        let (dropped, columns) = self.columns.split_at(n);
        let dim = dropped.dim();
        let rsd = self.rsd.view_range(dim.., dim..).into_owned();
        Self::new(columns, self.n_frontals - n, rsd)
    }

    /// `log det R`
    pub fn log_determinant(&self) -> f64 {
        self.r().diagonal().map(f64::ln).sum()
    }
}

/// The result of eliminating all variables: a block triangular system `R x = d`, in elimination
/// order. GTSAM: `GaussianBayesNet`.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianBayesNet {
    /// The parents of a conditional are frontals of later ones.
    pub conditionals: Vec<GaussianConditional>,
}

impl GaussianBayesNet {
    /// The minimum of the cost, by back substitution from the last variable to the first.
    /// GTSAM: `optimize`.
    pub fn solve(&self) -> Result<VectorValues, IndeterminantSystem> {
        let mut x = VectorValues::new();
        for conditional in self.conditionals.iter().rev() {
            conditional.solve(&mut x)?;
        }
        Ok(x)
    }

    /// `log det R = ½ log det Λ`, where `Λ = RᵀR` is the information matrix of all variables.
    pub fn log_determinant(&self) -> f64 {
        self.conditionals.iter().map(|c| c.log_determinant()).sum()
    }

    /// Covariance matrix of a single variable, see [`marginal_covariance`].
    ///
    /// # Panics
    /// If the variable does not exist.
    pub fn marginal_covariance(&self, key: Key) -> DMatrix<f64> {
        marginal_covariance(&self.conditionals, key)
    }
}

/// Covariance matrix of a single variable, with all others integrated out.
///
/// With `Λ = RᵀR`, the covariance is `Λ⁻¹ = R⁻¹ R⁻ᵀ`. Let `E` be the columns of the identity that
/// belong to the variable. Then
///
/// ```text
/// Σ = Eᵀ R⁻¹ R⁻ᵀ E = YᵀY   with   Rᵀ Y = E
/// ```
///
/// Solving for `Y` is a forward substitution that starts at the variable and only visits its
/// ancestors, all other blocks of `Y` are zero. GTSAM's `Marginals::marginalCovariance` eliminates
/// the ancestors once more to get the information matrix of the variable, and inverts it.
///
/// `conditionals` are in elimination order. They have to contain the variable and all its ancestors,
/// others make no difference.
///
/// # Panics
/// If the variable does not exist.
pub fn marginal_covariance<'a>(
    conditionals: impl IntoIterator<Item = &'a GaussianConditional>,
    key: Key,
) -> DMatrix<f64> {
    // Right-hand side of the blocks that are not solved yet.
    let mut rhs: BTreeMap<Key, DMatrix<f64>> = BTreeMap::new();
    let mut covariance = None;
    for conditional in conditionals {
        let columns = &conditional.columns;
        let (frontals, _) = columns.split_at(conditional.n_frontals);

        if let Some((_, range)) = frontals.iter().find(|(k, _)| *k == key) {
            let dim = range.len();
            rhs.insert(key, DMatrix::identity(dim, dim));
            covariance = Some(DMatrix::zeros(dim, dim));
        }
        let Some(covariance) = &mut covariance else {
            continue;
        };

        let mut y = DMatrix::zeros(frontals.dim(), covariance.ncols());
        for (k, range) in frontals.iter() {
            if let Some(rhs) = rhs.remove(&k) {
                y.rows_range_mut(range).copy_from(&rhs);
            }
        }
        conditional.r().tr_solve_upper_triangular_mut(&mut y);
        *covariance += y.tr_mul(&y);

        for (parent, range) in columns.iter().skip(conditional.n_frontals) {
            let s = conditional.rsd.columns_range(range);
            let rhs = rhs
                .entry(parent)
                .or_insert_with(|| DMatrix::zeros(s.ncols(), y.ncols()));
            rhs.gemm_tr(-1.0, &s, &y, 1.0);
        }
    }
    covariance.unwrap_or_else(|| panic!("variable {key} does not exist"))
}
