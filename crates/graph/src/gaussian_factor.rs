use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;

use nalgebra::{DMatrix, DMatrixView, DVector, DVectorView, Dyn, U1};

use crate::conditional::GaussianConditional;
use crate::noise::NoiseModel;
use crate::values::{Key, VectorValues};

/// The variables of a linear factor and the matrix columns they occupy. The column after the last
/// variable is the right-hand side.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockColumns {
    keys: Vec<Key>,
    /// Variable `i` has the columns `offsets[i]..offsets[i + 1]`.
    offsets: Vec<usize>,
}

impl BlockColumns {
    /// From the key and the dimension of each variable.
    pub fn new(variables: impl IntoIterator<Item = (Key, usize)>) -> Self {
        let mut columns = Self {
            keys: Vec::new(),
            offsets: vec![0],
        };
        for (key, dim) in variables {
            columns.keys.push(key);
            columns.offsets.push(columns.dim() + dim);
        }
        columns
    }

    pub fn keys(&self) -> &[Key] {
        &self.keys
    }

    /// Sum of the dimensions of all variables, which is also the index of the right-hand side.
    pub fn dim(&self) -> usize {
        self.offsets[self.offsets.len() - 1]
    }

    /// Each variable with its columns.
    pub fn iter(&self) -> impl Iterator<Item = (Key, Range<usize>)> {
        let ranges = self.offsets.windows(2).map(|w| w[0]..w[1]);
        self.keys.iter().copied().zip(ranges)
    }

    /// The first `n` variables, and the others.
    pub(crate) fn split_at(&self, n: usize) -> (Self, Self) {
        let dims = || self.iter().map(|(key, range)| (key, range.len()));
        (Self::new(dims().take(n)), Self::new(dims().skip(n)))
    }

    /// Stacks the vectors of these variables. GTSAM: `VectorValues::vector`.
    ///
    /// # Panics
    /// If a variable is missing.
    pub(crate) fn stack(&self, x: &VectorValues) -> DVector<f64> {
        let mut stacked = DVector::zeros(self.dim());
        for (key, range) in self.iter() {
            stacked.rows_range_mut(range).copy_from(&x[&key]);
        }
        stacked
    }

    /// The inverse of [`Self::stack`].
    pub(crate) fn unstack(
        &self,
        stacked: &DVector<f64>,
    ) -> impl Iterator<Item = (Key, DVector<f64>)> {
        self.iter()
            .map(|(key, range)| (key, stacked.rows_range(range).into_owned()))
    }
}

/// A quadratic cost in the steps `x` of a few variables.
#[derive(Debug, Clone, PartialEq)]
pub enum GaussianFactor {
    Jacobian(JacobianFactor),
    Hessian(HessianFactor),
}

impl GaussianFactor {
    pub fn columns(&self) -> &BlockColumns {
        match self {
            Self::Jacobian(factor) => &factor.columns,
            Self::Hessian(factor) => &factor.columns,
        }
    }

    pub fn keys(&self) -> &[Key] {
        self.columns().keys()
    }

    /// The cost at `x`.
    pub fn error(&self, x: &VectorValues) -> f64 {
        match self {
            Self::Jacobian(factor) => factor.error(x),
            Self::Hessian(factor) => factor.error(x),
        }
    }
}

impl From<JacobianFactor> for GaussianFactor {
    fn from(factor: JacobianFactor) -> Self {
        Self::Jacobian(factor)
    }
}

impl From<HessianFactor> for GaussianFactor {
    fn from(factor: HessianFactor) -> Self {
        Self::Hessian(factor)
    }
}

/// `½ |A x - b|²`, already whitened. GTSAM: `JacobianFactor`.
#[derive(Debug, Clone, PartialEq)]
pub struct JacobianFactor {
    columns: BlockColumns,
    /// `[A b]`
    ab: DMatrix<f64>,
}

impl JacobianFactor {
    /// Linearizes a factor with the error vector `e` and the Jacobian `J_i = ∂e/∂x_i` of each
    /// variable: `|R e(x ⊞ δ)|² ≈ |R (e + J δ)|²`, so `A = R J` and `b = -R e`.
    /// GTSAM: `NoiseModelFactor::linearize`.
    ///
    /// # Panics
    /// If the dimensions do not fit together.
    pub fn new(
        jacobians: &[(Key, DMatrixView<f64>)],
        error: DVectorView<f64>,
        noise: &NoiseModel,
    ) -> Self {
        let columns = BlockColumns::new(jacobians.iter().map(|(key, j)| (*key, j.ncols())));
        let mut ab = DMatrix::zeros(error.len(), columns.dim() + 1);
        for ((_, range), (_, j)) in columns.iter().zip(jacobians) {
            ab.columns_range_mut(range).copy_from(j);
        }
        ab.set_column(columns.dim(), &-error);
        noise.whiten_system(&mut ab);
        Self { columns, ab }
    }

    /// `[A b]`
    pub fn augmented_jacobian(&self) -> &DMatrix<f64> {
        &self.ab
    }

    /// `½ |A x - b|²`
    pub fn error(&self, x: &VectorValues) -> f64 {
        let n = self.columns.dim();
        let residual = self.ab.columns(0, n) * self.columns.stack(x) - self.ab.column(n);
        0.5 * residual.norm_squared()
    }
}

/// `½ (xᵀ G x - 2 xᵀ g + f)`. GTSAM: `HessianFactor`.
///
/// This form does not need an error vector. Scan matching sums `JᵀΩJ`, `JᵀΩe` and `eᵀΩe` over
/// thousands of points and delivers `G = Σ JᵀΩJ`, `g = -Σ JᵀΩe`, `f = Σ eᵀΩe`.
#[derive(Debug, Clone, PartialEq)]
pub struct HessianFactor {
    columns: BlockColumns,
    /// The augmented information matrix `[G g; gᵀ f]`. A Jacobian factor has `[A b]ᵀ [A b]` here.
    ///
    /// All elements are stored, while GTSAM only keeps the upper triangle.
    info: DMatrix<f64>,
}

impl HessianFactor {
    /// `variables` are the key and the dimension of each block of `hessian` (`G`) and `linear` (`g`).
    ///
    /// # Panics
    /// If the dimensions do not fit together.
    pub fn new(
        variables: &[(Key, usize)],
        hessian: DMatrixView<f64>,
        linear: DVectorView<f64>,
        constant: f64,
    ) -> Self {
        let mut factor = Self::zero(BlockColumns::new(variables.iter().copied()));
        let n = factor.columns.dim();
        factor.info.view_mut((0, 0), (n, n)).copy_from(&hessian);
        factor.info.view_mut((0, n), (n, 1)).copy_from(&linear);
        factor
            .info
            .view_mut((n, 0), (1, n))
            .copy_from(&linear.transpose());
        factor.info[(n, n)] = constant;
        factor
    }

    fn zero(columns: BlockColumns) -> Self {
        let n = columns.dim() + 1;
        Self {
            columns,
            info: DMatrix::zeros(n, n),
        }
    }

    /// The sum of several factors, as one dense factor. The variables `first` come first, then the
    /// others sorted by key. GTSAM: `Scatter` and `HessianFactor::HessianFactor(factors, scatter)`.
    ///
    /// # Panics
    /// If one of `first` is not in any factor.
    pub fn sum(factors: &[&GaussianFactor], first: &[Key]) -> Self {
        let mut dims: BTreeMap<Key, usize> = BTreeMap::new();
        for factor in factors {
            dims.extend(factor.columns().iter().map(|(key, r)| (key, r.len())));
        }
        let first = first.iter().map(|key| {
            let dim = dims.remove(key);
            (*key, dim.expect("the variable is in no factor"))
        });
        let first: Vec<(Key, usize)> = first.collect();

        let mut sum = Self::zero(BlockColumns::new(first.into_iter().chain(dims)));
        for factor in factors {
            sum.add(factor);
        }
        sum
    }

    /// Adds the blocks of a factor whose variables are a subset of this one's.
    /// GTSAM: `updateHessian`.
    fn add(&mut self, factor: &GaussianFactor) {
        let product;
        let info = match factor {
            GaussianFactor::Jacobian(factor) => {
                product = factor.ab.tr_mul(&factor.ab);
                &product
            }
            GaussianFactor::Hessian(factor) => &factor.info,
        };

        // Where each block of the factor starts in the sum.
        let own: BTreeMap<Key, usize> = self.columns.iter().map(|(k, r)| (k, r.start)).collect();
        let mut blocks: Vec<(Range<usize>, usize)> = factor
            .columns()
            .iter()
            .map(|(key, range)| (range, own[&key]))
            .collect();
        let rhs = factor.columns().dim();
        blocks.push((rhs..rhs + 1, self.columns.dim()));

        for (cols, to_col) in &blocks {
            for (rows, to_row) in &blocks {
                let block = info.view((rows.start, cols.start), (rows.len(), cols.len()));
                let mut target = self
                    .info
                    .view_mut((*to_row, *to_col), (rows.len(), cols.len()));
                target += block;
            }
        }
    }

    pub fn columns(&self) -> &BlockColumns {
        &self.columns
    }

    /// `G`
    pub fn hessian(&self) -> DMatrixView<'_, f64> {
        let n = self.columns.dim();
        self.info.view((0, 0), (n, n))
    }

    /// `g`
    pub fn linear(&self) -> DVectorView<'_, f64> {
        let n = self.columns.dim();
        self.info.generic_view((0, n), (Dyn(n), U1))
    }

    /// `f`
    pub fn constant(&self) -> f64 {
        let n = self.columns.dim();
        self.info[(n, n)]
    }

    /// `[G g; gᵀ f]`
    pub fn augmented_information(&self) -> &DMatrix<f64> {
        &self.info
    }

    /// `½ (f - 2 xᵀ g + xᵀ G x)`
    pub fn error(&self, x: &VectorValues) -> f64 {
        let x = self.columns.stack(x);
        let xtg = x.dot(&self.linear());
        let xgx = x.dot(&(self.hessian() * &x));
        0.5 * (self.constant() - 2.0 * xtg + xgx)
    }

    /// Solves for the first `n_frontals` variables as a function of the others (the *separator*),
    /// and returns the cost that remains for the separator.
    /// GTSAM: `HessianFactor::eliminateCholesky`, `choleskyPartial`.
    ///
    /// With the frontal block `A`, and `B`, `C` including the right-hand side, the partial Cholesky
    /// factorization of the augmented information matrix is
    ///
    /// ```text
    /// [ A   B ]   [ Rᵀ  0 ] [ R  Sd ]        A  = RᵀR       (Cholesky)
    /// [ Bᵀ  C ] = [ Sdᵀ I ] [ 0  L  ]   ⇒    Sd = R⁻ᵀ B     (forward substitution)
    ///                                        L  = C - SdᵀSd (Schur complement)
    /// ```
    ///
    /// The cost splits into `½ |R x_f + S x_s - d|²`, which the conditional can always make zero,
    /// and a quadratic function of `x_s` alone with the information matrix `L`.
    ///
    /// # Panics
    /// If `n_frontals` is zero or larger than the number of variables.
    pub fn eliminate(
        self,
        n_frontals: usize,
    ) -> Result<(GaussianConditional, HessianFactor), IndeterminantSystem> {
        let (frontals, separator) = self.columns.split_at(n_frontals);
        let n = self.info.nrows();
        let nf = frontals.dim();
        let ns = n - nf;
        let error = IndeterminantSystem {
            key: self.columns.keys[0],
        };

        let a = self.info.view((0, 0), (nf, nf)).into_owned();
        let l = a.cholesky().ok_or(error)?.unpack();
        if !is_well_conditioned(&l) {
            return Err(error);
        }

        let mut sd = self.info.view((0, nf), (nf, ns)).into_owned();
        l.solve_lower_triangular_mut(&mut sd);

        let mut schur = self.info.view((nf, nf), (ns, ns)).into_owned();
        schur.gemm_tr(-1.0, &sd, &sd, 1.0);

        let mut rsd = DMatrix::zeros(nf, n);
        rsd.columns_mut(0, nf).tr_copy_from(&l);
        rsd.columns_mut(nf, ns).copy_from(&sd);
        let conditional = GaussianConditional::new(self.columns, n_frontals, rsd);
        let remaining = Self {
            columns: separator,
            info: schur,
        };
        Ok((conditional, remaining))
    }
}

/// Eliminates the variables `frontals` from the factors that involve them. Returns their
/// conditional and a new factor on the remaining variables. GTSAM: `EliminateCholesky`.
///
/// # Panics
/// If a frontal variable is not in any factor.
pub fn eliminate(
    factors: &[&GaussianFactor],
    frontals: &[Key],
) -> Result<(GaussianConditional, HessianFactor), IndeterminantSystem> {
    HessianFactor::sum(factors, frontals).eliminate(frontals.len())
}

/// Tells whether the last pivot is numerically zero, given the Cholesky factor of the frontal
/// variables. GTSAM: the end of `choleskyPartial`.
///
/// Rounding can turn a pivot that should be zero into a tiny positive number, which Cholesky itself
/// does not notice. GTSAM only looks at the last one, and only at the binary exponents: it has to be
/// more than about 2⁻¹² times the one before. (A single pivot is compared with 2⁻¹².)
fn is_well_conditioned(l: &DMatrix<f64>) -> bool {
    match l.nrows() {
        1 => exponent(l[(0, 0)]) > -12,
        n => exponent(l[(n - 2, n - 2)]) - exponent(l[(n - 1, n - 1)]) < 12,
    }
}

/// The `e` in `x = m 2^e` with `½ <= m < 1`, for a normal positive number. C: `frexp`.
fn exponent(x: f64) -> i32 {
    ((x.to_bits() >> 52) & 0x7ff) as i32 - 1022
}

/// The factors do not determine a variable. GTSAM: `IndeterminantLinearSystemException`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndeterminantSystem {
    /// The first of the variables that were being eliminated. The variable that is not determined
    /// is this one or close to it.
    pub key: Key,
}

impl fmt::Display for IndeterminantSystem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "indeterminant linear system near variable {}", self.key)
    }
}

impl std::error::Error for IndeterminantSystem {}
