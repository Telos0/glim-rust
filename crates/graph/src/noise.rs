use nalgebra::{DMatrix, DMatrixView, DVector, DVectorView};

/// How much each component of a factor's error vector counts. GTSAM: `noiseModel`.
///
/// A Gaussian error with covariance `Σ` costs `½ eᵀ Σ⁻¹ e = ½ |R e|²`, where `RᵀR = Σ⁻¹` is the
/// information matrix. Multiplying with `R` is called *whitening*. Afterwards all errors have unit
/// covariance and can be added up as plain least squares.
///
/// With a Huber kernel, `d = |R e|` costs `½ d²` only up to the width `k`, and `k (d - k/2)`
/// beyond. An outlier then pulls with a constant force `k` instead of `d`.
#[derive(Debug, Clone, PartialEq)]
pub struct NoiseModel {
    sqrt_information: SqrtInformation,
    huber_width: Option<f64>,
}

/// The matrix `R`.
#[derive(Debug, Clone, PartialEq)]
enum SqrtInformation {
    /// `R = value * I`
    Isotropic { dim: usize, value: f64 },
    /// The diagonal of `R`.
    Diagonal(DVector<f64>),
    /// Upper triangular.
    Full(DMatrix<f64>),
}

impl NoiseModel {
    /// The same standard deviation `sigma` for all components. GTSAM: `Isotropic::Sigma`.
    pub fn isotropic_sigma(dim: usize, sigma: f64) -> Self {
        let value = 1.0 / sigma;
        SqrtInformation::Isotropic { dim, value }.into()
    }

    /// The same precision `1 / sigma²` for all components. GTSAM: `Isotropic::Precision`.
    pub fn isotropic_precision(dim: usize, precision: f64) -> Self {
        Self::isotropic_sigma(dim, (1.0 / precision).sqrt())
    }

    /// One standard deviation per component. GTSAM: `Diagonal::Sigmas`.
    ///
    /// # Panics
    /// If a sigma is below 1e-8. GTSAM turns that component into a hard constraint, which would need
    /// QR instead of Cholesky.
    pub fn diagonal_sigmas(sigmas: DVectorView<f64>) -> Self {
        assert!(
            sigmas.iter().all(|&s| s >= 1e-8),
            "hard constraints are not supported: {sigmas}"
        );
        SqrtInformation::Diagonal(sigmas.map(|s| 1.0 / s)).into()
    }

    /// From the information matrix `Σ⁻¹ = RᵀR`. GTSAM: `Gaussian::Information`.
    ///
    /// Returns `None` if the matrix is not positive definite. GTSAM does not check this and goes on
    /// with a meaningless `R`.
    ///
    /// Like GTSAM, drops all off-diagonal elements if none of them exceeds 1e-9.
    pub fn gaussian_information(information: DMatrixView<f64>) -> Option<Self> {
        if is_diagonal(&information) {
            let r = information.diagonal().map(|p| 1.0 / (1.0 / p).sqrt());
            return Some(SqrtInformation::Diagonal(r).into());
        }
        Self::from_information(information.into_owned())
    }

    /// From the covariance matrix `Σ`. GTSAM: `Gaussian::Covariance`.
    ///
    /// Returns `None` if the matrix is not positive definite.
    ///
    /// Like GTSAM, drops all off-diagonal elements if none of them exceeds 1e-9. That is an absolute
    /// threshold: standard deviations below 3e-5 are always treated as uncorrelated.
    pub fn gaussian_covariance(covariance: DMatrixView<f64>) -> Option<Self> {
        if is_diagonal(&covariance) {
            let r = covariance.diagonal().map(|v| 1.0 / v.sqrt());
            return Some(SqrtInformation::Diagonal(r).into());
        }
        Self::from_information(covariance.into_owned().try_inverse()?)
    }

    fn from_information(information: DMatrix<f64>) -> Option<Self> {
        let l = information.cholesky()?.unpack();
        Some(SqrtInformation::Full(l.transpose()).into())
    }

    /// Adds a Huber kernel of the given width, in units of the whitened error.
    /// GTSAM: `Robust::Create(Huber::Create(width), self)`.
    pub fn with_huber(self, width: f64) -> Self {
        Self {
            huber_width: Some(width),
            ..self
        }
    }

    pub fn dim(&self) -> usize {
        match &self.sqrt_information {
            SqrtInformation::Isotropic { dim, .. } => *dim,
            SqrtInformation::Diagonal(r) => r.len(),
            SqrtInformation::Full(r) => r.nrows(),
        }
    }

    /// `R e`, without the robust kernel. GTSAM: `unweightedWhiten`.
    pub fn whiten(&self, error: DVectorView<f64>) -> DVector<f64> {
        self.check_dim(error.len());
        match &self.sqrt_information {
            SqrtInformation::Isotropic { value, .. } => error * *value,
            SqrtInformation::Diagonal(r) => error.component_mul(r),
            SqrtInformation::Full(r) => r * error,
        }
    }

    /// The cost of an error vector: `½ d²` with `d = |R e|`, or the Huber loss of `d`.
    /// GTSAM: `loss(squaredMahalanobisDistance(e))`.
    pub fn loss(&self, error: DVectorView<f64>) -> f64 {
        let squared_distance = self.whiten(error).norm_squared();
        let distance = squared_distance.sqrt();
        match self.huber_width {
            Some(k) if distance > k => k * (distance - k / 2.0),
            _ => 0.5 * squared_distance,
        }
    }

    /// Whitens a linear system `[A b]` in place, so that `½ |A x - b|²` is its cost.
    /// GTSAM: `WhitenSystem`.
    ///
    /// A robust kernel is approximated by a weight. The Huber loss `ρ(d)` has the gradient
    /// `ρ'(d) = w d` with `w = min(1, k/d)`, the same as the quadratic cost `½ w d²`. Hence `[A b]` is
    /// scaled with `sqrt(w)`, evaluated at the linearization point (iteratively reweighted least
    /// squares).
    ///
    /// The approximation has the right gradient but a different value: at the linearization point it
    /// is `½ w d² = ½ k d`, while the loss is `k d - ½ k²`.
    pub fn whiten_system(&self, ab: &mut DMatrix<f64>) {
        self.check_dim(ab.nrows());
        match &self.sqrt_information {
            SqrtInformation::Isotropic { value, .. } => *ab *= *value,
            SqrtInformation::Diagonal(r) => {
                for (mut row, r) in ab.row_iter_mut().zip(r) {
                    row *= *r;
                }
            }
            SqrtInformation::Full(r) => *ab = r * &*ab,
        }
        if let Some(k) = self.huber_width {
            let distance = ab.column(ab.ncols() - 1).norm();
            if distance > k {
                *ab *= (k / distance).sqrt();
            }
        }
    }

    fn check_dim(&self, dim: usize) {
        assert_eq!(dim, self.dim(), "error and noise model differ in dimension");
    }
}

impl From<SqrtInformation> for NoiseModel {
    fn from(sqrt_information: SqrtInformation) -> Self {
        Self {
            sqrt_information,
            huber_width: None,
        }
    }
}

/// Checks the upper triangle only. GTSAM: `checkIfDiagonal`.
fn is_diagonal(m: &DMatrixView<f64>) -> bool {
    assert!(m.is_square());
    (0..m.ncols()).all(|j| (0..j).all(|i| m[(i, j)].abs() <= 1e-9))
}
