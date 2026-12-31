//! Factor graphs: nonlinear least squares over poses, velocities and IMU biases.
//!
//! Ported from GTSAM 4.3a0 (`gtsam/{inference,linear,nonlinear,slam}`), Copyright (c) 2010 Georgia
//! Tech Research Corporation, under the BSD license in `LICENSE-GTSAM`. The optimizer and two of
//! the factors come from gtsam_points, Copyright (c) 2021 Kenji Koide, MIT license.
//!
//! # From a graph to a solution
//!
//! 1. A [`FactorGraph`] is a sum of cost terms, each touching a few variables:
//!    `error(x) = Σ_i ½ |R_i e_i(x)|²`. `R_i` is the square root information matrix of the
//!    [`NoiseModel`].
//! 2. [`FactorGraph::linearize`] replaces every term by a quadratic function of a small step
//!    `δ` around the current [`Values`]. The result is a [`GaussianFactorGraph`].
//! 3. [`colamd`] finds an order of the variables that keeps the next step sparse.
//! 4. [`GaussianFactorGraph::eliminate_sequential`] solves for one variable after the other as a
//!    function of the remaining ones ([`eliminate`], a partial Cholesky factorization). The result
//!    is a [`GaussianBayesNet`], a sparse triangular system.
//! 5. [`GaussianBayesNet::solve`] computes `δ` by back substitution, and `x ⊞ δ` is the next
//!    linearization point.
//!
//! [`LevenbergMarquardt`] repeats this until convergence.

mod conditional;
mod factor_graph;
pub mod factors;
mod gaussian_factor;
mod gaussian_graph;
mod levenberg_marquardt;
mod noise;
mod ordering;
mod values;

pub use conditional::{GaussianBayesNet, GaussianConditional, marginal_covariance};
pub use factor_graph::{CloneFactor, Factor, FactorGraph, Pending, linearize};
pub use gaussian_factor::{
    BlockColumns, GaussianFactor, HessianFactor, IndeterminantSystem, JacobianFactor, eliminate,
};
pub use gaussian_graph::GaussianFactorGraph;
pub use levenberg_marquardt::{
    LevenbergMarquardt, LevenbergMarquardtStatus, StatusCallback, TerminationCriterion,
    optimize_like_gtsam,
};
pub use noise::NoiseModel;
pub use ordering::{VariableIndex, colamd, colamd_constrained};
pub use values::{Key, Values, Variable, VectorValues};
