//! SO(3) and SE(3): exponential and logarithm maps, and the Jacobians that the optimizer needs.
//!
//! Ported from GTSAM 4.3a0 (`gtsam/geometry/{SO3,Rot3M,Pose3}.cpp`), Copyright (c) 2010 Georgia
//! Tech Research Corporation, under the BSD license in `LICENSE-GTSAM`.
//!
//! Conventions, shared by the whole workspace:
//! - A tangent vector of SE(3) is ordered `[rotation, translation]`.
//! - Perturbations act on the right: `T ⊞ d = T * Exp(d)`. The Jacobian of a function `f` is the
//!   matrix `J` with `f(x ⊞ d) ≈ f(x) ⊞ J d`, where `⊞` is plain addition for vectors.

mod pose3;
pub mod so3;

pub use pose3::Pose3;
