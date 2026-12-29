//! Rotations as 3x3 matrices, and their tangent space so(3) (rotation vectors, `axis * angle`).
//!
//! Every formula here has the shape `I + a W + b W²` with `W = hat(omega)`. That is all there can
//! be: `W³ = -θ² W`, so any power series in `W` collapses to these three terms. See
//! <https://www.ethaneade.org/lie.pdf>, which GTSAM follows.

use std::f64::consts::PI;

use nalgebra::{Matrix3, Vector3};

/// Below this `θ²` the coefficients come from a Taylor expansion (`so3::kNearZeroThresholdSq`).
const NEAR_ZERO_SQ: f64 = 1e-6;
/// Below this `(π - θ)²` the coefficient `d` comes from a Taylor expansion
/// (`so3::kNearPiThresholdSq`).
const NEAR_PI_SQ: f64 = 1e-6;

/// The skew-symmetric matrix with `hat(w) v = w × v`. GTSAM: `SO3::Hat`.
pub fn hat(w: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(
        0.0, -w.z, w.y, //
        w.z, 0.0, -w.x, //
        -w.y, w.x, 0.0,
    )
}

/// Inverse of [`hat`]. Reads the upper triangle only. GTSAM: `SO3::Vee`.
pub fn vee(m: &Matrix3<f64>) -> Vector3<f64> {
    Vector3::new(-m[(1, 2)], m[(0, 2)], -m[(0, 1)])
}

/// Rotation matrix of a rotation vector (Rodrigues' formula). GTSAM: `SO3::Expmap`.
pub fn exp(omega: &Vector3<f64>) -> Matrix3<f64> {
    Dexp::new(omega).exp()
}

/// Right Jacobian `Jr` of [`exp`]: `exp(omega + d) ≈ exp(omega) exp(Jr d)`.
/// GTSAM: `SO3::ExpmapDerivative`.
pub fn exp_jacobian(omega: &Vector3<f64>) -> Matrix3<f64> {
    Dexp::new(omega).right_jacobian()
}

/// Rotation vector of a rotation matrix, with an angle in `[0, π]`. GTSAM: `SO3::Logmap`.
///
/// Within 0.0316 rad of π this is an approximation, off by up to 1.3e-3 rad (see `log_near_pi`).
pub fn log(r: &Matrix3<f64>) -> Vector3<f64> {
    // trace = 1 + 2 cosθ
    let trace = r.trace();
    if trace + 1.0 < 1e-3 {
        return log_near_pi(r);
    }

    // R - Rᵀ = 2 sinθ hat(axis), so omega = θ / (2 sinθ) * vee(R - Rᵀ).
    let trace_3 = trace - 3.0;
    let magnitude = if trace_3 < -NEAR_ZERO_SQ {
        let theta = ((trace - 1.0) / 2.0).acos();
        theta / (2.0 * theta.sin())
    } else {
        // 0/0 at θ = 0. Expand in (trace - 3) = -θ² + θ⁴/12 - ..., which also stays finite when
        // rounding pushes the trace slightly above 3.
        0.5 - trace_3 / 12.0 + trace_3 * trace_3 / 60.0
    };
    magnitude
        * Vector3::new(
            r[(2, 1)] - r[(1, 2)],
            r[(0, 2)] - r[(2, 0)],
            r[(1, 0)] - r[(0, 1)],
        )
}

/// [`log`] close to θ = π, where `R - Rᵀ` vanishes and the axis has to come from `R + Rᵀ`.
///
/// With the unit quaternion `(q, qw)` of `R`, and `a` the largest diagonal entry:
/// ```text
/// R_ab + R_ba = 4 q_a q_b      R_ac + R_ca = 4 q_a q_c      R_cb - R_bc = 4 q_a qw
/// 2 + 2 R_aa  = 4 (q_a² + qw²)
/// ```
/// Without the extra `qw²`, `(2 + 2 R_aa, R_ab + R_ba, R_ac + R_ca)` would be
/// `4 q_a (q_a, q_b, q_c)`, which is parallel to the axis. GTSAM ignores that term, and uses
/// `θ = 2 acos(qw) ≈ π - 2 qw`. Since `qw ≈ (π - θ) / 2`, the error grows with `(π - θ)²`: up to
/// 1.3e-4 rad at `π - θ = 0.01` and 1.3e-3 rad at the edge of this branch. Kept in order to
/// reproduce GTSAM's numbers.
fn log_near_pi(r: &Matrix3<f64>) -> Vector3<f64> {
    // Dividing by q_a is safest for the largest q_a, that is, the largest diagonal entry.
    let a = if r[(2, 2)] > r[(1, 1)] && r[(2, 2)] > r[(0, 0)] {
        2
    } else if r[(1, 1)] > r[(0, 0)] {
        1
    } else {
        0
    };
    let b = (a + 1) % 3;
    let c = (a + 2) % 3;

    let w = r[(c, b)] - r[(b, c)];
    let qa = 2.0 + 2.0 * r[(a, a)];
    let qb = r[(a, b)] + r[(b, a)];
    let qc = r[(a, c)] + r[(c, a)];

    // (qa, qb, qc, w) ≈ 4 q_a * quaternion. Its sign is free; choose the one with w >= 0 (θ <= π).
    let norm = (qa * qa + qb * qb + qc * qc + w * w).sqrt();
    let sign = if w < 0.0 { -1.0 } else { 1.0 };
    let theta = PI - (2.0 * sign * w) / norm;
    // |(qa, qb, qc)| ≈ 4 q_a ≈ 2 sqrt(qa)
    let scale = 0.5 * (1.0 / qa.sqrt()) * theta;

    let mut omega = Vector3::zeros();
    omega[a] = qa;
    omega[b] = qb;
    omega[c] = qc;
    sign * scale * omega
}

/// Removes small errors that make `r` not quite a rotation, such as those that add up over many products.
/// GTSAM: `Rot3::normalized`.
///
/// Makes the first two rows orthogonal and unit length with one step of a Taylor expansion each, so it is
/// only right for small errors. Does nothing if the determinant is 1 to within 1e-12.
pub fn orthonormalize(r: &Matrix3<f64>) -> Matrix3<f64> {
    if (r.determinant() - 1.0).abs() < 1e-12 {
        return *r;
    }
    let (x, y) = (r.row(0).transpose(), r.row(1).transpose());
    let error = x.dot(&y);
    let x_orthogonal = x - error / 2.0 * y;
    let y_orthogonal = y - error / 2.0 * x;
    let z = x_orthogonal.cross(&y_orthogonal);
    let unit = |v: Vector3<f64>| (0.5 * (3.0 - v.norm_squared()) * v).transpose();
    Matrix3::from_rows(&[unit(x_orthogonal), unit(y_orthogonal), unit(z)])
}

/// Jacobian of [`log`] at `R = exp(omega)`: `log(R exp(d)) ≈ omega + J d`, so `J = Jr⁻¹`.
///
/// Like GTSAM's `SO3::LogmapDerivative` it takes the rotation vector, not the matrix.
///
/// # Panics
/// If `|omega|` is a nonzero multiple of 2π, where `Jr` is singular.
pub fn log_jacobian(omega: &Vector3<f64>) -> Matrix3<f64> {
    Dexp::new(omega).right_jacobian_inverse()
}

/// Coefficients shared by `exp` and its derivatives at one `omega`.
/// GTSAM: `so3::ExpmapFunctor` and `so3::DexpFunctor`.
pub(crate) struct Dexp {
    omega: Vector3<f64>,
    theta: f64,
    /// `hat(omega)`
    w: Matrix3<f64>,
    /// `hat(omega)²`
    ww: Matrix3<f64>,
    /// `sinθ / θ`
    a: f64,
    /// `(1 - cosθ) / θ²`
    b: f64,
    /// `(1 - a) / θ²`
    c: f64,
    /// `(1 - a / 2b) / θ²`
    d: f64,
    /// `(2b - a) / θ²`, which gives the gradient `∂b/∂omega = -e omegaᵀ`
    e: f64,
    /// `(3c - b) / θ²`, which gives the gradient `∂c/∂omega = -f omegaᵀ`
    f: f64,
}

impl Dexp {
    pub(crate) fn new(omega: &Vector3<f64>) -> Self {
        let theta2 = omega.dot(omega);
        let theta = theta2.sqrt();
        let w = hat(omega);

        let (a, b, c, d, e, f);
        if theta2 <= NEAR_ZERO_SQ {
            a = 1.0 - theta2 / 6.0;
            b = 0.5 - theta2 / 24.0;
            c = 1.0 / 6.0 - theta2 / 120.0;
            d = 1.0 / 12.0 + theta2 / 720.0;
            e = 1.0 / 12.0 - theta2 / 180.0;
            f = 1.0 / 60.0 - theta2 / 1260.0;
        } else {
            a = theta.sin() / theta;
            // 1 - cosθ = 2 sin²(θ/2), without the cancellation at small θ
            let half_sin = (theta / 2.0).sin();
            b = 2.0 * half_sin * half_sin / theta2;
            c = (1.0 - a) / theta2;

            // First-order expansion in delta = π - θ. The closed form is well behaved here too
            // (a -> 0, b -> 2/π²), so this branch only costs accuracy: d is off by up to 5.5e-9.
            // Kept to match GTSAM.
            let delta = (PI - theta).max(0.0);
            d = if delta * delta < NEAR_PI_SQ {
                1.0 / (PI * PI) + (2.0 / (PI * PI * PI) - 1.0 / (4.0 * PI)) * delta
            } else {
                (1.0 - a / (2.0 * b)) / theta2
            };
            e = (2.0 * b - a) / theta2;
            f = (3.0 * c - b) / theta2;
        }

        Self {
            omega: *omega,
            theta,
            w,
            ww: w * w,
            a,
            b,
            c,
            d,
            e,
            f,
        }
    }

    /// `R = I + a W + b W²`
    pub(crate) fn exp(&self) -> Matrix3<f64> {
        Matrix3::identity() + self.a * self.w + self.b * self.ww
    }

    /// `Jr = I - b W + c W²`
    pub(crate) fn right_jacobian(&self) -> Matrix3<f64> {
        Matrix3::identity() - self.b * self.w + self.c * self.ww
    }

    /// `Jl = I + b W + c W² = Jrᵀ`
    fn left_jacobian(&self) -> Matrix3<f64> {
        Matrix3::identity() + self.b * self.w + self.c * self.ww
    }

    /// `Jr⁻¹ = I + W/2 + d W²`
    pub(crate) fn right_jacobian_inverse(&self) -> Matrix3<f64> {
        if self.theta > PI {
            // d blows up towards θ = 2π
            return invert(self.right_jacobian());
        }
        Matrix3::identity() + 0.5 * self.w + self.d * self.ww
    }

    /// `Jl⁻¹ = I - W/2 + d W²`
    pub(crate) fn left_jacobian_inverse(&self) -> Matrix3<f64> {
        if self.theta > PI {
            return invert(self.left_jacobian());
        }
        Matrix3::identity() - 0.5 * self.w + self.d * self.ww
    }

    /// `Jl v = v + b (omega × v) + c (omega × (omega × v))`. GTSAM: `applyLeftJacobian`.
    pub(crate) fn left_jacobian_times(&self, v: &Vector3<f64>) -> Vector3<f64> {
        let wv = self.omega.cross(v);
        let wwv = self.omega.cross(&wv);
        v + self.b * wv + self.c * wwv
    }

    /// `∂(Jl v)/∂omega`, the `H1` output of GTSAM's `applyLeftJacobian`.
    ///
    /// Product rule on [`Self::left_jacobian_times`]. The two cross products differentiate to
    /// ```text
    /// ∂(omega × v)/∂omega           = -hat(v)
    /// ∂(omega × (omega × v))/∂omega = (omega·v) I + omega vᵀ - 2 v omegaᵀ
    /// ```
    pub(crate) fn left_jacobian_times_derivative(&self, v: &Vector3<f64>) -> Matrix3<f64> {
        let omega_t = self.omega.transpose();
        let wv = self.omega.cross(v);
        let wwv = self.omega.cross(&wv);
        let d_wwv = Matrix3::from_diagonal_element(self.omega.dot(v)) + self.omega * v.transpose()
            - 2.0 * v * omega_t;

        let d_b_term = -self.e * wv * omega_t - self.b * hat(v);
        let d_c_term = -self.f * wwv * omega_t + self.c * d_wwv;
        d_b_term + d_c_term
    }
}

fn invert(jacobian: Matrix3<f64>) -> Matrix3<f64> {
    jacobian
        .try_inverse()
        .expect("the Jacobian of exp is singular at multiples of 2π")
}
