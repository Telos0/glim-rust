use nalgebra::{Matrix3, Matrix3x6, Matrix4, Matrix6, Vector3, Vector6};

use crate::so3::{self, Dexp, hat};

/// Rigid transform `x -> R x + t`, an element of SE(3). GTSAM: `Pose3`.
///
/// `rotation` is assumed to be orthonormal and is never re-normalized, as in GTSAM.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose3 {
    pub rotation: Matrix3<f64>,
    pub translation: Vector3<f64>,
}

impl Pose3 {
    pub fn new(rotation: Matrix3<f64>, translation: Vector3<f64>) -> Self {
        Self {
            rotation,
            translation,
        }
    }

    pub fn identity() -> Self {
        Self::new(Matrix3::identity(), Vector3::zeros())
    }

    /// Reads `[R t; 0 1]`. The last row is ignored.
    pub fn from_matrix(m: &Matrix4<f64>) -> Self {
        Self::new(
            m.fixed_view::<3, 3>(0, 0).into(),
            m.fixed_view::<3, 1>(0, 3).into(),
        )
    }

    /// `[R t; 0 1]`
    pub fn to_matrix(&self) -> Matrix4<f64> {
        let mut m = Matrix4::identity();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&self.rotation);
        m.fixed_view_mut::<3, 1>(0, 3).copy_from(&self.translation);
        m
    }

    /// `self * other`: `(R1 R2, t1 + R1 t2)`
    pub fn compose(&self, other: &Self) -> Self {
        Self::new(
            self.rotation * other.rotation,
            self.translation + self.rotation * other.translation,
        )
    }

    /// [`Self::compose`] and its Jacobians with respect to `self` and `other`.
    ///
    /// A perturbation of `self` ends up in the middle and is moved to the right end with
    /// `Exp(d) B = B Exp(Ad(B⁻¹) d)`, hence `J1 = Ad(B⁻¹)` and `J2 = I`.
    pub fn compose_with_jacobians(&self, other: &Self) -> (Self, Matrix6<f64>, Matrix6<f64>) {
        (
            self.compose(other),
            other.inverse().adjoint(),
            Matrix6::identity(),
        )
    }

    /// `(Rᵀ, -Rᵀ t)`
    pub fn inverse(&self) -> Self {
        let rt = self.rotation.transpose();
        Self::new(rt, rt * -self.translation)
    }

    /// [`Self::inverse`] and its Jacobian.
    ///
    /// `(T Exp(d))⁻¹ = Exp(-d) T⁻¹ = T⁻¹ Exp(-Ad(T) d)`, hence `J = -Ad(T)`.
    pub fn inverse_with_jacobian(&self) -> (Self, Matrix6<f64>) {
        (self.inverse(), -self.adjoint())
    }

    /// `self⁻¹ * other`: the pose of `other` seen from `self`.
    pub fn between(&self, other: &Self) -> Self {
        self.inverse().compose(other)
    }

    /// [`Self::between`] and its Jacobians with respect to `self` and `other`.
    ///
    /// With `T = A⁻¹ B`: `(A Exp(d))⁻¹ B = Exp(-d) T = T Exp(-Ad(T⁻¹) d)`, hence
    /// `J1 = -Ad(T⁻¹)` and `J2 = I`.
    pub fn between_with_jacobians(&self, other: &Self) -> (Self, Matrix6<f64>, Matrix6<f64>) {
        let relative = self.between(other);
        (relative, -relative.inverse().adjoint(), Matrix6::identity())
    }

    /// Adjoint matrix `Ad(T) = [R 0; hat(t) R  R]`, defined by `T Exp(d) T⁻¹ = Exp(Ad(T) d)`.
    /// It re-expresses a twist in another frame. GTSAM: `Pose3::AdjointMap`.
    pub fn adjoint(&self) -> Matrix6<f64> {
        block_lower(&self.rotation, &(hat(&self.translation) * self.rotation))
    }

    /// Exponential map of `xi = [omega, v]`: `R = exp(omega)`, `t = Jl(omega) v`.
    /// GTSAM: `Pose3::Expmap`.
    ///
    /// It is the pose reached after moving for unit time with constant body-frame velocities
    /// `omega` and `v`. `Jl` averages the rotation along the way.
    pub fn exp(xi: &Vector6<f64>) -> Self {
        let (omega, v) = split(xi);
        let dexp = Dexp::new(&omega);
        Self::new(dexp.exp(), dexp.left_jacobian_times(&v))
    }

    /// [`Self::exp`] and its right Jacobian `[Jr 0; Q Jr]`: `Exp(xi + d) ≈ Exp(xi) Exp(J d)`.
    ///
    /// `Q = Rᵀ ∂(Jl v)/∂omega` is how the translation reacts to `omega`; `Rᵀ` brings it into the
    /// body frame. The lower right block is `Rᵀ Jl = Jr`.
    pub fn exp_with_jacobian(xi: &Vector6<f64>) -> (Self, Matrix6<f64>) {
        let (omega, v) = split(xi);
        let dexp = Dexp::new(&omega);
        let pose = Self::new(dexp.exp(), dexp.left_jacobian_times(&v));
        let q = pose.rotation.transpose() * dexp.left_jacobian_times_derivative(&v);
        (pose, block_lower(&dexp.right_jacobian(), &q))
    }

    /// Logarithm map `[omega, v]`, the inverse of [`Self::exp`]: `omega = log(R)`,
    /// `v = Jl(omega)⁻¹ t`. GTSAM: `Pose3::Logmap`.
    ///
    /// Approximate for rotations within 0.0316 rad of π, like [`so3::log`].
    pub fn log(&self) -> Vector6<f64> {
        let omega = so3::log(&self.rotation);
        let v = Dexp::new(&omega).left_jacobian_inverse() * self.translation;
        join(&omega, &v)
    }

    /// [`Self::log`] and its Jacobian: `Log(T Exp(d)) ≈ Log(T) + J d`.
    /// GTSAM: `Pose3::LogmapDerivative`.
    ///
    /// The block inverse of the Jacobian of `exp`: `[Jr⁻¹ 0; -Jr⁻¹ Q Jr⁻¹  Jr⁻¹]`.
    pub fn log_with_jacobian(&self) -> (Vector6<f64>, Matrix6<f64>) {
        let omega = so3::log(&self.rotation);
        let dexp = Dexp::new(&omega);
        let v = dexp.left_jacobian_inverse() * self.translation;

        // GTSAM rebuilds R from omega here. It differs from self.rotation close to π, where log
        // is approximate.
        let q = dexp.exp().transpose() * dexp.left_jacobian_times_derivative(&v);
        let jr_inv = dexp.right_jacobian_inverse();
        (
            join(&omega, &v),
            block_lower(&jr_inv, &(-jr_inv * q * jr_inv)),
        )
    }

    /// `self * Exp(xi)`: applies an optimizer step. This is the full exponential map
    /// (`GTSAM_POSE3_EXPMAP`), not a separate update of rotation and translation.
    pub fn retract(&self, xi: &Vector6<f64>) -> Self {
        self.compose(&Self::exp(xi))
    }

    /// `Log(self⁻¹ * other)`: the step that [`Self::retract`] needs to reach `other`.
    pub fn local_coordinates(&self, other: &Self) -> Vector6<f64> {
        self.between(other).log()
    }

    /// Maps a point from the local frame to the parent frame: `R p + t`.
    pub fn transform_from(&self, point: &Vector3<f64>) -> Vector3<f64> {
        self.rotation * point + self.translation
    }

    /// [`Self::transform_from`] and its Jacobians with respect to the pose and the point.
    ///
    /// `R exp(d_r) p + R d_t + t ≈ (R p + t) + R (d_r × p) + R d_t`, hence
    /// `J_pose = [-R hat(p)  R]` and `J_point = R`.
    pub fn transform_from_with_jacobians(
        &self,
        point: &Vector3<f64>,
    ) -> (Vector3<f64>, Matrix3x6<f64>, Matrix3<f64>) {
        let j_pose = hstack(&(self.rotation * hat(&-point)), &self.rotation);
        (self.transform_from(point), j_pose, self.rotation)
    }

    /// Maps a point from the parent frame to the local frame: `Rᵀ (p - t)`.
    pub fn transform_to(&self, point: &Vector3<f64>) -> Vector3<f64> {
        self.rotation.transpose() * (point - self.translation)
    }

    /// [`Self::transform_to`] and its Jacobians with respect to the pose and the point.
    ///
    /// With `q = Rᵀ (p - t)`: `exp(-d_r) (q - d_t) ≈ q + q × d_r - d_t`, hence
    /// `J_pose = [hat(q)  -I]` and `J_point = Rᵀ`.
    pub fn transform_to_with_jacobians(
        &self,
        point: &Vector3<f64>,
    ) -> (Vector3<f64>, Matrix3x6<f64>, Matrix3<f64>) {
        let q = self.transform_to(point);
        let j_pose = hstack(&hat(&q), &-Matrix3::identity());
        (q, j_pose, self.rotation.transpose())
    }
}

/// `xi = [omega, v]` to `(omega, v)`
fn split(xi: &Vector6<f64>) -> (Vector3<f64>, Vector3<f64>) {
    (xi.fixed_rows::<3>(0).into(), xi.fixed_rows::<3>(3).into())
}

/// `(omega, v)` to `[omega, v]`
fn join(omega: &Vector3<f64>, v: &Vector3<f64>) -> Vector6<f64> {
    Vector6::new(omega.x, omega.y, omega.z, v.x, v.y, v.z)
}

/// `[diagonal 0; lower diagonal]`, the shape of every SE(3) Jacobian and adjoint here.
fn block_lower(diagonal: &Matrix3<f64>, lower: &Matrix3<f64>) -> Matrix6<f64> {
    let mut m = Matrix6::zeros();
    m.fixed_view_mut::<3, 3>(0, 0).copy_from(diagonal);
    m.fixed_view_mut::<3, 3>(3, 0).copy_from(lower);
    m.fixed_view_mut::<3, 3>(3, 3).copy_from(diagonal);
    m
}

/// `[left right]`
fn hstack(left: &Matrix3<f64>, right: &Matrix3<f64>) -> Matrix3x6<f64> {
    let mut m = Matrix3x6::zeros();
    m.fixed_columns_mut::<3>(0).copy_from(left);
    m.fixed_columns_mut::<3>(3).copy_from(right);
    m
}
