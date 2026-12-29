use glim_lie::{
    Pose3,
    so3::{self, hat},
};
use nalgebra::{Matrix3, Vector3};

use crate::{Matrix9, POS, ROT, VEL, Vector9, join, set_block, split};

/// Orientation, position and velocity of the IMU in the world frame. GTSAM: `NavState`.
///
/// Tangent vectors `d = [d_r, d_p, d_v]` live in the body frame, all three of them:
/// ```text
/// (R, p, v) ⊞ d = (R exp(d_r), p + R d_p, v + R d_v)
/// ```
/// Two differences to a graph that holds poses and velocities as separate variables:
/// - `d_p` is not coupled with `d_r`, while [`Pose3::retract`] moves by `Jl(d_r) d_p`. Both have the
///   same derivative at `d = 0`, so Jacobians carry over.
/// - A separate velocity is updated by plain addition, in the world frame. That does change the
///   Jacobian, see [`ImuResidual`](crate::ImuResidual).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NavState {
    pub rotation: Matrix3<f64>,
    pub position: Vector3<f64>,
    pub velocity: Vector3<f64>,
}

impl NavState {
    pub fn new(pose: &Pose3, velocity: &Vector3<f64>) -> Self {
        Self {
            rotation: pose.rotation,
            position: pose.translation,
            velocity: *velocity,
        }
    }

    pub fn pose(&self) -> Pose3 {
        Pose3::new(self.rotation, self.position)
    }

    /// `self ⊞ d = (R exp(d_r), p + R d_p, v + R d_v)`. GTSAM: `NavState::retract`.
    pub fn retract(&self, d: &Vector9) -> Self {
        let (d_r, d_p, d_v) = split(d);
        Self {
            rotation: self.rotation * so3::exp(&d_r),
            position: self.position + self.rotation * d_p,
            velocity: self.velocity + self.rotation * d_v,
        }
    }

    /// [`Self::retract`] and its Jacobians with respect to `self` and `d`.
    ///
    /// The result has the orientation `R E` with `E = exp(d_r)`. Its tangent space is rotated by `E`
    /// against that of `self`, which puts an `Eᵀ` in front of everything:
    /// ```text
    ///          [ Eᵀ             0   0  ]         [ Jr(d_r)  0   0  ]
    /// J_self = [ -Eᵀ hat(d_p)   Eᵀ  0  ]   J_d = [ 0        Eᵀ  0  ]
    ///          [ -Eᵀ hat(d_v)   0   Eᵀ ]         [ 0        0   Eᵀ ]
    /// ```
    pub fn retract_with_jacobians(&self, d: &Vector9) -> (Self, Matrix9, Matrix9) {
        let (d_r, d_p, d_v) = split(d);
        let e_t = so3::exp(&d_r).transpose();

        let mut j_self = Matrix9::zeros();
        set_block(&mut j_self, ROT, ROT, &e_t);
        set_block(&mut j_self, POS, ROT, &(e_t * hat(&-d_p)));
        set_block(&mut j_self, POS, POS, &e_t);
        set_block(&mut j_self, VEL, ROT, &(e_t * hat(&-d_v)));
        set_block(&mut j_self, VEL, VEL, &e_t);

        let mut j_d = Matrix9::zeros();
        set_block(&mut j_d, ROT, ROT, &so3::exp_jacobian(&d_r));
        set_block(&mut j_d, POS, POS, &e_t);
        set_block(&mut j_d, VEL, VEL, &e_t);

        (self.retract(d), j_self, j_d)
    }

    /// The step from `self` to `other`, the inverse of [`Self::retract`]:
    /// `[log(R₁ᵀ R₂), R₁ᵀ (p₂ - p₁), R₁ᵀ (v₂ - v₁)]`. GTSAM: `NavState::localCoordinates`.
    pub fn local_coordinates(&self, other: &Self) -> Vector9 {
        let r_t = self.rotation.transpose();
        join(
            &so3::log(&(r_t * other.rotation)),
            &(r_t * (other.position - self.position)),
            &(r_t * (other.velocity - self.velocity)),
        )
    }

    /// [`Self::local_coordinates`] and its Jacobians with respect to `self` and `other`.
    ///
    /// With `E = R₁ᵀ R₂` and the result `[r, p, v]`:
    /// ```text
    ///          [ -Jr⁻¹(r) Eᵀ   0   0 ]            [ Jr⁻¹(r)  0  0 ]
    /// J_self = [ hat(p)       -I   0 ]  J_other = [ 0        E  0 ]
    ///          [ hat(v)        0  -I ]            [ 0        0  E ]
    /// ```
    pub fn local_coordinates_with_jacobians(&self, other: &Self) -> (Vector9, Matrix9, Matrix9) {
        let local = self.local_coordinates(other);
        let (r, p, v) = split(&local);
        let e = self.rotation.transpose() * other.rotation;
        let jr_inv = so3::log_jacobian(&r);

        let mut j_self = -Matrix9::identity();
        set_block(&mut j_self, ROT, ROT, &(-jr_inv * e.transpose()));
        set_block(&mut j_self, POS, ROT, &hat(&p));
        set_block(&mut j_self, VEL, ROT, &hat(&v));

        let mut j_other = Matrix9::zeros();
        set_block(&mut j_other, ROT, ROT, &jr_inv);
        set_block(&mut j_other, POS, POS, &e);
        set_block(&mut j_other, VEL, VEL, &e);

        (local, j_self, j_other)
    }
}
