use glim_lie::Pose3;
use nalgebra::{Matrix3, Vector3};

use crate::{ImuBias, Matrix9, Matrix9x3, Matrix9x6, NavState, PreintegratedImu, VEL, Vector9};

/// Difference between the state that the IMU predicts and the state in the graph.
/// GTSAM: `ImuFactor`, without the keys.
///
/// ```text
/// predicted = predict((pose_i, velocity_i), bias)
/// e = (pose_j, velocity_j)⁻¹ ⊟ predicted
///   = [log(R_jᵀ R̂), R_jᵀ (p̂ - p_j), R_jᵀ (v̂ - v_j)]
/// ```
/// Papers usually define the opposite sign, actual minus predicted.
#[derive(Debug, Clone, PartialEq)]
pub struct ImuResidual {
    pub preintegrated: PreintegratedImu,
    /// Upper triangular `W` with `Wᵀ W = Σ⁻¹`. The cost of the residual is `½ |W e|²`.
    pub sqrt_information: Matrix9,
}

/// A residual `e` and its Jacobians, whitened or not.
///
/// The variables are updated separately: poses with [`Pose3::retract`], velocities and bias by
/// addition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuLinearization {
    pub error: Vector9,
    pub j_pose_i: Matrix9x6,
    pub j_velocity_i: Matrix9x3,
    pub j_pose_j: Matrix9x6,
    pub j_velocity_j: Matrix9x3,
    pub j_bias: Matrix9x6,
}

impl ImuResidual {
    /// # Panics
    /// If the covariance is not positive definite, in particular if nothing was integrated. GLIM
    /// only builds the factor from two samples up.
    pub fn new(preintegrated: PreintegratedImu) -> Self {
        let sqrt_information = sqrt_information(preintegrated.covariance());
        Self {
            preintegrated,
            sqrt_information,
        }
    }

    /// The residual `e`, not whitened. GTSAM: `PreintegrationBase::computeError`.
    pub fn error(
        &self,
        pose_i: &Pose3,
        velocity_i: &Vector3<f64>,
        pose_j: &Pose3,
        velocity_j: &Vector3<f64>,
        bias: &ImuBias,
    ) -> Vector9 {
        let state_i = NavState::new(pose_i, velocity_i);
        let state_j = NavState::new(pose_j, velocity_j);
        state_j.local_coordinates(&self.preintegrated.predict(&state_i, bias))
    }

    /// The residual and its Jacobians, not whitened. GTSAM: `ImuFactor::evaluateError`.
    ///
    /// The chain rule through [`NavState::local_coordinates`] and [`PreintegratedImu::predict`]
    /// gives Jacobians for steps of a [`NavState`], whose velocity part is in the body frame. Adding
    /// `d` to a velocity variable is the body-frame step `Rᵀ d`, hence the extra `Rᵀ`.
    pub fn linearize(
        &self,
        pose_i: &Pose3,
        velocity_i: &Vector3<f64>,
        pose_j: &Pose3,
        velocity_j: &Vector3<f64>,
        bias: &ImuBias,
    ) -> ImuLinearization {
        let state_i = NavState::new(pose_i, velocity_i);
        let state_j = NavState::new(pose_j, velocity_j);
        let (predicted, predicted_state_i, predicted_bias) =
            self.preintegrated.predict_with_jacobians(&state_i, bias);
        let (error, j_state_j, j_predicted) = state_j.local_coordinates_with_jacobians(&predicted);
        let j_state_i = j_predicted * predicted_state_i;

        let pose_part = |j: &Matrix9| -> Matrix9x6 { j.fixed_columns::<6>(0).into() };
        let velocity_part = |j: &Matrix9, rotation: &Matrix3<f64>| -> Matrix9x3 {
            j.fixed_columns::<3>(VEL) * rotation.transpose()
        };
        ImuLinearization {
            error,
            j_pose_i: pose_part(&j_state_i),
            j_velocity_i: velocity_part(&j_state_i, &state_i.rotation),
            j_pose_j: pose_part(&j_state_j),
            j_velocity_j: velocity_part(&j_state_j, &state_j.rotation),
            j_bias: j_predicted * predicted_bias,
        }
    }

    /// Multiplies the residual and its Jacobians by `W`, which leaves an ordinary least-squares
    /// problem with unit weights. GTSAM's linear system has the right-hand side `-W e`.
    pub fn whiten(&self, l: &ImuLinearization) -> ImuLinearization {
        let w = &self.sqrt_information;
        ImuLinearization {
            error: w * l.error,
            j_pose_i: w * l.j_pose_i,
            j_velocity_i: w * l.j_velocity_i,
            j_pose_j: w * l.j_pose_j,
            j_velocity_j: w * l.j_velocity_j,
            j_bias: w * l.j_bias,
        }
    }
}

/// `W = chol(Σ⁻¹)`, upper triangular. GTSAM: `noiseModel::Gaussian::Covariance`.
///
/// GTSAM treats Σ as diagonal if no off-diagonal entry exceeds 1e-9 in absolute value, whatever the
/// units. The entry between position and velocity is about `σ_a² T² / 2`, so this drops the
/// correlations of very short intervals (below 4.5 ms for σ_a = 0.01).
fn sqrt_information(covariance: &Matrix9) -> Matrix9 {
    let is_diagonal = (0..9).all(|i| (i + 1..9).all(|j| covariance[(i, j)].abs() <= 1e-9));
    if is_diagonal {
        let variances = covariance.diagonal();
        assert!(variances.min() > 0.0, "a variance of the IMU is zero");
        return Matrix9::from_diagonal(&variances.map(|variance| 1.0 / variance.sqrt()));
    }
    covariance
        .try_inverse()
        .and_then(|information| information.cholesky())
        .expect("the covariance of the IMU is not positive definite")
        .l()
        .transpose()
}
