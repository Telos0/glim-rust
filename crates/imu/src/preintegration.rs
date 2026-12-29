use glim_lie::{
    Pose3,
    so3::{self, hat},
};
use nalgebra::{Matrix3, Vector3, Vector6};

use crate::{
    GRAVITY, ImuBias, Matrix9, Matrix9x3, Matrix9x6, NavState, POS, ROT, VEL, Vector9, join,
    set_block, split,
};

/// White noise densities (standard deviations in continuous time), equal on all axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuNoise {
    /// m/s²/√Hz
    pub accelerometer: f64,
    /// rad/s/√Hz
    pub gyroscope: f64,
    /// Extra position noise that covers the error of the integration itself, m/√s
    pub integration: f64,
}

/// Relative motion of the IMU over a time interval. GTSAM: `PreintegratedImuMeasurements` with
/// `TangentPreintegration`.
///
/// The position and velocity of an IMU depend on where it starts, how fast it moves and which way is
/// down, and the optimizer keeps changing its mind about all of these. The trick is to integrate as
/// if starting at rest at the origin without gravity. The result `delta = [theta, p, v]` depends on
/// the measurements only, and [`Self::predict`] adds the rest in closed form.
///
/// "Tangent" refers to the orientation: it is integrated as a rotation vector `theta`, with
/// `R = exp(theta)`. The better known method of Forster et al. multiplies rotation matrices instead
/// and gives a slightly different result.
///
/// What does depend on the state is the bias. The samples are corrected with a fixed estimate
/// `bias_hat`, and later changes of the bias are applied to first order with `bias_jacobian`.
#[derive(Debug, Clone, PartialEq)]
pub struct PreintegratedImu {
    noise: ImuNoise,
    bias_hat: ImuBias,
    delta_time: f64,
    delta: Vector9,
    bias_jacobian: Matrix9x6,
    covariance: Matrix9,
}

impl PreintegratedImu {
    /// An empty interval. `bias_hat` is subtracted from every sample.
    pub fn new(noise: ImuNoise, bias_hat: ImuBias) -> Self {
        Self {
            noise,
            bias_hat,
            delta_time: 0.0,
            delta: Vector9::zeros(),
            bias_jacobian: Matrix9x6::zeros(),
            covariance: Matrix9::zeros(),
        }
    }

    /// Length of the interval in seconds.
    pub fn delta_time(&self) -> f64 {
        self.delta_time
    }

    /// `[theta, p, v]` in the frame of the first pose, for the bias `bias_hat`.
    pub fn delta(&self) -> &Vector9 {
        &self.delta
    }

    /// `∂delta / ∂bias`, with the columns ordered `[accelerometer, gyroscope]`.
    pub fn bias_jacobian(&self) -> &Matrix9x6 {
        &self.bias_jacobian
    }

    /// Covariance of `delta` caused by the noise of the samples.
    pub fn covariance(&self) -> &Matrix9 {
        &self.covariance
    }

    /// Appends a sample that is held constant for `dt` seconds.
    /// GTSAM: `PreintegratedImuMeasurements::integrateMeasurement`.
    ///
    /// With `A`, `B` and `C` from [`propagate`], the first-order propagation is that of an EKF:
    /// ```text
    /// J ← A J - [B C]
    /// Σ ← A Σ Aᵀ + B (σ_a²/dt) Bᵀ + C (σ_g²/dt) Cᵀ + σ_i² dt (position block)
    /// ```
    /// `-[B C]` because the bias is subtracted from the sample. `σ²/dt` is the variance of white
    /// noise averaged over `dt`: B and C contain a factor `dt`, so the variance grows by `σ² dt`.
    ///
    /// # Panics
    /// If `dt` is not positive.
    pub fn integrate(
        &mut self,
        acceleration: &Vector3<f64>,
        angular_velocity: &Vector3<f64>,
        dt: f64,
    ) {
        assert!(dt > 0.0, "dt has to be positive, got {dt}");

        let Propagation { delta, a, b, c } = propagate(
            &self.delta,
            &(acceleration - self.bias_hat.accelerometer),
            &(angular_velocity - self.bias_hat.gyroscope),
            dt,
        );

        let mut bc = Matrix9x6::zeros();
        bc.fixed_columns_mut::<3>(0).copy_from(&b);
        bc.fixed_columns_mut::<3>(3).copy_from(&c);

        self.delta_time += dt;
        self.delta = delta;
        self.bias_jacobian = a * self.bias_jacobian - bc;
        self.covariance = a * self.covariance * a.transpose()
            + b * b.transpose() * (self.noise.accelerometer.powi(2) / dt)
            + c * c.transpose() * (self.noise.gyroscope.powi(2) / dt);
        for i in POS..POS + 3 {
            self.covariance[(i, i)] += self.noise.integration.powi(2) * dt;
        }
    }

    /// `delta + J (bias - bias_hat)`: approximates what the integration would have given with `bias`.
    /// The Jacobian is [`Self::bias_jacobian`]. GTSAM: `biasCorrectedDelta`.
    pub fn bias_corrected_delta(&self, bias: &ImuBias) -> Vector9 {
        self.delta + self.bias_jacobian * self.bias_increment(bias)
    }

    fn bias_increment(&self, bias: &ImuBias) -> Vector6<f64> {
        bias.to_vector() - self.bias_hat.to_vector()
    }

    /// The state at the end of the interval, given the state at its start.
    /// GTSAM: `PreintegrationBase::predict`.
    pub fn predict(&self, state: &NavState, bias: &ImuBias) -> NavState {
        state.retract(&self.state_step(state, bias))
    }

    /// [`Self::predict`] and its Jacobians with respect to `state` and `bias`.
    ///
    /// The state enters twice, as the point to start from and through the step itself:
    /// `J_state = J_retract_state + J_retract_step * ∂step/∂state`.
    pub fn predict_with_jacobians(
        &self,
        state: &NavState,
        bias: &ImuBias,
    ) -> (NavState, Matrix9, Matrix9x6) {
        let step = self.state_step(state, bias);
        let (predicted, j_state, j_step) = state.retract_with_jacobians(&step);
        (
            predicted,
            j_state + j_step * self.state_step_jacobian(state),
            j_step * self.bias_jacobian,
        )
    }

    /// Adds what the integration left out, initial velocity and gravity, in the body frame of
    /// `state`. GTSAM: `NavState::correctPIM`.
    /// ```text
    /// step = [theta,  p + T Rᵀ v₀ + T²/2 Rᵀ g,  v + T Rᵀ g]
    /// ```
    fn state_step(&self, state: &NavState, bias: &ImuBias) -> Vector9 {
        let (theta, p, v) = split(&self.bias_corrected_delta(bias));
        let t = self.delta_time;
        let r_t = state.rotation.transpose();
        let body_velocity = r_t * state.velocity;
        let body_gravity = r_t * GRAVITY;
        join(
            &theta,
            &(p + t * body_velocity + 0.5 * t * t * body_gravity),
            &(v + t * body_gravity),
        )
    }

    /// Jacobian of [`Self::state_step`] with respect to the state.
    ///
    /// `(R exp(d_r))ᵀ x ≈ Rᵀ x + hat(Rᵀ x) d_r`. The velocity `v₀ + R d_v` contributes
    /// `T Rᵀ R d_v = T d_v`.
    fn state_step_jacobian(&self, state: &NavState) -> Matrix9 {
        let t = self.delta_time;
        let r_t = state.rotation.transpose();
        let hat_velocity = hat(&(r_t * state.velocity));
        let hat_gravity = hat(&(r_t * GRAVITY));

        let mut j = Matrix9::zeros();
        set_block(
            &mut j,
            POS,
            ROT,
            &(t * hat_velocity + 0.5 * t * t * hat_gravity),
        );
        set_block(&mut j, POS, VEL, &Matrix3::from_diagonal_element(t));
        set_block(&mut j, VEL, ROT, &(t * hat_gravity));
        j
    }
}

/// Result of [`propagate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Propagation {
    /// The new `[theta, p, v]`
    pub delta: Vector9,
    /// Jacobian with respect to the old `delta`
    pub a: Matrix9,
    /// Jacobian with respect to the acceleration
    pub b: Matrix9x3,
    /// Jacobian with respect to the angular velocity
    pub c: Matrix9x3,
}

/// One preintegration step with bias-free measurements that are held constant for `dt`.
/// GTSAM: `TangentPreintegration::UpdatePreintegrated`.
///
/// ```text
/// theta⁺ = theta + Jr(theta)⁻¹ w dt
/// p⁺     = p + v dt + R a dt²/2         with R = exp(theta)
/// v⁺     = v + R a dt
/// ```
/// The gyroscope measures `w` in the body frame, `exp(theta) exp(w dt)`. `Jr⁻¹` converts it to a
/// rate of change of the rotation vector: `exp(theta + Jr⁻¹ w dt) ≈ exp(theta) exp(w dt)`.
///
/// The Jacobians, by blocks of `[theta, p, v]`:
/// ```text
///     [ I + dt D          0  0    ]       [ 0          ]       [ Jr⁻¹ dt ]
/// A = [ dt²/2 ∂(Ra)/∂θ    I  dt I ]   B = [ dt²/2 R    ]   C = [ 0       ]
///     [ dt    ∂(Ra)/∂θ    0  I    ]       [ dt    R    ]       [ 0       ]
///
/// ∂(R a)/∂θ = -R hat(a) Jr      D = ∂(Jr⁻¹ w)/∂θ
/// ```
pub fn propagate(
    delta: &Vector9,
    acceleration: &Vector3<f64>,
    angular_velocity: &Vector3<f64>,
    dt: f64,
) -> Propagation {
    let (theta, p, v) = split(delta);
    let rotation = so3::exp(&theta);
    let jr_inv = so3::log_jacobian(&theta);
    let theta_rate = jr_inv * angular_velocity;
    let ra = rotation * acceleration;
    let half_dt2 = 0.5 * dt * dt;

    let d_theta_rate = theta_rate_derivative(&theta, &rotation, &jr_inv, &theta_rate);
    let d_ra = rotation * hat(&-acceleration) * so3::exp_jacobian(&theta);

    let mut a = Matrix9::identity();
    set_block(&mut a, ROT, ROT, &(Matrix3::identity() + d_theta_rate * dt));
    set_block(&mut a, POS, ROT, &(d_ra * half_dt2));
    set_block(&mut a, POS, VEL, &Matrix3::from_diagonal_element(dt));
    set_block(&mut a, VEL, ROT, &(d_ra * dt));

    let mut b = Matrix9x3::zeros();
    set_block(&mut b, POS, 0, &(rotation * half_dt2));
    set_block(&mut b, VEL, 0, &(rotation * dt));

    let mut c = Matrix9x3::zeros();
    set_block(&mut c, ROT, 0, &(jr_inv * dt));

    Propagation {
        delta: join(
            &(theta + theta_rate * dt),
            &(p + v * dt + ra * half_dt2),
            &(v + ra * dt),
        ),
        a,
        b,
        c,
    }
}

/// `D = ∂(Jr(θ)⁻¹ w)/∂θ` with `c = Jr(θ)⁻¹ w` given. The `H1` output of GTSAM's
/// `DexpFunctor::applyRightJacobianInverse`.
///
/// Differentiating `Jr(θ) c(θ) = w` gives `D = -Jr⁻¹ M`, where `M = ∂(Jr(θ) c)/∂θ` with c fixed.
///
/// glim-lie computes `M` (`Dexp::left_jacobian_times_derivative`) but keeps it private. It is
/// visible in the Jacobian of `Pose3::exp([omega, c])`, whose lower left block is
/// `Q = exp(omega)ᵀ ∂(Jl(omega) c)/∂omega`. Since `Jr(θ) = Jl(-θ)`, take `omega = -θ`. Then
/// `Q = -exp(θ) M`, and `D = Jr⁻¹ exp(θ)ᵀ Q`.
fn theta_rate_derivative(
    theta: &Vector3<f64>,
    rotation: &Matrix3<f64>,
    jr_inv: &Matrix3<f64>,
    c: &Vector3<f64>,
) -> Matrix3<f64> {
    let xi = Vector6::new(-theta.x, -theta.y, -theta.z, c.x, c.y, c.z);
    let (_, j) = Pose3::exp_with_jacobian(&xi);
    let q: Matrix3<f64> = j.fixed_view::<3, 3>(3, 0).into();
    jr_inv * rotation.transpose() * q
}
