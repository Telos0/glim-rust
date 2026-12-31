//! The factor types that only need poses, vectors and biases.
//!
//! Each error vector `e` is given with its Jacobian `J`: `e(x ⊞ δ) ≈ e(x) + J δ`.

use glim_lie::{Pose3, so3::hat};
use nalgebra::{
    DMatrix, DVector, DVectorView, Matrix2x3, Matrix2x6, Matrix3, Matrix3x6, Vector2, Vector3,
};

use crate::factor_graph::Factor;
use crate::gaussian_factor::{GaussianFactor, HessianFactor, JacobianFactor};
use crate::noise::NoiseModel;
use crate::values::{Key, Values, Variable, VectorValues};

/// Pulls a variable towards a known value `z`. GTSAM: `PriorFactor`.
///
/// `e = -(z ⊟ x)`, that is `-Log(x⁻¹ z) = Log(z⁻¹ x)` for a pose and `x - z` for the others.
///
/// GTSAM uses `J = I`. For a pose the exact Jacobian is `Jr⁻¹(e)`, the inverse right Jacobian of the
/// exponential map, so this only holds close to `z`.
#[derive(Debug, Clone)]
pub struct Prior {
    key: [Key; 1],
    prior: Variable,
    noise: NoiseModel,
}

impl Prior {
    pub fn new(key: Key, prior: impl Into<Variable>, noise: NoiseModel) -> Self {
        Self {
            key: [key],
            prior: prior.into(),
            noise,
        }
    }

    fn error_vector(&self, values: &Values) -> DVector<f64> {
        -values[self.key[0]].local_coordinates(&self.prior)
    }
}

impl Factor for Prior {
    fn keys(&self) -> &[Key] {
        &self.key
    }

    fn error(&self, values: &Values) -> f64 {
        self.noise.loss(self.error_vector(values).as_view())
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        let e = self.error_vector(values);
        let j = DMatrix::identity(e.len(), e.len());
        JacobianFactor::new(&[(self.key[0], j.as_view())], e.as_view(), &self.noise).into()
    }
}

/// Measures the difference `z` between two variables. GTSAM: `BetweenFactor`.
///
/// `e = h ⊟ z` with `h = x1⁻¹ x2`, that is `Log(z⁻¹ x1⁻¹ x2)`, for poses and `h = x2 - x1` for the
/// others.
///
/// The Jacobians are those of `h`: `J1 = -Ad(h⁻¹)`, `J2 = I` for poses, `J1 = -I`, `J2 = I` for the
/// others. For poses GTSAM neglects the derivative of `Log`, a factor `Jr⁻¹(e)` on the left (unless
/// it is built with `GTSAM_SLOW_BUT_CORRECT_BETWEENFACTOR`). That is fine as long as the errors at
/// the solution are small. If large ones remain, because the measurements contradict each other, the
/// gradient `Jᵀb` vanishes at a point that is not the minimum of the cost.
#[derive(Debug, Clone)]
pub struct Between {
    keys: [Key; 2],
    measured: Variable,
    noise: NoiseModel,
}

impl Between {
    pub fn new(key1: Key, key2: Key, measured: impl Into<Variable>, noise: NoiseModel) -> Self {
        Self {
            keys: [key1, key2],
            measured: measured.into(),
            noise,
        }
    }

    /// `h` and `J1`
    fn predict(&self, values: &Values) -> (Variable, DMatrix<f64>) {
        let [x1, x2] = self.keys.map(|key| &values[key]);
        let minus_identity = || -DMatrix::identity(x1.dim(), x1.dim());
        match (x1, x2) {
            (Variable::Pose3(a), Variable::Pose3(b)) => {
                let (h, j1, _) = a.between_with_jacobians(b);
                (h.into(), DMatrix::from_column_slice(6, 6, j1.as_slice()))
            }
            (Variable::Vector3(a), Variable::Vector3(b)) => {
                (Variable::Vector3(b - a), minus_identity())
            }
            (Variable::Bias(a), Variable::Bias(b)) => (Variable::Bias(b - a), minus_identity()),
            _ => panic!("different types: {x1:?} and {x2:?}"),
        }
    }
}

impl Factor for Between {
    fn keys(&self) -> &[Key] {
        &self.keys
    }

    fn error(&self, values: &Values) -> f64 {
        let e = self.measured.local_coordinates(&self.predict(values).0);
        self.noise.loss(e.as_view())
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        let (h, j1) = self.predict(values);
        let e = self.measured.local_coordinates(&h);
        let j2 = DMatrix::identity(e.len(), e.len());
        let [key1, key2] = self.keys;
        let jacobians = [(key1, j1.as_view()), (key2, j2.as_view())];
        JacobianFactor::new(&jacobians, e.as_view(), &self.noise).into()
    }
}

/// Pulls the position of a pose towards `z`, and leaves the rotation alone.
/// GTSAM: `PoseTranslationPrior`.
///
/// `e = t - z`. The translation of `x Exp(δ)` is `t + R δ_t` to first order, hence `J = [0 R]`.
#[derive(Debug, Clone)]
pub struct PoseTranslationPrior {
    key: [Key; 1],
    translation: Vector3<f64>,
    noise: NoiseModel,
}

impl PoseTranslationPrior {
    pub fn new(key: Key, translation: Vector3<f64>, noise: NoiseModel) -> Self {
        Self {
            key: [key],
            translation,
            noise,
        }
    }

    fn error_vector(&self, pose: &Pose3) -> Vector3<f64> {
        pose.translation - self.translation
    }
}

impl Factor for PoseTranslationPrior {
    fn keys(&self) -> &[Key] {
        &self.key
    }

    fn error(&self, values: &Values) -> f64 {
        let e = self.error_vector(values.pose3(self.key[0]));
        self.noise.loss(e.as_view())
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        let pose = values.pose3(self.key[0]);
        let mut j = Matrix3x6::zeros();
        j.fixed_columns_mut::<3>(3).copy_from(&pose.rotation);
        let e = self.error_vector(pose);
        JacobianFactor::new(&[(self.key[0], j.as_view())], e.as_view(), &self.noise).into()
    }
}

/// Pulls a direction that is known in the frame of the pose towards a known direction in the world, and leaves
/// the rotation around it and the position alone. GTSAM: `Pose3AttitudeFactor`.
///
/// With the direction of gravity, for example, this holds roll and pitch, but not yaw. With unit vectors `z`
/// (world) and `b` (frame of the pose), and two unit vectors `B = [b1 b2]` orthogonal to `z` and to each other:
///
/// ```text
/// e = Bᵀ R b        J = [-Bᵀ R hat(b)  0]
/// ```
///
/// `|e|` is the sine of the angle between `z` and `R b`. It is also zero if they are opposite, so the initial
/// value has to be within 90° of the solution.
#[derive(Debug, Clone)]
pub struct Attitude {
    key: [Key; 1],
    /// `Bᵀ`
    tangent: Matrix2x3<f64>,
    local: Vector3<f64>,
    noise: NoiseModel,
}

impl Attitude {
    /// `world` and `local` are the same direction in the world and in the frame of the pose, of any length. The
    /// noise model has 2 dimensions.
    pub fn new(key: Key, world: Vector3<f64>, local: Vector3<f64>, noise: NoiseModel) -> Self {
        let z = world.normalize();
        // The axis that is the farthest from the direction. GTSAM: `Unit3::basis`.
        let distances = z.abs();
        let axis = match distances.min() {
            min if min == distances.x => Vector3::x(),
            min if min == distances.y => Vector3::y(),
            _ => Vector3::z(),
        };
        let b1 = z.cross(&axis).normalize();
        let b2 = z.cross(&b1);
        Self {
            key: [key],
            tangent: Matrix2x3::from_rows(&[b1.transpose(), b2.transpose()]),
            local: local.normalize(),
            noise,
        }
    }

    fn error_vector(&self, pose: &Pose3) -> Vector2<f64> {
        self.tangent * (pose.rotation * self.local).normalize()
    }
}

impl Factor for Attitude {
    fn keys(&self) -> &[Key] {
        &self.key
    }

    fn error(&self, values: &Values) -> f64 {
        let e = self.error_vector(values.pose3(self.key[0]));
        self.noise.loss(e.as_view())
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        let pose = values.pose3(self.key[0]);
        let mut j = Matrix2x6::zeros();
        j.fixed_columns_mut::<3>(0)
            .copy_from(&(self.tangent * pose.rotation * hat(&-self.local)));
        let e = self.error_vector(pose);
        JacobianFactor::new(&[(self.key[0], j.as_view())], e.as_view(), &self.noise).into()
    }
}

/// Requires that the vector variable `v` is the vector `local` in the frame of the pose:
/// `e = R local - v`. gtsam_points: `RotateVector3Factor`.
///
/// GLIM connects the velocity in world coordinates with a velocity known in the frame of a submap.
///
/// `R exp(δ_r) local ≈ R local + R (δ_r × local)`, hence `J_pose = [-R hat(local)  0]` and
/// `J_v = -I`.
#[derive(Debug, Clone)]
pub struct RotateVector3 {
    keys: [Key; 2],
    local: Vector3<f64>,
    noise: NoiseModel,
}

impl RotateVector3 {
    pub fn new(pose: Key, v: Key, local: Vector3<f64>, noise: NoiseModel) -> Self {
        Self {
            keys: [pose, v],
            local,
            noise,
        }
    }

    fn error_vector(&self, values: &Values) -> Vector3<f64> {
        let [pose, v] = self.keys;
        values.pose3(pose).rotation * self.local - values.vector3(v)
    }
}

impl Factor for RotateVector3 {
    fn keys(&self) -> &[Key] {
        &self.keys
    }

    fn error(&self, values: &Values) -> f64 {
        self.noise.loss(self.error_vector(values).as_view())
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        let [pose, v] = self.keys;
        let mut j_pose = Matrix3x6::zeros();
        j_pose
            .fixed_columns_mut::<3>(0)
            .copy_from(&(values.pose3(pose).rotation * hat(&-self.local)));
        let j_v = -Matrix3::identity();
        let e = self.error_vector(values);
        let jacobians = [(pose, j_pose.as_view()), (v, j_v.as_view())];
        JacobianFactor::new(&jacobians, e.as_view(), &self.noise).into()
    }
}

/// A quadratic cost that was computed earlier, around fixed values `x0`. GTSAM:
/// `LinearContainerFactor` with a `HessianFactor`.
///
/// Marginalization produces such factors: the variables are gone, but their effect on the others
/// remains as a quadratic function of `δ = x ⊟ x0`.
#[derive(Debug, Clone)]
pub struct LinearContainer {
    factor: HessianFactor,
    linearization_point: Values,
}

impl LinearContainer {
    /// `linearization_point` may contain more variables than the factor.
    ///
    /// # Panics
    /// If a variable of the factor is missing.
    pub fn new(factor: HessianFactor, linearization_point: &Values) -> Self {
        let mut own_values = Values::new();
        for &key in factor.columns().keys() {
            own_values.insert(key, linearization_point[key]);
        }
        Self {
            factor,
            linearization_point: own_values,
        }
    }

    /// `x ⊟ x0`
    fn delta(&self, values: &Values) -> VectorValues {
        self.linearization_point
            .iter()
            .map(|(key, x0)| (key, x0.local_coordinates(&values[key])))
            .collect()
    }
}

impl Factor for LinearContainer {
    fn keys(&self) -> &[Key] {
        self.factor.columns().keys()
    }

    fn error(&self, values: &Values) -> f64 {
        self.factor.error(&self.delta(values))
    }

    /// Moves the origin of the quadratic function to `values`. Inserting `δ + δ'` into
    /// `½ (δᵀGδ - 2 δᵀg + f)` gives the same form in `δ'` with
    ///
    /// ```text
    /// G' = G      g' = g - G δ      f' = f - 2 δᵀg + δᵀGδ
    /// ```
    ///
    /// For poses this treats `(x ⊞ δ') ⊟ x0` as `δ + δ'`, an approximation like in [`Prior`].
    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        let columns = self.factor.columns();
        let delta = columns.stack(&self.delta(values));
        let g_delta = self.factor.hessian() * &delta;
        let linear = self.factor.linear() - &g_delta;
        let constant =
            self.factor.constant() + delta.dot(&g_delta) - 2.0 * delta.dot(&self.factor.linear());

        let variables: Vec<(Key, usize)> = columns.iter().map(|(k, r)| (k, r.len())).collect();
        HessianFactor::new(
            &variables,
            self.factor.hessian(),
            linear.as_view(),
            constant,
        )
        .into()
    }
}

/// Adds a constant diagonal to the Hessian matrix, which holds a variable in place.
/// gtsam_points: `LinearDampingFactor`.
///
/// The minimum moves along with the linearization point, so this does not pull the variable anywhere
/// and its cost is always zero. It only makes each step smaller, like the damping of
/// Levenberg-Marquardt. GLIM fixes the first pose with it: scan matching and relative poses leave
/// the origin of the map undetermined.
#[derive(Debug, Clone)]
pub struct LinearDamping {
    key: [Key; 1],
    diagonal: DVector<f64>,
}

impl LinearDamping {
    pub fn new(key: Key, diagonal: DVectorView<f64>) -> Self {
        Self {
            key: [key],
            diagonal: diagonal.into_owned(),
        }
    }

    /// The same damping for all `dim` components.
    pub fn isotropic(key: Key, dim: usize, damping: f64) -> Self {
        Self::new(key, DVector::from_element(dim, damping).as_view())
    }
}

impl Factor for LinearDamping {
    fn keys(&self) -> &[Key] {
        &self.key
    }

    fn error(&self, _: &Values) -> f64 {
        0.0
    }

    fn linearize(&mut self, _: &Values) -> GaussianFactor {
        let dim = self.diagonal.len();
        let hessian = DMatrix::from_diagonal(&self.diagonal);
        let linear = DVector::zeros(dim);
        HessianFactor::new(
            &[(self.key[0], dim)],
            hessian.as_view(),
            linear.as_view(),
            0.0,
        )
        .into()
    }
}
