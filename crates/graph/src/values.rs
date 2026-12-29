use std::collections::BTreeMap;
use std::ops::Index;

use glim_lie::Pose3;
use nalgebra::{DVector, DVectorView, Vector3, Vector6};

/// Name of a variable. GTSAM: `Key`.
///
/// The numeric order matters: it breaks ties in [`crate::colamd`] and sorts the columns of the
/// linear factors.
pub type Key = u64;

/// One vector per variable, for example the optimizer step `δ`. GTSAM: `VectorValues`.
pub type VectorValues = BTreeMap<Key, DVector<f64>>;

/// The value of a variable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Variable {
    Pose3(Pose3),
    /// A velocity, for example.
    Vector3(Vector3<f64>),
    /// IMU bias `[accelerometer, gyroscope]`. GTSAM: `imuBias::ConstantBias`.
    Bias(Vector6<f64>),
}

impl Variable {
    /// Dimension of the tangent space, the number of columns in the linear system.
    pub fn dim(&self) -> usize {
        match self {
            Self::Pose3(_) | Self::Bias(_) => 6,
            Self::Vector3(_) => 3,
        }
    }

    /// `self ⊞ delta`: `T Exp(δ)` for a pose, `v + δ` for the others. GTSAM: `retract`.
    pub fn retract(&self, delta: DVectorView<f64>) -> Self {
        assert_eq!(delta.len(), self.dim());
        match self {
            Self::Pose3(pose) => Self::Pose3(pose.retract(&delta.fixed_rows::<6>(0).into())),
            Self::Vector3(v) => Self::Vector3(v + delta.fixed_rows::<3>(0)),
            Self::Bias(bias) => Self::Bias(bias + delta.fixed_rows::<6>(0)),
        }
    }

    /// `other ⊟ self`, the inverse of [`Self::retract`]: `Log(T⁻¹ T')` for a pose, `v' - v` for the
    /// others. GTSAM: `localCoordinates`.
    ///
    /// # Panics
    /// If the two variables have different types.
    pub fn local_coordinates(&self, other: &Self) -> DVector<f64> {
        match (self, other) {
            (Self::Pose3(a), Self::Pose3(b)) => to_dvector(a.local_coordinates(b).as_view()),
            (Self::Vector3(a), Self::Vector3(b)) => to_dvector((b - a).as_view()),
            (Self::Bias(a), Self::Bias(b)) => to_dvector((b - a).as_view()),
            _ => panic!("different types: {self:?} and {other:?}"),
        }
    }
}

fn to_dvector(v: DVectorView<f64>) -> DVector<f64> {
    v.into_owned()
}

impl From<Pose3> for Variable {
    fn from(pose: Pose3) -> Self {
        Self::Pose3(pose)
    }
}

impl From<Vector3<f64>> for Variable {
    fn from(v: Vector3<f64>) -> Self {
        Self::Vector3(v)
    }
}

/// The current estimate of all variables. GTSAM: `Values`.
///
/// Reading a variable that does not exist, or as the wrong type, is a programming error and panics.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Values(BTreeMap<Key, Variable>);

impl Values {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a variable or overwrites its value.
    pub fn insert(&mut self, key: Key, value: impl Into<Variable>) {
        self.0.insert(key, value.into());
    }

    pub fn get(&self, key: Key) -> Option<&Variable> {
        self.0.get(&key)
    }

    pub fn remove(&mut self, key: Key) {
        self.0.remove(&key);
    }

    /// In the order of the keys.
    pub fn iter(&self) -> impl Iterator<Item = (Key, &Variable)> {
        self.0.iter().map(|(&key, value)| (key, value))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn pose3(&self, key: Key) -> &Pose3 {
        match &self[key] {
            Variable::Pose3(pose) => pose,
            other => panic!("variable {key} is not a Pose3: {other:?}"),
        }
    }

    pub fn vector3(&self, key: Key) -> &Vector3<f64> {
        match &self[key] {
            Variable::Vector3(v) => v,
            other => panic!("variable {key} is not a Vector3: {other:?}"),
        }
    }

    pub fn bias(&self, key: Key) -> &Vector6<f64> {
        match &self[key] {
            Variable::Bias(bias) => bias,
            other => panic!("variable {key} is not a Bias: {other:?}"),
        }
    }

    /// Applies a step to every variable that has an entry in `delta`.
    pub fn retract(&self, delta: &VectorValues) -> Self {
        let retract = |(&key, value): (&Key, &Variable)| match delta.get(&key) {
            Some(d) => (key, value.retract(d.as_view())),
            None => (key, *value),
        };
        Self(self.0.iter().map(retract).collect())
    }
}

impl Index<Key> for Values {
    type Output = Variable;

    fn index(&self, key: Key) -> &Variable {
        self.get(key)
            .unwrap_or_else(|| panic!("variable {key} has no value"))
    }
}
