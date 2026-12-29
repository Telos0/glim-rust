use glim_graph::{Factor, GaussianFactor, JacobianFactor, Key, NoiseModel, Values};
use glim_imu::{ImuBias, ImuResidual, PreintegratedImu, Vector9};

/// Connects the poses and velocities of two frames with the IMU samples in between, and with the
/// bias of the IMU. GTSAM: `ImuFactor`.
///
/// This only adds the keys. See [`ImuResidual`] for the error and its Jacobians.
#[derive(Debug, Clone)]
pub struct ImuFactor {
    /// `[pose_i, velocity_i, pose_j, velocity_j, bias]`
    keys: [Key; 5],
    residual: ImuResidual,
}

impl ImuFactor {
    /// `keys` are `[pose_i, velocity_i, pose_j, velocity_j, bias]`.
    ///
    /// # Panics
    /// If nothing was integrated, see [`ImuResidual::new`].
    pub fn new(keys: [Key; 5], preintegrated: PreintegratedImu) -> Self {
        Self {
            keys,
            residual: ImuResidual::new(preintegrated),
        }
    }

    fn bias(&self, values: &Values) -> ImuBias {
        ImuBias::from_vector(values.bias(self.keys[4]))
    }

    fn error_vector(&self, values: &Values) -> Vector9 {
        let [pose_i, velocity_i, pose_j, velocity_j, _] = self.keys;
        self.residual.error(
            values.pose3(pose_i),
            values.vector3(velocity_i),
            values.pose3(pose_j),
            values.vector3(velocity_j),
            &self.bias(values),
        )
    }
}

impl Factor for ImuFactor {
    fn keys(&self) -> &[Key] {
        &self.keys
    }

    fn error(&self, values: &Values) -> f64 {
        0.5 * (self.residual.sqrt_information * self.error_vector(values)).norm_squared()
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        let [pose_i, velocity_i, pose_j, velocity_j, bias] = self.keys;
        let l = self.residual.linearize(
            values.pose3(pose_i),
            values.vector3(velocity_i),
            values.pose3(pose_j),
            values.vector3(velocity_j),
            &self.bias(values),
        );
        let l = self.residual.whiten(&l);
        let jacobians = [
            (pose_i, l.j_pose_i.as_view()),
            (velocity_i, l.j_velocity_i.as_view()),
            (pose_j, l.j_pose_j.as_view()),
            (velocity_j, l.j_velocity_j.as_view()),
            (bias, l.j_bias.as_view()),
        ];
        let whitened = NoiseModel::isotropic_sigma(9, 1.0);
        JacobianFactor::new(&jacobians, l.error.as_view(), &whitened).into()
    }
}
