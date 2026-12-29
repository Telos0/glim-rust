// Derived from glim (initial_state_estimation.cpp), MIT License.
// Copyright (c) 2024 koide3

use glim_imu::{ImuBias, ImuSample};
use glim_lie::Pose3;
use nalgebra::{Rotation3, Unit, Vector3};

use crate::{InitialState, normalize_rotation};

/// Takes the mean direction of the acceleration for the direction up, which is right if the sensor does
/// not move. GLIM: `NaiveInitialStateEstimation`, `initialization_mode = "NAIVE"`.
#[derive(Debug, Clone)]
pub struct NaiveInitialization {
    /// `initialization_window_size`: seconds of IMU data to average.
    window_size: f64,
    imu_bias: ImuBias,
    first_stamp: f64,
    sum_acceleration: Vector3<f64>,
    ready: bool,
    given_state: Option<(Pose3, Vector3<f64>)>,
}

impl NaiveInitialization {
    /// The bias is not estimated: `imu_bias` is passed on.
    pub fn new(window_size: f64, imu_bias: ImuBias) -> Self {
        Self {
            window_size,
            imu_bias,
            first_stamp: 0.0,
            sum_acceleration: Vector3::zeros(),
            ready: false,
            given_state: None,
        }
    }

    /// Skips the estimation and uses the state from the config (`init_T_world_imu`, `init_v_world_imu`).
    pub fn set_initial_state(&mut self, t_world_imu: &Pose3, v_world_imu: &Vector3<f64>) {
        let rotation = normalize_rotation(&t_world_imu.rotation);
        let pose = Pose3::new(rotation, t_world_imu.translation);
        self.given_state = Some((pose, *v_world_imu));
    }

    pub fn insert_imu(&mut self, sample: &ImuSample) {
        if self.first_stamp < 1e-6 {
            self.first_stamp = sample.stamp;
        }
        if self.ready {
            return;
        }
        self.sum_acceleration += sample.acceleration;
        self.ready = sample.stamp - self.first_stamp > self.window_size
            && self.sum_acceleration.norm_squared() > 10.0;
    }

    /// `None` as long as there is not enough data.
    pub fn initial_state(&self) -> Option<InitialState> {
        let (t_world_imu, v_world_imu) = match self.given_state {
            Some(state) => state,
            None if self.ready => {
                let rotation = level(&self.sum_acceleration.normalize());
                (Pose3::new(rotation, Vector3::zeros()), Vector3::zeros())
            }
            None => return None,
        };
        Some(InitialState {
            // C++ means to set this to the time of the last sample, but `stamp = stamp;` assigns the
            // argument to itself (initial_state_estimation.cpp:49). GLIM does not read it.
            stamp: 0.0,
            t_world_imu,
            v_world_imu,
            imu_bias: self.imu_bias,
        })
    }
}

/// The shortest rotation that turns `up` into the z axis.
///
/// Like C++, does nothing for tilts below 2.56 degrees. The odometry then starts with up to that much
/// error in the direction of gravity, 0.44 m/s² sideways.
fn level(up: &Vector3<f64>) -> nalgebra::Matrix3<f64> {
    let cos = up.z;
    if cos >= 0.999 {
        return nalgebra::Matrix3::identity();
    }
    // Exactly upside down there is no unique axis. C++ goes on with an axis of zero, which gives -I, a
    // reflection and not a rotation (initial_state_estimation.cpp:73). No real sensor is that exact.
    let axis = Vector3::z().cross(up);
    let axis = axis.try_normalize(0.0).unwrap_or(axis);
    Rotation3::from_axis_angle(&Unit::new_unchecked(axis), -cos.acos()).into_inner()
}
