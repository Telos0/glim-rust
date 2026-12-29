use nalgebra::{Vector3, Vector6};

/// Slowly varying offsets of an IMU: `measurement = true value + bias + noise`.
/// GTSAM: `imuBias::ConstantBias`. The default is zero.
///
/// It is a plain vector space, so the optimizer updates it by addition.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ImuBias {
    /// m/s²
    pub accelerometer: Vector3<f64>,
    /// rad/s
    pub gyroscope: Vector3<f64>,
}

impl ImuBias {
    pub fn new(accelerometer: Vector3<f64>, gyroscope: Vector3<f64>) -> Self {
        Self {
            accelerometer,
            gyroscope,
        }
    }

    /// Reads `[accelerometer, gyroscope]`.
    pub fn from_vector(v: &Vector6<f64>) -> Self {
        Self::new(v.fixed_rows::<3>(0).into(), v.fixed_rows::<3>(3).into())
    }

    /// `[accelerometer, gyroscope]`
    pub fn to_vector(&self) -> Vector6<f64> {
        let (a, g) = (&self.accelerometer, &self.gyroscope);
        Vector6::new(a.x, a.y, a.z, g.x, g.y, g.z)
    }
}
