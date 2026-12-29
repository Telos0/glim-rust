// Derived from glim_ros2 (glim_ros.cpp), MIT License.
// Copyright (c) 2024 koide3

use glim_config::GlobalConfig;
use glim_imu::ImuSample;
use glim_preprocess::{
    CloudPreprocessor, CloudPreprocessorParams, PerPointTimeSettings, PointCloud2,
    PreprocessedFrame, RawPoints, TimeKeeper,
};
use nalgebra::Vector3;

/// Standard gravity in m/s², for sensors that measure the acceleration in g.
const GRAVITY: f64 = 9.80665;

/// Turns sensor messages into IMU samples in SI units and preprocessed scans.
/// GLIM: `imu_callback` and `points_callback` of `GlimROS`.
pub struct SensorInput {
    /// Added to the stamps, in seconds.
    imu_time_offset: f64,
    points_time_offset: f64,
    /// `None` until the first IMU message, if it has to be found out.
    acc_scale: Option<f64>,
    ang_scale: f64,
    intensity_field: String,
    time_keeper: TimeKeeper,
    preprocessor: CloudPreprocessor,
}

impl SensorInput {
    /// Reads `config_ros`, `config_sensors` and `config_preprocess`.
    pub fn open(config: &GlobalConfig) -> Result<Self, String> {
        let ros = config.load("config_ros")?;
        let number = |name, default| ros.get("glim_ros", name).unwrap_or(default);
        let sensors = config.load("config_sensors")?;
        let preprocess = config.load("config_preprocess")?;
        let intensity_field = sensors.get("sensors", "intensity_field");
        Ok(Self {
            imu_time_offset: number("imu_time_offset", 0.0),
            points_time_offset: number("points_time_offset", 0.0),
            acc_scale: Some(number("acc_scale", 0.0)).filter(|scale: &f64| scale.abs() >= 1e-6),
            ang_scale: number("ang_scale", 1.0),
            intensity_field: intensity_field.unwrap_or_else(|| "intensity".into()),
            time_keeper: TimeKeeper::new(PerPointTimeSettings::from_config(&sensors)),
            preprocessor: CloudPreprocessor::new(CloudPreprocessorParams::from_config(
                &preprocess,
                &sensors,
            )?),
        })
    }

    /// Returns `None` if the sample is older than the last one and has to be dropped.
    pub fn imu(
        &mut self,
        stamp: f64,
        acceleration: Vector3<f64>,
        angular_velocity: Vector3<f64>,
    ) -> Option<ImuSample> {
        let acc_scale = *self
            .acc_scale
            .get_or_insert_with(|| guess_acc_scale(&acceleration));
        let stamp = stamp + self.imu_time_offset;
        self.time_keeper
            .validate_imu_stamp(stamp)
            .then(|| ImuSample {
                stamp,
                acceleration: acc_scale * acceleration,
                angular_velocity: self.ang_scale * angular_velocity,
            })
    }

    /// The first step for a scan. Every scan has to go through it, also one that is dropped afterwards,
    /// because the time keeper estimates the duration of a scan from the time between them.
    ///
    /// Returns `None` if the scan is older than the last one and has to be dropped.
    ///
    /// # Errors
    /// If the message can not be read, see [`PointCloud2::to_raw_points`]. GLIM skips such messages.
    pub fn raw_points(&mut self, message: &PointCloud2) -> Result<Option<RawPoints>, String> {
        let mut raw = message.to_raw_points(&self.intensity_field)?;
        raw.stamp += self.points_time_offset;
        let is_valid = self.time_keeper.process(&mut raw);
        Ok(is_valid.then_some(raw))
    }

    /// The second step, which takes much longer.
    pub fn preprocess(&mut self, raw: &RawPoints) -> PreprocessedFrame {
        self.preprocessor.preprocess(raw)
    }
}

/// Finds out from the first sample if the acceleration is in g or in m/s². This works as long as the
/// acceleration of the sensor is small compared to gravity.
fn guess_acc_scale(acceleration: &Vector3<f64>) -> f64 {
    let norm = acceleration.norm();
    if norm > 0.8 && norm < 1.2 {
        GRAVITY
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_of_the_acceleration() {
        for (norm, scale) in [
            (1.0, GRAVITY),
            (0.79, 1.0),
            (1.21, 1.0),
            (9.8, 1.0),
            (30.0, 1.0),
        ] {
            assert_eq!(guess_acc_scale(&Vector3::new(0.0, norm, 0.0)), scale);
        }
    }
}
