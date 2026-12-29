//! From the message of a LiDAR driver to the points that the odometry works with.
//!
//! 1. [`PointCloud2::to_raw_points`] reads the message.
//! 2. [`TimeKeeper`]: every driver has its own idea of time stamps. Afterwards the scan has the time of
//!    its first point, and the points have seconds relative to that.
//! 3. [`CloudPreprocessor`]: fewer points, without the useless ones, sorted by time, each with its
//!    nearest neighbours.
//!
//! Ported from GLIM, MIT License, Copyright (c) 2024 koide3. GLIM logs a warning about every irregularity
//! in the stamps. These crates do not log.

mod cloud_preprocessor;
mod point_cloud2;
mod time_keeper;

use nalgebra::Vector3;

pub use cloud_preprocessor::{
    CloudPreprocessor, CloudPreprocessorParams, CropBox, PreprocessedFrame,
};
pub use point_cloud2::{PointCloud2, PointField, Stamp};
pub use time_keeper::{PerPointTimeSettings, TimeKeeper};

/// A LiDAR scan. The attributes are empty or have one element per point.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RawPoints {
    /// Time of the first point in seconds, after [`TimeKeeper::process`].
    pub stamp: f64,
    /// Seconds since `stamp`, after [`TimeKeeper::process`].
    pub times: Vec<f64>,
    pub intensities: Vec<f64>,
    pub points: Vec<Vector3<f64>>,
}
