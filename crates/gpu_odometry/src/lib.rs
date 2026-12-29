//! The odometry of GLIM's GPU preset.
//!
//! [`GpuScanMatching`] connects every scan directly with the last scans and with keyframes, and
//! [`glim_odometry::ImuOdometry`] does the rest.
//!
//! This is not part of `glim-odometry`, so that the CPU version does not need the GPU libraries.
//!
//! Ported from GLIM, MIT License, Copyright (c) 2024 koide3.

mod keyframes;
mod scan_matching;
#[cfg(all(test, feature = "recordings"))]
mod step_test;

use glim_odometry::ImuOdometry;

pub use scan_matching::GpuScanMatching;

/// GLIM: `OdometryEstimationGPU`
pub type GpuOdometry = ImuOdometry<GpuScanMatching>;
