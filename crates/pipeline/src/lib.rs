//! GLIM as one piece: sensor messages in, map out. Or the pose of the robot in a map that is there already.
//!
//! ```text
//! caller's thread      thread 1       thread 2        thread 3
//! preprocessing ─────► odometry ────► submapping ───► global mapping ───► map
//!              scans            old frames       submaps
//! ```
//!
//! With a finished map, the localization takes the place of the global mapping:
//!
//! ```text
//! scans, clicks ──────► odometry ────► submapping ───► localization ────► T_map_odom, reports
//!                                                          ▲
//!                                                         map
//! ```
//!
//! - [`SensorInput`] brings the messages into one form. It is a part of the [`Pipeline`].
//! - [`modules`] has a trait for each of the other three steps. The configuration files say which
//!   implementation to use, and a new one has to be added only there.
//! - [`Pipeline`] connects them.
//!
//! It does not know where the messages come from: a bag, or a ROS node.
//!
//! Ported from GLIM, MIT License, Copyright (c) 2024 koide3.

mod input;
mod live;
#[cfg(test)]
mod localization_tests;
pub mod modules;
mod pipeline;
mod stages;

pub use glim_localization::{
    ClickRefusal, Decision, GlobalInitializationFailure, LocalizationState, RelocalizationFailure,
    Report, SubmapRefusal,
};
pub use input::SensorInput;
pub use live::{Live, LiveMap, LiveScan, LiveSubMap, ScanPose};
pub use pipeline::{Execution, Failure, Finished, Pipeline, Times, panic_message};
pub use stages::{AutomaticStart, Guess};
