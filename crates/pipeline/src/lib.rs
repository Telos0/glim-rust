//! GLIM as one piece: sensor messages in, map out.
//!
//! ```text
//! caller's thread      thread 1       thread 2        thread 3
//! preprocessing ─────► odometry ────► submapping ───► global mapping ───► map
//!              scans            old frames       submaps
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
pub mod modules;
mod pipeline;
mod stages;

pub use input::SensorInput;
pub use live::{Live, LiveMap, LiveScan, LiveSubMap, ScanPose};
pub use pipeline::{Execution, Failure, Finished, Pipeline, Times, panic_message};
