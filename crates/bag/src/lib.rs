//! Reads IMU and point cloud messages from ROS2 bags without ROS.
//!
//! A bag is one or more `.db3` or `.mcap` files. Both store the receive time and the serialized
//! message, which [`cdr`] decodes. `.mcap` files can be compressed (zstd, lz4). `.db3` files that
//! rosbag2 compressed as a whole (`.db3.zstd`) have to be decompressed first.

mod cdr;
mod mcap;
mod sqlite;

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

pub use glim_preprocess::{PointCloud2, PointField, Stamp};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Debug, Clone, PartialEq)]
pub struct Imu {
    pub stamp: Stamp,
    pub frame_id: String,
    pub linear_acceleration: [f64; 3],
    pub angular_velocity: [f64; 3],
}

#[derive(Debug, Clone, PartialEq)]
pub enum Message {
    Imu(Imu),
    Points(PointCloud2),
}

/// A message as it is stored.
struct RawMessage<'a> {
    /// In nanoseconds.
    received: i64,
    topic: &'a str,
    /// For example `sensor_msgs/msg/Imu`.
    type_name: &'a str,
    data: &'a [u8],
}

trait BagFile {
    /// When the first message was received. `None` if there is no message.
    fn start_time(&self) -> Result<Option<i64>>;

    /// Passes the messages of `topics` to `visit`, ordered by receive time.
    fn read(
        &mut self,
        topics: [&str; 2],
        visit: &mut dyn FnMut(RawMessage) -> Result<ControlFlow<()>>,
    ) -> Result<ControlFlow<()>>;
}

/// Passes the messages of two topics to `visit` in the order in which they were received, together
/// with that time in nanoseconds, until the bag ends or `visit` returns `Break`.
///
/// `bag` is a `.db3` or `.mcap` file, or the directory of a bag, which may be split into several
/// files.
pub fn read_bag(
    bag: &Path,
    imu_topic: &str,
    points_topic: &str,
    mut visit: impl FnMut(i64, Message) -> ControlFlow<()>,
) -> Result<()> {
    let mut decode_and_visit = |message: RawMessage| {
        let is_imu = message.topic == imu_topic;
        let expected = if is_imu {
            "sensor_msgs/msg/Imu"
        } else {
            "sensor_msgs/msg/PointCloud2"
        };
        if message.type_name != expected {
            let (topic, actual) = (message.topic, message.type_name);
            return Err(format!("{topic} has type {actual}, expected {expected}").into());
        }
        let decoded = if is_imu {
            Message::Imu(cdr::decode_imu(message.data)?)
        } else {
            Message::Points(cdr::decode_points(message.data)?)
        };
        Ok(visit(message.received, decoded))
    };
    for mut file in open_files(bag)? {
        let flow = file.read([imu_topic, points_topic], &mut decode_and_visit)?;
        if flow.is_break() {
            break;
        }
    }
    Ok(())
}

/// Opens the files of a bag, oldest first. Their names do not sort correctly: `_10` before `_2`.
fn open_files(bag: &Path) -> Result<Vec<Box<dyn BagFile>>> {
    let paths: Vec<PathBuf> = if bag.is_dir() {
        let entries = std::fs::read_dir(bag)?;
        entries
            .map(|entry| Ok(entry?.path()))
            .collect::<Result<_>>()?
    } else {
        vec![bag.into()]
    };
    let mut files = Vec::new();
    for path in paths {
        let file: Result<Box<dyn BagFile>> = match path.extension().and_then(|e| e.to_str()) {
            Some("db3") => sqlite::Sqlite::open(&path).map(|file| Box::new(file) as _),
            Some("mcap") => mcap::Mcap::open(&path).map(|file| Box::new(file) as _),
            _ => continue,
        };
        let file = file.map_err(|e| format!("{}: {e}", path.display()))?;
        files.push((file.start_time()?, file));
    }
    if files.is_empty() {
        return Err(format!("{}: no .db3 or .mcap file", bag.display()).into());
    }
    files.sort_by_key(|(start, _)| *start);
    Ok(files.into_iter().map(|(_, file)| file).collect())
}
