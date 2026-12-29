//! Compares the os1_128_01 bag with what ROS2's own reader returns (`golden/generate_bag.sh`), and
//! reads a small bag made here to check splitting and errors.

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use glim_bag::{Message, read_bag};
use glim_golden::{load_f64, load_i64};

const IMU: &str = "/os_cloud_node/imu";
const POINTS: &str = "/os_cloud_node/points";

fn dataset() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ros2/os1_128_01_downsampled")
}

#[test]
fn matches_ros() {
    let (mut order, mut imu_stamps, mut imu_values) = (vec![], vec![], vec![]);
    let (mut points, mut fields) = (vec![], vec![]);
    read_bag(&dataset(), IMU, POINTS, |received, message| {
        order.extend([received, matches!(message, Message::Points(_)) as i64]);
        match message {
            Message::Imu(imu) => {
                assert_eq!(imu.frame_id, "os_imu");
                imu_stamps.extend([imu.stamp.sec as i64, imu.stamp.nanosec as i64]);
                imu_values.extend(imu.linear_acceleration);
                imu_values.extend(imu.angular_velocity);
            }
            Message::Points(cloud) => {
                assert_eq!(cloud.frame_id, "os_sensor");
                assert!(!cloud.is_bigendian);
                let (words, rest) = cloud.data.as_chunks::<4>();
                assert!(rest.is_empty());
                // The same order-dependent checksum as in dump_bag.py
                let checksum = words.iter().zip(1u64..).fold(0u64, |sum, (word, i)| {
                    sum.wrapping_add(i.wrapping_mul(u32::from_le_bytes(*word) as u64))
                });
                points.extend([cloud.stamp.sec as i64, cloud.stamp.nanosec as i64]);
                points.extend([cloud.height, cloud.width].map(i64::from));
                points.extend([cloud.point_step, cloud.row_step].map(i64::from));
                points.extend([cloud.data.len() as i64, checksum as i64]);
                fields = cloud.fields;
            }
        }
        ControlFlow::Continue(())
    })
    .unwrap();

    assert_eq!(imu_stamps.len(), 2 * 11525);
    assert_eq!(points.len(), 8 * 1153);
    assert_eq!(order, load_i64("bag/order.npy").data);
    assert_eq!(imu_stamps, load_i64("bag/imu_stamps.npy").data);
    assert_eq!(imu_values, load_f64("bag/imu_values.npy").data);
    assert_eq!(points, load_i64("bag/points.npy").data);
    let layout: Vec<i64> = fields
        .iter()
        .flat_map(|f| [f.offset as i64, f.datatype as i64, f.count as i64])
        .collect();
    assert_eq!(layout, load_i64("bag/fields.npy").data);
}

/// The first 330 messages, written to `.mcap` by ROS2 (`golden/tool/convert_bag.py`).
fn mcap(compression: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../golden/data/bag")
        .join(format!("mcap_{compression}"))
}

#[test]
fn mcap_equals_db3() {
    let read = |bag: &Path, imu: &str, limit: usize| {
        let mut messages = vec![];
        read_bag(bag, imu, POINTS, |received, message| {
            messages.push((received, message));
            if messages.len() == limit {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
        messages
    };
    for compression in ["none", "lz4", "zstd"] {
        let actual = read(&mcap(compression), IMU, usize::MAX);
        // One of the 330 messages is on another topic, /tf_static.
        assert_eq!(actual.len(), 329, "{compression}");
        let is_imu = |m: &&(i64, Message)| matches!(m.1, Message::Imu(_));
        assert!((1..329).contains(&actual.iter().filter(is_imu).count()));
        assert!(
            actual == read(&dataset(), IMU, actual.len()),
            "{compression}"
        );
        assert_eq!(read(&mcap(compression), IMU, 3), actual[..3]);
    }
    // The other topics are not returned, not even if none of the wanted ones exists.
    let nothing = read_bag(&mcap("zstd"), "/no", "/such", |_, _| {
        panic!("got a message")
    });
    nothing.unwrap();
}

#[test]
fn incomplete_mcap() {
    let path = std::env::temp_dir().join(format!("glim-bag-test-{}.mcap", std::process::id()));
    let bytes = std::fs::read(mcap("zstd").join("mcap_zstd_0.mcap")).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
    assert!(read_bag(&path, IMU, POINTS, |_, _| ControlFlow::Continue(())).is_err());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn stops_when_told_to() {
    let mut count = 0;
    read_bag(&dataset(), IMU, POINTS, |_, _| {
        count += 1;
        if count == 3 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })
    .unwrap();
    assert_eq!(count, 3);
}

/// An IMU message whose stamp is `sec`, the rest zero.
fn imu_bytes(sec: u32) -> Vec<u8> {
    let mut data = vec![0, 1, 0, 0];
    data.extend(sec.to_le_bytes());
    data.extend([0; 4]); // nanosec
    data.extend([1, 0, 0, 0, 0]); // empty frame_id: length 1, terminating zero
    data.resize(4 + 16 + 37 * 8, 0);
    data
}

fn write_bag(path: &Path, messages: &[(i64, Vec<u8>)]) {
    let file = rusqlite::Connection::open(path).unwrap();
    file.execute_batch(
        "CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT, type TEXT);
         CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB);
         INSERT INTO topics VALUES (1, '/imu', 'sensor_msgs/msg/Imu');",
    )
    .unwrap();
    for (timestamp, data) in messages {
        file.execute(
            "INSERT INTO messages(topic_id, timestamp, data) VALUES (1, ?1, ?2)",
            (timestamp, data),
        )
        .unwrap();
    }
}

fn stamps(bag: &Path, topic: &str, points: &str) -> glim_bag::Result<Vec<i32>> {
    let mut stamps = vec![];
    read_bag(bag, topic, points, |_, message| {
        if let Message::Imu(imu) = message {
            stamps.push(imu.stamp.sec);
        }
        ControlFlow::Continue(())
    })?;
    Ok(stamps)
}

#[test]
fn split_bags_and_errors() {
    let directory = std::env::temp_dir().join(format!("glim-bag-test-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    // Out of order inside a file, and file names that sort the wrong way round
    write_bag(
        &directory.join("a_2.db3"),
        &[(2, imu_bytes(2)), (1, imu_bytes(1))],
    );
    write_bag(&directory.join("a_10.db3"), &[(3, imu_bytes(3))]);
    assert_eq!(stamps(&directory, "/imu", "/points").unwrap(), [1, 2, 3]);

    // The IMU topic given as the point cloud topic
    let error = stamps(&directory, "/other", "/imu").unwrap_err();
    assert!(error.to_string().contains("has type sensor_msgs/msg/Imu"));

    let mut truncated = imu_bytes(4);
    truncated.truncate(100);
    write_bag(&directory.join("a_11.db3"), &[(4, truncated)]);
    let error = stamps(&directory, "/imu", "/points").unwrap_err();
    assert!(error.to_string().contains("ends too early"));

    std::fs::remove_dir_all(&directory).unwrap();
    assert!(stamps(&directory, "/imu", "/points").is_err());
}
