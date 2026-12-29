//! Runs the odometry on the os1_128 bag, like `golden/tool/dump_odometry.cpp`.

use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use glim_bag::{Message, read_bag};
use glim_imu::ImuSample;
use glim_odometry::{ImuOdometry, OdometryUpdate, ScanMatching};
use glim_preprocess::{CloudPreprocessor, CloudPreprocessorParams, PreprocessedFrame, TimeKeeper};

/// What happened to one scan.
pub struct Step<'a, M> {
    pub scan: usize,
    pub update: OdometryUpdate,
    pub odometry: &'a ImuOdometry<M>,
    /// For the preprocessing and the odometry.
    pub time: [Duration; 2],
}

pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Runs the first `num_scans` scans, without the IMU data between the two scans of `imu_gap`. Returns the
/// odometry at the end.
pub fn run<M: ScanMatching>(
    mut odometry: ImuOdometry<M>,
    num_scans: usize,
    imu_gap: (usize, usize),
    mut visit: impl FnMut(Step<M>),
) -> ImuOdometry<M> {
    let mut time_keeper = TimeKeeper::new(Default::default());
    // The defaults are the values of config_preprocess.json.
    let mut preprocessor = CloudPreprocessor::new(CloudPreprocessorParams::default());

    let mut num_read = 0;
    let mut num_processed = 0;
    let mut last_imu_time = f64::MIN;
    let mut waiting: VecDeque<(PreprocessedFrame, Duration)> = VecDeque::new();
    let bag = root().join("data/ros2/os1_128_01_downsampled");
    let mut process_next = |odometry: &mut ImuOdometry<M>, (frame, preprocessing)| {
        let start = Instant::now();
        let update = odometry.insert_frame(Arc::new(frame)).unwrap();
        let time = [preprocessing, start.elapsed()];
        if let Some(update) = update {
            visit(Step {
                scan: num_processed,
                update,
                odometry,
                time,
            });
        }
        num_processed += 1;
        num_processed
    };
    let mut num_done = 0;
    read_bag(
        &bag,
        "/os_cloud_node/imu",
        "/os_cloud_node/points",
        |_, message| {
            match message {
                Message::Imu(imu) => {
                    let stamp = imu.stamp.to_sec();
                    if !time_keeper.validate_imu_stamp(stamp) {
                        return ControlFlow::Continue(());
                    }
                    last_imu_time = stamp;
                    if !(imu_gap.0..imu_gap.1).contains(&num_read) {
                        odometry.insert_imu(ImuSample {
                            stamp,
                            acceleration: imu.linear_acceleration.into(),
                            angular_velocity: imu.angular_velocity.into(),
                        });
                    }
                }
                Message::Points(cloud) => {
                    let start = Instant::now();
                    let mut raw = cloud.to_raw_points("intensity").unwrap();
                    assert!(time_keeper.process(&mut raw));
                    waiting.push_back((preprocessor.preprocess(&raw), start.elapsed()));
                    num_read += 1;
                }
            }
            // A scan has to wait until the IMU data has caught up.
            while waiting
                .front()
                .is_some_and(|(frame, _)| frame.scan_end_time <= last_imu_time)
            {
                num_done = process_next(&mut odometry, waiting.pop_front().unwrap());
            }
            if num_done < num_scans {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            }
        },
    )
    .unwrap();
    if num_done < num_scans {
        for scan in waiting {
            process_next(&mut odometry, scan);
        }
    }
    odometry
}
