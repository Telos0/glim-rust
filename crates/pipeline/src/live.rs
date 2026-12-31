// The anchor of the odometry is derived from glim_ros2 (rviz_viewer.cpp) and glim (trajectory_manager.cpp),
// MIT License. Copyright (c) 2024 koide3

//! What a robot needs while the map is being made, or while it drives in one.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use glim_lie::Pose3;
use glim_localization::Report;
use glim_mapping::{CompactCloud, SubMap};
use glim_odometry::OdometryUpdate;
use nalgebra::Vector3;

/// Where the odometry sees the robot. Later scans can still improve it, but not here.
#[derive(Debug, Clone, PartialEq)]
pub struct ScanPose {
    /// Beginning of the scan
    pub stamp: f64,
    pub t_odom_imu: Pose3,
    /// In the odometry frame
    pub v_odom_imu: Vector3<f64>,
    /// In the IMU frame, without the bias
    pub angular_velocity: Vector3<f64>,
    pub t_lidar_imu: Pose3,
}

/// The points of a scan without the motion of the sensor.
#[derive(Debug, Clone)]
pub struct LiveScan {
    /// Beginning of the scan
    pub stamp: f64,
    /// In the IMU frame at `stamp`. Shared with the odometry, not a copy.
    pub points: Arc<Vec<Vector3<f64>>>,
}

/// The map after an update of the global mapping.
#[derive(Debug, Clone)]
pub struct LiveMap {
    /// Corrects the drift of the odometry: `t_map_odom * t_odom_imu` is the pose in the map. A localization gives the map
    /// before it knows this, see [`Live::t_map_odom`].
    pub t_map_odom: Pose3,
    pub submaps: Vec<LiveSubMap>,
}

#[derive(Debug, Clone)]
pub struct LiveSubMap {
    pub t_map_origin: Pose3,
    /// Relative to the origin. Shared with the global mapping, not a copy.
    pub points: Arc<Vec<Vector3<f32>>>,
}

/// The results so far. Shared by the pipeline, its threads and the caller, who can keep it longer than the pipeline to
/// see the last ones.
#[derive(Default)]
pub struct Live {
    num_processed_scans: AtomicUsize,
    /// Not taken by the caller yet, oldest first
    poses: Mutex<VecDeque<ScanPose>>,
    /// Only the latest one, so that the points do not pile up if the caller does not want them
    scan: Mutex<Option<LiveScan>>,
    /// Only the latest one, if the caller has not taken it yet
    map: Mutex<Option<LiveMap>>,
    /// Only for a localization
    t_map_odom: Mutex<Option<Pose3>>,
    /// Clicks that must not wait for a search without a click, see [`Execution::Live`](crate::Execution::Live).
    num_urgent_clicks: AtomicUsize,
    /// Not taken by the caller yet, oldest first
    reports: Mutex<VecDeque<Report>>,
}

impl Live {
    pub(crate) fn num_processed_scans(&self) -> usize {
        self.num_processed_scans.load(Ordering::Relaxed)
    }

    pub(crate) fn num_urgent_clicks(&self) -> usize {
        self.num_urgent_clicks.load(Ordering::Relaxed)
    }

    pub(crate) fn urgent_click(&self) {
        self.num_urgent_clicks.fetch_add(1, Ordering::Relaxed);
    }

    /// `update` is `None` during the initialization.
    pub(crate) fn scan_processed(&self, update: Option<&OdometryUpdate>) {
        if let Some(update) = update {
            let frame = &update.frame;
            self.poses.lock().unwrap().push_back(ScanPose {
                stamp: frame.stamp,
                t_odom_imu: frame.t_world_imu,
                v_odom_imu: frame.v_world_imu,
                angular_velocity: update.angular_velocity,
                t_lidar_imu: frame.t_lidar_imu,
            });
            *self.scan.lock().unwrap() = Some(LiveScan {
                stamp: frame.stamp,
                points: frame.points.clone(),
            });
        }
        self.num_processed_scans.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn map_changed(&self, submaps: &[SubMap<CompactCloud>]) {
        let Some(last) = submaps.last() else {
            return;
        };
        // The end of the last submap as the global mapping and as the odometry see it. GLIM looks up the pose
        // that the odometry gave the scan at first. Here it is the final one, which fits better to the poses
        // that the odometry gives now.
        let t_map_end = last.t_world_origin.compose(&last.t_origin_endpoint_r);
        let t_odom_end = &last.odom_frames[last.odom_frames.len() - 1].t_world_imu;
        let submaps = submaps.iter().map(|submap| LiveSubMap {
            t_map_origin: submap.t_world_origin,
            points: submap.cloud.points.clone(),
        });
        *self.map.lock().unwrap() = Some(LiveMap {
            t_map_odom: t_map_end.compose(&t_odom_end.inverse()),
            submaps: submaps.collect(),
        });
    }

    pub(crate) fn map_loaded(&self, submaps: Vec<LiveSubMap>) {
        *self.map.lock().unwrap() = Some(LiveMap {
            t_map_odom: Pose3::identity(),
            submaps,
        });
    }

    pub(crate) fn report(&self, report: Report) {
        *self.t_map_odom.lock().unwrap() = report.t_map_odom;
        self.reports.lock().unwrap().push_back(report);
    }

    /// The pose of the oldest scan that was not taken yet.
    pub fn take_pose(&self) -> Option<ScanPose> {
        self.poses.lock().unwrap().pop_front()
    }

    /// The points of the latest scan, if they were not taken yet.
    pub fn take_scan(&self) -> Option<LiveScan> {
        self.scan.lock().unwrap().take()
    }

    /// The map, if it has changed since the last call. The one of a localization comes once.
    pub fn take_map(&self) -> Option<LiveMap> {
        self.map.lock().unwrap().take()
    }

    /// Only for a localization: its newest correction. For a robot: `t_map_odom * pose.t_odom_imu` is where it is now, if
    /// `pose` is that of the newest scan. `None` before the first relocalization.
    ///
    /// Which scan is the first to get a correction depends on timing here. [`Report::stamp`] does not.
    pub fn t_map_odom(&self) -> Option<Pose3> {
        *self.t_map_odom.lock().unwrap()
    }

    /// Only for a localization: what became of the oldest submap or click that was not taken yet.
    pub fn take_report(&self) -> Option<Report> {
        self.reports.lock().unwrap().pop_front()
    }
}

#[cfg(test)]
mod tests {
    use glim_imu::ImuBias;
    use glim_odometry::EstimationFrame;
    use nalgebra::Vector6;

    use super::*;

    fn pose(xi: [f64; 6]) -> Pose3 {
        Pose3::exp(&Vector6::from(xi))
    }

    /// The global mapping has moved the last submap, and optimized within it before.
    #[test]
    fn map_to_odom_corrects_the_last_pose() {
        let t_odom_imu = pose([0.1, -0.2, 0.3, 1.0, 2.0, 3.0]);
        let frame = EstimationFrame {
            id: 0,
            stamp: 1.0,
            t_lidar_imu: Pose3::identity(),
            t_world_imu: t_odom_imu,
            v_world_imu: Vector3::zeros(),
            imu_bias: ImuBias::new(Vector3::zeros(), Vector3::zeros()),
            covariances: None,
            raw: Arc::default(),
            imu_rate_trajectory: Vec::new(),
            points: Arc::default(),
            normals: Arc::default(),
            covs: Arc::default(),
        };
        let submap = SubMap {
            id: 0,
            t_world_origin: pose([0.0, 0.1, 1.5, 7.0, -8.0, 0.5]),
            t_origin_endpoint_l: Pose3::identity(),
            t_origin_endpoint_r: pose([0.2, 0.0, -0.1, 0.4, 0.5, 0.0]),
            cloud: CompactCloud::default(),
            frames: vec![frame.clone()],
            odom_frames: vec![frame],
        };
        let live = Live::default();
        live.map_changed(std::slice::from_ref(&submap));

        let t_map_imu = live.take_map().unwrap().t_map_odom.compose(&t_odom_imu);
        let expected = submap.t_world_origin.compose(&submap.t_origin_endpoint_r);
        assert!(t_map_imu.local_coordinates(&expected).norm() < 1e-12);
    }
}
