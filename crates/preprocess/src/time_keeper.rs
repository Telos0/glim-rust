// Derived from glim (time_keeper.cpp), MIT License.
// Copyright (c) 2024 koide3

use glim_config::Config;

use crate::RawPoints;

/// How to read the per-point times. The default is that of `config_sensors.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerPointTimeSettings {
    /// `autoconf_perpoint_times`: guess `relative_time` and `point_time_scale` from the first scan that has
    /// per-point times.
    pub autoconf: bool,
    /// `autoconf_prefer_frame_time`: never change the stamp of a scan.
    pub prefer_frame_time: bool,
    /// `perpoint_relative_time`: the times count from the stamp of the scan. Otherwise they are absolute.
    pub relative_time: bool,
    /// `perpoint_time_scale`: converts the times to seconds.
    pub point_time_scale: f64,
}

impl Default for PerPointTimeSettings {
    fn default() -> Self {
        Self {
            autoconf: true,
            prefer_frame_time: false,
            relative_time: true,
            point_time_scale: 1.0,
        }
    }
}

impl PerPointTimeSettings {
    /// Reads `config_sensors.json`. The values for missing parameters are those of the C++ code.
    pub fn from_config(sensors: &Config) -> Self {
        let flag = |name, default| sensors.get("sensors", name).unwrap_or(default);
        Self {
            autoconf: flag("autoconf_perpoint_times", true),
            prefer_frame_time: flag("autoconf_prefer_frame_time", false),
            relative_time: flag("perpoint_relative_time", true),
            point_time_scale: sensors.get("sensors", "perpoint_time_scale").unwrap_or(1.0),
        }
    }
}

/// Brings the time stamps of all sensors to one convention. GLIM: `TimeKeeper`.
#[derive(Debug, Clone)]
pub struct TimeKeeper {
    settings: PerPointTimeSettings,
    last_points_stamp: Option<f64>,
    last_imu_stamp: Option<f64>,
    /// Final once there are 1000 samples.
    scan_duration: Option<f64>,
    scan_duration_history: Vec<f64>,
}

impl TimeKeeper {
    /// With `autoconf`, the other two parameters of the convention are ignored.
    pub fn new(mut settings: PerPointTimeSettings) -> Self {
        if settings.autoconf {
            settings.relative_time = true;
            settings.point_time_scale = 1.0;
        }
        Self {
            settings,
            last_points_stamp: None,
            last_imu_stamp: None,
            scan_duration: None,
            scan_duration_history: Vec::new(),
        }
    }

    /// Returns false if an IMU sample is older than the last one and has to be dropped.
    pub fn validate_imu_stamp(&mut self, stamp: f64) -> bool {
        if self.last_imu_stamp.is_some_and(|last| stamp < last) {
            return false;
        }
        self.last_imu_stamp = known(stamp);
        true
    }

    /// Changes `points.stamp` to the time of the first point and `points.times` to seconds relative to that.
    /// Returns false if the scan is older than the last one and has to be dropped.
    ///
    /// Not every input can be repaired. The times can still be wrong afterwards if
    /// - their number does not match, see [`Self::unify_times`]
    /// - they are relative, but not in seconds, and `autoconf` is on. Relative nanoseconds look like
    ///   absolute times, so the stamp becomes the smallest of them, about 0, and the times stay as they are.
    ///   glim_ros avoids this by converting uint32 times from nanoseconds.
    pub fn process(&mut self, points: &mut RawPoints) -> bool {
        self.unify_times(points);
        if self
            .last_points_stamp
            .is_some_and(|last| points.stamp < last)
        {
            return false;
        }
        self.last_points_stamp = known(points.stamp);
        true
    }

    /// GLIM: `replace_points_stamp`
    fn unify_times(&mut self, points: &mut RawPoints) {
        let num_points = points.points.len();
        if points.times.is_empty() {
            // Assume that the points are in the order of time and spread evenly over the scan.
            let duration = self.estimate_scan_duration(points.stamp).unwrap_or(0.0);
            points.times = (0..num_points)
                .map(|i| duration * i as f64 / num_points as f64)
                .collect();
            return;
        }
        if points.times.len() != num_points {
            // C++ only fixes the length. The remaining times are not converted (time_keeper.cpp:123).
            points.times.resize(num_points, 0.0);
            return;
        }

        let min_time = points.times.iter().copied().fold(f64::INFINITY, f64::min);
        let max_time = points
            .times
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);

        let settings = &mut self.settings;
        if settings.autoconf {
            // Decided once and kept, even if later scans look different.
            settings.autoconf = false;
            settings.relative_time = max_time < 1.0;
            if min_time > 1e16 {
                // Livox: absolute nanoseconds as f64
                settings.point_time_scale = 1e-9;
            }
        }

        let scale = settings.point_time_scale;
        if settings.relative_time {
            // Relative times can be negative if the stamp is that of the end of the scan. If the smallest
            // one is positive, it stays: the first point is then not at time zero.
            let shift = min_time.min(0.0);
            if !settings.prefer_frame_time {
                points.stamp += shift * scale;
            }
            for time in &mut points.times {
                *time = (*time - shift) * scale;
            }
        } else {
            if !settings.prefer_frame_time {
                points.stamp = min_time * scale;
            }
            for time in &mut points.times {
                *time = (*time - min_time) * scale;
            }
        }
    }

    /// The median time between two scans, or `None` if it is unknown or implausible.
    fn estimate_scan_duration(&mut self, stamp: f64) -> Option<f64> {
        if self.scan_duration.is_some() {
            return self.scan_duration;
        }
        let history = &mut self.scan_duration_history;
        history.push(stamp - self.last_points_stamp?);
        let middle = history.len() / 2;
        let duration = *history.select_nth_unstable_by(middle, f64::total_cmp).1;

        if history.len() == 1000 {
            // C++ keeps the estimate without the check below (time_keeper.cpp:217). So a sensor with 200 Hz
            // gets per-point times of zero at first, and then suddenly others.
            self.scan_duration = Some(duration).filter(|&d| d > 0.0);
            history.clear();
        }
        Some(duration).filter(|d| (0.01..=1.0).contains(d))
    }
}

/// GLIM takes a negative last stamp for "no stamp yet".
fn known(stamp: f64) -> Option<f64> {
    Some(stamp).filter(|&stamp| stamp >= 0.0)
}
