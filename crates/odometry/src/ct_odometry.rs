// Derived from glim (odometry_estimation_ct.cpp), MIT License.
// Copyright (c) 2024 koide3

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use glim_config::Config;
use glim_graph::factors::{Between, Prior};
use glim_graph::{FactorGraph, Key, LevenbergMarquardt, NoiseModel, Values, Variable};
use glim_imu::ImuBias;
use glim_lie::Pose3;
use glim_points::{IVox, estimate_covariances};
use glim_preprocess::PreprocessedFrame;
use glim_smoother::{FixedLagSmootherWithFallback, Isam2Params, Timestamps, symbol};
use nalgebra::{Matrix3, Matrix6, Vector3, Vector6};

use crate::{Covariances, CtGicpFactor, EstimationFrame};

/// `config_odometry_ct.json`. The number of threads is that of the global thread pool of Rayon.
#[derive(Debug, Clone, PartialEq)]
pub struct CtOdometryParams {
    /// See [`IVox::new`].
    pub ivox_resolution: f64,
    pub ivox_min_points_dist: f64,
    pub ivox_lru_thresh: usize,

    pub max_correspondence_distance: f64,
    /// Precision (1/σ²) with which a scan begins where the last one ended.
    pub location_consistency_inf_scale: f64,
    /// Precision with which a scan ends where it began. In spite of its name in C++, this does not
    /// pull towards the last velocity, but towards standing still.
    pub constant_velocity_inf_scale: f64,
    pub lm_max_iterations: usize,

    /// Seconds until a frame is final.
    pub smoother_lag: f64,
    pub isam2: Isam2Params,
    /// Compute [`EstimationFrame::covariances`].
    pub compute_covs: bool,
}

impl CtOdometryParams {
    /// Parameters that the file does not have get the default of the C++ code, which is not the value in
    /// GLIM's file.
    ///
    /// # Panics
    /// If the file asks for Dogleg, which is not ported.
    pub fn from_config(config: &Config) -> Self {
        const MODULE: &str = "odometry_estimation";
        let float = |name, default| config.get::<f64>(MODULE, name).unwrap_or(default);
        let integer = |name, default| config.get::<usize>(MODULE, name).unwrap_or(default);
        let boolean = |name| config.get::<bool>(MODULE, name).unwrap_or(false);
        assert!(!boolean("use_isam2_dogleg"), "Dogleg is not supported");
        Self {
            ivox_resolution: float("ivox_resolution", 1.0),
            ivox_min_points_dist: float("ivox_min_points_dist", 0.05),
            ivox_lru_thresh: integer("ivox_lru_thresh", 30),
            max_correspondence_distance: float("max_correspondence_distance", 1.0),
            location_consistency_inf_scale: float("location_consistency_inf_scale", 1e-3),
            constant_velocity_inf_scale: float("constant_velocity_inf_scale", 1e-3),
            lm_max_iterations: integer("lm_max_iterations", 8),
            smoother_lag: float("smoother_lag", 5.0),
            isam2: Isam2Params {
                relinearize_threshold: float("isam2_relinearize_thresh", 0.1),
                relinearize_skip: integer("isam2_relinearize_skip", 1),
            },
            compute_covs: boolean("compute_covs"),
        }
    }
}

/// Estimates the motion of a LiDAR without an IMU. GLIM: `OdometryEstimationCT`.
///
/// The state of a scan are its poses at the begin (`x`) and at the end (`y`). For each scan:
///
/// 1. Predict both poses from the motion during the last two scans.
/// 2. Align the scan with the map, which finds both poses at once ([`CtGicpFactor`]). Two weak priors hold
///    them where the scan does not determine them.
/// 3. Move the points to the begin of the scan with the motion that was found.
/// 4. Add them to the map.
/// 5. Pass the poses to the smoother.
///
/// The map is never corrected, so an error in a pose stays forever.
///
/// The last step does not change the poses. Everything the smoother gets to know are the results of the
/// registration: as priors, and as relative poses computed from them. They can not contradict each other.
/// It is there for extension modules of GLIM, which can add factors, and for the covariances.
#[derive(Clone)]
pub struct CtOdometry {
    params: CtOdometryParams,
    /// The points of all scans in the world frame, except where no scan has been for a while
    map: Arc<IVox>,
    /// Those that are still in the time window of the smoother
    frames: VecDeque<EstimationFrame>,
    num_frames: usize,
    smoother: FixedLagSmootherWithFallback,
}

impl CtOdometry {
    pub fn new(params: CtOdometryParams) -> Self {
        Self {
            map: Arc::new(IVox::new(
                params.ivox_resolution,
                params.ivox_min_points_dist,
                params.ivox_lru_thresh,
                false,
            )),
            frames: VecDeque::new(),
            num_frames: 0,
            smoother: FixedLagSmootherWithFallback::new(params.smoother_lag, params.isam2),
            params,
        }
    }

    /// Returns the frame of this scan, and the frames that left the time window, which are final. The world
    /// is the LiDAR frame of the first scan.
    ///
    /// The last frames of a sequence never leave the time window. In C++ they do not reach the map: other
    /// than the odometry with an IMU, this one does not implement `get_remaining_frames`. Here
    /// [`Self::active_frames`] has them.
    ///
    /// # Panics
    /// If the scan has no points.
    pub fn insert_frame(
        &mut self,
        raw: Arc<PreprocessedFrame>,
    ) -> (EstimationFrame, Vec<EstimationFrame>) {
        let id = self.num_frames;
        self.num_frames += 1;
        let (normals, covs) = estimate_covariances(&raw.points, &raw.neighbors);
        let mut frame = EstimationFrame {
            id,
            stamp: raw.stamp,
            t_lidar_imu: Pose3::identity(),
            t_world_imu: Pose3::identity(),
            v_world_imu: Vector3::zeros(),
            imu_bias: ImuBias::new(Vector3::zeros(), Vector3::zeros()),
            covariances: None,
            points: Arc::new(raw.points.clone()),
            raw,
            imu_rate_trajectory: Vec::new(),
            // C++ does not compute them again after the deskewing, as it does with the covariances.
            normals: Arc::new(normals),
            covs: Arc::new(covs),
        };

        let mut factors = FactorGraph::new();
        let end = if id == 0 {
            // The motion during the first scan is unknown.
            let one = Pose3::identity();
            factors.add(Prior::new(x(0), one, precision(1e6)));
            factors.add(Between::new(x(0), y(0), one, precision(1e6)));
            one
        } else {
            let last_end = self.estimate(y(id - 1));
            let end = self.register(&mut frame);
            let begin = frame.t_world_imu;
            for (key1, pose1, key2, pose2) in [
                (y(id - 1), last_end, x(id), begin),
                (x(id), begin, y(id), end),
            ] {
                let measured = pose1.between(&pose2);
                factors.add(Between::new(key1, key2, measured, precision(1e3)));
            }
            factors.add(Prior::new(x(id), begin, precision(1e3)));
            factors.add(Prior::new(y(id), end, precision(1e3)));
            end
        };

        let pose = frame.t_world_imu;
        let r = pose.rotation;
        let points: Vec<_> = (frame.points.iter())
            .map(|p| pose.transform_from(p))
            .collect();
        let covs: Vec<_> = (frame.covs.iter()).map(|c| r * c * r.transpose()).collect();
        // The factor is gone, so this is the only reference and nothing is copied.
        Arc::make_mut(&mut self.map).insert(&points, &covs);

        let mut values = Values::new();
        values.insert(x(id), pose);
        values.insert(y(id), end);
        let stamps = Timestamps::from([(x(id), frame.stamp), (y(id), frame.stamp)]);
        self.smoother
            .update(factors, values, &stamps)
            .expect("every variable has a prior");

        let newest = frame.stamp;
        self.frames.push_back(frame);
        let mut marginalized = Vec::new();
        while self.frames.len() > 1
            && newest - self.frames[0].stamp >= self.params.smoother_lag - 0.1
        {
            marginalized.extend(self.frames.pop_front());
        }
        for i in 0..self.frames.len() {
            self.frames[i].t_world_imu = self.estimate(x(self.frames[i].id));
        }

        let compute_covs = self.params.compute_covs;
        let frame = self.frames.back_mut().unwrap();
        if compute_covs {
            let covariance = self.smoother.marginal_covariance(x(id));
            frame.covariances = Some(Covariances {
                pose: covariance.fixed_view::<6, 6>(0, 0).into(),
                velocity: Matrix3::zeros(),
                bias: Matrix6::zeros(),
            });
        }
        (frame.clone(), marginalized)
    }

    /// The frames that are not final yet, oldest first.
    pub fn active_frames(&self) -> impl Iterator<Item = &EstimationFrame> {
        self.frames.iter()
    }

    /// The pose of the LiDAR at the end of the last scan, the most recent one that is known. The frame only
    /// has the pose at the begin.
    ///
    /// # Panics
    /// If there is no scan yet.
    pub fn end_pose(&mut self) -> Pose3 {
        self.estimate(y(self.num_frames - 1))
    }

    /// Finds the poses of a scan by registration. Sets the pose of the frame, which is that at the begin of
    /// the scan, its velocity and its points. Returns the pose at the end.
    fn register(&mut self, frame: &mut EstimationFrame) -> Pose3 {
        let twist = self.predict_twist();
        let last = &self.frames[self.frames.len() - 1];
        let (last_id, last_time) = (last.id, time_span(last));
        // C++ makes the rotations orthogonal again if their determinant is off by 1e-12. In 1153 scans it only
        // reaches 2e-14, so this is left out.
        let last_begin = self.estimate(x(last_id));
        let last_end = self.estimate(y(last_id));

        let time = time_span(frame);
        let begin = last_end.compose(&Pose3::exp(&(twist * (time.start - last_time.end))));
        let end = begin.compose(&Pose3::exp(&(twist * (time.end - time.start))));
        let (begin_key, end_key) = (x(frame.id), y(frame.id));
        let mut values = Values::new();
        values.insert(begin_key, begin);
        values.insert(end_key, end);

        let params = &self.params;
        let factor = CtGicpFactor::new(
            [begin_key, end_key],
            self.map.clone(),
            frame.points.clone(),
            frame.covs.clone(),
            &frame.raw.times,
            params.max_correspondence_distance,
        );
        let location_consistency = precision(params.location_consistency_inf_scale);
        let constant_velocity = precision(params.constant_velocity_inf_scale);
        let mut graph = FactorGraph::new();
        graph.add(factor.clone());
        graph.add(Prior::new(begin_key, last_end, location_consistency));
        graph.add(Between::new(
            begin_key,
            end_key,
            Pose3::identity(),
            constant_velocity,
        ));
        let mut optimizer = LevenbergMarquardt {
            max_iterations: params.lm_max_iterations,
            initial_lambda: 1e-10,
            absolute_error_tolerance: 1e-2,
            ..Default::default()
        };
        let values = optimizer.optimize(&mut graph, values);
        let (begin, end) = (*values.pose3(begin_key), *values.pose3(end_key));

        let points = factor.deskewed_source_points(&begin, &end);
        let (_, covs) = estimate_covariances(&points, &frame.raw.neighbors);
        frame.points = Arc::new(points);
        frame.covs = Arc::new(covs);
        frame.t_world_imu = begin;
        frame.v_world_imu =
            (begin.translation - last_begin.translation) / (time.start - last_time.start);
        end
    }

    /// `[angular, linear]` velocity in the LiDAR frame, from the begin of the last but one scan to the end
    /// of the last one. Zero if there is only one scan in the time window.
    fn predict_twist(&mut self) -> Vector6<f64> {
        let n = self.frames.len();
        if n < 2 {
            return Vector6::zeros();
        }
        let (previous, last) = (&self.frames[n - 2], &self.frames[n - 1]);
        let duration = time_span(last).end - previous.stamp;
        let (previous, last) = (previous.id, last.id);
        let motion = self.estimate(x(previous)).between(&self.estimate(y(last)));
        0.85 * motion.log() / duration
    }

    fn estimate(&mut self, key: Key) -> Pose3 {
        let estimate = self.smoother.calculate_estimate_of(key);
        match estimate.expect("every variable has a prior") {
            Variable::Pose3(pose) => pose,
            _ => unreachable!("all variables are poses"),
        }
    }
}

/// Pose at the begin of a scan
fn x(id: usize) -> Key {
    symbol('x', id as u64)
}

/// Pose at the end of a scan
fn y(id: usize) -> Key {
    symbol('y', id as u64)
}

fn precision(precision: f64) -> NoiseModel {
    NoiseModel::isotropic_precision(6, precision)
}

/// The times of the first and the last point
fn time_span(frame: &EstimationFrame) -> Range<f64> {
    let times = &frame.raw.times;
    frame.stamp + times[0]..frame.stamp + times[times.len() - 1]
}
