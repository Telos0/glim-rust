// Derived from glim (odometry_estimation_imu.cpp), MIT License.
// Copyright (c) 2024 koide3

use std::collections::VecDeque;
use std::sync::Arc;

use glim_config::{Config, GlobalConfig};
use glim_graph::factors::{Between, LinearDamping, Prior};
use glim_graph::{FactorGraph, IndeterminantSystem, Key, NoiseModel, Values, Variable};
use glim_imu::{
    ImuBias, ImuIntegrator, ImuNoise, ImuSample, Integration, NavState, deskew_with_imu_poses,
};
use glim_lie::{Pose3, so3};
use glim_points::estimate_covariances;
use glim_preprocess::PreprocessedFrame;
use glim_smoother::{FixedLagSmootherWithFallback, ImuFactor, Isam2Params, Timestamps, symbol};
use nalgebra::{Vector3, Vector6};

use crate::{
    Covariances, EstimationFrame, InitialState, LooseInitialization, NaiveInitialization,
    RobustInitialization,
};

const MODULE: &str = "odometry_estimation";

/// Pose of the IMU (`T_world_imu`) at the stamp of a frame.
pub fn pose_key(id: usize) -> Key {
    symbol('x', id as u64)
}
/// Its velocity in the world frame.
pub fn velocity_key(id: usize) -> Key {
    symbol('v', id as u64)
}
/// The bias of the IMU.
pub fn bias_key(id: usize) -> Key {
    symbol('b', id as u64)
}

/// What a scan says about the motion. This is the part in which GLIM's CPU and GPU odometry differ.
pub trait ScanMatching {
    /// Returns the factors for the newest frame, the last one in `frames`.
    ///
    /// Before that comes the previous frame, except when the first frame of all is added. The pose of the
    /// new frame is a prediction from the IMU. If the scan matching has a better one, it should write it to
    /// `new_values` as the starting point for the smoother.
    fn create_factors(
        &mut self,
        frames: &mut VecDeque<EstimationFrame>,
        new_values: &mut Values,
    ) -> FactorGraph;

    /// Called after the smoother has updated the estimates in `frames`. `new_factors` are all factors that
    /// were added for the newest frame, also those of the IMU.
    fn finish_frame(&mut self, _frames: &VecDeque<EstimationFrame>, _new_factors: FactorGraph) {}
}

/// Odometry from a LiDAR and an IMU. GLIM: `OdometryEstimationIMU`.
///
/// For every scan:
/// 1. Integrate the IMU since the last scan, which predicts the new pose and velocity.
/// 2. Integrate on until the end of the scan, and use these poses to remove the motion from the points.
/// 3. [`ScanMatching`]: compare the points with earlier ones.
/// 4. Give the measurements to the smoother, which finds the poses, velocities and biases of the last
///    seconds (`smoother_lag`) that fit best to all of them.
///
/// ```text
///  b0 ───────── b1 ───────── b2      the bias changes slowly
///    \            \
/// x0 ── IMU ── x1 ── IMU ── x2       each IMU factor: pose and velocity of two frames, one bias
/// v0           v1           v2
/// │            │            │
/// └─────── scan matching ───┘
/// ```
///
/// Frames that leave the time window will not change any more. They are handed over to the mapping.
///
/// C++ also has statistics on how good the IMU prediction is (`IMUValidation`). They only go to the log and
/// are left out.
pub struct ImuOdometry<M> {
    params: Params,
    /// `None` once the first frame is there.
    initialization: Option<Initialization>,
    imu: ImuIntegrator,
    smoother: FixedLagSmootherWithFallback,
    /// The time window. The ids are consecutive.
    frames: VecDeque<EstimationFrame>,
    scan_matching: M,
}

/// Result of [`ImuOdometry::insert_frame`].
pub struct OdometryUpdate {
    /// The new frame.
    pub frame: EstimationFrame,
    /// Of the IMU at `frame.stamp`, in its own frame and without the bias, in rad/s.
    pub angular_velocity: Vector3<f64>,
    /// The frames that left the time window, oldest first.
    pub marginalized: Vec<EstimationFrame>,
}

/// GLIM: `OdometryEstimationIMUParams`
struct Params {
    t_lidar_imu: Pose3,
    /// From the config. Only a starting value, unless `fix_imu_bias` is set.
    imu_bias: ImuBias,
    /// How fast the bias may change: standard deviation after one second, in m/s² and rad/s.
    bias_noise_accelerometer: f64,
    bias_noise_gyroscope: f64,
    fix_imu_bias: bool,
    init_pose_damping_scale: f64,
    /// seconds
    smoother_lag: f64,
    compute_covs: bool,
    save_imu_rate_trajectory: bool,
}

enum Initialization {
    Naive(NaiveInitialization),
    Loose(LooseInitialization),
    Robust(RobustInitialization),
}

impl Initialization {
    fn new(
        odometry: &Config,
        t_lidar_imu: Pose3,
        imu_bias: ImuBias,
        noise: ImuNoise,
    ) -> Result<Self, String> {
        let window_size = odometry.get(MODULE, "initialization_window_size");
        let naive = NaiveInitialization::new(window_size.unwrap_or(1.0), imu_bias);

        let pose = odometry.get_pose(MODULE, "init_T_world_imu");
        let velocity: Option<Vector3<f64>> = odometry
            .get::<[f64; 3]>(MODULE, "init_v_world_imu")
            .map(Into::into);
        if pose.is_some() || velocity.is_some() {
            let mut naive = naive;
            let pose = pose.unwrap_or(Pose3::identity());
            naive.set_initial_state(&pose, &velocity.unwrap_or_default());
            return Ok(Self::Naive(naive));
        }

        let window_size = window_size.unwrap_or(1.0);
        let mode: Option<String> = odometry.get(MODULE, "initialization_mode");
        match mode.as_deref() {
            Some("NAIVE") => Ok(Self::Naive(naive)),
            Some("LOOSE") => Ok(Self::Loose(LooseInitialization::new(
                t_lidar_imu,
                window_size,
                noise,
            ))),
            Some("ROBUST") | None => Ok(Self::Robust(RobustInitialization::new(
                t_lidar_imu,
                window_size,
                noise,
            ))),
            Some(mode) => Err(format!("initialization_mode {mode} is not supported")),
        }
    }

    fn insert_imu(&mut self, sample: ImuSample) {
        match self {
            Self::Naive(naive) => naive.insert_imu(&sample),
            Self::Loose(loose) => loose.insert_imu(sample),
            Self::Robust(robust) => robust.insert_imu(sample),
        }
    }

    fn insert_frame(&mut self, frame: &PreprocessedFrame) -> Option<InitialState> {
        match self {
            Self::Naive(naive) => naive.initial_state(),
            Self::Loose(loose) => {
                loose.insert_frame(frame);
                loose.initial_state()
            }
            Self::Robust(robust) => {
                robust.insert_frame(frame);
                robust.initial_state()
            }
        }
    }
}

impl<M: ScanMatching> ImuOdometry<M> {
    /// Reads `config_sensors` and `config_odometry`. Where they do not have a parameter, the default is that
    /// of the C++ code.
    pub fn new(config: &GlobalConfig, scan_matching: M) -> Result<Self, String> {
        let sensors = config.load("config_sensors")?;
        let sensor = |name| sensors.get("sensors", name);
        let bias_noise = sensor("imu_bias_noise");
        let bias_noise = |name, default| sensor(name).or(bias_noise).unwrap_or(default);
        let imu_bias = sensors.get::<[f64; 6]>("sensors", "imu_bias");
        let imu_bias = ImuBias::from_vector(&imu_bias.unwrap_or_default().into());
        let noise = ImuNoise {
            accelerometer: sensor("imu_acc_noise").unwrap_or(0.01),
            gyroscope: sensor("imu_gyro_noise").unwrap_or(0.001),
            integration: sensor("imu_int_noise").unwrap_or(0.001),
        };

        let odometry = config.load("config_odometry")?;
        let number = |name| odometry.get::<f64>(MODULE, name);
        let flag = |name| odometry.get(MODULE, name).unwrap_or(false);
        if flag("use_isam2_dogleg") {
            return Err("use_isam2_dogleg is not supported".into());
        }

        let params = Params {
            t_lidar_imu: sensors
                .get_pose("sensors", "T_lidar_imu")
                .unwrap_or(Pose3::identity()),
            imu_bias,
            bias_noise_accelerometer: bias_noise("imu_bias_noise_acc", 1e-4),
            bias_noise_gyroscope: bias_noise("imu_bias_noise_gyro", 1e-5),
            fix_imu_bias: flag("fix_imu_bias"),
            init_pose_damping_scale: number("init_pose_damping_scale").unwrap_or(1e10),
            smoother_lag: number("smoother_lag").unwrap_or(5.0),
            compute_covs: flag("compute_covs"),
            save_imu_rate_trajectory: flag("save_imu_rate_trajectory"),
        };
        let isam2_params = Isam2Params {
            relinearize_threshold: number("isam2_relinearize_thresh").unwrap_or(0.1),
            relinearize_skip: odometry.get(MODULE, "isam2_relinearize_skip").unwrap_or(1),
        };
        Ok(Self {
            initialization: Some(Initialization::new(
                &odometry,
                params.t_lidar_imu,
                imu_bias,
                noise,
            )?),
            imu: ImuIntegrator::new(noise),
            smoother: FixedLagSmootherWithFallback::new(params.smoother_lag, isam2_params),
            frames: VecDeque::new(),
            scan_matching,
            params,
        })
    }

    pub fn insert_imu(&mut self, sample: ImuSample) {
        if let Some(initialization) = &mut self.initialization {
            initialization.insert_imu(sample);
        }
        self.imu.insert(sample);
    }

    /// Adds a scan. The IMU data has to reach until the end of it.
    ///
    /// Returns `None` during the initialization.
    ///
    /// # Errors
    /// If the smoother can not be solved even after a restart. The odometry can not go on then.
    pub fn insert_frame(
        &mut self,
        raw: Arc<PreprocessedFrame>,
    ) -> Result<Option<OdometryUpdate>, IndeterminantSystem> {
        let new_factors = if let Some(initialization) = &mut self.initialization {
            let Some(state) = initialization.insert_frame(&raw) else {
                return Ok(None);
            };
            self.initialization = None;
            self.insert_first_frame(raw, &state)?
        } else {
            self.insert_next_frame(raw)?
        };

        let marginalized = self.marginalize_frames();
        self.update_frames()?;
        self.scan_matching.finish_frame(&self.frames, new_factors);
        let frame = self.frames[self.frames.len() - 1].clone();
        let measured = self.imu.measurement_at(frame.stamp);
        Ok(Some(OdometryUpdate {
            angular_velocity: measured.map_or(Vector3::zeros(), |sample| {
                sample.angular_velocity - frame.imu_bias.gyroscope
            }),
            frame,
            marginalized,
        }))
    }

    /// Why the smoother was restarted during the last [`Self::insert_frame`], if it was.
    pub fn fallback_cause(&self) -> Option<IndeterminantSystem> {
        self.smoother.fallback_cause()
    }

    pub fn scan_matching(&self) -> &M {
        &self.scan_matching
    }

    /// The frames that are still in the time window, for the mapping when there are no more scans.
    pub fn into_remaining_frames(self) -> Vec<EstimationFrame> {
        self.frames.into()
    }

    fn insert_first_frame(
        &mut self,
        raw: Arc<PreprocessedFrame>,
        state: &InitialState,
    ) -> Result<FactorGraph, IndeterminantSystem> {
        // The motion during this scan is not removed.
        let points = raw.points.clone();
        self.add_frame(0, raw, state, points, Vec::new());

        let mut values = Values::new();
        values.insert(pose_key(0), state.t_world_imu);
        values.insert(velocity_key(0), state.v_world_imu);
        values.insert(bias_key(0), Variable::Bias(state.imu_bias.to_vector()));

        let mut factors = FactorGraph::new();
        // A LiDAR and an IMU can not observe the position and the heading, so the first pose is fixed. A
        // damping factor never pulls the pose back to its initial value, but resists each step.
        let damping = self.params.init_pose_damping_scale;
        factors.add(LinearDamping::isotropic(pose_key(0), 6, damping));
        let noise = NoiseModel::isotropic_precision(3, 1.0);
        factors.add(Prior::new(velocity_key(0), state.v_world_imu, noise));
        factors.add(LinearDamping::isotropic(bias_key(0), 6, 1e6));
        self.match_and_smooth(factors, values)
    }

    fn insert_next_frame(
        &mut self,
        raw: Arc<PreprocessedFrame>,
    ) -> Result<FactorGraph, IndeterminantSystem> {
        let last = &self.frames[self.frames.len() - 1];
        let (last_id, last_stamp, last_bias) = (last.id, last.stamp, last.imu_bias);
        let id = last_id + 1;

        // From the last scan to this one.
        let rotation = so3::orthonormalize(&last.t_world_imu.rotation);
        let last_pose = Pose3::new(rotation, last.t_world_imu.translation);
        let last_state = NavState::new(&last_pose, &last.v_world_imu);
        let Integration {
            preintegrated,
            num_samples,
            cursor,
        } = self.imu.integrate(last_stamp, raw.stamp, &last_bias);
        self.imu.erase(cursor);
        let has_imu_data = num_samples >= 2;

        let mut predicted = preintegrated.predict(&last_state, &last_bias);
        if !has_imu_data && last_id > 1 {
            // Repeat the motion between the last two scans. C++ crashes if a gap in the data was longer than
            // the time window, so that there is only one scan left (odometry_estimation_imu.cpp:271).
            if let Some(before) = self.frames.iter().rev().nth(1) {
                let motion = before.t_world_imu.between(&last.t_world_imu);
                predicted = NavState::new(&last.t_world_imu.compose(&motion), &last.v_world_imu);
            }
        }

        let mut values = Values::new();
        values.insert(pose_key(id), predicted.pose());
        values.insert(velocity_key(id), predicted.velocity);
        values.insert(bias_key(id), Variable::Bias(last_bias.to_vector()));

        let mut factors = FactorGraph::new();
        let sqrt_dt = (raw.stamp - last_stamp).max(0.01).sqrt();
        let (acc, gyro) = (
            self.params.bias_noise_accelerometer * sqrt_dt,
            self.params.bias_noise_gyroscope * sqrt_dt,
        );
        let sigmas = Vector6::new(acc, acc, acc, gyro, gyro, gyro);
        factors.add(Between::new(
            bias_key(last_id),
            bias_key(id),
            Variable::Bias(Vector6::zeros()),
            NoiseModel::diagonal_sigmas(sigmas.as_view()),
        ));
        if self.params.fix_imu_bias {
            factors.add(Prior::new(
                bias_key(id),
                Variable::Bias(self.params.imu_bias.to_vector()),
                NoiseModel::isotropic_precision(6, 1e3),
            ));
        }
        if has_imu_data {
            let keys = [
                pose_key(last_id),
                velocity_key(last_id),
                pose_key(id),
                velocity_key(id),
                bias_key(last_id),
            ];
            factors.add(ImuFactor::new(keys, preintegrated));
        } else {
            factors.add(Between::new(
                velocity_key(last_id),
                velocity_key(id),
                Vector3::zeros(),
                NoiseModel::isotropic_sigma(3, 1.0),
            ));
        }

        // From the beginning to the end of this scan.
        let motion = self
            .imu
            .predict_poses(raw.stamp, raw.scan_end_time, &predicted, &last_bias);
        let points = deskew_with_imu_poses(
            &self.params.t_lidar_imu.inverse(),
            &motion.times,
            &motion.poses,
            raw.stamp,
            &raw.times,
            &raw.points,
        );

        let imu_rate_trajectory = if self.params.save_imu_rate_trajectory {
            motion.times.into_iter().zip(motion.poses).collect()
        } else {
            Vec::new()
        };
        let state = InitialState {
            stamp: raw.stamp,
            t_world_imu: predicted.pose(),
            v_world_imu: predicted.velocity,
            imu_bias: last_bias,
        };
        self.add_frame(id, raw, &state, points, imu_rate_trajectory);
        let new_factors = self.match_and_smooth(factors, values)?;
        // Solves once more, with new linearization points for the variables that moved a lot.
        self.smoother
            .update(FactorGraph::new(), Values::new(), &Timestamps::new())?;
        Ok(new_factors)
    }

    /// `points` are in the LiDAR frame.
    fn add_frame(
        &mut self,
        id: usize,
        raw: Arc<PreprocessedFrame>,
        state: &InitialState,
        mut points: Vec<Vector3<f64>>,
        imu_rate_trajectory: Vec<(f64, Pose3)>,
    ) {
        let t_imu_lidar = self.params.t_lidar_imu.inverse();
        for point in &mut points {
            *point = t_imu_lidar.transform_from(point);
        }
        let (normals, covs) = estimate_covariances(&points, &raw.neighbors);
        self.frames.push_back(EstimationFrame {
            id,
            stamp: raw.stamp,
            t_lidar_imu: self.params.t_lidar_imu,
            t_world_imu: state.t_world_imu,
            v_world_imu: state.v_world_imu,
            imu_bias: state.imu_bias,
            covariances: None,
            raw,
            imu_rate_trajectory,
            points: Arc::new(points),
            normals: Arc::new(normals),
            covs: Arc::new(covs),
        });
    }

    /// Adds the factors of the scan matching, and gives everything to the smoother. Returns a copy of all
    /// new factors.
    fn match_and_smooth(
        &mut self,
        mut factors: FactorGraph,
        mut values: Values,
    ) -> Result<FactorGraph, IndeterminantSystem> {
        let matching = self
            .scan_matching
            .create_factors(&mut self.frames, &mut values);
        for factor in matching.into_factors() {
            factors.add_boxed(factor);
        }
        let stamp = self.frames[self.frames.len() - 1].stamp;
        let timestamps = values.iter().map(|(key, _)| (key, stamp)).collect();
        self.smoother.update(factors.clone(), values, &timestamps)?;
        Ok(factors)
    }

    /// Takes the frames that left the time window, with their last estimates.
    ///
    /// They leave 0.1 s earlier than the variables leave the smoother, which has to know all the others.
    fn marginalize_frames(&mut self) -> Vec<EstimationFrame> {
        let newest = self.frames[self.frames.len() - 1].stamp;
        let is_old =
            |frame: &EstimationFrame| newest - frame.stamp >= self.params.smoother_lag - 0.1;
        let num_old = self.frames.iter().take(self.frames.len() - 1);
        let num_old = num_old.take_while(|frame| is_old(frame)).count();
        self.frames.drain(..num_old).collect()
    }

    /// Copies the new estimates from the smoother.
    fn update_frames(&mut self) -> Result<(), IndeterminantSystem> {
        for frame in &mut self.frames {
            let mut estimate = |key| self.smoother.calculate_estimate_of(key);
            if let Variable::Pose3(pose) = estimate(pose_key(frame.id))? {
                frame.t_world_imu = pose;
            }
            if let Variable::Vector3(velocity) = estimate(velocity_key(frame.id))? {
                frame.v_world_imu = velocity;
            }
            if let Variable::Bias(bias) = estimate(bias_key(frame.id))? {
                frame.imu_bias = ImuBias::from_vector(&bias);
            }
        }
        if self.params.compute_covs
            && let Some(newest) = self.frames.back_mut()
        {
            let covariance = |key| self.smoother.marginal_covariance(key);
            newest.covariances = Some(Covariances {
                pose: covariance(pose_key(newest.id))
                    .fixed_view::<6, 6>(0, 0)
                    .into(),
                velocity: covariance(velocity_key(newest.id))
                    .fixed_view::<3, 3>(0, 0)
                    .into(),
                bias: covariance(bias_key(newest.id))
                    .fixed_view::<6, 6>(0, 0)
                    .into(),
            });
        }
        Ok(())
    }
}
