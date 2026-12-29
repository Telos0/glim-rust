// Derived from glim (global_mapping.cpp), MIT License.
// Copyright (c) 2024 koide3

use std::collections::BTreeSet;
use std::mem;
use std::sync::Arc;

use glim_config::Config;
use glim_graph::{
    FactorGraph, GaussianFactor, IndeterminantSystem, Key, LevenbergMarquardt, Values, Variable,
};
use glim_imu::{ImuIntegrator, ImuNoise, ImuSample};
use glim_lie::Pose3;
use glim_odometry::GicpFactor;
use glim_points::{KdTree, Rng, random_sampling};
use glim_smoother::{Isam2, Isam2Params, Isam2UpdateParams, symbol, symbol_letter};
use nalgebra::{Matrix6, Vector3, Vector6};

use crate::map_factor::{End, end_keys, pose_key};
use crate::{CloudMatching, CompactCloud, Information, MapFactor, PointCloud, SubMap};

/// How strongly what is known from the odometry holds: relative poses, velocities and biases.
const ODOMETRY_PRECISION: f64 = 1e6;
/// Connect a submap with the last one directly if they overlap less than this.
const MIN_OVERLAP_WITH_LAST: f64 = 0.25;
/// Holds a pose after the optimizer failed.
const RECOVERY_DAMPING: f64 = 1e3;
/// Give up after this many. The same submap can need several, if the numbers in the matrix are large.
const MAX_RECOVERY_ATTEMPTS: usize = 100;
/// Out of this many points, the median distance is computed.
const MEDIAN_NUM_POINTS: usize = 256;

/// Parameters of [`GlobalMapping`]. GLIM: `GlobalMappingParams`.
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalMappingParams {
    /// If false, the graph only consists of the poses of the submaps.
    pub enable_imu: bool,
    /// If false, the submaps stay where the odometry puts them.
    pub enable_optimization: bool,
    /// Adds a relative pose between consecutive submaps, in addition to the matching cost
    /// (`create_between_factors`).
    pub between_factors: Option<BetweenRegistration>,
    /// Size of the smallest voxels for submaps of a small place, in metres,
    pub submap_voxel_resolution: f64,
    /// and of a wide one.
    pub submap_voxel_resolution_max: f64,
    /// Small means that the median distance of the points is below this,
    pub submap_voxel_resolution_dmin: f64,
    /// and wide that it is above this. In between, the size is interpolated.
    pub submap_voxel_resolution_dmax: f64,
    /// Number of voxelmaps of each submap.
    pub submap_voxelmap_levels: usize,
    /// The voxels of each are larger than those of the last by this factor.
    pub submap_voxelmap_scaling_factor: f64,
    /// Fraction of the points that are used.
    pub randomsampling_rate: f64,
    /// Two submaps are compared if they are not farther apart than this, in metres,
    pub max_implicit_loop_distance: f64,
    /// and if at least this fraction of the points overlaps.
    pub min_implicit_loop_overlap: f64,
    pub isam2: Isam2Params,
    /// Holds the first submap in place.
    pub init_pose_damping_scale: f64,
    pub imu_noise: ImuNoise,
}

/// Where the relative pose of consecutive submaps comes from (`between_registration_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BetweenRegistration {
    /// From the odometry. C++: `NONE`.
    Odometry,
    Gicp,
}

impl GlobalMappingParams {
    /// Reads `config_global_mapping_{cpu,gpu}.json` and `config_sensors.json`. The values for missing
    /// parameters are those of the C++ code, which differ from the files.
    ///
    /// `registration_error_factor_type` is up to the caller, who chooses a [`CloudMatching`].
    ///
    /// # Panics
    /// If Dogleg is switched on, which is not ported.
    pub fn from_config(config: &Config, sensors: &Config) -> Self {
        const MODULE: &str = "global_mapping";
        let flag = |name, default| config.get(MODULE, name).unwrap_or(default);
        let float = |name, default| config.get(MODULE, name).unwrap_or(default);
        let count = |name, default: usize| config.get(MODULE, name).unwrap_or(default);
        let noise = |name, default| sensors.get("sensors", name).unwrap_or(default);

        assert!(!flag("use_isam2_dogleg", false), "Dogleg is not ported");
        let registration: Option<String> = config.get(MODULE, "between_registration_type");
        let registration = match registration.as_deref() {
            Some("NONE") => BetweenRegistration::Odometry,
            _ => BetweenRegistration::Gicp,
        };
        let resolution = float("submap_voxel_resolution", 1.0);
        Self {
            enable_imu: flag("enable_imu", true),
            enable_optimization: flag("enable_optimization", true),
            between_factors: flag("create_between_factors", false).then_some(registration),
            submap_voxel_resolution: resolution,
            submap_voxel_resolution_max: float("submap_voxel_resolution_max", resolution),
            submap_voxel_resolution_dmin: float("submap_voxel_resolution_dmin", 5.0),
            submap_voxel_resolution_dmax: float("submap_voxel_resolution_dmax", 20.0),
            submap_voxelmap_levels: count("submap_voxelmap_levels", 2),
            submap_voxelmap_scaling_factor: float("submap_voxelmap_scaling_factor", 2.0),
            randomsampling_rate: float("randomsampling_rate", 1.0),
            max_implicit_loop_distance: float("max_implicit_loop_distance", 100.0),
            min_implicit_loop_overlap: float("min_implicit_loop_overlap", 0.1),
            isam2: Isam2Params {
                relinearize_threshold: float("isam2_relinearize_thresh", 0.1),
                relinearize_skip: count("isam2_relinearize_skip", 1),
            },
            init_pose_damping_scale: float("init_pose_damping_scale", 1e10),
            imu_noise: ImuNoise {
                accelerometer: noise("imu_acc_noise", 0.01),
                gyroscope: noise("imu_gyro_noise", 0.001),
                integration: noise("imu_int_noise", 0.001),
            },
        }
    }
}

/// Global mapping by minimizing the matching cost. GLIM: `GlobalMapping`, the default.
///
/// Every submap is compared with all others that it overlaps with, and each such pair adds the VGICP cost of
/// its points to the graph. So there is no loop detection: a loop is a pair of submaps that overlap although
/// others lie between them. The correspondences are searched again whenever the optimizer linearizes a
/// factor, so a wrong estimate does not become a wrong measurement, as in a pose graph.
///
/// ```text
///           ┌───── matching ─────┐          every pair that overlaps
///           │                    │
/// ── e1 ── x0 ── e2        e3 ── x1 ── e4 ──     x: submap, e: its ends, with velocity v and bias b
///                 └── IMU ──┘                    (e2 is the right end of one, e3 the left end of the next)
/// ```
///
/// The IMU samples between two submaps connect the last frame of one with the first frame of the next. They
/// need the velocity there, which is known from the odometry relative to the submap. Since gravity is part of
/// that measurement, this keeps the map from tilting.
///
/// The number of pairs, and with it the time for an update, grows with the square of the number of submaps if
/// the sensor stays in one place.
///
/// If the linear system can not be solved, see [`Self::insert_submap`].
pub struct GlobalMapping<M: CloudMatching> {
    params: GlobalMappingParams,
    matching: M,
    imu: ImuIntegrator,
    submaps: Vec<SubMap<CompactCloud>>,
    /// The points of the last one with full precision
    newest_cloud: PointCloud,
    /// `None` for a submap without points.
    matching_data: Vec<Option<MatchingData<M>>>,
    subsampling_rng: Rng,
    factors: Vec<MapFactor>,
    optimizer: Optimizer,
}

/// What is needed to compare a submap with others.
struct MatchingData<M: CloudMatching> {
    /// For the submap as the target, from the finest to the coarsest.
    voxelmaps: Vec<Arc<M::VoxelMap>>,
    /// The points for the submap as the source.
    source: Arc<M::Cloud>,
}

enum Optimizer {
    Isam2(Box<Isam2>),
    /// Without optimization the variables keep their initial values. C++: `ISAM2ExtDummy`.
    Disabled(Values),
}

impl Optimizer {
    fn new(params: &GlobalMappingParams) -> Self {
        match params.enable_optimization {
            true => Self::Isam2(Box::new(Isam2::new(params.isam2))),
            false => Self::Disabled(Values::new()),
        }
    }
}

impl<M: CloudMatching> GlobalMapping<M> {
    pub fn new(params: GlobalMappingParams, matching: M) -> Self {
        assert!(params.submap_voxelmap_levels > 0, "no voxelmaps");
        Self {
            matching,
            imu: ImuIntegrator::new(params.imu_noise),
            submaps: Vec::new(),
            newest_cloud: PointCloud::default(),
            matching_data: Vec::new(),
            subsampling_rng: Rng::default(),
            factors: Vec::new(),
            optimizer: Optimizer::new(&params),
            params,
        }
    }

    /// The submaps with their current poses.
    pub fn submaps(&self) -> &[SubMap<CompactCloud>] {
        &self.submaps
    }

    /// Everything that was added to the graph, in this order.
    pub fn factors(&self) -> &[MapFactor] {
        &self.factors
    }

    /// The points around which the factors are linearized at the moment.
    pub fn linearization_point(&self) -> &Values {
        match &self.optimizer {
            Optimizer::Isam2(isam2) => isam2.linearization_point(),
            Optimizer::Disabled(values) => values,
        }
    }

    /// The current estimate of all variables.
    pub fn calculate_estimate(&mut self) -> Result<Values, IndeterminantSystem> {
        match &mut self.optimizer {
            Optimizer::Isam2(isam2) => isam2.calculate_estimate(),
            Optimizer::Disabled(values) => Ok(values.clone()),
        }
    }

    pub fn insert_imu(&mut self, sample: ImuSample) {
        if self.params.enable_imu {
            self.imu.insert(sample);
        }
    }

    /// Adds a submap and updates the poses of all of them. The IMU data has to reach until its first frame.
    ///
    /// # Recovery
    /// If a submap is not sufficiently constrained, the linear system can not be solved. Then its pose gets
    /// a damping factor, which stays, and the optimizer starts again from the current linearization points
    /// with all factors. This is repeated until the system can be solved.
    ///
    /// # Errors
    /// If that did not help. C++ would try forever. The mapping can not go on then.
    pub fn insert_submap(&mut self, mut submap: SubMap) -> Result<(), IndeterminantSystem> {
        let current = self.submaps.len();
        if let Some(last) = self.submaps.last() {
            // The odometry connects the submaps at their ends, because the submapping may have changed the
            // poses within them.
            let last_end = &last.odom_frames[last.odom_frames.len() - 1];
            let t_end0_end1 = last_end
                .t_world_imu
                .between(&submap.odom_frames[0].t_world_imu);
            let t_origin0_origin1 = last
                .t_origin_endpoint_r
                .compose(&t_end0_end1)
                .compose(&submap.t_origin_endpoint_l.inverse());
            submap.t_world_origin = last.t_world_origin.compose(&t_origin0_origin1);
        }
        let mut values = Values::new();
        values.insert(pose_key(current), submap.t_world_origin);

        let cloud = self.add_matching_data(&submap.cloud);
        let last_cloud = mem::replace(&mut self.newest_cloud, submap.cloud.clone());
        self.submaps.push(submap.compact());

        let mut factors = Vec::new();
        if current == 0 {
            factors.push(MapFactor::Damping {
                key: pose_key(0),
                precision: self.params.init_pose_damping_scale,
            });
        } else {
            factors.extend(self.create_between_factor(&last_cloud));
            self.create_matching_factors(cloud.as_deref(), &mut factors);
        }
        if self.params.enable_imu {
            self.create_imu_factors(&mut factors, &mut values);
        }
        self.update(factors, values)
    }

    /// Compares all pairs of submaps again, and adds those that overlap by now. This helps after the poses
    /// have changed a lot. GLIM calls it from the user interface.
    pub fn find_overlapping_submaps(
        &mut self,
        min_overlap: f64,
    ) -> Result<(), IndeterminantSystem> {
        // As in C++, a relative pose between two submaps also counts as a connection.
        let connections = self.factors.iter().map(MapFactor::keys);
        let connected: BTreeSet<Vec<Key>> = connections.collect();
        let mut factors = Vec::new();
        for target in 0..self.submaps.len() {
            for source in target + 1..self.submaps.len() {
                let data = self.matching_data[source].as_ref();
                let cloud = data.map(|data| &*data.source);
                if !connected.contains(&vec![pose_key(target), pose_key(source)])
                    && self
                        .overlap(target, source, cloud)
                        .is_some_and(|overlap| overlap >= min_overlap)
                {
                    factors.push(MapFactor::Matching { target, source });
                }
            }
        }
        self.update(factors, Values::new())
    }

    /// Does one more step of the optimizer. To be called at the end of the sequence.
    ///
    /// GLIM also calls this when there was no new submap for a while.
    pub fn optimize(&mut self) -> Result<(), IndeterminantSystem> {
        self.update(Vec::new(), Values::new())
    }

    /// All points in the world frame.
    pub fn export_points(&self) -> Vec<Vector3<f64>> {
        let submaps = self.submaps.iter();
        let points = submaps.flat_map(|submap| {
            let points = submap.cloud.points.iter();
            points.map(|p| submap.t_world_origin.transform_from(&p.cast()))
        });
        points.collect()
    }

    /// Makes the voxelmaps of a new submap. Returns all of its points for [`Self::overlap`].
    fn add_matching_data(&mut self, cloud: &PointCloud) -> Option<Arc<M::Cloud>> {
        let (data, all) = self.create_matching_data(cloud).unzip();
        self.matching_data.push(data);
        all
    }

    /// `None` if there are no points.
    fn create_matching_data(
        &mut self,
        cloud: &PointCloud,
    ) -> Option<(MatchingData<M>, Arc<M::Cloud>)> {
        let params = &self.params;
        if cloud.points.is_empty() {
            return None;
        }
        let all = Arc::new(self.matching.cloud(cloud));
        let source = if params.randomsampling_rate > 0.99 {
            all.clone()
        } else {
            let rate = params.randomsampling_rate;
            let sample = random_sampling(cloud.points.len(), rate, &mut self.subsampling_rng);
            if sample.is_empty() {
                return None;
            }
            Arc::new(self.matching.cloud(&cloud.select(&sample)))
        };

        // Outdoors the points are farther apart, which needs larger voxels.
        let (min, max) = (
            params.submap_voxel_resolution_dmin,
            params.submap_voxel_resolution_dmax,
        );
        let wideness = ((median_distance(&cloud.points) - min) / (max - min)).clamp(0.0, 1.0);
        let finest = params.submap_voxel_resolution;
        let finest = finest + wideness * (params.submap_voxel_resolution_max - finest);

        let voxelized = if M::VOXELIZE_ALL_POINTS {
            &all
        } else {
            &source
        };
        let voxelmaps = (0..params.submap_voxelmap_levels).map(|level| {
            let resolution = finest * params.submap_voxelmap_scaling_factor.powi(level as i32);
            Arc::new(self.matching.voxelmap(voxelized, resolution))
        });
        let voxelmaps = voxelmaps.collect();
        Some((MatchingData { voxelmaps, source }, all))
    }

    /// The overlap of two submaps, with the coarsest voxels. `cloud` are the points of `source`. `None` if
    /// they are too far apart, or one of them has no points.
    fn overlap(&self, target: usize, source: usize, cloud: Option<&M::Cloud>) -> Option<f64> {
        let [t_world_target, t_world_source] =
            [target, source].map(|i| &self.submaps[i].t_world_origin);
        let distance = (t_world_target.translation - t_world_source.translation).norm();
        if distance > self.params.max_implicit_loop_distance {
            return None;
        }
        let voxelmaps = &self.matching_data[target].as_ref()?.voxelmaps;
        let coarsest = &voxelmaps[voxelmaps.len() - 1];
        let t_target_source = t_world_target.between(t_world_source);
        Some(self.matching.overlap(coarsest, cloud?, &t_target_source))
    }

    /// The relative pose of the last two submaps, if the parameters ask for it.
    fn create_between_factor(&self, last_cloud: &PointCloud) -> Option<MapFactor> {
        let registration = self.params.between_factors?;
        let current = self.submaps.len() - 1;
        let (last, new) = (&self.submaps[current - 1], &self.submaps[current]);
        let t_last_new = last.t_world_origin.between(&new.t_world_origin);
        let (measured, information) = match registration {
            BetweenRegistration::Odometry => {
                (t_last_new, Information::Isotropic(ODOMETRY_PRECISION))
            }
            BetweenRegistration::Gicp => {
                let (pose, hessian) = register(last_cloud, &self.newest_cloud, t_last_new);
                let information = hessian + Matrix6::identity() * ODOMETRY_PRECISION;
                (pose, Information::Full(Box::new(information)))
            }
        };
        Some(MapFactor::Between {
            keys: [pose_key(current - 1), pose_key(current)],
            measured: measured.into(),
            information,
        })
    }

    /// Compares the newest submap with all others. GLIM: `create_matching_cost_factors`.
    fn create_matching_factors(&self, cloud: Option<&M::Cloud>, factors: &mut Vec<MapFactor>) {
        let source = self.submaps.len() - 1;
        let min_overlap = self.params.min_implicit_loop_overlap;
        let mut overlap = None;
        for target in 0..source {
            overlap = self.overlap(target, source, cloud);
            if overlap.is_some_and(|overlap| overlap >= min_overlap) {
                factors.push(MapFactor::Matching { target, source });
            }
        }

        // The loop ends with the submap before this one. If the two hardly overlap, the new one could be
        // left without any connection.
        if overlap.unwrap_or(0.0) < min_overlap.max(MIN_OVERLAP_WITH_LAST) {
            let last = &self.submaps[source - 1].t_world_origin;
            let measured = last.between(&self.submaps[source].t_world_origin);
            factors.push(MapFactor::Between {
                keys: [pose_key(source - 1), pose_key(source)],
                measured: measured.into(),
                information: Information::Isotropic(ODOMETRY_PRECISION),
            });
        }
    }

    /// Adds the ends of the newest submap, and the IMU data since the last one.
    fn create_imu_factors(&mut self, factors: &mut Vec<MapFactor>, values: &mut Values) {
        let current = self.submaps.len() - 1;
        let submap = &self.submaps[current];
        let [first, last] = [0, submap.frames.len() - 1].map(|i| &submap.frames[i]);
        let precision = ODOMETRY_PRECISION;
        let information = Information::Isotropic(precision);

        for (end, frame, t_origin_end) in [
            (End::Left, first, &submap.t_origin_endpoint_l),
            (End::Right, last, &submap.t_origin_endpoint_r),
        ] {
            // Nothing comes before the first submap.
            if current == 0 && matches!(end, End::Left) {
                continue;
            }
            let [pose, velocity, bias] = end_keys(current, end);
            let bias_value = Variable::Bias(frame.imu_bias.to_vector());
            // The velocity is that of the odometry. So this should use the pose of the origin according to the
            // odometry as well, but C++ uses the optimized one (global_mapping.cpp:178). After a correction,
            // the velocity points in a wrong direction.
            let local = submap.t_world_origin.rotation.transpose() * frame.v_world_imu;

            values.insert(pose, submap.t_world_origin.compose(t_origin_end));
            values.insert(velocity, submap.t_world_origin.rotation * local);
            values.insert(bias, bias_value);
            factors.push(MapFactor::Between {
                keys: [pose_key(current), pose],
                measured: (*t_origin_end).into(),
                information: information.clone(),
            });
            factors.push(MapFactor::RotateVector {
                pose: pose_key(current),
                vector: velocity,
                local,
                precision,
            });
            factors.push(MapFactor::Prior {
                key: bias,
                value: bias_value,
                precision,
            });
            if matches!(end, End::Left) {
                let [_, _, right_bias] = end_keys(current, End::Right);
                factors.push(MapFactor::Between {
                    keys: [bias, right_bias],
                    measured: Variable::Bias(Vector6::zeros()),
                    information: information.clone(),
                });
            }
        }

        if current > 0 {
            let factor = self.connect_with_last(current);
            factors.push(factor);
        }
    }

    /// The motion between the last frame of the submap before and the first one of this.
    fn connect_with_last(&mut self, current: usize) -> MapFactor {
        let (last, submap) = (&self.submaps[current - 1], &self.submaps[current]);
        let start = last.frames[last.frames.len() - 1].stamp;
        let steps = self.imu.find(start, submap.frames[0].stamp);
        self.imu.erase(steps.cursor);
        if steps.num_samples >= 2 {
            MapFactor::Imu {
                submap: current,
                noise: self.params.imu_noise,
                bias: submap.frames[0].imu_bias,
                steps: steps.steps,
            }
        } else {
            let [_, last_velocity, _] = end_keys(current - 1, End::Right);
            let [_, velocity, _] = end_keys(current, End::Left);
            MapFactor::Between {
                keys: [last_velocity, velocity],
                measured: Vector3::zeros().into(),
                information: Information::Isotropic(1.0),
            }
        }
    }

    fn build_graph(&self, factors: &[MapFactor]) -> FactorGraph {
        let mut graph = FactorGraph::new();
        for factor in factors {
            if let MapFactor::Matching { target, source } = *factor {
                let keys = [pose_key(target), pose_key(source)];
                let data = [target, source].map(|i| self.matching_data[i].as_ref());
                let [Some(target), Some(source)] = data else {
                    unreachable!("submaps without points do not overlap")
                };
                for voxelmap in &target.voxelmaps {
                    let factor = self.matching.factor(keys, voxelmap, &source.source);
                    graph.add_boxed(factor);
                }
            }
            if let Some(factor) = factor.build() {
                graph.add_boxed(factor);
            }
        }
        graph
    }

    /// GLIM: `update_isam2` and `update_submaps`.
    fn update(
        &mut self,
        factors: Vec<MapFactor>,
        values: Values,
    ) -> Result<(), IndeterminantSystem> {
        let graph = self.build_graph(&factors);
        self.factors.extend(factors);
        match &mut self.optimizer {
            Optimizer::Isam2(isam2) => {
                if let Err(cause) = isam2.update(graph, values, &Isam2UpdateParams::default()) {
                    self.recover(cause)?;
                }
            }
            Optimizer::Disabled(all_values) => {
                for (key, &value) in values.iter() {
                    all_values.insert(key, value);
                }
            }
        }
        self.update_submaps()
    }

    /// Damps the variable that caused the failure, and starts again.
    fn recover(&mut self, mut cause: IndeterminantSystem) -> Result<(), IndeterminantSystem> {
        for _ in 0..MAX_RECOVERY_ATTEMPTS {
            let key = match symbol_letter(cause.key) {
                'x' => cause.key,
                // The submap that this end belongs to
                letter => pose_key(((cause.key - symbol(letter, 0)) / 2) as usize),
            };
            self.factors.push(MapFactor::Damping {
                key,
                precision: RECOVERY_DAMPING,
            });
            match self.restart(self.linearization_point().clone()) {
                Ok(()) => return Ok(()),
                Err(next) => cause = next,
            }
        }
        Err(cause)
    }

    /// Replaces the optimizer by a new one with all factors, which starts from `values`.
    fn restart(&mut self, values: Values) -> Result<(), IndeterminantSystem> {
        self.optimizer = Optimizer::new(&self.params);
        let graph = self.build_graph(&self.factors);
        match &mut self.optimizer {
            Optimizer::Isam2(isam2) => {
                isam2.update(graph, values, &Isam2UpdateParams::default())?;
            }
            Optimizer::Disabled(all_values) => *all_values = values,
        }
        Ok(())
    }

    fn update_submaps(&mut self) -> Result<(), IndeterminantSystem> {
        let estimate = self.calculate_estimate()?;
        for (i, submap) in self.submaps.iter_mut().enumerate() {
            submap.t_world_origin = *estimate.pose3(pose_key(i));
        }
        Ok(())
    }

    /// Continues with a map that was saved before, see [`Self::load`].
    pub(crate) fn from_saved(
        params: GlobalMappingParams,
        matching: M,
        submaps: Vec<SubMap<CompactCloud>>,
        factors: Vec<MapFactor>,
        values: Values,
    ) -> Result<Self, IndeterminantSystem> {
        let mut mapping = Self::new(params, matching);
        for submap in &submaps {
            // In the same order as before, so the random points are the same.
            let cloud = submap.cloud.to_f64();
            mapping.add_matching_data(&cloud);
            mapping.newest_cloud = cloud;
        }
        mapping.submaps = submaps;
        mapping.factors = factors;
        mapping.restart(values)?;
        mapping.update_submaps()?;
        Ok(mapping)
    }
}

/// Aligns two submaps with GICP. Returns `T_target_source` and the Hessian matrix of the cost.
///
/// C++ has the pose of the target as a second variable, which a prior keeps at the identity.
fn register(target: &PointCloud, source: &PointCloud, init: Pose3) -> (Pose3, Matrix6<f64>) {
    const POSE: Key = 0;
    const MAX_CORRESPONDENCE_DISTANCE: f64 = 0.5;
    let mut graph = FactorGraph::new();
    graph.add(GicpFactor::with_cloud(
        POSE,
        Arc::new(KdTree::new(&target.points)),
        target.covs.clone(),
        source.points.clone(),
        source.covs.clone(),
        MAX_CORRESPONDENCE_DISTANCE,
    ));
    let mut values = Values::new();
    values.insert(POSE, init);
    let mut optimizer = LevenbergMarquardt {
        max_iterations: 10,
        initial_lambda: 1e-12,
        ..Default::default()
    };
    let values = optimizer.optimize(&mut graph, values);

    let linear = graph.linearize(&values).factors;
    let GaussianFactor::Hessian(linear) = &linear[0] else {
        unreachable!("GICP has a Hessian factor")
    };
    let hessian = linear.hessian().fixed_view::<6, 6>(0, 0).into();
    (*values.pose3(POSE), hessian)
}

/// The median distance from the origin of every n-th point. gtsam_points: `median_distance`.
fn median_distance(points: &[Vector3<f64>]) -> f64 {
    let step = (points.len() / MEDIAN_NUM_POINTS).max(1);
    let mut distances: Vec<f64> = points.iter().step_by(step).map(|p| p.norm()).collect();
    if distances.is_empty() {
        return 0.0;
    }
    let middle = distances.len() / 2;
    *distances.select_nth_unstable_by(middle, f64::total_cmp).1
}
