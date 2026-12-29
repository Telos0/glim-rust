// Derived from glim (global_mapping_pose_graph.cpp), MIT License.
// Copyright (c) 2024 koide3

use std::any::Any;
use std::mem;
use std::sync::Arc;

use glim_config::Config;
use glim_graph::factors::{Between, LinearDamping};
use glim_graph::{FactorGraph, Key, LevenbergMarquardt, NoiseModel, Values};
use glim_lie::Pose3;
use glim_odometry::GicpFactor;
use glim_points::{GaussianVoxelMap, KdTree, Rng, random_sampling, shuffle};
use glim_smoother::{Isam2, Isam2Params, Isam2UpdateParams, symbol};
use nalgebra::Matrix3;

use crate::{CompactCloud, PointCloud, SubMap};

/// Parameters of [`PoseGraphMapping`]. GLIM: `GlobalMappingPoseGraphParams`.
#[derive(Debug, Clone, PartialEq)]
pub struct PoseGraphMappingParams {
    /// If false, the submaps stay where the odometry puts them.
    pub enable_optimization: bool,
    /// `registration_type`
    pub registration: Registration,
    /// Two submaps are a loop candidate if the sensor moved at least this far from one to the other
    pub min_travel_dist: f64,
    /// and their origins are not farther apart than this, in metres.
    pub max_neighbor_dist: f64,
    /// A candidate is accepted if this fraction of its points has a counterpart (`min_inliear_fraction`).
    pub min_inlier_fraction: f64,
    /// Number of random points of a submap that take part in a registration as the source.
    pub subsample_target: Option<usize>,
    /// The same as a fraction of all points, if there is no `subsample_target`.
    pub subsample_rate: f64,
    pub odom_factor_stddev: f64,
    pub loop_factor_stddev: f64,
    /// Width of the Huber kernel in standard deviations.
    pub loop_factor_robust_width: f64,
    /// If more candidates than this are waiting, random ones are dropped.
    pub loop_candidate_buffer_size: usize,
    /// How many candidates are evaluated after a submap with new candidates
    /// (`loop_candidate_eval_per_thread * num_threads`).
    pub loop_candidates_per_round: usize,
    /// Evaluate the candidates that are still waiting at the end of the sequence
    /// (`loop_candidate_eval_at_end`). GLIM does not have this, there they are lost.
    pub evaluate_waiting_at_end: bool,
    pub isam2: Isam2Params,
    /// Holds the first submap in place.
    pub init_pose_damping_scale: f64,
}

/// How to align two submaps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Registration {
    Gicp { max_correspondence_distance: f64 },
    Vgicp { voxel_resolution: f64 },
}

impl PoseGraphMappingParams {
    /// Reads `config_global_mapping_pose_graph.json`. The values for missing parameters are those of the C++
    /// code, which differ from the file.
    ///
    /// # Panics
    /// If the registration type is unknown, where C++ runs on without loops, or if Dogleg is switched on,
    /// which is not ported.
    pub fn from_config(config: &Config) -> Self {
        const MODULE: &str = "global_mapping";
        let flag = |name, default| config.get(MODULE, name).unwrap_or(default);
        let float = |name, default| config.get(MODULE, name).unwrap_or(default);
        let int = |name, default: i64| config.get(MODULE, name).unwrap_or(default);
        let count = |name, default: usize| config.get(MODULE, name).unwrap_or(default);

        assert!(!flag("use_isam2_dogleg", false), "Dogleg is not ported");
        let registration: Option<String> = config.get(MODULE, "registration_type");
        let registration = match registration.as_deref() {
            Some("GICP") | None => Registration::Gicp {
                max_correspondence_distance: float("gicp_max_correspondence_dist", 2.0),
            },
            Some("VGICP") => Registration::Vgicp {
                voxel_resolution: float("vgicp_voxel_resolution", 2.0),
            },
            Some(other) => panic!("unknown registration type {other}"),
        };
        let subsample_target = usize::try_from(int("subsample_target", 10000)).ok();
        Self {
            enable_optimization: flag("enable_optimization", true),
            registration,
            min_travel_dist: float("min_travel_dist", 100.0),
            max_neighbor_dist: float("max_neighbor_dist", 10.0),
            min_inlier_fraction: float("min_inliear_fraction", 0.5),
            subsample_target: subsample_target.filter(|&n| n > 0),
            subsample_rate: float("subsample_rate", 0.1),
            odom_factor_stddev: float("odom_factor_stddev", 1e-3),
            loop_factor_stddev: float("loop_factor_stddev", 0.1),
            loop_factor_robust_width: float("loop_factor_robust_width", 1.0),
            loop_candidate_buffer_size: count("loop_candidate_buffer_size", 100),
            loop_candidates_per_round: count("loop_candidate_eval_per_thread", 2)
                * count("num_threads", 2),
            evaluate_waiting_at_end: flag("loop_candidate_eval_at_end", true),
            isam2: Isam2Params {
                relinearize_threshold: float("isam2_relinearize_thresh", 0.1),
                relinearize_skip: count("isam2_relinearize_skip", 1),
            },
            init_pose_damping_scale: float("init_pose_damping_scale", 1e10),
        }
    }
}

/// Two submaps, given by their numbers, that may show the same place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopCandidate {
    /// The older one.
    pub target: usize,
    pub source: usize,
    /// According to the poses when the candidate was found.
    pub init_t_target_source: Pose3,
}

/// The result of aligning the submaps of a candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopEvaluation {
    pub candidate: LoopCandidate,
    pub t_target_source: Pose3,
    pub inlier_fraction: f64,
    /// Whether the pose graph gets a factor for it.
    pub accepted: bool,
}

/// What the registration needs of a submap. GLIM: `SubMapTarget`.
struct RegistrationData {
    /// The points as a source.
    subsampled: PointCloud,
    /// All points as a target.
    target: Target,
    /// Length of the trajectory up to this submap, from origin to origin.
    travel_dist: f64,
}

enum Target {
    Cloud {
        tree: Arc<KdTree>,
        covs: Arc<Vec<Matrix3<f64>>>,
        max_correspondence_distance: f64,
    },
    Voxels(Arc<GaussianVoxelMap>),
}

/// Global mapping with a pose graph. GLIM: `GlobalMappingPoseGraph`.
///
/// The graph has one pose per submap, and two kinds of factors that measure a relative pose:
/// - from the odometry, between consecutive submaps (1 mm and 1 mrad),
/// - from loop closures (0.1 m and 0.1 rad), with a Huber kernel, because the registration can go wrong.
///
/// A loop is found in two steps. A *candidate* is a pair of submaps that are close to each other although the
/// sensor travelled a long way in between. It is accepted if the registration of the two point clouds, which
/// starts from the current estimate, brings enough of the points together.
///
/// # When loops are evaluated
///
/// In C++ a background thread evaluates the candidates. Here [`Self::insert_submap`] does it at its end, so
/// the results do not depend on timing. This is the same as in C++ if the thread is done before the next
/// submap comes:
/// - The loops of submap `n` enter the graph together with submap `n + 1`, or with [`Self::optimize`].
/// - The thread wakes up when there are new candidates, and then evaluates `loop_candidates_per_round` of
///   those that are waiting, oldest first. The others wait until a later submap has candidates again.
///
/// If none does, C++ never evaluates them. Here [`Self::finish`] does.
pub struct PoseGraphMapping {
    params: PoseGraphMappingParams,
    submaps: Vec<SubMap<CompactCloud>>,
    registration_data: Vec<RegistrationData>,
    subsampling_rng: Rng,
    /// Found but not evaluated yet.
    waiting_candidates: Vec<LoopCandidate>,
    candidates_rng: Rng,
    /// The factors of accepted loops that are not in the graph yet.
    new_loops: FactorGraph,
    isam2: Isam2,
}

/// The variable of a submap
fn pose_key(submap: usize) -> Key {
    symbol('x', submap as u64)
}

impl PoseGraphMapping {
    pub fn new(params: PoseGraphMappingParams) -> Self {
        Self {
            submaps: Vec::new(),
            registration_data: Vec::new(),
            subsampling_rng: Rng::default(),
            waiting_candidates: Vec::new(),
            candidates_rng: Rng::default(),
            new_loops: FactorGraph::new(),
            isam2: Isam2::new(params.isam2),
            params,
        }
    }

    /// The submaps with their current poses.
    pub fn submaps(&self) -> &[SubMap<CompactCloud>] {
        &self.submaps
    }

    /// The loop candidates that no round has evaluated yet.
    pub fn waiting_candidates(&self) -> &[LoopCandidate] {
        &self.waiting_candidates
    }

    /// Adds a submap and updates the poses of all of them. Returns the loop candidates that were evaluated
    /// afterwards. The accepted ones take effect with the next submap, see [`Self`].
    pub fn insert_submap(&mut self, mut submap: SubMap) -> Vec<LoopEvaluation> {
        let current = self.submaps.len();
        let data = self.prepare_registration(&submap);
        self.registration_data.push(data);

        let mut new_factors = FactorGraph::new();
        if let Some(last) = self.submaps.last() {
            // The motion between the origins, once by way of the ends of the submaps and once directly.
            // Both are the same as long as the submapping does not change the poses of the frames.
            let last_end = &last.frames[last.frames.len() - 1];
            let t_origin0_origin1 = last
                .t_origin_endpoint_r
                .compose(&last_end.t_world_imu.between(&submap.frames[0].t_world_imu))
                .compose(&submap.t_origin_endpoint_l.inverse());
            let measured = last
                .origin_frame()
                .t_world_imu
                .between(&submap.origin_frame().t_world_imu);

            submap.t_world_origin = last.t_world_origin.compose(&t_origin0_origin1);
            new_factors.add(Between::new(
                pose_key(current - 1),
                pose_key(current),
                measured,
                NoiseModel::isotropic_sigma(6, self.params.odom_factor_stddev),
            ));
        } else {
            let damping = self.params.init_pose_damping_scale;
            new_factors.add(LinearDamping::isotropic(pose_key(0), 6, damping));
        }

        let mut new_values = Values::new();
        new_values.insert(pose_key(current), submap.t_world_origin);
        self.submaps.push(submap.compact());

        let candidates = self.find_loop_candidates();
        self.update(new_factors, new_values);
        let round = self.next_round(candidates);
        self.evaluate_candidates(round)
    }

    /// Adds the loops that were accepted since the last submap, and improves the poses. To be called when
    /// there was no new submap for a while.
    pub fn optimize(&mut self) {
        if !self.submaps.is_empty() {
            self.update(FactorGraph::new(), Values::new());
        }
    }

    /// Evaluates all candidates that are still waiting, and returns them. Then it improves the poses a last
    /// time. To be called at the end of the sequence.
    pub fn finish(&mut self) -> Vec<LoopEvaluation> {
        let evaluations = if self.params.evaluate_waiting_at_end {
            let waiting = mem::take(&mut self.waiting_candidates);
            self.evaluate_candidates(waiting)
        } else {
            Vec::new()
        };
        self.optimize();
        evaluations
    }

    fn prepare_registration(&mut self, submap: &SubMap) -> RegistrationData {
        let cloud = &submap.cloud;
        let num_points = cloud.points.len();
        let rate = match self.params.subsample_target {
            Some(target) => target as f64 / num_points as f64,
            None => self.params.subsample_rate,
        };
        let subsampled = random_sampling(num_points, rate, &mut self.subsampling_rng);

        let target = match self.params.registration {
            Registration::Gicp {
                max_correspondence_distance,
            } => Target::Cloud {
                tree: Arc::new(KdTree::new(&cloud.points)),
                covs: cloud.covs.clone(),
                max_correspondence_distance,
            },
            Registration::Vgicp { voxel_resolution } => {
                let mut voxels = GaussianVoxelMap::new(voxel_resolution);
                voxels.insert(&cloud.points, &cloud.covs);
                Target::Voxels(Arc::new(voxels))
            }
        };

        // As in C++, the new submap still has the pose of the odometry here, while the last one has that of
        // the pose graph. Once a loop has corrected the drift, this counts the correction as travel.
        let travel_dist = match (self.submaps.last(), self.registration_data.last()) {
            (Some(last), Some(last_data)) => {
                let step = last.t_world_origin.translation - submap.t_world_origin.translation;
                last_data.travel_dist + step.norm()
            }
            _ => 0.0,
        };

        RegistrationData {
            subsampled: cloud.select(&subsampled),
            target,
            travel_dist,
        }
    }

    /// Looks for older submaps close to the newest one.
    fn find_loop_candidates(&self) -> Vec<LoopCandidate> {
        let source = self.submaps.len() - 1;
        let t_world_source = &self.submaps[source].t_world_origin;
        let travel_dist = |i: usize| self.registration_data[i].travel_dist;

        let mut candidates = Vec::new();
        let mut i = 0;
        while i < source {
            let t_world_target = &self.submaps[i].t_world_origin;
            let distance = (t_world_source.translation - t_world_target.translation).norm();
            if distance > self.params.max_neighbor_dist {
                // Skip submaps that are too far away as well, judging by the last few steps.
                if i != 0 && distance > self.params.max_neighbor_dist * 2.0 {
                    let left = i.saturating_sub(3);
                    let average_step = (travel_dist(i) - travel_dist(left)) / (i - left) as f64;
                    let num_steps = 0.8 * distance / average_step.min(100.0);
                    i += (num_steps as usize).min(10);
                }
            } else if travel_dist(source) - travel_dist(i) < self.params.min_travel_dist {
                break;
            } else {
                candidates.push(LoopCandidate {
                    target: i,
                    source,
                    init_t_target_source: t_world_target.between(t_world_source),
                });
            }
            i += 1;
        }
        candidates
    }

    /// Updates the graph with the given factors and the new loops, and all poses.
    fn update(&mut self, mut new_factors: FactorGraph, new_values: Values) {
        for factor in mem::take(&mut self.new_loops).into_factors() {
            new_factors.add_boxed(factor);
        }
        if !self.params.enable_optimization {
            return;
        }
        // The odometry factors connect every pose with the first one, which is held in place.
        const SOLVABLE: &str = "the pose graph is connected";
        self.isam2
            .update(new_factors, new_values, &Isam2UpdateParams::default())
            .expect(SOLVABLE);
        let estimate = self.isam2.calculate_estimate().expect(SOLVABLE);
        for (i, submap) in self.submaps.iter_mut().enumerate() {
            submap.t_world_origin = *estimate.pose3(pose_key(i));
        }
    }

    /// The candidates that `loop_detection_task` evaluates after a submap with these new ones.
    fn next_round(&mut self, new_candidates: Vec<LoopCandidate>) -> Vec<LoopCandidate> {
        if new_candidates.is_empty() {
            return Vec::new();
        }
        let waiting = &mut self.waiting_candidates;
        waiting.extend(new_candidates);
        if waiting.len() > self.params.loop_candidate_buffer_size {
            shuffle(waiting, &mut self.candidates_rng);
            waiting.truncate(self.params.loop_candidate_buffer_size);
        }
        let round = self.params.loop_candidates_per_round.min(waiting.len());
        waiting.drain(..round).collect()
    }

    /// Aligns the submaps of each candidate, and makes a factor of it if that worked.
    fn evaluate_candidates(&mut self, candidates: Vec<LoopCandidate>) -> Vec<LoopEvaluation> {
        let mut evaluations = Vec::new();
        for candidate in candidates {
            let (t_target_source, inlier_fraction) = self.register(&candidate);
            let accepted = inlier_fraction >= self.params.min_inlier_fraction;
            if accepted {
                let noise = NoiseModel::isotropic_sigma(6, self.params.loop_factor_stddev)
                    .with_huber(self.params.loop_factor_robust_width);
                let (target, source) = (pose_key(candidate.target), pose_key(candidate.source));
                self.new_loops
                    .add(Between::new(target, source, t_target_source, noise));
            }
            evaluations.push(LoopEvaluation {
                candidate,
                t_target_source,
                inlier_fraction,
                accepted,
            });
        }
        evaluations
    }

    /// Aligns the submaps of a candidate. Returns `T_target_source` and the inlier fraction, which belongs to
    /// the pose before the last step of the optimizer.
    fn register(&self, candidate: &LoopCandidate) -> (Pose3, f64) {
        const POSE: Key = 0;
        let source = &self.registration_data[candidate.source].subsampled;
        let (points, covs) = (source.points.clone(), source.covs.clone());
        let factor = match &self.registration_data[candidate.target].target {
            Target::Cloud {
                tree,
                covs: target_covs,
                max_correspondence_distance,
            } => GicpFactor::with_cloud(
                POSE,
                tree.clone(),
                target_covs.clone(),
                points,
                covs,
                *max_correspondence_distance,
            ),
            Target::Voxels(voxels) => GicpFactor::with_voxels(POSE, voxels.clone(), points, covs),
        };

        let mut graph = FactorGraph::new();
        graph.add(factor);
        let mut values = Values::new();
        values.insert(POSE, candidate.init_t_target_source);
        let mut optimizer = LevenbergMarquardt {
            max_iterations: 10,
            ..Default::default()
        };
        let values = optimizer.optimize(&mut graph, values);

        let factor: &dyn Any = &*graph.factors()[0];
        let factor: &GicpFactor = factor.downcast_ref().expect("the factor from above");
        let inlier_fraction = factor.inlier_fraction().expect("it was linearized");
        (*values.pose3(POSE), inlier_fraction)
    }
}
