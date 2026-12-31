// Derived from glim, MIT License.
// Copyright (c) 2024 koide3

//! Aligns a point cloud with the map, which stays where it is.

use std::sync::Arc;

use glim_graph::factors::Attitude;
use glim_graph::{
    Factor, FactorGraph, GaussianFactor, Key, LevenbergMarquardt, LevenbergMarquardtStatus,
    NoiseModel, Pending, Values,
};
use glim_lie::Pose3;
use glim_mapping::CloudMatching;
use nalgebra::Vector3;

use crate::ground::Up;
use crate::map::MapSubmap;

/// The only variable of the graph, the pose of the source
const SOURCE: Key = 0;

/// Holds the direction of the vertical, 1/rad². This has to outweigh the sum over some 10,000 points, but it is not
/// infinite: a vertical that contradicts them can move by a few percent of the contradiction.
const UP_PRECISION: f64 = 1e10;
/// More than the default, because the initial pose can be off by half a metre.
const INITIAL_LAMBDA: f64 = 1e-3;
const MAX_ITERATIONS: usize = 50;

/// The result of [`register`].
#[derive(Debug, Clone)]
pub struct Registration {
    pub t_target_source: Pose3,
    /// The fraction of the source points that are in an occupied voxel of the target, with the finest voxels.
    pub overlap: f64,
    /// What the optimizer tried.
    pub trials: Vec<LevenbergMarquardtStatus>,
}

/// Aligns a cloud with one submap of the map, using all of its voxelmaps.
///
/// With `up`, the vertical in the frame of the source, roll and pitch are given and only yaw and the position are
/// searched. The initial pose may contradict it by less than 90°. If the points contradict it, the result is a
/// compromise, close to `up`.
///
/// The result is relative to the target. Its pose in the map is `target.t_world_origin * t_target_source`.
pub fn register<M: CloudMatching>(
    matching: &M,
    target: &MapSubmap<M>,
    source: &Arc<M::Cloud>,
    init_t_target_source: &Pose3,
    up: Option<Up>,
) -> Registration {
    let mut graph = FactorGraph::new();
    add_factors(&mut graph, matching, target, &Pose3::identity(), source);
    if let Some(up) = up {
        let up_in_target = Up::in_frame(&target.t_world_origin);
        graph.add(up_factor(*up_in_target.direction(), up));
    }

    let (t_target_source, trials) = optimize(graph, init_t_target_source);
    Registration {
        t_target_source,
        overlap: matching.overlap(&target.voxelmaps[0], source, &t_target_source),
        trials,
    }
}

/// The result of [`register_jointly`].
#[derive(Debug, Clone)]
pub struct JointRegistration {
    pub t_world_source: Pose3,
    /// The fraction of the source points that are in an occupied voxel of at least one target, with the finest
    /// voxels.
    pub overlap: f64,
    /// What the optimizer tried.
    pub trials: Vec<LevenbergMarquardtStatus>,
}

/// Aligns a cloud with several submaps of the map at once, so that the result does not depend on the choice of one.
///
/// `up` is the same as in [`register`].
pub fn register_jointly<M: CloudMatching>(
    matching: &M,
    targets: &[&MapSubmap<M>],
    source: &Arc<M::Cloud>,
    init_t_world_source: &Pose3,
    up: Option<Up>,
) -> JointRegistration {
    let mut graph = FactorGraph::new();
    for target in targets {
        add_factors(&mut graph, matching, target, &target.t_world_origin, source);
    }
    if let Some(up) = up {
        graph.add(up_factor(Vector3::z(), up));
    }

    let (t_world_source, trials) = optimize(graph, init_t_world_source);
    let finest = targets.iter().map(|target| {
        let t_target_source = target.t_world_origin.between(&t_world_source);
        (&*target.voxelmaps[0], t_target_source)
    });
    JointRegistration {
        t_world_source,
        overlap: matching.overlap_union(&finest.collect::<Vec<_>>(), source),
        trials,
    }
}

/// One factor for each voxelmap of the target, which has a fixed pose in the frame of the graph.
fn add_factors<M: CloudMatching>(
    graph: &mut FactorGraph,
    matching: &M,
    target: &MapSubmap<M>,
    t_graph_target: &Pose3,
    source: &Arc<M::Cloud>,
) {
    for voxelmap in &target.voxelmaps {
        let factor = matching.factor_to_fixed(t_graph_target, SOURCE, voxelmap, source);
        graph.add(Halved(factor));
    }
}

/// Keeps the vertical `up` of the source parallel to `up_in_target`.
fn up_factor(up_in_target: Vector3<f64>, up: Up) -> Attitude {
    let noise = NoiseModel::isotropic_precision(2, UP_PRECISION);
    Attitude::new(SOURCE, up_in_target, *up.direction(), noise)
}

/// Returns the pose of the source.
fn optimize(mut graph: FactorGraph, initial: &Pose3) -> (Pose3, Vec<LevenbergMarquardtStatus>) {
    let mut values = Values::new();
    values.insert(SOURCE, *initial);
    let mut trials = Vec::new();
    let mut optimizer = LevenbergMarquardt {
        initial_lambda: INITIAL_LAMBDA,
        max_iterations: MAX_ITERATIONS,
        status_callback: Some(Box::new(|status, _| trials.push(*status))),
        ..Default::default()
    };
    let values = optimizer.optimize(&mut graph, values);
    drop(optimizer);
    (*values.pose3(SOURCE), trials)
}

/// The cost of [`CloudMatching::factor_to_fixed`] with the factor ½ that it lacks.
///
/// Alone it makes no difference. But next to the constraint of the vertical, the optimizer would count a gain of the
/// one twice and that of the other once, although its steps weigh them equally. Then it takes bad steps, refuses good
/// ones and stops too early.
#[derive(Clone)]
struct Halved(Box<dyn Factor>);

impl Factor for Halved {
    fn keys(&self) -> &[Key] {
        self.0.keys()
    }

    fn error(&self, values: &Values) -> f64 {
        0.5 * self.0.error(values)
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        self.0.linearize(values)
    }

    fn is_expensive(&self) -> bool {
        self.0.is_expensive()
    }

    fn start_error<'a>(&'a self, values: &Values) -> Pending<'a, f64> {
        let error = self.0.start_error(values);
        Box::new(move || 0.5 * error())
    }

    fn start_linearize<'a>(&'a mut self, values: &Values) -> Pending<'a, GaussianFactor> {
        self.0.start_linearize(values)
    }
}
