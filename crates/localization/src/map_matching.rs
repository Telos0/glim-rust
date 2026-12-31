// Derived from glim, MIT License.
// Copyright (c) 2024 koide3

//! Corrects the pose of a cloud whose place in the map is roughly known.

use std::sync::Arc;

use glim_lie::Pose3;
use glim_mapping::CloudMatching;
use nalgebra::Vector3;

use crate::ground::Up;
use crate::map::MapSubmap;
use crate::registration::register;

/// Parameters of [`match_to_map`].
#[derive(Debug, Clone, PartialEq)]
pub struct MapMatchingParams {
    /// Only try submaps whose origins are at most this far from the predicted position, m,
    pub max_distance: f64,
    /// and which contain at least this fraction of the points at the predicted pose, with the coarsest voxels.
    pub min_coarse_overlap: f64,
    /// How much overlap a submap has to have in advance of another one to be chosen although it is 1 m farther, 1/m.
    pub distance_penalty: f64,
    /// If the registration tilts the cloud by more than this, rad, try it again with the predicted roll and pitch.
    pub max_tilt: f64,
    /// Take the second result if its overlap is lower by at most this.
    pub max_overlap_loss: f64,
    /// Reject a result with a lower overlap, with the finest voxels.
    pub min_overlap: f64,
    /// Reject a result that moves the origin of the cloud farther than this, m.
    pub max_correction: f64,
}

/// The result of [`match_to_map`].
#[derive(Debug, Clone)]
pub struct MapMatch {
    /// The submaps within `max_distance`, also those with too little overlap.
    pub candidates: Vec<MapCandidate>,
    pub decision: MapDecision,
}

/// A submap of the map that could be the target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapCandidate {
    /// Its index in the map
    pub target: usize,
    /// From its origin to the predicted position, m.
    pub distance: f64,
    /// The fraction of the points at the predicted pose that are in one of its coarsest voxels.
    pub coarse_overlap: f64,
}

#[derive(Debug, Clone)]
pub enum MapDecision {
    Accepted(MapRegistration),
    /// No submap is close enough and overlaps enough. There was no registration.
    NoCandidate,
    /// The cloud does not fit to the map. The pose is meaningless.
    OverlapTooLow(MapRegistration),
    /// The cloud may fit well, but at a place that is too far from the predicted one. The overlap does not say that the
    /// predicted pose is right.
    PullTooFar(MapRegistration),
}

/// The registration with the chosen submap, accepted or not.
#[derive(Debug, Clone)]
pub struct MapRegistration {
    /// The index of the submap in the map
    pub target: usize,
    pub t_map_cloud: Pose3,
    /// The fraction of the points that are in one of the finest voxels.
    pub overlap: f64,
    /// From the predicted position of the origin to the new one, in the axes of the map, m.
    pub pull: Vector3<f64>,
    /// Only if the free registration tilted the cloud too much.
    pub tilt_guard: Option<TiltGuard>,
}

/// Compares the registration in all directions with the one that keeps the predicted roll and pitch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TiltGuard {
    /// Angle between the predicted and the resulting vertical, rad.
    pub free_tilt: f64,
    pub free_overlap: f64,
    pub held_tilt: f64,
    pub held_overlap: f64,
    /// Whether the result is the one with the predicted roll and pitch.
    pub is_held: bool,
}

impl MapMatch {
    /// The corrected pose of the cloud in the map, or `None` if the match was rejected.
    pub fn accepted_pose(&self) -> Option<&Pose3> {
        match &self.decision {
            MapDecision::Accepted(registered) => Some(&registered.t_map_cloud),
            _ => None,
        }
    }
}

/// Aligns a cloud with the submap of the map that suits it best, and decides whether to trust the result.
///
/// 1. The target is the submap with the highest `coarse overlap - distance_penalty * distance`.
/// 2. [`register`] starts at the predicted pose.
/// 3. The odometry knows roll and pitch well. If the result tilts the cloud against the prediction, the registration is
///    repeated with the predicted ones, and this result is taken if it fits almost as well. Small tilts are normal
///    corrections of the drift.
/// 4. The result is rejected if the overlap is too low, or if it is too far from the prediction.
///
/// `t_map_cloud` is the predicted pose of the cloud. `t_odom_cloud`, its pose in the odometry, only says how the axes of the
/// cloud are tilted. The cloud can be that of a submap or of a single scan.
pub fn match_to_map<M: CloudMatching>(
    matching: &M,
    map: &[MapSubmap<M>],
    cloud: &Arc<M::Cloud>,
    t_map_cloud: &Pose3,
    t_odom_cloud: &Pose3,
    params: &MapMatchingParams,
) -> MapMatch {
    let mut candidates = Vec::new();
    let mut best = None;
    let mut best_score = f64::NEG_INFINITY;
    for (i, target) in map.iter().enumerate() {
        let t_target_cloud = target.t_world_origin.between(t_map_cloud);
        let distance = (target.t_world_origin.translation - t_map_cloud.translation).norm();
        if distance > params.max_distance {
            continue;
        }
        let coarsest = &target.voxelmaps[target.voxelmaps.len() - 1];
        let coarse_overlap = matching.overlap(coarsest, cloud, &t_target_cloud);
        candidates.push(MapCandidate {
            target: i,
            distance,
            coarse_overlap,
        });
        let score = coarse_overlap - params.distance_penalty * distance;
        if coarse_overlap >= params.min_coarse_overlap && score > best_score {
            best_score = score;
            best = Some((i, t_target_cloud));
        }
    }
    let Some((target, init)) = best else {
        return MapMatch {
            candidates,
            decision: MapDecision::NoCandidate,
        };
    };

    let submap = &map[target];
    let mut result = register(matching, submap, cloud, &init, None);
    // The tilt of the vertical of the odometry, not of the z axis of the cloud: with a tilted origin that one also moves
    // if only the yaw changes.
    let level = Up::in_frame(t_odom_cloud);
    let tilt = |t_target_cloud: &Pose3| {
        let change = init.rotation.transpose() * t_target_cloud.rotation;
        let cos = level.direction().dot(&(change * level.direction()));
        cos.clamp(-1.0, 1.0).acos()
    };
    let free_tilt = tilt(&result.t_target_source);
    let mut tilt_guard = None;
    if free_tilt > params.max_tilt {
        let up = Up::in_frame(t_map_cloud);
        let held = register(matching, submap, cloud, &init, Some(up));
        let held_tilt = tilt(&held.t_target_source);
        let is_held = held_tilt <= params.max_tilt
            && held.overlap >= result.overlap - params.max_overlap_loss;
        tilt_guard = Some(TiltGuard {
            free_tilt,
            free_overlap: result.overlap,
            held_tilt,
            held_overlap: held.overlap,
            is_held,
        });
        if is_held {
            result = held;
        }
    }

    let t_map_result = submap.t_world_origin.compose(&result.t_target_source);
    let pull = t_map_result.translation - t_map_cloud.translation;
    let registered = MapRegistration {
        target,
        t_map_cloud: t_map_result,
        overlap: result.overlap,
        pull,
        tilt_guard,
    };
    let decision = if registered.overlap < params.min_overlap {
        MapDecision::OverlapTooLow(registered)
    } else if pull.norm() > params.max_correction {
        MapDecision::PullTooFar(registered)
    } else {
        MapDecision::Accepted(registered)
    };
    MapMatch {
        candidates,
        decision,
    }
}
