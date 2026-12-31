// Derived from glim, MIT License.
// Copyright (c) 2024 koide3

//! Finds the pose in the map without a guess, if the map has a single floor.

use std::ops::ControlFlow;
use std::sync::Arc;

use glim_lie::Pose3;
use glim_mapping::{CloudMatching, PointCloud};
use nalgebra::{Rotation3, Vector2, Vector3};

use crate::global_search::{
    Candidate, GlobalSearch, GlobalSearchParams, GlobalSearchResult, Outcome, Progress, StopReason,
    angle_distance,
};
use crate::ground::{floor_height, level_points, tilt};
use crate::map::MapSubmap;
use crate::registration::{Registration, register};

/// A submap that is tilted by more than this does not fit into a map seen from above, rad.
const MAX_MAP_TILT: f64 = 0.2;
/// A candidate that is tilted by more than this after the alignment is wrong, rad.
const MAX_TILT: f64 = 0.35;
/// Smallest number of points of the query between `min_height` and `max_height`.
const MIN_QUERY_POINTS: usize = 100;

/// Parameters of [`initialize_globally`].
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalInitializationParams {
    /// Refuse a map if the heights of its floor differ by more than this, m: it may have several storeys, which would
    /// lie on top of each other when seen from above.
    pub max_floor_spread: f64,
    /// Only points between these heights above the floor are used for the search, m. This should be a slice of the
    /// walls.
    pub min_height: f64,
    pub max_height: f64,
    pub search: GlobalSearchParams,
    /// Smallest overlap of a candidate with a submap before the alignment, with the coarsest voxels.
    pub min_coarse_overlap: f64,
    /// Smallest overlap of an accepted pose, with one submap and the finest voxels.
    pub min_overlap: f64,
    /// The overlap has to be this much larger than the one at the best other place.
    pub min_overlap_margin: f64,
}

/// Why [`initialize_globally`] did not accept a pose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GlobalInitializationFailure {
    /// The floor is not visible to the query.
    NoQueryFloor,
    /// The height of the floor is not known at the submap with this index in the map.
    NoMapFloor { submap: usize },
    /// The floor of the map is not level enough, see [`GlobalInitializationParams::max_floor_spread`].
    SeveralFloors { spread: f64 },
    /// The submap with this index in the map is tilted, rad.
    TiltedMap { submap: usize, tilt: f64 },
    /// The map has no points between the heights, or more cells than allowed.
    BadGrid,
    /// The query has too few points between the heights.
    TooFewPoints,
    /// The search was stopped, so an equally good place may be in the part that was not searched.
    Stopped(StopReason),
    /// The search has found nothing, or nothing that also fits in 3D.
    NoCandidate,
    /// The clouds do not fit well enough after the alignment.
    LowOverlap,
    /// Another place fits almost as well.
    Ambiguous,
}

/// The result of [`initialize_globally`], and how it came about.
#[derive(Debug, Clone)]
pub struct GlobalInitialization {
    /// The pose of the query in the map.
    pub t_world_query: Result<Pose3, GlobalInitializationFailure>,
    /// The overlap at the best place, 0 if there is none.
    pub overlap: f64,
    /// The overlap at the best other place, 0 if there is none.
    pub runner_up: f64,
    /// `None` if it did not come to this.
    pub search: Option<GlobalSearchResult>,
    /// One for each candidate of a complete search.
    pub checks: Vec<CandidateCheck>,
}

/// The comparison of a candidate of the 2D search with the map in 3D.
#[derive(Debug, Clone)]
pub struct CandidateCheck {
    /// The submap with the largest overlap, as an index of the map. `None` if no submap has any.
    pub target: Option<usize>,
    /// With the coarsest voxels, before the alignment.
    pub coarse_overlap: f64,
    /// `None` if `coarse_overlap` was too small.
    pub registration: Option<Registration>,
    /// The pose of the query in the map, if the alignment has confirmed the candidate.
    pub t_world_query: Option<Pose3>,
}

/// Searches the whole map for a submap of the odometry, the query.
///
/// 1. The map has to have a single level floor, because the search sees it from above.
/// 2. [`GlobalSearch`] looks for places where the walls fit. This takes seconds in a large map. `progress` is called
///    every few milliseconds and can cancel it.
/// 3. Each candidate is put onto the floor of the submap that fits best there, and is aligned with it in 3D.
/// 4. The best place has to fit well, and better than all others: in case of doubt there is no answer.
///
/// `t_odom_query`: the pose of the query in the odometry. It has to be level.
pub fn initialize_globally<M: CloudMatching>(
    matching: &M,
    map: &[MapSubmap<M>],
    params: &GlobalInitializationParams,
    query: &PointCloud,
    t_odom_query: &Pose3,
    progress: impl FnMut(&Progress) -> ControlFlow<()>,
) -> GlobalInitialization {
    let mut result = GlobalInitialization {
        t_world_query: Err(GlobalInitializationFailure::NoCandidate),
        overlap: 0.0,
        runner_up: 0.0,
        search: None,
        checks: Vec::new(),
    };
    result.t_world_query = result.fill(matching, map, params, query, t_odom_query, progress);
    result
}

impl GlobalInitialization {
    /// Returns the pose and writes everything else into `self`.
    fn fill<M: CloudMatching>(
        &mut self,
        matching: &M,
        map: &[MapSubmap<M>],
        params: &GlobalInitializationParams,
        query: &PointCloud,
        t_odom_query: &Pose3,
        progress: impl FnMut(&Progress) -> ControlFlow<()>,
    ) -> Result<Pose3, GlobalInitializationFailure> {
        let query_floor = floor_height(&query.points, t_odom_query)
            .ok_or(GlobalInitializationFailure::NoQueryFloor)?;
        let map_floors = single_floor(map, params.max_floor_spread)?;

        let is_wall = |height: f64, floor: f64| {
            (params.min_height..=params.max_height).contains(&(height - floor))
        };
        let map_points = map.iter().zip(&map_floors).flat_map(|(submap, &floor)| {
            let points = submap.points_and_heights();
            let walls = points.filter(move |(_, height)| is_wall(*height, floor));
            walls.map(|(p, _)| p.xy())
        });
        let map_points: Vec<Vector2<f64>> = map_points.collect();
        let search = GlobalSearch::new(params.search.clone(), &map_points)
            .ok_or(GlobalInitializationFailure::BadGrid)?;
        let query_points = level_points(query.points.iter().copied(), t_odom_query);
        let query_points = query_points.filter(|p| is_wall(p.z, query_floor));
        let query_points: Vec<_> = query_points.map(|p| p.xy()).collect();
        if query_points.len() < MIN_QUERY_POINTS {
            return Err(GlobalInitializationFailure::TooFewPoints);
        }
        let search = self.search.insert(search.search(&query_points, progress));
        let candidates = match &search.outcome {
            Outcome::Complete(candidates) => candidates,
            Outcome::Stopped { reason, .. } => {
                return Err(GlobalInitializationFailure::Stopped(*reason));
            }
            Outcome::TooFewPoints => return Err(GlobalInitializationFailure::TooFewPoints),
        };

        let checker = Checker {
            matching,
            map,
            map_floors: &map_floors,
            params,
            source: &Arc::new(matching.cloud(query)),
            t_odom_query,
            query_floor,
        };
        self.checks = candidates.iter().map(|c| checker.check(c)).collect();

        let confirmed = self.checks.iter().filter_map(|check| {
            let overlap = check.registration.as_ref()?.overlap;
            Some((check.t_world_query?, overlap))
        });
        let mut confirmed: Vec<_> = confirmed.collect();
        // The sort keeps the order of equals.
        confirmed.sort_by(|(_, a), (_, b)| b.total_cmp(a));
        let &(best, overlap) = confirmed
            .first()
            .ok_or(GlobalInitializationFailure::NoCandidate)?;
        let is_elsewhere = |pose: &Pose3| {
            let [a, b] = [pose, &best].map(|pose| yaw(pose, t_odom_query));
            (pose.translation - best.translation).norm() >= params.search.distinct_distance
                || angle_distance(a, b) >= params.search.distinct_angle
        };
        let runner_up = confirmed.iter().find(|(pose, _)| is_elsewhere(pose));
        self.overlap = overlap;
        self.runner_up = runner_up.map_or(0.0, |(_, overlap)| *overlap);
        if self.overlap < params.min_overlap {
            Err(GlobalInitializationFailure::LowOverlap)
        } else if self.overlap - self.runner_up < params.min_overlap_margin {
            Err(GlobalInitializationFailure::Ambiguous)
        } else {
            Ok(best)
        }
    }
}

/// The heading of the odometry in the map, if the query has these poses.
fn yaw(t_world_query: &Pose3, t_odom_query: &Pose3) -> f64 {
    let r = t_world_query.rotation * t_odom_query.rotation.transpose();
    r.m21.atan2(r.m11)
}

/// Checks that the map can be seen from above. Returns the height of the floor of each submap relative to its origin, m.
fn single_floor<M: CloudMatching>(
    map: &[MapSubmap<M>],
    max_spread: f64,
) -> Result<Vec<f64>, GlobalInitializationFailure> {
    let mut floors = Vec::new();
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    for (submap, s) in map.iter().enumerate() {
        let floor = s
            .floor_height
            .ok_or(GlobalInitializationFailure::NoMapFloor { submap })?;
        let height = s.t_world_origin.translation.z + floor;
        (min, max) = (min.min(height), max.max(height));
        floors.push(floor);
    }
    if max - min > max_spread {
        return Err(GlobalInitializationFailure::SeveralFloors { spread: max - min });
    }
    match map.iter().position(|s| s.tilt > MAX_MAP_TILT) {
        Some(submap) => Err(GlobalInitializationFailure::TiltedMap {
            submap,
            tilt: map[submap].tilt,
        }),
        None => Ok(floors),
    }
}

/// What is needed to check a candidate.
struct Checker<'a, M: CloudMatching> {
    matching: &'a M,
    map: &'a [MapSubmap<M>],
    /// Relative to the origins of the submaps, m
    map_floors: &'a [f64],
    params: &'a GlobalInitializationParams,
    source: &'a Arc<M::Cloud>,
    t_odom_query: &'a Pose3,
    query_floor: f64,
}

impl<M: CloudMatching> Checker<'_, M> {
    fn check(&self, candidate: &Candidate) -> CandidateCheck {
        let yaw = Rotation3::from_axis_angle(&Vector3::z_axis(), candidate.yaw);
        let rotation = yaw.matrix() * self.t_odom_query.rotation;
        let mut check = CandidateCheck {
            target: None,
            coarse_overlap: 0.0,
            registration: None,
            t_world_query: None,
        };
        let mut init_t_target_query = Pose3::identity();
        for (i, (target, floor)) in self.map.iter().zip(self.map_floors).enumerate() {
            let z = target.t_world_origin.translation.z + floor - self.query_floor;
            let position = candidate.position.push(z);
            let t_world_query = Pose3::new(rotation, position);
            let t_target_query = target.t_world_origin.between(&t_world_query);
            let coarsest = target.voxelmaps.last().expect("a submap has voxelmaps");
            let overlap = self
                .matching
                .overlap(coarsest, self.source, &t_target_query);
            if overlap > check.coarse_overlap {
                check.target = Some(i);
                check.coarse_overlap = overlap;
                init_t_target_query = t_target_query;
            }
        }
        let Some(target) = check.target.map(|i| &self.map[i]) else {
            return check;
        };
        if check.coarse_overlap < self.params.min_coarse_overlap {
            return check;
        }

        let registration = register(
            self.matching,
            target,
            self.source,
            &init_t_target_query,
            None,
        );
        let pose = target.t_world_origin.compose(&registration.t_target_source);
        let moved = (pose.translation.xy() - candidate.position).norm();
        // If it moves to another place, it is not this candidate.
        let confirmed = moved <= self.params.search.distinct_distance
            && tilt(&pose, self.t_odom_query) <= MAX_TILT;
        check.t_world_query = confirmed.then_some(pose);
        check.registration = Some(registration);
        check
    }
}
