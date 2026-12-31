// Derived from glim, MIT License.
// Copyright (c) 2024 koide3

//! Finds the pose in the map near a rough guess, such as a click of the user.

use std::f64::consts::PI;
use std::ops::RangeInclusive;
use std::sync::Arc;

use glim_lie::Pose3;
use glim_mapping::{CloudMatching, PointCloud};
use nalgebra::{Rotation3, Vector3};

use crate::ground::{Up, tilt};
use crate::localization::Click;
use crate::map::MapSubmap;
use crate::registration::{JointRegistration, register_jointly};

/// Steps of the grid, m and rad.
const LINEAR_STEP: f64 = 0.5;
const ANGULAR_STEP: f64 = 10.0 * PI / 180.0;
/// Starting points that are closer than this in position, m, and heading, rad, lead to the same result. The distance counts
/// for the height, too.
const START_DISTANCE: f64 = 1.0;
const START_ANGLE: f64 = 20.0 * PI / 180.0;
/// Many starting points are exactly this far apart, and windows are multiples of the steps. Rounding must not decide.
const ROUNDING: f64 = 1e-9;
/// A later starting point has to give more overlap than this in addition, because the same result varies a little.
const START_MARGIN: f64 = 0.005;
/// With a given floor, only heights of the sensor above it in this range are searched, m. It is narrower than most storeys.
const HEIGHTS_ABOVE_FLOOR: RangeInclusive<f64> = -0.5..=3.0;
/// If the overlap at two heights differs by less than this, nobody knows which one is right.
const HEIGHT_MARGIN: f64 = 0.1;

/// Parameters of [`relocalize`]. An overlap is the fraction of the points of the query in occupied voxels of the map.
#[derive(Debug, Clone, PartialEq)]
pub struct RelocalizationParams {
    /// Only search submaps whose origin is closer to the guess than this, m.
    pub max_distance: f64,
    /// Side of the square around the guess that is searched, m, in steps of 0.5 m from the guess: 4 m are 9 x 9 positions.
    pub linear_window: f64,
    /// The same for the heading, rad, in steps of 10°: 90° are the 9 headings from -40° to +40°, which are up to 5° away from
    /// any other in the window.
    pub angular_window: f64,
    /// Smallest overlap of a cell of the grid, with the coarsest voxels.
    pub min_coarse_overlap: f64,
    /// The cells of a submap whose overlap is at most this much below the best are compared again, with all voxels. And only
    /// heights whose best score is at most this much below that of the best height are aligned.
    pub rescore_margin: f64,
    /// Align with up to this many submaps at once.
    pub max_targets: usize,
    /// Align from up to this many starting points.
    pub max_starts: usize,
    /// If the vertical of the result differs by more than this from that of the odometry, look for a level one, rad.
    pub max_tilt: f64,
    /// The level result may have this much less overlap.
    pub level_overlap_margin: f64,
    /// Smallest overlap of an accepted result: with all targets together and the finest voxels.
    pub min_overlap: f64,
}

/// Why [`relocalize`] did not accept a pose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocalizationFailure {
    /// The mapping did not come near the guess, or not on the given floor.
    NoSubmapNearby,
    /// No cell of the grid has enough overlap.
    NoCandidate,
    /// The clouds do not fit well enough after the alignment.
    LowOverlap,
    /// They fit almost equally well at different heights, for example on two storeys that look the same.
    AmbiguousHeight,
}

/// The result of [`relocalize`], and how it came about.
#[derive(Debug, Clone)]
pub struct Relocalization {
    /// The pose of the query in the map.
    pub t_world_query: Result<Pose3, RelocalizationFailure>,
    /// The overlap that was compared with `min_overlap`. 0 if there was nothing to align.
    pub overlap: f64,
    /// The grids at each height, starting with that of the mapping closest to the guess.
    pub searches: Vec<Vec<GridSearch>>,
    /// At the heights with the best scores, best first.
    pub results: Vec<HeightResult>,
    /// The one of `results` that was used.
    pub chosen: usize,
}

/// The result at one height.
#[derive(Debug, Clone)]
pub struct HeightResult {
    /// The index of the height in [`Relocalization::searches`]
    pub height: usize,
    /// The submaps that the query was aligned with, as indices of the map. The best one comes first.
    pub targets: Vec<usize>,
    pub starts: Vec<Alignment>,
    /// The one of `starts` that was used.
    pub chosen_start: usize,
    /// Only if the result was tilted.
    pub leveling: Option<Leveling>,
    pub t_world_query: Pose3,
    pub overlap: f64,
}

/// The grid of poses around the guess, compared with one submap.
#[derive(Debug, Clone)]
pub struct GridSearch {
    /// Index of the submap in the map.
    pub submap: usize,
    /// By x, then y, then heading.
    pub cells: Vec<GridCell>,
    /// The cell with the best score, if any has enough overlap.
    pub best: Option<usize>,
}

/// A pose of the grid.
#[derive(Debug, Clone, Copy)]
pub struct GridCell {
    /// Of the query, but level: its axes are those of the odometry. The height is that of the query's origin.
    pub position: Vector3<f64>,
    pub yaw: f64,
    /// With the coarsest voxels.
    pub overlap: f64,
    /// The mean of the overlaps with all sizes of voxels. Only of the cells that were compared again.
    pub score: Option<f64>,
}

/// The query, aligned with all targets.
#[derive(Debug, Clone)]
pub struct Alignment {
    pub init_t_world_query: Pose3,
    pub result: JointRegistration,
}

/// The search for a level result.
#[derive(Debug, Clone)]
pub struct Leveling {
    /// With the vertical of the odometry
    pub level: Alignment,
    /// Continued from there without this constraint
    pub free: JointRegistration,
    /// Whether `free` stayed level. Otherwise `level` counts.
    pub free_is_level: bool,
    /// Whether this has replaced the tilted result.
    pub used: bool,
}

/// Finds the pose of a submap of the odometry, the query, in the map.
///
/// 1. The sensor is as high as it was during the mapping. A map with stairs or several storeys has more than one such height
///    around the click. The floor would not help: one submap can cover several.
/// 2. At each height, every submap nearby gets a grid of level poses around the guess. The coarse voxels hardly tell the good
///    cells apart, so these are compared again with all voxels.
/// 3. At the height with the best score, and at others that are almost as good, the query is aligned with the best submaps at
///    once, from several cells that are not close to each other.
/// 4. The map and the odometry both know the vertical. If the result says otherwise, it is a wrong one that happens
///    to fit. Then the vertical is given.
/// 5. If two heights fit almost equally well, neither is accepted.
///
/// - `t_odom_query`: the pose of the query in the odometry. It has to be level.
/// - `click`: its height does not matter. The floor is there to tell the storeys of a building apart.
pub fn relocalize<M: CloudMatching>(
    matching: &M,
    map: &[MapSubmap<M>],
    params: &RelocalizationParams,
    query: &PointCloud,
    t_odom_query: &Pose3,
    click: &Click,
) -> Relocalization {
    // Both worlds are level. On stairs, the origin of the query can be some meters higher or lower than the click.
    let r = click.t_map_imu.rotation * click.t_odom_imu.rotation.transpose();
    let yaw = r.m21.atan2(r.m11);
    let turn = Rotation3::from_axis_angle(&Vector3::z_axis(), yaw);
    let way = turn * (t_odom_query.translation - click.t_odom_imu.translation);
    let position = click.t_map_imu.translation;

    let heights = sensor_heights(map, &position, click.floor_height, params.max_distance);
    let heights = heights.iter().map(|&height| {
        let origin = Vector3::new(position.x, position.y, height) + way;
        let near = submaps_near(map, &origin, params.max_distance);
        near.map(|i| (i, origin.z)).collect()
    });
    let guess = Pose3::new(turn.matrix() * t_odom_query.rotation, position + way);
    let heights: Vec<Vec<_>> = heights.collect();
    search_heights(matching, map, params, query, t_odom_query, &guess, &heights)
}

/// [`relocalize`] from step 2 on. Each of the `heights` is a list of submaps, as indices of the map, with the height of the
/// query's origin in the world that is tried there, m.
///
/// `guess_t_world_query`: only x, y and the heading matter.
pub fn search_heights<M: CloudMatching>(
    matching: &M,
    map: &[MapSubmap<M>],
    params: &RelocalizationParams,
    query: &PointCloud,
    t_odom_query: &Pose3,
    guess_t_world_query: &Pose3,
    heights: &[Vec<(usize, f64)>],
) -> Relocalization {
    let search = Search {
        matching,
        map,
        params,
        source: &Arc::new(matching.cloud(query)),
        t_odom_query,
        guess: guess_t_world_query,
    };
    let grids = |submaps: &Vec<(usize, f64)>| {
        let grids = submaps.iter().map(|&(i, z)| search.grid(i, z));
        grids.collect()
    };
    let mut result = Relocalization {
        t_world_query: Err(RelocalizationFailure::NoSubmapNearby),
        overlap: 0.0,
        searches: heights.iter().map(grids).collect(),
        results: Vec::new(),
        chosen: 0,
    };
    if result.searches.iter().all(Vec::is_empty) {
        return result;
    }

    // The best score at each height, with the height of its cell, best first
    let best = |(i, searches): (usize, &Vec<GridSearch>)| {
        let cells = searches.iter().filter_map(GridSearch::best_cell);
        let scores = cells.filter_map(|cell| Some((cell.score?, cell.position.z, i)));
        scores.max_by(|a, b| a.0.total_cmp(&b.0))
    };
    let mut scores: Vec<_> = result
        .searches
        .iter()
        .enumerate()
        .filter_map(best)
        .collect();
    scores.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut chosen: Vec<(f64, f64, usize)> = Vec::new();
    for (score, z, i) in scores {
        let is_good = |best: &(f64, f64, usize)| score >= best.0 - params.rescore_margin;
        let is_far = |other: &(f64, f64, usize)| (z - other.1).abs() >= START_DISTANCE;
        if chosen.first().is_none_or(is_good) && chosen.iter().all(is_far) {
            chosen.push((score, z, i));
        }
    }
    let results = chosen
        .iter()
        .map(|&(.., i)| search.align(i, &result.searches[i]));
    result.results = results.collect();

    // The first of several maxima
    let results = result.results.iter().enumerate();
    let best = results.reduce(|a, b| if b.1.overlap > a.1.overlap { b } else { a });
    let Some((chosen, best)) = best else {
        result.t_world_query = Err(RelocalizationFailure::NoCandidate);
        return result;
    };
    let is_rival = |other: &HeightResult| {
        let distance = (other.t_world_query.translation.z - best.t_world_query.translation.z).abs();
        distance >= START_DISTANCE && other.overlap > best.overlap - HEIGHT_MARGIN
    };
    result.t_world_query = if best.overlap < params.min_overlap {
        Err(RelocalizationFailure::LowOverlap)
    } else if result.results.iter().any(is_rival) {
        Err(RelocalizationFailure::AmbiguousHeight)
    } else {
        Ok(best.t_world_query)
    };
    result.overlap = best.overlap;
    result.chosen = chosen;
    result
}

/// The heights of the IMU while the mapping was near `position`, m, that of the nearest place first. None is within a step of
/// the grid of another one.
fn sensor_heights<M: CloudMatching>(
    map: &[MapSubmap<M>],
    position: &Vector3<f64>,
    floor: Option<f64>,
    max_distance: f64,
) -> Vec<f64> {
    let is_on_floor =
        |p: &&Vector3<f64>| floor.is_none_or(|z| HEIGHTS_ABOVE_FLOOR.contains(&(p.z - z)));
    let places = map.iter().flat_map(|submap| &submap.trajectory);
    let places = places.filter(is_on_floor);
    let near = places.map(|p| ((p - position).xy().norm(), p.z));
    let near = near.filter(|(distance, _)| *distance < max_distance);
    let mut near: Vec<_> = near.collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut heights: Vec<f64> = Vec::new();
    for (_, z) in near {
        let is_new = |height: &f64| (height - z).abs() > LINEAR_STEP;
        if heights.iter().all(is_new) {
            heights.push(z);
        }
    }
    heights
}

/// Indices of the submaps whose origins are closer to `position` than `max_distance`, m.
fn submaps_near<M: CloudMatching>(
    map: &[MapSubmap<M>],
    position: &Vector3<f64>,
    max_distance: f64,
) -> impl Iterator<Item = usize> {
    let distance = move |i: usize| (map[i].t_world_origin.translation - position).norm();
    (0..map.len()).filter(move |&i| distance(i) < max_distance)
}

impl GridSearch {
    fn best_cell(&self) -> Option<GridCell> {
        self.best.map(|best| self.cells[best])
    }
}

impl GridCell {
    /// The pose of the query itself, with its roll and pitch.
    fn pose(&self, t_odom_query: &Pose3) -> Pose3 {
        let yaw = Rotation3::from_axis_angle(&Vector3::z_axis(), self.yaw);
        Pose3::new(yaw.matrix() * t_odom_query.rotation, self.position)
    }
}

/// What all grids and alignments have in common.
struct Search<'a, M: CloudMatching> {
    matching: &'a M,
    map: &'a [MapSubmap<M>],
    params: &'a RelocalizationParams,
    source: &'a Arc<M::Cloud>,
    t_odom_query: &'a Pose3,
    /// `T_world_query`
    guess: &'a Pose3,
}

impl<M: CloudMatching> Search<'_, M> {
    /// Aligns the query at one height. `searches` are the grids there, at least one with a good cell.
    fn align(&self, height: usize, searches: &[GridSearch]) -> HeightResult {
        let (map, params, t_odom_query) = (self.map, self.params, self.t_odom_query);
        // The best cell of each submap, best first. The sort keeps the order of equals.
        let best_cells = searches.iter();
        let best_cells = best_cells.filter_map(|s| Some((s.submap, s.best_cell()?)));
        let mut best_cells: Vec<_> = best_cells.collect();
        best_cells.sort_by(|(_, a), (_, b)| b.score.partial_cmp(&a.score).unwrap());
        best_cells.truncate(params.max_targets);
        let targets: Vec<_> = best_cells.iter().map(|&(i, _)| &map[i]).collect();
        let align = |init_t_world_query: Pose3, up: Option<Up>| Alignment {
            result: register_jointly(
                self.matching,
                &targets,
                self.source,
                &init_t_world_query,
                up,
            ),
            init_t_world_query,
        };
        let cells = best_cells.iter().map(|(_, cell)| *cell);
        let starts = choose_starts(cells, searches, params.max_starts);
        let starts = starts
            .iter()
            .map(|cell| align(cell.pose(t_odom_query), None));
        let starts: Vec<_> = starts.collect();
        let mut chosen_start = 0;
        for (i, start) in starts.iter().enumerate() {
            if start.result.overlap > starts[chosen_start].result.overlap + START_MARGIN {
                chosen_start = i;
            }
        }
        let chosen = &starts[chosen_start].result;
        let (mut t_world_query, mut overlap) = (chosen.t_world_source, chosen.overlap);

        let is_level = |t_world_query: &Pose3| tilt(t_world_query, t_odom_query) <= params.max_tilt;
        let mut leveling = None;
        if !is_level(&t_world_query) {
            let (_, anchor) = best_cells[0];
            let level = align(anchor.pose(t_odom_query), Some(Up::in_frame(t_odom_query)));
            let free = align(level.result.t_world_source, None).result;
            let free_is_level = is_level(&free.t_world_source);
            let best = if free_is_level { &free } else { &level.result };
            let used = best.overlap >= overlap - params.level_overlap_margin
                && is_level(&best.t_world_source);
            if used {
                (t_world_query, overlap) = (best.t_world_source, best.overlap);
            }
            leveling = Some(Leveling {
                level,
                free,
                free_is_level,
                used,
            });
        }

        HeightResult {
            height,
            targets: best_cells.iter().map(|&(submap, _)| submap).collect(),
            starts,
            chosen_start,
            leveling,
            t_world_query,
            overlap,
        }
    }

    /// Compares the query with one submap at all poses of the grid. `z` is the height of the query's origin.
    fn grid(&self, submap: usize, z: f64) -> GridSearch {
        let target = &self.map[submap];
        // The heading of the odometry in the map
        let r = self.guess.rotation * self.t_odom_query.rotation.transpose();
        let yaw = r.m21.atan2(r.m11);

        let mut cells = Vec::new();
        for dx in steps(self.params.linear_window, LINEAR_STEP) {
            for dy in steps(self.params.linear_window, LINEAR_STEP) {
                for dyaw in steps(self.params.angular_window, ANGULAR_STEP) {
                    let position = self.guess.translation + Vector3::new(dx, dy, 0.0);
                    cells.push(GridCell {
                        position: Vector3::new(position.x, position.y, z),
                        yaw: yaw + dyaw,
                        overlap: 0.0,
                        score: None,
                    });
                }
            }
        }
        let coarsest = target.voxelmaps.len() - 1;
        let overlaps = self.overlaps(target, coarsest, &cells);
        for (cell, overlap) in cells.iter_mut().zip(overlaps) {
            cell.overlap = overlap;
        }

        let max = cells.iter().map(|cell| cell.overlap).fold(0.0, f64::max);
        let min = (max - self.params.rescore_margin).max(self.params.min_coarse_overlap);
        // Only these are compared again, with the other voxels.
        let good = (0..cells.len()).filter(|&i| cells[i].overlap >= min);
        let good: Vec<usize> = good.collect();
        let good_cells: Vec<GridCell> = good.iter().map(|&i| cells[i]).collect();
        let mut sums: Vec<f64> = good_cells.iter().map(|cell| cell.overlap).collect();
        for level in 0..coarsest {
            let overlaps = self.overlaps(target, level, &good_cells);
            for (sum, overlap) in sums.iter_mut().zip(overlaps) {
                *sum += overlap;
            }
        }
        let mut best = None;
        let mut best_score = 0.0;
        for (i, sum) in good.into_iter().zip(sums) {
            let score = sum / target.voxelmaps.len() as f64;
            cells[i].score = Some(score);
            if score > best_score {
                (best, best_score) = (Some(i), score);
            }
        }
        GridSearch {
            submap,
            cells,
            best,
        }
    }

    /// The overlap of each cell, with one size of voxels.
    fn overlaps(&self, target: &MapSubmap<M>, level: usize, cells: &[GridCell]) -> Vec<f64> {
        let poses = cells.iter().map(|cell| {
            let t_world_query = cell.pose(self.t_odom_query);
            target.t_world_origin.between(&t_world_query)
        });
        let poses: Vec<Pose3> = poses.collect();
        self.matching
            .overlaps(&target.voxelmaps[level], self.source, &poses)
    }
}

/// All multiples of `step` from `-window / 2` to `window / 2`.
fn steps(window: f64, step: f64) -> impl Iterator<Item = f64> {
    let num = (window / 2.0 / step + ROUNDING) as i32;
    (-num..=num).map(move |i| f64::from(i) * step)
}

/// Up to `max_starts` cells that are not close to each other: first the best of each target, then all cells with a
/// score, best first.
fn choose_starts(
    best_cells: impl Iterator<Item = GridCell>,
    searches: &[GridSearch],
    max_starts: usize,
) -> Vec<GridCell> {
    let others = searches.iter().flat_map(|search| &search.cells);
    let mut others: Vec<_> = others.filter(|cell| cell.score.is_some()).collect();
    others.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());

    let mut starts: Vec<GridCell> = Vec::new();
    for cell in best_cells.chain(others.into_iter().copied()) {
        let is_far = |start: &GridCell| {
            let distance = (start.position - cell.position).xy().norm();
            let angle = (start.yaw - cell.yaw).abs();
            distance >= START_DISTANCE - ROUNDING || angle >= START_ANGLE - ROUNDING
        };
        if starts.len() < max_starts && starts.iter().all(is_far) {
            starts.push(cell);
        }
    }
    starts
}
