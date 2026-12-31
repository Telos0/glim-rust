//! Finds a scan in a map without a first guess: branch and bound over x, y and yaw, seen from above.
//!
//! Hess, Kohler, Rapp, Andor: "Real-Time Loop Closure in 2D LIDAR SLAM", ICRA 2016.
//!
//! The map is a grid of cells that are occupied or free. A pose is good if many points of the scan fall
//! into occupied cells. Instead of trying all poses, the search scores whole blocks of them at once:
//!
//! ```text
//! level 2   one block of 4 x 4 poses: at most 80 % of the points can hit
//! level 1   its four blocks of 2 x 2:  at most 75 %, 40 %, 30 %, 10 %
//! level 0   single poses: the real score
//! ```
//!
//! **Why the score of a block is a bound.** Level `l` of the map has cells that are `2^l` times as wide, and a
//! cell is occupied if anything in it is. If the scan moves through all poses of a block of `2^l` x `2^l`,
//! each of its points sweeps a square of that size, which touches at most 2 x 2 cells of level `l`. A point
//! counts for the block if one of them is occupied. So a point that hits at any pose of the block counts,
//! and no pose in the block can have more hits than the block. A block below `min_score` is dropped as a
//! whole, and nothing is lost.
//!
//! The block with the highest bound is always split first. When a single pose is the best of all that is
//! left, no pose elsewhere can be better.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f64::consts::PI;
use std::ops::ControlFlow;
use std::time::Instant;

use nalgebra::Vector2;

/// Points farther from the origin than this many cells are ignored, as those that are not finite.
const MAX_COORD: f64 = 1e7;
/// A scan that covers fewer cells than this says nothing about the place.
const MIN_QUERY_CELLS: usize = 3;
/// Number of evaluations between two calls of the progress callback: some milliseconds.
const PROGRESS_INTERVAL: usize = 1024;

/// Parameters of [`GlobalSearch`].
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalSearchParams {
    /// Width of the cells of the map and step between two positions, in metres.
    pub resolution: f64,
    /// Step between two headings, in radians. Reduced a little if a full turn is not a multiple of it.
    pub yaw_step: f64,
    /// Number of grids, each with cells twice as wide as the one before.
    pub levels: usize,
    /// Refuse a map with more cells than this.
    pub max_grid_cells: usize,
    /// Use at most this many points of a scan.
    pub max_points: usize,
    /// Smallest fraction of the points that has to hit.
    pub min_score: f64,
    /// Stop after this many candidates.
    pub max_candidates: usize,
    /// Two candidates are at least this far apart, in metres,
    pub distinct_distance: f64,
    /// or differ by at least this angle, in radians.
    pub distinct_angle: f64,
    pub budget: Budget,
}

/// How much a search may cost before it is given up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Budget {
    Fixed(Limits),
    /// Grows with the map.
    Auto {
        /// Number of evaluations as a fraction of all poses (cells times headings).
        ratio: f64,
        /// Speed of a slow computer, which gives the time limit,
        evaluations_per_second: f64,
        /// and what is added to it, in seconds.
        time_margin: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// Number of blocks and single poses that are scored.
    pub evaluations: usize,
    /// In seconds.
    pub time: f64,
}

/// A place where the scan fits.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// Position of the scan's origin in the map, in metres.
    pub position: Vector2<f64>,
    /// Heading of the scan in the map, in radians, from -π to π.
    pub yaw: f64,
    /// Fraction of the points that hit.
    pub score: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GlobalSearchResult {
    pub outcome: Outcome,
    /// Number of blocks and single poses that were scored.
    pub evaluations: usize,
    /// Fraction of all poses that are decided: from 0 to 1.
    pub resolved: f64,
    /// In seconds.
    pub elapsed: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// The candidates, best first. Every other pose with at least `min_score` is close to one of them or, if
    /// there are `max_candidates`, not better than the last one.
    Complete(Vec<Candidate>),
    /// The search was not finished. What it found says nothing: an equally good place may be in the part that
    /// was not searched.
    Stopped {
        reason: StopReason,
        unconfirmed: Vec<Candidate>,
    },
    /// The scan covers too few cells to search for it.
    TooFewPoints,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    Evaluations,
    Time,
    /// By the progress callback.
    Cancelled,
}

/// State of a running search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Progress {
    pub evaluations: usize,
    /// Fraction of all poses that are decided: from 0 to 1. Never falls.
    pub resolved: f64,
    /// Number of candidates so far.
    pub candidates: usize,
    /// In seconds.
    pub elapsed: f64,
}

/// The map, prepared for searching scans in it.
pub struct GlobalSearch {
    params: GlobalSearchParams,
    limits: Limits,
    /// Number of headings that are tried.
    num_yaws: usize,
    /// Cell of the map that is (0, 0) in the grids.
    origin: Vector2<i32>,
    /// From the finest to the coarsest.
    grids: Vec<Grid>,
}

/// A map of cells seen from above.
pub struct Grid {
    pub width: i32,
    pub height: i32,
    /// Row by row: x changes fastest.
    pub occupied: Vec<bool>,
}

impl Grid {
    fn new(width: i32, height: i32) -> Self {
        Self {
            width,
            height,
            occupied: vec![false; width as usize * height as usize],
        }
    }

    fn index(&self, x: i32, y: i32) -> usize {
        y as usize * self.width as usize + x as usize
    }

    /// Everything outside of the grid is free.
    fn is_occupied(&self, x: i32, y: i32) -> bool {
        (0..self.width).contains(&x)
            && (0..self.height).contains(&y)
            && self.occupied[self.index(x, y)]
    }

    /// The grid with cells twice as wide.
    fn coarser(&self) -> Self {
        let mut coarse = Self::new((self.width + 1) / 2, (self.height + 1) / 2);
        for (y, row) in self.occupied.chunks_exact(self.width as usize).enumerate() {
            let start = y / 2 * coarse.width as usize;
            for (x, &occupied) in row.iter().enumerate() {
                coarse.occupied[start + x / 2] |= occupied;
            }
        }
        coarse
    }
}

/// A block of `2^level` x `2^level` poses with the same heading.
#[derive(Clone, Copy)]
struct Node {
    /// The pose of the block with the smallest x and y, in cells of the finest grid.
    x: i32,
    y: i32,
    /// Number of the heading.
    yaw: usize,
    level: usize,
    /// No pose of the block has more hits. At level 0 the hits of the pose.
    hits: usize,
}

impl Node {
    fn num_poses(&self) -> u64 {
        1 << (2 * self.level)
    }
}

/// The highest bound comes first, and among equals the smaller block. Which of two equal blocks comes first
/// is left to the heap: it decides the order of equally good candidates.
impl Ord for Node {
    fn cmp(&self, other: &Self) -> Ordering {
        self.hits
            .cmp(&other.hits)
            .then(other.level.cmp(&self.level))
    }
}

impl PartialOrd for Node {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Node {}

/// The cell that contains the point, if it is a usable one.
fn cell(point: &Vector2<f64>, resolution: f64) -> Option<Vector2<i32>> {
    let scaled = point / resolution;
    // False for NaN
    let valid = scaled.iter().all(|x| x.abs() < MAX_COORD);
    valid.then(|| scaled.map(|x| x.floor() as i32))
}

/// Between two angles from -π to π.
pub(crate) fn angle_distance(a: f64, b: f64) -> f64 {
    let distance = (a - b).abs();
    distance.min(2.0 * PI - distance)
}

impl GlobalSearch {
    /// Prepares a map of points seen from above, in metres. `None` if there is no usable point, or the map
    /// has more than `max_grid_cells`.
    pub fn new(params: GlobalSearchParams, map: &[Vector2<f64>]) -> Option<Self> {
        assert!(params.resolution > 0.0, "resolution is not positive");
        assert!(params.yaw_step > 0.0, "yaw_step is not positive");
        assert!((1..=12).contains(&params.levels), "levels is not 1 to 12");
        assert!(params.min_score > 0.0, "min_score is not positive");

        let cells = map.iter().filter_map(|p| cell(p, params.resolution));
        let cells: Vec<_> = cells.collect();
        // One cell more on each side, for the neighbours below
        let origin = cells.iter().copied().reduce(|a, b| a.inf(&b))? - Vector2::new(1, 1);
        let end = cells.iter().copied().reduce(|a, b| a.sup(&b))? + Vector2::new(2, 2);
        let size = end - origin;
        let num_cells = size.x as usize * size.y as usize;
        if num_cells > params.max_grid_cells {
            return None;
        }

        // The neighbours of a cell with a point are occupied, too. This makes up for noise and for the true
        // pose being between two poses of the search.
        let mut finest = Grid::new(size.x, size.y);
        for cell in cells {
            let c = cell - origin;
            for y in c.y - 1..=c.y + 1 {
                let first = finest.index(c.x - 1, y);
                finest.occupied[first..first + 3].fill(true);
            }
        }
        let mut grids = vec![finest];
        for level in 1..params.levels {
            grids.push(grids[level - 1].coarser());
        }

        let num_yaws = (2.0 * PI / params.yaw_step).ceil() as usize;
        let limits = match params.budget {
            Budget::Fixed(limits) => limits,
            Budget::Auto {
                ratio,
                evaluations_per_second,
                time_margin,
            } => {
                let evaluations = (num_cells as f64 * num_yaws as f64 * ratio).ceil();
                Limits {
                    evaluations: evaluations as usize,
                    time: evaluations / evaluations_per_second + time_margin,
                }
            }
        };
        Some(Self {
            params,
            limits,
            num_yaws,
            origin,
            grids,
        })
    }

    /// The map as the search sees it, from the finest grid to the coarsest.
    pub fn grids(&self) -> &[Grid] {
        &self.grids
    }

    /// Position of cell (0, 0) of all grids in the map, in cells of the finest one.
    pub fn origin(&self) -> Vector2<i32> {
        self.origin
    }

    /// Number of headings that are tried.
    pub fn num_yaws(&self) -> usize {
        self.num_yaws
    }

    /// The budget of each search.
    pub fn limits(&self) -> Limits {
        self.limits
    }

    /// Searches the map for a scan: points seen from above, in metres, in a frame with a vertical z axis.
    ///
    /// Only poses within the grid are searched. `progress` is called every few milliseconds and can cancel
    /// the search.
    pub fn search(
        &self,
        scan: &[Vector2<f64>],
        progress: impl FnMut(&Progress) -> ControlFlow<()>,
    ) -> GlobalSearchResult {
        let start = Instant::now();
        let points = self.sample(scan);
        if points.is_empty() {
            return GlobalSearchResult {
                outcome: Outcome::TooFewPoints,
                evaluations: 0,
                resolved: 0.0,
                elapsed: start.elapsed().as_secs_f64(),
            };
        }

        let num_blocks = |size: i32| (size as u64).div_ceil(1 << (self.grids.len() - 1));
        let [blocks_x, blocks_y] = [self.grids[0].width, self.grids[0].height].map(num_blocks);
        let poses_per_block = 1 << (2 * (self.grids.len() - 1));
        let num_poses = self.num_yaws as u64 * blocks_x * blocks_y * poses_per_block;
        let mut run = Run {
            map: self,
            start,
            min_hits: (self.params.min_score * points.len() as f64).ceil() as usize,
            num_points: points.len(),
            rotated: (0..self.num_yaws)
                .map(|yaw| self.rotate(&points, self.yaw(yaw)))
                .collect(),
            queue: BinaryHeap::new(),
            candidates: Vec::new(),
            evaluations: 0,
            num_poses,
            unresolved: num_poses,
            progress,
        };
        let stopped = run.run();
        GlobalSearchResult {
            evaluations: run.evaluations,
            resolved: run.resolved(),
            elapsed: start.elapsed().as_secs_f64(),
            outcome: match stopped {
                Ok(()) => Outcome::Complete(run.candidates),
                Err(reason) => Outcome::Stopped {
                    reason,
                    unconfirmed: run.candidates,
                },
            },
        }
    }

    /// Centres of the cells with a point, or an even choice of `max_points` of them. Empty if there are too
    /// few.
    fn sample(&self, scan: &[Vector2<f64>]) -> Vec<Vector2<f64>> {
        let resolution = self.params.resolution;
        let cells = scan.iter().filter_map(|p| cell(p, resolution));
        let mut cells: Vec<_> = cells.map(|c| (c.x, c.y)).collect();
        cells.sort_unstable();
        cells.dedup();
        if cells.len() < MIN_QUERY_CELLS {
            return Vec::new();
        }
        let count = cells.len().min(self.params.max_points);
        (0..count)
            .map(|i| {
                let (x, y) = cells[i * cells.len() / count];
                Vector2::new(f64::from(x) + 0.5, f64::from(y) + 0.5) * resolution
            })
            .collect()
    }

    /// Cells of the points of a scan that is at the origin with the given heading.
    ///
    /// Moving the scan by whole cells moves these by the same number, so one rotation is enough for all
    /// positions.
    fn rotate(&self, points: &[Vector2<f64>], yaw: f64) -> Vec<Vector2<i32>> {
        let (c, s) = (yaw.cos(), yaw.sin());
        let to_cell = |x: f64| (x / self.params.resolution).floor() as i32;
        points
            .iter()
            .map(|p| Vector2::new(to_cell(c * p.x - s * p.y), to_cell(s * p.x + c * p.y)))
            .collect()
    }

    /// The heading with the given number, in radians.
    fn yaw(&self, number: usize) -> f64 {
        -PI + number as f64 * (2.0 * PI / self.num_yaws as f64)
    }

    /// The position with the given cell of the finest grid, in metres.
    fn position(&self, x: i32, y: i32) -> Vector2<f64> {
        (self.origin + Vector2::new(x, y)).cast() * self.params.resolution
    }

    /// Number of points that hit at the best pose of the block, or more. Exact at level 0.
    fn hits(&self, node: &Node, rotated: &[Vector2<i32>]) -> usize {
        let grid = &self.grids[node.level];
        let reach = (1 << node.level) - 1;
        let hits = rotated.iter().filter(|q| {
            // The cells of this level that the point can reach. The shift rounds down, also below zero.
            let (x, y) = (q.x + node.x, q.y + node.y);
            let (x0, x1) = (x >> node.level, (x + reach) >> node.level);
            let (y0, y1) = (y >> node.level, (y + reach) >> node.level);
            grid.is_occupied(x0, y0)
                || grid.is_occupied(x1, y0)
                || grid.is_occupied(x0, y1)
                || grid.is_occupied(x1, y1)
        });
        hits.count()
    }
}

/// One search.
struct Run<'a, F> {
    map: &'a GlobalSearch,
    start: Instant,
    /// Cells of the scan's points for each heading.
    rotated: Vec<Vec<Vector2<i32>>>,
    num_points: usize,
    min_hits: usize,
    /// Blocks that can still have a good pose.
    queue: BinaryHeap<Node>,
    candidates: Vec<Candidate>,
    evaluations: usize,
    num_poses: u64,
    /// Number of poses in the queue or not looked at yet.
    unresolved: u64,
    progress: F,
}

impl<F: FnMut(&Progress) -> ControlFlow<()>> Run<'_, F> {
    fn run(&mut self) -> Result<(), StopReason> {
        let map = self.map;
        let [width, height] = [map.grids[0].width, map.grids[0].height];
        let top = map.grids.len() - 1;
        for yaw in 0..self.rotated.len() {
            for y in (0..height).step_by(1 << top) {
                for x in (0..width).step_by(1 << top) {
                    self.evaluate(x, y, yaw, top)?;
                }
            }
        }

        while !self.queue.is_empty() {
            self.check_limits()?;
            let node = self.queue.pop().unwrap();
            if self.is_near_candidate(&node) {
                self.unresolved -= node.num_poses();
                continue;
            }
            if node.level == 0 {
                self.unresolved -= node.num_poses();
                self.candidates.push(Candidate {
                    position: map.position(node.x, node.y),
                    yaw: map.yaw(node.yaw),
                    score: node.hits as f64 / self.num_points as f64,
                });
                if self.candidates.len() >= map.params.max_candidates {
                    // Nothing in the queue is better.
                    self.unresolved = 0;
                    return Ok(());
                }
                continue;
            }
            let half = 1 << (node.level - 1);
            for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                let child = Node {
                    x: node.x + dx,
                    y: node.y + dy,
                    level: node.level - 1,
                    ..node
                };
                if child.x >= width || child.y >= height || self.is_near_candidate(&child) {
                    self.unresolved -= child.num_poses();
                } else {
                    self.evaluate(child.x, child.y, child.yaw, child.level)?;
                }
            }
        }
        Ok(())
    }

    /// Scores a block and keeps it if it can have a good pose.
    fn evaluate(&mut self, x: i32, y: i32, yaw: usize, level: usize) -> Result<(), StopReason> {
        self.check_limits()?;
        let mut node = Node {
            x,
            y,
            yaw,
            level,
            hits: 0,
        };
        node.hits = self.map.hits(&node, &self.rotated[yaw]);
        self.evaluations += 1;
        if node.hits >= self.min_hits {
            self.queue.push(node);
        } else {
            self.unresolved -= node.num_poses();
        }

        if self.evaluations.is_multiple_of(PROGRESS_INTERVAL) {
            let progress = Progress {
                evaluations: self.evaluations,
                resolved: self.resolved(),
                candidates: self.candidates.len(),
                elapsed: self.start.elapsed().as_secs_f64(),
            };
            if (self.progress)(&progress).is_break() {
                return Err(StopReason::Cancelled);
            }
        }
        Ok(())
    }

    fn check_limits(&self) -> Result<(), StopReason> {
        if self.evaluations >= self.map.limits.evaluations {
            Err(StopReason::Evaluations)
        } else if self.start.elapsed().as_secs_f64() >= self.map.limits.time {
            Err(StopReason::Time)
        } else {
            Ok(())
        }
    }

    /// Whether all poses of the block are too close to a candidate to be another one.
    fn is_near_candidate(&self, node: &Node) -> bool {
        let params = &self.map.params;
        let reach = f64::from((1 << node.level) - 1) * params.resolution;
        let low = self.map.position(node.x, node.y);
        let high = low.add_scalar(reach);
        let yaw = self.map.yaw(node.yaw);
        self.candidates.iter().any(|c| {
            let farthest = (low - c.position).abs().sup(&(high - c.position).abs());
            angle_distance(c.yaw, yaw) < params.distinct_angle
                && farthest.norm() < params.distinct_distance
        })
    }

    fn resolved(&self) -> f64 {
        1.0 - self.unresolved as f64 / self.num_poses as f64
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use glim_points::Rng;
    use nalgebra::Rotation2;

    use super::*;

    fn params() -> GlobalSearchParams {
        GlobalSearchParams {
            resolution: 0.25,
            yaw_step: 6f64.to_radians(),
            levels: 5,
            max_grid_cells: 1_000_000,
            max_points: 500,
            min_score: 0.7,
            max_candidates: 5,
            distinct_distance: 1.5,
            distinct_angle: 0.5,
            budget: Budget::Fixed(Limits {
                evaluations: usize::MAX,
                time: f64::INFINITY,
            }),
        }
    }

    fn run(search: &GlobalSearch, scan: &[Vector2<f64>]) -> GlobalSearchResult {
        search.search(scan, |_| ControlFlow::Continue(()))
    }

    fn complete(result: GlobalSearchResult) -> Vec<Candidate> {
        match result.outcome {
            Outcome::Complete(candidates) => candidates,
            other => panic!("not complete: {other:?}"),
        }
    }

    /// Points on the walls of a room of 13 x 9 m with a niche and a pillar. No other pose looks the same.
    fn room() -> Vec<Vector2<f64>> {
        let corners = [
            [-5.0, -4.0],
            [8.0, -4.0],
            [8.0, 5.0],
            [3.0, 5.0],
            [3.0, 3.0],
            [-5.0, 3.0],
            [-5.0, -4.0],
        ];
        let mut points = Vec::new();
        for wall in corners.windows(2) {
            let [a, b] = [wall[0], wall[1]].map(Vector2::from);
            let count = ((b - a).norm() / 0.1) as usize;
            points.extend((0..count).map(|i| a + (b - a) * (i as f64 / count as f64)));
        }
        let pillar = |i| {
            let angle = f64::from(i) * PI / 15.0;
            Vector2::new(5.0 + 0.5 * angle.cos(), -1.5 + 0.5 * angle.sin())
        };
        points.extend((0..30).map(pillar));
        points
    }

    /// Points of the map as a scanner at the given pose sees them.
    fn seen_from(map: &[Vector2<f64>], position: Vector2<f64>, yaw: f64) -> Vec<Vector2<f64>> {
        let to_scan = Rotation2::new(-yaw);
        map.iter().map(|p| to_scan * (p - position)).collect()
    }

    fn is_at(candidate: &Candidate, position: Vector2<f64>, yaw: f64) -> bool {
        (candidate.position - position).norm() < 0.5 && angle_distance(candidate.yaw, yaw) < 0.1
    }

    /// A map of random points, and a scan of which three quarters fit somewhere and the rest is random.
    fn random_case(seed: u32) -> (Vec<Vector2<f64>>, Vec<Vector2<f64>>) {
        let mut rng = Rng::new(seed);
        let mut point = |size: [f64; 2]| {
            let mut coord = |size: f64| (f64::from(rng.next_u32()) / 2f64.powi(32) - 0.5) * size;
            Vector2::new(coord(size[0]), coord(size[1]))
        };
        let map: Vec<_> = (0..40).map(|_| point([10.0, 7.0])).collect();
        let position = point([6.0, 4.0]);
        let yaw = point([2.0 * PI, 0.0]).x;
        let mut scan = seen_from(&map[..30], position, yaw);
        scan.extend((0..10).map(|_| point([8.0, 8.0])));
        (map, scan)
    }

    /// Hits of all poses in the grid, in the order yaw, y, x. Counted without the grids: a point hits if a
    /// point of the map is in the same cell or a neighbouring one.
    fn hits_of_all_poses(
        search: &GlobalSearch,
        map: &[Vector2<f64>],
        points: &[Vector2<f64>],
    ) -> Vec<usize> {
        let mut hit_cells = HashSet::new();
        for point in map {
            let cell = cell(point, search.params.resolution).unwrap();
            for (x, y) in (-1..=1).flat_map(|x| (-1..=1).map(move |y| (x, y))) {
                hit_cells.insert(cell + Vector2::new(x, y));
            }
        }
        let mut hits = Vec::new();
        for yaw in 0..search.num_yaws() {
            let rotated = search.rotate(points, search.yaw(yaw));
            for y in 0..search.grids[0].height {
                for x in 0..search.grids[0].width {
                    let shift = search.origin + Vector2::new(x, y);
                    let hit = rotated.iter().filter(|&q| hit_cells.contains(&(q + shift)));
                    hits.push(hit.count());
                }
            }
        }
        hits
    }

    #[test]
    fn bounds_are_upper_bounds() {
        for seed in 0..4 {
            let (map, scan) = random_case(seed);
            let search = GlobalSearch::new(params(), &map).unwrap();
            let points = search.sample(&scan);
            let [width, height] = [search.grids[0].width, search.grids[0].height];
            let all = hits_of_all_poses(&search, &map, &points);
            let mut dropped = 0;
            for yaw in 0..search.num_yaws() {
                let rotated = search.rotate(&points, search.yaw(yaw));
                for level in 0..search.grids.len() {
                    let size = 1 << level;
                    for y in (0..height).step_by(size) {
                        for x in (0..width).step_by(size) {
                            let node = Node {
                                x,
                                y,
                                yaw,
                                level,
                                hits: 0,
                            };
                            let bound = search.hits(&node, &rotated);
                            let mut best = 0;
                            for y in y..height.min(y + size as i32) {
                                let row = (yaw * height as usize + y as usize) * width as usize;
                                let end = width.min(x + size as i32);
                                let row = &all[row + x as usize..row + end as usize];
                                best = best.max(*row.iter().max().unwrap());
                            }
                            assert!(bound >= best, "seed {seed}, level {level}");
                            if level == 0 {
                                assert_eq!(bound, best, "seed {seed}");
                            } else if bound < points.len() / 2 {
                                dropped += 1;
                            }
                        }
                    }
                }
            }
            // A bound that is always high would pass, too.
            assert!(dropped > 1000, "seed {seed}: {dropped}");
        }
    }

    /// Every candidate is the best of all poses that are not close to an earlier one, and nothing is left at
    /// the end.
    #[test]
    fn same_as_trying_all_poses() {
        let mut lists_full = 0;
        for seed in 0..12 {
            let (map, scan) = random_case(seed);
            let params = GlobalSearchParams {
                levels: 1 + seed as usize % 6,
                min_score: 0.4,
                max_candidates: 8,
                yaw_step: 0.2,
                ..params()
            };
            let search = GlobalSearch::new(params.clone(), &map).unwrap();
            let points = search.sample(&scan);
            let min_hits = (params.min_score * points.len() as f64).ceil() as usize;

            let mut poses = Vec::new();
            let mut hits = hits_of_all_poses(&search, &map, &points).into_iter();
            for yaw in 0..search.num_yaws() {
                for y in 0..search.grids[0].height {
                    for x in 0..search.grids[0].width {
                        poses.push(Candidate {
                            position: search.position(x, y),
                            yaw: search.yaw(yaw),
                            score: hits.next().unwrap() as f64 / points.len() as f64,
                        });
                    }
                }
            }
            poses.retain(|pose| pose.score >= min_hits as f64 / points.len() as f64);
            assert!(!poses.is_empty(), "seed {seed}");

            let result = run(&search, &scan);
            assert_eq!(result.resolved, 1.0);
            let candidates = complete(result);
            for candidate in &candidates {
                let best = poses.iter().map(|pose| pose.score).fold(0.0, f64::max);
                assert_eq!(candidate.score, best, "seed {seed}");
                assert!(poses.contains(candidate), "seed {seed}");
                poses.retain(|pose| {
                    (pose.position - candidate.position).norm() >= params.distinct_distance
                        || angle_distance(pose.yaw, candidate.yaw) >= params.distinct_angle
                });
            }
            if candidates.len() == params.max_candidates {
                lists_full += 1;
            } else {
                assert!(poses.is_empty(), "seed {seed}: {} left", poses.len());
            }
        }
        // Both ways to end were tested.
        assert!((1..12).contains(&lists_full), "{lists_full}");
    }

    #[test]
    fn angles_wrap_around() {
        assert_eq!(angle_distance(-0.5, 1.0), 1.5);
        let across = angle_distance(PI - 0.1, -PI + 0.2);
        assert!((across - 0.3).abs() < 1e-15, "{across}");
    }

    #[test]
    fn finds_the_scan() {
        let map = room();
        let search = GlobalSearch::new(params(), &map).unwrap();
        for (position, yaw) in [([-1.8, 1.3], 2.2), ([6.0, 2.0], -0.4), ([0.0, -3.0], -3.1)] {
            let scan = seen_from(&map, position.into(), yaw);
            let best = &complete(run(&search, &scan))[0];
            assert!(is_at(best, position.into(), yaw), "{best:?}");
            assert!(best.score > 0.95, "{best:?}");
        }
    }

    #[test]
    fn finds_both_of_two_equal_rooms() {
        let distance = Vector2::new(25.0, 0.0);
        let mut map = room();
        map.extend(room().iter().map(|p| p + distance));
        let position = Vector2::new(-1.8, 1.3);
        let scan = seen_from(&room(), position, 2.2);

        let search = GlobalSearch::new(params(), &map).unwrap();
        let candidates = complete(run(&search, &scan));
        for position in [position, position + distance] {
            assert!(candidates[..2].iter().any(|c| is_at(c, position, 2.2)));
        }
    }

    #[test]
    fn stops_at_the_limits() {
        let map = room();
        let scan = seen_from(&map, Vector2::new(-1.8, 1.3), 2.2);
        let stopped = |evaluations, time| {
            let limits = Limits { evaluations, time };
            let budget = Budget::Fixed(limits);
            let search = GlobalSearch::new(GlobalSearchParams { budget, ..params() }, &map);
            run(&search.unwrap(), &scan)
        };
        let full = stopped(usize::MAX, f64::INFINITY);
        assert!(matches!(full.outcome, Outcome::Complete(_)));

        // One evaluation less than needed
        let result = stopped(full.evaluations - 1, f64::INFINITY);
        assert_eq!(result.evaluations, full.evaluations - 1);
        assert!(result.resolved < 1.0);
        assert!(matches!(
            result.outcome,
            Outcome::Stopped {
                reason: StopReason::Evaluations,
                ..
            }
        ));

        let result = stopped(usize::MAX, 0.0);
        assert_eq!(result.evaluations, 0);
        assert!(matches!(
            result.outcome,
            Outcome::Stopped {
                reason: StopReason::Time,
                ..
            }
        ));
    }

    #[test]
    fn budget_grows_with_the_map() {
        let budget = Budget::Auto {
            ratio: 0.25,
            evaluations_per_second: 1000.0,
            time_margin: 3.0,
        };
        let map = [Vector2::new(0.1, 0.1), Vector2::new(5.1, 2.6)];
        let search = GlobalSearch::new(GlobalSearchParams { budget, ..params() }, &map).unwrap();
        // 21 x 11 cells between the points, 60 headings
        let evaluations = 23 * 13 * 60 / 4;
        let time = 3.0 + evaluations as f64 / 1000.0;
        assert_eq!(search.limits(), Limits { evaluations, time });
    }

    #[test]
    fn progress_and_cancelling() {
        let map = room();
        let scan = seen_from(&map, Vector2::new(-1.8, 1.3), 2.2);
        // With few levels the search takes longer.
        let params = GlobalSearchParams {
            levels: 2,
            ..params()
        };
        let search = GlobalSearch::new(params, &map).unwrap();
        let mut reports = Vec::new();
        let result = search.search(&scan, |progress| {
            reports.push(*progress);
            ControlFlow::Continue(())
        });
        assert_eq!(reports.len(), result.evaluations / PROGRESS_INTERVAL);
        assert!(reports.len() > 2);
        assert!(reports.is_sorted_by(|a, b| {
            a.evaluations < b.evaluations
                && a.resolved <= b.resolved
                && a.candidates <= b.candidates
                && a.elapsed <= b.elapsed
        }));

        let result = search.search(&scan, |_| ControlFlow::Break(()));
        assert_eq!(result.evaluations, PROGRESS_INTERVAL);
        assert!(matches!(
            result.outcome,
            Outcome::Stopped {
                reason: StopReason::Cancelled,
                ..
            }
        ));
    }

    #[test]
    fn unusable_input() {
        let nan = Vector2::new(f64::NAN, 0.0);
        let far = Vector2::new(1e9, 0.0);
        assert!(GlobalSearch::new(params(), &[]).is_none());
        assert!(GlobalSearch::new(params(), &[nan, far]).is_none());
        let apart = [Vector2::new(-1e4, 0.0), Vector2::new(1e4, 1e4)];
        assert!(GlobalSearch::new(params(), &apart).is_none());

        // Such points change nothing if there are others.
        let mut map = room();
        let mut scan = seen_from(&map, Vector2::new(-1.8, 1.3), 2.2);
        let expected = complete(run(&GlobalSearch::new(params(), &map).unwrap(), &scan));
        map.extend([nan, far]);
        scan.extend([nan, far]);
        let search = GlobalSearch::new(params(), &map).unwrap();
        assert_eq!(complete(run(&search, &scan)), expected);

        // Three points, but only two cells
        let few = [[0.1, 0.1], [0.11, 0.1], [2.0, 2.0]].map(Vector2::from);
        assert_eq!(run(&search, &few).outcome, Outcome::TooFewPoints);
    }
}
