// Derived from glim, MIT License.
// Copyright (c) 2024 koide3

use std::fmt::{Display, Formatter};
use std::io;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use glim_lie::Pose3;
use glim_mapping::{CloudMatching, SubMap};

use crate::global_initialization::{GlobalInitializationFailure, initialize_globally};
use crate::localizer::Localizer;
use crate::map::{MapSubmap, load_map};
use crate::map_matching::{MapDecision, MapMatch, match_to_map};
use crate::params::LocalizationParams;
use crate::relocalization::{RelocalizationFailure, relocalize};

/// The robot only counts as lost if this many submaps in a row were not found in the map. A single one says little: a crowd
/// or a door is enough.
const MIN_UNMATCHED_SUBMAPS: usize = 2;

/// Finds the robot in a finished map, and follows it.
///
/// Scans, submaps and clicks go in, in the order of time. Each submap and each click gives a [`Report`]:
///
/// - **a click** ([`Self::relocalize`]) comes with a submap that was closed for it. [`relocalize`](crate::relocalize) searches
///   it around the click.
/// - **an attempt without a click** ([`Self::start`]) searches the whole map, with [`initialize_globally`].
/// - **any other submap** ([`Self::insert_submap`]) corrects the drift since the last one, with [`match_to_map`].
///
/// If a search fails, everything stays as it was.
///
/// # Is the pose still right?
///
/// Corrections fail for harmless reasons, for example outside of the map, and the pose stays good for a while: the odometry
/// drifts by about 1 % of the way. But if the pose is wrong by more than the matching can correct, all of them fail from then
/// on, and nothing brings the robot back. [`LocalizationState`] tells the two apart by the distance without a correction. It
/// only reports, and changes nothing.
pub struct Localization<M: CloudMatching> {
    matching: M,
    params: LocalizationParams,
    map: Vec<MapSubmap<M>>,
    localizer: Localizer,
    state: LocalizationState,
    /// Number of submaps since the last one that was found in the map
    num_unmatched: usize,
    /// Stamp and `T_odom_imu` at the end of the last submap
    last_end: Option<(f64, Pose3)>,
    last_scan: Option<f64>,
}

/// Where the user thinks that the robot is.
#[derive(Debug, Clone, PartialEq)]
pub struct Click {
    pub t_map_imu: Pose3,
    /// Of the latest scan at the moment of the click
    pub t_odom_imu: Pose3,
    /// Height of the floor in the map at the click, m. Only needed if several storeys look the same, see
    /// [`relocalize`](crate::relocalize).
    pub floor_height: Option<f64>,
}

/// Whether the pose in the map can be trusted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LocalizationState {
    /// There is no pose in the map yet.
    NotLocated,
    /// The last submap was found in the map.
    Tracking,
    /// The last submap was not found in the map. The pose comes from the odometry since the last one that was. `distance` is
    /// the way since then, m, and `time` in seconds.
    DeadReckoning { distance: f64, time: f64 },
    /// The same for two submaps or more and at least [`LocalizationParams::max_unmatched_distance`]. The pose is probably
    /// wrong, or the robot is far outside of the map. It needs a click.
    Lost { distance: f64, time: f64 },
}

/// What has become of a submap or a click.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// The latest scan of the odometry. [`Self::t_map_odom`] holds for all scans after it. `None` if there was none.
    pub stamp: Option<f64>,
    pub decision: Decision,
    /// The submap of the map that it was compared with, see [`MapSubmap::id`].
    pub target: Option<usize>,
    /// The fraction of its points that are in occupied voxels of the map, with the finest voxels. A high one does not say
    /// that the pose is right, see [`SubmapRefusal::PullTooFar`].
    pub overlap: Option<f64>,
    /// How far the alignment has moved it, m: from the predicted pose, or from the click.
    pub pull: Option<f64>,
    pub state: LocalizationState,
    /// `t_map_odom * t_odom_imu` is the pose in the map. `None` if it is not known yet.
    pub t_map_odom: Option<Pose3>,
    /// How long it took.
    pub duration: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Decision {
    /// A submap, but nobody knows yet where to look for it.
    NotLocated,
    /// A submap. `Ok`: its pose in the map corrects the drift.
    Submap(Result<(), SubmapRefusal>),
    Click(Result<(), ClickRefusal>),
    /// An attempt without a click
    Start(Result<(), GlobalInitializationFailure>),
}

/// Why a submap does not correct the pose, see [`MapDecision`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmapRefusal {
    NoCandidate,
    OverlapTooLow,
    /// It fits, but somewhere else. The overlap can be high then.
    PullTooFar,
    /// It is older than the last one, see [`Localizer::insert_submap`].
    Old,
}

/// Why a click has changed nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClickRefusal {
    /// The odometry has not given a pose yet. It may still initialize, or there is no data.
    NoOdometry,
    /// There was another click before the search began.
    Replaced,
    /// There was no scan with points to search with.
    NoPoints,
    Search(RelocalizationFailure),
}

impl<M: CloudMatching> Localization<M> {
    /// Reads a map, see [`load_map`].
    ///
    /// # Errors
    /// If this is not a map, or has no points.
    pub fn open(matching: M, params: LocalizationParams, map: &Path) -> io::Result<Self> {
        let map = load_map(&matching, map, &params.resolutions)?;
        Ok(Self::new(matching, params, map))
    }

    pub fn new(matching: M, params: LocalizationParams, map: Vec<MapSubmap<M>>) -> Self {
        Self {
            matching,
            params,
            map,
            localizer: Localizer::default(),
            state: LocalizationState::NotLocated,
            num_unmatched: 0,
            last_end: None,
            last_scan: None,
        }
    }

    pub fn map(&self) -> &[MapSubmap<M>] {
        &self.map
    }

    /// See [`Localizer::insert_odometry`].
    pub fn insert_odometry(&mut self, stamp: f64, t_odom_imu: Pose3) {
        self.last_scan = Some(stamp);
        self.localizer.insert_odometry(stamp, t_odom_imu);
    }

    /// Goes on with the next submap. There has to be a scan before the first one.
    pub fn insert_submap(&mut self, submap: &SubMap) -> Report {
        let start = Instant::now();
        let Self {
            matching,
            params,
            map,
            ..
        } = self;
        let result = self.localizer.insert_submap(submap, |t_map_origin| {
            if submap.cloud.points.is_empty() {
                return MapMatch {
                    candidates: Vec::new(),
                    decision: MapDecision::NoCandidate,
                };
            }
            let cloud = Arc::new(matching.cloud(&submap.cloud));
            let t_odom_origin = &submap.t_world_origin;
            match_to_map(
                matching,
                map,
                &cloud,
                t_map_origin,
                t_odom_origin,
                &params.matching,
            )
        });
        let Some(localized) = result else {
            return self.report(Decision::Submap(Err(SubmapRefusal::Old)), start);
        };
        let way = self.way_to_the_end_of(submap);
        let Some(map_match) = localized.map_match else {
            return self.report(Decision::NotLocated, start);
        };

        let (result, registration) = match map_match.decision {
            MapDecision::Accepted(r) => (Ok(()), Some(r)),
            MapDecision::NoCandidate => (Err(SubmapRefusal::NoCandidate), None),
            MapDecision::OverlapTooLow(r) => (Err(SubmapRefusal::OverlapTooLow), Some(r)),
            MapDecision::PullTooFar(r) => (Err(SubmapRefusal::PullTooFar), Some(r)),
        };
        if result.is_ok() {
            self.found();
        } else {
            self.not_found(way);
        }
        let report = self.report(Decision::Submap(result), start);
        match registration {
            Some(r) => Report {
                target: Some(self.map[r.target].id),
                overlap: Some(r.overlap),
                pull: Some(r.pull.norm()),
                ..report
            },
            None => report,
        }
    }

    /// Searches the robot around a click. If it is not there, the submap is used like any other, and has a report of its own.
    ///
    /// The next submap must not have the frames of this one, or it is ignored as an old one.
    pub fn relocalize(&mut self, click: &Click, submap: &SubMap) -> Vec<Report> {
        let start = Instant::now();
        if submap.cloud.points.is_empty() {
            let refused = self.refuse(ClickRefusal::NoPoints);
            return vec![refused, self.insert_submap(submap)];
        }
        let t_odom_origin = &submap.t_world_origin;
        let guess = click
            .t_map_imu
            .compose(&click.t_odom_imu.between(t_odom_origin));
        let found = relocalize(
            &self.matching,
            &self.map,
            &self.params.relocalization,
            &submap.cloud,
            t_odom_origin,
            click,
        );
        if let Ok(t_map_origin) = &found.t_world_query {
            self.localizer.relocalize(submap, t_map_origin);
            self.way_to_the_end_of(submap);
            self.found();
        }
        let result = found.t_world_query.map_err(ClickRefusal::Search);
        let pull = result.map(|pose| (pose.translation - guess.translation).norm());
        let report = Report {
            target: found
                .results
                .get(found.chosen)
                .map(|result| self.map[result.targets[0]].id),
            overlap: (!found.results.is_empty()).then_some(found.overlap),
            pull: pull.ok(),
            ..self.report(Decision::Click(result.map(|_| ())), start)
        };
        match result {
            Ok(_) => vec![report],
            Err(_) => vec![report, self.insert_submap(submap)],
        }
    }

    /// The report about a click that did not get as far as [`Self::relocalize`].
    pub fn refuse(&self, reason: ClickRefusal) -> Report {
        self.report(Decision::Click(Err(reason)), Instant::now())
    }

    /// Searches the robot in the whole map, as long as `go_on` says so. It is called every few milliseconds.
    ///
    /// `submap` is not complete yet, and has to come again with more frames. Returns `None` and does nothing if the robot was
    /// found already.
    pub fn start(&mut self, submap: &SubMap, mut go_on: impl FnMut() -> bool) -> Option<Report> {
        if self.localizer.is_located() {
            return None;
        }
        let start = Instant::now();
        let found = initialize_globally(
            &self.matching,
            &self.map,
            &self.params.initialization,
            &submap.cloud,
            &submap.t_world_origin,
            |_| match go_on() {
                true => ControlFlow::Continue(()),
                false => ControlFlow::Break(()),
            },
        );
        if let Ok(t_map_origin) = &found.t_world_query {
            self.localizer.relocalize_unfinished(submap, t_map_origin);
            self.way_to_the_end_of(submap);
            self.found();
        }
        let is_best = |pose: &Pose3| found.t_world_query.as_ref() == Ok(pose);
        let mut checks = found.checks.iter();
        let best = checks.find(|check| check.t_world_query.as_ref().is_some_and(is_best));
        Some(Report {
            target: best.and_then(|check| Some(self.map[check.target?].id)),
            overlap: (found.overlap > 0.0).then_some(found.overlap),
            ..self.report(Decision::Start(found.t_world_query.map(|_| ())), start)
        })
    }

    fn report(&self, decision: Decision, start: Instant) -> Report {
        let is_located = self.localizer.is_located();
        Report {
            stamp: self.last_scan,
            decision,
            target: None,
            overlap: None,
            pull: None,
            state: self.state,
            t_map_odom: is_located.then(|| *self.localizer.t_map_odom()),
            duration: start.elapsed(),
        }
    }

    /// Distance, m, and time from the end of the last submap to the end of this one.
    fn way_to_the_end_of(&mut self, submap: &SubMap) -> (f64, f64) {
        let first = &submap.odom_frames[0];
        let (begin, mut last) = self.last_end.unwrap_or((first.stamp, first.t_world_imu));
        let mut distance = 0.0;
        // After `Self::start`, the next submap begins before the end of the last one.
        for frame in submap
            .odom_frames
            .iter()
            .filter(|frame| frame.stamp > begin)
        {
            distance += (frame.t_world_imu.translation - last.translation).norm();
            last = frame.t_world_imu;
        }
        let end = submap.odom_frames[submap.odom_frames.len() - 1].stamp;
        self.last_end = Some((end, last));
        (distance, end - begin)
    }

    fn found(&mut self) {
        self.num_unmatched = 0;
        self.state = LocalizationState::Tracking;
    }

    fn not_found(&mut self, way: (f64, f64)) {
        self.num_unmatched += 1;
        let (distance, time) = match self.state {
            LocalizationState::DeadReckoning { distance, time }
            | LocalizationState::Lost { distance, time } => (distance + way.0, time + way.1),
            _ => way,
        };
        let is_lost = self.num_unmatched >= MIN_UNMATCHED_SUBMAPS
            && distance >= self.params.max_unmatched_distance;
        self.state = if is_lost {
            LocalizationState::Lost { distance, time }
        } else {
            LocalizationState::DeadReckoning { distance, time }
        };
    }
}

impl Decision {
    /// Whether there is a new pose in the map.
    pub fn is_accepted(&self) -> bool {
        matches!(
            self,
            Self::Submap(Ok(())) | Self::Click(Ok(())) | Self::Start(Ok(()))
        )
    }
}

impl Display for LocalizationState {
    fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
        match self {
            Self::NotLocated => write!(f, "not located"),
            Self::Tracking => write!(f, "tracking"),
            Self::DeadReckoning { distance, time } => {
                write!(f, "dead reckoning for {distance:.1} m, {time:.1} s")
            }
            Self::Lost { distance, time } => write!(f, "lost for {distance:.1} m, {time:.1} s"),
        }
    }
}

impl Display for Decision {
    fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
        let search = |failure: &RelocalizationFailure| match failure {
            RelocalizationFailure::NoSubmapNearby => {
                "the mapping did not come near it, or not on this floor"
            }
            RelocalizationFailure::NoCandidate => "nothing around it fits",
            RelocalizationFailure::LowOverlap => "overlap too low",
            RelocalizationFailure::AmbiguousHeight => {
                "fits at several heights, the floor has to be given"
            }
        };
        match self {
            Self::NotLocated => write!(f, "submap: waiting for a first pose"),
            Self::Submap(Ok(())) => write!(f, "submap: accepted"),
            Self::Submap(Err(reason)) => {
                let reason = match reason {
                    SubmapRefusal::NoCandidate => "no part of the map overlaps enough",
                    SubmapRefusal::OverlapTooLow => "overlap too low",
                    SubmapRefusal::PullTooFar => "too far from the prediction",
                    SubmapRefusal::Old => "older than the last one",
                };
                write!(f, "submap: refused, {reason}")
            }
            Self::Click(Ok(())) => write!(f, "click: accepted"),
            Self::Click(Err(reason)) => {
                let reason = match reason {
                    ClickRefusal::NoOdometry => "the odometry has no pose yet",
                    ClickRefusal::Replaced => "replaced by a newer one",
                    ClickRefusal::NoPoints => "no scan with points",
                    ClickRefusal::Search(failure) => search(failure),
                };
                write!(f, "click: refused, {reason}")
            }
            Self::Start(Ok(())) => write!(f, "automatic start: accepted"),
            Self::Start(Err(reason)) => write!(f, "automatic start: refused, {reason:?}"),
        }
    }
}

impl Display for Report {
    fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
        write!(f, "{}", self.decision)?;
        if let Some(target) = self.target {
            write!(f, ", map {target}")?;
        }
        if let Some(overlap) = self.overlap {
            write!(f, ", overlap {overlap:.3}")?;
        }
        if let Some(pull) = self.pull {
            write!(f, ", pull {pull:.2} m")?;
        }
        write!(
            f,
            ", {:.0} ms. State: {}",
            self.duration.as_secs_f64() * 1e3,
            self.state
        )
    }
}
