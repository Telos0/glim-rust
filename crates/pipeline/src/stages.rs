// Derived from glim (async_odometry_estimation.cpp, async_sub_mapping.cpp, async_global_mapping.cpp),
// MIT License. Copyright (c) 2024 koide3

//! What the three threads do with each message, without the threads.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use glim_config::GlobalConfig;
use glim_imu::ImuSample;
use glim_lie::Pose3;
use glim_localization::{Click, ClickRefusal};
use glim_mapping::SubMap;
use glim_odometry::EstimationFrame;
use glim_preprocess::PreprocessedFrame;

use crate::live::Live;
use crate::modules::{
    Disabled, GlobalMapping, Localization, Odometry, SubMapping, open_global_mapping,
    open_localization, open_odometry, open_sub_mapping,
};

/// A localization makes a keyframe after this time, s, also if the robot stands still. Its corrections come with the submaps,
/// so there would be none otherwise. A mapping does not, because it would add the same place to the map again and again.
const LOCALIZATION_KEYFRAME_AGE: f64 = 5.0;

/// How long a click waits for the first frame of a submap, with [`Execution::Live`](crate::Execution::Live). The odometry
/// gives its first frame away 5 s after its first pose (`smoother_lag`).
const CLICK_TIMEOUT: Duration = Duration::from_secs(7);

/// The input of a stage: the results of the previous one, and all IMU samples.
///
/// GLIM has two queues for each stage, and the sensor callback puts the IMU samples into those of all three.
/// How much IMU data a stage has when it gets a scan then depends on timing. Here every stage passes the IMU
/// samples on, in one queue with its results, so the order is always the same. The IMU data can not come too
/// late, because the results of a stage are older than the samples it has passed on.
pub enum Event<T> {
    Imu(ImuSample),
    Data(T),
}

/// Where the user thinks that the robot is, see [`Pipeline::relocalize`](crate::Pipeline::relocalize).
#[derive(Debug, Clone, PartialEq)]
pub struct Guess {
    /// Only the position and the heading matter, and they may be off by 2 m and 45°.
    pub t_map_lidar: Pose3,
    /// Height of the floor in the map there, m. Only needed if several storeys look the same, see
    /// [`relocalize`](glim_localization::relocalize).
    pub floor_height: Option<f64>,
}

/// Searches the robot in the whole map, until it is found, the attempts are used up, or there is a click.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutomaticStart {
    /// From one attempt to the next, in seconds of the scans
    pub interval: f64,
    pub max_attempts: usize,
}

impl Default for AutomaticStart {
    fn default() -> Self {
        Self {
            interval: 10.0,
            max_attempts: 5,
        }
    }
}

pub enum OdometryInput {
    Scan(PreprocessedFrame),
    Guess(Guess),
}

/// The pose of a scan as the odometry gives it out first.
pub struct FirstPose {
    stamp: f64,
    t_odom_imu: Pose3,
}

pub enum SubMappingInput {
    Pose(FirstPose),
    /// The odometry will not change it any more.
    Frame(Box<EstimationFrame>),
    Click(Click),
    Refused(ClickRefusal),
}

/// The input of the global mapping or of the localization. The global mapping only gets complete submaps.
pub enum LastInput {
    Pose(FirstPose),
    Submap(Box<SubMap>),
    /// With a submap that was closed for it
    Click(Click, Box<SubMap>),
    Refused(ClickRefusal),
    /// Search the whole map, with a copy of the unfinished submap.
    Start(Box<SubMap>),
}

/// A step of the pipeline that has another one after it.
pub trait Stage: Send + 'static {
    type Input: Send;
    type Output: Send;

    fn insert(&mut self, event: Event<Self::Input>) -> Result<Vec<Event<Self::Output>>, String>;

    /// When to call [`Self::give_up`] if the input does not help until then. Only for
    /// [`Execution::Live`](crate::Execution::Live), where the sensors can stop without an end of the input.
    fn deadline(&self) -> Option<Instant> {
        None
    }

    fn give_up(&mut self) -> Option<Self::Output> {
        None
    }

    /// Returns what is left when there is no more input.
    fn finish(self) -> Result<Vec<Event<Self::Output>>, String>;
}

/// The state of the three stages. GLIM: the `Async...` classes.
pub struct Stages {
    pub odometry: OdometryStage,
    pub sub_mapping: SubMappingStage,
    pub last: LastStage,
}

pub struct OdometryStage {
    odometry: Box<dyn Odometry>,
    /// Scans of which the IMU data is not complete yet.
    waiting: VecDeque<Arc<PreprocessedFrame>>,
    last_imu_time: f64,
    /// `T_odom_imu` and `T_lidar_imu` of the latest scan
    latest: Option<(Pose3, Pose3)>,
    live: Option<Arc<Live>>,
}

pub struct SubMappingStage {
    sub_mapping: Box<dyn SubMapping>,
    /// Only if a localization comes next
    requests: Option<Requests>,
    pub(crate) click_timeout: Duration,
}

/// When the localization needs a submap before it is complete.
struct Requests {
    /// Waits for the first frame of a submap, since this moment.
    click: Option<(Click, Instant)>,
    start: Option<AutomaticStart>,
    num_attempts: usize,
    /// Stamp of the frame at the last one
    last_attempt: f64,
}

pub enum LastStage {
    Mapping(GlobalMappingStage),
    Localization(LocalizationStage),
}

pub struct LocalizationStage {
    localization: Box<dyn Localization>,
    /// How many clicks have come this far
    num_clicks: usize,
    live: Option<Arc<Live>>,
}

pub struct GlobalMappingStage {
    mapping: Box<dyn GlobalMapping>,
    live: Option<Arc<Live>>,
}

impl Stages {
    pub fn open(config: &GlobalConfig) -> Result<Self, String> {
        Ok(Self::new(
            open_odometry(config)?,
            open_sub_mapping(config, None)?,
            open_global_mapping(config)?,
        ))
    }

    pub fn open_localization(
        config: &GlobalConfig,
        map: &Path,
        automatic_start: Option<AutomaticStart>,
    ) -> Result<Self, String> {
        if automatic_start.is_some_and(|start| start.interval < 1.0 || start.max_attempts == 0) {
            return Err(
                "the automatic start needs an interval of at least 1 s, and an attempt".into(),
            );
        }
        Ok(Self::new_localization(
            open_odometry(config)?,
            open_sub_mapping(config, Some(LOCALIZATION_KEYFRAME_AGE))?,
            open_localization(config, map)?,
            automatic_start,
        ))
    }

    pub fn new(
        odometry: Box<dyn Odometry>,
        sub_mapping: Box<dyn SubMapping>,
        global_mapping: Box<dyn GlobalMapping>,
    ) -> Self {
        let last = LastStage::Mapping(GlobalMappingStage {
            mapping: global_mapping,
            live: None,
        });
        Self::connected(odometry, sub_mapping, None, last)
    }

    pub fn new_localization(
        odometry: Box<dyn Odometry>,
        sub_mapping: Box<dyn SubMapping>,
        localization: Box<dyn Localization>,
        automatic_start: Option<AutomaticStart>,
    ) -> Self {
        let requests = Requests {
            click: None,
            start: automatic_start,
            num_attempts: 0,
            last_attempt: f64::NEG_INFINITY,
        };
        let last = LastStage::Localization(LocalizationStage {
            localization,
            num_clicks: 0,
            live: None,
        });
        Self::connected(odometry, sub_mapping, Some(requests), last)
    }

    fn connected(
        odometry: Box<dyn Odometry>,
        sub_mapping: Box<dyn SubMapping>,
        requests: Option<Requests>,
        last: LastStage,
    ) -> Self {
        Self {
            odometry: OdometryStage {
                last_imu_time: if odometry.requires_imu() {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                },
                odometry,
                waiting: VecDeque::new(),
                latest: None,
                live: None,
            },
            sub_mapping: SubMappingStage {
                sub_mapping,
                requests,
                click_timeout: CLICK_TIMEOUT,
            },
            last,
        }
    }

    /// Lets the stages report their results while they work.
    pub fn connect(&mut self, live: &Arc<Live>) {
        self.odometry.live = Some(live.clone());
        match &mut self.last {
            LastStage::Mapping(stage) => stage.live = Some(live.clone()),
            LastStage::Localization(stage) => {
                live.map_loaded(stage.localization.map());
                stage.live = Some(live.clone());
            }
        }
    }
}

impl OdometryStage {
    /// Processes the scans that end before `time`.
    fn process_until(&mut self, time: f64) -> Result<Vec<Event<SubMappingInput>>, String> {
        let mut events = Vec::new();
        while let Some(scan) = self.waiting.pop_front_if(|scan| scan.scan_end_time <= time) {
            let update = self.odometry.insert_frame(scan)?;
            if let Some(live) = &self.live {
                live.scan_processed(update.as_ref());
            }
            if let Some(update) = update {
                let frame = update.frame;
                self.latest = Some((frame.t_world_imu, frame.t_lidar_imu));
                // Before the frames, because a submap can end with this scan.
                events.push(Event::Data(SubMappingInput::Pose(FirstPose {
                    stamp: frame.stamp,
                    t_odom_imu: frame.t_world_imu,
                })));
                events.extend(update.marginalized.into_iter().map(to_event));
            }
        }
        Ok(events)
    }
}

fn to_event(frame: EstimationFrame) -> Event<SubMappingInput> {
    Event::Data(SubMappingInput::Frame(Box::new(frame)))
}

impl Stage for OdometryStage {
    type Input = OdometryInput;
    type Output = SubMappingInput;

    fn insert(
        &mut self,
        event: Event<OdometryInput>,
    ) -> Result<Vec<Event<SubMappingInput>>, String> {
        let mut events = Vec::new();
        match event {
            Event::Imu(sample) => {
                self.odometry.insert_imu(sample);
                self.last_imu_time = self.last_imu_time.max(sample.stamp);
                events.push(Event::Imu(sample));
            }
            Event::Data(OdometryInput::Guess(guess)) => {
                events.push(Event::Data(match self.latest {
                    Some((t_odom_imu, t_lidar_imu)) => SubMappingInput::Click(Click {
                        t_map_imu: guess.t_map_lidar.compose(&t_lidar_imu),
                        t_odom_imu,
                        floor_height: guess.floor_height,
                    }),
                    None => SubMappingInput::Refused(ClickRefusal::NoOdometry),
                }));
            }
            Event::Data(OdometryInput::Scan(scan)) => {
                self.waiting.push_back(Arc::new(scan));
                // GLIM waits forever.
                if self.last_imu_time == f64::NEG_INFINITY && self.waiting.len() == 100 {
                    return Err("there is no IMU data for the first 100 scans".into());
                }
            }
        }
        events.extend(self.process_until(self.last_imu_time)?);
        Ok(events)
    }

    fn finish(mut self) -> Result<Vec<Event<SubMappingInput>>, String> {
        let mut events = self.process_until(f64::INFINITY)?;
        let remaining = self.odometry.into_remaining_frames();
        events.extend(remaining.into_iter().map(to_event));
        Ok(events)
    }
}

impl Requests {
    /// Closes the submap if a click waits for it.
    ///
    /// The frames are always dropped, so that none gets into two submaps, also if the search fails. Otherwise the next
    /// submap would begin with them and be ignored as an old one, which costs a correction.
    fn submap_for_click(&mut self, sub_mapping: &mut dyn SubMapping) -> Option<LastInput> {
        self.click.as_ref()?;
        let submap = sub_mapping.submap_so_far()?;
        sub_mapping.discard_unfinished();
        Some(LastInput::Click(self.click.take()?.0, Box::new(submap)))
    }

    /// Copies the unfinished submap if it is time for an attempt without a click.
    ///
    /// The frames stay, because the more the sensor has seen, the better are the chances. This stage does not know whether an
    /// attempt was successful. The localization ignores the ones after that.
    fn submap_for_start(
        &mut self,
        sub_mapping: &mut dyn SubMapping,
        stamp: f64,
    ) -> Option<LastInput> {
        let start = self.start?;
        if self.num_attempts == start.max_attempts || stamp - self.last_attempt < start.interval {
            return None;
        }
        let submap = sub_mapping.submap_so_far()?;
        self.num_attempts += 1;
        self.last_attempt = stamp;
        Some(LastInput::Start(Box::new(submap)))
    }
}

impl Stage for SubMappingStage {
    type Input = SubMappingInput;
    type Output = LastInput;

    fn insert(&mut self, event: Event<SubMappingInput>) -> Result<Vec<Event<LastInput>>, String> {
        let sub_mapping = &mut *self.sub_mapping;
        let mut inputs = Vec::new();
        match (event, &mut self.requests) {
            (Event::Imu(sample), requests) => {
                sub_mapping.insert_imu(sample);
                // The localization does not need them, and they would fill its queue during a long search.
                if requests.is_none() {
                    return Ok(vec![Event::Imu(sample)]);
                }
            }
            (Event::Data(SubMappingInput::Frame(frame)), requests) => {
                let submap = sub_mapping.insert_frame(&frame);
                inputs.extend(submap.map(Box::new).map(LastInput::Submap));
                if let Some(requests) = requests {
                    inputs.extend(requests.submap_for_click(sub_mapping));
                    inputs.extend(requests.submap_for_start(sub_mapping, frame.stamp));
                }
            }
            (Event::Data(SubMappingInput::Pose(pose)), Some(_)) => {
                inputs.push(LastInput::Pose(pose));
            }
            (Event::Data(SubMappingInput::Click(click)), Some(requests)) => {
                if requests.click.replace((click, Instant::now())).is_some() {
                    inputs.push(LastInput::Refused(ClickRefusal::Replaced));
                }
                requests.start = None;
                inputs.extend(requests.submap_for_click(sub_mapping));
            }
            (Event::Data(SubMappingInput::Refused(reason)), Some(_)) => {
                inputs.push(LastInput::Refused(reason));
            }
            // The global mapping only needs submaps.
            (Event::Data(_), None) => {}
        }
        Ok(inputs.into_iter().map(Event::Data).collect())
    }

    fn deadline(&self) -> Option<Instant> {
        let (_, since) = self.requests.as_ref()?.click.as_ref()?;
        Some(*since + self.click_timeout)
    }

    fn give_up(&mut self) -> Option<LastInput> {
        self.requests.as_mut()?.click.take()?;
        Some(LastInput::Refused(ClickRefusal::NoPoints))
    }

    fn finish(mut self) -> Result<Vec<Event<LastInput>>, String> {
        let submap = self.sub_mapping.finish().map(Box::new);
        let submap = submap.map(LastInput::Submap);
        let click = self.requests.and_then(|requests| requests.click);
        let refused = click.map(|_| LastInput::Refused(ClickRefusal::NoPoints));
        let inputs = submap.into_iter().chain(refused);
        Ok(inputs.map(Event::Data).collect())
    }
}

impl LastStage {
    /// For error messages
    pub fn name(&self) -> &'static str {
        match self {
            Self::Mapping(_) => "global mapping",
            Self::Localization(_) => "localization",
        }
    }

    pub fn insert(&mut self, event: Event<LastInput>) -> Result<(), String> {
        match self {
            Self::Mapping(stage) => stage.insert(event),
            Self::Localization(stage) => {
                stage.insert(event);
                Ok(())
            }
        }
    }

    /// Returns whether a submap has moved.
    pub fn optimize(&mut self) -> Result<bool, String> {
        match self {
            Self::Mapping(stage) => stage.optimize(),
            Self::Localization(_) => Ok(false),
        }
    }

    pub fn finish(&mut self) -> Result<(), String> {
        match self {
            Self::Mapping(stage) => stage.finish(),
            Self::Localization(_) => Ok(()),
        }
    }

    /// A localization does not make a map.
    pub fn into_mapping(self) -> Box<dyn GlobalMapping> {
        match self {
            Self::Mapping(stage) => stage.mapping,
            Self::Localization(_) => Box::new(Disabled),
        }
    }
}

impl LocalizationStage {
    fn insert(&mut self, event: Event<LastInput>) {
        let Event::Data(input) = event else {
            return;
        };
        if matches!(input, LastInput::Click(..) | LastInput::Refused(_)) {
            self.num_clicks += 1;
        }
        let localization = &mut *self.localization;
        let reports = match input {
            LastInput::Pose(FirstPose { stamp, t_odom_imu }) => {
                localization.insert_odometry(stamp, t_odom_imu);
                return;
            }
            LastInput::Submap(submap) => vec![localization.insert_submap(&submap)],
            LastInput::Click(click, submap) => localization.relocalize(&click, &submap),
            LastInput::Refused(reason) => vec![localization.refuse(reason)],
            LastInput::Start(submap) => {
                // A click on its way through the queues wins. It would have to wait for the search otherwise.
                let mut go_on = || {
                    let live = self.live.as_ref();
                    live.is_none_or(|live| live.num_urgent_clicks() <= self.num_clicks)
                };
                localization
                    .start(&submap, &mut go_on)
                    .into_iter()
                    .collect()
            }
        };
        if let Some(live) = &self.live {
            reports.into_iter().for_each(|report| live.report(report));
        }
    }
}

impl GlobalMappingStage {
    fn insert(&mut self, event: Event<LastInput>) -> Result<(), String> {
        match event {
            Event::Imu(sample) => self.mapping.insert_imu(sample),
            Event::Data(LastInput::Submap(submap)) => {
                self.mapping.insert_submap(*submap)?;
                self.report();
            }
            Event::Data(_) => unreachable!("only a localization gets these"),
        }
        Ok(())
    }

    fn optimize(&mut self) -> Result<bool, String> {
        let poses = |mapping: &dyn GlobalMapping| -> Vec<Pose3> {
            let submaps = mapping.submaps().iter();
            submaps.map(|submap| submap.t_world_origin).collect()
        };
        let before = poses(&*self.mapping);
        self.mapping.optimize()?;
        let has_changed = poses(&*self.mapping) != before;
        if has_changed {
            self.report();
        }
        Ok(has_changed)
    }

    fn finish(&mut self) -> Result<(), String> {
        self.mapping.finish()?;
        self.report();
        Ok(())
    }

    fn report(&self) {
        if let Some(live) = &self.live {
            live.map_changed(self.mapping.submaps());
        }
    }
}
