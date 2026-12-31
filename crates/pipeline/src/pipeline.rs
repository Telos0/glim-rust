use std::any::Any;
use std::mem;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{
    Receiver, RecvTimeoutError, SendError, Sender, SyncSender, channel, sync_channel,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use glim_config::GlobalConfig;
use glim_preprocess::PointCloud2;
use nalgebra::Vector3;

use crate::SensorInput;
use crate::live::Live;
use crate::modules::GlobalMapping;
use crate::stages::{
    AutomaticStart, Event, Guess, LastInput, LastStage, OdometryInput, Stage, Stages,
};

/// How many events can wait in front of a stage. With an IMU of 100 Hz and a LiDAR of 10 Hz this is about 9
/// scans.
///
/// If a queue is full, the stage before it waits, and in the end the caller of [`Pipeline::insert_points`].
/// So the memory is bounded and nothing is lost, which is right for a bag. GLIM has queues without a limit,
/// and `glim_rosbag` sleeps for a moment if more than 5 scans wait for the odometry.
const QUEUE_LENGTH: usize = 100;

/// The same between the threads of [`Execution::Live`]. The global mapping can take seconds after a loop, and
/// the odometry should not notice. With an IMU of 200 Hz these are 48 s.
const LIVE_QUEUE_LENGTH: usize = 10_000;

/// [`Execution::Live`] drops scans if so many are waiting for the odometry. `glim_rosbag` stops reading at the
/// same number.
const MAX_WAITING_SCANS: usize = 5;

/// GLIM: `optimization_interval` of `AsyncGlobalMapping`
const OPTIMIZATION_INTERVAL: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Execution {
    /// The odometry, the submapping and the global mapping have a thread each, as in GLIM.
    ThreadPerStage,
    /// The caller does everything. The map is the same.
    OneThread,
    /// Like `ThreadPerStage`, with results while the map is being made, see [`Pipeline::live`]. The caller has to
    /// take the poses, or they pile up.
    Watched,
    /// For a robot. Like `Watched`, but
    /// - the caller never waits for the threads. If the odometry falls behind, whole scans are dropped, see
    ///   [`Pipeline::num_dropped_scans`]. IMU samples are never dropped.
    /// - the global mapping optimizes whenever there was no new submap for 5 seconds, until the map does not
    ///   change any more.
    ///
    /// So the map depends on timing.
    Live,
}

/// From sensor messages to a map, or to the pose of the robot in a map that is there already, see
/// [`Self::open_localization`]. The counterpart in GLIM is `GlimROS` without ROS.
///
/// The messages have to come in the order in which they were received. Except with [`Execution::Live`], the map
/// depends only on them, not on timing: each stage gets its input through a single queue, and no stage looks at
/// a clock.
///
/// If a stage fails, its thread ends and with it both of its queues. The stages before it notice that when
/// they send something, the ones after it when their queue is empty. So everything stops, and the next call
/// returns the error.
pub struct Pipeline {
    input: SensorInput,
    preprocessing_time: Duration,
    runner: Runner,
    /// Only with [`Execution::Watched`] and [`Execution::Live`], and for a localization
    live: Option<Arc<Live>>,
    is_localization: bool,
    num_inserted_scans: usize,
    num_dropped_scans: usize,
}

enum Runner {
    Threads(Threads),
    OneThread { stages: Box<Stages>, times: Times },
    Stopped(Failure),
}

/// The result of [`Pipeline::finish`].
pub struct Finished {
    /// Empty after a localization, whose results are in [`Pipeline::live`].
    pub mapping: Box<dyn GlobalMapping>,
    pub times: Times,
}

/// Why the pipeline stopped early.
#[derive(Default)]
pub struct Failure {
    pub error: String,
    /// The map up to then. [`Execution::OneThread`] does not keep it.
    pub so_far: Option<Finished>,
}

/// How long each step was working, without the time it waited for input or for a full queue.
#[derive(Debug, Clone, Copy, Default)]
pub struct Times {
    pub preprocessing: Duration,
    pub odometry: Duration,
    pub sub_mapping: Duration,
    /// Or the localization
    pub global_mapping: Duration,
}

impl Pipeline {
    /// # Errors
    /// If the configuration can not be read, or selects something that is not available.
    pub fn open(config: &GlobalConfig, execution: Execution) -> Result<Self, String> {
        Ok(Self::new(
            SensorInput::open(config)?,
            Stages::open(config)?,
            execution,
        ))
    }

    /// Finds and follows the robot in a map, the directory `map`, instead of making one. It needs a click
    /// ([`Self::relocalize`]) or an `automatic_start`.
    ///
    /// The results are in [`Self::live`], with any `execution`. The caller has to take the poses and the reports.
    /// - Every submap and every click gives a [`Report`](glim_localization::Report), with a new `t_map_odom`. It holds for all
    ///   scans after [`Report::stamp`](glim_localization::Report::stamp). Together with [`Live::take_pose`] this gives the
    ///   trajectory. Like a map, it does not depend on timing, except with [`Execution::Live`].
    /// - A robot takes [`Live::t_map_odom`] instead, as soon as it has the pose of a scan.
    ///
    /// # Errors
    /// Like [`Self::open`], or if there is no map.
    pub fn open_localization(
        config: &GlobalConfig,
        map: &Path,
        automatic_start: Option<AutomaticStart>,
        execution: Execution,
    ) -> Result<Self, String> {
        let input = SensorInput::open(config)?;
        let stages = Stages::open_localization(config, map, automatic_start)?;
        Ok(Self::new(input, stages, execution))
    }

    pub(crate) fn new(input: SensorInput, mut stages: Stages, execution: Execution) -> Self {
        let is_localization = matches!(stages.last, LastStage::Localization(_));
        let has_live = is_localization || matches!(execution, Execution::Watched | Execution::Live);
        let live = has_live.then(Arc::<Live>::default);
        if let Some(live) = &live {
            stages.connect(live);
        }
        Self {
            input,
            preprocessing_time: Duration::ZERO,
            runner: match execution {
                Execution::ThreadPerStage | Execution::Watched => {
                    Runner::Threads(Threads::start(stages))
                }
                Execution::Live => {
                    Runner::Threads(Threads::start_live(stages, OPTIMIZATION_INTERVAL))
                }
                Execution::OneThread => Runner::OneThread {
                    stages: Box::new(stages),
                    times: Times::default(),
                },
            },
            live,
            is_localization,
            num_inserted_scans: 0,
            num_dropped_scans: 0,
        }
    }

    /// `stamp` in seconds, `angular_velocity` in rad/s, unless `config_ros` has another scale. The unit of
    /// the acceleration is found out if `acc_scale` is zero.
    ///
    /// Returns false if the sample was dropped, because it is older than the last one.
    ///
    /// # Errors
    /// If a stage has failed. The pipeline can not be used any more then.
    pub fn insert_imu(
        &mut self,
        stamp: f64,
        acceleration: Vector3<f64>,
        angular_velocity: Vector3<f64>,
    ) -> Result<bool, String> {
        match self.input.imu(stamp, acceleration, angular_velocity) {
            Some(sample) => self.insert(Event::Imu(sample)).map(|()| true),
            None => Ok(false),
        }
    }

    /// Returns false if the scan was dropped, because it is older than the last one, or because the odometry is
    /// behind (only with [`Execution::Live`]).
    ///
    /// # Errors
    /// Like [`Self::insert_imu`], or if the message can not be read. In the second case the pipeline goes on,
    /// see [`Self::has_stopped`].
    pub fn insert_points(&mut self, message: &PointCloud2) -> Result<bool, String> {
        let time = &mut self.preprocessing_time;
        let Some(raw) = timed(time, || self.input.raw_points(message))? else {
            return Ok(false);
        };
        if self.is_behind() {
            self.num_dropped_scans += 1;
            return Ok(false);
        }
        let scan = timed(&mut self.preprocessing_time, || self.input.preprocess(&raw));
        self.insert(Event::Data(OdometryInput::Scan(scan)))?;
        self.num_inserted_scans += 1;
        Ok(true)
    }

    /// Searches the robot around a guess, such as a click of the user. The result comes later, as a report in
    /// [`Self::live`].
    ///
    /// The guess goes through the same queues as the scans, so it belongs to the latest scan that the odometry has processed,
    /// and the result only depends on the input. It ends an automatic start. With [`Execution::Live`], this also stops an
    /// attempt that is already running.
    ///
    /// # Errors
    /// Like [`Self::insert_imu`], or if this is not a localization.
    pub fn relocalize(&mut self, guess: Guess) -> Result<(), String> {
        if !self.is_localization {
            return Err("there is no localization in this pipeline, it makes a map".into());
        }
        if let (Some(live), true) = (&self.live, self.has_unlimited_queue()) {
            live.urgent_click();
        }
        self.insert(Event::Data(OdometryInput::Guess(guess)))
    }

    /// Only with [`Execution::Live`]
    fn has_unlimited_queue(&self) -> bool {
        matches!(&self.runner, Runner::Threads(threads) if matches!(threads.queue, FirstQueue::Unlimited(_)))
    }

    fn is_behind(&self) -> bool {
        let (Some(live), Runner::Threads(threads)) = (&self.live, &self.runner) else {
            return false;
        };
        // Only with `Execution::Live` the queue never makes the caller wait.
        // If the odometry has ended after an error, the scan has to go to the queue to find that out.
        matches!(threads.queue, FirstQueue::Unlimited(_))
            && self.num_inserted_scans - live.num_processed_scans() >= MAX_WAITING_SCANS
            && !threads.odometry.is_finished()
    }

    /// How many scans were dropped, because the odometry was behind.
    pub fn num_dropped_scans(&self) -> usize {
        self.num_dropped_scans
    }

    /// If true, a stage has failed, and there is nothing left to do but [`Self::finish_or_rescue`].
    pub fn has_stopped(&self) -> bool {
        matches!(self.runner, Runner::Stopped(_))
    }

    /// The results while the map is being made. Only with [`Execution::Watched`] and [`Execution::Live`]. A localization
    /// always has them.
    pub fn live(&self) -> Option<&Arc<Live>> {
        self.live.as_ref()
    }

    fn insert(&mut self, event: Event<OdometryInput>) -> Result<(), String> {
        match mem::replace(&mut self.runner, Runner::Stopped(Failure::default())) {
            Runner::Threads(threads) => {
                if threads.queue.send(event).is_err() {
                    return Err(self.stop(threads));
                }
                self.runner = Runner::Threads(threads);
            }
            Runner::OneThread {
                mut stages,
                mut times,
            } => {
                stages.insert(event, &mut times)?;
                self.runner = Runner::OneThread { stages, times };
            }
            Runner::Stopped(failure) => {
                let error = stopped(&failure.error);
                self.runner = Runner::Stopped(failure);
                return Err(error);
            }
        }
        Ok(())
    }

    /// Finds out whether a stage has failed. Inserting something also does, but not if there is no input any more.
    ///
    /// # Errors
    /// Like [`Self::insert_imu`]
    pub fn check(&mut self) -> Result<(), String> {
        match mem::replace(&mut self.runner, Runner::Stopped(Failure::default())) {
            Runner::Threads(threads) if threads.has_ended() => return Err(self.stop(threads)),
            runner => self.runner = runner,
        }
        match &self.runner {
            Runner::Stopped(failure) => Err(stopped(&failure.error)),
            _ => Ok(()),
        }
    }

    /// Takes the error of the threads. They only end early after one.
    fn stop(&mut self, threads: Threads) -> String {
        let failure = threads.finish().err();
        let failure = failure.expect("the threads only stop early after an error");
        let error = failure.error.clone();
        self.runner = Runner::Stopped(failure);
        error
    }

    /// Processes everything that is still waiting, and improves the map a last time.
    ///
    /// # Errors
    /// If a stage has failed.
    pub fn finish(self) -> Result<Finished, String> {
        self.finish_or_rescue().map_err(|failure| failure.error)
    }

    /// Like [`Self::finish`], but does not throw the map away if a stage has failed.
    pub fn finish_or_rescue(self) -> Result<Finished, Failure> {
        let mut finished = match self.runner {
            Runner::Threads(threads) => threads.finish()?,
            Runner::OneThread { stages, times } => {
                stages.finish(times).map_err(|error| Failure {
                    error,
                    so_far: None,
                })?
            }
            Runner::Stopped(failure) => {
                return Err(Failure {
                    error: stopped(&failure.error),
                    ..failure
                });
            }
        };
        finished.times.preprocessing = self.preprocessing_time;
        Ok(finished)
    }
}

fn stopped(error: &str) -> String {
    format!("the pipeline has stopped after an error: {error}")
}

/// Adds the time that `f` takes to `time`.
fn timed<T>(time: &mut Duration, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = f();
    *time += start.elapsed();
    result
}

/// The stages one after the other in the thread of the caller.
impl Stages {
    fn insert(&mut self, event: Event<OdometryInput>, times: &mut Times) -> Result<(), String> {
        for frame in timed(&mut times.odometry, || self.odometry.insert(event))? {
            for submap in timed(&mut times.sub_mapping, || self.sub_mapping.insert(frame))? {
                timed(&mut times.global_mapping, || self.last.insert(submap))?;
            }
        }
        Ok(())
    }

    fn finish(self, mut times: Times) -> Result<Finished, String> {
        let Self {
            odometry,
            mut sub_mapping,
            mut last,
        } = self;
        let mut submaps = Vec::new();
        for frame in timed(&mut times.odometry, || odometry.finish())? {
            submaps.extend(timed(&mut times.sub_mapping, || sub_mapping.insert(frame))?);
        }
        submaps.extend(timed(&mut times.sub_mapping, || sub_mapping.finish())?);
        timed(&mut times.global_mapping, || {
            for submap in submaps {
                last.insert(submap)?;
            }
            last.finish()
        })?;
        Ok(Finished {
            mapping: last.into_mapping(),
            times,
        })
    }
}

/// The stages in a thread each, connected by queues.
struct Threads {
    /// To the odometry. Closing it ends the odometry, which then closes the next one, and so on.
    queue: FirstQueue,
    odometry: StageThread<Duration>,
    sub_mapping: StageThread<Duration>,
    /// Returns the map in any case, and the error if there was one.
    last: JoinHandle<(Finished, Option<String>)>,
}

enum FirstQueue {
    Limited(SyncSender<Event<OdometryInput>>),
    /// For [`Execution::Live`], where the pipeline limits the scans in it. IMU samples need little memory.
    Unlimited(Sender<Event<OdometryInput>>),
}

impl FirstQueue {
    fn send(&self, event: Event<OdometryInput>) -> Result<(), SendError<Event<OdometryInput>>> {
        match self {
            Self::Limited(queue) => queue.send(event),
            Self::Unlimited(queue) => queue.send(event),
        }
    }
}

/// The error is `None` if a thread only stopped because the next one did.
type StageThread<T> = JoinHandle<Result<T, Option<String>>>;

impl Threads {
    fn start(stages: Stages) -> Self {
        let (queue, scans) = sync_channel(QUEUE_LENGTH);
        Self::connect(
            stages,
            FirstQueue::Limited(queue),
            scans,
            QUEUE_LENGTH,
            None,
        )
    }

    fn start_live(stages: Stages, optimization_interval: Duration) -> Self {
        let (queue, scans) = channel();
        Self::connect(
            stages,
            FirstQueue::Unlimited(queue),
            scans,
            LIVE_QUEUE_LENGTH,
            Some(optimization_interval),
        )
    }

    fn connect(
        stages: Stages,
        queue: FirstQueue,
        scans: Receiver<Event<OdometryInput>>,
        queue_length: usize,
        optimization_interval: Option<Duration>,
    ) -> Self {
        let Stages {
            odometry,
            sub_mapping,
            last,
        } = stages;
        // Only `Execution::Live` has it.
        let is_live = optimization_interval.is_some();
        let (frame_queue, frames) = sync_channel(queue_length);
        let (submap_queue, submaps) = sync_channel(queue_length);
        Self {
            queue,
            odometry: spawn("odometry", move || {
                run(odometry, scans, frame_queue, is_live)
            }),
            sub_mapping: spawn("submapping", move || {
                run(sub_mapping, frames, submap_queue, is_live)
            }),
            last: spawn(last.name(), move || {
                run_last(last, submaps, optimization_interval)
            }),
        }
    }

    /// Whether one of them has ended before [`Self::finish`].
    fn has_ended(&self) -> bool {
        self.odometry.is_finished() || self.sub_mapping.is_finished() || self.last.is_finished()
    }

    fn finish(self) -> Result<Finished, Failure> {
        drop(self.queue);
        let odometry = join(self.odometry);
        let sub_mapping = join(self.sub_mapping);
        let last = self.last.join();
        let (mut finished, last_error) = last.expect("it catches its panics");
        // The time of a thread that has failed is not known.
        finished.times.odometry = *odometry.as_ref().unwrap_or(&Duration::ZERO);
        finished.times.sub_mapping = *sub_mapping.as_ref().unwrap_or(&Duration::ZERO);
        let errors = [
            odometry.err().flatten(),
            sub_mapping.err().flatten(),
            last_error,
        ];
        match errors.into_iter().flatten().next() {
            None => Ok(finished),
            Some(error) => Err(Failure {
                error,
                so_far: Some(finished),
            }),
        }
    }
}

/// The work of the last thread. It keeps the map if there is an error or a panic.
fn run_last(
    mut stage: LastStage,
    submaps: Receiver<Event<LastInput>>,
    optimization_interval: Option<Duration>,
) -> (Finished, Option<String>) {
    let mut times = Times::default();
    let time = &mut times.global_mapping;
    // An IMU sends all the time, also if the robot stands still. So only submaps count as input. GLIM counts
    // both, and never optimizes with a running IMU.
    let next_optimization = || optimization_interval.map(|interval| Instant::now() + interval);
    let work = || {
        let mut optimize_at: Option<Instant> = None;
        loop {
            let event = match optimize_at {
                // Takes what is waiting first, even if the time has come.
                Some(at) => submaps.recv_timeout(at.saturating_duration_since(Instant::now())),
                None => submaps.recv().map_err(|_| RecvTimeoutError::Disconnected),
            };
            match event {
                Ok(Event::Imu(sample)) => timed(time, || stage.insert(Event::Imu(sample)))?,
                Ok(submap) => {
                    timed(time, || stage.insert(submap))?;
                    optimize_at = next_optimization();
                }
                Err(RecvTimeoutError::Timeout) => {
                    // If nothing has moved, iSAM2 had nothing to do, and will not have until the next submap.
                    let has_changed = timed(time, || stage.optimize())?;
                    optimize_at = next_optimization().filter(|_| has_changed);
                }
                Err(RecvTimeoutError::Disconnected) => return timed(time, || stage.finish()),
            }
        }
    };
    // The map may lack a part of the last update after a panic, but its submaps are still there.
    let result = catch_unwind(AssertUnwindSafe(work));
    let error = match result {
        Ok(result) => result.err(),
        Err(panic) => Some(format!("{}: {}", stage.name(), panic_message(panic))),
    };
    let mapping = stage.into_mapping();
    (Finished { mapping, times }, error)
}

/// The work of a thread, until its queue is empty and closed.
fn run<S: Stage>(
    mut stage: S,
    input: Receiver<Event<S::Input>>,
    output: SyncSender<Event<S::Output>>,
    is_live: bool,
) -> Result<Duration, Option<String>> {
    let send_all = |events: Vec<Event<S::Output>>| {
        let mut events = events.into_iter();
        events.try_for_each(|event| output.send(event).map_err(|_| None))
    };
    let mut time = Duration::ZERO;
    loop {
        let event = match stage.deadline().filter(|_| is_live) {
            // Takes what is waiting first, even if the time has come.
            Some(at) => input.recv_timeout(at.saturating_duration_since(Instant::now())),
            None => input.recv().map_err(|_| RecvTimeoutError::Disconnected),
        };
        send_all(match event {
            Ok(event) => timed(&mut time, || stage.insert(event)).map_err(Some)?,
            Err(RecvTimeoutError::Timeout) => {
                stage.give_up().map(Event::Data).into_iter().collect()
            }
            Err(RecvTimeoutError::Disconnected) => break,
        })?;
    }
    send_all(timed(&mut time, || stage.finish()).map_err(Some)?)?;
    Ok(time)
}

fn spawn<T: Send + 'static>(
    name: &str,
    work: impl FnOnce() -> T + Send + 'static,
) -> JoinHandle<T> {
    let thread = thread::Builder::new().name(name.into());
    thread
        .spawn(work)
        .expect("the system can start another thread")
}

/// Waits for a thread, and makes an error of a panic in it.
fn join<T>(thread: StageThread<T>) -> Result<T, Option<String>> {
    let name = thread.thread().name().unwrap_or_default().to_string();
    let result = thread.join();
    result.unwrap_or_else(|panic| Err(Some(format!("{name}: {}", panic_message(panic)))))
}

/// The text of a caught panic.
pub fn panic_message(panic: Box<dyn Any + Send>) -> String {
    match panic.downcast::<String>() {
        Ok(message) => *message,
        Err(panic) => panic.downcast_ref::<&str>().unwrap_or(&"panic").to_string(),
    }
}

#[cfg(test)]
mod tests {
    use glim_imu::{ImuBias, ImuSample};
    use glim_lie::Pose3;
    use glim_mapping::{CompactCloud, PointCloud, SubMap};
    use glim_odometry::{EstimationFrame, OdometryUpdate};
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use glim_preprocess::{PointField, PreprocessedFrame, Stamp};

    use super::*;
    use crate::modules::{Odometry, SubMapping};

    const NUM_SCANS: usize = 1000;

    /// Stands for each of the three stages. Together they make a submap of every scan.
    struct Fake {
        fail_at: usize,
        delay: Duration,
        num_scans: usize,
        submaps: Vec<SubMap<CompactCloud>>,
        num_imu_samples: Arc<AtomicUsize>,
        num_optimizations: Arc<AtomicUsize>,
        num_finished: Arc<AtomicUsize>,
        /// How many optimizations after a submap still move it.
        num_improvements: usize,
    }

    impl Fake {
        /// Fails at the first scan after `fail_at` others, and takes `delay` for each.
        fn boxed(fail_at: usize, delay: Duration) -> Box<Self> {
            Box::new(Self {
                fail_at,
                delay,
                num_scans: 0,
                submaps: Vec::new(),
                num_imu_samples: Arc::default(),
                num_optimizations: Arc::default(),
                num_finished: Arc::default(),
                num_improvements: 0,
            })
        }

        fn count(&mut self) -> bool {
            thread::sleep(self.delay);
            self.num_scans += 1;
            self.num_scans <= self.fail_at
        }
    }

    impl Odometry for Fake {
        fn requires_imu(&self) -> bool {
            false
        }
        fn insert_imu(&mut self, _sample: ImuSample) {}
        fn insert_frame(
            &mut self,
            raw: Arc<PreprocessedFrame>,
        ) -> Result<Option<OdometryUpdate>, String> {
            if !self.count() {
                return Err("the odometry has failed".into());
            }
            let frame = EstimationFrame {
                id: self.num_scans,
                stamp: raw.stamp,
                t_lidar_imu: Pose3::identity(),
                t_world_imu: Pose3::identity(),
                v_world_imu: Vector3::zeros(),
                imu_bias: ImuBias::new(Vector3::zeros(), Vector3::zeros()),
                covariances: None,
                raw,
                imu_rate_trajectory: Vec::new(),
                points: Arc::default(),
                normals: Arc::default(),
                covs: Arc::default(),
            };
            Ok(Some(OdometryUpdate {
                angular_velocity: Vector3::zeros(),
                marginalized: vec![frame.clone()],
                frame,
            }))
        }
        fn into_remaining_frames(self: Box<Self>) -> Vec<EstimationFrame> {
            Vec::new()
        }
    }

    impl SubMapping for Fake {
        fn insert_frame(&mut self, frame: &EstimationFrame) -> Option<SubMap> {
            assert!(self.count(), "the submapping has failed");
            Some(SubMap {
                id: frame.id,
                t_world_origin: Pose3::identity(),
                t_origin_endpoint_l: Pose3::identity(),
                t_origin_endpoint_r: Pose3::identity(),
                cloud: PointCloud::default(),
                frames: vec![frame.clone()],
                odom_frames: vec![frame.clone()],
            })
        }
        fn submap_so_far(&mut self) -> Option<SubMap> {
            None
        }
        fn discard_unfinished(&mut self) {}
        fn finish(&mut self) -> Option<SubMap> {
            None
        }
    }

    impl GlobalMapping for Fake {
        fn insert_imu(&mut self, _sample: ImuSample) {
            self.num_imu_samples.fetch_add(1, Ordering::Relaxed);
        }
        fn insert_submap(&mut self, submap: SubMap) -> Result<(), String> {
            assert!(self.count(), "the global mapping has failed");
            self.submaps.push(submap.compact());
            self.num_improvements = 3;
            Ok(())
        }
        fn optimize(&mut self) -> Result<(), String> {
            self.num_optimizations.fetch_add(1, Ordering::Relaxed);
            if self.num_improvements > 0 {
                self.num_improvements -= 1;
                let submap = self.submaps.last_mut().unwrap();
                submap.t_world_origin.translation.x += 1.0;
            }
            Ok(())
        }
        fn finish(&mut self) -> Result<(), String> {
            self.num_finished.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn submaps(&self) -> &[SubMap<CompactCloud>] {
            &self.submaps
        }
        fn save(&self, _directory: &Path) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Inserts `NUM_SCANS` scans.
    fn run(stages: [Box<Fake>; 3]) -> Result<Finished, Failure> {
        let [odometry, sub_mapping, global_mapping] = stages;
        let threads = Threads::start(Stages::new(odometry, sub_mapping, global_mapping));
        for i in 0..NUM_SCANS {
            let scan = PreprocessedFrame {
                stamp: i as f64,
                ..Default::default()
            };
            if threads
                .queue
                .send(Event::Data(OdometryInput::Scan(scan)))
                .is_err()
            {
                break;
            }
        }
        threads.finish()
    }

    /// If a queue did not wake up the others, this would hang. The failure comes early, while the queues
    /// before it are full, or with the last scan, when the queues are already closed. The scans before the error
    /// are in the map, and it is finished as usual, unless the global mapping itself has failed.
    #[test]
    fn an_error_stops_everything() {
        for fail_at in [0, 300, NUM_SCANS - 1] {
            for (failing, message) in [
                (0, "the odometry has failed"),
                (1, "submapping: the submapping has failed"),
                (2, "global mapping: the global mapping has failed"),
            ] {
                let stage = |i| {
                    let fail_at = if i == failing { fail_at } else { usize::MAX };
                    Fake::boxed(fail_at, Duration::ZERO)
                };
                let global_mapping = stage(2);
                let num_finished = global_mapping.num_finished.clone();
                let failure = run([stage(0), stage(1), global_mapping]).err().unwrap();
                assert_eq!(failure.error, message);
                let expected = usize::from(failing != 2);
                assert_eq!(num_finished.load(Ordering::Relaxed), expected);
                let mapping = failure.so_far.unwrap().mapping;
                assert_eq!(mapping.submaps().len(), fail_at);
            }
        }
    }

    /// The queues are full most of the time, or empty.
    #[test]
    fn a_slow_stage_loses_nothing() {
        for slow in 0..3 {
            let stage = |i| {
                let delay = Duration::from_micros(if i == slow { 500 } else { 0 });
                Fake::boxed(usize::MAX, delay)
            };
            let finished = run([stage(0), stage(1), stage(2)]).ok().unwrap();
            let stamps = finished.mapping.submaps().iter();
            let stamps = stamps.map(|submap| submap.frames[0].stamp);
            assert!(stamps.eq((0..NUM_SCANS).map(|i| i as f64)));
        }
    }

    /// A scan of one point
    fn scan(stamp: f64) -> PointCloud2 {
        let field = |name: &str, offset| PointField {
            name: name.into(),
            offset,
            datatype: 7,
            count: 1,
        };
        PointCloud2 {
            stamp: Stamp {
                sec: stamp as i32,
                nanosec: (stamp.fract() * 1e9) as u32,
            },
            frame_id: String::new(),
            height: 1,
            width: 1,
            fields: vec![field("x", 0), field("y", 4), field("z", 8)],
            is_bigendian: false,
            point_step: 12,
            row_step: 12,
            data: [5f32; 3].into_iter().flat_map(f32::to_le_bytes).collect(),
        }
    }

    /// A slow stage must not hold up the caller. Only scans get lost, and all of them are counted.
    #[test]
    fn live_drops_scans_but_no_imu_samples() {
        let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden/data/config/input");
        let config = GlobalConfig::open(&config).unwrap();
        // With a slow global mapping nothing is lost, its queue is long enough.
        for slow in [0, 2] {
            let delay = Duration::from_millis(20);
            let stage = |i| Fake::boxed(usize::MAX, if i == slow { delay } else { Duration::ZERO });
            let global_mapping = stage(2);
            let num_imu_samples = global_mapping.num_imu_samples.clone();
            let mut pipeline = Pipeline::new(
                SensorInput::open(&config).unwrap(),
                Stages::new(stage(0), stage(1), global_mapping),
                Execution::Live,
            );
            // 50 scans in 100 ms, for which the slow stage needs 1 s
            let start = Instant::now();
            for i in 0..50 {
                let stamp = f64::from(i) * 0.1;
                pipeline.insert_points(&scan(stamp)).unwrap();
                for _ in 0..10 {
                    let inserted = pipeline.insert_imu(stamp, Vector3::z(), Vector3::zeros());
                    assert_eq!(inserted, Ok(true));
                }
                thread::sleep(Duration::from_millis(2));
            }
            assert!(start.elapsed() < Duration::from_millis(800));
            let num_dropped = pipeline.num_dropped_scans();
            if slow == 0 {
                assert!((1..=45).contains(&num_dropped), "{num_dropped}");
            } else {
                assert_eq!(num_dropped, 0);
            }
            let finished = pipeline.finish().unwrap();
            assert_eq!(finished.mapping.submaps().len(), 50 - num_dropped);
            assert_eq!(num_imu_samples.load(Ordering::Relaxed), 500);
        }
    }

    /// The robot drives, and then stands still. The IMU sends all the time.
    #[test]
    fn optimizes_without_input_only_if_live() {
        let interval = Duration::from_millis(50);
        for live in [false, true] {
            let stage = || Fake::boxed(usize::MAX, Duration::ZERO);
            let global_mapping = stage();
            let num_optimizations = global_mapping.num_optimizations.clone();
            let num_imu_samples = global_mapping.num_imu_samples.clone();
            let num_finished = global_mapping.num_finished.clone();
            let stages = Stages::new(stage(), stage(), global_mapping);
            let threads = if live {
                Threads::start_live(stages, interval)
            } else {
                Threads::start(stages)
            };
            let mut num_sent = 0;
            let mut send_imu = |duration: Duration| {
                let start = Instant::now();
                while start.elapsed() < duration {
                    let sample = ImuSample {
                        stamp: f64::from(num_sent) * 1e-3,
                        acceleration: Vector3::z(),
                        angular_velocity: Vector3::zeros(),
                    };
                    assert!(threads.queue.send(Event::Imu(sample)).is_ok());
                    num_sent += 1;
                    thread::sleep(Duration::from_millis(1));
                }
            };
            let count = || num_optimizations.load(Ordering::Relaxed);

            // There is nothing to optimize yet.
            send_imu(3 * interval);
            assert_eq!(count(), 0);
            for i in 1..=2 {
                let scan = PreprocessedFrame::default();
                assert!(
                    threads
                        .queue
                        .send(Event::Data(OdometryInput::Scan(scan)))
                        .is_ok()
                );
                // Three optimizations move the submap, the fourth does not, and is the last one.
                let expected = if live { 4 * i } else { 0 };
                let start = Instant::now();
                while count() < expected && start.elapsed() < Duration::from_secs(20) {
                    send_imu(interval);
                }
                send_imu(5 * interval);
                assert_eq!(count(), expected);
            }
            // The end is always the same, and no sample was lost.
            threads.finish().ok().unwrap();
            assert_eq!(num_finished.load(Ordering::Relaxed), 1);
            assert_eq!(num_imu_samples.load(Ordering::Relaxed), num_sent as usize);
        }
    }

    /// The poses come one by one, the points and the map only in their latest state.
    #[test]
    fn live_results() {
        let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden/data/config/input");
        let config = GlobalConfig::open(&config).unwrap();
        let stage = || Fake::boxed(usize::MAX, Duration::ZERO);
        let mut pipeline = Pipeline::new(
            SensorInput::open(&config).unwrap(),
            Stages::new(stage(), stage(), stage()),
            Execution::Live,
        );
        for i in 0..4 {
            assert_eq!(pipeline.insert_points(&scan(f64::from(i))), Ok(true));
        }
        let live = pipeline.live.clone().unwrap();
        pipeline.finish().unwrap();
        let stamps: Vec<_> = std::iter::from_fn(|| live.take_pose()).collect();
        let stamps: Vec<_> = stamps.iter().map(|pose| pose.stamp).collect();
        assert_eq!(stamps, [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(live.take_scan().unwrap().stamp, 3.0);
        assert!(live.take_scan().is_none());
        let map = live.take_map().unwrap();
        assert_eq!(map.submaps.len(), 4);
        assert_eq!(map.t_map_odom, Pose3::identity());
        assert!(live.take_map().is_none());
    }
}
