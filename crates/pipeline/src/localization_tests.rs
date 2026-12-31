//! The way of the scans and the clicks to the localization, with stages that only write down what they get.
//!
//! A scan every second, and the robot drives 1 m/s along x. The odometry has its first pose with the third scan, and gives
//! each frame away 2 s later. A submap has 5 frames.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use glim_config::GlobalConfig;
use glim_imu::{ImuBias, ImuSample};
use glim_lie::Pose3;
use glim_localization::{
    Click, ClickRefusal, Decision, GlobalInitializationFailure, LocalizationState, Report,
    StopReason, SubmapRefusal,
};
use glim_mapping::{PointCloud, SubMap};
use glim_odometry::{EstimationFrame, OdometryUpdate};
use glim_preprocess::{PointCloud2, PointField, PreprocessedFrame, Stamp};
use nalgebra::{Matrix3, Vector3};

use crate::live::LiveSubMap;
use crate::modules::{Localization, Odometry, SubMapping};
use crate::stages::Stages;
use crate::{AutomaticStart, Execution, Guess, Pipeline, SensorInput};

fn x(x: f64) -> Pose3 {
    Pose3::new(Matrix3::identity(), Vector3::new(x, 0.0, 0.0))
}

const LIDAR_TO_IMU: f64 = 0.5;

#[derive(Default)]
struct FakeOdometry {
    num_scans: usize,
    window: Vec<EstimationFrame>,
}

impl Odometry for FakeOdometry {
    fn requires_imu(&self) -> bool {
        false
    }
    fn insert_imu(&mut self, _sample: ImuSample) {}
    fn insert_frame(
        &mut self,
        raw: Arc<PreprocessedFrame>,
    ) -> Result<Option<OdometryUpdate>, String> {
        self.num_scans += 1;
        if self.num_scans < 3 {
            return Ok(None);
        }
        let frame = EstimationFrame {
            id: self.num_scans,
            stamp: raw.stamp,
            t_lidar_imu: x(LIDAR_TO_IMU),
            t_world_imu: x(raw.stamp),
            v_world_imu: Vector3::zeros(),
            imu_bias: ImuBias::new(Vector3::zeros(), Vector3::zeros()),
            covariances: None,
            raw,
            imu_rate_trajectory: Vec::new(),
            points: Arc::default(),
            normals: Arc::default(),
            covs: Arc::default(),
        };
        self.window.push(frame.clone());
        let num_old = self.window.len().saturating_sub(2);
        Ok(Some(OdometryUpdate {
            angular_velocity: Vector3::zeros(),
            marginalized: self.window.drain(..num_old).collect(),
            frame,
        }))
    }
    fn into_remaining_frames(self: Box<Self>) -> Vec<EstimationFrame> {
        self.window
    }
}

#[derive(Default)]
struct FakeSubMapping(Vec<EstimationFrame>);

impl SubMapping for FakeSubMapping {
    fn insert_frame(&mut self, frame: &EstimationFrame) -> Option<SubMap> {
        self.0.push(frame.clone());
        if self.0.len() == 5 {
            self.finish()
        } else {
            None
        }
    }
    fn submap_so_far(&mut self) -> Option<SubMap> {
        let first = self.0.first()?;
        Some(SubMap {
            id: 0,
            t_world_origin: first.t_world_imu,
            t_origin_endpoint_l: Pose3::identity(),
            t_origin_endpoint_r: Pose3::identity(),
            cloud: PointCloud::default(),
            frames: self.0.clone(),
            odom_frames: self.0.clone(),
        })
    }
    fn discard_unfinished(&mut self) {
        self.0.clear();
    }
    fn finish(&mut self) -> Option<SubMap> {
        let submap = self.submap_so_far();
        self.discard_unfinished();
        submap
    }
}

/// What the localization got. Submaps are the stamps of their frames.
#[derive(Debug, Clone, PartialEq)]
enum Call {
    Pose(f64),
    Submap(Vec<f64>),
    /// The clicked pose of the IMU, and that of the odometry, along x
    Click([f64; 2], Vec<f64>),
    Refused(ClickRefusal),
    Start(Vec<f64>),
}
use Call::{Pose, Refused, Start, Submap};

/// How long an attempt without a click takes
#[derive(Clone)]
enum Search {
    Nothing,
    /// Until somebody stops it, but at most this long
    Time(Duration),
    /// Until this is true
    Blocked(Arc<AtomicBool>),
}

struct FakeLocalization {
    calls: Arc<Mutex<Vec<Call>>>,
    search: Search,
    last_scan: Option<f64>,
}

impl FakeLocalization {
    fn report(&self, decision: Decision) -> Report {
        Report {
            stamp: self.last_scan,
            decision,
            target: None,
            overlap: None,
            pull: None,
            state: LocalizationState::NotLocated,
            t_map_odom: decision
                .is_accepted()
                .then(|| x(100.0 + self.last_scan.unwrap())),
            duration: Duration::ZERO,
        }
    }

    fn call(&self, call: Call) {
        self.calls.lock().unwrap().push(call);
    }
}

fn stamps(submap: &SubMap) -> Vec<f64> {
    submap.frames.iter().map(|frame| frame.stamp).collect()
}

/// A click here makes the localization panic.
const PANIC: f64 = 666.0;

impl Localization for FakeLocalization {
    fn map(&self) -> Vec<LiveSubMap> {
        vec![LiveSubMap {
            t_map_origin: x(7.0),
            points: Arc::default(),
        }]
    }
    fn insert_odometry(&mut self, stamp: f64, t_odom_imu: Pose3) {
        assert_eq!(t_odom_imu.translation.x, stamp);
        self.last_scan = Some(stamp);
        self.call(Pose(stamp));
    }
    fn insert_submap(&mut self, submap: &SubMap) -> Report {
        self.call(Submap(stamps(submap)));
        self.report(Decision::Submap(Err(SubmapRefusal::NoCandidate)))
    }
    fn relocalize(&mut self, click: &Click, submap: &SubMap) -> Vec<Report> {
        let poses = [&click.t_map_imu, &click.t_odom_imu].map(|pose| pose.translation.x);
        assert!(poses[0] < PANIC, "the localization has failed");
        self.call(Call::Click(poses, stamps(submap)));
        vec![self.report(Decision::Click(Ok(())))]
    }
    fn refuse(&self, reason: ClickRefusal) -> Report {
        self.call(Refused(reason));
        self.report(Decision::Click(Err(reason)))
    }
    fn start(&mut self, submap: &SubMap, go_on: &mut dyn FnMut() -> bool) -> Option<Report> {
        self.call(Start(stamps(submap)));
        let begin = Instant::now();
        let is_running = || match &self.search {
            Search::Nothing => false,
            Search::Time(time) => begin.elapsed() < *time,
            Search::Blocked(end) => !end.load(Ordering::Relaxed),
        };
        let mut failure = GlobalInitializationFailure::NoCandidate;
        while is_running() {
            thread::sleep(Duration::from_millis(1));
            if !go_on() {
                failure = GlobalInitializationFailure::Stopped(StopReason::Cancelled);
                break;
            }
        }
        Some(self.report(Decision::Start(Err(failure))))
    }
}

type Calls = Arc<Mutex<Vec<Call>>>;

/// `click_timeout`: only if it is another one than usual
fn open_with(
    start: Option<AutomaticStart>,
    search: Search,
    execution: Execution,
    click_timeout: Option<Duration>,
) -> (Pipeline, Calls) {
    let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden/data/config/input");
    let config = GlobalConfig::open(&config).unwrap();
    let calls = Calls::default();
    let localization = FakeLocalization {
        calls: calls.clone(),
        search,
        last_scan: None,
    };
    let mut stages = Stages::new_localization(
        Box::<FakeOdometry>::default(),
        Box::<FakeSubMapping>::default(),
        Box::new(localization),
        start,
    );
    if let Some(timeout) = click_timeout {
        stages.sub_mapping.click_timeout = timeout;
    }
    let input = SensorInput::open(&config).unwrap();
    (Pipeline::new(input, stages, execution), calls)
}

fn open(start: Option<AutomaticStart>, search: Search, execution: Execution) -> (Pipeline, Calls) {
    open_with(start, search, execution, None)
}

/// A scan without points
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
            nanosec: 0,
        },
        frame_id: String::new(),
        height: 1,
        width: 0,
        fields: vec![field("x", 0), field("y", 4), field("z", 8)],
        is_bigendian: false,
        point_step: 12,
        row_step: 0,
        data: Vec::new(),
    }
}

fn guess(at: f64) -> Guess {
    Guess {
        t_map_lidar: x(at),
        floor_height: None,
    }
}

/// Plays `num_scans` scans. The clicks come after the scans with these stamps, at these places.
fn play(pipeline: &mut Pipeline, num_scans: usize, clicks: &[(f64, f64)]) -> Result<(), String> {
    for (_, at) in clicks.iter().filter(|(after, _)| *after < 0.0) {
        pipeline.relocalize(guess(*at))?;
    }
    for i in 0..num_scans {
        let stamp = i as f64;
        pipeline.insert_points(&scan(stamp))?;
        pipeline.insert_imu(stamp + 0.5, Vector3::z(), Vector3::zeros())?;
        for (_, at) in clicks.iter().filter(|(after, _)| *after == stamp) {
            pipeline.relocalize(guess(*at))?;
        }
    }
    Ok(())
}

/// Plays scans with [`Execution::Live`] so slowly that none is dropped.
fn play_live(pipeline: &mut Pipeline, scans: std::ops::Range<usize>) {
    let live = pipeline.live().unwrap().clone();
    for i in scans {
        assert_eq!(pipeline.insert_points(&scan(i as f64)), Ok(true));
        wait(|| live.num_processed_scans() == i + 1);
    }
}

const REPRODUCIBLE: [Execution; 3] = [
    Execution::OneThread,
    Execution::ThreadPerStage,
    Execution::Watched,
];

/// The calls without the poses, which are the same with any way of execution.
fn run(start: Option<AutomaticStart>, num_scans: usize, clicks: &[(f64, f64)]) -> Vec<Call> {
    let mut results = REPRODUCIBLE.map(|execution| {
        let (mut pipeline, calls) = open(start, Search::Nothing, execution);
        play(&mut pipeline, num_scans, clicks).unwrap();
        let live = pipeline.live().unwrap().clone();
        let finished = pipeline.finish().unwrap();
        assert!(finished.mapping.submaps().is_empty());
        let reports: Vec<_> = std::iter::from_fn(|| live.take_report()).collect();
        let calls = calls.lock().unwrap().clone();
        let num_poses = calls.iter().filter(|call| matches!(call, Pose(_))).count();
        assert_eq!(num_poses, num_scans.saturating_sub(2));
        assert_eq!(reports.len(), calls.len() - num_poses);
        (calls, reports)
    });
    assert!(results[0] == results[1] && results[0] == results[2]);
    let calls = std::mem::take(&mut results[0].0);
    calls
        .into_iter()
        .filter(|call| !matches!(call, Pose(_)))
        .collect()
}

fn frames(range: std::ops::RangeInclusive<u32>) -> Vec<f64> {
    range.map(f64::from).collect()
}

/// The submap is closed at once, and the next one starts with the frames after it.
#[test]
fn a_click_closes_the_submap() {
    // The scan 9 is the third one after the first submap.
    let calls = run(None, 17, &[(9.0, 30.0)]);
    let expected = [
        Submap(frames(2..=6)),
        Call::Click([30.0 + LIDAR_TO_IMU, 9.0], frames(7..=7)),
        Submap(frames(8..=12)),
        Submap(frames(13..=16)),
    ];
    assert_eq!(calls, expected);
}

#[test]
fn clicks_that_come_too_early() {
    let no_odometry = Refused(ClickRefusal::NoOdometry);
    let calls = run(None, 6, &[(-1.0, 10.0), (1.0, 11.0), (2.0, 12.0)]);
    let expected = [
        // There is no scan, or the odometry initializes.
        no_odometry.clone(),
        no_odometry.clone(),
        // There is a pose, but no frame yet. The click waits for the first one, with the pose that it came with.
        Call::Click([12.0 + LIDAR_TO_IMU, 2.0], frames(2..=2)),
        Submap(frames(3..=5)),
    ];
    assert_eq!(calls, expected);

    // A new click replaces one that waits, but not one that was refused or is done.
    let calls = run(
        None,
        6,
        &[(2.0, 10.0), (3.0, 11.0), (3.0, 12.0), (4.0, 13.0)],
    );
    let replaced = Refused(ClickRefusal::Replaced);
    let expected = [
        replaced.clone(),
        replaced.clone(),
        Call::Click([12.0 + LIDAR_TO_IMU, 3.0], frames(2..=2)),
        // Here the frames were just used up.
        Call::Click([13.0 + LIDAR_TO_IMU, 4.0], frames(3..=3)),
        Submap(frames(4..=5)),
    ];
    assert_eq!(calls, expected);

    // The end of the input
    let calls = run(None, 1, &[(0.0, 10.0)]);
    assert_eq!(calls, [no_odometry]);
}

/// They copy the frames, and do not change the submaps.
#[test]
fn attempts_without_a_click() {
    let start = Some(AutomaticStart {
        interval: 3.0,
        max_attempts: 3,
    });
    let calls = run(start, 16, &[]);
    let expected = [
        Start(frames(2..=2)),
        Start(frames(2..=5)),
        Submap(frames(2..=6)),
        Start(frames(7..=8)),
        Submap(frames(7..=11)),
        Submap(frames(12..=15)),
    ];
    assert_eq!(calls, expected);

    // A click ends them, but not one that came to nothing.
    let calls = run(start, 16, &[(1.0, 10.0), (6.0, 10.0)]);
    let expected = [
        Refused(ClickRefusal::NoOdometry),
        Start(frames(2..=2)),
        Call::Click([10.0 + LIDAR_TO_IMU, 6.0], frames(2..=4)),
        Submap(frames(5..=9)),
        Submap(frames(10..=14)),
        Submap(frames(15..=15)),
    ];
    assert_eq!(calls, expected);
}

/// Waits until `f` is true.
fn wait(mut f: impl FnMut() -> bool) {
    let start = Instant::now();
    while !f() {
        assert!(start.elapsed() < Duration::from_secs(20));
        thread::sleep(Duration::from_millis(1));
    }
}

/// Only on a robot: otherwise the result would depend on timing.
#[test]
fn a_click_stops_a_running_search_only_if_live() {
    for (execution, is_stopped) in [(Execution::Live, true), (Execution::ThreadPerStage, false)] {
        let time = Duration::from_millis(if is_stopped { 20_000 } else { 200 });
        let start = Some(AutomaticStart::default());
        let (mut pipeline, calls) = open(start, Search::Time(time), execution);
        play(&mut pipeline, 5, &[]).unwrap();
        wait(|| calls.lock().unwrap().contains(&Start(frames(2..=2))));
        pipeline.relocalize(guess(10.0)).unwrap();
        let live = pipeline.live().unwrap().clone();
        pipeline.finish().unwrap();
        let [first, second] = std::array::from_fn(|_| live.take_report().unwrap().decision);
        let failure = if is_stopped {
            GlobalInitializationFailure::Stopped(StopReason::Cancelled)
        } else {
            GlobalInitializationFailure::NoCandidate
        };
        assert_eq!(first, Decision::Start(Err(failure)));
        assert_eq!(second, Decision::Click(Ok(())));
    }
}

/// If the sensors stop, no frame comes for a click that has none. This happens after a submap is complete, and after another
/// click. In a bag, the end of the input answers it.
#[test]
fn a_click_without_new_input() {
    let timeout = Duration::from_millis(50);
    let (mut pipeline, _) = open_with(None, Search::Nothing, Execution::Live, Some(timeout));
    let live = pipeline.live().unwrap().clone();
    let click = |pipeline: &mut Pipeline| {
        while live.take_report().is_some() {}
        pipeline.relocalize(guess(10.0)).unwrap();
        let mut decision = None;
        wait(|| {
            decision = live.take_report().map(|report| report.decision);
            decision.is_some()
        });
        decision.unwrap()
    };
    let no_points = Decision::Click(Err(ClickRefusal::NoPoints));
    // The frames 2 to 6 have just become a submap.
    play_live(&mut pipeline, 0..9);
    wait(|| live.take_report().is_some());
    assert_eq!(click(&mut pipeline), no_points);
    // The sensors are back.
    play_live(&mut pipeline, 9..11);
    assert_eq!(click(&mut pipeline), Decision::Click(Ok(())));
    assert_eq!(click(&mut pipeline), no_points);

    // Without `Live` the result must not depend on the time.
    let (mut pipeline, calls) = open_with(
        None,
        Search::Nothing,
        Execution::ThreadPerStage,
        Some(Duration::ZERO),
    );
    play(&mut pipeline, 9, &[(8.0, 10.0)]).unwrap();
    thread::sleep(timeout);
    pipeline.insert_points(&scan(9.0)).unwrap();
    pipeline.finish().unwrap();
    let click = Call::Click([10.0 + LIDAR_TO_IMU, 8.0], frames(7..=7));
    assert!(calls.lock().unwrap().contains(&click));
}

/// The search takes as long as 200 s of data. The queue to the localization has to be long enough for that, and the odometry
/// goes on.
#[test]
fn a_long_search_does_not_hold_up_the_odometry() {
    const NUM_SCANS: usize = 2000;
    let end = Arc::new(AtomicBool::new(false));
    let start = Some(AutomaticStart::default());
    let (mut pipeline, _) = open(start, Search::Blocked(end.clone()), Execution::Live);
    let live = pipeline.live().unwrap().clone();
    for i in 0..NUM_SCANS {
        let stamp = i as f64;
        assert_eq!(pipeline.insert_points(&scan(stamp)), Ok(true));
        for k in 0..20 {
            let stamp = stamp + 0.05 * f64::from(k);
            let inserted = pipeline.insert_imu(stamp, Vector3::z(), Vector3::zeros());
            assert_eq!(inserted, Ok(true));
        }
        wait(|| live.num_processed_scans() == i + 1);
    }
    assert!(live.take_report().is_none());
    end.store(true, Ordering::Relaxed);
    pipeline.finish().unwrap();
    // The other attempts follow, and all submaps.
    assert_eq!(
        std::iter::from_fn(|| live.take_report()).count(),
        5 + (NUM_SCANS - 2).div_ceil(5)
    );
}

#[test]
fn a_panic_in_the_localization() {
    for execution in [
        Execution::OneThread,
        Execution::ThreadPerStage,
        Execution::Live,
    ] {
        let (mut pipeline, _) = open(None, Search::Nothing, execution);
        let play = || {
            let result = play(&mut pipeline, 1000, &[(6.0, PANIC)]);
            result.and_then(|()| pipeline.finish().map(|_| ()))
        };
        // Without threads it goes through to the caller, as those of the other stages.
        if execution == Execution::OneThread {
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(play)).is_err());
        } else {
            let error = play().unwrap_err();
            assert!(
                error.contains("localization: the localization has failed"),
                "{error}"
            );
        }
    }
}

/// The sensors may stop right after the click that fails.
#[test]
fn an_error_without_new_input() {
    let (mut pipeline, _) = open(None, Search::Nothing, Execution::Live);
    play_live(&mut pipeline, 0..10);
    pipeline.check().unwrap();
    pipeline.relocalize(guess(PANIC)).unwrap();
    let begin = Instant::now();
    let error = loop {
        match pipeline.check() {
            Ok(()) => thread::sleep(Duration::from_millis(1)),
            Err(error) => break error,
        }
        assert!(begin.elapsed() < Duration::from_secs(10));
    };
    assert!(
        error.contains("localization: the localization has failed"),
        "{error}"
    );
    assert!(pipeline.has_stopped());
    assert!(pipeline.check().is_err());
}

#[test]
fn live_results() {
    let (mut pipeline, _) = open(None, Search::Nothing, Execution::OneThread);
    let live = pipeline.live().unwrap().clone();
    // The map is there from the beginning, and comes once.
    assert_eq!(live.take_map().unwrap().submaps[0].t_map_origin, x(7.0));
    play(&mut pipeline, 5, &[]).unwrap();
    assert_eq!(live.t_map_odom(), None);
    pipeline.relocalize(guess(10.0)).unwrap();
    assert_eq!(live.t_map_odom(), Some(x(104.0)));
    assert_eq!(live.take_report().unwrap().stamp, Some(4.0));
    assert!(live.take_map().is_none());
    assert_eq!(live.take_pose().unwrap().stamp, 2.0);
}
