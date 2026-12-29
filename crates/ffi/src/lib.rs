//! The C interface of glim-rust, for programs that are not written in Rust.
//!
//! `include/glim.h` is generated from this file by `tests/header.rs`, with the comments. The rules that hold for
//! all functions are at the top of the header, which that test also contains.

// They are at the top of the header.
#![allow(clippy::missing_safety_doc)]

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::mem;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use glim_config::GlobalConfig;
use glim_lie::Pose3;
use glim_pipeline::{Execution, Failure, Finished, LiveMap, LiveScan, Pipeline, panic_message};
use glim_preprocess::{PointCloud2, PointField, Stamp};
use nalgebra::{Rotation3, UnitQuaternion, Vector3};
use serde_json::Value;

pub const GLIM_OK: i32 = 0;
/// The IMU sample or scan was not used: it is older than the one before, or the odometry is behind.
pub const GLIM_DROPPED: i32 = 1;
/// There is no new result, or no such parameter.
pub const GLIM_NOTHING: i32 = 2;
/// A null pointer, text that is not UTF-8, or a buffer that is too small.
pub const GLIM_ERROR_ARGUMENT: i32 = -1;
/// The configuration can not be read, or selects something that is not available.
pub const GLIM_ERROR_CONFIG: i32 = -2;
/// The point cloud can not be read. The next one may be better.
pub const GLIM_ERROR_MESSAGE: i32 = -3;
/// The processing has ended because of an error. `glim_save` still saves the map made so far.
pub const GLIM_ERROR_STOPPED: i32 = -4;
/// There is no map, or it can not be written.
pub const GLIM_ERROR_SAVE: i32 = -5;
/// A bug in glim-rust, or a configuration parameter of a wrong type. `glim_save` can still work.
pub const GLIM_ERROR_PANIC: i32 = -6;

/// A running SLAM.
pub struct GlimHandle {
    config: GlobalConfig,
    state: State,
    /// As returned by the last `glim_poll_scan`
    scan: Option<LiveScan>,
    /// As returned by the last `glim_poll_map`
    map: Option<LiveMap>,
}

enum State {
    Running(Box<Pipeline>),
    Ended {
        result: Result<Finished, Failure>,
        num_dropped_scans: usize,
    },
}

/// Transforms points of the child frame into the parent frame.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GlimPose {
    pub position: [f64; 3],
    /// Quaternion x, y, z, w
    pub orientation: [f64; 4],
}

/// Where the odometry sees the robot, at the beginning of a scan.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GlimOdometry {
    /// In seconds
    pub stamp: f64,
    /// The pose of the IMU in the odometry frame. It is continuous, but drifts.
    pub t_odom_imu: GlimPose,
    /// The velocity of the IMU, in the odometry frame
    pub v_odom_imu: [f64; 3],
    /// The angular velocity of the IMU in its own frame, without the bias, in rad/s
    pub angular_velocity: [f64; 3],
    /// The pose of the LiDAR in the IMU frame, from the configuration. It never changes.
    pub t_imu_lidar: GlimPose,
}

/// The points of a scan, after the preprocessing and without the motion of the sensor.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GlimScan {
    /// In seconds, the same as in the `GlimOdometry` of the scan
    pub stamp: f64,
    pub num_points: usize,
}

/// The state of the map.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GlimMap {
    /// Corrects the drift of the odometry. The identity until there is a map.
    pub t_map_odom: GlimPose,
    pub num_submaps: usize,
    /// In all submaps together
    pub num_points: usize,
}

/// Describes one value of each point, for example `x`.
#[repr(C)]
pub struct GlimPointField {
    pub name: *const c_char,
    /// In bytes, from the start of the point
    pub offset: u32,
    /// 2: uint8, 4: uint16, 6: uint32, 7: float32, 8: float64
    pub datatype: u8,
    /// Number of values
    pub count: u32,
}

/// A point cloud that belongs to the caller: `height * width` points of `point_step` bytes each, without gaps. The
/// library needs the fields x, y and z. It also looks for the time of the points (t, time, time_stamp or timestamp)
/// and for the intensity (`intensity_field` in `config_sensors.json`).
#[repr(C)]
pub struct GlimPointCloudView {
    pub stamp_sec: i32,
    pub stamp_nanosec: u32,
    pub height: u32,
    pub width: u32,
    pub fields: *const GlimPointField,
    pub num_fields: usize,
    pub is_bigendian: bool,
    pub point_step: u32,
    pub row_step: u32,
    pub data: *const u8,
    /// In bytes
    pub data_size: usize,
}

/// Starts the SLAM with a directory of GLIM configuration files. Writes a handle for the other functions to
/// `handle`, or null if there is an error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glim_create(
    config_dir: *const c_char,
    handle: *mut *mut GlimHandle,
) -> i32 {
    guard(|| {
        let handle = unsafe { mutable(handle) }?;
        *handle = std::ptr::null_mut();
        let directory = unsafe { text(config_dir) }?;
        let open = || {
            let config = GlobalConfig::open(Path::new(directory))?;
            let pipeline = Pipeline::open(&config, Execution::Live)?;
            Ok(GlimHandle {
                config,
                state: State::Running(Box::new(pipeline)),
                scan: None,
                map: None,
            })
        };
        let opened = open().map_err(|error| (GLIM_ERROR_CONFIG, error))?;
        *handle = Box::into_raw(Box::new(opened));
        Ok(GLIM_OK)
    })
}

/// Frees the handle, which may be null. Without `glim_save` before it the map is lost. Waits until the messages
/// that were already inserted are processed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glim_destroy(handle: *mut GlimHandle) {
    guard(|| {
        if !handle.is_null() {
            let mut handle = unsafe { Box::from_raw(handle) };
            handle.finish();
        }
        Ok(GLIM_OK)
    });
}

/// Writes a parameter of the configuration to `buffer`, as text with a zero at the end. `path` is the file, the module
/// and the name, for example `config_odometry/odometry_estimation/so_name`. The names of nested groups follow the
/// same way. `GLIM_NOTHING` if the parameter does not exist.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glim_parameter(
    handle: *const GlimHandle,
    path: *const c_char,
    buffer: *mut c_char,
    buffer_size: usize,
) -> i32 {
    guard(|| {
        let handle = unsafe { shared(handle) }?;
        let path = unsafe { text(path) }?;
        let mut names = path.split('/');
        let (Some(file), Some(module), Some(name)) = (names.next(), names.next(), names.next())
        else {
            return Err((
                GLIM_ERROR_ARGUMENT,
                format!("{path} is not file/module/name"),
            ));
        };
        let file = handle.config.load(file);
        let file = file.map_err(|error| (GLIM_ERROR_CONFIG, error))?;
        let mut value: Option<Value> = file.get(module, name);
        for name in names {
            value = value.and_then(|mut group| group.get_mut(name).map(Value::take));
        }
        let text = match value {
            None => return Ok(GLIM_NOTHING),
            Some(Value::String(text)) => text,
            Some(other) => other.to_string(),
        };
        let text = CString::new(text).map_err(|e| (GLIM_ERROR_CONFIG, e.to_string()))?;
        let bytes = text.as_bytes_with_nul();
        check_capacity(buffer_size, bytes.len())?;
        unsafe { copy_to(buffer, bytes.iter().map(|&byte| byte as c_char)) }?;
        Ok(GLIM_OK)
    })
}

/// Inserts an IMU sample. `stamp` is in seconds, `acceleration` in m/s² or g, `angular_velocity` in rad/s. The
/// last two have 3 elements. Never waits for the processing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glim_insert_imu(
    handle: *mut GlimHandle,
    stamp: f64,
    acceleration: *const f64,
    angular_velocity: *const f64,
) -> i32 {
    guard(|| {
        let handle = unsafe { mutable(handle) }?;
        let acceleration = unsafe { shared(acceleration.cast::<[f64; 3]>()) }?;
        let angular_velocity = unsafe { shared(angular_velocity.cast::<[f64; 3]>()) }?;
        let pipeline = handle.pipeline()?;
        let inserted = pipeline.insert_imu(
            stamp,
            Vector3::from(*acceleration),
            Vector3::from(*angular_velocity),
        );
        insert_result(pipeline, inserted)
    })
}

/// Inserts a scan. Preprocesses it, but never waits for the processing after that. If the odometry is behind, the
/// scan is dropped and counted, see `glim_num_dropped_scans`. The data is only read during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glim_insert_points(
    handle: *mut GlimHandle,
    points: *const GlimPointCloudView,
) -> i32 {
    guard(|| {
        let handle = unsafe { mutable(handle) }?;
        let message = unsafe { copy_message(shared(points)?) }?;
        let pipeline = handle.pipeline()?;
        let inserted = pipeline.insert_points(&message);
        insert_result(pipeline, inserted)
    })
}

/// How many scans were dropped, because the odometry was behind. 0 if the handle is null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glim_num_dropped_scans(handle: *const GlimHandle) -> u64 {
    let count = unsafe { handle.as_ref() }.map(|handle| match &handle.state {
        State::Running(pipeline) => pipeline.num_dropped_scans(),
        State::Ended {
            num_dropped_scans, ..
        } => *num_dropped_scans,
    });
    count.unwrap_or(0) as u64
}

/// Takes the oldest pose of the odometry that was not taken yet. There is one for each scan after the
/// initialization. `GLIM_NOTHING` if there is none, or after `glim_save`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glim_poll_odometry(
    handle: *mut GlimHandle,
    odometry: *mut GlimOdometry,
) -> i32 {
    guard(|| {
        let handle = unsafe { mutable(handle) }?;
        let odometry = unsafe { mutable(odometry) }?;
        let State::Running(pipeline) = &handle.state else {
            return Ok(GLIM_NOTHING);
        };
        let Some(pose) = pipeline.live().and_then(|live| live.take_pose()) else {
            return Ok(GLIM_NOTHING);
        };
        *odometry = GlimOdometry {
            stamp: pose.stamp,
            t_odom_imu: (&pose.t_odom_imu).into(),
            v_odom_imu: pose.v_odom_imu.into(),
            angular_velocity: pose.angular_velocity.into(),
            t_imu_lidar: (&pose.t_lidar_imu.inverse()).into(),
        };
        Ok(GLIM_OK)
    })
}

/// Tells if there is a newer scan than at the last call. Scans in between are lost. `GLIM_NOTHING` if there is none, or
/// after `glim_save`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glim_poll_scan(handle: *mut GlimHandle, scan: *mut GlimScan) -> i32 {
    guard(|| {
        let handle = unsafe { mutable(handle) }?;
        let out = unsafe { mutable(scan) }?;
        let State::Running(pipeline) = &handle.state else {
            return Ok(GLIM_NOTHING);
        };
        let Some(scan) = pipeline.live().and_then(|live| live.take_scan()) else {
            return Ok(GLIM_NOTHING);
        };
        *out = GlimScan {
            stamp: scan.stamp,
            num_points: scan.points.len(),
        };
        handle.scan = Some(scan);
        Ok(GLIM_OK)
    })
}

/// Writes x, y, z of the points in the IMU frame at the stamp of the scan, as of the last `glim_poll_scan`. `xyz`
/// needs space for 3 * `num_points` floats, which `capacity` has to confirm.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glim_scan_points(
    handle: *const GlimHandle,
    xyz: *mut f32,
    capacity: usize,
) -> i32 {
    guard(|| {
        let Some(scan) = &unsafe { shared(handle) }?.scan else {
            return Ok(GLIM_NOTHING);
        };
        check_capacity(capacity, 3 * scan.points.len())?;
        unsafe { copy_points(xyz, scan.points.iter().copied()) }?;
        Ok(GLIM_OK)
    })
}

/// Tells if the global mapping has changed the map since the last call, by a new submap or an optimization.
/// `GLIM_NOTHING` if it has not, or after `glim_save`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glim_poll_map(handle: *mut GlimHandle, map: *mut GlimMap) -> i32 {
    guard(|| {
        let handle = unsafe { mutable(handle) }?;
        let out = unsafe { mutable(map) }?;
        let State::Running(pipeline) = &handle.state else {
            return Ok(GLIM_NOTHING);
        };
        let Some(map) = pipeline.live().and_then(|live| live.take_map()) else {
            return Ok(GLIM_NOTHING);
        };
        *out = GlimMap {
            t_map_odom: (&map.t_map_odom).into(),
            num_submaps: map.submaps.len(),
            num_points: map.submaps.iter().map(|submap| submap.points.len()).sum(),
        };
        handle.map = Some(map);
        Ok(GLIM_OK)
    })
}

/// Writes the poses of the submap origins in the map frame, as of the last `glim_poll_map`. `poses` needs space
/// for `num_submaps`, which `capacity` has to confirm.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glim_submap_poses(
    handle: *const GlimHandle,
    poses: *mut GlimPose,
    capacity: usize,
) -> i32 {
    guard(|| {
        let Some(map) = &unsafe { shared(handle) }?.map else {
            return Ok(GLIM_NOTHING);
        };
        check_capacity(capacity, map.submaps.len())?;
        let origins = map.submaps.iter().map(|submap| &submap.t_map_origin);
        unsafe { copy_to(poses, origins.map(GlimPose::from)) }?;
        Ok(GLIM_OK)
    })
}

/// Writes x, y, z of all points in the map frame, as of the last `glim_poll_map`. `xyz` needs space for
/// 3 * `num_points` floats, which `capacity` has to confirm.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glim_map_points(
    handle: *const GlimHandle,
    xyz: *mut f32,
    capacity: usize,
) -> i32 {
    guard(|| {
        let Some(map) = &unsafe { shared(handle) }?.map else {
            return Ok(GLIM_NOTHING);
        };
        let num_points: usize = map.submaps.iter().map(|submap| submap.points.len()).sum();
        check_capacity(capacity, 3 * num_points)?;
        let points = map.submaps.iter().flat_map(|submap| {
            let points = submap.points.iter();
            points.map(|point| submap.t_map_origin.transform_from(&point.cast()))
        });
        unsafe { copy_points(xyz, points) }?;
        Ok(GLIM_OK)
    })
}

/// Processes what was inserted so far, improves the map a last time and writes it to a directory. This can take
/// long. Afterwards no more data can be inserted, but the function can be called again, for example with another
/// directory.
///
/// `GLIM_ERROR_STOPPED` means that the processing has failed at some point. The map up to there is written in this
/// case too.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glim_save(handle: *mut GlimHandle, map_dir: *const c_char) -> i32 {
    guard(|| {
        let handle = unsafe { mutable(handle) }?;
        let directory = unsafe { text(map_dir) }?;
        let (finished, error) = match handle.finish() {
            Ok(finished) => (Some(finished), None),
            Err(failure) => (failure.so_far.as_ref(), Some(&failure.error)),
        };
        let because = error.map(|error| format!(": {error}")).unwrap_or_default();
        let mapping = finished.map(|finished| &finished.mapping);
        let Some(mapping) = mapping.filter(|mapping| !mapping.submaps().is_empty()) else {
            return Err((GLIM_ERROR_SAVE, format!("there is no map{because}")));
        };
        mapping
            .save(Path::new(directory))
            .map_err(|e| (GLIM_ERROR_SAVE, format!("{directory}: {e}")))?;
        match error {
            None => Ok(GLIM_OK),
            Some(error) => Err((GLIM_ERROR_STOPPED, error.clone())),
        }
    })
}

/// The message for the last negative return value in this thread. Valid until the next one.
#[unsafe(no_mangle)]
pub extern "C" fn glim_last_error() -> *const c_char {
    LAST_ERROR.with_borrow(|error| error.as_ptr())
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::default();
}

/// A code and its message
type Error = (i32, String);

/// Runs the body of a function. Neither a panic nor an error leaves it other than as a code.
fn guard(body: impl FnOnce() -> Result<i32, Error>) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(body));
    let result = result.unwrap_or_else(|panic| Err((GLIM_ERROR_PANIC, panic_message(panic))));
    result.unwrap_or_else(|(code, message)| {
        let message = CString::new(message.replace('\0', " ")).expect("without zeros");
        LAST_ERROR.set(message);
        code
    })
}

impl GlimHandle {
    fn pipeline(&mut self) -> Result<&mut Pipeline, Error> {
        match &mut self.state {
            State::Running(pipeline) => Ok(pipeline),
            State::Ended { .. } => Err((
                GLIM_ERROR_STOPPED,
                "the map was already finished to save it".into(),
            )),
        }
    }

    /// Ends the threads, if that has not happened yet.
    fn finish(&mut self) -> &Result<Finished, Failure> {
        let placeholder = State::Ended {
            result: Err(Failure::default()),
            num_dropped_scans: 0,
        };
        self.state = match mem::replace(&mut self.state, placeholder) {
            State::Running(pipeline) => State::Ended {
                num_dropped_scans: pipeline.num_dropped_scans(),
                result: pipeline.finish_or_rescue(),
            },
            ended => ended,
        };
        match &self.state {
            State::Ended { result, .. } => result,
            State::Running(_) => unreachable!(),
        }
    }
}

fn insert_result(pipeline: &Pipeline, inserted: Result<bool, String>) -> Result<i32, Error> {
    match inserted {
        Ok(true) => Ok(GLIM_OK),
        Ok(false) => Ok(GLIM_DROPPED),
        Err(error) if pipeline.has_stopped() => Err((GLIM_ERROR_STOPPED, error)),
        Err(error) => Err((GLIM_ERROR_MESSAGE, error)),
    }
}

impl From<&Pose3> for GlimPose {
    fn from(pose: &Pose3) -> Self {
        let rotation = Rotation3::from_matrix_unchecked(pose.rotation);
        Self {
            position: pose.translation.into(),
            orientation: UnitQuaternion::from_rotation_matrix(&rotation)
                .coords
                .into(),
        }
    }
}

fn null() -> Error {
    (GLIM_ERROR_ARGUMENT, "an argument is null".into())
}

unsafe fn shared<'a, T>(pointer: *const T) -> Result<&'a T, Error> {
    unsafe { pointer.as_ref() }.ok_or_else(null)
}

unsafe fn mutable<'a, T>(pointer: *mut T) -> Result<&'a mut T, Error> {
    unsafe { pointer.as_mut() }.ok_or_else(null)
}

unsafe fn text<'a>(pointer: *const c_char) -> Result<&'a str, Error> {
    if pointer.is_null() {
        return Err(null());
    }
    let text = unsafe { CStr::from_ptr(pointer) }.to_str();
    text.map_err(|e| (GLIM_ERROR_ARGUMENT, e.to_string()))
}

/// An array that may be null if it is empty.
unsafe fn array<'a, T>(pointer: *const T, length: usize) -> Result<&'a [T], Error> {
    match (pointer.is_null(), length) {
        (_, 0) => Ok(&[]),
        (true, _) => Err(null()),
        (false, _) => Ok(unsafe { std::slice::from_raw_parts(pointer, length) }),
    }
}

/// The caller has checked that there is enough space. The memory may be uninitialized.
unsafe fn copy_to<T>(out: *mut T, values: impl Iterator<Item = T>) -> Result<(), Error> {
    if out.is_null() {
        return Err(null());
    }
    for (i, value) in values.enumerate() {
        unsafe { out.add(i).write(value) };
    }
    Ok(())
}

unsafe fn copy_points(
    xyz: *mut f32,
    points: impl Iterator<Item = Vector3<f64>>,
) -> Result<(), Error> {
    let coordinates = points.flat_map(|point| [point.x, point.y, point.z].map(|v| v as f32));
    unsafe { copy_to(xyz, coordinates) }
}

fn check_capacity(capacity: usize, needed: usize) -> Result<(), Error> {
    if capacity < needed {
        let error = format!("there is space for {capacity} elements, but {needed} are needed");
        return Err((GLIM_ERROR_ARGUMENT, error));
    }
    Ok(())
}

unsafe fn copy_message(view: &GlimPointCloudView) -> Result<PointCloud2, Error> {
    let fields = unsafe { array(view.fields, view.num_fields) }?.iter();
    let fields = fields.map(|field| {
        Ok(PointField {
            name: unsafe { text(field.name) }?.to_string(),
            offset: field.offset,
            datatype: field.datatype,
            count: field.count,
        })
    });
    Ok(PointCloud2 {
        stamp: Stamp {
            sec: view.stamp_sec,
            nanosec: view.stamp_nanosec,
        },
        frame_id: String::new(),
        height: view.height,
        width: view.width,
        fields: fields.collect::<Result<_, Error>>()?,
        is_bigendian: view.is_bigendian,
        point_step: view.point_step,
        row_step: view.row_step,
        data: unsafe { array(view.data, view.data_size) }?.to_vec(),
    })
}
