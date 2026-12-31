//! [`LooseInitialization`] in a room, with IMU data that fits the motion exactly.

use glim_imu::{ImuNoise, ImuSample};
use glim_lie::{Pose3, so3};
use glim_odometry::{InitialState, LooseInitialization};
use glim_points::find_neighbors;
use glim_preprocess::PreprocessedFrame;
use nalgebra::Vector3;

/// The first one, in seconds. Scans come every 0.1 s, IMU samples every 0.01 s.
const START: f64 = 100.0;

/// What a sensor with the pose `t_world_lidar` sees of the walls, the floor and the ceiling of a room.
fn room(stamp: f64, t_world_lidar: &Pose3) -> PreprocessedFrame {
    let mut points = Vec::new();
    for i in -20..=20 {
        for j in -20..=20 {
            let (a, b) = (f64::from(i) * 0.25, f64::from(j) * 0.25);
            points.extend([Vector3::new(5.0, a, b), Vector3::new(-6.0, a, b)]);
            points.extend([Vector3::new(a, 5.5, b), Vector3::new(a, -7.0, b)]);
            points.extend([Vector3::new(a, b, 3.0), Vector3::new(a, b, -1.0)]);
        }
    }
    let t_lidar_world = t_world_lidar.inverse();
    for point in &mut points {
        *point = t_lidar_world.transform_from(point);
    }
    frame(stamp, points)
}

fn frame(stamp: f64, points: Vec<Vector3<f64>>) -> PreprocessedFrame {
    PreprocessedFrame {
        stamp,
        scan_end_time: stamp,
        times: vec![0.0; points.len()],
        intensities: Vec::new(),
        neighbors: find_neighbors(&points, 10),
        points,
    }
}

/// The IMU is 0.1 m behind the LiDAR.
fn t_lidar_imu() -> Pose3 {
    Pose3::new(nalgebra::Matrix3::identity(), Vector3::new(-0.1, 0.0, 0.0))
}

/// With 1 s of IMU data: a sensor that does not turn and has no acceleration but gravity.
fn estimation(t_world_lidar: &Pose3) -> LooseInitialization {
    estimation_with(100, t_world_lidar)
}

/// The IMU data ends `num_steps` * 0.01 s after the first scan.
fn estimation_with(num_steps: i32, t_world_lidar: &Pose3) -> LooseInitialization {
    let noise = ImuNoise {
        accelerometer: 0.05,
        gyroscope: 0.02,
        integration: 0.001,
    };
    let mut estimation = LooseInitialization::new(t_lidar_imu(), 1.0, noise);
    for i in 0..=num_steps {
        estimation.insert_imu(ImuSample {
            stamp: START + f64::from(i) * 0.01,
            acceleration: t_world_lidar.rotation.transpose() * Vector3::new(0.0, 0.0, 9.81),
            angular_velocity: Vector3::zeros(),
        });
    }
    estimation
}

/// Inserts the scans 0 to 10 of a sensor with this orientation, which moves with `velocity`.
fn run(rotation: Vector3<f64>, velocity: Vector3<f64>) -> InitialState {
    let pose = |time: f64| Pose3::new(so3::exp(&rotation), velocity * time);
    let mut estimation = estimation(&pose(0.0));
    for i in 0..=10 {
        assert_eq!(estimation.initial_state(), None, "before scan {i}");
        let time = f64::from(i) * 0.1;
        // The last one has to be at least 1 s after the first one, also after rounding.
        let stamp = START + if i == 10 { 1.0 } else { time };
        estimation.insert_frame(&room(stamp, &pose(time)));
    }
    let state = estimation.initial_state().unwrap();
    assert_eq!(state.stamp, START + 1.0);
    state
}

/// The largest error of roll and pitch, in rad: how far the measured direction up is from the z axis.
fn tilt(state: &InitialState, rotation: Vector3<f64>) -> f64 {
    let up = state.t_world_imu.rotation * so3::exp(&rotation).transpose() * Vector3::z();
    up.xy().norm()
}

#[test]
fn standing_still() {
    let state = run(Vector3::zeros(), Vector3::zeros());
    let error = (state.t_world_imu.to_matrix() - Pose3::identity().to_matrix()).amax();
    assert!(error < 1e-6, "{error:e}");
    assert!(state.v_world_imu.amax() < 1e-6, "{}", state.v_world_imu);
    assert!(state.imu_bias.to_vector().amax() < 1e-6);
}

/// Less than 8.1 degrees, which only the optimization corrects, more than that, and almost upside down.
#[test]
fn standing_tilted() {
    for angle in [0.1, 0.5, 3.0] {
        let rotation = Vector3::new(0.6, -0.8, 0.0) * angle;
        let state = run(rotation, Vector3::zeros());
        let error = tilt(&state, rotation);
        assert!(error < 1e-4, "{angle} rad: {error:e}");
        assert!(state.v_world_imu.amax() < 1e-3, "{}", state.v_world_imu);
    }
}

/// The IMU does not feel this motion, only the LiDAR sees it.
#[test]
fn constant_speed() {
    let (rotation, velocity) = (Vector3::new(0.2, 0.1, 0.0), Vector3::new(1.0, 0.0, 0.2));
    let state = run(rotation, velocity);
    let error = tilt(&state, rotation);
    assert!(error < 1e-2, "{error:e}");
    // The world has another heading than the room, so only what does not depend on it is compared.
    let (v, moved) = (state.v_world_imu, state.t_world_imu.translation);
    assert!((v.norm() - velocity.norm()).abs() < 2e-2, "{v}");
    assert!((v.z - velocity.z).abs() < 2e-2, "{v}");
    assert!((moved - v).norm() < 2e-2, "{moved}, in 1 s with {v}");
}

#[test]
fn too_few_points() {
    let mut estimation = estimation(&Pose3::identity());
    let room = |stamp| room(stamp, &Pose3::identity());
    estimation.insert_frame(&frame(START - 1.0, vec![Vector3::x(); 49]));
    assert!(estimation.odometry().is_empty());
    estimation.insert_frame(&room(START));
    estimation.insert_frame(&frame(START + 1.0, Vec::new()));
    assert_eq!(estimation.odometry().len(), 1);
    // It does not count for the window, either.
    assert_eq!(estimation.initial_state(), None);
    estimation.insert_frame(&room(START + 1.0));
    assert!(estimation.initial_state().is_some());
}

/// It has to end at least 0.1 s after the first scan.
#[test]
fn too_little_imu_data() {
    // A negative number: there is none at all.
    for (num_steps, is_enough) in [(-1, false), (5, false), (20, true)] {
        let mut estimation = estimation_with(num_steps, &Pose3::identity());
        for stamp in [START, START + 1.0] {
            estimation.insert_frame(&room(stamp, &Pose3::identity()));
        }
        let state = estimation.initial_state();
        assert_eq!(state.is_some(), is_enough, "{num_steps} steps");
    }
}
