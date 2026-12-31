//! Draws the map while it is being made, or while the robot drives in it, with Rerun (<https://rerun.io>).
//!
//! ```text
//! map                        fixed
//! ├── submaps/<i>            points, colored by height. Moves when the global mapping corrects it
//! └── odom                   moves with every correction of the drift
//!     ├── trajectory/<i>     where the IMU was, 100 scans each
//!     └── imu
//!         └── scan           points of the newest scan
//! ```

use glim_lie::Pose3;
use glim_pipeline::{Live, LiveMap, LiveScan, ScanPose};
use nalgebra::Vector3;
use rerun::{
    Color, LineStrips3D, Points3D, RecordingStream, RecordingStreamBuilder, Transform3D,
    TransformAxes3D,
};

use crate::Drawing;

pub struct Viewer {
    rec: RecordingStream,
    num_submaps: usize,
    trajectory: Vec<[f32; 3]>,
    num_scans: usize,
    /// Of a localization
    t_map_odom: Option<Pose3>,
}

type Result<T> = std::result::Result<T, String>;

const SCANS_PER_LINE: usize = 100;

impl Viewer {
    /// The window is a program of its own, `rerun`, which has to be installed. It also shows the files.
    pub fn open(drawing: &Drawing) -> Result<Self> {
        let builder = RecordingStreamBuilder::new("glim-rust");
        let rec = match drawing {
            Drawing::Window => builder.spawn(),
            Drawing::File(file) => builder.save(file),
        }
        .map_err(text)?;
        let up = rerun::ViewCoordinates::RIGHT_HAND_Z_UP();
        rec.log_static("map", &up).map_err(text)?;
        rec.log_static("map/odom/imu", &TransformAxes3D::new(1.0))
            .map_err(text)?;
        Ok(Self {
            rec,
            num_submaps: 0,
            trajectory: Vec::new(),
            num_scans: 0,
            t_map_odom: None,
        })
    }

    /// Draws what is new since the last call. The caller has taken the poses from `live`.
    ///
    /// Until a localization has found the robot, it is drawn as if it had started at the origin of the map.
    pub fn update(&mut self, live: &Live, poses: &[ScanPose]) -> Result<()> {
        for pose in poses {
            self.draw_pose(pose).map_err(text)?;
        }
        if let Some(scan) = live.take_scan() {
            self.draw_scan(&scan).map_err(text)?;
        }
        if let Some(map) = live.take_map() {
            self.draw_map(&map).map_err(text)?;
        }
        let t_map_odom = live.t_map_odom();
        if let Some(t_map_odom) = t_map_odom.filter(|_| t_map_odom != self.t_map_odom) {
            let log = self.rec.log("map/odom", &transform(&t_map_odom));
            log.map_err(text)?;
            self.t_map_odom = Some(t_map_odom);
        }
        Ok(())
    }

    fn draw_pose(&mut self, pose: &ScanPose) -> rerun::RecordingStreamResult<()> {
        self.rec
            .set_timestamp_secs_since_epoch("sensor_time", pose.stamp);
        self.rec.log("map/odom/imu", &transform(&pose.t_odom_imu))?;

        self.trajectory.push(to_f32(&pose.t_odom_imu.translation));
        self.rec.log(
            format!("map/odom/trajectory/{}", self.num_scans / SCANS_PER_LINE),
            &LineStrips3D::new([&self.trajectory]).with_colors([Color::from_rgb(240, 60, 60)]),
        )?;
        self.num_scans += 1;
        if self.num_scans.is_multiple_of(SCANS_PER_LINE) {
            // The next line begins where this one ends.
            self.trajectory.drain(..self.trajectory.len() - 1);
        }
        Ok(())
    }

    /// The points are in the IMU frame, so they move with its pose.
    fn draw_scan(&self, scan: &LiveScan) -> rerun::RecordingStreamResult<()> {
        self.rec
            .set_timestamp_secs_since_epoch("sensor_time", scan.stamp);
        self.rec.log(
            "map/odom/imu/scan",
            &Points3D::new(scan.points.iter().map(to_f32))
                .with_colors([Color::from_rgb(255, 160, 40)])
                .with_radii([rerun::Radius::new_ui_points(1.5)]),
        )
    }

    fn draw_map(&mut self, map: &LiveMap) -> rerun::RecordingStreamResult<()> {
        self.rec.log("map/odom", &transform(&map.t_map_odom))?;
        for (i, submap) in map.submaps.iter().enumerate() {
            let entity = format!("map/submaps/{i}");
            self.rec.log(&*entity, &transform(&submap.t_map_origin))?;
            if i >= self.num_submaps {
                let height = |p: &Vector3<f32>| submap.t_map_origin.transform_from(&p.cast()).z;
                self.rec.log(
                    &*entity,
                    &Points3D::new(submap.points.iter().map(|p| [p.x, p.y, p.z]))
                        .with_colors(submap.points.iter().map(|p| height_color(height(p))))
                        .with_radii([rerun::Radius::new_ui_points(0.6)]),
                )?;
            }
        }
        self.num_submaps = map.submaps.len();
        Ok(())
    }
}

fn text(error: impl std::fmt::Display) -> String {
    format!("rerun: {error}")
}

fn to_f32(p: &Vector3<f64>) -> [f32; 3] {
    [p.x as f32, p.y as f32, p.z as f32]
}

fn transform(pose: &Pose3) -> Transform3D {
    let rotation: [[f32; 3]; 3] = pose.rotation.map(|x| x as f32).into();
    Transform3D::from_translation_mat3x3(to_f32(&pose.translation), rotation)
}

/// Once around the color wheel every 40 m.
fn height_color(z: f64) -> Color {
    let phase = std::f64::consts::TAU * z / 40.0;
    let channel = |shift: f64| (155.0 + 75.0 * (phase + shift).cos()) as u8;
    Color::from_rgb(channel(2.6), channel(0.4), channel(-1.6))
}
