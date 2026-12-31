//! The vertical direction and the floor, for clouds whose own axes are tilted.

use glim_lie::Pose3;
use nalgebra::Vector3;

/// The vertical in the frame of a cloud, a unit vector that points up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Up(Vector3<f64>);

impl Up {
    /// `t_world_frame` can be the pose in the map or in the odometry, since both are level. Only its roll and
    /// pitch matter.
    pub fn in_frame(t_world_frame: &Pose3) -> Self {
        Self(t_world_frame.rotation.transpose() * Vector3::z())
    }

    pub fn direction(&self) -> &Vector3<f64> {
        &self.0
    }
}

/// Angle between the verticals of the map and the odometry, rad, if a frame has these two poses. Both are level, so it
/// is about 0 if the poses are right.
pub(crate) fn tilt(t_world_frame: &Pose3, t_odom_frame: &Pose3) -> f64 {
    let cos = Up::in_frame(t_world_frame)
        .0
        .dot(&Up::in_frame(t_odom_frame).0);
    cos.clamp(-1.0, 1.0).acos()
}

/// The points in the axes of the world, relative to the origin of the submap: `z` is the height above the origin.
pub fn level_points<'a>(
    points: impl IntoIterator<Item = Vector3<f64>> + 'a,
    t_world_origin: &Pose3,
) -> impl Iterator<Item = Vector3<f64>> + 'a {
    let rotation = t_world_origin.rotation;
    points.into_iter().map(move |p| rotation * p)
}

/// The floor is searched within this horizontal distance, m.
const RADIUS: f64 = 4.0;
/// Heights relative to the origin at which the floor can be, m.
const MIN_HEIGHT: f64 = -3.0;
const MAX_HEIGHT: f64 = -0.05;
/// Height of a bin of the histogram, m.
const BIN: f64 = 0.05;
const NUM_BINS: usize = 59;
/// Do not guess from fewer points.
const MIN_POINTS: usize = 100;

/// Height of the floor around the origin of a submap, relative to the origin, m. Negative, since the sensor is above
/// the floor. In the world, the floor is at `t_world_origin.translation.z + floor_height`.
///
/// This is the middle of the 5 cm of height that contain the most points. `None` if there are not enough. It is
/// wrong if something else that is level has more points nearby, such as a table or another landing of the stairs.
pub fn floor_height(points: &[Vector3<f64>], t_world_origin: &Pose3) -> Option<f64> {
    let mut histogram = [0; NUM_BINS];
    let mut num_points = 0;
    for p in level_points(points.iter().copied(), t_world_origin) {
        // False for points that are not finite.
        if p.xy().norm_squared() <= RADIUS * RADIUS && (MIN_HEIGHT..MAX_HEIGHT).contains(&p.z) {
            let bin = ((p.z - MIN_HEIGHT) / BIN) as usize;
            // Just below the upper limit the division rounds up to 59.
            histogram[bin.min(NUM_BINS - 1)] += 1;
            num_points += 1;
        }
    }
    if num_points < MIN_POINTS {
        return None;
    }
    // The lowest of several maxima.
    let floor = (0..NUM_BINS).rev().max_by_key(|&bin| histogram[bin])?;
    Some(MIN_HEIGHT + (floor as f64 + 0.5) * BIN)
}
