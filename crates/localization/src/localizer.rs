// Derived from glim, MIT License.
// Copyright (c) 2024 koide3

//! Where the robot is in the map, between and after the corrections.

use glim_lie::Pose3;
use glim_mapping::SubMap;

use crate::map_matching::MapMatch;

/// A submap that begins this long before the end of an earlier one is an old one, s. Less than that is normal, since
/// neighbors can share a frame.
const MAX_OVERLAP_IN_TIME: f64 = 1.0;

/// Follows the robot in the map: the odometry moves it, and the map corrects its drift.
///
/// The submaps form a chain. The odometry says how each one lies to the one before. If a submap is found in the map, its
/// pose there replaces the predicted one, and the chain goes on from it:
///
/// ```text
/// odometry      x0 ──► x1 ──► x2 ──► x3
///               │      │             │
/// map       relocalize match  -    match     (x2 was rejected, so it stays where x1 and the odometry put it)
/// ```
///
/// There is nothing to optimize. Only one measurement in the map belongs to each submap, and it is trusted completely.
///
/// Before the first [`Self::relocalize`] the chain begins at the first submap, in the frame of the odometry.
#[derive(Debug, Clone, PartialEq)]
pub struct Localizer {
    t_map_odom: Pose3,
    /// `T_odom_imu` of the scans since about the end of the last submap, with their stamps.
    odometry: Vec<(f64, Pose3)>,
    last_submap: Option<SubmapEnd>,
    /// The latest stamp in any submap, also of those before a relocalization.
    last_stamp: Option<f64>,
    is_located: bool,
}

/// The last frame of a submap.
#[derive(Debug, Clone, PartialEq)]
struct SubmapEnd {
    t_map_imu: Pose3,
    t_odom_imu: Pose3,
}

/// What [`Localizer::insert_submap`] has done.
#[derive(Debug, Clone)]
pub struct LocalizedSubmap {
    /// The new pose of the submap: the matched one, or the predicted one if there is none.
    pub t_map_origin: Pose3,
    /// `None` before the first relocalization.
    pub map_match: Option<MapMatch>,
}

impl Default for Localizer {
    fn default() -> Self {
        Self {
            t_map_odom: Pose3::identity(),
            odometry: Vec::new(),
            last_submap: None,
            last_stamp: None,
            is_located: false,
        }
    }
}

impl Localizer {
    /// Whether there was a relocalization. This stays true if all matches fail afterwards.
    pub fn is_located(&self) -> bool {
        self.is_located
    }

    /// `t_map_odom * t_odom_imu` is the pose of a scan in the map. It only changes with a submap, and is meaningless until
    /// [`Self::is_located`].
    pub fn t_map_odom(&self) -> &Pose3 {
        &self.t_map_odom
    }

    /// Adds the pose of a scan as the odometry gives it out first, before it improves it. The stamps have to increase.
    pub fn insert_odometry(&mut self, stamp: f64, t_odom_imu: Pose3) {
        self.odometry.push((stamp, t_odom_imu));
    }

    /// Goes on with a new submap, whose `t_world_origin` is its pose in the odometry. The poses of its scans have to be
    /// there already, see [`Self::insert_odometry`].
    ///
    /// `match_to_map` gets the predicted pose of its origin in the map, and looks for the right one with
    /// [`match_to_map`](crate::match_to_map). It is not called before the first relocalization.
    ///
    /// Returns `None` and does nothing if the submap is older than the last one. Such a submap is made of frames from before
    /// a relocalization, which the submapping has kept.
    pub fn insert_submap<C>(
        &mut self,
        submap: &SubMap<C>,
        match_to_map: impl FnOnce(&Pose3) -> MapMatch,
    ) -> Option<LocalizedSubmap> {
        let start = submap.frames[0].stamp;
        if self
            .last_stamp
            .is_some_and(|last| start < last - MAX_OVERLAP_IN_TIME)
        {
            return None;
        }
        let predicted = match &self.last_submap {
            Some(last) => last
                .t_map_imu
                .compose(&last.t_odom_imu.between(&submap.odom_frames[0].t_world_imu))
                .compose(&submap.t_origin_endpoint_l.inverse()),
            None => submap.t_world_origin,
        };
        let map_match = self.is_located.then(|| match_to_map(&predicted));
        let accepted = map_match.as_ref().and_then(MapMatch::accepted_pose);
        let t_map_origin = *accepted.unwrap_or(&predicted);
        self.set_last_submap(submap, &t_map_origin);
        Some(LocalizedSubmap {
            t_map_origin,
            map_match,
        })
    }

    /// Forgets the submaps so far and starts again with this one, whose pose in the map is known. It may be an old one.
    ///
    /// If the search for this pose fails, call [`Self::insert_submap`] instead. Then it is as if nobody had searched.
    pub fn relocalize<C>(&mut self, submap: &SubMap<C>, t_map_origin: &Pose3) {
        self.is_located = true;
        self.set_last_submap(submap, t_map_origin);
    }

    /// Like [`Self::relocalize`], with a submap that is not complete yet. It will come again with more frames, and is not an
    /// old one then.
    pub fn relocalize_unfinished<C>(&mut self, submap: &SubMap<C>, t_map_origin: &Pose3) {
        let last_stamp = self.last_stamp;
        self.relocalize(submap, t_map_origin);
        self.last_stamp = last_stamp;
    }

    fn set_last_submap<C>(&mut self, submap: &SubMap<C>, t_map_origin: &Pose3) {
        let end = &submap.odom_frames[submap.odom_frames.len() - 1];
        let stamp = end.stamp;
        self.last_stamp = Some(self.last_stamp.map_or(stamp, |last| last.max(stamp)));
        let t_map_imu = t_map_origin.compose(&submap.t_origin_endpoint_r);
        self.last_submap = Some(SubmapEnd {
            t_map_imu,
            t_odom_imu: end.t_world_imu,
        });

        // The submap has improved poses, but the caller multiplies `t_map_odom` with poses that are not improved yet.
        let i = self.odometry.partition_point(|(t, _)| *t < stamp);
        let scan = self.odometry.get(i).filter(|(t, _)| *t == stamp);
        // The scan of an old submap is no longer there.
        let t_odom_imu = scan.map_or(&end.t_world_imu, |(_, pose)| pose);
        self.t_map_odom = t_map_imu.compose(&t_odom_imu.inverse());
        self.odometry.drain(..i.saturating_sub(1));
    }
}
