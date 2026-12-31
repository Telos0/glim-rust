// Derived from glim (sub_mapping_passthrough.cpp), MIT License.
// Copyright (c) 2024 koide3

use glim_config::Config;
use glim_lie::{Pose3, so3};
use glim_odometry::EstimationFrame;
use glim_points::{Rng, random_sampling};

use crate::point_grid::PointGrid;
use crate::{PointCloud, SubMap};

/// Parameters of [`PassthroughSubMapping`]. GLIM: `SubMappingPassthroughParams`.
#[derive(Debug, Clone, PartialEq)]
pub struct PassthroughSubMappingParams {
    /// A frame becomes a keyframe if it is farther from the last one than this, in rad
    /// (`keyframe_update_interval_rot`)
    pub keyframe_rotation: f64,
    /// or this, in metres (`keyframe_update_interval_trans`).
    pub keyframe_distance: f64,
    /// or older than this, s, see [`SubMappingParams::max_keyframe_age`](crate::SubMappingParams::max_keyframe_age).
    pub max_keyframe_age: Option<f64>,
    /// A submap is finished as soon as it reaches one of the following three limits.
    pub max_num_keyframes: Option<usize>,
    pub max_num_voxels: Option<usize>,
    /// Relative to the number of voxels after the third keyframe (`adaptive_max_num_voxels`).
    pub max_voxel_growth: Option<f64>,
    /// Pick this many random points if there are more (`submap_target_num_points`).
    pub target_num_points: Option<usize>,
    /// `submap_voxel_resolution`
    pub voxel_resolution: f64,
    /// A point is left out if there is another one that is closer than this in its voxel
    pub min_dist_in_voxel: f64,
    /// or if the voxel has this many already.
    pub max_num_points_in_voxel: usize,
}

impl PassthroughSubMappingParams {
    /// Reads `config_sub_mapping_passthrough.json`. The values for missing parameters are those of the C++
    /// code, which differ from the file.
    pub fn from_config(config: &Config) -> Self {
        let float = |name, default| config.get("sub_mapping", name).unwrap_or(default);
        let int = |name, default: i64| config.get("sub_mapping", name).unwrap_or(default);
        // Negative values switch a limit off.
        let limit = |name, default| usize::try_from(int(name, default)).ok();
        Self {
            keyframe_rotation: float("keyframe_update_interval_rot", 0.01),
            keyframe_distance: float("keyframe_update_interval_trans", 0.1),
            max_keyframe_age: config.get("sub_mapping", "keyframe_update_interval_time"),
            max_num_keyframes: limit("max_num_keyframes", 50),
            max_num_voxels: limit("max_num_voxels", 50000),
            max_voxel_growth: Some(float("adaptive_max_num_voxels", 0.5)).filter(|&x| x >= 0.0),
            target_num_points: limit("submap_target_num_points", 40000).filter(|&n| n > 0),
            voxel_resolution: float("submap_voxel_resolution", 0.5),
            min_dist_in_voxel: float("min_dist_in_voxel", 0.1),
            max_num_points_in_voxel: limit("max_num_points_in_voxel", 100).unwrap_or(usize::MAX),
        }
    }
}

/// Merges the frames of the odometry into submaps without changing their poses.
/// GLIM: `SubMappingPassthrough`.
///
/// Only keyframes contribute points. A submap is finished after a number of keyframes, or when it covers
/// 2.5 times the space that the first three saw. So submaps are short where the view changes quickly.
pub struct PassthroughSubMapping {
    params: PassthroughSubMappingParams,
    num_submaps: usize,
    /// Since the last submap, without points.
    frames: Vec<EstimationFrame>,
    /// Stamp and `T_world_imu`
    last_keyframe: Option<(f64, Pose3)>,
    /// The points of the keyframes in the frame of the world.
    grid: PointGrid,
    /// The number of voxels after each keyframe.
    num_voxels: Vec<usize>,
}

impl PassthroughSubMapping {
    pub fn new(params: PassthroughSubMappingParams) -> Self {
        Self {
            num_submaps: 0,
            frames: Vec::new(),
            last_keyframe: None,
            grid: PointGrid::new(
                params.voxel_resolution,
                params.min_dist_in_voxel,
                params.max_num_points_in_voxel,
            ),
            num_voxels: Vec::new(),
            params,
        }
    }

    /// Adds a frame that the odometry will not change any more. Returns a submap if this completes one.
    pub fn insert_frame(&mut self, frame: &EstimationFrame) -> Option<SubMap> {
        self.frames.push(frame.without_points());

        let is_keyframe = self.last_keyframe.is_none_or(|(stamp, last)| {
            let motion = last.between(&frame.t_world_imu);
            let is_older = |age| frame.stamp - stamp > age;
            motion.translation.norm() > self.params.keyframe_distance
                || so3::log(&motion.rotation).norm() > self.params.keyframe_rotation
                || self.params.max_keyframe_age.is_some_and(is_older)
        });
        if is_keyframe {
            self.last_keyframe = Some((frame.stamp, frame.t_world_imu));
            let cloud = PointCloud {
                points: frame.points.clone(),
                normals: frame.normals.clone(),
                covs: frame.covs.clone(),
            };
            self.grid.insert(&cloud.transformed(&frame.t_world_imu));
            self.num_voxels.push(self.grid.num_voxels());
        }

        if self.is_complete() {
            self.finish()
        } else {
            None
        }
    }

    /// Makes a submap of the frames that are left (`submit_end_of_sequence`).
    pub fn finish(&mut self) -> Option<SubMap> {
        let submap = self.submap_so_far();
        self.discard_unfinished();
        submap
    }

    /// Makes a submap of the frames so far and keeps them, see
    /// [`SubMapping::submap_so_far`](crate::SubMapping::submap_so_far).
    pub fn submap_so_far(&mut self) -> Option<SubMap> {
        (!self.frames.is_empty()).then(|| self.create_submap())
    }

    /// Forgets the frames of the unfinished submap.
    pub fn discard_unfinished(&mut self) {
        self.frames.clear();
        self.grid.clear();
        self.num_voxels.clear();
        self.last_keyframe = None;
    }

    /// The number of keyframes and voxels of the unfinished submap.
    pub fn progress(&self) -> (usize, usize) {
        (self.num_voxels.len(), self.grid.num_voxels())
    }

    fn is_complete(&self) -> bool {
        let params = &self.params;
        let (num_keyframes, num_voxels) = self.progress();
        let grown = |growth| {
            let initial = self.num_voxels.get(2);
            initial.is_some_and(|&n| num_voxels as f64 >= n as f64 * growth)
        };
        params.max_num_keyframes.is_some_and(|n| num_keyframes >= n)
            || params.max_num_voxels.is_some_and(|n| num_voxels >= n)
            || params.max_voxel_growth.is_some_and(grown)
    }

    fn create_submap(&mut self) -> SubMap {
        let frames = self.frames.clone();
        let t_world_origin = frames[frames.len() / 2].t_world_imu;
        let t_origin_world = t_world_origin.inverse();

        let mut cloud = self.grid.cloud().transformed(&t_origin_world);
        let num_points = cloud.points.len();
        if let Some(target) = self.params.target_num_points.filter(|&n| num_points > n) {
            // The seed of C++, "just a random-like" one.
            let seed = self.num_submaps * 643145 + num_points * 4312;
            let rate = target as f64 / num_points as f64;
            let indices = random_sampling(num_points, rate, &mut Rng::new(seed as u32));
            cloud = cloud.select(&indices);
        }

        self.num_submaps += 1;
        SubMap {
            id: self.num_submaps - 1,
            t_world_origin,
            t_origin_endpoint_l: t_origin_world.compose(&frames[0].t_world_imu),
            t_origin_endpoint_r: t_origin_world.compose(&frames[frames.len() - 1].t_world_imu),
            cloud,
            odom_frames: frames.clone(),
            frames,
        }
    }
}
