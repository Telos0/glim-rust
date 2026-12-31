//! Back end of GLIM: from the frames of the odometry to a consistent map.
//!
//! 1. The submapping merges a few seconds of frames at a time into a [`SubMap`]. There are two:
//!    - [`SubMapping`] is the default. It removes the motion from the points a second time, with better poses,
//!      and can optimize the frames of a submap.
//!    - [`PassthroughSubMapping`], that of the CPU preset, trusts the odometry completely.
//! 2. The global mapping keeps the submaps rigid and moves them. There are two as well:
//!    - [`GlobalMapping`] is the default. It minimizes the distances between the points of all submaps that
//!      overlap.
//!    - [`PoseGraphMapping`], that of the CPU preset, only does this once for each loop, and then trusts the
//!      relative pose that it got.
//! 3. [`GlobalMapping::save`] and [`PoseGraphMapping::save`] write the map as text and simple binary files.
//!    [`GlobalMapping::load`] reads it again, to go on. [`read_submaps`] only reads the finished map.
//!
//! A [`CloudMatching`] says where the two defaults compare points, on the CPU or on a GPU.
//!
//! Ported from GLIM, MIT License, Copyright (c) 2024 koide3.

mod dump;
mod global_mapping;
mod global_mapping_pose_graph;
mod map_factor;
mod map_file;
mod matching;
mod point_grid;
mod sub_map;
mod sub_mapping;
mod sub_mapping_passthrough;

pub use dump::tum_line;
pub use global_mapping::{BetweenRegistration, GlobalMapping, GlobalMappingParams};
pub use global_mapping_pose_graph::{
    LoopCandidate, LoopEvaluation, PoseGraphMapping, PoseGraphMappingParams, Registration,
};
pub use map_factor::{Information, MapFactor};
pub use map_file::{SavedSubMap, read_points, read_submaps};
pub use matching::{CloudMatching, CpuCloudMatching};
pub use sub_map::{CompactCloud, PointCloud, SubMap};
pub use sub_mapping::{
    BetweenNoise, Keyframe, KeyframeStrategy, SubMapping, SubMappingParams, VoxelmapSource,
};
pub use sub_mapping_passthrough::{PassthroughSubMapping, PassthroughSubMappingParams};
