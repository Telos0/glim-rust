//! Finds and follows the pose of the robot in a finished map.
//!
//! - [`load_map`] reads the submaps of a map and makes their voxelmaps.
//! - [`register`] aligns a point cloud with one submap of the map, [`register_jointly`] with several at once.
//! - [`floor_height`] estimates how high the origin of a submap is above the floor.
//! - [`relocalize`] finds the pose near a rough guess, such as a click of the user.
//! - [`initialize_globally`] finds it without a guess, if the map has a single floor. It uses [`GlobalSearch`], the
//!   search seen from above.
//! - [`match_to_map`] corrects a pose that is roughly known, and [`Localizer`] keeps the pose from one correction to the
//!   next.
//! - [`Localization`] puts all of this together: scans, submaps and clicks in, `T_map_odom` and a [`Report`] out.
//!
//! # Which way is up
//!
//! The origin of a submap has the rotation of the IMU at that moment. The z axis of its points is therefore **not**
//! the vertical, and a sensor that somebody carries is often tilted by 15°. The world, on the other hand, is
//! level: the odometry and the mapping align its z axis with gravity.
//!
//! So everything about heights, roll, pitch or yaw has to be computed in the axes of the world. That is why the
//! functions here want the pose of a cloud and not only its points: [`level_points`] gives the points in these axes,
//! and [`Up`] the vertical in the frame of a cloud. If a submap has a pose in the odometry and one in the map, the
//! vertical is that of the odometry, see [`MapSubmap::tilt`].

mod global_initialization;
mod global_search;
mod ground;
mod localization;
mod localizer;
mod map;
mod map_matching;
mod params;
mod registration;
mod relocalization;

pub use global_initialization::{
    CandidateCheck, GlobalInitialization, GlobalInitializationFailure, GlobalInitializationParams,
    initialize_globally,
};
pub use global_search::{
    Budget, Candidate, GlobalSearch, GlobalSearchParams, GlobalSearchResult, Grid, Limits, Outcome,
    Progress, StopReason,
};
pub use ground::{Up, floor_height, level_points};
pub use localization::{
    Click, ClickRefusal, Decision, Localization, LocalizationState, Report, SubmapRefusal,
};
pub use localizer::{LocalizedSubmap, Localizer};
pub use map::{MapSubmap, load_map};
pub use map_matching::{
    MapCandidate, MapDecision, MapMatch, MapMatchingParams, MapRegistration, TiltGuard,
    match_to_map,
};
pub use params::LocalizationParams;
pub use registration::{JointRegistration, Registration, register, register_jointly};
pub use relocalization::{
    Alignment, GridCell, GridSearch, HeightResult, Leveling, Relocalization, RelocalizationFailure,
    RelocalizationParams, relocalize, search_heights,
};
