use std::io::{Error, ErrorKind, Result};
use std::path::Path;
use std::sync::Arc;

use glim_lie::Pose3;
use glim_mapping::{CloudMatching, SavedSubMap, read_submaps};
use nalgebra::Vector3;

use crate::ground::{Up, floor_height, tilt};

/// A submap of the finished map, to which others can be aligned. It does not move.
pub struct MapSubmap<M: CloudMatching> {
    pub id: usize,
    pub t_world_origin: Pose3,
    /// One for each resolution, starting with the finest.
    pub voxelmaps: Vec<Arc<M::VoxelMap>>,
    /// See [`floor_height`].
    pub floor_height: Option<f64>,
    /// How far the global mapping has tilted this submap, rad.
    pub tilt: f64,
    /// That of the odometry, which measures it at any moment. The map can be tilted by some hundredths of a degree here,
    /// which are centimeters at a distance.
    up: Up,
    /// Where the IMU was at each scan, in the world.
    pub trajectory: Vec<Vector3<f64>>,
    /// In the tilted frame of the origin.
    points: Arc<Vec<Vector3<f32>>>,
}

impl<M: CloudMatching> MapSubmap<M> {
    /// `resolutions` are the sizes of the voxels, m, starting with the finest. The submap has to have points.
    pub fn new(matching: &M, submap: &SavedSubMap, resolutions: &[f64]) -> Self {
        let cloud = submap.cloud.to_f64();
        // On a GPU, only the voxelmaps stay in its memory.
        let matching_cloud = matching.cloud(&cloud);
        let voxelmaps = resolutions
            .iter()
            .map(|&r| matching.voxelmap(&matching_cloud, r));
        Self {
            id: submap.id,
            t_world_origin: submap.t_world_origin,
            voxelmaps: voxelmaps.map(Arc::new).collect(),
            floor_height: floor_height(&cloud.points, &submap.t_odom_origin),
            up: Up::in_frame(&submap.t_odom_origin),
            tilt: tilt(&submap.t_world_origin, &submap.t_odom_origin),
            trajectory: submap
                .trajectory
                .iter()
                .map(|p| submap.t_world_origin.transform_from(p))
                .collect(),
            points: submap.cloud.points.clone(),
        }
    }

    /// In the frame of the origin
    pub fn points(&self) -> &Arc<Vec<Vector3<f32>>> {
        &self.points
    }

    /// The points in the world, each with its height above the origin, m.
    pub fn points_and_heights(&self) -> impl Iterator<Item = (Vector3<f64>, f64)> {
        self.points.iter().map(|p| {
            let p = p.cast();
            let height = self.up.direction().dot(&p);
            (self.t_world_origin.transform_from(&p), height)
        })
    }
}

/// Reads the submaps of a map that C++ GLIM or [`glim_mapping`] has written, and prepares them for the
/// registration. Submaps without points are left out.
pub fn load_map<M: CloudMatching>(
    matching: &M,
    directory: &Path,
    resolutions: &[f64],
) -> Result<Vec<MapSubmap<M>>> {
    let submaps = read_submaps(directory)?;
    let submaps = submaps.iter().filter(|s| !s.cloud.points.is_empty());
    let submaps = submaps.map(|submap| MapSubmap::new(matching, submap, resolutions));
    let submaps: Vec<_> = submaps.collect();
    if submaps.is_empty() {
        let message = format!("{}: no submaps with points", directory.display());
        return Err(Error::new(ErrorKind::InvalidData, message));
    }
    Ok(submaps)
}
