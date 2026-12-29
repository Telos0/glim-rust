// Derived from glim (cloud_preprocessor.cpp), MIT License.
// Copyright (c) 2024 koide3

use glim_config::Config;
use glim_lie::Pose3;
use glim_points::{KdTree, Rng, find_inlier_points, randomgrid_sampling, sort, voxelgrid_groups};
use nalgebra::Vector3;
use rayon::prelude::*;

use crate::RawPoints;

/// Parameters of [`CloudPreprocessor`]. The default is that of `config_preprocess.json` and
/// `config_sensors.json`. The fallback values in the C++ code differ from these files.
#[derive(Debug, Clone, PartialEq)]
pub struct CloudPreprocessorParams {
    /// Points have to be farther away than this, in metres.
    pub distance_near_thresh: f64,
    /// Points have to be closer than this.
    pub distance_far_thresh: f64,
    /// `global_shutter_lidar`: all points are taken at the same moment, so set their times to zero.
    pub global_shutter: bool,
    /// Pick random points from every voxel. Otherwise average the points of each voxel.
    pub use_random_grid_downsampling: bool,
    pub downsample_resolution: f64,
    /// `random_downsample_target`: number of points to keep. Zero to use `downsample_rate` instead.
    pub downsample_target: usize,
    /// `random_downsample_rate`: fraction of the points to keep.
    pub downsample_rate: f64,
    pub enable_outlier_removal: bool,
    pub outlier_removal_k: usize,
    pub outlier_std_mul_factor: f64,
    /// Removes the points in a box, usually those on the robot itself.
    pub crop_box: Option<CropBox>,
    /// Number of neighbours to find for each point.
    pub k_correspondences: usize,
}

/// `crop_bbox_min`, `crop_bbox_max` and `crop_bbox_frame`
#[derive(Debug, Clone, PartialEq)]
pub struct CropBox {
    pub min: Vector3<f64>,
    pub max: Vector3<f64>,
    /// `T_imu_lidar` if the box is given in the IMU frame, the identity if in the LiDAR frame.
    pub t_box_lidar: Pose3,
}

impl Default for CloudPreprocessorParams {
    fn default() -> Self {
        Self {
            distance_near_thresh: 0.5,
            distance_far_thresh: 100.0,
            global_shutter: false,
            use_random_grid_downsampling: true,
            downsample_resolution: 1.0,
            downsample_target: 10000,
            downsample_rate: 0.1,
            enable_outlier_removal: false,
            outlier_removal_k: 10,
            outlier_std_mul_factor: 1.0,
            crop_box: None,
            k_correspondences: 10,
        }
    }
}

impl CloudPreprocessorParams {
    /// Reads `config_preprocess.json` and `config_sensors.json`. The values for missing parameters are those
    /// of the C++ code, which differ from the files. `num_threads` is not used, see `RAYON_NUM_THREADS`.
    ///
    /// # Errors
    /// If the crop box makes no sense.
    pub fn from_config(preprocess: &Config, sensors: &Config) -> Result<Self, String> {
        const MODULE: &str = "preprocess";
        let flag = |name| preprocess.get(MODULE, name).unwrap_or(false);
        let float = |name, default| preprocess.get(MODULE, name).unwrap_or(default);
        let count = |name, default| preprocess.get(MODULE, name).unwrap_or(default);
        // Zero or less switches it off.
        let target = preprocess.get::<i64>(MODULE, "random_downsample_target");

        let crop_box = if flag("enable_cropbox_filter") {
            let corner = |name| preprocess.get::<[f64; 3]>(MODULE, name).unwrap_or_default();
            let (min, max) = (corner("crop_bbox_min"), corner("crop_bbox_max"));
            if (0..3).any(|i| min[i] > max[i]) {
                return Err(format!("crop_bbox_min {min:?} > crop_bbox_max {max:?}"));
            }
            let frame: Option<String> = preprocess.get(MODULE, "crop_bbox_frame");
            let t_box_lidar = match frame.as_deref() {
                Some("lidar") | None => Pose3::identity(),
                Some("imu") => sensors
                    .get_pose("sensors", "T_lidar_imu")
                    .map_or(Pose3::identity(), |t_lidar_imu| t_lidar_imu.inverse()),
                Some(other) => return Err(format!("crop_bbox_frame {other} is not supported")),
            };
            Some(CropBox {
                min: min.into(),
                max: max.into(),
                t_box_lidar,
            })
        } else {
            None
        };

        Ok(Self {
            distance_near_thresh: float("distance_near_thresh", 1.0),
            distance_far_thresh: float("distance_far_thresh", 100.0),
            global_shutter: sensors
                .get("sensors", "global_shutter_lidar")
                .unwrap_or(false),
            use_random_grid_downsampling: flag("use_random_grid_downsampling"),
            downsample_resolution: float("downsample_resolution", 0.15),
            downsample_target: target.map_or(0, |n| n.max(0) as usize),
            downsample_rate: float("random_downsample_rate", 0.3),
            enable_outlier_removal: flag("enable_outlier_removal"),
            outlier_removal_k: count("outlier_removal_k", 10),
            outlier_std_mul_factor: float("outlier_std_mul_factor", 2.0),
            crop_box,
            k_correspondences: count("k_correspondences", 8),
        })
    }
}

/// Result of [`CloudPreprocessor::preprocess`]. The points are sorted by time.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PreprocessedFrame {
    pub stamp: f64,
    /// Absolute time of the last remaining point.
    pub scan_end_time: f64,
    /// Seconds since `stamp`
    pub times: Vec<f64>,
    /// Empty if the input had none.
    pub intensities: Vec<f64>,
    pub points: Vec<Vector3<f64>>,
    /// `k_correspondences` indices for each point, one point after the other.
    pub neighbors: Vec<usize>,
}

/// GLIM: `CloudPreprocessor`
#[derive(Clone)]
pub struct CloudPreprocessor {
    params: CloudPreprocessorParams,
    /// Keeps going from one scan to the next.
    rng: Rng,
}

impl CloudPreprocessor {
    pub fn new(params: CloudPreprocessorParams) -> Self {
        Self {
            params,
            rng: Rng::default(),
        }
    }

    /// `raw` needs one time per point, see [`TimeKeeper`](crate::TimeKeeper).
    pub fn preprocess(&mut self, raw: &RawPoints) -> PreprocessedFrame {
        let params = &self.params;

        let resolution = params.downsample_resolution;
        let frame = if params.use_random_grid_downsampling {
            let rate = match params.downsample_target {
                0 => params.downsample_rate,
                target => target as f64 / raw.points.len() as f64,
            };
            let indices = randomgrid_sampling(&raw.points, resolution, rate, &mut self.rng);
            select(raw, &indices)
        } else {
            average(raw, &voxelgrid_groups(&raw.points, resolution))
        };

        // Also removes points that are not finite.
        let near = params.distance_near_thresh.powi(2);
        let far = params.distance_far_thresh.powi(2);
        let in_range = |p: &Vector3<f64>| {
            let sq_dist = p.norm_squared();
            sq_dist > near && sq_dist < far
        };
        let mut indices = filter(&frame.points, in_range);
        // Many points have the same time: a spinning LiDAR takes a whole column at once. They keep their order.
        // In C++ the order of these is not specified.
        sort(&mut indices, |&i, &j| {
            frame.times[i].total_cmp(&frame.times[j])
        });
        let mut frame = select(&frame, &indices);

        if params.global_shutter {
            frame.times.fill(0.0);
        }
        if let Some(CropBox {
            min,
            max,
            t_box_lidar,
        }) = &params.crop_box
        {
            let outside = |p: &Vector3<f64>| {
                let p = t_box_lidar.transform_from(p);
                (0..3).any(|i| p[i] < min[i] || p[i] > max[i])
            };
            frame = select(&frame, &filter(&frame.points, outside));
        }
        if params.enable_outlier_removal {
            let (k, factor) = (params.outlier_removal_k, params.outlier_std_mul_factor);
            frame = select(&frame, &find_inlier_points(&frame.points, k, factor));
        }

        PreprocessedFrame {
            stamp: frame.stamp,
            scan_end_time: frame.stamp + frame.times.last().unwrap_or(&0.0),
            neighbors: find_neighbors(&frame.points, params.k_correspondences),
            times: frame.times,
            intensities: frame.intensities,
            points: frame.points,
        }
    }
}

/// The indices of the points that fulfil `keep`.
fn filter(points: &[Vector3<f64>], keep: impl Fn(&Vector3<f64>) -> bool) -> Vec<usize> {
    (0..points.len()).filter(|&i| keep(&points[i])).collect()
}

/// The points at `indices`. gtsam_points: `sample`.
fn select(frame: &RawPoints, indices: &[usize]) -> RawPoints {
    let scalars = |v: &[f64]| match v {
        [] => Vec::new(),
        _ => indices.iter().map(|&i| v[i]).collect(),
    };
    RawPoints {
        stamp: frame.stamp,
        times: scalars(&frame.times),
        intensities: scalars(&frame.intensities),
        points: indices.iter().map(|&i| frame.points[i]).collect(),
    }
}

/// One averaged point for each group. This includes the times, although the points of a voxel can come
/// from the beginning and the end of a scan. gtsam_points: second half of `voxelgrid_sampling`.
fn average(frame: &RawPoints, groups: &[Vec<usize>]) -> RawPoints {
    let scalars = |v: &[f64]| match v {
        [] => Vec::new(),
        _ => groups
            .iter()
            .map(|group| group.iter().map(|&i| v[i]).sum::<f64>() / group.len() as f64)
            .collect(),
    };
    RawPoints {
        stamp: frame.stamp,
        times: scalars(&frame.times),
        intensities: scalars(&frame.intensities),
        points: groups
            .iter()
            .map(|group| {
                let sum: Vector3<f64> = group.iter().map(|&i| frame.points[i]).sum();
                sum / group.len() as f64
            })
            .collect(),
    }
}

/// Like [`glim_points::find_neighbors`], but always gives `k` neighbours.
///
/// In a cloud of fewer than `k` points the rest is filled up with point 0. C++ prepares a list that is
/// filled with the point itself, but copies only the neighbours that were found
/// (cloud_preprocessor.cpp:199).
fn find_neighbors(points: &[Vector3<f64>], k: usize) -> Vec<usize> {
    let tree = KdTree::new(points);
    let search = |p| {
        let mut neighbors: Vec<usize> = tree.knn_search(p, k).iter().map(|n| n.index).collect();
        neighbors.resize(k, 0);
        neighbors
    };
    points.par_iter().flat_map_iter(search).collect()
}
