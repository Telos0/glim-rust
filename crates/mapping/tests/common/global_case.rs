//! The input of the global mapping in `golden/data/global_mapping`.

// Not every test file uses everything.
#![allow(dead_code)]

use std::sync::Arc;

use glim_config::Config;
use glim_golden::{load_f32, load_i64, load_matrices, load_vectors};
use glim_imu::{ImuBias, ImuSample};
use glim_lie::Pose3;
use glim_mapping::{CloudMatching, GlobalMapping, GlobalMappingParams, PointCloud, SubMap};
use glim_odometry::EstimationFrame;
use glim_points::{Rng, random_sampling};
use nalgebra::{Matrix3, Vector3};

use super::golden_dir;

/// A case of `dump_global_mapping.cpp`: its parameters and input.
pub struct Case {
    pub name: String,
    pub params: GlobalMappingParams,
    pub submaps: Vec<SubMap>,
    pub imu: Vec<ImuSample>,
}

impl Case {
    pub fn load(name: &str) -> Self {
        let read =
            |path: &str| Config::read(&golden_dir().join("../global_mapping").join(path)).unwrap();
        let config = read(&format!("cases/{name}/config_global_mapping.json"));
        let params = GlobalMappingParams::from_config(&config, &read("config/config_sensors.json"));

        let ints = load_i64(&format!("global_mapping/cases/{name}/submaps.npy")).data;
        let [first, last, num_points] = ints[..] else {
            panic!("three numbers")
        };
        let drift = load_matrices::<4, 4>(&format!("global_mapping/cases/{name}/drift.npy"));
        let mut rng = Rng::default();
        let submaps = (first as usize..=last as usize).zip(&drift);
        let submaps = submaps.map(|(i, drift)| {
            let mut submap = load_submap(i);
            if num_points > 0 {
                let n = submap.cloud.points.len();
                let sample = random_sampling(n, num_points as f64 / n as f64, &mut rng);
                submap.cloud = PointCloud {
                    points: Arc::new(sample.iter().map(|&i| submap.cloud.points[i]).collect()),
                    normals: Arc::new(vec![Vector3::zeros(); sample.len()]),
                    covs: Arc::new(sample.iter().map(|&i| submap.cloud.covs[i]).collect()),
                };
            }
            let drift = Pose3::from_matrix(drift);
            submap.t_world_origin = drift.compose(&submap.t_world_origin);
            for frame in submap.frames.iter_mut().chain(&mut submap.odom_frames) {
                frame.t_world_imu = drift.compose(&frame.t_world_imu);
                frame.v_world_imu = drift.rotation * frame.v_world_imu;
            }
            submap
        });
        Self {
            name: name.into(),
            params,
            submaps: submaps.collect(),
            imu: load_imu(),
        }
    }

    pub fn start<M: CloudMatching>(&self, matching: M) -> GlobalMapping<M> {
        let mut mapping = GlobalMapping::new(self.params.clone(), matching);
        for sample in &self.imu {
            mapping.insert_imu(*sample);
        }
        mapping
    }

    pub fn file(&self, name: &str) -> String {
        format!("global_mapping/cases/{}/{name}.npy", self.name)
    }
}

/// With the first, middle and last frame.
pub fn load_submap(i: usize) -> SubMap {
    let dir = "global_mapping/submaps";
    let poses = load_matrices::<4, 4>(&format!("{dir}/poses.npy"));
    let poses = &poses[3 * i..][..3];
    let frame_poses = load_matrices::<4, 4>(&format!("{dir}/frame_poses.npy"));
    let frames = load_vectors::<11>(&format!("{dir}/frames.npy"));
    let frames = (3 * i..3 * i + 3).map(|j| EstimationFrame {
        id: frames[j][0] as usize,
        stamp: frames[j][1],
        t_lidar_imu: Pose3::new(Matrix3::identity(), Vector3::new(-0.006, 0.012, -0.008)),
        t_world_imu: Pose3::from_matrix(&frame_poses[j]),
        v_world_imu: frames[j].fixed_rows::<3>(2).into(),
        imu_bias: ImuBias::from_vector(&frames[j].fixed_rows::<6>(5).into()),
        covariances: None,
        raw: Arc::default(),
        imu_rate_trajectory: Vec::new(),
        points: Arc::default(),
        normals: Arc::default(),
        covs: Arc::default(),
    });
    let frames: Vec<_> = frames.collect();

    let points = load_f32(&format!("{dir}/{i}_points.npy")).data;
    let points = points.as_chunks::<3>().0.iter();
    let covs = load_f32(&format!("{dir}/{i}_covs.npy")).data;
    let covs = covs.as_chunks::<6>().0.iter();
    let covs = covs.map(|c| {
        let [xx, xy, xz, yy, yz, zz] = c.map(f64::from);
        Matrix3::new(xx, xy, xz, xy, yy, yz, xz, yz, zz)
    });
    SubMap {
        id: i,
        t_world_origin: Pose3::from_matrix(&poses[0]),
        t_origin_endpoint_l: Pose3::from_matrix(&poses[1]),
        t_origin_endpoint_r: Pose3::from_matrix(&poses[2]),
        cloud: PointCloud {
            // The global mapping does not use them.
            normals: Arc::new(vec![Vector3::zeros(); points.len()]),
            points: Arc::new(points.map(|p| p.map(f64::from).into()).collect()),
            covs: Arc::new(covs.collect()),
        },
        frames: frames.clone(),
        odom_frames: frames,
    }
}

fn load_imu() -> Vec<ImuSample> {
    let samples = load_vectors::<7>("global_mapping/submaps/imu.npy");
    let samples = samples.iter().map(|v| ImuSample {
        stamp: v[0],
        acceleration: v.fixed_rows::<3>(1).into(),
        angular_velocity: v.fixed_rows::<3>(4).into(),
    });
    samples.collect()
}
