// Derived from glim (global_mapping_pose_graph.cpp, sub_map.cpp) and gtsam_points (point_cloud.cpp),
// MIT License. Copyright (c) 2024 koide3, Copyright (c) 2021 Kenji Koide

//! Writes a map in the format of GLIM, except for `graph.bin` and `values.bin`. Those contain the factor
//! graph as serialized by Boost, and GLIM needs them to load a map again.

use std::fs;
use std::io::Result;
use std::path::{Path, PathBuf};

use glim_lie::Pose3;
use nalgebra::{Rotation3, SMatrix, UnitQuaternion};

use crate::{CompactCloud, PoseGraphMapping, SubMap};

impl PoseGraphMapping {
    /// Writes the map to a directory, with the poses as they are now. C++ calls [`Self::optimize`] first.
    /// The files are described at [`write_map`].
    pub fn save(&self, directory: &Path) -> Result<()> {
        write_map(directory, self.submaps(), &[])
    }
}

/// Writes what the maps of both global mappings have in common.
///
/// - `odom_lidar.txt`, `odom_imu.txt`: trajectory according to the odometry, in the TUM format
/// - `traj_lidar.txt`, `traj_imu.txt`: the same after the global mapping
/// - `graph.txt`: number of submaps and frames, and `matching_costs`, one line for each pair of submaps
/// - one directory for each submap, see [`SubMap::save`]
pub(crate) fn write_map(
    directory: &Path,
    submaps: &[SubMap<CompactCloud>],
    matching_costs: &[String],
) -> Result<()> {
    fs::create_dir_all(directory)?;
    let num_frames: usize = submaps.iter().map(|submap| submap.frames.len()).sum();
    let mut graph = format!(
        "num_submaps: {}\nnum_all_frames: {num_frames}\nnum_matching_cost_factors: {}\n",
        submaps.len(),
        matching_costs.len()
    );
    for line in matching_costs {
        graph += &format!("matching_cost {line}\n");
    }
    fs::write(directory.join("graph.txt"), graph)?;

    let [mut odom_lidar, mut odom_imu, mut traj_lidar, mut traj_imu] = [const { String::new() }; 4];
    for submap in submaps {
        let t_world_first = submap.t_world_origin.compose(&submap.t_origin_endpoint_l);
        let t_first_odom = submap.frames[0].t_world_imu.inverse();
        for frame in &submap.odom_frames {
            odom_lidar += &tum_line(frame.stamp, &frame.t_world_lidar());
            odom_imu += &tum_line(frame.stamp, &frame.t_world_imu);
        }
        for frame in &submap.frames {
            let t_world_imu = t_world_first
                .compose(&t_first_odom)
                .compose(&frame.t_world_imu);
            let t_world_lidar = t_world_imu.compose(&frame.t_lidar_imu.inverse());
            traj_lidar += &tum_line(frame.stamp, &t_world_lidar);
            traj_imu += &tum_line(frame.stamp, &t_world_imu);
        }
    }
    fs::write(directory.join("odom_lidar.txt"), odom_lidar)?;
    fs::write(directory.join("odom_imu.txt"), odom_imu)?;
    fs::write(directory.join("traj_lidar.txt"), traj_lidar)?;
    fs::write(directory.join("traj_imu.txt"), traj_imu)?;

    for (i, submap) in submaps.iter().enumerate() {
        submap.save(&submap_directory(directory, i))?;
    }
    Ok(())
}

pub(crate) fn submap_directory(directory: &Path, i: usize) -> PathBuf {
    directory.join(format!("{i:06}"))
}

impl SubMap<CompactCloud> {
    /// Writes the submap to a directory. GLIM: `SubMap::save`.
    ///
    /// - `data.txt`: poses and velocities
    /// - `imu_rate.txt`: the trajectory within the scans, in the TUM format
    /// - `points_compact.bin`, `normals_compact.bin`: `x y z` for each point, as little endian `f32`
    /// - `covs_compact.bin`: `xx xy xz yy yz zz` for each point
    pub fn save(&self, directory: &Path) -> Result<()> {
        fs::create_dir_all(directory)?;
        let last_frame = &self.frames[self.frames.len() - 1];
        let mut data = format!(
            "id: {}\n\
             T_world_origin: \n{}\n\
             T_origin_endpoint_L: \n{}\n\
             T_origin_endpoint_R: \n{}\n\
             T_lidar_imu: \n{}\n\
             imu_bias: {}\n\
             frame_id: 2\n\
             num_frames: {}\n",
            self.id,
            pose_text(&self.t_world_origin),
            pose_text(&self.t_origin_endpoint_l),
            pose_text(&self.t_origin_endpoint_r),
            pose_text(&last_frame.t_lidar_imu),
            matrix_text(&last_frame.imu_bias.to_vector().transpose()),
            self.frames.len()
        );
        let mut imu_rate = String::new();
        for (i, (frame, odom_frame)) in self.frames.iter().zip(&self.odom_frames).enumerate() {
            data += &format!(
                "frame_{i}\nid: {}\nstamp: {:.9}\nT_odom_lidar: \n{}\nT_world_lidar: \n{}\n\
                 v_world_imu: {}\n",
                frame.id,
                frame.stamp,
                pose_text(&odom_frame.t_world_lidar()),
                pose_text(&frame.t_world_lidar()),
                matrix_text(&frame.v_world_imu.transpose())
            );
            for (stamp, t_world_imu) in &frame.imu_rate_trajectory {
                imu_rate += &tum_line(*stamp, t_world_imu);
            }
        }
        fs::write(directory.join("data.txt"), data)?;
        fs::write(directory.join("imu_rate.txt"), imu_rate)?;

        let write = |name, values: &mut dyn Iterator<Item = &f32>| {
            let bytes: Vec<u8> = values.flat_map(|x| x.to_le_bytes()).collect();
            fs::write(directory.join(name), bytes)
        };
        let cloud = &self.cloud;
        write("points_compact.bin", &mut cloud.points.iter().flatten())?;
        write("normals_compact.bin", &mut cloud.normals.iter().flatten())?;
        write("covs_compact.bin", &mut cloud.covs.iter().flatten())
    }
}

/// `stamp x y z qx qy qz qw`
pub fn tum_line(stamp: f64, pose: &Pose3) -> String {
    let t = &pose.translation;
    let rotation = Rotation3::from_matrix_unchecked(pose.rotation);
    let q = UnitQuaternion::from_rotation_matrix(&rotation);
    format!(
        "{stamp:.9} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}\n",
        t.x, t.y, t.z, q.i, q.j, q.k, q.w
    )
}

fn pose_text(pose: &Pose3) -> String {
    matrix_text(&pose.to_matrix())
}

/// Like Eigen's `operator<<`: all numbers are padded to the same width.
fn matrix_text<const R: usize, const C: usize>(m: &SMatrix<f64, R, C>) -> String {
    let texts = m.map(number_text);
    let width = texts.iter().map(String::len).max().unwrap_or(0);
    let row = |r| {
        let numbers: Vec<String> = (0..C)
            .map(|c| format!("{:>width$}", texts[(r, c)]))
            .collect();
        numbers.join(" ")
    };
    (0..R).map(row).collect::<Vec<_>>().join("\n")
}

/// Six significant digits without trailing zeros, like `%g` in C.
fn number_text(x: f64) -> String {
    let scientific = format!("{x:.5e}");
    let (mantissa, exponent) = scientific.split_once('e').expect("x is finite");
    let exponent: i32 = exponent.parse().expect("it is an integer");
    let trim = |s: &str| match s.contains('.') {
        true => s.trim_end_matches('0').trim_end_matches('.').to_string(),
        false => s.to_string(),
    };
    if (-4..6).contains(&exponent) {
        trim(&format!("{x:.*}", (5 - exponent) as usize))
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa), exponent.abs())
    }
}
