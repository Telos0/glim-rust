//! Runs the continuous-time odometry on a whole bag and compares it with C++.
//!
//! `RAYON_NUM_THREADS=1 cargo run --release -p glim-odometry --example ct_bag [number of scans]`
//!
//! Needs `data/ros2/os1_128_01_downsampled` and `golden/data/ct/full*`.

use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use glim_bag::{Message, read_bag};
use glim_config::GlobalConfig;
use glim_golden::load_matrices;
use glim_lie::Pose3;
use glim_odometry::{CtOdometry, CtOdometryParams};
use glim_preprocess::{
    CloudPreprocessor, CloudPreprocessorParams, PerPointTimeSettings, TimeKeeper,
};

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let config = GlobalConfig::open(&root.join("golden/data/ct/full/config")).unwrap();
    let params = CtOdometryParams::from_config(&config.load("config_odometry").unwrap());
    let mut odometry = CtOdometry::new(params);
    let mut time_keeper = TimeKeeper::new(PerPointTimeSettings::default());
    let mut preprocessor = CloudPreprocessor::new(CloudPreprocessorParams::default());

    let max_scans = std::env::args()
        .nth(1)
        .map_or(usize::MAX, |n| n.parse().unwrap());
    let mut poses = Vec::new();
    let mut times = Vec::new();
    let bag = root.join("data/ros2/os1_128_01_downsampled");
    let (imu, points) = ("/os_cloud_node/imu", "/os_cloud_node/points");
    read_bag(&bag, imu, points, |_, message| {
        if let Message::Points(message) = message {
            let start = Instant::now();
            let mut raw = message.to_raw_points("intensity").unwrap();
            assert!(time_keeper.process(&mut raw));
            let scan = Arc::new(preprocessor.preprocess(&raw));
            let preprocessing = start.elapsed();
            let start = Instant::now();
            let (frame, _) = odometry.insert_frame(scan);
            times.push([preprocessing, start.elapsed()]);
            poses.push(frame.t_world_imu);
        }
        if poses.len() < max_scans {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    })
    .unwrap();

    println!("{} scans", poses.len());
    for (i, name) in ["preprocessing", "odometry"].iter().enumerate() {
        let mut ms: Vec<_> = times.iter().map(|t| t[i].as_secs_f64() * 1e3).collect();
        let mean = ms.iter().sum::<f64>() / ms.len() as f64;
        ms.sort_by(f64::total_cmp);
        let median = ms[ms.len() / 2];
        println!("{name}: mean {mean:.1} ms, median {median:.1} ms per scan");
    }
    let cpp = load_poses("ct/full");
    print_difference("Rust - C++", &poses, &cpp);
    for run in ["odometry_2_threads", "2_threads", "4_threads"] {
        let other = load_poses(&format!("ct/full_{run}"));
        print_difference(&format!("C++ {run} - C++"), &other[..poses.len()], &cpp);
    }
}

fn load_poses(dir: &str) -> Vec<Pose3> {
    let matrices = load_matrices(&format!("{dir}/t_world_begin.npy"));
    matrices.iter().map(Pose3::from_matrix).collect()
}

/// Two runs of the odometry diverge slowly, because errors in the map stay. So besides the positions, this
/// compares the motion from each scan to the next.
fn print_difference(name: &str, a: &[Pose3], b: &[Pose3]) {
    let b = &b[..a.len()];
    let distances: Vec<f64> = a
        .iter()
        .zip(b)
        .map(|(a, b)| (a.translation - b.translation).norm())
        .collect();
    let mut steps: Vec<f64> = a
        .windows(2)
        .zip(b.windows(2))
        .map(|(a, b)| {
            let (a, b) = (a[0].between(&a[1]), b[0].between(&b[1]));
            (a.translation - b.translation).norm()
        })
        .collect();
    steps.sort_by(f64::total_cmp);
    let first = |limit: f64| distances.iter().position(|&d| d > limit);
    let n = distances.len() as f64;
    println!(
        "{name}: position max {:.1e} m, RMS {:.1e} m, at the end {:.1e} m; motion per scan median {:.1e} m, \
         max {:.1e} m; first scan above 1e-9 m {:?}, 1e-6 m {:?}, 1e-3 m {:?}",
        distances.iter().copied().fold(0.0, f64::max),
        (distances.iter().map(|d| d * d).sum::<f64>() / n).sqrt(),
        distances[distances.len() - 1],
        steps[steps.len() / 2],
        steps[steps.len() - 1],
        first(1e-9),
        first(1e-6),
        first(1e-3),
    );
}
