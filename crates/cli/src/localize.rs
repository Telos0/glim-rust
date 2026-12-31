//! Finds the robot of a bag in a finished map.

use std::collections::VecDeque;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

use glim_config::GlobalConfig;
use glim_lie::Pose3;
use glim_mapping::tum_line;
use glim_pipeline::{AutomaticStart, Decision, Guess, Live, Pipeline, Report, ScanPose};
use nalgebra::{Rotation3, Vector3};

use crate::viewer::Viewer;
use crate::{Args, play, print_times, take_poses};

pub struct LocalizeArgs {
    pub trajectory: PathBuf,
    /// Each with its time since the first scan, s. In this order.
    pub guesses: Vec<(f64, Guess)>,
    pub auto: bool,
}

/// `<seconds>,<x>,<y>,<yaw>[,<z>[,<floor>]]`
pub fn parse_guess(text: &str) -> Result<(f64, Guess), String> {
    let numbers = text.split(',').map(|number| number.parse::<f64>().ok());
    let numbers: Option<Vec<_>> = numbers.collect();
    let (&[seconds, x, y, yaw], optional) = numbers
        .as_ref()
        .and_then(|numbers| numbers.split_first_chunk())
        .filter(|(_, optional)| optional.len() <= 2)
        .ok_or("--guess needs <seconds>,<x>,<y>,<yaw>[,<z>[,<floor>]]")?;
    let z = optional.first().copied().unwrap_or(0.0);
    let rotation = Rotation3::from_axis_angle(&Vector3::z_axis(), yaw.to_radians());
    let guess = Guess {
        t_map_lidar: Pose3::new(rotation.into_inner(), Vector3::new(x, y, z)),
        floor_height: optional.get(1).copied(),
    };
    Ok((seconds, guess))
}

pub fn localize(args: &Args, options: &LocalizeArgs) -> Result<(), String> {
    let error = |e| format!("{}: {e}", options.trajectory.display());
    let mut file = File::create_new(&options.trajectory).map_err(error)?;
    let config = GlobalConfig::open(&args.config)?;
    let mut viewer = args.drawing.as_ref().map(Viewer::open).transpose()?;
    let start = options.auto.then(AutomaticStart::default);
    let mut pipeline = Pipeline::open_localization(&config, &args.map, start, args.execution)?;
    let live = pipeline.live().expect("a localization has it").clone();

    let mut poses: Vec<ScanPose> = Vec::new();
    let mut reports: Vec<Report> = Vec::new();
    // `begin`: the stamp of the first scan
    let mut update = |live: &Live, begin: Option<f64>| {
        let new = take_poses(live);
        if let Some(viewer) = &mut viewer {
            viewer.update(live, &new)?;
        }
        poses.extend(new);
        while let Some(report) = live.take_report() {
            let time = report.stamp.zip(begin).map_or(0.0, |(t, begin)| t - begin);
            println!("{time:6.1} s  {report}");
            reports.push(report);
        }
        Ok(())
    };
    let mut begin = None;
    let mut guesses: VecDeque<_> = options.guesses.iter().cloned().collect();
    let played = play(args, &config, &mut pipeline, |pipeline, stamp| {
        if let Some(stamp) = stamp {
            let begin = *begin.get_or_insert(stamp);
            while let Some((_, guess)) = guesses.pop_front_if(|(t, _)| stamp - begin >= *t) {
                pipeline.relocalize(guess)?;
            }
        }
        update(&live, begin)
    })?;
    let finished = pipeline.finish()?;
    update(&live, begin)?;

    let trajectory = in_map(&poses, &reports);
    for (stamp, pose) in &trajectory {
        file.write_all(tum_line(*stamp, pose).as_bytes())
            .map_err(error)?;
    }

    let count = |is_counted: fn(&Decision) -> bool| {
        let counted = reports.iter().filter(|report| is_counted(&report.decision));
        let accepted = counted
            .clone()
            .filter(|report| report.decision.is_accepted());
        format!("{} of {}", accepted.count(), counted.count())
    };
    println!(
        "{} scans in {:.1} s, {} of them in the map",
        played.num_scans,
        played.start.elapsed().as_secs_f64(),
        trajectory.len()
    );
    println!(
        "accepted: {} guesses, {} automatic attempts, {} corrections",
        count(|decision| matches!(decision, Decision::Click(_))),
        count(|decision| matches!(decision, Decision::Start(_))),
        count(|decision| matches!(decision, Decision::Submap(_))),
    );
    if let Some(report) = reports.last() {
        println!("at the end: {}", report.state);
    }
    if !guesses.is_empty() {
        println!("{} guesses are later than the last scan", guesses.len());
    }
    print_times(&played, &finished.times, "localization");
    println!("trajectory: {}", options.trajectory.display());
    Ok(())
}

/// The poses of the LiDAR in the map, for the scans after the robot was found. A correction holds for the scans after the one
/// it came with.
fn in_map(poses: &[ScanPose], reports: &[Report]) -> Vec<(f64, Pose3)> {
    let mut reports = reports.iter().peekable();
    let mut t_map_odom = None;
    let mut trajectory = Vec::new();
    for pose in poses {
        while let Some(report) = reports.next_if(|report| report.stamp < Some(pose.stamp)) {
            t_map_odom = report.t_map_odom;
        }
        if let Some(t_map_odom) = t_map_odom {
            let t_map_imu = t_map_odom.compose(&pose.t_odom_imu);
            let t_map_lidar = t_map_imu.compose(&pose.t_lidar_imu.inverse());
            trajectory.push((pose.stamp, t_map_lidar));
        }
    }
    trajectory
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use glim_pipeline::LocalizationState;
    use nalgebra::Matrix3;

    use super::*;

    #[test]
    fn guesses() {
        let (seconds, guess) = parse_guess("15,1,-2,90").unwrap();
        assert_eq!(seconds, 15.0);
        assert_eq!(guess.t_map_lidar.translation, Vector3::new(1.0, -2.0, 0.0));
        let forward = guess.t_map_lidar.rotation * Vector3::x();
        assert!((forward - Vector3::y()).norm() < 1e-12);
        assert_eq!(guess.floor_height, None);

        let (_, guess) = parse_guess("0,1,2,0,3.5,2.9").unwrap();
        assert_eq!(guess.t_map_lidar.translation.z, 3.5);
        assert_eq!(guess.floor_height, Some(2.9));

        for wrong in ["", "1,2,3", "1,2,3,x", "1,2,3,4,5,6,7"] {
            assert!(parse_guess(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn a_correction_holds_for_the_scans_after_it() {
        let x = |x| Pose3::new(Matrix3::identity(), Vector3::new(x, 0.0, 0.0));
        let poses = [0.0, 1.0, 2.0, 3.0, 4.0].map(|stamp| ScanPose {
            stamp,
            t_odom_imu: x(stamp),
            t_lidar_imu: x(0.5),
            v_odom_imu: Vector3::zeros(),
            angular_velocity: Vector3::zeros(),
        });
        let report = |stamp, t_map_odom| Report {
            stamp,
            decision: Decision::Submap(Ok(())),
            target: None,
            overlap: None,
            pull: None,
            state: LocalizationState::Tracking,
            t_map_odom,
            duration: Duration::ZERO,
        };
        let reports = [
            report(None, None),
            report(Some(1.0), Some(x(10.0))),
            report(Some(3.0), Some(x(20.0))),
        ];
        let expected = [(2.0, x(11.5)), (3.0, x(12.5)), (4.0, x(23.5))];
        assert_eq!(in_map(&poses, &reports), expected);
    }
}
