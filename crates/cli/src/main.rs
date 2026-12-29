//! Makes a map from a ROS2 bag. The counterpart in GLIM is `glim_rosbag`.

#[cfg(feature = "viewer")]
mod viewer;
#[cfg(not(feature = "viewer"))]
mod viewer {
    pub struct Viewer;

    impl Viewer {
        pub fn open(_: &crate::Drawing) -> Result<Self, String> {
            Err("drawing needs a build with `--features viewer`".into())
        }
        pub fn update(&mut self, _: &glim_pipeline::Live) -> Result<(), String> {
            Ok(())
        }
    }
}

use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use glim_bag::{Message, read_bag};
use glim_config::GlobalConfig;
use glim_pipeline::{Execution, Pipeline};
use viewer::Viewer;

const USAGE: &str = "\
usage: glim-cli <bag> <config> <map> [--duration <seconds>] [--one-thread]
                [--view] [--record <file.rrd>]
       glim-cli export <map> <points.ply>

  <bag>         .db3 or .mcap file, or the directory of a bag
  <config>      directory with the config.json of GLIM. The GPU preset needs a build with
                `--features gpu`. The CPU preset is config_odometry_cpu.json,
                config_sub_mapping_passthrough.json, config_global_mapping_pose_graph.json
  <map>         new or empty directory for the map
  --duration    stop after this part of the bag
  --one-thread  run all stages in one thread. The map is the same
  --view        draw the map while it is being made. Needs a build with `--features viewer`, and the
                program `rerun` (version 0.47) from https://rerun.io
  --record      write the drawing to a file instead, to see it later with `rerun <file.rrd>`

  export        write all points of a map to one file, for other programs. Also reads maps of the C++ GLIM";

struct Args {
    bag: PathBuf,
    config: PathBuf,
    map: PathBuf,
    /// In nanoseconds of the bag
    duration: i64,
    execution: Execution,
    drawing: Option<Drawing>,
}

/// Where to draw
pub enum Drawing {
    Window,
    File(PathBuf),
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut paths = Vec::new();
    let mut duration = i64::MAX;
    let mut execution = Execution::ThreadPerStage;
    let mut drawing = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--duration" => {
                let seconds = args.next().and_then(|value| value.parse::<f64>().ok());
                duration = (seconds.ok_or("--duration needs a number")? * 1e9) as i64;
            }
            "--one-thread" => execution = Execution::OneThread,
            "--view" => drawing = Some(Drawing::Window),
            "--record" => {
                drawing = Some(Drawing::File(
                    args.next().ok_or("--record needs a file")?.into(),
                ));
            }
            option if option.starts_with('-') => return Err(format!("unknown option {option}")),
            _ => paths.push(PathBuf::from(arg)),
        }
    }
    if drawing.is_some() {
        if execution == Execution::OneThread {
            return Err("--one-thread can not draw".into());
        }
        execution = Execution::Watched;
    }
    let [bag, config, map] = paths
        .try_into()
        .map_err(|_| "three paths are needed".to_string())?;
    Ok(Args {
        bag,
        config,
        map,
        duration,
        execution,
        drawing,
    })
}

fn main() -> ExitCode {
    let paths: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if let [command, map, file] = &paths[..]
        && command == "export"
    {
        return exit_code(export(map, file));
    }
    let args = match parse_args(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(error) => {
            eprintln!("{error}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    exit_code(run(&args))
}

fn exit_code(result: Result<(), String>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Args) -> Result<(), String> {
    prepare_directory(&args.map)?;
    let config = GlobalConfig::open(&args.config)?;
    let ros = config.load("config_ros")?;
    let topic = |name, default: &str| ros.get("glim_ros", name).unwrap_or(default.to_string());
    let imu_topic = topic("imu_topic", "/imu");
    let points_topic = topic("points_topic", "/points");
    println!("IMU: {imu_topic}, points: {points_topic}");
    let mut viewer = args.drawing.as_ref().map(Viewer::open).transpose()?;
    let mut pipeline = Pipeline::open(&config, args.execution)?;
    let live = pipeline.live().cloned();
    let mut draw = || match (&mut viewer, &live) {
        (Some(viewer), Some(live)) => viewer.update(live),
        _ => Ok(()),
    };

    let start = Instant::now();
    let mut last_report = start;
    let mut begin = None;
    let (mut num_scans, mut num_dropped) = (0, 0);
    let mut result = Ok(());
    read_bag(&args.bag, &imu_topic, &points_topic, |received, message| {
        let elapsed = received - *begin.get_or_insert(received);
        if elapsed > args.duration {
            return ControlFlow::Break(());
        }
        let inserted = match message {
            Message::Imu(imu) => pipeline.insert_imu(
                imu.stamp.to_sec(),
                imu.linear_acceleration.into(),
                imu.angular_velocity.into(),
            ),
            Message::Points(points) => {
                num_scans += 1;
                pipeline.insert_points(&points)
            }
        };
        match draw().and(inserted) {
            Ok(true) => {}
            Ok(false) => num_dropped += 1,
            Err(error) => {
                result = Err(error);
                return ControlFlow::Break(());
            }
        }
        if last_report.elapsed() > Duration::from_secs(5) {
            last_report = Instant::now();
            let seconds = elapsed as f64 / 1e9;
            let speed = seconds / start.elapsed().as_secs_f64();
            println!("{seconds:6.1} s of the bag, {num_scans} scans, {speed:.1} x real time");
        }
        ControlFlow::Continue(())
    })
    .map_err(|e| e.to_string())?;
    result?;
    if num_scans == 0 {
        return Err(format!("the bag has no scans on {points_topic}"));
    }

    let finished = pipeline.finish()?;
    draw()?;
    let submaps = finished.mapping.submaps();
    if submaps.is_empty() {
        return Err(
            "there is no map: the mapping is switched off in config_ros, or the odometry could not \
             initialize"
                .into(),
        );
    }
    let total = start.elapsed();
    finished
        .mapping
        .save(&args.map)
        .map_err(|e| format!("{}: {e}", args.map.display()))?;

    let num_frames: usize = submaps.iter().map(|submap| submap.frames.len()).sum();
    println!(
        "{num_scans} scans, {num_frames} frames and {} submaps in {:.1} s",
        submaps.len(),
        total.as_secs_f64()
    );
    if num_dropped > 0 {
        println!("{num_dropped} messages were dropped, because they are older than the one before");
    }
    for (name, time) in [
        ("preprocessing", finished.times.preprocessing),
        ("odometry", finished.times.odometry),
        ("submapping", finished.times.sub_mapping),
        ("global mapping", finished.times.global_mapping),
    ] {
        let seconds = time.as_secs_f64();
        let per_scan = seconds * 1e3 / num_scans as f64;
        println!("  {name:<15}{seconds:6.1} s  {per_scan:6.2} ms per scan");
    }
    println!("map: {}", args.map.display());
    Ok(())
}

/// Writes a binary PLY file with the points in the world frame.
fn export(map: &Path, file: &Path) -> Result<(), String> {
    let points = glim_mapping::read_points(map).map_err(|e| e.to_string())?;
    let write = || {
        let mut out = BufWriter::new(File::create_new(file)?);
        write!(
            out,
            "ply\nformat binary_little_endian 1.0\nelement vertex {}\n\
             property float x\nproperty float y\nproperty float z\nend_header\n",
            points.len()
        )?;
        for x in points.iter().flat_map(|p| p.iter()) {
            out.write_all(&(*x as f32).to_le_bytes())?;
        }
        out.flush()
    };
    write().map_err(|e| format!("{}: {e}", file.display()))?;
    println!("{} points: {}", points.len(), file.display());
    Ok(())
}

/// Creates the directory for the map right away, because the mapping can take long.
fn prepare_directory(directory: &Path) -> Result<(), String> {
    let error = |e| format!("{}: {e}", directory.display());
    std::fs::create_dir_all(directory).map_err(error)?;
    // The submaps of an old map would mix with those of the new one.
    match std::fs::read_dir(directory).map_err(error)?.next() {
        Some(_) => Err(format!("{} is not empty", directory.display())),
        None => Ok(()),
    }
}
