//! From the messages of the os1_128 bag to the map, compared with `golden/data/pipeline`, which
//! `golden/tool/dump_pipeline.cpp` made with the classes of GLIM in one thread. The whole bag takes some
//! minutes on a busy machine:
//! ```text
//! cargo test --release -p glim-pipeline -- --ignored --nocapture
//! ```

use std::fs;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use glim_bag::{Message, read_bag};
use glim_config::GlobalConfig;
use glim_golden::{load_f64, load_matrices};
use glim_mapping::{CompactCloud, SubMap};
use glim_odometry::EstimationFrame;
use glim_pipeline::{Decision, Execution, Guess, Pipeline};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// When to evaluate the loop candidates
#[derive(Debug, Clone, Copy)]
struct Loops {
    /// Of the golden data: 4
    per_round: usize,
    /// Whether to evaluate those that are left at the end. C++ does not.
    at_end: bool,
}

const LIKE_CPP: Loops = Loops {
    per_round: 4,
    at_end: false,
};

/// Opens the configuration of a golden case, with the given changes.
fn open_config(case: &str, loops: Loops) -> GlobalConfig {
    let original = root().join(format!("golden/data/pipeline/{case}/config"));
    let name = format!("{case}_{}_{}_config", loops.per_round, loops.at_end);
    let changed = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    fs::create_dir_all(&changed).unwrap();
    for name in files(&original) {
        let mut text = fs::read_to_string(original.join(&name)).unwrap();
        if name.ends_with("config_global_mapping_pose_graph.json") {
            let old = "\"loop_candidate_eval_per_thread\": 4,";
            assert!(text.contains(old));
            let mut new = old.replace('4', &loops.per_round.to_string());
            // Otherwise it is the default.
            if !loops.at_end {
                new += "\"loop_candidate_eval_at_end\": false,";
            }
            text = text.replace(old, &new);
            // The submaps have a tenth of the usual points, so there is less overlap.
            let localization = r#"{ "localization": {
                "min_localization_overlap": 0.2, "min_relocalization_overlap": 0.3
            },"#;
            text = text.replacen('{', localization, 1);
        }
        fs::write(changed.join(name), text).unwrap();
    }
    GlobalConfig::open(&changed).unwrap()
}

/// Runs the first seconds of the bag with the configuration of a golden case, and saves the map. Returns the
/// submaps and the directory of the map.
fn run(
    case: &str,
    seconds: f64,
    execution: Execution,
    loops: Loops,
) -> (Vec<SubMap<CompactCloud>>, PathBuf) {
    let config = open_config(case, loops);
    let mut pipeline = Pipeline::open(&config, execution).unwrap();
    play(&mut pipeline, seconds, |_, _, _| {});
    let finished = pipeline.finish().unwrap();
    println!("{case}, {execution:?}, {loops:?}: {:.1?}", finished.times);
    let map = format!("{case}_{execution:?}_{}_{}", loops.per_round, loops.at_end);
    let map = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(map);
    finished.mapping.save(&map).unwrap();
    (finished.mapping.submaps().to_vec(), map)
}

/// Inserts the first seconds of the bag. `before_scan` gets the number and the stamp of each scan before it is inserted.
fn play(
    pipeline: &mut Pipeline,
    seconds: f64,
    mut before_scan: impl FnMut(&mut Pipeline, usize, f64),
) {
    let mut num_scans = 0;
    let mut begin = None;
    read_bag(
        &root().join("data/ros2/os1_128_01_downsampled"),
        "/os_cloud_node/imu",
        "/os_cloud_node/points",
        |received, message| {
            let elapsed = received - *begin.get_or_insert(received);
            if elapsed as f64 / 1e9 > seconds {
                return ControlFlow::Break(());
            }
            let inserted = match message {
                Message::Imu(imu) => pipeline.insert_imu(
                    imu.stamp.to_sec(),
                    imu.linear_acceleration.into(),
                    imu.angular_velocity.into(),
                ),
                Message::Points(points) => {
                    before_scan(pipeline, num_scans, points.stamp.to_sec());
                    num_scans += 1;
                    pipeline.insert_points(&points)
                }
            };
            assert_eq!(inserted, Ok(true));
            ControlFlow::Continue(())
        },
    )
    .unwrap();
}

/// Prints the largest error (see it with `--nocapture`) and checks it.
fn check(name: &str, tolerance: f64, errors: impl Iterator<Item = f64>) {
    let error = errors.fold(0.0, |a: f64, b| if b.is_nan() { b } else { a.max(b) });
    println!("  {name:<36} {error:.1e}  tolerance {tolerance:.0e}");
    assert!(error <= tolerance, "{name}: {error:e} > {tolerance:e}");
}

/// The files of a map, relative to its directory
fn files(map: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for entry in fs::read_dir(map).unwrap() {
        let path = entry.unwrap().path();
        let name = PathBuf::from(path.file_name().unwrap());
        if path.is_dir() {
            files.extend(self::files(&path).into_iter().map(|file| name.join(file)));
        } else {
            files.push(name);
        }
    }
    files.sort();
    files
}

/// The largest difference between the numbers in two text files, which have to be equal otherwise. Relative
/// for numbers above 1, because some have six significant digits.
fn text_difference(a: &str, b: &str) -> f64 {
    assert_eq!(a.lines().count(), b.lines().count());
    let words = a.split_whitespace().zip(b.split_whitespace());
    let differences = words.map(|(a, b)| match (a.parse::<f64>(), b.parse::<f64>()) {
        (Ok(a), Ok(b)) => (a - b).abs() / b.abs().max(1.0),
        _ => {
            assert_eq!(a, b);
            0.0
        }
    });
    differences.fold(0.0, f64::max)
}

/// `tolerance` is for poses, `cloud_tolerance` for normals and covariances.
fn compare_with_cpp(
    case: &str,
    submaps: &[SubMap<CompactCloud>],
    map: &Path,
    tolerance: f64,
    cloud_tolerance: f64,
) {
    let golden = |name: &str| format!("pipeline/{case}/{name}.npy");
    let stamps = load_f64(&golden("stamps")).data;
    let odometry = load_matrices::<4, 4>(&golden("odom_t_world_imu"));
    let origins = load_matrices::<4, 4>(&golden("submap_t_world_origin"));
    assert_eq!(submaps.len(), origins.len());

    let frames: Vec<_> = submaps
        .iter()
        .flat_map(|submap| &submap.odom_frames)
        .collect();
    assert!(frames.iter().map(|frame| frame.stamp).eq(stamps));
    let errors = frames.iter().zip(&odometry);
    check(
        "odometry poses",
        tolerance,
        errors.map(|(frame, pose)| (frame.t_world_imu.to_matrix() - pose).amax()),
    );
    let errors = submaps.iter().zip(&origins);
    check(
        "submap poses",
        tolerance,
        errors.map(|(submap, pose)| (submap.t_world_origin.to_matrix() - pose).amax()),
    );

    let expected = root().join(format!("golden/data/pipeline/{case}/map"));
    let names = files(&expected);
    assert_eq!(files(map), names);
    let read = |directory: &Path, name: &Path| fs::read(directory.join(name)).unwrap();
    let is_equal = |name: &&PathBuf| read(map, name) == read(&expected, name);
    let num_equal = names.iter().filter(is_equal).count();
    println!("  {num_equal} of {} files are byte-identical", names.len());

    let text = |directory: &Path, name: &Path| String::from_utf8(read(directory, name)).unwrap();
    let texts = names
        .iter()
        .filter(|name| name.extension().unwrap() == "txt");
    check(
        // One unit in the last of six digits, if the rounding goes the other way
        "text files",
        1.001e-5,
        texts.map(|name| text_difference(&text(map, name), &text(&expected, name))),
    );
    // f32 numbers have steps of 8e-6 between 64 and 128 m, where the farthest points are.
    for (file, tolerance) in [
        ("points_compact.bin", 1e-5),
        ("normals_compact.bin", cloud_tolerance),
        ("covs_compact.bin", cloud_tolerance),
    ] {
        let errors = names
            .iter()
            .filter(|name| name.ends_with(file))
            .map(|name| {
                let (a, b) = (read(map, name), read(&expected, name));
                assert_eq!(a.len(), b.len(), "{}", name.display());
                let floats = |bytes: &[u8]| -> Vec<f32> {
                    let numbers = bytes.as_chunks().0.iter();
                    numbers.map(|b| f32::from_le_bytes(*b)).collect()
                };
                let differences = floats(&a).into_iter().zip(floats(&b));
                let differences = differences.map(|(a, b)| f64::from((a - b).abs()));
                differences.fold(0.0, f64::max)
            });
        check(file, tolerance, errors);
    }
}

fn check_identical(a: &Path, b: &Path) {
    let names = files(a);
    assert_eq!(files(b), names);
    for name in names {
        let is_equal = fs::read(a.join(&name)).unwrap() == fs::read(b.join(&name)).unwrap();
        assert!(is_equal, "{} in {}", name.display(), b.display());
    }
}

/// The largest distance that a submap has moved from one map to the other.
fn max_shift(a: &[SubMap<CompactCloud>], b: &[SubMap<CompactCloud>]) -> f64 {
    let shifts = a.iter().zip(b);
    let shifts = shifts.map(|(a, b)| a.t_world_origin.translation - b.t_world_origin.translation);
    shifts.map(|shift| shift.norm()).fold(0.0, f64::max)
}

/// The first 20 s, with other parameters for every step than in GLIM's files, and with loops. The map is the
/// same as in C++, and exactly the same for any number of threads: with one per stage and all in the pool that
/// they share, or without them and with 1 or 3 in the pool.
#[test]
fn short() {
    let (submaps, map) = run("short", 20.0, Execution::ThreadPerStage, LIKE_CPP);
    compare_with_cpp("short", &submaps, &map, 1e-9, 1e-6);

    for num_threads in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(num_threads);
        let (submaps_one_thread, map_one_thread) = pool
            .build()
            .unwrap()
            .install(|| run("short", 20.0, Execution::OneThread, LIKE_CPP));
        for (a, b) in submaps.iter().zip(&submaps_one_thread) {
            assert_eq!(a.t_world_origin, b.t_world_origin);
            assert!(a.cloud.points == b.cloud.points);
            for (a, b) in a.frames.iter().zip(&b.frames) {
                assert_eq!(a.t_world_imu, b.t_world_imu);
            }
        }
        check_identical(&map, &map_one_thread);
    }

    // With the four of the golden data there are none left at the end.
    let like_cpp = Loops {
        per_round: 1,
        ..LIKE_CPP
    };
    let (submaps, _) = run("short", 20.0, Execution::ThreadPerStage, like_cpp);
    check_loops_at_end("short", 20.0, 1, &submaps);
}

/// The scans of a map again, in this map. A click brings the robot to where it was, and all results are the same with and
/// without threads.
#[test]
fn localization() {
    // Not like in `short`, which runs at the same time and would write to the same directories.
    let loops = Loops {
        at_end: true,
        ..LIKE_CPP
    };
    let (submaps, map) = run("short", 20.0, Execution::ThreadPerStage, loops);
    let frames: Vec<_> = submaps.iter().flat_map(|submap| &submap.frames).collect();
    let localize = |execution| {
        let config = open_config("short", loops);
        let mut pipeline = Pipeline::open_localization(&config, &map, None, execution).unwrap();
        let live = pipeline.live().unwrap().clone();
        assert_eq!(live.take_map().unwrap().submaps.len(), submaps.len());
        play(&mut pipeline, 20.0, |pipeline, num_scans, stamp| {
            // The first one is too early for the odometry.
            if num_scans == 1 || num_scans == 100 {
                // The scan before is the latest one. 0.5 m beside the truth
                let is_before = |frame: &&&EstimationFrame| frame.stamp < stamp;
                let frame = frames.iter().rfind(is_before).unwrap_or(&frames[0]);
                let mut t_map_imu = frame.t_world_imu;
                t_map_imu.translation.x += 0.5;
                let guess = Guess {
                    t_map_lidar: t_map_imu.compose(&frame.t_lidar_imu.inverse()),
                    floor_height: None,
                };
                pipeline.relocalize(guess).unwrap();
            }
        });
        pipeline.finish().unwrap();
        let mut reports: Vec<_> = std::iter::from_fn(|| live.take_report()).collect();
        for report in &mut reports {
            println!("  {report}");
            report.duration = Default::default();
        }
        reports
    };
    let reports = localize(Execution::OneThread);
    assert_eq!(localize(Execution::ThreadPerStage), reports);

    let is_click = |decision: &Decision| matches!(decision, Decision::Click(_));
    let last_click = reports.iter().rfind(|report| is_click(&report.decision));
    assert_eq!(last_click.unwrap().decision, Decision::Click(Ok(())));
    let after = reports
        .iter()
        .skip_while(|report| !report.decision.is_accepted());
    let last = after.last().unwrap();
    // The odometry is the same as that of the map, which has moved it only a little.
    let t_map_odom = last.t_map_odom.unwrap().to_matrix();
    let errors = std::iter::once((t_map_odom - nalgebra::Matrix4::identity()).amax());
    check("T_map_odom", 0.05, errors);
}

/// Evaluating the loops that are left at the end has no counterpart in C++. It moves the submaps a little, in the
/// same way with and without threads. `without` are the submaps without this step.
fn check_loops_at_end(
    case: &str,
    seconds: f64,
    per_round: usize,
    without: &[SubMap<CompactCloud>],
) {
    let loops = Loops {
        per_round,
        at_end: true,
    };
    let [(submaps, map), (_, map_one_thread)] = [Execution::ThreadPerStage, Execution::OneThread]
        .map(|execution| run(case, seconds, execution, loops));
    let shift = max_shift(without, &submaps);
    println!("  the loops at the end move the submaps by up to {shift:.1e} m");
    assert!(shift > 1e-5 && shift < 0.1);
    check_identical(&map, &map_one_thread);
}

#[test]
#[ignore = "takes some minutes"]
fn whole_bag() {
    let (submaps, map) = run("bag", f64::INFINITY, Execution::ThreadPerStage, LIKE_CPP);
    compare_with_cpp("bag", &submaps, &map, 1e-8, 1e-6);

    let (_, map_one_thread) = run("bag", f64::INFINITY, Execution::OneThread, LIKE_CPP);
    check_identical(&map, &map_one_thread);
    check_loops_at_end("bag", f64::INFINITY, 4, &submaps);
}
