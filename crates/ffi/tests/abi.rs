//! The C interface. Most of it is tested by `abi.c`, which is compiled with `include/glim.h`, linked to the static
//! library and run.

use std::ffi::{CStr, CString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use glim_config::Config;
use glim_ffi::*;

fn run(command: &mut Command) -> String {
    let output = command.output().unwrap();
    let text = String::from_utf8_lossy(&output.stdout) + String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{command:?}\n{text}");
    text.into_owned()
}

/// Writes GLIM's configuration with the CPU preset. Returns its directory.
fn cpu_preset(name: &str) -> PathBuf {
    let original = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden/data/config/input");
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    fs::create_dir_all(&directory).unwrap();
    for entry in fs::read_dir(original).unwrap() {
        let path = entry.unwrap().path();
        fs::copy(&path, directory.join(path.file_name().unwrap())).unwrap();
    }
    for (module, file) in [
        ("config_odometry", "config_odometry_cpu.json"),
        ("config_sub_mapping", "config_sub_mapping_passthrough.json"),
        (
            "config_global_mapping",
            "config_global_mapping_pose_graph.json",
        ),
    ] {
        set(&directory.join("config.json"), "global", module, file);
    }
    directory
}

fn set(file: &Path, module: &str, name: &str, value: &str) {
    let mut config = Config::read(file).unwrap();
    config.set(module, name, value);
    config.write(file).unwrap();
}

fn last_error() -> String {
    let message = unsafe { CStr::from_ptr(glim_last_error()) };
    message.to_str().unwrap().into()
}

#[test]
fn from_rust() {
    let config = cpu_preset("abi_from_rust");
    let config = CString::new(config.to_str().unwrap()).unwrap();
    let mut handle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            glim_create(c"/nowhere".as_ptr(), &mut handle),
            GLIM_ERROR_CONFIG
        );
        assert!(handle.is_null() && last_error().contains("/nowhere"));
        assert_eq!(glim_create(config.as_ptr(), &mut handle), GLIM_OK);

        let sample = [0.0; 3];
        let insert = |handle| glim_insert_imu(handle, 1.0, sample.as_ptr(), sample.as_ptr());
        assert_eq!(insert(handle), GLIM_OK);
        assert_eq!(insert(std::ptr::null_mut()), GLIM_ERROR_ARGUMENT);
        assert!(last_error().contains("null"));
        // Every thread has its own message.
        assert_eq!(std::thread::spawn(last_error).join().unwrap(), "");
        glim_destroy(handle);
    }
}

#[test]
fn from_c() {
    let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("abi");
    let _ = fs::remove_dir_all(&directory);
    let config = cpu_preset("abi/config");
    let wrong_type = cpu_preset("abi/wrong_type");
    let ros = wrong_type.join("config_ros.json");
    set(&ros, "glim_ros", "acc_scale", "automatic");

    let is_orin = cfg!(target_arch = "aarch64");
    let compiler = if is_orin {
        "aarch64-linux-gnu-gcc"
    } else {
        "gcc"
    };
    // For the LLVM in the modules for the GPU
    let cxx = cfg!(feature = "gpu").then_some("-lstdc++");
    let program = directory.join("abi");
    run(Command::new(compiler)
        .args(["-std=c99", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(crate_root.join("include"))
        .arg(crate_root.join("tests/abi.c"))
        .arg(static_library())
        .args(cxx)
        .args(["-lm", "-lpthread", "-ldl", "-o"])
        .arg(&program));

    let map = directory.join("map");
    let map_after_error = directory.join("map_after_error");
    let arguments = [
        &config,
        &wrong_type,
        &directory.join("no_map"),
        &map,
        &map_after_error,
    ];
    // On a PC the aarch64 test runs in qemu, and the kernel can not start another aarch64 program from there.
    // The test does not always hear about that. If the program starts, it complains about its arguments with 1.
    let started = Command::new(&program).output();
    let is_emulated = is_orin && started.ok().and_then(|output| output.status.code()) != Some(1);
    let mut command = if is_emulated {
        let mut command = Command::new("qemu-aarch64");
        command.args(["-L", "/usr/aarch64-linux-gnu"]).arg(&program);
        command
    } else {
        Command::new(&program)
    };
    println!("{}", run(command.args(arguments)));
    for map in [map, map_after_error] {
        assert!(map.join("graph.txt").exists() && map.join("000000/data.txt").exists());
    }
}

/// `cargo test` does not say where its own copy is.
fn static_library() -> PathBuf {
    let mut cargo = Command::new(env!("CARGO"));
    cargo.args(["build", "--package", "glim-ffi", "--message-format", "json"]);
    if cfg!(target_arch = "aarch64") {
        cargo.args(["--target", "aarch64-unknown-linux-gnu"]);
    }
    if !cfg!(debug_assertions) {
        cargo.arg("--release");
    }
    if cfg!(feature = "gpu") {
        cargo.args(["--features", "gpu"]);
    }
    let messages = run(&mut cargo);
    let mut texts = messages.split('"');
    let path = texts.find(|text| text.ends_with("libglim_ffi.a"));
    path.expect("cargo names the files it makes").into()
}

/// Every decision has a number of its own per subject, as the header promises.
#[test]
fn decisions() {
    use glim_pipeline::{
        ClickRefusal, Decision, GlobalInitializationFailure as Start, LocalizationState,
        RelocalizationFailure as Search, Report, SubmapRefusal as Submap,
    };
    let report = |decision, state| {
        GlimReport::from(&Report {
            stamp: Some(1.0),
            decision,
            target: Some(3),
            overlap: Some(0.5),
            pull: None,
            state,
            t_map_odom: None,
            duration: Default::default(),
        })
    };
    for (decision, subject, expected) in [
        (
            Decision::NotLocated,
            GLIM_REPORT_SUBMAP,
            GLIM_DECISION_NOT_LOCATED,
        ),
        (
            Decision::Submap(Ok(())),
            GLIM_REPORT_SUBMAP,
            GLIM_DECISION_ACCEPTED,
        ),
        (
            Decision::Submap(Err(Submap::NoCandidate)),
            GLIM_REPORT_SUBMAP,
            GLIM_DECISION_NO_CANDIDATE,
        ),
        (
            Decision::Submap(Err(Submap::OverlapTooLow)),
            GLIM_REPORT_SUBMAP,
            GLIM_DECISION_LOW_OVERLAP,
        ),
        (
            Decision::Submap(Err(Submap::PullTooFar)),
            GLIM_REPORT_SUBMAP,
            GLIM_DECISION_PULL_TOO_FAR,
        ),
        (
            Decision::Submap(Err(Submap::Old)),
            GLIM_REPORT_SUBMAP,
            GLIM_DECISION_OLD,
        ),
        (
            Decision::Click(Ok(())),
            GLIM_REPORT_CLICK,
            GLIM_DECISION_ACCEPTED,
        ),
        (
            Decision::Click(Err(ClickRefusal::NoOdometry)),
            GLIM_REPORT_CLICK,
            GLIM_DECISION_NO_ODOMETRY,
        ),
        (
            Decision::Click(Err(ClickRefusal::Replaced)),
            GLIM_REPORT_CLICK,
            GLIM_DECISION_REPLACED,
        ),
        (
            Decision::Click(Err(ClickRefusal::NoPoints)),
            GLIM_REPORT_CLICK,
            GLIM_DECISION_NO_POINTS,
        ),
        (
            Decision::Click(Err(ClickRefusal::Search(Search::NoSubmapNearby))),
            GLIM_REPORT_CLICK,
            GLIM_DECISION_OUTSIDE_MAP,
        ),
        (
            Decision::Click(Err(ClickRefusal::Search(Search::NoCandidate))),
            GLIM_REPORT_CLICK,
            GLIM_DECISION_NO_CANDIDATE,
        ),
        (
            Decision::Click(Err(ClickRefusal::Search(Search::LowOverlap))),
            GLIM_REPORT_CLICK,
            GLIM_DECISION_LOW_OVERLAP,
        ),
        (
            Decision::Click(Err(ClickRefusal::Search(Search::AmbiguousHeight))),
            GLIM_REPORT_CLICK,
            GLIM_DECISION_AMBIGUOUS,
        ),
        (
            Decision::Start(Ok(())),
            GLIM_REPORT_START,
            GLIM_DECISION_ACCEPTED,
        ),
        (
            Decision::Start(Err(Start::TooFewPoints)),
            GLIM_REPORT_START,
            GLIM_DECISION_NO_POINTS,
        ),
        (
            Decision::Start(Err(Start::SeveralFloors { spread: 1.0 })),
            GLIM_REPORT_START,
            GLIM_DECISION_UNSUITABLE_MAP,
        ),
        (
            Decision::Start(Err(Start::Ambiguous)),
            GLIM_REPORT_START,
            GLIM_DECISION_AMBIGUOUS,
        ),
    ] {
        let report = report(decision, LocalizationState::Tracking);
        assert_eq!(
            (report.subject, report.decision),
            (subject, expected),
            "{decision:?}"
        );
        assert_eq!((report.stamp, report.target, report.overlap), (1.0, 3, 0.5));
        assert!(report.pull.is_nan() && report.distance.is_nan() && !report.has_t_map_odom);
    }
    let (distance, time) = (40.0, 20.0);
    for (state, expected) in [
        (
            LocalizationState::DeadReckoning { distance, time },
            GLIM_STATE_DEAD_RECKONING,
        ),
        (LocalizationState::Lost { distance, time }, GLIM_STATE_LOST),
    ] {
        let report = report(Decision::NotLocated, state);
        assert_eq!(
            (report.state, report.distance, report.time),
            (expected, distance, time)
        );
    }
}
