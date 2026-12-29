//! Times to compare with `spikes/cubecl-vgicp/cpp_timing`, which measures the same cases in C++.
//! `cargo run --release -p glim-gpu --example timing`

#[path = "../tests/common/mod.rs"]
mod common;

use std::time::Instant;

use common::*;
use glim_gpu::{GpuPointCloud, GpuVgicpFactor, GpuVoxelMap, overlap};
use glim_graph::{Factor, Values, linearize};

/// Prints the median and the smallest time of 60 calls, after 10 calls to warm up.
fn time(name: &str, mut f: impl FnMut()) {
    let mut times: Vec<f64> = (0..70)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    let times = &mut times[10..];
    times.sort_by(f64::total_cmp);
    println!(
        "{name:<44} median {:.2} ms, min {:.2} ms",
        times[30], times[0]
    );
}

fn main() {
    let start = Instant::now();
    let frames = GpuFrames::new();
    let elapsed = start.elapsed().as_secs_f64() * 1e3;
    println!("start, 5 frames, 10 voxelmaps, compilation: {elapsed:.0} ms");

    let cases = cases("vgicp");
    let mut values = Values::new();
    let mut factors: Vec<_> = (0..)
        .zip(&cases[..32])
        .map(|(n, case)| {
            values.insert(2 * n, case.t_target);
            values.insert(2 * n + 1, case.t_source);
            let target = frames.map(case.target, case.resolution).clone();
            let source = frames.clouds[case.source].clone();
            GpuVgicpFactor::binary(2 * n, 2 * n + 1, target, source)
        })
        .collect();
    let start = Instant::now();
    factors[0].linearize(&values);
    println!(
        "first factor, with compilation: {:.0} ms",
        start.elapsed().as_secs_f64() * 1e3
    );

    let cloud = &frames.clouds[0];
    let pose = cases[0].t_target.between(&cases[0].t_source);
    let map = frames.map(cases[0].target, 1.0);
    let source = &frames.clouds[cases[0].source];
    // Uploads and voxelmaps are asynchronous. The smallest result that waits for them is the overlap
    // with a single point.
    let frame = &FRAMES[0];
    let point = GpuPointCloud::new(&frames.gpu, &frame.points[..1], &frame.covs[..1], None);
    time("nothing, but wait for it", || {
        overlap(&[(map, pose)], &point);
    });
    time("upload frame 0", || {
        let _cloud = frame.upload(&frames.gpu);
        overlap(&[(map, pose)], &point);
    });
    time("overlap, 1 target", || {
        overlap(&[(map, pose)], source);
    });
    for resolution in [0.5, 1.0] {
        time(&format!("voxelmap, frame 0 at {resolution:.1} m"), || {
            let map = GpuVoxelMap::new(cloud, resolution);
            overlap(&[(&map, pose)], &point);
        });
    }
    for n in [1, 32] {
        let factors = &mut factors[..n];
        time(&format!("{n} factors, linearize, batch"), || {
            linearize(factors.iter_mut().map(|f| f as _).collect(), &values);
        });
        time(&format!("{n} factors, linearize, one by one"), || {
            for factor in &mut *factors {
                factor.linearize(&values);
            }
        });
        time(&format!("{n} factors, error, batch"), || {
            let started: Vec<_> = factors.iter().map(|f| f.start_error(&values)).collect();
            for finish in started {
                finish();
            }
        });
    }
}
