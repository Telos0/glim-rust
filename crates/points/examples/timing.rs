//! Times every stage of scan matching on one KITTI frame, with one thread and with all of them.
//!
//! `cargo run --release -p glim-points --example timing`

use std::hint::black_box;
use std::time::Instant;

use glim_golden::{load_matrices, load_vectors};
use glim_points::{
    GaussianVoxelMap, KdTree, VgicpFactor, estimate_covariances, find_neighbors, overlap,
};
use nalgebra::{IsometryMatrix3, Matrix4, Rotation3, Translation3, Vector3};

const NUM_NEIGHBORS: usize = 10;
const RESOLUTION: f64 = 0.5;

fn main() {
    let target: Vec<Vector3<f64>> = load_vectors("frames/000000/points.npy");
    let source: Vec<Vector3<f64>> = load_vectors("frames/000001/points.npy");
    let poses: Vec<Matrix4<f64>> = load_matrices("vgicp/poses.npy");
    let pose = |i: usize| {
        IsometryMatrix3::from_parts(
            Translation3::from(poses[i].fixed_view::<3, 1>(0, 3).into_owned()),
            Rotation3::from_matrix_unchecked(poses[i].fixed_view::<3, 3>(0, 0).into_owned()),
        )
    };
    let t_target_source = pose(0).inverse() * pose(1);
    println!(
        "target {} points, source {} points",
        target.len(),
        source.len()
    );

    let all_threads = std::thread::available_parallelism().unwrap().get();
    for num_threads in [1, all_threads] {
        println!("\n{num_threads} thread(s), median of 21 runs");
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .unwrap();
        pool.install(|| run(&target, &source, t_target_source));
    }
}

fn run(target: &[Vector3<f64>], source: &[Vector3<f64>], t_target_source: IsometryMatrix3<f64>) {
    time("KD-tree build", || KdTree::new(target));
    let neighbors = time("KD-tree build + kNN", || {
        find_neighbors(target, NUM_NEIGHBORS)
    });
    let (_, target_covs) = time("covariances", || estimate_covariances(target, &neighbors));
    let voxelmap = time("voxelmap insert", || {
        let mut map = GaussianVoxelMap::new(RESOLUTION);
        map.insert(target, &target_covs);
        map
    });

    let (_, source_covs) = estimate_covariances(source, &find_neighbors(source, NUM_NEIGHBORS));
    let factor = VgicpFactor {
        target: &voxelmap,
        source_points: source,
        source_covs: &source_covs,
        t_target_source,
    };
    time("overlap", || overlap(&voxelmap, source, &t_target_source));
    let linearized = time("VGICP linearize", || factor.linearize());
    time("VGICP error_at", || factor.error_at(&t_target_source));
    println!(
        "  {} inliers, error {:.3}",
        linearized.num_inliers, linearized.error
    );
}

fn time<T>(name: &str, f: impl Fn() -> T) -> T {
    let mut times: Vec<f64> = (0..21)
        .map(|_| {
            let start = Instant::now();
            black_box(f());
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    times.sort_by(f64::total_cmp);
    println!("  {name:<20} {:8.3} ms", times[times.len() / 2]);
    f()
}
