//! Golden data in the types of the crate, and error measures.
#![allow(dead_code, reason = "not every test file uses everything")]

use std::sync::{Arc, LazyLock};

use glim_golden::{load_f64, load_i64, load_matrices, load_vectors};
use glim_gpu::{Gpu, GpuPointCloud, GpuVoxelMap};
use glim_graph::{GaussianFactor, Values};
use glim_lie::Pose3;
use glim_points::GaussianVoxelMap;
use nalgebra::{IsometryMatrix3, Matrix3, Rotation3, SMatrix, Vector3};

pub const NUM_FRAMES: usize = 5;
pub const RESOLUTIONS: [&str; 2] = ["0.5", "1.0"];

pub struct Frame {
    pub points: Vec<Vector3<f64>>,
    pub covs: Vec<Matrix3<f64>>,
    pub normals: Vec<Vector3<f64>>,
}

pub static FRAMES: LazyLock<Vec<Frame>> = LazyLock::new(|| {
    (0..NUM_FRAMES)
        .map(|i| Frame {
            points: load_vectors(&format!("frames/{i:06}/points.npy")),
            covs: load_matrices(&format!("frames/{i:06}/covs.npy")),
            normals: load_vectors(&format!("frames/{i:06}/normals.npy")),
        })
        .collect()
});

impl Frame {
    pub fn upload(&self, gpu: &Gpu) -> Arc<GpuPointCloud> {
        let normals = Some(&self.normals[..]);
        Arc::new(GpuPointCloud::new(gpu, &self.points, &self.covs, normals))
    }

    pub fn cpu_voxelmap(&self, resolution: f64) -> GaussianVoxelMap {
        let mut map = GaussianVoxelMap::new(resolution);
        map.insert(&self.points, &self.covs);
        map
    }
}

/// All frames on the GPU, with a voxelmap for each of [`RESOLUTIONS`].
pub struct GpuFrames {
    pub gpu: Gpu,
    pub clouds: Vec<Arc<GpuPointCloud>>,
    maps: Vec<Arc<GpuVoxelMap>>,
}

impl GpuFrames {
    pub fn new() -> Self {
        let gpu = Gpu::new();
        let clouds: Vec<_> = FRAMES.iter().map(|frame| frame.upload(&gpu)).collect();
        let maps = clouds.iter().flat_map(|cloud| {
            RESOLUTIONS.map(|r| Arc::new(GpuVoxelMap::new(cloud, r.parse().unwrap())))
        });
        let maps = maps.collect();
        Self { gpu, clouds, maps }
    }

    pub fn map(&self, frame: usize, resolution: f64) -> &Arc<GpuVoxelMap> {
        &self.maps[frame * 2 + usize::from(resolution == 1.0)]
    }
}

/// The inputs of one factor.
pub struct Case {
    pub target: usize,
    pub source: usize,
    pub resolution: f64,
    pub surface_validation: bool,
    /// World poses at the linearization point.
    pub t_target: Pose3,
    pub t_source: Pose3,
    /// World poses at which the error is evaluated again.
    pub t_target_eval: Pose3,
    pub t_source_eval: Pose3,
}

/// Reads the cases of `golden/data/vgicp` or `golden/data/gpu`.
pub fn cases(dir: &str) -> Vec<Case> {
    let poses = |name: &str| -> Vec<Pose3> {
        let matrices = load_matrices::<4, 4>(&format!("{dir}/{name}.npy"));
        matrices.iter().map(Pose3::from_matrix).collect()
    };
    let target = load_i64(&format!("{dir}/target.npy")).data;
    let source = load_i64(&format!("{dir}/source.npy")).data;
    let resolution = load_f64(&format!("{dir}/resolution.npy")).data;
    let surface = match dir {
        "gpu" => load_i64("gpu/surface.npy").data,
        _ => vec![0; target.len()],
    };
    let (t_target, t_source) = (poses("t_target"), poses("t_source"));
    let (t_target_eval, t_source_eval) = (poses("t_target_eval"), poses("t_source_eval"));
    (0..target.len())
        .map(|n| Case {
            target: target[n] as usize,
            source: source[n] as usize,
            resolution: resolution[n],
            surface_validation: surface[n] == 1,
            t_target: t_target[n],
            t_source: t_source[n],
            t_target_eval: t_target_eval[n],
            t_source_eval: t_source_eval[n],
        })
        .collect()
}

impl Case {
    /// The poses with the keys 0 (target) and 1 (source).
    pub fn values(&self) -> Values {
        two_poses(self.t_target, self.t_source)
    }

    pub fn eval_values(&self) -> Values {
        two_poses(self.t_target_eval, self.t_source_eval)
    }
}

fn two_poses(target: Pose3, source: Pose3) -> Values {
    let mut values = Values::new();
    values.insert(0, target);
    values.insert(1, source);
    values
}

pub fn isometry(pose: &Pose3) -> IsometryMatrix3<f64> {
    IsometryMatrix3::from_parts(
        pose.translation.into(),
        Rotation3::from_matrix_unchecked(pose.rotation),
    )
}

/// `G`, `-g` and the constant of a Hessian factor with `N` columns.
pub fn hessian<const N: usize>(
    factor: &GaussianFactor,
) -> (SMatrix<f64, N, N>, SMatrix<f64, N, 1>, f64) {
    let GaussianFactor::Hessian(factor) = factor else {
        panic!("not a Hessian factor")
    };
    let info = factor.augmented_information();
    (
        info.fixed_view::<N, N>(0, 0).into(),
        -info.fixed_view::<N, 1>(0, N),
        info[(N, N)],
    )
}

/// Largest absolute difference relative to the largest expected entry, taken separately for every
/// rotation and translation block, see `glim-points/tests/common`.
pub fn relative_error<const R: usize, const C: usize>(
    actual: &SMatrix<f64, R, C>,
    expected: &SMatrix<f64, R, C>,
) -> f64 {
    let mut worst = 0.0;
    for row in (0..R).step_by(3) {
        for column in (0..C).step_by(3) {
            let shape = (3, 3.min(C));
            let expected = expected.view((row, column), shape);
            let difference = actual.view((row, column), shape) - expected;
            worst = f64::max(worst, difference.amax() / expected.amax());
        }
    }
    worst
}

/// Collects the errors of a quantity over all cases.
pub struct Errors {
    name: String,
    worst: f64,
    median: f64,
    errors: Vec<f64>,
}

impl Errors {
    /// With the largest tolerated values of the worst case and of the median.
    pub fn new(name: &str, worst: f64, median: f64) -> Self {
        Self {
            name: name.to_owned(),
            worst,
            median,
            errors: Vec::new(),
        }
    }

    pub fn push(&mut self, error: f64) {
        assert!(!error.is_nan(), "{}: NaN", self.name);
        self.errors.push(error);
    }
}

/// Reports every quantity (`cargo test -- --nocapture`) before failing on any of them.
pub fn check_all<'a>(quantities: impl IntoIterator<Item = &'a mut Errors>) {
    let mut failed = Vec::new();
    for q in quantities {
        q.errors.sort_by(f64::total_cmp);
        let (worst, median) = (q.errors[q.errors.len() - 1], q.errors[q.errors.len() / 2]);
        println!(
            "{:<34} n {:>6}  worst {worst:.1e} (max {:.0e})  median {median:.1e} (max {:.0e})",
            q.name,
            q.errors.len(),
            q.worst,
            q.median
        );
        if worst > q.worst || median > q.median {
            failed.push(q.name.clone());
        }
    }
    assert!(failed.is_empty(), "out of tolerance: {failed:?}");
}
