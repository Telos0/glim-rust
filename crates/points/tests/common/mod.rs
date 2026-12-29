//! Golden data in the types of the crate, and error measures.

use std::sync::LazyLock;

use glim_golden::{load_f64, load_i64, load_matrices, load_vectors};
use glim_points::GaussianVoxelMap;
use nalgebra::{IsometryMatrix3, Matrix3, Matrix4, Rotation3, SMatrix, Translation3, Vector3};

pub const NUM_FRAMES: usize = 5;
pub const NUM_CASES: usize = 120;

/// Points and covariances from C++, so that every stage is tested on its own.
pub struct Frame {
    pub points: Vec<Vector3<f64>>,
    pub covs: Vec<Matrix3<f64>>,
}

pub static FRAMES: LazyLock<Vec<Frame>> = LazyLock::new(|| {
    (0..NUM_FRAMES)
        .map(|i| Frame {
            points: load_vectors(&format!("frames/{i:06}/points.npy")),
            covs: load_matrices(&format!("frames/{i:06}/covs.npy")),
        })
        .collect()
});

pub fn voxelmap(frame: usize, resolution: f64) -> GaussianVoxelMap {
    let mut map = GaussianVoxelMap::new(resolution);
    map.insert(&FRAMES[frame].points, &FRAMES[frame].covs);
    map
}

/// The inputs of one VGICP case.
pub struct Case {
    pub target: usize,
    pub source: usize,
    pub resolution: f64,
    /// Relative pose at the linearization point.
    pub pose: IsometryMatrix3<f64>,
    /// Relative pose at which the error is evaluated again.
    pub eval_pose: IsometryMatrix3<f64>,
}

pub fn cases() -> Vec<Case> {
    let poses = |name: &str| load_matrices::<4, 4>(&format!("vgicp/{name}.npy"));
    let target = load_i64("vgicp/target.npy").data;
    let source = load_i64("vgicp/source.npy").data;
    let resolution = load_f64("vgicp/resolution.npy").data;
    let (t_target, t_source) = (poses("t_target"), poses("t_source"));
    let (t_target_eval, t_source_eval) = (poses("t_target_eval"), poses("t_source_eval"));

    let cases: Vec<Case> = (0..target.len())
        .map(|n| Case {
            target: target[n] as usize,
            source: source[n] as usize,
            resolution: resolution[n],
            pose: relative_pose(&t_target[n], &t_source[n]),
            eval_pose: relative_pose(&t_target_eval[n], &t_source_eval[n]),
        })
        .collect();
    assert_eq!(cases.len(), NUM_CASES);
    cases
}

/// `T_target⁻¹ T_source`
fn relative_pose(t_target: &Matrix4<f64>, t_source: &Matrix4<f64>) -> IsometryMatrix3<f64> {
    let isometry = |m: &Matrix4<f64>| {
        IsometryMatrix3::from_parts(
            Translation3::new(m.m14, m.m24, m.m34),
            Rotation3::from_matrix_unchecked(m.fixed_view::<3, 3>(0, 0).into_owned()),
        )
    };
    isometry(t_target).inverse() * isometry(t_source)
}

/// Largest absolute difference relative to the largest expected entry, taken separately for every
/// rotation and translation block. The entries of these blocks differ by orders of magnitude, so a
/// wrong translation block could hide behind the rotation block otherwise.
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

/// Keeps the largest error of a quantity over all frames or cases.
pub struct Worst {
    name: &'static str,
    tolerance: f64,
    worst: f64,
}

impl Worst {
    pub fn new(name: &'static str, tolerance: f64) -> Self {
        Self {
            name,
            tolerance,
            worst: 0.0,
        }
    }

    pub fn update(&mut self, error: f64) {
        assert!(!error.is_nan(), "{}: NaN", self.name);
        self.worst = self.worst.max(error);
    }
}

/// Reports every quantity (`cargo test -- --nocapture`) before failing on any of them.
pub fn check_all(quantities: &[&Worst]) {
    for q in quantities {
        println!(
            "{:<24} worst {:.2e}  tolerance {:.0e}",
            q.name, q.worst, q.tolerance
        );
    }
    for q in quantities {
        assert!(
            q.worst <= q.tolerance,
            "{}: {:e} > {:e}",
            q.name,
            q.worst,
            q.tolerance
        );
    }
}
