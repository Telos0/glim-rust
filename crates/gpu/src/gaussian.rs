//! Vectors, matrices and Gaussians inside of kernels, where nalgebra is not available.

use cubecl::prelude::*;
use glim_lie::Pose3;
use nalgebra::{Matrix3, Vector3};

use crate::memory::Cell;

/// Memory of a Gaussian: 3 values for the mean, 6 for the covariance (xx xy xz yy yz zz), and 3 more
/// that depend on the owner.
pub(crate) const GAUSSIAN_CELLS: u32 = 3;

/// The content of these cells.
pub(crate) type Gaussian = [f32; 12];

pub(crate) fn pack(mean: &Vector3<f64>, cov: &Matrix3<f64>, extra: &Vector3<f64>) -> Gaussian {
    let (m, c, e) = (mean, cov, extra);
    [
        m.x, m.y, m.z, c.m11, c.m12, c.m13, c.m22, c.m23, c.m33, e.x, e.y, e.z,
    ]
    .map(|x| x as f32)
}

/// Inverse of [`pack`].
pub(crate) fn unpack(data: &[f32]) -> (Vector3<f64>, Matrix3<f64>, Vector3<f64>) {
    let d = |i: usize| f64::from(data[i]);
    (
        Vector3::new(d(0), d(1), d(2)),
        symmetric([d(3), d(4), d(5), d(6), d(7), d(8)]),
        Vector3::new(d(9), d(10), d(11)),
    )
}

/// From the upper triangle, row by row.
pub(crate) fn symmetric([xx, xy, xz, yy, yz, zz]: [f64; 6]) -> Matrix3<f64> {
    Matrix3::new(xx, xy, xz, xy, yy, yz, xz, yz, zz)
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(crate) struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// Rows of a 3x3 matrix.
#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(crate) struct Mat3 {
    pub x: Vec3,
    pub y: Vec3,
    pub z: Vec3,
}

#[cube]
pub(crate) fn vec3(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3 { x, y, z }
}

#[cube]
pub(crate) fn add(a: Vec3, b: Vec3) -> Vec3 {
    vec3(a.x + b.x, a.y + b.y, a.z + b.z)
}

#[cube]
pub(crate) fn subtract(a: Vec3, b: Vec3) -> Vec3 {
    vec3(a.x - b.x, a.y - b.y, a.z - b.z)
}

#[cube]
pub(crate) fn dot(a: Vec3, b: Vec3) -> f32 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

#[cube]
pub(crate) fn cross(a: Vec3, b: Vec3) -> Vec3 {
    vec3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

#[cube]
pub(crate) fn divide(a: Vec3, b: f32) -> Vec3 {
    vec3(a.x / b, a.y / b, a.z / b)
}

/// `M v`
#[cube]
pub(crate) fn multiply(m: Mat3, v: Vec3) -> Vec3 {
    vec3(dot(m.x, v), dot(m.y, v), dot(m.z, v))
}

/// `R C Rᵀ` for a symmetric `C`.
#[cube]
pub(crate) fn rotate_covariance(r: Mat3, c: Mat3) -> Mat3 {
    // Rows of R C.
    let x = multiply(c, r.x);
    let y = multiply(c, r.y);
    let z = multiply(c, r.z);
    Mat3 {
        x: multiply(r, x),
        y: multiply(r, y),
        z: multiply(r, z),
    }
}

/// Inverse of a symmetric matrix.
#[cube]
pub(crate) fn invert(m: Mat3) -> Mat3 {
    let yz = cross(m.y, m.z);
    let det = dot(m.x, yz);
    Mat3 {
        x: divide(yz, det),
        y: divide(cross(m.z, m.x), det),
        z: divide(cross(m.x, m.y), det),
    }
}

/// `x -> R x + t`
#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(crate) struct Pose {
    pub rotation: Mat3,
    pub translation: Vec3,
}

#[cube]
pub(crate) fn transform(pose: Pose, v: Vec3) -> Vec3 {
    add(multiply(pose.rotation, v), pose.translation)
}

/// Mean of the Gaussian that starts at the cell `at`.
#[cube]
pub(crate) fn load_mean(memory: &[Cell], at: u32) -> Vec3 {
    let cell = Vector::<f32, Const<4>>::reinterpret(memory[at as usize]);
    vec3(
        cell.extract(0usize),
        cell.extract(1usize),
        cell.extract(2usize),
    )
}

/// Covariance of the Gaussian that starts at the cell `at`.
#[cube]
pub(crate) fn load_cov(memory: &[Cell], at: u32) -> Mat3 {
    let at = at as usize;
    let a = Vector::<f32, Const<4>>::reinterpret(memory[at]);
    let b = Vector::<f32, Const<4>>::reinterpret(memory[at + 1]);
    let c = Vector::<f32, Const<4>>::reinterpret(memory[at + 2]);
    let (xx, xy, xz) = (a.extract(3usize), b.extract(0usize), b.extract(1usize));
    let (yy, yz, zz) = (b.extract(2usize), b.extract(3usize), c.extract(0usize));
    Mat3 {
        x: vec3(xx, xy, xz),
        y: vec3(xy, yy, yz),
        z: vec3(xz, yz, zz),
    }
}

/// The three extra values of the Gaussian that starts at the cell `at`.
#[cube]
pub(crate) fn load_extra(memory: &[Cell], at: u32) -> Vec3 {
    let cell = Vector::<f32, Const<4>>::reinterpret(memory[at as usize + 2]);
    vec3(
        cell.extract(1usize),
        cell.extract(2usize),
        cell.extract(3usize),
    )
}

/// Size of a pose in a buffer of factors, which consists of `u32`.
pub(crate) const POSE_WORDS: u32 = 12;

/// `[R t]` row by row.
pub(crate) fn pose_words(pose: &Pose3) -> [u32; POSE_WORDS as usize] {
    let (r, t) = (&pose.rotation, &pose.translation);
    std::array::from_fn(|i| {
        let (row, column) = (i / 4, i % 4);
        let x = if column < 3 { r[(row, column)] } else { t[row] };
        (x as f32).to_bits()
    })
}

/// Inverse of [`pose_words`].
#[cube]
pub(crate) fn load_pose(words: &[u32], at: u32) -> Pose {
    Pose {
        rotation: Mat3 {
            x: load_vec3(words, at),
            y: load_vec3(words, at + 4),
            z: load_vec3(words, at + 8),
        },
        translation: vec3(
            f32::reinterpret(words[at as usize + 3]),
            f32::reinterpret(words[at as usize + 7]),
            f32::reinterpret(words[at as usize + 11]),
        ),
    }
}

#[cube]
fn load_vec3(words: &[u32], at: u32) -> Vec3 {
    vec3(
        f32::reinterpret(words[at as usize]),
        f32::reinterpret(words[at as usize + 1]),
        f32::reinterpret(words[at as usize + 2]),
    )
}
