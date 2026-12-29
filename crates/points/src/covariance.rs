// Derived from glim (cloud_covariance_estimation.cpp), MIT License.
// Copyright (c) 2024 koide3

//! Per-point covariances and normals from precomputed neighbours.

use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;

use crate::symmetric_eigen::symmetric_eigen;

/// Eigenvalues that replace the measured ones: thin along the normal, 1 m² within the plane.
const PLANE_EIGENVALUES: Vector3<f64> = Vector3::new(1e-3, 1.0, 1.0);

/// Returns the normal and the plane-regularized covariance of every point
/// (`glim::CloudCovarianceEstimation::estimate` with `RegularizationMethod::PLANE`).
///
/// `neighbors` holds the same number of point indices for every point, one point after the other, as
/// returned by [`find_neighbors`](crate::find_neighbors). The normals point towards the origin, which
/// is where the sensor is.
pub fn estimate_covariances(
    points: &[Vector3<f64>],
    neighbors: &[usize],
) -> (Vec<Vector3<f64>>, Vec<Matrix3<f64>>) {
    if points.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let k = neighbors.len() / points.len();
    assert!(k > 0 && k * points.len() == neighbors.len());

    points
        .par_iter()
        .zip(neighbors.par_chunks_exact(k))
        .map(|(point, neighbors)| {
            let (_, eigenvectors) = symmetric_eigen(&sample_covariance(points, neighbors));

            // The smallest eigenvalue belongs to the direction across the surface.
            let normal = eigenvectors.column(0).into_owned();
            let normal = if point.dot(&normal) > 0.0 {
                -normal
            } else {
                normal
            };
            (normal, regularize(&eigenvectors))
        })
        .unzip()
}

/// `C = (Σ p pᵀ - μ (Σ p)ᵀ) / k` with `μ = Σ p / k`.
///
/// For points far from the origin this subtracts two large and nearly equal numbers. At 80 m the
/// terms are about 6400 m², so C carries an absolute error of about 1e-12 m². Subtracting the mean
/// first would avoid that, but it would also change the normals of almost degenerate neighbourhoods.
fn sample_covariance(points: &[Vector3<f64>], neighbors: &[usize]) -> Matrix3<f64> {
    let k = neighbors.len() as f64;
    let mut sum = Vector3::zeros();
    let mut sum_outer = Matrix3::zeros();
    for &j in neighbors {
        sum += points[j];
        sum_outer += points[j] * points[j].transpose();
    }
    let mean = sum / k;
    (sum_outer - mean * sum.transpose()) / k
}

/// `C = V diag(1e-3, 1, 1) Vᵀ`.
///
/// Since V is orthogonal, this equals `I - (1 - 1e-3) n nᵀ` with the normal n. The covariance is a
/// disk that depends on the normal only, not on the size or shape of the neighbourhood.
fn regularize(eigenvectors: &Matrix3<f64>) -> Matrix3<f64> {
    eigenvectors * Matrix3::from_diagonal(&PLANE_EIGENVALUES) * eigenvectors.transpose()
}
