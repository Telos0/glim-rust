// This file is derived from Eigen, a lightweight C++ template library for linear algebra
// (Eigen/src/Eigenvalues/SelfAdjointEigenSolver.h, version 3.4).
//
// Copyright (C) 2008-2010 Gael Guennebaud <gael.guennebaud@inria.fr>
// Copyright (C) 2010 Jitse Niesen <jitse@maths.leeds.ac.uk>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Closed-form eigendecomposition of a symmetric 3x3 matrix.
//!
//! A port of `SelfAdjointEigenSolver<Matrix3d>::computeDirect`. It is less accurate than an iterative
//! solver when two eigenvalues are close, and in that case the eigenvectors it picks are specific to
//! this algorithm. Another solver would therefore give different normals on such points.

use nalgebra::{Matrix3, Vector3};

/// Returns the eigenvalues in increasing order and the matching unit eigenvectors as columns, so
/// that `a = V diag(λ) Vᵀ`. Only the lower triangle of `a` is read.
pub fn symmetric_eigen(a: &Matrix3<f64>) -> (Vector3<f64>, Matrix3<f64>) {
    // Work on B = (A - shift I) / scale with trace(B) = 0 and entries in [-1, 1]. B has the same
    // eigenvectors, and its eigenvalues are (λ - shift) / scale.
    // The summation order here and in `kernel` is the one that Eigen generates.
    let shift = (a.m11 + (a.m22 + a.m33)) / 3.0;
    let mut b = Matrix3::new(
        a.m11, a.m21, a.m31, //
        a.m21, a.m22, a.m32, //
        a.m31, a.m32, a.m33,
    );
    subtract_from_diagonal(&mut b, shift);
    let scale = b.amax();
    if scale > 0.0 {
        b /= scale;
    }

    let roots = characteristic_roots(&b);
    let vectors = eigenvectors(&b, &roots);
    (roots * scale + Vector3::repeat(shift), vectors)
}

/// Solves `det(xI - B) = x³ - c2 x² + c1 x - c0 = 0` (`computeRoots`), smallest root first.
///
/// With `x = c2/3 + y` this becomes `y³ - 3 p y - 2 h = 0`. All three roots are real because B is
/// symmetric, and Viète's formula gives them as `y = 2 √p cos(θ + 2πj/3)` with `cos 3θ = h / p^1.5`.
fn characteristic_roots(b: &Matrix3<f64>) -> Vector3<f64> {
    let c0 = b.m11 * b.m22 * b.m33 + 2.0 * b.m21 * b.m31 * b.m32
        - b.m11 * b.m32 * b.m32
        - b.m22 * b.m31 * b.m31
        - b.m33 * b.m21 * b.m21;
    let c1 = b.m11 * b.m22 - b.m21 * b.m21 + b.m11 * b.m33 - b.m31 * b.m31 + b.m22 * b.m33
        - b.m32 * b.m32;
    let c2 = b.m11 + b.m22 + b.m33;

    // Rounding can push p and p³ - h² below zero when eigenvalues coincide, hence the max().
    // Eigen multiplies by 1/3 instead of dividing by 3, which rounds differently.
    const THIRD: f64 = 1.0 / 3.0;
    let c2_3 = c2 * THIRD;
    let p = ((c2 * c2_3 - c1) * THIRD).max(0.0);
    let h = 0.5 * (c0 + c2_3 * (2.0 * c2_3 * c2_3 - c1));
    let q = (p * p * p - h * h).max(0.0);

    // θ is in [0, π/3], which puts the roots in increasing order.
    let rho = p.sqrt();
    let theta = q.sqrt().atan2(h) * THIRD;
    let (sin, cos) = (theta.sin(), theta.cos());
    let sqrt3 = 3f64.sqrt();
    Vector3::new(
        c2_3 - rho * (cos + sqrt3 * sin),
        c2_3 - rho * (cos - sqrt3 * sin),
        c2_3 + 2.0 * rho * cos,
    )
}

/// The eigenvector part of `direct_selfadjoint_eigenvalues<_, 3, false>::run`.
fn eigenvectors(b: &Matrix3<f64>, roots: &Vector3<f64>) -> Matrix3<f64> {
    if roots[2] - roots[0] <= f64::EPSILON {
        return Matrix3::identity();
    }

    // Start with the outer eigenvalue `k` that is farther from the middle one: the larger the gap,
    // the more accurate the eigenvector. `l` is the other outer eigenvalue.
    let upper_gap = roots[2] - roots[1];
    let lower_gap = roots[1] - roots[0];
    let (k, l) = if upper_gap > lower_gap {
        (2, 0)
    } else {
        (0, 2)
    };
    let (small_gap, large_gap) = (upper_gap.min(lower_gap), upper_gap.max(lower_gap));

    let kernel_of = |root: f64| {
        let mut m = *b;
        subtract_from_diagonal(&mut m, root);
        kernel(&m)
    };
    let (v_k, orthogonal) = kernel_of(roots[k]);
    let v_l = if small_gap <= 2.0 * f64::EPSILON * large_gap {
        // The other two eigenvalues coincide, so any vector orthogonal to v_k is an eigenvector.
        // Eigen means to orthogonalize against v_k here, but subtracts a multiple of `orthogonal`
        // itself: `col(l) -= col(k).dot(col(l)) * col(l)`. That only changes the length. It does
        // little harm because `orthogonal` is already orthogonal to v_k up to rounding.
        (orthogonal - v_k.dot(&orthogonal) * orthogonal).normalize()
    } else {
        kernel_of(roots[l]).0
    };

    let mut vectors = Matrix3::zeros();
    vectors.set_column(k, &v_k);
    vectors.set_column(l, &v_l);
    let middle = vectors.column(2).cross(&vectors.column(0)).normalize();
    vectors.set_column(1, &middle);
    vectors
}

/// For a symmetric matrix of rank 2, returns the unit vector `v` with `m v = 0` and a column of `m`,
/// which is orthogonal to `v` (`extract_kernel`).
///
/// `v` is orthogonal to all rows of `m`, and the rows are the columns by symmetry. So it is the cross
/// product of two independent columns. Of the two products with the column that has the largest
/// diagonal entry, the longer one is less affected by cancellation.
fn kernel(m: &Matrix3<f64>) -> (Vector3<f64>, Vector3<f64>) {
    let i = m.diagonal().iamax();
    let column = m.column(i).into_owned();
    let c0 = column.cross(&m.column((i + 1) % 3));
    let c1 = column.cross(&m.column((i + 2) % 3));
    let (n0, n1) = (c0.norm_squared(), c1.norm_squared());
    let v = if n0 > n1 {
        c0 / n0.sqrt()
    } else {
        c1 / n1.sqrt()
    };
    (v, column)
}

fn subtract_from_diagonal(m: &mut Matrix3<f64>, x: f64) {
    for i in 0..3 {
        m[(i, i)] -= x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(a: Matrix3<f64>, tolerance: f64) {
        let (values, vectors) = symmetric_eigen(&a);
        assert!(values[0] <= values[1] && values[1] <= values[2], "{values}");
        let orthogonality = (vectors.transpose() * vectors - Matrix3::identity()).amax();
        assert!(orthogonality < tolerance, "VᵀV - I: {orthogonality:e}");
        let residual = (vectors * Matrix3::from_diagonal(&values) * vectors.transpose() - a).amax();
        assert!(
            residual < tolerance * a.amax(),
            "V diag(λ) Vᵀ - A: {residual:e}"
        );
    }

    #[test]
    fn distinct_eigenvalues() {
        check(
            Matrix3::new(4.0, 1.0, 0.5, 1.0, 3.0, -0.7, 0.5, -0.7, 0.2),
            1e-14,
        );
    }

    #[test]
    fn repeated_eigenvalues() {
        let n = Vector3::new(1.0, 2.0, 3.0).normalize();
        // Two equal eigenvalues lose half of the digits, because the roots depend on √q with q ≈ 0.
        check(Matrix3::identity() - 0.999 * n * n.transpose(), 1e-7);
        check(Matrix3::identity() + 5.0 * n * n.transpose(), 1e-7);
        check(Matrix3::from_diagonal(&Vector3::new(2.0, 1.0, 2.0)), 1e-14);
        // Three equal eigenvalues return the axes, so the "normal" is the x axis.
        assert_eq!(
            symmetric_eigen(&(Matrix3::identity() * 3.0)).1,
            Matrix3::identity()
        );
    }
}
