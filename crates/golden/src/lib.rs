//! Reads the reference data that `golden/generate.sh` dumps from the C++ GLIM stack.

use std::path::PathBuf;

use nalgebra::{SMatrix, SVector};

/// A C-order array read from a `.npy` file.
pub struct Array<T> {
    pub shape: Vec<usize>,
    pub data: Vec<T>,
}

fn data_dir() -> PathBuf {
    match std::env::var_os("GLIM_GOLDEN_DIR") {
        Some(dir) => dir.into(),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden/data"),
    }
}

fn load<T, const N: usize>(name: &str, descr: &str, parse: fn([u8; N]) -> T) -> Array<T> {
    let path = data_dir().join(name);
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("{}: {e} (run golden/generate.sh first)", path.display()));
    assert_eq!(
        &bytes[..8],
        b"\x93NUMPY\x01\x00",
        "{name}: not a npy v1.0 file"
    );
    let body = 10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..body]).unwrap();
    assert!(
        header.contains(descr),
        "{name}: expected {descr}, got {header}"
    );
    assert!(
        header.contains("'fortran_order': False"),
        "{name}: {header}"
    );

    let dims = header.split(['(', ')']).nth(1).unwrap();
    let shape: Vec<usize> = dims
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let data: Vec<T> = bytes[body..]
        .as_chunks()
        .0
        .iter()
        .map(|b| parse(*b))
        .collect();
    assert_eq!(
        data.len(),
        shape.iter().product::<usize>(),
        "{name}: truncated"
    );
    Array { shape, data }
}

pub fn load_f64(name: &str) -> Array<f64> {
    load(name, "<f8", f64::from_le_bytes)
}

pub fn load_f32(name: &str) -> Array<f32> {
    load(name, "<f4", f32::from_le_bytes)
}

pub fn load_i64(name: &str) -> Array<i64> {
    load(name, "<i8", i64::from_le_bytes)
}

/// Loads an array of shape `(n, R, C)`.
pub fn load_matrices<const R: usize, const C: usize>(name: &str) -> Vec<SMatrix<f64, R, C>> {
    let array = load_f64(name);
    assert_eq!(array.shape[1..], [R, C], "{name}");
    array
        .data
        .chunks_exact(R * C)
        .map(SMatrix::from_row_slice)
        .collect()
}

/// Loads an array of shape `(n, N)`.
pub fn load_vectors<const N: usize>(name: &str) -> Vec<SVector<f64, N>> {
    let array = load_f64(name);
    assert_eq!(array.shape[1..], [N], "{name}");
    let (vectors, _) = array.data.as_chunks::<N>();
    vectors
        .iter()
        .map(|v| SVector::from_column_slice(v))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_matrices_are_orthonormal() {
        let rotations = load_matrices::<3, 3>("lie/rot_exp.npy");
        assert_eq!(rotations.len(), load_vectors::<6>("lie/xi.npy").len());
        for r in rotations {
            assert!((r * r.transpose() - nalgebra::Matrix3::identity()).norm() < 1e-12);
        }
    }

    #[test]
    fn integers() {
        let new_key = load_i64("smoother/isam2/new_key.npy");
        assert_eq!(new_key.shape, [75]);
        assert_eq!(new_key.data.iter().max(), Some(&59));
    }
}
