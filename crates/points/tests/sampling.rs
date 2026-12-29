//! Downsampling of synthetic points. These tests hold for any choice of points, so also with the feature
//! `libstdcxx`.

use std::collections::BTreeMap;

use glim_points::{Rng, merge_sampling, random_sampling, randomgrid_sampling, voxelgrid_groups};
use nalgebra::{IsometryMatrix3, Vector3};

/// Points in a cube of 10 m, about 20 in each voxel of 1 m.
fn cloud(seed: u32) -> Vec<Vector3<f64>> {
    let mut rng = Rng::new(seed);
    let mut coordinate = || f64::from(rng.next_u32()) / 2_f64.powi(32) * 10.0;
    let mut point = || Vector3::from_fn(|_, _| coordinate());
    (0..20_000).map(|_| point()).collect()
}

fn voxel(point: &Vector3<f64>) -> [i64; 3] {
    [2, 1, 0].map(|axis| point[axis].floor() as i64)
}

fn is_ascending<T: PartialOrd>(items: &[T]) -> bool {
    items.windows(2).all(|w| w[0] < w[1])
}

#[test]
fn random_sampling_takes_the_given_part() {
    let mut rng = Rng::default();
    let first = random_sampling(1000, 0.3, &mut rng);
    assert_eq!(first.len(), 300);
    assert!(is_ascending(&first) && first[299] < 1000);
    // The generator goes on.
    assert_ne!(first, random_sampling(1000, 0.3, &mut rng));

    let all: Vec<usize> = (0..1000).collect();
    assert_eq!(random_sampling(1000, 1.0, &mut rng), all);
    assert!(random_sampling(1000, 0.0, &mut rng).is_empty());
}

#[test]
fn randomgrid_sampling_takes_the_same_number_from_every_voxel() {
    let points = cloud(1);
    let sampled = randomgrid_sampling(&points, 1.0, 0.1, &mut Rng::default());
    assert!(is_ascending(&sampled));

    let mut counts = BTreeMap::new();
    for &i in &sampled {
        *counts.entry(voxel(&points[i])).or_insert(0) += 1;
    }
    // 2000 points wanted from 1000 voxels, but always rounded up: 2000 / 999. Of these 3000 the function
    // keeps 1.2 * 2000.
    assert_eq!(sampled.len(), 2400);
    let blocks = points.len().div_ceil(1024);
    let more_than_3 = counts.values().filter(|&&n| n > 3).count();
    assert!(more_than_3 < blocks, "only voxels that are cut in two");
}

#[test]
fn merge_sampling_takes_one_point_from_every_voxel() {
    let clouds = [cloud(1), cloud(2)];
    let posed = [&clouds[0], &clouds[1]].map(|c| (IsometryMatrix3::identity(), &c[..]));
    let voxels = |sampled: &[(usize, usize)]| -> Vec<[i64; 3]> {
        sampled.iter().map(|&(c, i)| voxel(&clouds[c][i])).collect()
    };

    let sampled = merge_sampling(&posed, 1.0, None);
    assert_eq!(sampled.len(), 1000);
    assert!(is_ascending(&voxels(&sampled)));
    // Both clouds have the same chance: 500 with a standard deviation of 16, here 5 of them.
    let first = sampled.iter().filter(|&&(cloud, _)| cloud == 0).count();
    assert!(first.abs_diff(500) < 80, "{first} of the first cloud");

    let sampled = merge_sampling(&posed, 1.0, Some(300));
    assert_eq!(sampled.len(), 300);
    assert!(is_ascending(&voxels(&sampled)));
}

#[test]
fn number_of_threads_does_not_matter() {
    let clouds = [cloud(1), cloud(2)];
    let posed = [&clouds[0], &clouds[1]].map(|c| (IsometryMatrix3::identity(), &c[..]));
    let run = |num_threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(num_threads);
        pool.build().unwrap().install(|| {
            (
                voxelgrid_groups(&clouds[0], 1.0),
                randomgrid_sampling(&clouds[0], 1.0, 0.3, &mut Rng::default()),
                merge_sampling(&posed, 1.0, Some(300)),
            )
        })
    };
    let expected = run(1);
    for num_threads in 2..=8 {
        assert!(run(num_threads) == expected, "{num_threads} threads");
    }
}
