//! Comparison with the values dumped from C++ (see golden/README.md): the GPU code, which has the same
//! rounding errors, and the CPU code, which is exact in comparison.

mod common;

use std::collections::HashMap;

use common::*;
use glim_golden::{load_f64, load_i64, load_matrices, load_vectors};
use glim_gpu::{GpuVgicpFactor, overlap};
use glim_graph::{Factor, FactorGraph, linearize};
use nalgebra::{Matrix3, Matrix6, Vector3, Vector6};

#[test]
fn voxelmaps() {
    let frames = GpuFrames::new();
    let mut quantities = Vec::new();
    for reference in ["CPU", "GPU"] {
        // An f32 has 24 bits, so a sum over a voxel at 60 m is rounded in steps of about 1e-5 times
        // the number of points. The mean is the sum divided by the number of points again.
        let mut mean = Errors::new(&format!("mean [m], C++ {reference}"), 3e-5, 1e-6);
        let mut cov = Errors::new(&format!("covariance, C++ {reference}"), 5e-7, 5e-8);
        for i in 0..NUM_FRAMES {
            for resolution in RESOLUTIONS {
                let dir = match reference {
                    "CPU" => format!("frames/{i:06}/voxelmap_{resolution}"),
                    _ => format!("gpu/voxelmaps/{i:06}_{resolution}"),
                };
                let coords = load_i64(&format!("{dir}/coords.npy")).data;
                let num_points = load_i64(&format!("{dir}/num_points.npy")).data;
                let means: Vec<Vector3<f64>> = load_vectors(&format!("{dir}/means.npy"));
                let covs: Vec<Matrix3<f64>> = load_matrices(&format!("{dir}/covs.npy"));

                let map = frames.map(i, resolution.parse().unwrap());
                let voxels = map.voxels();
                assert_eq!(voxels.len(), num_points.len());
                assert_eq!(map.len(), num_points.len());
                let voxels: HashMap<_, _> = voxels.iter().map(|v| (v.coord, v)).collect();
                for (j, coord) in coords.as_chunks::<3>().0.iter().enumerate() {
                    let voxel = voxels[&Vector3::from_column_slice(coord).map(|x| x as i32)];
                    assert_eq!(voxel.num_points as i64, num_points[j]);
                    mean.push((voxel.mean - means[j]).amax());
                    cov.push((voxel.cov - covs[j]).amax());
                }
            }
        }
        quantities.extend([mean, cov]);
    }
    check_all(&mut quantities);
}

/// The 120 cases of the CPU crate. Here C++ GPU used the default voxelmaps, in which up to 0.1 % of
/// the points are missing.
#[test]
fn vgicp() {
    let frames = GpuFrames::new();
    let cases = cases("vgicp");
    // A point that is so close to the face of a voxel that f32 and f64 disagree about the side adds
    // or removes one of thousands of terms. That determines the worst case, and rounding the median.
    // `points_away_from_voxel_faces` in properties.rs looks at the rounding alone.
    // The dropped points of C++ have the same effect, but there are more of them.
    let mut quantities = Vec::new();
    for (reference, worst) in [("cpu", 5e-3), ("gpu", 5e-2)] {
        let file = |name: &str| format!("vgicp/{reference}/{name}.npy");
        let matrices = |name: &str| -> Vec<Matrix6<f64>> { load_matrices(&file(name)) };
        let vectors = |name: &str| -> Vec<Vector6<f64>> { load_vectors(&file(name)) };
        let (h_tt, h_ts, h_ss) = (matrices("h_tt"), matrices("h_ts"), matrices("h_ss"));
        let (b_t, b_s) = (vectors("b_t"), vectors("b_s"));
        let error = load_f64(&file("error")).data;
        let eval_error = load_f64(&file("eval_error")).data;
        let num_inliers = load_f64(&file("num_inliers")).data;
        let overlaps = load_f64(match reference {
            "cpu" => "vgicp/overlap.npy",
            _ => "vgicp/overlap_gpu.npy",
        });

        let new = |name: &str, median| Errors::new(&format!("{name}, {reference}"), worst, median);
        let mut e = [
            new("H_tt", 1e-6),
            new("H_ts", 1e-6),
            new("H_ss", 1e-6),
            new("b_t", 1e-5),
            new("b_s", 1e-5),
            new("error", 1e-6),
            new("eval_error", 1e-6),
            new("inliers", 0.0),
            new("overlap", 0.0),
        ];
        for (n, case) in cases.iter().enumerate() {
            let target = frames.map(case.target, case.resolution);
            let source = &frames.clouds[case.source];
            let mut factor = GpuVgicpFactor::binary(0, 1, target.clone(), source.clone());
            let (h, b, c) = hessian::<12>(&factor.linearize(&case.values()));
            let eval = factor.error(&case.eval_values());
            let t_target_source = case.t_target.between(&case.t_source);

            let block = |i, j| Matrix6::from(h.fixed_view::<6, 6>(i, j));
            e[0].push(relative_error(&block(0, 0), &h_tt[n]));
            e[1].push(relative_error(&block(0, 6), &h_ts[n]));
            e[2].push(relative_error(&block(6, 6), &h_ss[n]));
            e[3].push(relative_error(&b.fixed_rows::<6>(0).into(), &b_t[n]));
            e[4].push(relative_error(&b.fixed_rows::<6>(6).into(), &b_s[n]));
            e[5].push((c / error[n] - 1.0).abs());
            e[6].push((eval / eval_error[n] - 1.0).abs());
            e[7].push((factor.num_inliers() as f64 / num_inliers[n] - 1.0).abs());
            let overlap = overlap(&[(target, t_target_source)], source);
            e[8].push((overlap / overlaps.data[n] - 1.0).abs());
        }
        quantities.extend(e);
    }
    check_all(&mut quantities);
}

/// 160 binary and 160 unary factors, half of them with surface validation, and half of them 5.8 km
/// away from the origin. Both implementations compute all of them in one batch, with voxelmaps that
/// contain all points.
#[test]
fn batch() {
    let frames = GpuFrames::new();
    let cases = cases("gpu");
    let mut graph = FactorGraph::new();
    let mut values = glim_graph::Values::new();
    let mut eval_values = glim_graph::Values::new();
    let mut factors = Vec::new();
    for (n, case) in (0..).zip(&cases) {
        let target = frames.map(case.target, case.resolution).clone();
        let source = frames.clouds[case.source].clone();
        values.insert(2 * n, case.t_target);
        values.insert(2 * n + 1, case.t_source);
        eval_values.insert(2 * n, case.t_target_eval);
        eval_values.insert(2 * n + 1, case.t_source_eval);
        for mut factor in [
            GpuVgicpFactor::binary(2 * n, 2 * n + 1, target.clone(), source.clone()),
            GpuVgicpFactor::unary(case.t_target, 2 * n + 1, target, source),
        ] {
            factor.set_surface_validation(case.surface_validation);
            factors.push(factor);
        }
    }
    let linear = linearize(factors.iter_mut().map(|f| f as _).collect(), &values);
    let mut total_eval_error = 0.0;
    let eval_errors: Vec<_> = factors
        .iter()
        .map(|f| f.start_error(&eval_values))
        .collect();
    let eval_errors: Vec<f64> = eval_errors.into_iter().map(|finish| finish()).collect();

    let mut quantities = Vec::new();
    for (kind, name) in ["binary", "unary"].into_iter().enumerate() {
        let file = |quantity: &str| format!("gpu/{name}/{quantity}.npy");
        let h_ss: Vec<Matrix6<f64>> = load_matrices(&file("h_ss"));
        let b_s: Vec<Vector6<f64>> = load_vectors(&file("b_s"));
        let error = load_f64(&file("error")).data;
        let eval_error = load_f64(&file("eval_error")).data;
        let num_inliers = load_f64(&file("num_inliers")).data;
        for far in [false, true] {
            // C++ rounds the target pose of a unary factor to f32, whose steps are 0.5 mm at this
            // distance. This does not, see `far_from_the_origin` in properties.rs.
            let rounded = far && name == "unary";
            let (worst, median) = if rounded { (1e-1, 1e-2) } else { (5e-3, 1e-6) };
            let place = if far { "far" } else { "near" };
            let new = |quantity: &str, median| {
                Errors::new(&format!("{quantity}, {name}, {place}"), worst, median)
            };
            let mut e = [
                new("H_ss", median),
                new("b_s", 10.0 * median),
                new("error", median),
                new("eval_error", median),
                new("inliers", if rounded { median } else { 0.0 }),
            ];
            for n in (0..cases.len()).filter(|&n| (n >= cases.len() / 2) == far) {
                let i = 2 * n + kind;
                let (h, b, c) = if name == "binary" {
                    let (h, b, c) = hessian::<12>(&linear[i]);
                    let h = h.fixed_view::<6, 6>(6, 6).into();
                    (h, Vector6::from(b.fixed_rows::<6>(6)), c)
                } else {
                    hessian::<6>(&linear[i])
                };
                e[0].push(relative_error(&h, &h_ss[n]));
                e[1].push(relative_error(&b, &b_s[n]));
                e[2].push((c / error[n] - 1.0).abs());
                e[3].push((eval_errors[i] / eval_error[n] - 1.0).abs());
                e[4].push((factors[i].num_inliers() as f64 / num_inliers[n] - 1.0).abs());
                total_eval_error += eval_errors[i];
            }
            quantities.extend(e);
        }
    }

    // The graph gives the same results.
    for factor in factors {
        graph.add(factor);
    }
    let graph_error = graph.error(&eval_values);
    assert!((graph_error / total_eval_error - 1.0).abs() < 1e-14);
    assert_eq!(graph.linearize(&values).factors, linear);
    check_all(&mut quantities);
}

/// Points of a frame that are in the voxelmap of at least one of several other frames.
#[test]
fn overlap_with_several_targets() {
    let frames = GpuFrames::new();
    let poses = load_matrices::<4, 4>("vgicp/poses.npy");
    let poses: Vec<_> = poses.iter().map(glim_lie::Pose3::from_matrix).collect();
    let expected = load_f64("gpu/union_overlap.npy").data;
    let mut expected = expected.iter();
    let mut error = Errors::new("union overlap", 5e-4, 1e-15);
    for resolution in RESOLUTIONS {
        for source in 0..NUM_FRAMES {
            let mut targets = Vec::new();
            for target in (0..NUM_FRAMES).filter(|&target| target != source) {
                let map = &**frames.map(target, resolution.parse().unwrap());
                targets.push((map, poses[target].between(&poses[source])));
                let actual = overlap(&targets, &frames.clouds[source]);
                error.push((actual - expected.next().unwrap()).abs());
            }
        }
    }
    assert!(expected.next().is_none());
    check_all([&mut error]);
}
