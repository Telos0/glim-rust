//! Compares noise models and factors with GTSAM, using every file in `golden/data/graph/noise` and
//! `golden/data/graph/factors`.

mod common;

use common::{check, relative_error};
use glim_golden::{load_f64, load_matrices, load_vectors};
use glim_graph::factors::{
    Between, LinearContainer, LinearDamping, PoseTranslationPrior, Prior, RotateVector3,
};
use glim_graph::{Factor, GaussianFactor, HessianFactor, NoiseModel, Values, Variable};
use glim_lie::Pose3;
use nalgebra::{DMatrix, Matrix6, Vector3, Vector6};

/// A few units in the last place.
const TOL: f64 = 5e-15;

/// The matrices of an array of shape `(n, rows, cols)`.
fn load_dynamic(name: &str) -> Vec<DMatrix<f64>> {
    let array = load_f64(name);
    let [_, rows, cols] = array.shape[..] else {
        panic!("{name}: {:?}", array.shape)
    };
    let matrices = array.data.chunks_exact(rows * cols);
    matrices
        .map(|m| DMatrix::from_row_slice(rows, cols, m))
        .collect()
}

fn load_poses(name: &str) -> Vec<Pose3> {
    let matrices = load_matrices::<4, 4>(name);
    matrices.iter().map(Pose3::from_matrix).collect()
}

fn scalar_error(actual: f64, expected: f64) -> f64 {
    if actual == expected {
        0.0
    } else {
        (actual - expected).abs() / expected.abs()
    }
}

#[test]
fn noise_models() {
    let information = load_matrices::<6, 6>("graph/noise/information.npy")[0];
    let sigmas = load_vectors::<6>("graph/noise/sigmas.npy")[0];
    let covariance = information.try_inverse().unwrap();
    let models = [
        (
            "isotropic_precision_1e3",
            NoiseModel::isotropic_precision(6, 1e3),
        ),
        ("isotropic_sigma_0.1", NoiseModel::isotropic_sigma(6, 0.1)),
        (
            "diagonal_sigmas",
            NoiseModel::diagonal_sigmas(sigmas.as_view()),
        ),
        (
            "gaussian_information",
            NoiseModel::gaussian_information(information.as_view()).unwrap(),
        ),
        (
            "gaussian_covariance",
            NoiseModel::gaussian_covariance(covariance.as_view()).unwrap(),
        ),
        (
            "huber_1.0_isotropic_precision_4",
            NoiseModel::isotropic_precision(6, 4.0).with_huber(1.0),
        ),
    ];

    let errors = load_vectors::<6>("graph/noise/e.npy");
    let jacobians = load_matrices::<6, 6>("graph/noise/a.npy");
    for (name, model) in models {
        let load = |what: &str| format!("graph/noise/{name}_{what}.npy");
        // The covariance test inverts a matrix twice, which costs a few digits.
        let tolerance = if name == "gaussian_covariance" {
            1e-14
        } else {
            TOL
        };

        let whitened = load_vectors::<6>(&load("whitened"));
        let whitened = errors.iter().zip(&whitened).map(|(e, expected)| {
            relative_error(model.whiten(e.as_view()).as_view(), expected.as_view())
        });
        check(&format!("{name} whitened"), tolerance, whitened);

        let loss = load_f64(&load("loss")).data;
        let loss = errors.iter().zip(&loss);
        let loss = loss.map(|(e, &expected)| scalar_error(model.loss(e.as_view()), expected));
        check(&format!("{name} loss"), tolerance, loss);

        let system: Vec<DMatrix<f64>> = errors
            .iter()
            .zip(&jacobians)
            .map(|(b, a)| {
                let mut ab = DMatrix::zeros(6, 7);
                ab.columns_mut(0, 6).copy_from(a);
                ab.set_column(6, b);
                model.whiten_system(&mut ab);
                ab
            })
            .collect();
        let a = load_matrices::<6, 6>(&load("system_a"));
        let a = system.iter().zip(&a);
        let a = a.map(|(ab, a)| relative_error(ab.columns(0, 6), a.as_view()));
        check(&format!("{name} system A"), tolerance, a);
        let b = load_vectors::<6>(&load("system_b"));
        let b = system.iter().zip(&b);
        let b = b.map(|(ab, b)| relative_error(ab.columns(6, 1), b.as_view()));
        check(&format!("{name} system b"), tolerance, b);
    }
}

#[test]
fn factors_with_jacobians() {
    let load = |name: &str| format!("graph/factors/{name}.npy");
    let [x1, x2, z_pose] = ["x1", "x2", "z_pose"].map(|name| load_poses(&load(name)));
    let [v1, v2, z_vector3] = ["v1", "v2", "z_vector3"].map(|name| load_vectors::<3>(&load(name)));
    let [b1, b2, z_bias] = ["b1", "b2", "z_bias"].map(|name| load_vectors::<6>(&load(name)));
    let noise3 = || NoiseModel::isotropic_precision(3, 100.0);
    let noise6 =
        || NoiseModel::diagonal_sigmas(Vector6::new(0.1, 0.2, 0.3, 1.0, 2.0, 3.0).as_view());

    type MakeFactor<'a> = Box<dyn Fn(usize) -> Box<dyn Factor> + 'a>;
    let factors: [(&str, MakeFactor); 9] = [
        (
            "prior_pose",
            Box::new(|i| Box::new(Prior::new(0, z_pose[i], noise6()))),
        ),
        (
            "prior_vector3",
            Box::new(|i| Box::new(Prior::new(2, z_vector3[i], noise3()))),
        ),
        (
            "prior_bias",
            Box::new(|i| Box::new(Prior::new(4, Variable::Bias(z_bias[i]), noise6()))),
        ),
        (
            "between_pose",
            Box::new(|i| Box::new(Between::new(0, 1, z_pose[i], noise6()))),
        ),
        (
            "between_vector3",
            Box::new(|i| Box::new(Between::new(2, 3, z_vector3[i], noise3()))),
        ),
        (
            "between_bias",
            Box::new(|i| Box::new(Between::new(4, 5, Variable::Bias(z_bias[i]), noise6()))),
        ),
        (
            "pose_translation_prior",
            Box::new(|i| Box::new(PoseTranslationPrior::new(0, z_vector3[i], noise3()))),
        ),
        (
            "rotate_vector3",
            Box::new(|i| Box::new(RotateVector3::new(0, 3, z_vector3[i], noise3()))),
        ),
        (
            "between_pose_huber",
            Box::new(|i| Box::new(Between::new(0, 1, z_pose[i], noise6().with_huber(1.0)))),
        ),
    ];

    for (name, make_factor) in factors {
        let expected_errors = load_f64(&load(&format!("{name}_error"))).data;
        let expected_jacobians = load_dynamic(&load(&format!("{name}_augmented_jacobian")));
        assert_eq!(expected_jacobians.len(), 20);
        let mut errors = Vec::new();
        let mut jacobians = Vec::new();
        for i in 0..20 {
            let mut values = Values::new();
            values.insert(0, x1[i]);
            values.insert(1, x2[i]);
            values.insert(2, v1[i]);
            values.insert(3, v2[i]);
            values.insert(4, Variable::Bias(b1[i]));
            values.insert(5, Variable::Bias(b2[i]));

            let mut factor = make_factor(i);
            errors.push(scalar_error(factor.error(&values), expected_errors[i]));
            let GaussianFactor::Jacobian(linear) = factor.linearize(&values) else {
                panic!("{name} has no Jacobian")
            };
            jacobians.push(relative_error(
                linear.augmented_jacobian().as_view(),
                expected_jacobians[i].as_view(),
            ));
        }
        // Where the measurement nearly agrees with the poses, the error is a small difference of large
        // numbers and loses a digit or two.
        let tolerance = if name.starts_with("between_pose") {
            5e-14
        } else {
            TOL
        };
        check(&format!("{name} error"), tolerance, errors);
        check(&format!("{name} [A b]"), TOL, jacobians);
    }
}

#[test]
fn factors_with_hessians() {
    let load = |name: &str| format!("graph/factors/{name}.npy");
    let hessian = load_matrices::<6, 6>(&load("container_hessian"));
    let gradient = load_vectors::<6>(&load("container_gradient"));
    let constant = load_f64(&load("container_constant")).data;
    let x0 = load_poses(&load("container_linearization_point"));
    let x = load_poses(&load("container_values"));
    let expected_error = load_f64(&load("container_error")).data;
    let expected_information = load_dynamic(&load("container_augmented_information"));
    let damping_error = load_f64(&load("damping_1e4_error")).data;
    let damping_information = load_dynamic(&load("damping_1e4_augmented_information"));

    let information_error = |linear: &GaussianFactor, expected: &DMatrix<f64>| {
        let GaussianFactor::Hessian(linear) = linear else {
            panic!("expected a Hessian factor")
        };
        relative_error(linear.augmented_information().as_view(), expected.as_view())
    };
    let (mut errors, mut informations, mut dampings) = (vec![], vec![], vec![]);
    for i in 0..20 {
        let mut linearization_point = Values::new();
        linearization_point.insert(0, x0[i]);
        let mut values = Values::new();
        values.insert(0, x[i]);

        let hessian: &Matrix6<f64> = &hessian[i];
        let stored = HessianFactor::new(
            &[(0, 6)],
            hessian.as_view(),
            gradient[i].as_view(),
            constant[i],
        );
        let mut container = LinearContainer::new(stored, &linearization_point);
        errors.push(scalar_error(container.error(&values), expected_error[i]));
        informations.push(information_error(
            &container.linearize(&values),
            &expected_information[i],
        ));

        let mut damping = LinearDamping::isotropic(0, 6, 1e4);
        assert_eq!(damping.error(&values), damping_error[i]);
        dampings.push(information_error(
            &damping.linearize(&values),
            &damping_information[i],
        ));
    }
    check("container error", 1e-14, errors);
    check("container [G g; g' f]", TOL, informations);
    check("damping [G g; g' f]", 0.0, dampings);
}

/// Not in the C++ data: GTSAM looks at the off-diagonal elements before it uses them.
#[test]
fn nearly_diagonal_covariances_become_diagonal() {
    let mut covariance = DMatrix::from_diagonal_element(3, 3, 1e-9);
    covariance[(0, 1)] = 0.9e-9;
    covariance[(1, 0)] = 0.9e-9;
    let dropped = NoiseModel::gaussian_covariance(covariance.as_view()).unwrap();
    let e = Vector3::new(1e-5, -2e-5, 3e-5);
    assert!((dropped.loss(e.as_view()) - 0.5 * e.norm_squared() / 1e-9).abs() < 1e-12);

    covariance *= 2.0;
    let kept = NoiseModel::gaussian_covariance(covariance.as_view()).unwrap();
    let information = covariance.try_inverse().unwrap();
    let expected = 0.5 * (e.transpose() * &information * e)[0];
    assert!((kept.loss(e.as_view()) / expected - 1.0).abs() < 1e-12);

    let indefinite = -DMatrix::<f64>::from_element(2, 2, 1.0);
    assert_eq!(NoiseModel::gaussian_information(indefinite.as_view()), None);
}
