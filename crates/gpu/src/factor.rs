use std::sync::{Arc, OnceLock};

use glim_graph::{Factor, GaussianFactor, HessianFactor, Key, Pending, Values};
use glim_lie::Pose3;
use nalgebra::{Matrix3, Matrix6, SMatrix, SVector, Vector6};

use crate::gaussian::symmetric;
use crate::point_cloud::GpuPointCloud;
use crate::vgicp::{Job, Output};
use crate::voxelmap::GpuVoxelMap;

/// VGICP cost between a voxelmap and a frame. gtsam_points: `IntegratedVGICPFactorGPU`.
///
/// See `glim_points::VgicpFactor` for the cost function. It has no factor ½, like in C++.
///
/// [`Factor::start_linearize`] and [`Factor::start_error`] only put the factor into a queue. The
/// first result that is needed computes all of them at once.
#[derive(Clone)]
pub struct GpuVgicpFactor {
    /// Target and source, or only the source.
    keys: Vec<Key>,
    fixed_target_pose: Option<Pose3>,
    target: Arc<GpuVoxelMap>,
    source: Arc<GpuPointCloud>,
    surface_validation: bool,
    /// Relative pose at the last linearization, which determines the correspondences.
    linearization_point: Option<Pose3>,
    num_inliers: usize,
}

impl GpuVgicpFactor {
    /// A factor between two variable poses.
    pub fn binary(
        target_key: Key,
        source_key: Key,
        target: Arc<GpuVoxelMap>,
        source: Arc<GpuPointCloud>,
    ) -> Self {
        Self::new(vec![target_key, source_key], None, target, source)
    }

    /// A factor for the source pose only.
    ///
    /// C++ rounds the target pose to `f32`, which has steps of 0.5 mm at 5 km from the origin. This
    /// does not.
    pub fn unary(
        fixed_target_pose: Pose3,
        source_key: Key,
        target: Arc<GpuVoxelMap>,
        source: Arc<GpuPointCloud>,
    ) -> Self {
        Self::new(vec![source_key], Some(fixed_target_pose), target, source)
    }

    fn new(
        keys: Vec<Key>,
        fixed_target_pose: Option<Pose3>,
        target: Arc<GpuVoxelMap>,
        source: Arc<GpuPointCloud>,
    ) -> Self {
        assert!(target.gpu.is_same(&source.gpu), "different connections");
        Self {
            keys,
            fixed_target_pose,
            target,
            source,
            surface_validation: false,
            linearization_point: None,
            num_inliers: 0,
        }
    }

    /// Ignore points whose surface cannot be seen from the target frame. This prevents matches
    /// between the two sides of a wall. Off by default, but on in the odometry of GLIM.
    ///
    /// In C++ `clone` loses this setting.
    ///
    /// # Panics
    /// If the source has no normals.
    pub fn set_surface_validation(&mut self, enable: bool) {
        assert!(!enable || self.source.has_normals, "no normals");
        self.surface_validation = enable;
    }

    /// The number of source points with a voxel at the last linearization.
    pub fn num_inliers(&self) -> usize {
        self.num_inliers
    }

    /// `T_target⁻¹ T_source`
    fn relative_pose(&self, values: &Values) -> Pose3 {
        let source = values.pose3(self.keys[self.keys.len() - 1]);
        match &self.fixed_target_pose {
            Some(target) => target.between(source),
            None => values.pose3(self.keys[0]).between(source),
        }
    }

    /// Computes the cost at `evaluation_point` with the correspondences of `linearization_point`.
    fn start(
        &self,
        linearization_point: Pose3,
        evaluation_point: Pose3,
        derivatives: bool,
    ) -> impl FnOnce() -> Output + use<> {
        self.source.gpu.start(Job {
            target: self.target.clone(),
            source: self.source.clone(),
            linearization_point,
            evaluation_point,
            surface_validation: self.surface_validation,
            derivatives,
            output: Arc::new(OnceLock::new()),
        })
    }

    fn linear_factor(&self, t_target_source: &Pose3, output: &Output) -> GaussianFactor {
        let error = f64::from(output[0]);
        let (h_tt, b_t) = unpack(output);

        // Moving the source by ξ in its own frame has the same effect on the relative pose as moving
        // the target by -Ad(T) ξ, so J_s = -J_t Ad(T) for every point.
        let ad = t_target_source.adjoint();
        let h_ts = -h_tt * ad;
        let h_ss = -ad.transpose() * h_ts;
        let b_s = -ad.transpose() * b_t;

        // GTSAM stores the gradient with the opposite sign.
        if let &[source] = &self.keys[..] {
            let linear = -b_s;
            return HessianFactor::new(&[(source, 6)], h_ss.as_view(), linear.as_view(), error)
                .into();
        }
        let mut hessian = SMatrix::<f64, 12, 12>::zeros();
        hessian.fixed_view_mut::<6, 6>(0, 0).copy_from(&h_tt);
        hessian.fixed_view_mut::<6, 6>(0, 6).copy_from(&h_ts);
        hessian.fixed_view_mut::<6, 6>(6, 0).tr_copy_from(&h_ts);
        hessian.fixed_view_mut::<6, 6>(6, 6).copy_from(&h_ss);
        let mut linear = SVector::<f64, 12>::zeros();
        linear.fixed_rows_mut::<6>(0).copy_from(&-b_t);
        linear.fixed_rows_mut::<6>(6).copy_from(&-b_s);
        let variables = [(self.keys[0], 6), (self.keys[1], 6)];
        HessianFactor::new(&variables, hessian.as_view(), linear.as_view(), error).into()
    }
}

/// `H_tt` and `b_t`, see [`crate::vgicp::OUTPUTS`].
fn unpack(output: &Output) -> (Matrix6<f64>, Vector6<f64>) {
    let o = output.map(f64::from);
    let triangle = |i: usize| symmetric(std::array::from_fn(|k| o[i + k]));
    let rotation_translation = Matrix3::from_column_slice(&o[8..17]);
    let mut h_tt = Matrix6::zeros();
    h_tt.fixed_view_mut::<3, 3>(0, 0).copy_from(&triangle(17));
    h_tt.fixed_view_mut::<3, 3>(0, 3)
        .copy_from(&rotation_translation);
    h_tt.fixed_view_mut::<3, 3>(3, 0)
        .tr_copy_from(&rotation_translation);
    h_tt.fixed_view_mut::<3, 3>(3, 3).copy_from(&triangle(23));
    (h_tt, Vector6::from_column_slice(&o[2..8]))
}

impl Factor for GpuVgicpFactor {
    fn keys(&self) -> &[Key] {
        &self.keys
    }

    fn error(&self, values: &Values) -> f64 {
        self.start_error(values)()
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        self.start_linearize(values)()
    }

    fn start_error<'a>(&'a self, values: &Values) -> Pending<'a, f64> {
        let pose = self.relative_pose(values);
        let wait = self.start(self.linearization_point.unwrap_or(pose), pose, false);
        Box::new(move || f64::from(wait()[0]))
    }

    fn start_linearize<'a>(&'a mut self, values: &Values) -> Pending<'a, GaussianFactor> {
        let pose = self.relative_pose(values);
        self.linearization_point = Some(pose);
        let wait = self.start(pose, pose, true);
        Box::new(move || {
            let output = wait();
            self.num_inliers = output[1] as usize;
            self.linear_factor(&pose, &output)
        })
    }
}
