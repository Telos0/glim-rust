// Derived from gtsam_points (integrated_ct_icp_factor_impl.hpp, integrated_ct_gicp_factor_impl.hpp).
// SPDX-License-Identifier: MIT
// Copyright (c) 2021  Kenji Koide (k.koide@aist.go.jp)

use std::ops::Range;
use std::sync::Arc;

use glim_graph::{Factor, GaussianFactor, HessianFactor, Key, Values};
use glim_lie::Pose3;
use glim_points::{GicpCorrespondences, IVox};
use nalgebra::{Matrix3, SMatrix, SVector, Vector3, Vector6};
use rayon::prelude::*;

use crate::gicp_factor::isometry;

/// Points whose times differ by less than this many seconds share a pose.
const SLOT_DURATION: f64 = 1e-3;

/// Aligns a scan that was taken in motion with a map: the GICP cost as a function of the poses at the
/// begin and at the end of the scan. gtsam_points: `IntegratedCT_GICPFactor_<iVox, PointCloud>`.
///
/// A LiDAR needs 0.1 s for a scan. With an IMU the points can be moved to a common time beforehand. Without
/// one, the motion during the scan is unknown as well, so it is estimated together with the pose. This is
/// the idea of CT-ICP (Dellenbach et al., 2021): "continuous time" because every point has its own pose.
///
/// # Interpolation
///
/// Between the begin `B` and the end `E` the sensor is assumed to move with a constant velocity `v`, in
/// its own frame. This is a motion along a screw, not a straight line. For `t` from 0 to 1:
///
/// ```text
/// v    = Log(B⁻¹ E)            distance of the whole scan, as [rotation, translation]
/// T(t) = B Exp(t v)            T(0) = B, T(1) = E
/// cost = Σ eᵢᵀ Ωᵢ eᵢ           eᵢ = μᵢ - T(tᵢ) aᵢ, see GicpCorrespondences
/// ```
///
/// The points are grouped into slots of 1 ms, so there are only about 100 different `T(t)` in a scan.
///
/// # Derivatives
///
/// For a slot at the time `t`, the GICP cost has the derivatives `H_T` and `b_T` with respect to `T(t)`.
/// This part does not know about the interpolation. The chain rule brings them to `B` and `E`:
///
/// ```text
/// J = [ ∂T/∂B  ∂T/∂E ]         6×12
/// H = Σ Jᵀ H_T J               sum over the slots
/// b = Σ Jᵀ b_T
/// ```
///
/// `J` follows the steps of the interpolation. All perturbations are on the right, `T' = T Exp(ξ)`:
///
/// ```text
/// D = B⁻¹ E                    ∂D/∂B = -Ad(D⁻¹)              ∂D/∂E = I
/// v = Log(D)                   ∂v/∂D = J_Log(D)
/// I = Exp(t v)                 ∂I/∂v = t J_Exp(t v)
/// T = B I                      ∂T/∂B = Ad(I⁻¹)  (I fixed)    ∂T/∂I = 1
///
/// ∂T/∂E = t J_Exp(t v) J_Log(D)
/// ∂T/∂B = Ad(I⁻¹) - ∂T/∂E Ad(D⁻¹)
/// ```
///
/// At `t = 0` this is `∂T/∂B = 1`, `∂T/∂E = 0`, and at `t = 1` the other way round. In between, a point
/// pulls at both poses, more at the one that is closer in time.
///
/// These derivatives are complete except for one thing, as in every GICP: `Ω` depends on the rotation, and
/// that is neglected. The correspondences are those of the last linearization, also for [`Factor::error`].
#[derive(Clone)]
pub struct CtGicpFactor {
    /// Begin and end
    keys: [Key; 2],
    target: Arc<IVox>,
    source_points: Arc<Vec<Vector3<f64>>>,
    source_covs: Arc<Vec<Matrix3<f64>>>,
    slots: Vec<Slot>,
    max_correspondence_distance: f64,
    /// For each slot, from the last linearization
    correspondences: Option<Vec<GicpCorrespondences>>,
    num_correspondences: usize,
}

/// Consecutive points that share a pose.
#[derive(Debug, Clone, PartialEq)]
struct Slot {
    /// 0 at the begin of the scan, 1 at the end
    t: f64,
    points: Range<usize>,
}

impl CtGicpFactor {
    /// `begin` and `end` are the poses of the sensor in the frame of the map. The points are in the frame of
    /// the sensor and sorted by time. `source_times` counts from the begin of the scan.
    pub fn new(
        [begin, end]: [Key; 2],
        target: Arc<IVox>,
        source_points: Arc<Vec<Vector3<f64>>>,
        source_covs: Arc<Vec<Matrix3<f64>>>,
        source_times: &[f64],
        max_correspondence_distance: f64,
    ) -> Self {
        assert_eq!(source_points.len(), source_covs.len());
        assert_eq!(source_points.len(), source_times.len());
        Self {
            keys: [begin, end],
            target,
            source_points,
            source_covs,
            slots: divide_into_slots(source_times),
            max_correspondence_distance,
            correspondences: None,
            num_correspondences: 0,
        }
    }

    /// How many points had a correspondence in the last linearization.
    pub fn num_correspondences(&self) -> usize {
        self.num_correspondences
    }

    /// The points as if they all had been taken at the begin of the scan, for the given motion.
    /// gtsam_points: `deskewed_source_points(values, true)`.
    pub fn deskewed_source_points(&self, begin: &Pose3, end: &Pose3) -> Vec<Vector3<f64>> {
        let velocity = begin.between(end).log();
        let deskew = |slot: &Slot| {
            let t_begin_point = Pose3::exp(&(slot.t * velocity));
            let points = self.source_points[slot.points.clone()].iter();
            points.map(move |p| t_begin_point.transform_from(p))
        };
        self.slots.iter().flat_map(deskew).collect()
    }

    fn find_correspondences(&self, slot: &Slot, pose: &Pose3) -> GicpCorrespondences {
        GicpCorrespondences::find(
            &self.target,
            &self.source_points[slot.points.clone()],
            &self.source_covs[slot.points.clone()],
            self.max_correspondence_distance,
            &isometry(pose),
        )
    }
}

/// C++ calls this the time table. A slot has the time of its first point, so the end of the scan is the first
/// point of the last slot, up to 1 ms before the last point.
fn divide_into_slots(times: &[f64]) -> Vec<Slot> {
    let mut slots: Vec<Slot> = Vec::new();
    for (i, &time) in times.iter().enumerate() {
        match slots.last_mut() {
            Some(slot) if time - slot.t <= SLOT_DURATION => slot.points.end = i + 1,
            _ => slots.push(Slot {
                t: time,
                points: i..i + 1,
            }),
        }
    }
    // If all points have the time 0, the scan has no duration and they belong to its begin.
    let duration = slots.last().map_or(0.0, |slot| slot.t).max(1e-9);
    for slot in &mut slots {
        slot.t /= duration;
    }
    slots
}

impl Factor for CtGicpFactor {
    fn keys(&self) -> &[Key] {
        &self.keys
    }

    /// Without the factor ½, like in C++.
    fn error(&self, values: &Values) -> f64 {
        let [begin, end] = self.keys.map(|key| values.pose3(key));
        let velocity = begin.between(end).log();
        let error = |(i, slot): (usize, &Slot)| {
            let pose = begin.compose(&Pose3::exp(&(slot.t * velocity)));
            let points = &self.source_points[slot.points.clone()];
            match &self.correspondences {
                Some(correspondences) => correspondences[i].error(points, &isometry(&pose)),
                None => self
                    .find_correspondences(slot, &pose)
                    .error(points, &isometry(&pose)),
            }
        };
        // Added in the order of the slots, so that the result does not depend on the number of threads.
        let errors: Vec<f64> = self.slots.par_iter().enumerate().map(error).collect();
        errors.iter().sum()
    }

    fn linearize(&mut self, values: &Values) -> GaussianFactor {
        let [begin, end] = self.keys.map(|key| values.pose3(key));
        let (delta, delta_begin, _) = begin.between_with_jacobians(end);
        let (velocity, velocity_delta): (Vector6<f64>, _) = delta.log_with_jacobian();

        let linearize = |slot: &Slot| {
            // `a_b` is the derivative of `a` with respect to `b`.
            let (increment, increment_velocity) = Pose3::exp_with_jacobian(&(slot.t * velocity));
            let (pose, pose_begin, _) = begin.compose_with_jacobians(&increment);
            let pose_delta = slot.t * increment_velocity * velocity_delta;
            let mut jacobian = SMatrix::<f64, 6, 12>::zeros();
            jacobian
                .fixed_columns_mut::<6>(0)
                .copy_from(&(pose_begin + pose_delta * delta_begin));
            jacobian.fixed_columns_mut::<6>(6).copy_from(&pose_delta);

            let found = self.find_correspondences(slot, &pose);
            let l = found.linearize(&self.source_points[slot.points.clone()], &isometry(&pose));
            (found, jacobian, l)
        };
        let slots: Vec<_> = self.slots.par_iter().map(linearize).collect();

        // Added in the order of the slots, so that the result does not depend on the number of threads.
        let mut h = SMatrix::<f64, 12, 12>::zeros();
        let mut b = SVector::<f64, 12>::zeros();
        let mut error = 0.0;
        let mut num_correspondences = 0;
        let mut correspondences = Vec::with_capacity(slots.len());
        for (found, jacobian, l) in slots {
            h += jacobian.transpose() * l.h_ss * jacobian;
            b += jacobian.transpose() * l.b_s;
            error += l.error;
            num_correspondences += l.num_inliers;
            correspondences.push(found);
        }
        self.correspondences = Some(correspondences);
        self.num_correspondences = num_correspondences;

        let variables = self.keys.map(|key| (key, 6));
        HessianFactor::new(&variables, h.as_view(), (-b).as_view(), error).into()
    }
}
