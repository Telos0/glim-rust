// Derived from glim (odometry_estimation_gpu.cpp), MIT License.
// Copyright (c) 2024 koide3

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;

use glim_config::Config;
use glim_gpu::overlap;
use glim_graph::{FactorGraph, Values, Variable};
use glim_lie::so3;
use glim_odometry::{EstimationFrame, bias_key, pose_key, velocity_key};
use nalgebra::Vector3;

use crate::scan_matching::{MODULE, Scan};

/// Decides which scans are kept, so that new ones can be matched with them for longer than the time window
/// of the smoother. This is what prevents drift as long as the sensor stays in one place.
pub(crate) struct Keyframes {
    strategy: Strategy,
    max_num_keyframes: usize,
    /// Ids of the frames, oldest first
    ids: Vec<usize>,
}

enum Strategy {
    /// Compares what the scans see. From Koide et al., "Globally Consistent and Tightly Coupled 3D LiDAR
    /// Inertial Mapping", ICRA 2022.
    Overlap {
        /// A keyframe with a smaller overlap with the newest one is removed.
        min_overlap: f64,
        /// A scan becomes a keyframe if not more than this fraction of it is covered by the others.
        max_overlap: f64,
    },
    /// Compares only the poses. From Engel et al., "Direct Sparse Odometry", PAMI 2018.
    Displacement {
        /// metres
        delta_trans: f64,
        /// rad
        delta_rot: f64,
        /// If there are too many, keeps the newest two like the paper, and not the oldest two like GLIM.
        protect_newest: bool,
    },
    /// Watches how well the pose of the newest scan is determined. From Kuo et al., "Redesigning SLAM for
    /// Arbitrary Multi-Camera Systems", ICRA 2020.
    Entropy {
        /// A new keyframe is needed below this fraction of the average.
        threshold: f64,
        /// Since the last keyframe
        average: f64,
        num_frames: usize,
    },
}

type Scans = BTreeMap<usize, Scan>;

impl Keyframes {
    pub(crate) fn new(config: &Config) -> Result<Self, String> {
        let number = |name, default| config.get::<f64>(MODULE, name).unwrap_or(default);
        let strategy: Option<String> = config.get(MODULE, "keyframe_update_strategy");
        let strategy = match strategy.as_deref() {
            Some("OVERLAP") | None => Strategy::Overlap {
                min_overlap: number("keyframe_min_overlap", 0.1),
                max_overlap: number("keyframe_max_overlap", 0.9),
            },
            Some("DISPLACEMENT") => Strategy::Displacement {
                delta_trans: number("keyframe_delta_trans", 1.0),
                delta_rot: number("keyframe_delta_rot", 0.25),
                // Not in GLIM
                protect_newest: config
                    .get(MODULE, "keyframe_protect_newest")
                    .unwrap_or(false),
            },
            Some("ENTROPY") => Strategy::Entropy {
                threshold: number("keyframe_entropy_thresh", 0.99),
                average: 0.0,
                num_frames: 0,
            },
            Some(other) => {
                return Err(format!("keyframe_update_strategy {other} is not supported"));
            }
        };
        Ok(Self {
            strategy,
            max_num_keyframes: config.get(MODULE, "max_num_keyframes").unwrap_or(10),
            ids: Vec::new(),
        })
    }

    pub(crate) fn ids(&self) -> &[usize] {
        &self.ids
    }

    /// To compare it with C++.
    #[cfg(all(test, feature = "recordings"))]
    pub(crate) fn entropy_average(&self) -> Option<f64> {
        match self.strategy {
            Strategy::Entropy { average, .. } => Some(average),
            _ => None,
        }
    }

    /// Makes the newest frame a keyframe if it is needed, and removes others if there are too many.
    pub(crate) fn update(
        &mut self,
        scans: &Scans,
        frames: &VecDeque<EstimationFrame>,
        new_factors: FactorGraph,
    ) {
        let newest = frames[frames.len() - 1].id;
        if !self.needs(newest, scans, frames, new_factors) {
            return;
        }
        self.ids.push(newest);
        if self.ids.len() <= self.max_num_keyframes {
            return;
        }
        match self.strategy {
            Strategy::Overlap { min_overlap, .. } => {
                self.ids
                    .retain(|&id| overlap_between(scans, &[id], newest) >= min_overlap);
                if self.ids.len() > self.max_num_keyframes {
                    self.remove_least_useful(scans);
                }
            }
            Strategy::Displacement { protect_newest, .. } => {
                self.remove_most_crowded(scans, protect_newest);
            }
            Strategy::Entropy { .. } => {
                self.ids.remove(0);
            }
        }
    }

    fn needs(
        &mut self,
        newest: usize,
        scans: &Scans,
        frames: &VecDeque<EstimationFrame>,
        new_factors: FactorGraph,
    ) -> bool {
        match &mut self.strategy {
            Strategy::Overlap { max_overlap, .. } => {
                self.ids.is_empty() || overlap_between(scans, &self.ids, newest) <= *max_overlap
            }
            Strategy::Displacement {
                delta_trans,
                delta_rot,
                ..
            } => self.ids.last().is_none_or(|last| {
                let motion = scans[last].t_world_imu.between(&scans[&newest].t_world_imu);
                motion.translation.norm() >= *delta_trans
                    || so3::log(&motion.rotation).norm() >= *delta_rot
            }),
            Strategy::Entropy {
                threshold,
                average,
                num_frames,
            } => {
                let information = information(frames, new_factors);
                *num_frames += 1;
                *average += (information - *average) / *num_frames as f64;
                // Without enough points the Hessian may be singular, and the logarithm NaN or -∞. That
                // also needs a keyframe, and must not stay in the average.
                let is_fine = information > *average * *threshold;
                let needed = self.ids.is_empty() || !is_fine;
                if needed {
                    (*average, *num_frames) = (0.0, 0);
                }
                needed
            }
        }
    }

    /// Removes the keyframe that shares little with the newest one, or that the others can replace.
    fn remove_least_useful(&mut self, scans: &Scans) {
        let (&newest, others) = self.ids.split_last().expect("there are keyframes");
        let score = |&id: &usize| {
            let rest: Vec<usize> = others
                .iter()
                .copied()
                .filter(|&other| other != id)
                .collect();
            overlap_between(scans, &[id], newest) * (1.0 - overlap_between(scans, &rest, id))
        };
        let scores = others.iter().map(score).enumerate();
        let worst = scores.min_by(|a, b| a.1.total_cmp(&b.1));
        self.ids.remove(worst.expect("there are keyframes").0);
    }

    /// Removes a keyframe that the newest one does not see any more. If there is none, one that is far away
    /// and has many others around it, so that there are more keyframes near the sensor than far from it.
    fn remove_most_crowded(&mut self, scans: &Scans, protect_newest: bool) {
        let (&newest, others) = self.ids.split_last().expect("there are keyframes");
        // The paper always keeps the two newest keyframes: the one that was just added, which is not in
        // `others`, and the one before it. GLIM keeps the two oldest ones instead, because the list begins
        // with them, and only from the second rule (odometry_estimation_gpu.cpp:337).
        let (start, end) = if protect_newest {
            (0, others.len().saturating_sub(1))
        } else {
            (2, others.len())
        };
        let hidden = |&id: &usize| overlap_between(scans, &[id], newest) < 0.01;
        if let Some(i) = others[..end].iter().position(hidden) {
            self.ids.remove(i);
            return;
        }
        let position = |id: &usize| scans[id].t_world_imu.translation;
        let positions: Vec<_> = others.iter().map(position).collect();
        let worst = most_crowded(&positions, &position(&newest), start..end);
        self.ids.remove(worst);
    }
}

/// The index of the candidate that is far away from the newest keyframe and has many others around it.
fn most_crowded(others: &[Vector3<f64>], newest: &Vector3<f64>, candidates: Range<usize>) -> usize {
    let mut worst = (0, 0.0);
    for i in candidates {
        let rest = others.iter().enumerate().filter(|&(j, _)| j != i);
        let distances = rest.map(|(_, other)| (others[i] - other).norm());
        let crowd: f64 = distances.map(|distance| 1.0 / (distance + 1e-3)).sum();
        let score = (others[i] - newest).norm().sqrt() * crowd;
        if score > worst.1 {
            worst = (i, score);
        }
    }
    worst.0
}

/// Fraction of the points of a scan that fall into a coarse voxel of at least one of the targets.
fn overlap_between(scans: &Scans, targets: &[usize], source: usize) -> f64 {
    let source = &scans[&source];
    let targets = targets.iter().map(|id| {
        let target = &scans[id];
        let coarsest = target.voxelmaps.last().expect("there is a voxelmap");
        let t_target_source = target.t_world_imu.between(&source.t_world_imu);
        (&**coarsest, t_target_source)
    });
    overlap(&targets.collect::<Vec<_>>(), &source.cloud)
}

/// The logarithm of the determinant of the Hessian for the pose of the newest frame: the negative entropy,
/// up to a constant. It includes the IMU, although the C++ parameter is called `matching_cost_factors`.
fn information(frames: &VecDeque<EstimationFrame>, new_factors: FactorGraph) -> f64 {
    let mut values = Values::new();
    for frame in frames {
        values.insert(pose_key(frame.id), frame.t_world_imu);
        values.insert(velocity_key(frame.id), frame.v_world_imu);
        values.insert(
            bias_key(frame.id),
            Variable::Bias(frame.imu_bias.to_vector()),
        );
    }
    let mut graph = FactorGraph::new();
    for factor in new_factors.into_factors() {
        if factor.keys().iter().all(|&key| values.get(key).is_some()) {
            graph.add_boxed(factor);
        }
    }
    let dense = graph.linearize(&values).to_dense();
    let newest = pose_key(frames[frames.len() - 1].id);
    let mut columns = dense.columns().iter();
    let (_, columns) = columns
        .find(|(key, _)| *key == newest)
        .expect("the graph contains the pose");
    let hessian = dense.hessian();
    hessian
        .fixed_view::<6, 6>(columns.start, columns.start)
        .determinant()
        .ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A keyframe every 2 m on a straight line.
    #[test]
    fn protected_keyframes() {
        let at = |x: f64| Vector3::new(x, 0.0, 0.0);
        let others = [0.0, 2.0, 4.0, 6.0, 8.0].map(at);
        assert_eq!(most_crowded(&others, &at(10.0), 2..5), 2);
        assert_eq!(most_crowded(&others, &at(10.0), 0..4), 1);
    }
}
