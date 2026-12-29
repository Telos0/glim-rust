// Derived from glim (imu_integration.cpp), MIT License.
// Copyright (c) 2024 koide3

use std::collections::VecDeque;

use glim_lie::Pose3;
use nalgebra::Vector3;

use crate::{ImuBias, ImuNoise, NavState, PreintegratedImu};

/// One IMU measurement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuSample {
    /// seconds
    pub stamp: f64,
    /// m/s², including the reaction to gravity
    pub acceleration: Vector3<f64>,
    /// rad/s
    pub angular_velocity: Vector3<f64>,
}

/// Queue of IMU samples that can be integrated over a time interval. GLIM: `IMUIntegration`.
///
/// Every query returns a `cursor`: the number of samples with a stamp up to the end of the interval.
/// Passing it to [`Self::erase`] keeps exactly the samples that the next interval needs.
#[derive(Debug, Clone)]
pub struct ImuIntegrator {
    noise: ImuNoise,
    queue: VecDeque<ImuSample>,
    /// The last one that was erased, to interpolate between it and the first one in the queue.
    last_erased: Option<ImuSample>,
}

/// The samples of a time interval, from [`ImuIntegrator::find`].
#[derive(Debug, Clone, PartialEq)]
pub struct ImuSteps {
    /// How long each sample is held (seconds), and the sample. The durations add up to the length of
    /// the interval.
    pub steps: Vec<(f64, ImuSample)>,
    /// Number of samples inside the interval. If `steps` has one more entry, that one fills the gap
    /// between the last sample and the end of the interval.
    pub num_samples: usize,
    pub cursor: usize,
}

/// Result of [`ImuIntegrator::integrate`].
#[derive(Debug, Clone, PartialEq)]
pub struct Integration {
    pub preintegrated: PreintegratedImu,
    /// Number of samples inside the interval, see [`ImuSteps::num_samples`]. GLIM does not trust the
    /// result below 2.
    pub num_samples: usize,
    pub cursor: usize,
}

/// Result of [`ImuIntegrator::predict_poses`].
#[derive(Debug, Clone, PartialEq)]
pub struct PredictedPoses {
    pub times: Vec<f64>,
    /// `T_world_imu` at `times`
    pub poses: Vec<Pose3>,
    pub cursor: usize,
}

impl ImuIntegrator {
    pub fn new(noise: ImuNoise) -> Self {
        Self {
            noise,
            queue: VecDeque::new(),
            last_erased: None,
        }
    }

    /// Appends a sample. Samples have to arrive in the order of their stamps.
    pub fn insert(&mut self, sample: ImuSample) {
        self.queue.push_back(sample);
    }

    /// The samples in the queue, oldest first.
    pub fn samples(&self) -> &VecDeque<ImuSample> {
        &self.queue
    }

    /// Drops the oldest `cursor` samples.
    ///
    /// # Panics
    /// If the queue holds fewer samples.
    pub fn erase(&mut self, cursor: usize) {
        self.last_erased = self.queue.drain(..cursor).next_back().or(self.last_erased);
    }

    /// Selects the samples that cover `[start, end]`. GLIM: `find_imu_data`.
    ///
    /// Each sample is held *backwards*, over the time since the previous one:
    /// ```text
    /// start     s₁        s₂        s₃   end        s₄
    ///   |--s₁---|---s₂----|---s₃----|-s₄--|          |
    /// ```
    /// - The first one reaches back to `start`, no matter how far.
    /// - Samples at or before `start`, or with the stamp of their predecessor, are skipped.
    /// - The rest after the last sample uses the next one, `s₄`. If that has not arrived yet, it uses
    ///   the newest sample in the queue, even one from before `start`.
    /// - An empty queue gives no steps, so the interval is not covered.
    ///
    /// Beware of the combination with [`PreintegratedImu::integrate`], which rotates a sample with the
    /// orientation at the *start* of its step, while these samples were taken at the end. When turning
    /// at `ω`, the acceleration including gravity is therefore off by `dt |ω × (a - g)|`: about
    /// 0.05 m/s² at 200 Hz and 1 rad/s about a horizontal axis. Yaw alone does not tilt gravity. This is
    /// GLIM's behavior, kept as it is. It is the same as a clock that is off by half a step, so `imu_time_offset`
    /// in the configuration removes it.
    pub fn find(&self, start: f64, end: f64) -> ImuSteps {
        let mut steps = Vec::new();
        let mut last_stamp = start;
        let mut cursor = 0;
        for sample in self.queue.iter().take_while(|sample| sample.stamp <= end) {
            cursor += 1;
            let dt = sample.stamp - last_stamp;
            if dt > 0.0 {
                steps.push((dt, *sample));
                last_stamp = sample.stamp;
            }
        }
        let num_samples = steps.len();

        let rest = end - last_stamp;
        if rest > 0.0 {
            steps.extend(
                self.queue
                    .get(cursor)
                    .or(self.queue.back())
                    .map(|sample| (rest, *sample)),
            );
        }
        ImuSteps {
            steps,
            num_samples,
            cursor,
        }
    }

    /// Interpolates between the samples before and after `stamp`. If there is only one of them, returns that.
    /// `None` without any samples.
    pub fn measurement_at(&self, stamp: f64) -> Option<ImuSample> {
        let next = self.queue.partition_point(|sample| sample.stamp <= stamp);
        let before = match next {
            0 => self.last_erased.as_ref(),
            _ => self.queue.get(next - 1),
        };
        let (a, b) = match (before, self.queue.get(next)) {
            (Some(a), Some(b)) => (a, b),
            (Some(only), None) | (None, Some(only)) => return Some(*only),
            (None, None) => return None,
        };
        // An erased sample can be later than `stamp`.
        let ratio = ((stamp - a.stamp) / (b.stamp - a.stamp)).max(0.0);
        Some(ImuSample {
            stamp,
            acceleration: a.acceleration.lerp(&b.acceleration, ratio),
            angular_velocity: a.angular_velocity.lerp(&b.angular_velocity, ratio),
        })
    }

    /// Preintegrates `[start, end]`. GLIM: `integrate_imu` with `num_integrated`.
    pub fn integrate(&self, start: f64, end: f64, bias: &ImuBias) -> Integration {
        let ImuSteps {
            steps,
            num_samples,
            cursor,
        } = self.find(start, end);

        let mut preintegrated = PreintegratedImu::new(self.noise, *bias);
        for (dt, sample) in &steps {
            preintegrated.integrate(&sample.acceleration, &sample.angular_velocity, *dt);
        }
        Integration {
            preintegrated,
            num_samples,
            cursor,
        }
    }

    /// Predicts the pose at `start`, at every sample inside the interval and at `end`, given the
    /// state at `start`. GLIM: `integrate_imu` with `pred_times` and `pred_poses`.
    ///
    /// Without any samples the pose stays where it is.
    pub fn predict_poses(
        &self,
        start: f64,
        end: f64,
        state: &NavState,
        bias: &ImuBias,
    ) -> PredictedPoses {
        if self.queue.is_empty() {
            return PredictedPoses {
                times: vec![start, end],
                poses: vec![state.pose(); 2],
                cursor: 0,
            };
        }

        let ImuSteps {
            steps,
            num_samples,
            cursor,
        } = self.find(start, end);

        let mut times = vec![start];
        let mut poses = vec![state.pose()];
        let mut preintegrated = PreintegratedImu::new(self.noise, *bias);
        for (i, (dt, sample)) in steps.iter().enumerate() {
            preintegrated.integrate(&sample.acceleration, &sample.angular_velocity, *dt);
            times.push(if i < num_samples { sample.stamp } else { end });
            poses.push(preintegrated.predict(state, bias).pose());
        }
        PredictedPoses {
            times,
            poses,
            cursor,
        }
    }
}
