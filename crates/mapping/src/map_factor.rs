use glim_graph::factors::{Between, LinearDamping, Prior, RotateVector3};
use glim_graph::{Factor, Key, NoiseModel, Variable};
use glim_imu::{ImuBias, ImuNoise, ImuSample, PreintegratedImu};
use glim_smoother::{ImuFactor, symbol};
use nalgebra::{Matrix6, Vector3};

/// Pose of a submap, `T_world_origin`.
pub(crate) fn pose_key(submap: usize) -> Key {
    symbol('x', submap as u64)
}

/// The two ends of a submap, where it is connected with the IMU data between the submaps.
#[derive(Debug, Clone, Copy)]
pub(crate) enum End {
    /// The first frame
    Left = 0,
    /// The last frame
    Right = 1,
}

/// The variables of the IMU at one end of a submap: pose `e`, velocity `v` and bias `b`.
pub(crate) fn end_keys(submap: usize, end: End) -> [Key; 3] {
    let index = 2 * submap as u64 + end as u64;
    ['e', 'v', 'b'].map(|letter| symbol(letter, index))
}

/// What the graph of [`GlobalMapping`](crate::GlobalMapping) consists of.
///
/// This is a description from which the actual factor can be made, as often as needed: when it is new, after
/// a failure of the optimizer, and after loading a map.
#[derive(Debug, Clone, PartialEq)]
pub enum MapFactor {
    /// Resists every step of a pose, but does not pull it anywhere.
    Damping { key: Key, precision: f64 },
    /// The VGICP cost between two submaps. One factor for each voxelmap of the target.
    Matching { target: usize, source: usize },
    /// Measures the difference between two variables.
    Between {
        keys: [Key; 2],
        measured: Variable,
        information: Information,
    },
    /// Pulls a variable towards a value.
    Prior {
        key: Key,
        value: Variable,
        precision: f64,
    },
    /// The vector `local` in the frame of a pose, rotated to the world, is the variable `vector`.
    RotateVector {
        pose: Key,
        vector: Key,
        local: Vector3<f64>,
        precision: f64,
    },
    /// The IMU samples between the end of the submap before `submap` and its beginning.
    Imu {
        submap: usize,
        noise: ImuNoise,
        bias: ImuBias,
        /// How long each sample is held, and the sample.
        steps: Vec<(f64, ImuSample)>,
    },
}

/// How much a measurement counts: the inverse of its covariance.
#[derive(Debug, Clone, PartialEq)]
pub enum Information {
    Isotropic(f64),
    Full(Box<Matrix6<f64>>),
}

impl MapFactor {
    /// Makes the factor. `None` for [`Self::Matching`], which needs the submaps.
    pub(crate) fn build(&self) -> Option<Box<dyn Factor>> {
        Some(match self {
            Self::Matching { .. } => return None,
            Self::Damping { key, precision } => {
                Box::new(LinearDamping::isotropic(*key, 6, *precision))
            }
            Self::Between {
                keys: [key1, key2],
                measured,
                information,
            } => {
                let noise = match information {
                    Information::Isotropic(p) => {
                        NoiseModel::isotropic_precision(measured.dim(), *p)
                    }
                    Information::Full(m) => {
                        let m = nalgebra::DMatrix::from_column_slice(6, 6, m.as_slice());
                        NoiseModel::gaussian_information(m.as_view()).expect("positive definite")
                    }
                };
                Box::new(Between::new(*key1, *key2, *measured, noise))
            }
            Self::Prior {
                key,
                value,
                precision,
            } => {
                let noise = NoiseModel::isotropic_precision(value.dim(), *precision);
                Box::new(Prior::new(*key, *value, noise))
            }
            Self::RotateVector {
                pose,
                vector,
                local,
                precision,
            } => {
                let noise = NoiseModel::isotropic_precision(3, *precision);
                Box::new(RotateVector3::new(*pose, *vector, *local, noise))
            }
            Self::Imu {
                submap,
                noise,
                bias,
                steps,
            } => {
                let mut preintegrated = PreintegratedImu::new(*noise, *bias);
                for (dt, sample) in steps {
                    preintegrated.integrate(&sample.acceleration, &sample.angular_velocity, *dt);
                }
                Box::new(ImuFactor::new(Self::imu_keys(*submap), preintegrated))
            }
        })
    }

    /// The variables of a [`Self::Imu`] factor. The bias is that of the older submap.
    fn imu_keys(submap: usize) -> [Key; 5] {
        let [pose_i, velocity_i, bias] = end_keys(submap - 1, End::Right);
        let [pose_j, velocity_j, _] = end_keys(submap, End::Left);
        [pose_i, velocity_i, pose_j, velocity_j, bias]
    }

    /// The variables that the factor connects.
    pub fn keys(&self) -> Vec<Key> {
        match self {
            Self::Damping { key, .. } | Self::Prior { key, .. } => vec![*key],
            Self::Matching { target, source } => vec![pose_key(*target), pose_key(*source)],
            Self::Between { keys, .. } => keys.to_vec(),
            Self::RotateVector { pose, vector, .. } => vec![*pose, *vector],
            Self::Imu { submap, .. } => Self::imu_keys(*submap).to_vec(),
        }
    }
}
