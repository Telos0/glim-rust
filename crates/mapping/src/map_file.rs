//! Saves and loads a [`GlobalMapping`].
//!
//! The files are those of GLIM (see [`write_map`]) and `state.txt`, which takes the place of `graph.bin` and
//! `values.bin`. Those are written by Boost and hard to read for others. `state.txt` has everything that the
//! mapping needs to go on, except for the points. The other text files are only for the user: their numbers
//! are rounded.
//!
//! # `state.txt`
//!
//! One object per line: its kind, then its numbers. They have as many digits as it takes to read exactly the
//! same number again.
//!
//! ```text
//! glim-rust-map 1                                         version of the format
//! submap 0 <T_origin_endpoint_L> <T_origin_endpoint_R>
//! frame 17 1614.8 <T_lidar_imu> <T_world_imu> <odometry T_world_imu> <velocity> <bias>
//!                                                         belongs to the submap above
//! value x0 pose <T>                                       where the graph is linearized
//! damping x0 1e10
//! matching 0 1                                            target and source
//! between x0 e1 pose <T> precision 1000000
//! between x0 x1 pose <T> information <36 numbers>
//! prior b1 bias <6 numbers> 1000000
//! rotate x0 v1 <3 numbers> 1000000
//! imu 1 <3 noise values> <bias> <stamp dt acceleration angular_velocity>...
//!                                                         between the submaps 0 and 1
//! ```
//!
//! `x0` is the pose of submap 0, and `e1`, `v1`, `b1` are pose, velocity and bias at its end: number `2 i` is
//! the first frame of submap `i`, `2 i + 1` the last. A pose has 12 numbers, the rows of the matrix `[R t]`.

use std::fs;
use std::io::{Error, ErrorKind, Result};
use std::path::Path;
use std::str::{FromStr, SplitAsciiWhitespace};
use std::sync::Arc;

use glim_graph::{Key, Values, Variable};
use glim_imu::{ImuBias, ImuNoise, ImuSample};
use glim_lie::Pose3;
use glim_odometry::EstimationFrame;
use glim_smoother::{symbol, symbol_letter};
use nalgebra::{Matrix3x4, Matrix4, Matrix6, Vector3};

use crate::dump::{submap_directory, write_map};
use crate::{
    CloudMatching, CompactCloud, GlobalMapping, GlobalMappingParams, Information, MapFactor, SubMap,
};

const STATE_FILE: &str = "state.txt";
const HEADER: &str = "glim-rust-map 1";

impl<M: CloudMatching> GlobalMapping<M> {
    /// Writes the map to a directory, with the poses as they are now. C++ calls [`Self::optimize`] first.
    ///
    /// The files are those of [`PoseGraphMapping::save`](crate::PoseGraphMapping::save), and `state.txt` for
    /// [`Self::load`].
    pub fn save(&self, directory: &Path) -> Result<()> {
        let matching_costs = self.factors().iter().filter_map(|factor| match factor {
            MapFactor::Matching { target, source } => {
                Some(format!("{} {target} {source}", M::FACTOR_TYPE))
            }
            _ => None,
        });
        write_map(
            directory,
            self.submaps(),
            &matching_costs.collect::<Vec<_>>(),
        )?;

        let mut text = format!("{HEADER}\n");
        for submap in self.submaps() {
            text += &submap_lines(submap);
        }
        for (key, value) in self.linearization_point().iter() {
            text += &format!("value {} {}\n", key_text(key), variable_text(value));
        }
        for factor in self.factors() {
            text += &factor_line(factor);
        }
        fs::write(directory.join(STATE_FILE), text)
    }

    /// Reads a map that [`Self::save`] has written, to go on with it.
    ///
    /// The parameters should be those of the saved mapping. The result differs from it slightly, because the
    /// points were rounded to `f32` and the optimizer starts anew from the same linearization points.
    ///
    /// The next submap has to come from the same run of the odometry, since its pose is relative to the last
    /// one. The IMU data since the end of the last submap has to be inserted again.
    pub fn load(params: GlobalMappingParams, matching: M, directory: &Path) -> Result<Self> {
        let text = fs::read_to_string(directory.join(STATE_FILE))?;
        let mut state = State::default();
        let mut lines = text.lines().enumerate();
        if lines.next().is_none_or(|(_, header)| header != HEADER) {
            return Err(Error::new(ErrorKind::InvalidData, "not a glim-rust-map 1"));
        }
        for (i, line) in lines {
            state.read_line(line).ok_or_else(|| {
                let message = format!("{STATE_FILE}, line {}: {line:.40}", i + 1);
                Error::new(ErrorKind::InvalidData, message)
            })?;
        }
        for (i, submap) in state.submaps.iter_mut().enumerate() {
            submap.cloud = load_cloud(&submap_directory(directory, i))?;
        }
        Self::from_saved(params, matching, state.submaps, state.factors, state.values)
            .map_err(Error::other)
    }
}

fn submap_lines(submap: &SubMap<CompactCloud>) -> String {
    let mut text = format!(
        "submap {} {} {}\n",
        submap.id,
        pose_text(&submap.t_origin_endpoint_l),
        pose_text(&submap.t_origin_endpoint_r),
    );
    for (frame, odom_frame) in submap.frames.iter().zip(&submap.odom_frames) {
        text += &format!(
            "frame {} {:?} {} {} {} {} {}\n",
            frame.id,
            frame.stamp,
            pose_text(&frame.t_lidar_imu),
            pose_text(&frame.t_world_imu),
            pose_text(&odom_frame.t_world_imu),
            numbers_text(&frame.v_world_imu),
            numbers_text(&frame.imu_bias.to_vector()),
        );
    }
    text
}

fn factor_line(factor: &MapFactor) -> String {
    match factor {
        MapFactor::Damping { key, precision } => {
            format!("damping {} {precision:?}\n", key_text(*key))
        }
        MapFactor::Matching { target, source } => format!("matching {target} {source}\n"),
        MapFactor::Between {
            keys: [key1, key2],
            measured,
            information,
        } => {
            let information = match information {
                Information::Isotropic(precision) => format!("precision {precision:?}"),
                Information::Full(matrix) => format!("information {}", numbers_text(&**matrix)),
            };
            let (key1, key2) = (key_text(*key1), key_text(*key2));
            let measured = variable_text(measured);
            format!("between {key1} {key2} {measured} {information}\n")
        }
        MapFactor::Prior {
            key,
            value,
            precision,
        } => {
            let (key, value) = (key_text(*key), variable_text(value));
            format!("prior {key} {value} {precision:?}\n")
        }
        MapFactor::RotateVector {
            pose,
            vector,
            local,
            precision,
        } => {
            let (pose, vector) = (key_text(*pose), key_text(*vector));
            let local = numbers_text(local);
            format!("rotate {pose} {vector} {local} {precision:?}\n")
        }
        MapFactor::Imu {
            submap,
            noise,
            bias,
            steps,
        } => {
            let noise = [noise.accelerometer, noise.gyroscope, noise.integration];
            let bias = bias.to_vector();
            let mut line = format!(
                "imu {submap} {} {}",
                numbers_text(&noise),
                numbers_text(&bias)
            );
            for (dt, sample) in steps {
                let (a, w) = (&sample.acceleration, &sample.angular_velocity);
                let (a, w) = (numbers_text(a), numbers_text(w));
                line += &format!(" {:?} {dt:?} {a} {w}", sample.stamp);
            }
            line + "\n"
        }
    }
}

/// `{:?}` gives the shortest text from which the same number can be read again.
fn numbers_text<'a>(numbers: impl IntoIterator<Item = &'a f64>) -> String {
    let texts = numbers.into_iter().map(|x| format!("{x:?}"));
    texts.collect::<Vec<_>>().join(" ")
}

fn pose_text(pose: &Pose3) -> String {
    let matrix = pose.to_matrix();
    numbers_text(&matrix.fixed_rows::<3>(0).transpose())
}

fn variable_text(variable: &Variable) -> String {
    match variable {
        Variable::Pose3(pose) => format!("pose {}", pose_text(pose)),
        Variable::Vector3(v) => format!("vector {}", numbers_text(v)),
        Variable::Bias(bias) => format!("bias {}", numbers_text(bias)),
    }
}

fn key_text(key: Key) -> String {
    let letter = symbol_letter(key);
    format!("{letter}{}", key - symbol(letter, 0))
}

/// What was read so far.
#[derive(Default)]
struct State {
    /// Without points
    submaps: Vec<SubMap<CompactCloud>>,
    values: Values,
    factors: Vec<MapFactor>,
}

impl State {
    /// `None` if the line is not as expected.
    fn read_line(&mut self, line: &str) -> Option<()> {
        let mut words = Words(line.split_ascii_whitespace());
        match words.0.next()? {
            "submap" => self.submaps.push(SubMap {
                id: words.read()?,
                // Both come later.
                t_world_origin: Pose3::identity(),
                cloud: CompactCloud::default(),
                t_origin_endpoint_l: words.pose()?,
                t_origin_endpoint_r: words.pose()?,
                frames: Vec::new(),
                odom_frames: Vec::new(),
            }),
            "frame" => {
                let submap = self.submaps.last_mut()?;
                let frame = EstimationFrame {
                    id: words.read()?,
                    stamp: words.read()?,
                    t_lidar_imu: words.pose()?,
                    t_world_imu: words.pose()?,
                    v_world_imu: Vector3::zeros(),
                    imu_bias: ImuBias::default(),
                    covariances: None,
                    raw: Arc::default(),
                    imu_rate_trajectory: Vec::new(),
                    points: Arc::default(),
                    normals: Arc::default(),
                    covs: Arc::default(),
                };
                let odom_t_world_imu = words.pose()?;
                let frame = EstimationFrame {
                    v_world_imu: words.numbers::<3>()?.into(),
                    imu_bias: ImuBias::from_vector(&words.numbers::<6>()?.into()),
                    ..frame
                };
                submap.odom_frames.push(EstimationFrame {
                    t_world_imu: odom_t_world_imu,
                    ..frame.clone()
                });
                submap.frames.push(frame);
            }
            "value" => {
                let key = words.key()?;
                self.values.insert(key, words.variable()?);
            }
            kind => self.factors.push(words.factor(kind)?),
        }
        // Nothing may be left.
        words.0.next().is_none().then_some(())
    }
}

/// The words of a line that were not read yet. The functions return `None` if the next ones do not fit.
struct Words<'a>(SplitAsciiWhitespace<'a>);

impl Words<'_> {
    fn read<T: FromStr>(&mut self) -> Option<T> {
        self.0.next()?.parse().ok()
    }

    fn numbers<const N: usize>(&mut self) -> Option<[f64; N]> {
        let mut numbers = [0.0; N];
        for number in &mut numbers {
            *number = self.read()?;
        }
        Some(numbers)
    }

    fn pose(&mut self) -> Option<Pose3> {
        let matrix = Matrix3x4::from_row_slice(&self.numbers::<12>()?);
        let rotation = matrix.fixed_columns::<3>(0).into();
        Some(Pose3::new(rotation, matrix.column(3).into()))
    }

    fn variable(&mut self) -> Option<Variable> {
        Some(match self.0.next()? {
            "pose" => Variable::Pose3(self.pose()?),
            "vector" => Variable::Vector3(self.numbers::<3>()?.into()),
            "bias" => Variable::Bias(self.numbers::<6>()?.into()),
            _ => return None,
        })
    }

    fn key(&mut self) -> Option<Key> {
        let word = self.0.next()?;
        let letter = word.chars().next().filter(char::is_ascii)?;
        Some(symbol(letter, word[1..].parse().ok()?))
    }

    fn factor(&mut self, kind: &str) -> Option<MapFactor> {
        Some(match kind {
            "damping" => MapFactor::Damping {
                key: self.key()?,
                precision: self.read()?,
            },
            "matching" => MapFactor::Matching {
                target: self.read()?,
                source: self.read()?,
            },
            "between" => MapFactor::Between {
                keys: [self.key()?, self.key()?],
                measured: self.variable()?,
                information: match self.0.next()? {
                    "precision" => Information::Isotropic(self.read()?),
                    "information" => {
                        let numbers = self.numbers::<36>()?;
                        Information::Full(Box::new(Matrix6::from_column_slice(&numbers)))
                    }
                    _ => return None,
                },
            },
            "prior" => MapFactor::Prior {
                key: self.key()?,
                value: self.variable()?,
                precision: self.read()?,
            },
            "rotate" => MapFactor::RotateVector {
                pose: self.key()?,
                vector: self.key()?,
                local: self.numbers::<3>()?.into(),
                precision: self.read()?,
            },
            "imu" => {
                let submap = self.read()?;
                let [accelerometer, gyroscope, integration] = self.numbers()?;
                let bias = ImuBias::from_vector(&self.numbers::<6>()?.into());
                let mut steps = Vec::new();
                while self.0.clone().next().is_some() {
                    let [stamp, dt, ax, ay, az, wx, wy, wz] = self.numbers()?;
                    let sample = ImuSample {
                        stamp,
                        acceleration: Vector3::new(ax, ay, az),
                        angular_velocity: Vector3::new(wx, wy, wz),
                    };
                    steps.push((dt, sample));
                }
                MapFactor::Imu {
                    submap,
                    noise: ImuNoise {
                        accelerometer,
                        gyroscope,
                        integration,
                    },
                    bias,
                    steps,
                }
            }
            _ => return None,
        })
    }
}

/// All points of a saved map, in the world frame. Reads the maps of both global mappings, and also those of the
/// C++ GLIM. The poses have six digits in these files.
pub fn read_points(map: &Path) -> Result<Vec<Vector3<f64>>> {
    let mut points = Vec::new();
    let directories = (0..).map(|i| submap_directory(map, i));
    for directory in directories.take_while(|directory| directory.exists()) {
        let file = directory.join("data.txt");
        let t_world_origin = read_origin(&fs::read_to_string(&file)?).ok_or_else(|| {
            let message = format!("{}: no T_world_origin", file.display());
            Error::new(ErrorKind::InvalidData, message)
        })?;
        let cloud = load_vectors(&directory.join("points_compact.bin"))?;
        points.extend(
            cloud
                .iter()
                .map(|p| t_world_origin.transform_from(&p.cast())),
        );
    }
    if points.is_empty() {
        let message = format!("{}: no submaps with points", map.display());
        return Err(Error::new(ErrorKind::NotFound, message));
    }
    Ok(points)
}

fn read_origin(data: &str) -> Option<Pose3> {
    let (_, matrix) = data.split_once("T_world_origin:")?;
    let numbers = matrix.split_whitespace().take(16);
    let numbers: Vec<f64> = numbers
        .map(|number| number.parse().ok())
        .collect::<Option<_>>()?;
    (numbers.len() == 16).then(|| Pose3::from_matrix(&Matrix4::from_row_slice(&numbers)))
}

fn load_floats(file: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(file)?;
    let numbers = bytes.as_chunks().0.iter();
    Ok(numbers.map(|&b| f32::from_le_bytes(b)).collect())
}

fn load_vectors(file: &Path) -> Result<Vec<Vector3<f32>>> {
    let numbers = load_floats(file)?;
    let vectors = numbers.as_chunks::<3>().0.iter();
    Ok(vectors.map(|&v| v.into()).collect())
}

/// Reads the files that [`SubMap::save`] has written.
fn load_cloud(directory: &Path) -> Result<CompactCloud> {
    let covs = load_floats(&directory.join("covs_compact.bin"))?;
    Ok(CompactCloud {
        points: Arc::new(load_vectors(&directory.join("points_compact.bin"))?),
        normals: Arc::new(load_vectors(&directory.join("normals_compact.bin"))?),
        covs: Arc::new(covs.as_chunks().0.to_vec()),
    })
}
