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
use std::path::{Path, PathBuf};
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
        let text = read_text(&directory.join(STATE_FILE))?;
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

/// A submap as the files of a map have it, see [`read_submaps`].
#[derive(Debug, Clone)]
pub struct SavedSubMap {
    pub id: usize,
    pub t_world_origin: Pose3,
    /// Where the origin was in the odometry, before the global mapping corrected it.
    pub t_odom_origin: Pose3,
    /// Pose of the first frame.
    pub t_origin_endpoint_l: Pose3,
    /// Pose of the last frame.
    pub t_origin_endpoint_r: Pose3,
    /// Times of the first and the last frame, s.
    pub stamps: [f64; 2],
    /// Positions of the IMU at all frames, in the frame of the origin.
    pub trajectory: Vec<Vector3<f64>>,
    /// The points in the frame of the origin, without normals.
    pub cloud: CompactCloud,
}

/// The submaps of a saved map, without what a mapping needs to go on. Reads the maps of both global mappings, and
/// also those of the C++ GLIM.
///
/// The poses have six digits in these files, so the rotations are only orthonormal to about 1e-6.
pub fn read_submaps(map: &Path) -> Result<Vec<SavedSubMap>> {
    let file = map.join("graph.txt");
    let graph = read_text(&file)?;
    let num_submaps = graph.lines().find_map(|l| l.strip_prefix("num_submaps:"));
    let num_submaps: Option<usize> = num_submaps.and_then(|n| n.trim().parse().ok());
    let num_submaps = num_submaps.ok_or_else(|| invalid(&file, "no num_submaps"))?;
    let directories = (0..num_submaps).map(|i| submap_directory(map, i));
    directories.map(|d| SavedSubMap::read(&d)).collect()
}

impl SavedSubMap {
    fn read(directory: &Path) -> Result<Self> {
        let data = SubMapData::read(directory)?;
        let numbers = |name| data.text.lines().filter_map(move |l| l.strip_prefix(name));
        let id = numbers("id:").next().and_then(|id| id.trim().parse().ok());
        let mut stamps = numbers("stamp:").map(|stamp| stamp.trim().parse().ok());
        let first = stamps.next().flatten();
        // A submap can have a single frame.
        let last = stamps.next_back().unwrap_or(first);
        let t_origin_endpoint_l = data.pose("T_origin_endpoint_L:")?;
        let t_lidar_imu = data.pose("T_lidar_imu:")?;
        let t_odom_imus = data.poses("T_odom_lidar:")?;
        let t_odom_imus = t_odom_imus.iter().map(|pose| pose.compose(&t_lidar_imu));
        let t_odom_imus: Vec<_> = t_odom_imus.collect();
        let t_odom_origin = t_odom_imus[0].compose(&t_origin_endpoint_l.inverse());
        let positions = t_odom_imus.iter().map(|pose| pose.translation);
        Ok(Self {
            id: id.ok_or_else(|| invalid(&data.file, "no id"))?,
            t_world_origin: data.pose("T_world_origin:")?,
            t_odom_origin,
            t_origin_endpoint_l,
            t_origin_endpoint_r: data.pose("T_origin_endpoint_R:")?,
            stamps: match (first, last) {
                (Some(first), Some(last)) => [first, last],
                _ => return Err(invalid(&data.file, "no frames with a stamp")),
            },
            trajectory: positions.map(|p| t_odom_origin.transform_to(&p)).collect(),
            cloud: load_points_and_covs(directory)?,
        })
    }
}

/// All points of a saved map, in the world frame. Reads the same maps as [`read_submaps`].
pub fn read_points(map: &Path) -> Result<Vec<Vector3<f64>>> {
    let mut points = Vec::new();
    let directories = (0..).map(|i| submap_directory(map, i));
    for directory in directories.take_while(|directory| directory.exists()) {
        let t_world_origin = SubMapData::read(&directory)?.pose("T_world_origin:")?;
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

/// The content of `data.txt`.
struct SubMapData {
    file: PathBuf,
    text: String,
}

impl SubMapData {
    fn read(directory: &Path) -> Result<Self> {
        let file = directory.join("data.txt");
        let text = read_text(&file)?;
        Ok(Self { file, text })
    }

    /// The first matrix after `name`.
    fn pose(&self, name: &str) -> Result<Pose3> {
        let rest = self.text.split_once(name).map(|(_, rest)| rest);
        rest.and_then(read_matrix).ok_or_else(|| self.no_pose(name))
    }

    /// Every matrix after `name`, at least one.
    fn poses(&self, name: &str) -> Result<Vec<Pose3>> {
        let matrices = self.text.split(name).skip(1).map(read_matrix);
        let poses: Option<Vec<_>> = matrices.collect();
        poses
            .filter(|poses| !poses.is_empty())
            .ok_or_else(|| self.no_pose(name))
    }

    fn no_pose(&self, name: &str) -> Error {
        invalid(&self.file, &format!("no pose after {name}"))
    }
}

/// The 4 x 4 matrix at the beginning of a text.
fn read_matrix(text: &str) -> Option<Pose3> {
    let words = text.split_whitespace().take(16);
    let numbers = words.map(|w| w.parse().ok().filter(|x: &f64| x.is_finite()));
    let numbers: Vec<f64> = numbers.collect::<Option<_>>()?;
    (numbers.len() == 16).then(|| Pose3::from_matrix(&Matrix4::from_row_slice(&numbers)))
}

fn invalid(file: &Path, message: &str) -> Error {
    Error::new(
        ErrorKind::InvalidData,
        format!("{}: {message}", file.display()),
    )
}

/// The error of a missing file does not say which one it is.
fn with_name<T>(file: &Path, result: Result<T>) -> Result<T> {
    result.map_err(|e| Error::new(e.kind(), format!("{}: {e}", file.display())))
}

fn read_text(file: &Path) -> Result<String> {
    with_name(file, fs::read_to_string(file))
}

/// Points with `N` values each, as little endian `f32`.
fn load_floats<const N: usize>(file: &Path) -> Result<Vec<[f32; N]>> {
    let bytes = with_name(file, fs::read(file))?;
    let (values, incomplete) = bytes.as_chunks::<4>().0.as_chunks::<N>();
    if !incomplete.is_empty() || bytes.len() % 4 != 0 {
        return Err(invalid(file, "ends in the middle of a point"));
    }
    Ok(values.iter().map(|v| v.map(f32::from_le_bytes)).collect())
}

fn load_vectors(file: &Path) -> Result<Vec<Vector3<f32>>> {
    let vectors = load_floats::<3>(file)?;
    Ok(vectors.into_iter().map(|v| v.into()).collect())
}

/// Reads what [`SubMap::save`] has written, except for the normals.
fn load_points_and_covs(directory: &Path) -> Result<CompactCloud> {
    let points = load_vectors(&directory.join("points_compact.bin"))?;
    let file = directory.join("covs_compact.bin");
    let covs = load_floats(&file)?;
    if covs.len() != points.len() {
        let (covs, points) = (covs.len(), points.len());
        return Err(invalid(
            &file,
            &format!("{covs} covariances for {points} points"),
        ));
    }
    Ok(CompactCloud {
        points: Arc::new(points),
        normals: Arc::default(),
        covs: Arc::new(covs),
    })
}

/// Reads the points that [`SubMap::save`] has written.
fn load_cloud(directory: &Path) -> Result<CompactCloud> {
    Ok(CompactCloud {
        normals: Arc::new(load_vectors(&directory.join("normals_compact.bin"))?),
        ..load_points_and_covs(directory)?
    })
}
