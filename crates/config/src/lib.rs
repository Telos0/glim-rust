//! Reads GLIM's configuration files: JSON with `//` and `/* */` comments.
//!
//! `config.json` names one file per module, for example `"config_odometry":
//! "config_odometry_gpu.json"`. Swapping a file name there switches the whole module.
//!
//! Ported from `glim/util/config.cpp`. Unlike the original,
//! - a missing file is an error (GLIM logs it and runs on the defaults),
//! - a vector or pose with the wrong number of entries is an error (GLIM silently uses the default).

use std::path::{Path, PathBuf};

use glim_lie::Pose3;
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, String>;

/// One configuration file: parameters grouped by module.
#[derive(Debug, Clone, PartialEq)]
pub struct Config(Value);

impl Config {
    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        match serde_json::from_str(&strip_comments(text)) {
            Ok(value @ Value::Object(_)) => Ok(Self(value)),
            Ok(_) => Err("not a JSON object".into()),
            Err(e) => Err(e.to_string()),
        }
    }

    /// The value of a parameter, or `None` if the file does not have it.
    ///
    /// # Panics
    /// If the value has another type, or an array another length. Running with a default instead
    /// would hide the mistake.
    pub fn get<T: DeserializeOwned>(&self, module: &str, name: &str) -> Option<T> {
        let value = self.0.get(module)?.get(name)?;
        match T::deserialize(value) {
            Ok(value) => Some(value),
            Err(e) => panic!("config parameter {module}/{name} = {value}: {e}"),
        }
    }

    /// Reads a pose stored as `[x, y, z, qx, qy, qz, qw]`. Panics like [`Self::get`].
    pub fn get_pose(&self, module: &str, name: &str) -> Option<Pose3> {
        let [x, y, z, qx, qy, qz, qw] = self.get(module, name)?;
        let rotation = UnitQuaternion::new_normalize(Quaternion::new(qw, qx, qy, qz));
        Some(Pose3::new(
            rotation.to_rotation_matrix().into_inner(),
            Vector3::new(x, y, z),
        ))
    }

    /// Changes or adds a parameter, in memory only.
    pub fn set(&mut self, module: &str, name: &str, value: impl Into<Value>) {
        self.0[module][name] = value.into();
    }

    pub fn write(&self, path: &Path) -> std::io::Result<()> {
        std::fs::write(path, format!("{:#}\n", self.0))
    }
}

/// The configuration directory, with `config.json` loaded.
pub struct GlobalConfig {
    directory: PathBuf,
    pub config: Config,
}

impl GlobalConfig {
    pub fn open(directory: &Path) -> Result<Self> {
        let mut config = Config::read(&directory.join("config.json"))?;
        config.set("global", "config_path", json!(directory));
        Ok(Self {
            directory: directory.into(),
            config,
        })
    }

    /// Loads the file that `config.json` selects for `name`, for example `config_odometry`.
    pub fn load(&self, name: &str) -> Result<Config> {
        Config::read(&self.directory.join(self.file_name(name)))
    }

    fn file_name(&self, name: &str) -> String {
        self.config
            .get("global", name)
            .unwrap_or_else(|| format!("{name}.json"))
    }

    /// Writes `config.json` and all files it selects to `directory`. GLIM stores them with the map.
    pub fn dump(&self, directory: &Path) -> Result<()> {
        let write = |config: &Config, file: &str| {
            let path = directory.join(file);
            config
                .write(&path)
                .map_err(|e| format!("{}: {e}", path.display()))
        };
        std::fs::create_dir_all(directory).map_err(|e| format!("{}: {e}", directory.display()))?;
        write(&self.config, "config.json")?;
        for name in self.config.0["global"].as_object().unwrap().keys() {
            // The directories of the main and the extension configuration, not files
            if name != "config_path" && name != "config_ext" {
                write(&self.load(name)?, &self.file_name(name))?;
            }
        }
        Ok(())
    }
}

/// Removes comments but keeps line breaks, so that parse errors report the right line.
fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(['"', '/']) {
        out.push_str(&rest[..start]);
        rest = &rest[start..];
        let end = if rest.starts_with("//") {
            rest.find('\n').unwrap_or(rest.len())
        } else if let Some(comment) = rest.strip_prefix("/*") {
            comment.find("*/").map_or(rest.len(), |i| i + 4)
        } else {
            // A string, where slashes are not comments. A lone slash is left to the JSON parser.
            let end = if rest.starts_with('"') {
                string_end(rest)
            } else {
                1
            };
            out.push_str(&rest[..end]);
            rest = &rest[end..];
            continue;
        };
        out.extend(rest[..end].matches('\n'));
        rest = &rest[end..];
    }
    out + rest
}

/// Length of the string literal that `text` starts with, quotes included.
fn string_end(text: &str) -> usize {
    let mut escaped = false;
    for (i, c) in text.char_indices().skip(1) {
        match c {
            '"' if !escaped => return i + 1,
            '\\' => escaped = !escaped,
            _ => escaped = false,
        }
    }
    text.len()
}
