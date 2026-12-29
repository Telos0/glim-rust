// Derived from glim (ros_cloud_converter.hpp), MIT License.
// Copyright (c) 2024 koide3

use nalgebra::Vector3;

use crate::RawPoints;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stamp {
    pub sec: i32,
    pub nanosec: u32,
}

impl Stamp {
    pub fn to_sec(self) -> f64 {
        self.sec as f64 + self.nanosec as f64 / 1e9
    }
}

/// Describes one value of each point. `datatype` is a constant of `sensor_msgs/msg/PointField`.
#[derive(Debug, Clone, PartialEq)]
pub struct PointField {
    pub name: String,
    pub offset: u32,
    pub datatype: u8,
    pub count: u32,
}

/// The ROS message `sensor_msgs/msg/PointCloud2`.
///
/// Point `i` occupies the `point_step` bytes of `data` that start at `i * point_step`.
#[derive(Debug, Clone, PartialEq)]
pub struct PointCloud2 {
    pub stamp: Stamp,
    pub frame_id: String,
    pub height: u32,
    pub width: u32,
    pub fields: Vec<PointField>,
    pub is_bigendian: bool,
    pub point_step: u32,
    pub row_step: u32,
    pub data: Vec<u8>,
}

// Constants of sensor_msgs/msg/PointField
const UINT8: u8 = 2;
const UINT16: u8 = 4;
const UINT32: u8 = 6;
const FLOAT32: u8 = 7;
const FLOAT64: u8 = 8;

/// The fields that drivers use for the time of a point.
const TIME_FIELDS: [&str; 4] = ["t", "time", "time_stamp", "timestamp"];

impl PointCloud2 {
    /// Reads the points, their times and their intensities. The last two stay empty if there is no such
    /// field. GLIM: `extract_raw_points`, without colors and rings, which GLIM only passes on.
    ///
    /// `intensity_field` is the parameter of that name in `config_sensors.json`. Integer times are
    /// nanoseconds, others are taken as they are. [`TimeKeeper`](crate::TimeKeeper) finds out what they
    /// mean.
    ///
    /// # Errors
    /// If a field has a type that makes no sense for it, or the data does not match the description.
    pub fn to_raw_points(&self, intensity_field: &str) -> Result<RawPoints, String> {
        if self.is_bigendian {
            return Err("big-endian point clouds are not supported".into());
        }
        let coordinate = |name| {
            let field = self.field(|field| field == name);
            let field = field.ok_or_else(|| format!("point cloud without a field {name}"))?;
            self.column(field, &[FLOAT32, FLOAT64])
        };
        let (x, y, z) = (coordinate("x")?, coordinate("y")?, coordinate("z")?);

        let times = match self.field(|name| TIME_FIELDS.contains(&name)) {
            Some(field) => {
                let mut times = self.column(field, &[UINT32, FLOAT32, FLOAT64])?;
                if field.datatype == UINT32 {
                    times.iter_mut().for_each(|t| *t /= 1e9);
                }
                times
            }
            None => Vec::new(),
        };
        let intensities = match self.field(|name| name == intensity_field) {
            Some(field) => self.column(field, &[UINT8, UINT16, UINT32, FLOAT32, FLOAT64])?,
            None => Vec::new(),
        };
        let points = x.iter().zip(y).zip(z);
        Ok(RawPoints {
            stamp: self.stamp.to_sec(),
            times,
            intensities,
            points: points.map(|((&x, y), z)| Vector3::new(x, y, z)).collect(),
        })
    }

    /// The last one if there are several, like in C++.
    fn field(&self, is_match: impl Fn(&str) -> bool) -> Option<&PointField> {
        self.fields.iter().rfind(|field| is_match(&field.name))
    }

    /// The value of a field for every point.
    fn column(&self, field: &PointField, allowed_types: &[u8]) -> Result<Vec<f64>, String> {
        let PointField {
            name,
            offset,
            datatype,
            ..
        } = field;
        if !allowed_types.contains(datatype) {
            return Err(format!(
                "point field {name} has unsupported type {datatype}"
            ));
        }
        let read = |i: usize| {
            let start = i * self.point_step as usize + *offset as usize;
            let bytes = self.data.get(start..)?;
            Some(match *datatype {
                UINT8 => f64::from(*bytes.first()?),
                UINT16 => f64::from(u16::from_le_bytes(*bytes.first_chunk()?)),
                UINT32 => f64::from(u32::from_le_bytes(*bytes.first_chunk()?)),
                FLOAT32 => f64::from(f32::from_le_bytes(*bytes.first_chunk()?)),
                _ => f64::from_le_bytes(*bytes.first_chunk()?),
            })
        };
        let num_points = self.width as usize * self.height as usize;
        let values: Option<Vec<f64>> = (0..num_points).map(read).collect();
        values.ok_or_else(|| format!("point cloud data ends too early for {num_points} points"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(name: &str, offset: u32, datatype: u8) -> PointField {
        PointField {
            name: name.into(),
            offset,
            datatype,
            count: 1,
        }
    }

    /// Two points in the layout x (f64), y (f32), z (f32), unused (u8), intensity (u16), time (u32).
    fn cloud() -> PointCloud2 {
        let mut data = Vec::new();
        for i in 0..2u8 {
            data.extend((1.5 + f64::from(i)).to_le_bytes());
            data.extend(2.5f32.to_le_bytes());
            data.extend((-3.5f32).to_le_bytes());
            data.push(99);
            data.extend((300 + u16::from(i)).to_le_bytes());
            data.extend((100_000_000 * u32::from(i)).to_le_bytes());
        }
        PointCloud2 {
            stamp: Stamp {
                sec: 7,
                nanosec: 500_000_000,
            },
            frame_id: String::new(),
            height: 1,
            width: 2,
            fields: vec![
                field("x", 0, FLOAT64),
                field("y", 8, FLOAT32),
                field("z", 12, FLOAT32),
                field("reflectivity", 17, UINT16),
                field("t", 19, UINT32),
            ],
            is_bigendian: false,
            point_step: 23,
            row_step: 46,
            data,
        }
    }

    #[test]
    fn reads_packed_fields_of_different_types() {
        let raw = cloud().to_raw_points("reflectivity").unwrap();
        assert_eq!(
            raw,
            RawPoints {
                stamp: 7.5,
                times: vec![0.0, 0.1],
                intensities: vec![300.0, 301.0],
                points: vec![Vector3::new(1.5, 2.5, -3.5), Vector3::new(2.5, 2.5, -3.5)],
            }
        );
        assert!(
            cloud()
                .to_raw_points("intensity")
                .unwrap()
                .intensities
                .is_empty()
        );
    }

    #[test]
    fn rejects_what_it_cannot_read() {
        let error = |change: fn(&mut PointCloud2)| {
            let mut cloud = cloud();
            change(&mut cloud);
            cloud.to_raw_points("reflectivity").unwrap_err()
        };
        assert!(error(|c| c.fields[2].name = "w".into()).contains("without a field z"));
        assert!(error(|c| c.fields[4].datatype = UINT16).contains("t has unsupported type 4"));
        assert!(error(|c| c.width = 3).contains("ends too early"));
        assert!(error(|c| c.is_bigendian = true).contains("big-endian"));
    }
}
