//! Decodes CDR, the byte format of ROS2 messages.
//!
//! A message is a 4-byte header followed by its fields in order, without names. Every number is
//! aligned to its own size, counted from the end of the header. Strings and arrays start with a
//! `u32` length.

use crate::{Imu, PointCloud2, PointField, Result, Stamp};

struct Reader<'a> {
    body: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Result<Self> {
        match data {
            [0, 1, _, _, body @ ..] => Ok(Self { body, position: 0 }),
            _ => Err("not a little-endian CDR message".into()),
        }
    }

    fn bytes(&mut self, length: usize) -> Result<&'a [u8]> {
        let bytes = self.body[self.position..]
            .get(..length)
            .ok_or("message ends too early")?;
        self.position += length;
        Ok(bytes)
    }

    fn aligned<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.position = self.position.next_multiple_of(N).min(self.body.len());
        Ok(self.bytes(N)?.try_into().unwrap())
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.aligned()?))
    }

    fn f64s<const N: usize>(&mut self) -> Result<[f64; N]> {
        let mut values = [0.0; N];
        for value in &mut values {
            *value = f64::from_le_bytes(self.aligned()?);
        }
        Ok(values)
    }

    /// The length of a string includes a terminating zero.
    fn string(&mut self) -> Result<String> {
        let length = self.u32()? as usize;
        let bytes = self.bytes(length)?;
        let text = bytes.strip_suffix(&[0]).unwrap_or(bytes);
        Ok(String::from_utf8(text.to_vec())?)
    }

    /// `std_msgs/Header`
    fn header(&mut self) -> Result<(Stamp, String)> {
        let stamp = Stamp {
            sec: self.u32()? as i32,
            nanosec: self.u32()?,
        };
        Ok((stamp, self.string()?))
    }
}

/// `sensor_msgs/msg/Imu`
pub(crate) fn decode_imu(data: &[u8]) -> Result<Imu> {
    let mut reader = Reader::new(data)?;
    let (stamp, frame_id) = reader.header()?;
    let _orientation = reader.f64s::<4>()?;
    let _covariance = reader.f64s::<9>()?;
    let angular_velocity = reader.f64s()?;
    let _covariance = reader.f64s::<9>()?;
    let linear_acceleration = reader.f64s()?;
    Ok(Imu {
        stamp,
        frame_id,
        linear_acceleration,
        angular_velocity,
    })
}

/// `sensor_msgs/msg/PointCloud2`
pub(crate) fn decode_points(data: &[u8]) -> Result<PointCloud2> {
    let mut reader = Reader::new(data)?;
    let (stamp, frame_id) = reader.header()?;
    let height = reader.u32()?;
    let width = reader.u32()?;
    let mut fields = Vec::new();
    for _ in 0..reader.u32()? {
        fields.push(PointField {
            name: reader.string()?,
            offset: reader.u32()?,
            datatype: reader.u8()?,
            count: reader.u32()?,
        });
    }
    let is_bigendian = reader.u8()? != 0;
    let point_step = reader.u32()?;
    let row_step = reader.u32()?;
    let length = reader.u32()? as usize;
    Ok(PointCloud2 {
        stamp,
        frame_id,
        height,
        width,
        fields,
        is_bigendian,
        point_step,
        row_step,
        data: reader.bytes(length)?.to_vec(),
    })
}
