"""Reads the os1_128_01 bag with ROS2's own reader and stores what the messages contain."""
import os
import sys

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Imu, PointCloud2

bag, out = sys.argv[1], sys.argv[2] + "/bag"
os.makedirs(out, exist_ok=True)

reader = rosbag2_py.SequentialReader()
reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id="sqlite3"), rosbag2_py.ConverterOptions("", ""))
reader.set_filter(rosbag2_py.StorageFilter(topics=["/os_cloud_node/imu", "/os_cloud_node/points"]))

order, imu_stamps, imu_values, points, fields = [], [], [], [], None
while reader.has_next():
    topic, data, received = reader.read_next()
    is_points = topic.endswith("points")
    order.append([received, is_points])
    msg = deserialize_message(data, PointCloud2 if is_points else Imu)
    stamp = [msg.header.stamp.sec, msg.header.stamp.nanosec]
    if not is_points:
        assert msg.header.frame_id == "os_imu"
        a, w = msg.linear_acceleration, msg.angular_velocity
        imu_stamps.append(stamp)
        imu_values.append([a.x, a.y, a.z, w.x, w.y, w.z])
        continue
    assert msg.header.frame_id == "os_sensor" and not msg.is_bigendian
    these = [[f.name, f.offset, f.datatype, f.count] for f in msg.fields]
    assert fields in (None, these)
    fields = these
    # Too large to store. The weights make the sum depend on the order of the words.
    words = np.frombuffer(msg.data, "<u4").astype(np.uint64)
    checksum = (words * np.arange(1, len(words) + 1, dtype=np.uint64)).sum().astype(np.int64)
    points.append(stamp + [msg.height, msg.width, msg.point_step, msg.row_step, len(msg.data), checksum])

print(fields)
np.save(out + "/order.npy", np.array(order, np.int64))
np.save(out + "/imu_stamps.npy", np.array(imu_stamps, np.int64))
np.save(out + "/imu_values.npy", np.array(imu_values, np.float64))
np.save(out + "/points.npy", np.array(points, np.int64))
np.save(out + "/fields.npy", np.array([f[1:] for f in fields], np.int64))
