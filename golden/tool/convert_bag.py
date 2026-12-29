"""Copies the first messages of the os1_128_01 bag to .mcap bags, written by ROS2 itself."""
import sys

import rosbag2_py

source, out, count = sys.argv[1], sys.argv[2] + "/bag", 330
cdr = rosbag2_py.ConverterOptions("cdr", "cdr")

for compression in ["None", "Lz4", "Zstd"]:
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=source, storage_id="sqlite3"), cdr)
    config = f"/tmp/{compression}.yaml"
    with open(config, "w") as f:
        f.write(f"compression: {compression}\n")
    writer = rosbag2_py.SequentialWriter()
    directory = f"{out}/mcap_{compression.lower()}"
    writer.open(rosbag2_py.StorageOptions(uri=directory, storage_id="mcap", storage_config_uri=config), cdr)
    for topic in reader.get_all_topics_and_types():
        writer.create_topic(topic)
    for _ in range(count):
        writer.write(*reader.read_next())
    del writer  # Writes the index at the end of the file
