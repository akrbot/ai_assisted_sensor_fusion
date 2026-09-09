"""Read a rosbag2 bag into plain-Python (stamp, message) lists.

No rclpy.init()/node required — message deserialization only needs the
message class (resolved via rosidl_runtime_py) and the rclpy serialization
codec, not a live ROS graph.
"""

from typing import Any

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def read_all_messages(bag_path: str, topics: list) -> dict:
    """Return {topic: [(stamp_sec, deserialized_msg), ...]} sorted by stamp.

    Topics not present in the bag are returned as empty lists (not an error —
    a run without GPS faults, say, may not need a `/fault_state` topic from
    an older recording).
    """
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id='sqlite3')
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format='cdr', output_serialization_format='cdr')
    reader.open(storage_options, converter_options)

    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    wanted = set(topics)
    msg_classes = {
        name: get_message(topic_types[name])
        for name in wanted if name in topic_types
    }

    out: dict = {name: [] for name in wanted}
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        if topic not in wanted:
            continue
        msg_cls = msg_classes.get(topic)
        if msg_cls is None:
            continue
        msg = deserialize_message(data, msg_cls)
        out[topic].append((t_ns * 1e-9, msg))

    for name in out:
        out[name].sort(key=lambda pair: pair[0])
    return out


def extract_stamp(msg, bag_stamp: float) -> float:
    """Prefer the message's own header.stamp (what the live EKF/nodes use for
    time-alignment, e.g. kalmanfilters/ekf_node_base.py's callbacks) over the
    bag's recorded arrival time. Falls back to `bag_stamp` for message types
    with no header (gazebo_msgs/ModelStates has none)."""
    header = getattr(msg, 'header', None)
    if header is not None:
        return header.stamp.sec + header.stamp.nanosec * 1e-9
    return bag_stamp


def with_header_stamps(messages: list) -> list:
    """[(bag_stamp, msg), ...] -> [(resolved_stamp, msg), ...], re-sorted."""
    resolved = [(extract_stamp(msg, bag_stamp), msg) for bag_stamp, msg in messages]
    resolved.sort(key=lambda pair: pair[0])
    return resolved
