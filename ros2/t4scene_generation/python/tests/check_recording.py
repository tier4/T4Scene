"""Compare live-style ingestion with replay of an uncompressed Autoware bag."""

import argparse
import logging
from collections import Counter
from importlib import import_module
from itertools import groupby
from operator import itemgetter
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from rclpy.serialization import deserialize_message
import rosbag2_py
from t4scene_generation import SceneBuilder


def check_recording(bag):
    configs = Path(get_package_share_directory("t4scene_generation")) / "configs"
    config = configs / "online.yaml"
    replay = SceneBuilder.open_bag(bag, config)
    live = SceneBuilder(config)
    components = ("odometry", "steering", "indicator", "annotations", "traffic_lights", "route")
    topics = {live.topic(key): key for key in components}

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id=""), rosbag2_py.ConverterOptions("", "")
    )
    types = {}
    for topic in reader.get_all_topics_and_types():
        if topic.name in topics:
            package, namespace, name = topic.type.split("/")
            types[topic.name] = getattr(import_module(f"{package}.{namespace}"), name)
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(types)))
    counts = Counter()
    rejected = 0
    last_check = None
    decisions = 0

    def records():
        while reader.has_next():
            yield reader.read_next()

    # An inclusive cutoff identifies a decision after all messages sharing
    # that receipt time. Compare snapshots at these boundaries.
    for received, messages in groupby(records(), key=itemgetter(2)):
        anchor = None
        for topic, payload, _ in messages:
            try:
                if len(payload) < 4:
                    raise RuntimeError("truncated CDR header")
                msg = deserialize_message(payload, types[topic])
            except RuntimeError as error:
                logging.warning(
                    "Skipping unreadable message on %s at %d ns: %s", topic, received, error
                )
                rejected += 1
                continue
            if not live.ingest(msg, received):
                rejected += 1
                continue
            key = topics[topic]
            if key not in counts:
                # Exercise the irregular-timestamp interface used by a consumer
                # that retains its own history of decoded component observations.
                row = live.convert(msg)
                stamp = msg.header.stamp if hasattr(msg, "header") else msg.stamp
                assert row.timestamps_ns.tolist() == [stamp.sec * 10**9 + stamp.nanosec]
            counts[key] += 1
            if key != "odometry":
                continue
            anchor = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if anchor is None:
            continue
        if last_check is not None and anchor - last_check < 5_000_000_000:
            continue
        scene = live.build_window(anchor, "decision", received_through_ns=received)
        recorded = replay.build_window(anchor, "decision", received_through_ns=received)
        assert recorded.to_proto() == scene.to_proto()
        last_check = anchor
        decisions += 1

    assert decisions, "recording has no accepted odometry decisions"
    offline = SceneBuilder.open_bag(bag, configs / "range.yaml")
    recording = offline.build_range("drive")
    recording.validate()
    train = SceneBuilder.open_bag(bag, configs / "window.yaml")
    anchors = train.window_anchors()
    window = train.build_recorded_window(anchors[len(anchors) // 2], "train")
    window.validate()
    print(
        f"{sum(counts.values())} accepted messages, {rejected} discarded, "
        f"{decisions} matching decisions, "
        f"{len(recording.timestamps_ns)} range rows, {len(anchors)} candidate training windows, "
        f"{len(window.timestamps_ns)} rows in the checked training window"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    check_recording(parser.parse_args().bag)
