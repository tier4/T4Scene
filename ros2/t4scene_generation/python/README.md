# Build Scenes in Python

`t4scene_generation.SceneBuilder` builds editable `t4scene.T4Scene`
objects from typed ROS2 messages or rosbag2 recordings.

## Install the Python interface

[Install the ROS2 generator](../README.md#install-on-ros2-humble) with Python
bindings enabled, then source its installed ROS environment. Install the
`t4scene` SDK using the same Python version as ROS. From the repository root
on Ubuntu 22.04 with ROS2 Humble, for example:

```bash
/usr/bin/python3 -m venv .venv
.venv/bin/pip install .
```

Run the examples in the sourced ROS environment using the resulting
`.venv/bin/python`.

## Generate training windows from a bag

Set `bag` to the path of your rosbag2 recording. `open_bag()` loads the
configured topics once, and the builder reuses those observations for each
window.

```python
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from t4scene_generation import SceneBuilder

configs = Path(get_package_share_directory("t4scene_generation")) / "configs"
bag = Path("/data/drive_01")
builder = SceneBuilder.open_bag(bag, configs / "window.yaml")

for anchor_ns in builder.window_anchors(interval_ns=500_000_000):
    scene = builder.build_window(anchor_ns, f"drive-01-{anchor_ns}")
    # Pass the Scene to a training adapter or dataset writer.
```

`window_anchors()` makes regularly spaced requests starting at the first
odometry measurement. Each request selects the latest odometry measurement at
or before the request time, and each matched timestamp appears once. The
example requests anchors every 500 ms, so the returned anchors can be
irregularly spaced. Each Scene still has 117 rows on the preset's 100 ms grid
with missing observations masked.

The window and range build methods accept a scene ID string or
`t4scene.SceneMetadata`. Use the latter to store a recording ID and tags,
for example `SceneMetadata("sample-42", recording_id="drive-01",
tags=("weather:rain",))` after importing `SceneMetadata` from `t4scene`.

## Generate a whole recording or a range

Use the `bag` and `configs` paths defined above. Use optional `start_ns` and
`end_ns` to build a segment. In this example `t0_ns` and `t1_ns` are timestamps
in the bag's measurement clock, and the segment must contain an odometry
measurement. See [range boundaries](../configs/README.md#range).

```python
recording = SceneBuilder.open_bag(bag, configs / "range.yaml")
whole = recording.build_range("drive-01")
segment = recording.build_range("segment-01", start_ns=t0_ns, end_ns=t1_ns)

Path("drive-01.pb").write_bytes(whole.to_proto().SerializeToString())
```

## Replay an online decision

Use the online preset with the original decision's `anchor_ns` and
`decision_received_ns`. The inclusive receipt cutoff keeps messages that
the decision had received, even when their receipt time is later than
the measurement-time anchor.

```python
replay = SceneBuilder.open_bag(bag, configs / "online.yaml")
scene = replay.build_window(
    anchor_ns,
    "decision-42",
    received_through_ns=decision_received_ns,
)
```

Matching a live decision requires the same input message order and receipt
times as the original stream.

## Build from messages you receive

If your code already receives decoded ROS messages, construct
`SceneBuilder(configs / "online.yaml")` and call
`builder.ingest(msg, received_ns)` in each callback. Use
`builder.topic("odometry")` and the other [input keys](../configs/README.md#ros2-inputs)
to look up the configured topic names. An unconfigured input returns an empty
topic name and its `ingest()` calls return `False`. An unknown component name
raises `ValueError`.

For a live decision, use the latest accepted odometry stamp as the grid anchor
and the decision time from the same clock used for callback receipt times.

```python
scene = builder.build_window(
    latest_odometry_ns,
    "decision-42",
    received_through_ns=decision_received_ns,
)
```

This lets the current row use a route received between the anchor and the
decision. Use `build_latest_window()` when you want route selection through the
odometry anchor itself, without a separate decision cutoff.

If you only need to convert an observation while keeping your own history,
`builder.convert(tracked_objects_msg)` returns a one-row Scene at the message's
measurement time and leaves the buffer untouched.

With an ingestion buffer, use `discard_before(measurement_ns)` to release old
observations while retaining support for the earliest history row. Use
`reset()` to clear the buffer when switching recordings or restarting the
clock. Rejected odometry timestamps under the online preset produce a
rate-limited warning, and the latest window still uses the last buffered
odometry as its anchor.

See the [installed-package examples](tests/test_generation.py) for message
ingestion, window generation and bag replay.
