# Build Scenes in Python

`t4scene_generation.SceneBuilder` builds editable `t4scene.T4Scene`
objects from typed ROS2 messages or rosbag2 recordings.

## Install the Python interface

[Install the ROS2 packages](../README.md#install-on-ros2-humble) with the
default Python bindings and source their installed ROS environment.
`t4scene_generation` builds Scenes from observations. Use
[`t4scene_ros`](../../t4scene_ros/README.md) to convert individual messages
to and from Python records.

The standalone `t4scene` wheel provides the records. Install it from the same
checkout with the Python interpreter used by ROS. On Ubuntu 22.04 with ROS2
Humble, install `python3-venv` and run these commands from the repository root.

```bash
/usr/bin/python3 -m venv .venv
.venv/bin/pip install .
```

Run the examples in the sourced ROS environment using the resulting
`.venv/bin/python`.

## Generate training windows from a bag

Set `bag` to the path of your rosbag2 recording. Both `SceneBuilder(config)`
and `SceneBuilder.open_bag(bag, config)` accept a YAML file path or a complete
[profile dictionary](../configs/README.md). `open_bag()` loads the configured
topics once, and the builder reuses those observations for each window.

```python
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from t4scene_generation import SceneBuilder

configs = Path(get_package_share_directory("t4scene_generation")) / "configs"
bag = Path("/data/drive_01")
builder = SceneBuilder.open_bag(bag, configs / "window.yaml")

for anchor_ns in builder.window_anchors(interval_ns=500_000_000):
    scene = builder.build_recorded_window(anchor_ns, f"drive-01-{anchor_ns}")
    # Pass the Scene to a training adapter or dataset writer.
```

`window_anchors()` makes regularly spaced requests starting at the first
odometry measurement. Each request selects the latest odometry measurement at
or before the request time, and each matched timestamp appears once. The
example requests anchors every 500 ms, so the returned anchors can be
irregularly spaced. Each Scene still has 117 rows on the preset's 100 ms grid
with missing observations masked.

When a simulator records on a clock ahead of the original drive by a fixed
amount, pass that difference in nanoseconds. For example, if a measurement
at 10 s in the drive appears at 12 s in the bag, use
`SceneBuilder.open_bag(bag, config, clock_offset_ns=2_000_000_000)`.
The builder subtracts the offset from both measurements and receipts before
indexing the bag. A negative offset moves times forward. The default is zero.
Use the resulting Scene clock for anchors, receipt cutoffs, range bounds and
any messages you ingest afterwards. Opening fails if a shifted measurement
exceeds the ROS Time range or a receipt exceeds signed 64-bit nanoseconds.

`build_recorded_window()` limits receipt times only in history and current
rows. Pass `received_through_ns=decision_time_ns` when you know the decision
time on the Scene clock. Without it, the anchor must match an odometry measurement.
In `sorted` mode the latest receipt at that measurement stamp wins, so the
fallback can include corrections that were unavailable at the first decision.
Future rows use the full recording. A cutoff on `build_window()` applies to
every row instead. Regenerating a dataset with an input cutoff can change
which observations it contains.

Before resampling, use `observation_timestamps_ns(component)` to check topic
coverage and detect gaps. It returns a sorted, unique `int64` NumPy array of
shape `(N,)`. A receipt-ordered route reports receipt times.
`odometry_positions()` returns a `float64` NumPy array of shape `(N, 3)`,
aligned with `observation_timestamps_ns("odometry")`. Use these positions to
screen bags by traveled distance without generating training windows.

Single-message, window and range conversions accept a scene ID string or
`t4scene.SceneMetadata`. Use the latter to store a recording ID,
for example `SceneMetadata("sample-42", recording_id="drive-01")` after importing `SceneMetadata` from `t4scene`.

## Generate a whole recording or a range

Use the `bag` and `configs` paths defined above. Use optional `start_ns` and
`end_ns` to build a segment. In this example `t0_ns` and `t1_ns` are timestamps
on the builder's clock, and the segment must contain an odometry
measurement. See [range boundaries](../configs/README.md#range).

```python
recording = SceneBuilder.open_bag(bag, configs / "range.yaml")
whole = recording.build_range("drive-01")
segment = recording.build_range("segment-01", start_ns=t0_ns, end_ns=t1_ns)

Path("drive-01.pb").write_bytes(whole.to_proto().SerializeToString())
```

## Read vehicle boxes from older recordings

By default, the generator preserves the reported box dimensions. For a
Perception recording whose vehicle boxes exclude mirrors, enable the legacy
dimensions when opening the bag. Using the `bag` and `configs` paths above:

```python
from t4scene_generation import LEGACY_VEHICLE_BOX_EXPANSION, SceneBuilder

builder = SceneBuilder.open_bag(
    bag, configs / "window.yaml", box_expansion=LEGACY_VEHICLE_BOX_EXPANSION
)
```

The preset widens car, truck and bus boxes. For trucks and buses it also
extends the front and shifts the center by half the extension. A box with
unavailable orientation or an unusable quaternion can only be widened. For a
sign-unknown heading, longitudinal velocity below −0.5 m/s reverses the shift.
For other dimensions, pass a mapping from ROS classification ID to
`(total_width_added, front_extension)`, both finite, nonnegative distances in metres.
The same keyword is available on `SceneBuilder` when ingesting messages directly.

## Build from messages you receive

Keep one builder and call `builder.ingest(msg, received_ns)` in each ROS
callback. Supply the callback receipt time in nanoseconds. Use
`builder.topic("odometry")` and the other [input keys](../configs/README.md#ros2-inputs)
to look up topic names. An unconfigured input has an empty topic name and
`ingest()` returns `False` for its messages. An unknown key raises `ValueError`.

When a tracked-object message repeats an ID, `ingest()` and `open_bag()`
collapse exact copies. If the entries differ, they keep the one nearest in
raw XY to the last eligible observation of that ID, before box expansion.
The reference must have an earlier measurement time, have arrived by this
message's receipt time, and be within the configured annotation age limit.
If the nearest entries tie or there is no reference, the builder omits that
ID and keeps the other tracks and the timestamp.

Initialize the builder with `online.yaml` or pass a complete profile dictionary
to `SceneBuilder`. Record the latest odometry stamp
only when its `ingest()` returns `True`. At each decision, use that stamp as
`anchor_ns` and the decision time as `decision_received_ns`. Read decision and
callback receipt times from the same clock. For
[receipt-time route selection](../configs/README.md#select-the-active-route),
that clock must share a time base with odometry.

```python
# During setup, using the installed configs path from above:
builder = SceneBuilder(configs / "online.yaml")

# In the decision callback:
scene = builder.build_window(
    anchor_ns,
    "decision-42",
    received_through_ns=decision_received_ns,
)
```

With this cutoff, the current row can use a route received after the
odometry anchor. `build_latest_window()` instead selects routes through
the latest accepted odometry stamp.

With an ingestion buffer, use `discard_before(measurement_ns)` to release old
observations while retaining support for the earliest history row. With the
online preset, keep 3.6 s of history plus a 1 s tracked-object lookback. Use
`reset()` to clear the buffer before switching recordings or restarting the
clock.

### Convert one observation

If you only need to convert an observation while keeping your own history,
`builder.convert(tracked_objects_msg)` returns a one-row Scene at the message's
measurement time. Single-message conversions collapse exact copies and raise
`ValueError` when entries with the same tracked-object ID differ. Use
`ingest()` when you need the builder's history to resolve a conflict.

The Scene-only builders and their `_with_outputs` counterparts both write
per-frame tracked-object annotations with source `ONLINE` by default. For a
simulator ground-truth object stream, pass `SceneMetadata(scene_id, object_annotation_source="simulator")`. Set
`include_annotations` to false to omit them. The paired builder returns
the same Scene and a separate `PerceptionOutputs`. A window exports the observation
selected at its current frame. A range collects distinct observations selected
across its grid, each at the original measurement time. A held measurement
appears once. Missing input produces no entry, while an observed empty object
list produces a timestamped entry with no detections.

```python
scene = builder.build_range("drive-01")
scene, outputs = builder.build_range_with_outputs("drive-01", include_annotations=False)
payload = outputs.to_proto().SerializeToString()
```

`convert_tracked_objects()` returns one timestamped `Objects` batch. For sensor-frame input, supply
the 4×4 rigid transform from the message frame to the Scene frame at the
message stamp. For input already in the Scene frame, omit the transform.

```python
from t4scene_generation import convert_tracked_objects

annotations = convert_tracked_objects(tracked_objects_msg, scene_from_message=scene_from_message)
```

This function also accepts `box_expansion`. It shifts each affected center in
the message's horizontal plane, applies the full 3D transform, and then
projects footprints and motion into Scene XY.

## Replay an online decision

Open the recording with the same configuration as the live node. Pass the
odometry anchor and decision cutoff to `build_window()` on the Scene clock.
If the anchor and cutoff are still on the bag clock, subtract
`clock_offset_ns` from each once.
Matching a live decision requires the recording to preserve receipt times
and input order.

```python
replay = SceneBuilder.open_bag(bag, configs / "online.yaml")
scene = replay.build_window(
    anchor_ns,
    "decision-42",
    received_through_ns=decision_received_ns,
)
```

See the [installed-package examples](tests/test_generation.py) for message
ingestion, window generation and bag replay.
