# Configure ROS2 Scene generation

A generation profile specifies the output time grid, ROS topics, coordinate
frames, and how to select observations for each row. To adapt a preset, copy
its YAML file, edit the fields you need, and pass the path to `SceneBuilder`
or `open_bag()`. In [Python](../python/README.md), both accept a complete
profile dictionary too. In [C++](../cpp/README.md), use
`SceneBuilder::from_yaml()` to build from YAML text for direct message ingestion.

## Choose a preset

Use the preset closest to the Scene you need. All three place rows 100 ms
apart using the odometry measurement clock. Their Scene frame is `map` and
their vehicle body frame is `base_link`.

| Preset | Output | Observation order | Visibility |
| --- | --- | --- | --- |
| [online.yaml](online.yaml) | 36 history rows and the current row | `received_monotonic` | `decision_snapshot` |
| [window.yaml](window.yaml) | 36 history rows, the current row, and 80 future rows | `sorted` | `decision_snapshot` |
| [range.yaml](range.yaml) | A whole recording or a bounded interval | `sorted` | `all_observations` |

## Validate generated Scenes

`validate_scene` defaults to `true` and checks each Scene built by a window or
range method before returning it. Only `online.yaml` sets it to `false`.
Incoming observations and polygon footprints are checked in either case.

## Set the time grid

Use a positive integer for `grid.interval_ns`. It controls the time between
rows within a Scene. The interval passed to `window_anchors()` controls how
often to request a Scene from a recording. You can request a window every
500 ms while keeping the rows within each window 100 ms apart.

### Window

Set `mode: window` and provide `grid.history_steps` and `grid.future_steps` as
nonnegative 32-bit unsigned counts. These count rows strictly before and after
the anchor. The anchor is always included at `current_index = history_steps`.
The window keeps its configured row count when the recording starts late,
ends early, or has gaps. Fields without eligible observations are masked.

### Range

Use `build_range()` with `mode: range` to sample a whole recording or pass
`start_ns` (inclusive) and `end_ns` (exclusive) on the measurement clock.
The interval must contain odometry. With both bounds supplied, the start
must precede the end.

The [range preset](range.yaml) uses the following defaults. You can omit
any of these settings in a custom range profile.

| Setting | Effect |
| --- | --- |
| `grid.reference_input: odometry` | Odometry supplies the reference timestamps. It is the only supported range reference input. |
| `grid.first_row: first_reference_in_range` | Row zero starts at the first odometry stamp inside the interval, which can be later than `start_ns`. Its `current_index` is 0. |
| `observations.visibility: all_observations` | Measurements on either side of a row can support resampling, including measurements outside the requested interval. Each input still follows its own selection rule. |

With an end bound, the last grid row falls strictly before it. Without one,
the grid ends at or before the final odometry stamp.

## ROS2 inputs

Each enabled input needs a distinct topic under `inputs` and a matching entry
under `resampling`. Odometry is required and supplies the reference clock.
Each resampling entry has a `method` and the limits that apply to that method.
Input-specific settings belong under its `options` mapping.
To disable an optional input, remove both entries. The offline presets bind
acceleration in addition to the six inputs in the online preset.

| Input key | ROS message | Scene data |
| --- | --- | --- |
| `odometry` | `nav_msgs/msg/Odometry` | 3D pose, linear and angular velocities, and the covariance of the position in `position_covariances_3d` |
| `steering` | `autoware_vehicle_msgs/msg/SteeringReport` | Road-wheel angle from `steering_tire_angle` in radians |
| `indicator` | `autoware_vehicle_msgs/msg/TurnIndicatorsReport` | Turn-indicator state |
| `annotations` | `autoware_perception_msgs/msg/TrackedObjects` | Timestamped box, cylinder, and polygon batches |
| `traffic_lights` | `autoware_perception_msgs/msg/TrafficLightGroupArray` | Signal group IDs and element observations |
| `route` | `autoware_planning_msgs/msg/LaneletRoute` | Lane alternatives and preferred lanes in `routes`, goal-to-Scene transforms in `goal_poses_3d`, and start-to-Scene transforms in `start_poses_3d` |
| `acceleration` | `geometry_msgs/msg/AccelWithCovarianceStamped` | Linear acceleration, rotated into Scene axes |

The position covariance is the upper-left 3×3 block of the odometry message's
pose covariance, which is expressed in the Scene frame. A row interpolated
between two messages takes the same weighted mean of their covariances as of
their positions. The covariance of a message is unknown when the block is all
zero or fails the SDK's rule for a stored covariance (finite, symmetric and
positive semidefinite within its tolerance, see
[the wire format](../../../t4scene/proto/README.md)); the pose of that message
is still used, and every covariance the generator keeps can be exported. The
symmetric part of the block is stored. A source that never reports one leaves the column out.

The start pose of a route is unknown when its orientation is not a unit
quaternion; the route and its goal are still used.

For bag input, the configured odometry topic must exist. An optional topic may
be absent. Any bound topic present in the bag must use the listed message type
and CDR serialization.

### Choose frames

Set nonempty `frames.scene` and `frames.body` names. Supply odometry with the
Scene frame as its parent and the body frame as its child. The builder stores
the body-to-Scene pose and rotates both twist vectors into Scene axes. Tracked
objects and route goals must already be expressed in the Scene frame.

### Acceleration axes

The builder matches `header.frame_id` to `frames.scene` or `frames.body`.
Set `resampling.acceleration.options.axes` to `body` or `scene` to override
the header. The offline presets use `body` for Autoware's
`/localization/acceleration`.

For a body-axis sample, the builder uses the odometry selection rule at that
sample's measurement time to rotate it into Scene axes before resampling. A
sample without supporting odometry cannot supply acceleration. For `convert()`
on a single body-axis acceleration message, ingest supporting odometry first.

### Tracked objects and routes

The builder uses the reported quaternion when it is finite and its norm is
within 0.001 of one, regardless of `orientation_availability`. An unusable
quaternion masks orientation, heading, rotated motion, and any dependent
polygon footprint. With a usable quaternion, nonfinite velocity or
acceleration masks only the affected field. The first classification with the
highest finite score determines the category. An empty list, a list without a
finite score, or an unknown winning label yields `UNKNOWN` and retains the
object.

Boxes and cylinders use width, length, and height in object axes, in ROS y,
x, z order. A nonfinite cylinder width is masked. The builder retains track
IDs and groups objects by shape. Keep the original ROS traversal order
separately if a consumer uses it to break ties.

Scene generation and `convert()` include usable polygon footprints and
normalize their rings to counterclockwise order in Scene axes. The builder
marks an unusable footprint as unavailable and retains the tracked object.

The builder retains lane primitives and skips area primitives and area-only
segments. A primitive with an empty type is treated as a lane. The preferred
lane must belong to its segment.

## Select visible observations

The **measurement time** is the stamp in the message, such as `header.stamp`
in odometry or `stamp` in steering. The **receipt time** is when the live
callback received it or when the recorder logged it. Grid times and API
timestamps are integer nanoseconds.

`open_bag()` subtracts `clock_offset_ns` (default zero) from both times
before applying the rules below. Pass anchors and cutoffs on the resulting
Scene clock. This preserves the delay between measurement and receipt.

The rules below apply to inputs sampled by measurement time. See
[route selection](#select-the-active-route) for the receipt-time rule.

| `observations.visibility` | Eligible measurements |
| --- | --- |
| `decision_snapshot` | For history and current rows, measurements at or before the anchor that are already in the buffer. An observation may have arrived after the measurement-time anchor. |
| `at_anchor` | For history and current rows, both measurement and receipt times must be at or before the anchor. The two clocks must use comparable epochs. |
| `all_observations` | Measurements on either side of each row. Required for ranges and available for offline windows. |

Future rows can use measurements after the anchor. The receipt cutoff
(`received_through_ns`) depends on the method:

| Method | Rows restricted by the cutoff | When omitted |
| --- | --- | --- |
| `build_window()`, C++ `build_window_with_route()` | All rows, including future rows | Only the profile's visibility rule applies |
| `build_recorded_window()`, C++ `build_recorded_window_with_route()` | History and current rows; future rows can use the full recording | Use the receipt of the odometry at the anchor. Under `sorted`, select the latest receipt for that measurement stamp. |

| `observations.timestamp_order` | Ingest behavior |
| --- | --- |
| `received_monotonic` | Accept strictly increasing measurement stamps per input, except traffic lights. An older or duplicate stamp makes `ingest()` return false. |
| `sorted` | Keep out-of-order measurements. For duplicate measurement stamps, use the last eligible receipt time. If receipt times match, the last ingested measurement wins. |

For example, with steering measurements at 9.9 s and 10.1 s, both window
presets select 9.9 s at a 10.0 s anchor. The training preset can still use the
10.1 s measurement in future rows. `sorted` also lets training retain late
observations measured at or before the anchor.

Traffic-light messages are kept in both orders, as `sorted` keeps them. Several
recognizers can publish the topic with interleaved stamps, and each message
may carry a different set of groups.

Use `sorted` if interleaved publishers on another input can deliver older
stamps that you need to retain. It can select different measurements from
`received_monotonic` even on the same grid.

## Resample each input

The builder selects from eligible observations for each row. Odometry,
steering, and acceleration can use the five measurement-time methods.
Indicators, tracked objects, traffic lights, and routes use `previous` or
`nearest`. The route also supports [`latest_received`](#select-the-active-route).

By default, `previous` takes the latest measurement at or before the row
within `max_age_ns`. Traffic lights also support
[`previous_per_group`](#select-traffic-lights-per-group). `nearest` takes
the closest measurement within `max_delta_ns` and chooses the earlier one in a tie.

The Scene-only builders and their `_with_outputs` counterparts both write
per-frame tracked-object annotations with source `ONLINE` by default. For a
simulator ground-truth object stream, pass Scene metadata with source `SIMULATOR`. Set
`include_annotations` to false to omit them. The paired builder returns
the same Scene and a separate `PerceptionOutputs`. A window exports the observation
selected at its current frame. A range collects distinct observations selected
across its grid, each at its measurement time on the Scene clock. A held
measurement appears once. Missing input produces no entry, while an observed
empty object list produces a timestamped entry with no detections.

When a source rounds timestamps, `previous` and `previous_per_group` can
accept a measurement slightly after the row. `range.yaml`, `window.yaml`, and
`online.yaml` allow up to 1 µs for tracked objects:

```yaml
annotations: {method: previous, max_age_ns: 1000000000, timestamp_tolerance_ns: 1000}
```

A batch stamped 500 ns after a row can then supply that row if the visibility
and receipt cutoffs admit it. In the online preset, this can affect history
rows, and the current row still excludes batches stamped after the anchor.
Omitting the tolerance defaults it to zero. The age limit still applies to the
distance between the selected stamp and the row.

The interpolation methods behave as follows for a target row at 10.0 s. The
measurements shown are eligible and within the configured time limits.

| Available measurements | `interpolate` | `interpolate_or_hold` | `interpolate_or_hold_previous` |
| --- | --- | --- | --- |
| Exactly 10.0 s | Use it | Use it | Use it |
| 9.9 s and 10.1 s | Interpolate | Interpolate | Interpolate |
| Only 9.9 s | Missing | Hold 9.9 s | Hold 9.9 s |
| Only 10.1 s | Missing | Hold 10.1 s | Missing |

Interpolation is linear for translation, twist, steering, and acceleration.
Orientation uses quaternion SLERP. If measurements bracket the row, both
must be within `max_delta_ns`, and the gap between them must be within
`max_interpolation_gap_ns` when configured. For example, 9.9 s and 10.1 s are
each 100 ms from the row, but a 150 ms gap limit leaves the row missing because
the measurements are 200 ms apart. The hold methods also leave the row missing
when a bracketing pair fails a limit. With one eligible measurement on the
permitted side, a hold applies `max_delta_ns` to that measurement.

Limits are inclusive nonnegative integers in nanoseconds. Omit a limit to
leave that distance or gap unconstrained. Explicit `null` is invalid.
Interpolated values use the row timestamp. Selected or held values keep their
measurement timestamp. Missing rows mask both the value and its timestamp.

All three presets hold tracked-object batches for up to 1 s with `previous`.
A recent batch with zero objects is still an observation. If there is no
eligible batch within 1 s, the row's tracked-object data is missing. Indicators
use `previous` with a 200 ms limit, and traffic lights use
`previous_per_group` with a 300 ms limit. Odometry and steering
use `interpolate_or_hold_previous` with a 200 ms limit, as does acceleration
in the offline presets.

### Select traffic lights per group

A traffic-light message is a partial update. Several recognizers can publish
the topic, and each message lists only its publisher's groups. `previous`
keeps one message, so a row loses the groups of every other publisher.

`previous_per_group` applies `previous` to each group. A row holds every group
observed at or before it within `max_age_ns`, and each group comes from the
latest message that lists it. Elements are copied unchanged, including unknown
colors, so a consumer decides how to treat them. Each element keeps its own
message's stamp in `element_timestamps_ns`, and a consumer with a shorter
expiry filters on it. The row's timestamp is the latest message's stamp. Messages
with the same stamp all count; a group listed in several of them comes from
the one that arrived last.

For a preset row at 10.0 s with a 300 ms limit:

| Message stamp | Groups | In the row |
| --- | --- | --- |
| 9.65 s | 1 | no, older than the limit |
| 9.85 s | 1, 2 | group 2 |
| 9.95 s | 1 | group 1 |

A row with messages in the limit but no groups is an observed empty set. A row
without such messages is missing.

### Select the active route

All three presets use `latest_received`. A route stays active from its receipt
time until the next route arrives, even when the next message reuses an older
header stamp. Live ingestion uses the supplied `received_ns`. If receipts tie,
the last ingested route wins.

For bags, selection uses the recorded receipt time minus `clock_offset_ns`.
Both `RouteData.timestamp_ns` and the C++ `active_route` header carry the
message's `header.stamp` minus the same offset. For example, with a 2 s
offset, a route stamped at 12 s and received at 13 s has a stamp of 10 s
and becomes eligible at 11 s on the Scene clock.

Each row selects the route active at its grid time, subject to the receipt
cutoff for that row. Under `decision_snapshot`, the current row uses the
effective cutoff as its selection time. For example, odometry stamped 10.00 s
arrives at 10.04 s and a route arrives at 10.03 s. With no explicit cutoff,
`build_window()` selects the route active at 10.00 s, while
`build_recorded_window()` selects the route active at the derived 10.04 s
receipt. Passing the actual decision time overrides this value for either
method. Future rows in a recorded window select routes by their own grid times.

Use the same time base for route receipts and odometry stamps. If a recording
uses system time for receipts and simulation time for message stamps, copy
the preset and replace just its `route` entry under `resampling`:

```yaml
route: {method: previous}
```

This selects by message stamps instead, so the route and odometry stamps must
share a time base. `previous` uses `observations.timestamp_order` for a
re-published message. `latest_received` does not apply that header-stamp rule.

`discard_before()` preserves the `latest_received` route active just before
the cutoff and routes received at or after it. For unbounded `previous`, it
keeps older routes that can still win at different receipt cutoffs. An
unbounded `previous` route can still arrive with a measurement stamp older
than the cutoff, subject to `observations.timestamp_order`.

## Example with odometry only

Save this complete file and pass its path to `SceneBuilder`. It produces two
history rows and one current row. Replace the odometry topic and frame names
with those used by your node or recording.

```yaml
mode: window
grid: {interval_ns: 100000000, history_steps: 2, future_steps: 0}
frames: {scene: map, body: base_link}
inputs:
  odometry: /localization/kinematic_state
observations: {visibility: decision_snapshot, timestamp_order: received_monotonic}
resampling:
  odometry: {method: interpolate_or_hold_previous, max_delta_ns: 200000000}
```
