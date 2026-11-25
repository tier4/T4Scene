# Configure ROS2 Scene generation

Pass one YAML file to `SceneBuilder` or `open_bag()` in [C++](../cpp/README.md)
or [Python](../python/README.md). A file specifies the output time grid, ROS
inputs, coordinate frames, and rules for selecting observations. To adapt a
preset, copy its file and edit the fields you need. The builder loads the file
as a complete configuration and rejects unknown or duplicate keys.

## Choose a preset

All three presets use a 100 ms grid, `map` as the Scene frame, and `base_link`
as the body frame.

| Preset | Output | Observation order | Visibility |
| --- | --- | --- | --- |
| [online.yaml](online.yaml) | 36 history rows and the current row | `received_monotonic` | `decision_snapshot` |
| [window.yaml](window.yaml) | 36 history rows, the current row, and 80 future rows | `sorted` | `decision_snapshot` |
| [range.yaml](range.yaml) | A whole recording or a bounded interval | `sorted` | `all_observations` |

## Validate generated Scenes

`validate_scene` defaults to `true`. It checks the assembled Scene before
`build_latest_window()`, `build_window()`, or `build_range()` returns it.
The online preset sets it to `false`. All presets check incoming messages and
polygon footprints during import.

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

Set `mode: range`, `grid.first_row: first_reference_in_range`,
`grid.reference_input: odometry`, and `observations.visibility: all_observations`.
Pass optional `start_ns` and `end_ns` to `build_range()` in the measurement
clock. The start is inclusive, the end is exclusive, and the interval must
contain an odometry measurement. If both bounds are supplied, `start_ns` must
be less than `end_ns`.

The grid starts at the first odometry measurement in the interval and has
`current_index = 0`. It stops before the end bound when one is given. Otherwise
it stops at or before the last odometry measurement on that grid. Measurements
outside the interval can still support resampling near its edges.

## ROS2 inputs

Each enabled input needs a distinct topic under `inputs` and a matching entry
under `resampling`. Odometry is required and supplies the reference clock.
Each resampling entry has a `method` and the limits that apply to that method.
Input-specific settings belong under its `options` mapping.
To disable an optional input, remove both entries. The offline presets bind
acceleration in addition to the six inputs in the online preset.

| Input key | ROS message | Scene data |
| --- | --- | --- |
| `odometry` | `nav_msgs/msg/Odometry` | 3D pose and linear and angular velocities |
| `steering` | `autoware_vehicle_msgs/msg/SteeringReport` | Road-wheel angle from `steering_tire_angle` in radians |
| `indicator` | `autoware_vehicle_msgs/msg/TurnIndicatorsReport` | Turn-indicator state |
| `annotations` | `autoware_perception_msgs/msg/TrackedObjects` | Timestamped box, cylinder, and polygon batches |
| `traffic_lights` | `autoware_perception_msgs/msg/TrafficLightGroupArray` | Signal group IDs and element observations |
| `route` | `autoware_planning_msgs/msg/LaneletRoute` | Lane alternatives and preferred lanes in `routes`, and goal-to-Scene transforms in `goal_poses_3d` |
| `acceleration` | `geometry_msgs/msg/AccelWithCovarianceStamped` | Linear acceleration, rotated into Scene axes |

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

The measurement timestamp comes from the ROS message, for example
`header.stamp` in odometry or `stamp` in steering. The receipt timestamp comes
from the caller or bag recorder. Scene rows and API timestamps use integer
nanoseconds.

| `observations.visibility` | Eligible measurements |
| --- | --- |
| `decision_snapshot` | For history and current rows, measurements at or before the anchor that are already in the buffer. An observation may have arrived after the measurement-time anchor. |
| `at_anchor` | For history and current rows, both measurement and receipt times must be at or before the anchor. The two clocks must use comparable epochs. |
| `all_observations` | Measurements on either side of each row. Required for ranges and available for offline windows. |

Window future rows can use loaded measurements after the anchor. An explicit
`received_through_ns` caps receipt time for **every** window row, including
future rows. To replay a live decision, use the same ordering and receipt
cutoff as the original input stream.

| `observations.timestamp_order` | Ingest behavior |
| --- | --- |
| `received_monotonic` | Accept strictly increasing measurement stamps per input. An older or duplicate stamp makes `ingest()` return false. |
| `sorted` | Keep out-of-order measurements. For duplicate measurement stamps, use the last eligible receipt time. If receipt times match, the last ingested measurement wins. |

Routes using [`latest_received`](#select-the-active-route) are ordered by
receipt time regardless of `observations.timestamp_order`.

For example, with steering measurements at 9.9 s and 10.1 s, both window
presets select 9.9 s at a 10.0 s anchor. The training preset can still use the
10.1 s measurement in future rows. `sorted` also lets training retain late
observations measured at or before the anchor.

On topics with interleaved publishers, the online preset can drop a message
whose stamp is older than a message already accepted for that input. This
includes traffic-light observations. The offline presets use sorted
measurements and may select different observations for the same grid rows.

## Resample each input

The builder selects from eligible observations for each row. Odometry,
steering, and acceleration can use the five measurement-time methods.
Indicators, tracked objects, traffic lights, and routes use `previous` or
`nearest`. The route also supports [`latest_received`](#select-the-active-route).

`previous` takes the latest measurement at or before the row within
`max_age_ns`. `nearest` takes the closest measurement within `max_delta_ns`
and chooses the earlier one in a tie.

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

Limits are inclusive nonnegative integers in nanoseconds. Omit a limit for
unbounded selection. Explicit `null` is invalid. An interpolated value uses
the row timestamp. A selected or held value preserves its measurement
timestamp. Values and their component timestamps are masked for missing rows.

All three presets use `latest_received` for routes and `previous` with a 1 s
`max_age_ns` for tracked objects and 200 ms for turn indicators and traffic
lights. They use `interpolate_or_hold_previous` with a 200 ms `max_delta_ns`
for odometry and steering, and for acceleration in the offline presets.

### Select the active route

With `latest_received`, each route stays active from its receipt time until the
next route arrives. Live ingest uses the supplied `received_ns`, and `open_bag()`
uses the recorder timestamp. Ties go to the last ingested route. The Scene
preserves the original `header.stamp` in `RouteData.timestamp_ns`.

Each row selects the active route at its grid time, subject to any explicit
receipt cutoff. With `decision_snapshot`, the current row uses an explicit
`received_through_ns` in place of its grid time, so a route received after the
odometry anchor can still be active in that decision.

Receipt times must use the same time base as the odometry stamps that define
the grid. If the receipt and measurement clocks use different epochs, copy the
preset and set `route: {method: previous}` under `resampling` to select routes
by their message stamps instead. The route and odometry message stamps must
then use the same time base.

For `latest_received`, `discard_before()` retains the route active just before
the cutoff and all subsequent arrivals. With unbounded `previous`, it retains
earlier route updates that can still be selected at different receipt cutoffs.
An unbounded `previous` route can arrive after pruning with a measurement stamp
before the cutoff. The configured timestamp ordering and receipt cutoffs still
apply.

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
