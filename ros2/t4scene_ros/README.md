# Autoware ROS 2 messages

This optional Python package converts planar T4Scene snapshots for a trajectory
follower. It imports ROS message classes and works without a running node.
The standalone SDK has no dependency on this package.

In a sourced ROS 2 workspace with Autoware vehicle, planning and control messages,
install the matching T4Scene Python SDK, then run the following from the checkout.

```bash
colcon build --base-paths . --packages-up-to t4scene_ros
source install/local_setup.bash
python -m pytest ros2/t4scene_ros/test
```

- `feedback(ego, world_from_ego, timestamp_ns)` returns odometry in map axes with
  body-frame twist, measured tire steering and body-frame acceleration. All
  three measurements must be aligned to this timestamp. Pass the current map
  pose as `(x_m, y_m, yaw_rad)`. Height, roll, pitch and covariance are outside
  this planar projection and remain at ROS defaults.
- `trajectory(plan, world_from_ego, initial_motion=...)` requires one candidate
  with speed, acceleration and front wheel angle. The second argument is the
  map pose at the original planning time. The header retains that time. Each
  future point retains its time offset. Supply a tuple of speed, acceleration
  and tire angle to insert an extra point at time zero. Omit it to start at
  the first predicted point. Callers choose candidates and fill missing motion.
- `from_control(message)` reads the top-level `Control.stamp` as the single
  decision time. `to_control(output)` writes it to the top-level, lateral and
  longitudinal stamps. Separate axis stamps and `control_time` values do not
  round-trip. The ROS presence flags distinguish absent targets from explicit
  zeros within the precision of ROS float32.

Use NumPy snapshots for message conversion. Convert tensors explicitly at the
application boundary. See [the executable examples](test/test_messages.py).
