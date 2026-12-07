"""Generate native Python Scenes through the installed ROS2 C++ generator."""

from functools import lru_cache
import json
from types import MappingProxyType

from autoware_perception_msgs.msg import ObjectClassification, TrackedObjects

from t4scene import T4Scene
from t4scene.protobuf import t4_scene_pb2
from . import _native


def _scene(payload):
    return T4Scene.from_proto(t4_scene_pb2.T4Scene.FromString(payload), validate=False)


# Legacy Perception boxes omit mirrors. Width and front extension are in metres.
LEGACY_VEHICLE_BOX_EXPANSION = MappingProxyType(
    {
        ObjectClassification.CAR: (0.36, 0.0),
        ObjectClassification.TRUCK: (0.40, 0.38),
        ObjectClassification.BUS: (0.43, 0.36),
    }
)


def convert_tracked_objects(msg, *, scene_from_message=None, box_expansion=None):
    """Return geometry and labels for callers that only use object rows."""
    return convert_perception_output(
        msg, scene_from_message=scene_from_message, box_expansion=box_expansion
    ).objects


def convert_perception_output(msg, *, scene_from_message=None, box_expansion=None):
    """Convert one tracked-object batch, applying TF before projecting geometry into XY."""
    import numpy as np
    from rclpy.serialization import serialize_message
    from t4scene.data.perception import PerceptionOutput
    from t4scene.protobuf import perception_output_pb2

    if not isinstance(msg, TrackedObjects):
        raise TypeError("expected TrackedObjects")
    if scene_from_message is not None:
        matrix = np.asarray(scene_from_message)
        if matrix.shape != (4, 4):
            raise ValueError("scene_from_message must have shape (4, 4)")
        scene_from_message = matrix.ravel().tolist()
    payload = _native.convert_perception_output(
        serialize_message(msg), dict(box_expansion or {}), scene_from_message
    )
    return PerceptionOutput.from_proto(perception_output_pb2.PerceptionOutput.FromString(payload))


class SceneBuilder:
    def __init__(self, config, *, box_expansion=None):
        expansion = dict(box_expansion or {})
        if isinstance(config, dict):
            self._builder = _native.Builder.from_yaml(
                json.dumps(config, allow_nan=False), expansion
            )
        else:
            self._builder = _native.Builder(config, expansion)

    @classmethod
    def open_bag(cls, bag, config, *, box_expansion=None):
        builder = cls.__new__(cls)
        builder._builder = _native.Builder.open_bag(bag, config, dict(box_expansion or {}))
        return builder

    def ingest(self, msg, received_ns):
        component, payload = _serialize(msg)
        return getattr(self._builder, "ingest_" + component)(payload, received_ns)

    def convert(self, msg):
        """Return a single observation at the message timestamp."""
        component, payload = _serialize(msg)
        return _scene(getattr(self._builder, "convert_" + component)(payload))

    def build_window(self, anchor_ns, scene_id, *, received_through_ns=None):
        return _scene(self._builder.window(anchor_ns, scene_id, received_through_ns))

    def build_recorded_window(self, anchor_ns, scene_id, *, received_through_ns=None):
        """Limit input receipts without limiting future rows.

        By default the cutoff is the recorded receipt of the odometry anchor.
        """
        return _scene(self._builder.recorded_window(anchor_ns, scene_id, received_through_ns))

    def build_latest_window(self, scene_id):
        return _scene(self._builder.latest_window(scene_id))

    def build_range(self, scene_id, *, start_ns=None, end_ns=None):
        """Build the half-open interval, defaulting to the recording's extent."""
        return _scene(self._builder.range(scene_id, start_ns, end_ns))

    def discard_before(self, measurement_ns):
        self._builder.discard_before(measurement_ns)

    def window_anchors(self, interval_ns=None):
        return self._builder.window_anchors(interval_ns)

    def observation_timestamps_ns(self, component):
        """Return sorted, unique pre-resampling timestamps as an int64 NumPy array."""
        return self._builder.observation_timestamps_ns(component)

    def odometry_positions(self):
        """Return float64 XYZ positions of shape (N, 3) in odometry timestamp order."""
        return self._builder.odometry_positions()

    def topic(self, component):
        return self._builder.topic(component)

    def reset(self):
        self._builder.reset()


def _serialize(msg):
    from rclpy.serialization import serialize_message

    try:
        component = _message_types()[type(msg)]
    except KeyError:
        raise TypeError(f"unsupported ROS message: {type(msg)}") from None
    return component, serialize_message(msg)


@lru_cache(maxsize=1)
def _message_types():
    from nav_msgs.msg import Odometry
    from autoware_vehicle_msgs.msg import SteeringReport
    from autoware_vehicle_msgs.msg import TurnIndicatorsReport
    from autoware_perception_msgs.msg import TrackedObjects
    from autoware_perception_msgs.msg import TrafficLightGroupArray
    from autoware_planning_msgs.msg import LaneletRoute
    from geometry_msgs.msg import AccelWithCovarianceStamped

    return {
        Odometry: "odometry",
        SteeringReport: "steering",
        TurnIndicatorsReport: "indicator",
        TrackedObjects: "annotations",
        TrafficLightGroupArray: "traffic_lights",
        LaneletRoute: "route",
        AccelWithCovarianceStamped: "acceleration",
    }
