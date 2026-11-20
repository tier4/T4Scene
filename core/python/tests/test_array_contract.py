"""All numerical data columns share one public, backend-independent alias."""

import inspect
from dataclasses import fields

import pytest

from t4scene.data.array_ops import Array
from t4scene.data.camera import Camera
from t4scene.data.ego import EgoSequence, EgoStatus
from t4scene.data.frame import T4Frame
from t4scene.data.lidar import Lidar
from t4scene.data.map import MapData
from t4scene.data.objects import (
    AnnotationSequence,
    BoxAnnotations,
    CylinderAnnotations,
    ObjectAttributes,
    PolygonAnnotations,
)
from t4scene.data.route import RouteSequence
from t4scene.data.scene import T4Scene
from t4scene.data.traffic_light import TrafficLights, TrafficLightSequence


def test_array_is_the_same_alias_at_both_public_entry_points():
    import t4scene
    import t4scene.data

    assert t4scene.Array is Array
    assert t4scene.data.Array is Array
    assert "Array" in t4scene.__all__
    assert "Array" in t4scene.data.__all__


@pytest.mark.parametrize(
    "record,names",
    [
        (
            T4Scene,
            (
                "timestamps_ns",
                "frame_indices",
                "global_origin",
                "global_origin_3d",
                "goal_poses",
                "goal_poses_3d",
            ),
        ),
        (T4Frame, ("global_origin", "global_origin_3d", "goal_pose", "goal_pose_3d")),
        (
            EgoStatus,
            ("ego_pose_3d", "ego_velocity_3d", "ego_acceleration_3d", "angular_velocity_3d"),
        ),
        (
            EgoSequence,
            (
                "poses_3d",
                "velocities_3d",
                "accelerations_3d",
                "angular_velocities_3d",
                "tire_steering_angles",
                "steering_wheel_angles",
                "turn_indicators",
                "odometry_timestamps_ns",
                "acceleration_timestamps_ns",
                "tire_steering_timestamps_ns",
                "steering_wheel_timestamps_ns",
                "turn_indicator_timestamps_ns",
                "available",
            ),
        ),
        (
            ObjectAttributes,
            ("positions", "headings", "velocities", "accelerations", "labels", "orientations"),
        ),
        (BoxAnnotations, ("dimensions",)),
        (CylinderAnnotations, ("dimensions",)),
        (PolygonAnnotations, ("vertices", "offsets", "footprint_available", "heights")),
        (
            AnnotationSequence,
            ("available", "box_offsets", "cylinder_offsets", "polygon_offsets", "timestamps_ns"),
        ),
        (
            TrafficLights,
            (
                "group_ids",
                "element_offsets",
                "element_colors",
                "element_shapes",
                "element_statuses",
                "element_confidences",
                "element_timestamps_ns",
            ),
        ),
        (TrafficLightSequence, ("group_offsets", "available", "timestamps_ns")),
        (RouteSequence, ("indices",)),
        (Lidar, ("lidar_pc",)),
        (MapData, ("global_origin", "global_origin_3d")),
        (
            Camera,
            (
                "image",
                "camera2ego_rotation",
                "camera2ego_translation",
                "intrinsics",
                "distortion",
            ),
        ),
    ],
    ids=lambda value: value.__name__ if isinstance(value, type) else None,
)
def test_public_numeric_columns_use_the_shared_array_alias(record, names):
    # Evaluate only each declaration; recursively resolving Tensor's optional
    # forward reference is unnecessary for this public field contract.
    annotations = {field.name: field.type for field in fields(record)}
    for name in names:
        annotation = annotations[name]
        if isinstance(annotation, str):
            annotation = eval(annotation, vars(inspect.getmodule(record)))
        assert annotation in (Array, Array | None), f"{record.__name__}.{name}"
