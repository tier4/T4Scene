"""Data selected for one reference timestamp."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .array_ops import Array, validate_origin, validate_shape, validate_snapshot, validate_transform
from .camera import Cameras
from .ego import EgoStatus
from .lidar import Lidar
from .map import MapData, MapReference
from .model_data import ModelData, validate_model_data
from .objects import Annotations
from .route import RouteData
from .traffic_light import TrafficLights


@dataclass(slots=True)
class T4Frame:
    """Data selected for one reference timestamp; components may have their own times."""

    frame_index: int  # Source position when known; otherwise local Scene position.
    timestamp_ns: int  # This row's Scene grid time, integer nanoseconds on the recording clock.
    ego_status: EgoStatus | None = None  # Ego pose/motion in this Frame coordinate system.
    annotations: Annotations | None = None  # Object rows in this Frame coordinate system.
    map: MapData | MapReference | None = None  # Shared map with its own coordinate registration.
    route: RouteData | None = None  # Ordered lanelet IDs in this Frame's map.
    traffic_lights: TrafficLights | None = (
        None  # Original signal groups and their observed elements at this time.
    )
    cameras: Cameras | None = None  # Named camera payloads with individual calibration/timestamps.
    lidar: Lidar | None = None  # Point-cloud payload with its own calibration/timestamp.
    global_origin: Array | None = None  # [4] world x/y/cos(yaw)/sin(yaw); None means unregistered.
    goal_pose: Array | None = None  # [4]: local x/y/cos(yaw)/sin(yaw)
    model_data: ModelData | None = (
        None  # Optional source-specific prepared tensors; model adapters opt in.
    )
    global_origin_3d: Array | None = None  # [4,4]: Frame coordinates -> world
    goal_pose_3d: Array | None = None  # [4,4]: goal coordinates -> Frame

    @validate_snapshot
    def validate(self) -> None:
        if self.model_data is not None:
            validate_model_data(self.model_data)
        for name in ("frame_index", "timestamp_ns"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
        validate_origin(self.global_origin)
        validate_transform(self.global_origin_3d, "global_origin_3d")
        validate_shape(self.goal_pose, (4,), "goal_pose")
        validate_transform(self.goal_pose_3d, "goal_pose_3d")
        for value in (
            self.ego_status,
            self.annotations,
            self.map,
            self.route,
            self.traffic_lights,
            self.cameras,
            self.lidar,
        ):
            if value is not None:
                value.validate()
