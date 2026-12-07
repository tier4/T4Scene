"""Data selected for one reference timestamp."""

from __future__ import annotations

from dataclasses import dataclass

from ._attributes import validate_attributes
from .array_ops import Array, validate_snapshot, validate_transform
from .camera import Cameras
from .ego import EgoStatus
from .lidar import Lidar
from .map import MapData, MapReference
from .model_data import ModelData, validate_model_data
from .objects import Objects
from .perception import PerceptionOutput
from .plan import PlanningOutput
from .route import RouteData
from .timestamps import as_int64
from .traffic_light import TrafficLights


@dataclass(slots=True)
class T4Frame:
    """Data selected for one reference timestamp; components may have their own times."""

    frame_index: int  # Source position when known; otherwise local Scene position.
    timestamp_ns: int  # This row's Scene grid time, integer nanoseconds on the recording clock.
    ego_status: EgoStatus | None = None  # Ego pose/motion in this Frame coordinate system.
    annotations: Objects | None = None  # Object rows in this Frame coordinate system.
    map: MapData | MapReference | None = None  # Shared map with its own coordinate registration.
    route: RouteData | None = None  # Ordered lanelet IDs in this Frame's map.
    traffic_lights: TrafficLights | None = (
        None  # Original signal groups and their observed elements at this time.
    )
    cameras: Cameras | None = None  # Named camera payloads with individual calibration/timestamps.
    lidar: Lidar | None = None  # Point-cloud payload with its own calibration/timestamp.
    model_data: ModelData | None = (
        None  # Optional source-specific prepared tensors; model adapters opt in.
    )
    global_origin_3d: Array | None = None  # [4,4]: Frame coordinates -> world
    goal_pose_3d: Array | None = None  # [4,4]: goal coordinates -> Frame
    start_pose_3d: Array | None = None  # [4,4]: the route's start coordinates -> Frame

    perception_output: PerceptionOutput | None = None

    planning_output: PlanningOutput | None = None
    output_attributes: dict[str, str] | None = (
        None  # None when the frame carries no snapshot attributes.
    )

    @validate_snapshot
    def validate(self) -> None:
        if self.output_attributes is not None:
            validate_attributes(self.output_attributes)
        if self.model_data is not None:
            validate_model_data(self.model_data)
        if self.planning_output is not None:
            self.planning_output.validate(as_int64(self.timestamp_ns, "timestamp_ns"))
        as_int64(self.frame_index, "frame_index")
        as_int64(self.timestamp_ns, "timestamp_ns")
        validate_transform(self.global_origin_3d, "global_origin_3d")
        validate_transform(self.goal_pose_3d, "goal_pose_3d")
        validate_transform(self.start_pose_3d, "start_pose_3d")
        for value in (
            self.ego_status,
            self.annotations,
            self.perception_output,
            self.map,
            self.route,
            self.traffic_lights,
            self.cameras,
            self.lidar,
        ):
            if value is not None:
                value.validate()
