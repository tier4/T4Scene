"""Model-independent scene data. Arrays are shared and read-only by convention.

None means an absent field; masks mark unavailable array entries, not zero values.
Sequence availability marks whole observations, not completeness of their fields.
Temporary fill values must not be written back as valid public observations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from operator import index as integer_index
from typing import TYPE_CHECKING, Sequence

import numpy as np

from ._attributes import validate_attributes
from .array_ops import (
    Array,
    array_mask,
    optional_row,
    slice_rows,
    stack_optional,
    to_numpy,
    validate_shape,
    validate_snapshot,
    validate_transform,
    validate_transforms,
)
from .camera import Cameras
from .ego import EgoSequence, planar_pose
from .frame import T4Frame
from .lidar import Lidar
from .map import MapData, MapReference
from .model_data import ModelData, validate_model_data
from .objects import ObjectSequence, LabelTaxonomy
from .route import RouteData, RouteSequence
from .tag_set import Tag, TagTaxonomy, legacy_tags, validate_tags
from .output import SceneOutput, SceneOutputs
from .timestamps import as_int64, scene_interval_ns, validate_current_index
from .traffic_light import TrafficLightSequence

if TYPE_CHECKING:
    from t4scene.protobuf import MapResourceStore, t4_scene_pb2


@dataclass(slots=True)
class SceneMetadata:
    """Sample identity and descriptive tags, independent of storage format."""

    scene_id: str  # Sample identity within the source.
    recording_id: str | None = None  # Recording boundary identity; never joins separate recordings.
    tags: list[Tag] = field(default_factory=list)
    # The vehicle that recorded the Scene, as its source names it.
    vehicle_id: str | None = field(default=None, kw_only=True)

    label_taxonomy: LabelTaxonomy | None = None
    tag_taxonomy: TagTaxonomy | None = None
    object_annotation_source: str | None = field(default=None, kw_only=True)
    attributes: dict[str, str] = field(default_factory=dict, kw_only=True)

    def validate(self):
        if self.label_taxonomy is not None:
            self.label_taxonomy.validate()
        if self.tag_taxonomy is not None:
            self.tag_taxonomy.validate()
        if self.object_annotation_source not in (None, "human", "online", "auto_label"):
            raise ValueError("object_annotation_source must be human, online, or auto_label")
        validate_attributes(self.attributes)
        validate_tags(self.tags)

    def __post_init__(self):
        if isinstance(self.tags, (list, tuple)) and all(isinstance(tag, Tag) for tag in self.tags):
            self.tags = list(self.tags)
        else:
            self.tags = legacy_tags(self.tags)
        self.validate()
        if self.vehicle_id is not None and (
            not isinstance(self.vehicle_id, str) or not self.vehicle_id
        ):
            raise ValueError("scene vehicle_id must be a nonempty string")


@dataclass(slots=True)
class T4Scene:
    """A fixed time grid in shared coordinates, with a current anchor.

    The Source chooses the anchor time and positive integer-nanosecond step.
    Frames are views of this grid. Selecting a row does not interpolate or retime
    the component observations associated with it.
    """

    scene_metadata: SceneMetadata  # Sample identity and sample-level tags.
    timestamps_ns: (
        Array  # [T] equally spaced, increasing integer nanoseconds on the recording clock.
    )
    current_index: int  # Index in [0,T); range reads use the first row.
    frame_indices: Array | None = None  # [T] original source row indices; None when unavailable.
    ego: EgoSequence | None = None  # Ego rows may have independent reference times.
    object_annotations: ObjectSequence | None = (
        None  # Packed object columns and per-time row boundaries.
    )
    map: MapData | MapReference | None = None  # Shared static map for the entire interval.
    routes: RouteSequence | None = None  # Shared observations; routes[i] selects one Scene frame.
    traffic_lights: TrafficLightSequence | None = (
        None  # Packed signal groups/elements and lane states over timestamps_ns.
    )
    cameras: Sequence[Cameras | None] | None = (
        None  # [T] named camera payloads; each has its own reference time.
    )
    lidar: Sequence[Lidar | None] | None = None  # [T] point clouds with their own reference times.
    global_origin_3d: Array | None = None  # [4,4] Scene-to-world rigid transform, translation in m.
    goal_poses_3d: Array | None = None  # [T,4,4]: goal-to-Scene transforms.
    model_data: ModelData | None = (
        None  # Optional current-window source payload; not generic evaluator input.
    )
    start_poses_3d: Array | None = (
        None  # [T,4,4]: start-to-Scene transforms of the route each row follows.
    )

    outputs: SceneOutputs | None = None

    def __post_init__(self) -> None:
        validate_current_index(self.current_index, len(self.timestamps_ns))

    @property
    def global_origin(self) -> Array | None:
        """Derive the planar world origin as (x, y, yaw in radians)."""
        return planar_pose(self.global_origin_3d)

    def to_proto(
        self, *, map_resources: MapResourceStore | None = None, validate: bool = True
    ) -> t4_scene_pb2.T4Scene:
        """Create a Protobuf snapshot using the public codec.

        Tensor-backed values are copied to a CPU, non-gradient representation;
        the original arrays, tensors and computation graph remain unchanged.
        This is a serialization boundary, not a zero-copy view.
        """
        from t4scene.protobuf import to_proto

        return to_proto(self, map_resources=map_resources, validate=validate)

    @classmethod
    def from_proto(
        cls,
        message: t4_scene_pb2.T4Scene,
        *,
        map_resources: MapResourceStore | None = None,
        validate: bool = True,
        rows: tuple[int, int] | None = None,
        current_index: int | None = None,
        slice_model_data: Callable[[ModelData, int, int], ModelData | None] | None = None,
    ) -> T4Scene:
        """Decode a Protobuf message into a NumPy-backed T4Scene.

        ``rows=(start, stop)`` decodes only that window, with ``current_index``
        (an index into the stored rows) as its current row when given. The result
        equals decoding everything and calling ``slice_time(start, stop)``, without
        decoding or validating the other rows. Nonempty model_data needs the
        ``slice_model_data(payload, start, stop)`` callback of ``slice_time``.

        The codec decodes and validates data, resolving map references when a store
        is supplied and retaining an explicit MapReference otherwise. The result
        does not depend on the message's lifetime.
        Optional fields, masks and read-only array buffers retain their existing
        codec semantics. Use ``to_numpy(scene)`` for writable array copies.
        """
        from t4scene.protobuf import from_proto

        return from_proto(
            message,
            map_resources=map_resources,
            validate=validate,
            rows=rows,
            current_index=current_index,
            slice_model_data=slice_model_data,
        )

    def reanchor(
        self,
        origin=None,
        *,
        reanchor_model_data: Callable[[ModelData, Array], ModelData | None] | None = None,
    ) -> T4Scene:
        """Express the Scene in axes at (x, y, yaw) in the old Scene, defaulting to current ego.

        A nonempty model_data needs a callback receiving the payload and old-to-new
        4x4 matrix computed in at least double precision. Return the replacement payload
        or None. Treat shared inputs as read-only.
        """
        from ._coordinates import reanchor

        return reanchor(self, origin, reanchor_model_data)

    def slice_time(
        self,
        start: int,
        stop: int,
        *,
        slice_model_data: Callable[[ModelData, int, int], ModelData | None] | None = None,
    ) -> T4Scene:
        """Return [start, stop), retaining current and sharing time-column storage.

        Bounds must be nonnegative integers and include the current row. Packed
        offsets are rebased; no observations are resampled or validated here.
        NumPy column views protect data and masks against writes through the slice.
        Torch views and shared sensor, route and map records are read-only by convention. Nonempty model_data requires a
        caller-provided slice_model_data(payload, start, stop) callback, even
        for a full-range slice. Its result replaces the payload; None discards
        it. The callback must not mutate the original payload or shared arrays.
        Empty/absent payloads pass through without invoking the callback.
        Full contract validation remains explicit.
        """
        if isinstance(start, (bool, np.bool_)) or isinstance(stop, (bool, np.bool_)):
            raise TypeError("time slice bounds must be integers")
        start, stop = integer_index(start), integer_index(stop)
        if not 0 <= start < stop <= len(self.timestamps_ns) or (
            not start <= self.current_index < stop
        ):
            raise ValueError("time slice must be in bounds and contain current")
        model_data = self.model_data
        if model_data:
            if slice_model_data is None:
                raise ValueError("nonempty model_data requires a slice_model_data callback")
            model_data = slice_model_data(model_data, start, stop)
        selection = slice(start, stop)

        def cut(value):
            return None if value is None else slice_rows(value, selection)

        ego = self.ego
        if ego is not None:
            ego = replace(
                ego,
                **{
                    field.name: cut(getattr(ego, field.name))
                    for field in fields(ego)
                    if field.name != "shape"
                },
            )
        annotations = self.object_annotations
        if annotations is not None:
            groups, offsets = {}, {}
            for name, group in annotations.values.iter_groups():
                offset_name = {
                    "boxes": "box_offsets",
                    "cylinders": "cylinder_offsets",
                    "polygons": "polygon_offsets",
                }[name]
                bounds = getattr(annotations, offset_name)
                lo, hi = int(bounds[start]), int(bounds[stop])
                groups[name] = group.take(slice(lo, hi))
                offsets[offset_name] = bounds[start : stop + 1] - lo
            annotations = replace(
                annotations,
                values=replace(annotations.values, **groups),
                available=cut(annotations.available),
                timestamps_ns=cut(annotations.timestamps_ns),
                **offsets,
            )
        signals = self.traffic_lights
        if signals is not None:
            g0, g1 = map(int, (signals.group_offsets[start], signals.group_offsets[stop]))
            values = signals.values
            if values.group_ids is not None:
                if values.element_offsets is None:
                    raise ValueError("signal groups require element offsets")
                e0, e1 = map(int, (values.element_offsets[g0], values.element_offsets[g1]))
                elements = {
                    field.name: None
                    if getattr(values, field.name) is None
                    else slice_rows(getattr(values, field.name), slice(e0, e1))
                    for field in fields(values)
                    if field.name not in {"group_ids", "element_offsets", "timestamp_ns"}
                }
                values = replace(
                    values,
                    group_ids=slice_rows(values.group_ids, slice(g0, g1)),
                    element_offsets=values.element_offsets[g0 : g1 + 1] - e0,
                    **elements,
                )
            signals = replace(
                signals,
                values=values,
                group_offsets=signals.group_offsets[start : stop + 1] - g0,
                available=cut(signals.available),
                timestamps_ns=cut(signals.timestamps_ns),
            )
        routes = None if self.routes is None else self.routes.slice_time(start, stop)
        if routes is not None and not routes.rows:
            routes = None
        return replace(
            self,
            outputs=None
            if self.outputs is None
            else SceneOutputs(
                [
                    row
                    for row in self.outputs.outputs
                    if int(self.timestamps_ns[start])
                    <= row.timestamp_ns
                    <= int(self.timestamps_ns[stop - 1])
                ]
            ),
            timestamps_ns=cut(self.timestamps_ns),
            current_index=integer_index(self.current_index) - start,
            model_data=model_data,
            frame_indices=cut(self.frame_indices),
            ego=ego,
            object_annotations=annotations,
            traffic_lights=signals,
            routes=routes,
            cameras=cut(self.cameras),
            lidar=cut(self.lidar),
            goal_poses_3d=cut(self.goal_poses_3d),
            start_poses_3d=cut(self.start_poses_3d),
        )

    def frame_at(self, index: int) -> T4Frame:
        index = integer_index(index)
        if not 0 <= index < len(self.timestamps_ns):
            raise IndexError(index)
        output = self.outputs.find(self, index) if self.outputs is not None else None
        return T4Frame(
            frame_index=int(self.frame_indices[index]) if self.frame_indices is not None else index,
            timestamp_ns=int(self.timestamps_ns[index]),
            ego_status=None if self.ego is None else self.ego.at(index),
            annotations=None
            if self.object_annotations is None
            else self.object_annotations.at(index),
            map=self.map,
            route=None if self.routes is None else self.routes[index],
            traffic_lights=None if self.traffic_lights is None else self.traffic_lights.at(index),
            cameras=None if self.cameras is None else self.cameras[index],
            perception_output=output.perception_output if output is not None else None,
            planning_output=output.planning_output if output is not None else None,
            output_attributes=output.attributes.copy() if output is not None else None,
            lidar=None if self.lidar is None else self.lidar[index],
            global_origin_3d=self.global_origin_3d,
            goal_pose_3d=optional_row(self.goal_poses_3d, index),
            start_pose_3d=optional_row(self.start_poses_3d, index),
            model_data=self.model_data if index == self.current_index else None,
        )

    @property
    def goal_pose_3d(self) -> Array | None:
        return optional_row(self.goal_poses_3d, self.current_index)

    @property
    def start_pose_3d(self) -> Array | None:
        return optional_row(self.start_poses_3d, self.current_index)

    @property
    def route(self) -> RouteData | None:
        return None if self.routes is None else self.routes[self.current_index]

    @property
    def current_output(self) -> SceneOutput | None:
        return self.outputs.find(self) if self.outputs is not None else None

    @property
    def current_frame(self) -> T4Frame:
        return self.frame_at(self.current_index)

    @property
    def frames(self) -> list[T4Frame]:
        """Return the history and current frames in time order."""
        return [self.frame_at(i) for i in range(integer_index(self.current_index) + 1)]

    @property
    def future_frames(self) -> list[T4Frame]:
        return [
            self.frame_at(i)
            for i in range(integer_index(self.current_index) + 1, len(self.timestamps_ns))
        ]

    @classmethod
    def from_frames(
        cls,
        scene_metadata: SceneMetadata,
        frames: Sequence[T4Frame],
        future_frames: Sequence[T4Frame] | None = None,
        model_data: ModelData | None = None,
    ) -> T4Scene:
        """Pack a window sharing coordinates and one map instance.

        This convenience copies dynamic arrays. Sources should construct columns
        directly and compose maps explicitly. Only the current payload is retained.
        timestamp_ns is an integer nanosecond time on the recording clock.
        frame_index is an integer source frame number. Both must fit in int64.
        Timestamps must form a fixed grid across history, current and future
        frames. The final entry in frames selects the current row.
        """
        if not frames:
            raise ValueError("frames must include current")
        current = frames[-1]
        current_index = len(frames) - 1
        frames = [*frames, *(future_frames or ())]
        timestamps_ns = np.array(
            [as_int64(frame.timestamp_ns, "timestamp_ns") for frame in frames], dtype=np.int64
        )
        scene_interval_ns(timestamps_ns)
        reference = current.global_origin_3d
        reference_values = to_numpy(reference, detach=True, copy_arrays=False)
        for frame in frames:
            if frame.map is not current.map:
                raise ValueError("from_frames requires the same map instance on every frame")
            origin = frame.global_origin_3d
            values = (
                reference_values
                if origin is reference
                else to_numpy(origin, detach=True, copy_arrays=False)
            )
            if (values is None) != (reference_values is None) or (
                values is not None and not np.allclose(values, reference_values, rtol=0, atol=1e-8)
            ):
                raise ValueError("from_frames requires shared coordinates; transform frames first")

        def sequence(name):
            values = [getattr(frame, name) for frame in frames]
            return values if any(value is not None for value in values) else None

        outputs = [
            SceneOutput(
                scene_metadata.scene_id,
                int(stamp),
                frame.perception_output,
                frame.planning_output,
                attributes=dict(frame.output_attributes or {}),
            )
            for stamp, frame in zip(timestamps_ns, frames, strict=True)
            if frame.output_attributes is not None
            or frame.perception_output is not None
            or frame.planning_output is not None
        ]
        statuses = [frame.ego_status for frame in frames]
        annotations = [frame.annotations for frame in frames]
        return cls(
            scene_metadata,
            timestamps_ns,
            current_index,
            frame_indices=np.array(
                [as_int64(frame.frame_index, "frame_index") for frame in frames], dtype=np.int64
            ),
            ego=EgoSequence.from_statuses(statuses)
            if any(s is not None for s in statuses)
            else None,
            object_annotations=ObjectSequence.from_frames(annotations)
            if any(a is not None for a in annotations)
            else None,
            map=current.map,
            routes=RouteSequence.from_samples((frame.route for frame in frames)),
            traffic_lights=TrafficLightSequence.from_frames(sequence("traffic_lights"))
            if sequence("traffic_lights") is not None
            else None,
            cameras=sequence("cameras"),
            lidar=sequence("lidar"),
            outputs=SceneOutputs(outputs) if outputs else None,
            global_origin_3d=current.global_origin_3d,
            goal_poses_3d=stack_optional([frame.goal_pose_3d for frame in frames], (4, 4)),
            start_poses_3d=stack_optional([frame.start_pose_3d for frame in frames], (4, 4)),
            model_data=model_data if model_data is not None else current.model_data,
        )

    @validate_snapshot
    def validate(self) -> None:
        if self.model_data is not None:
            validate_model_data(self.model_data)
        validate_current_index(self.current_index, len(self.timestamps_ns))
        self.scene_metadata.validate()
        count = len(self.timestamps_ns)
        scene_interval_ns(self.timestamps_ns)
        validate_shape(self.frame_indices, (count,), "frame_indices")
        if self.frame_indices is not None:
            indices = np.asarray(self.frame_indices)
            if indices.dtype.kind not in "iu" or array_mask(self.frame_indices).any():
                raise ValueError("frame_indices must contain known integers")
            if int(indices.max()) > np.iinfo(np.int64).max:
                raise ValueError("frame_indices must fit in int64")
        validate_transform(self.global_origin_3d, "global_origin_3d")
        validate_shape(self.goal_poses_3d, (count, 4, 4), "goal_poses_3d")
        validate_transforms(self.goal_poses_3d, "goal_poses_3d")
        validate_shape(self.start_poses_3d, (count, 4, 4), "start_poses_3d")
        validate_transforms(self.start_poses_3d, "start_poses_3d")
        if self.ego is not None:
            self.ego.validate(count)
        if self.outputs is not None:
            self.outputs.validate_for(self)
        if self.object_annotations is not None:
            self.object_annotations.validate(count)
            self.object_annotations.values.validate_labels(self.scene_metadata.label_taxonomy)
        if self.map is not None:
            self.map.validate()
        for name in ("cameras", "lidar"):
            values = getattr(self, name)
            if values is None:
                continue
            if len(values) != count:
                raise ValueError(f"{name} must align with timestamps")
            for observation in values:
                if observation is not None:
                    observation.validate()
                    if name == "cameras":
                        for camera in observation.cameras.values():
                            if camera.annotations is not None:
                                camera.annotations.validate_labels(
                                    self.scene_metadata.label_taxonomy
                                )
        if self.traffic_lights is not None:
            self.traffic_lights.validate(count)
        if self.routes is not None:
            if not isinstance(self.routes, RouteSequence):
                raise ValueError("routes must be a RouteSequence")
            self.routes.validate(len(self.timestamps_ns))
