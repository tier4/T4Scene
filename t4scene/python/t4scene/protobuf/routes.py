"""Exchange route observations and their per-frame indices."""

import numpy as np

from t4scene.data.route import RouteData, RouteSegment, RouteSequence
from t4scene.data.timestamps import validate_timestamp

from .arrays import array_from_proto, array_to_proto, spec_for


def write_routes(routes, count, target):
    routes.validate_indices(count)
    target.SetInParent()
    target.indices.CopyFrom(
        array_to_proto(routes.indices, spec_for(target, "indices"), "route indices")
    )
    for route in routes.rows:
        record = target.rows.add()
        validate_timestamp(route.timestamp_ns, (), "route timestamp_ns")
        if route.timestamp_ns is not None:
            record.timestamp_ns = int(route.timestamp_ns)
        for segment in route.segments:
            if any(isinstance(lane_id, (bool, np.bool_)) for lane_id in segment.lane_ids):
                raise ValueError("route lane IDs must be integers")
            value = record.segments.add(lane_ids=segment.lane_ids)
            preferred = segment.preferred_lane_id
            if preferred is not None:
                if isinstance(preferred, (bool, np.bool_)) or not isinstance(
                    preferred, (int, np.integer)
                ):
                    raise ValueError("route preferred lane ID must be an integer")
                value.preferred_lane_id = int(preferred)


def read_routes(message, count):
    if not message.HasField("indices"):
        raise ValueError("route indices must be present")
    routes = RouteSequence(
        [
            RouteData(
                [
                    RouteSegment(
                        tuple(segment.lane_ids),
                        segment.preferred_lane_id
                        if segment.HasField("preferred_lane_id")
                        else None,
                    )
                    for segment in record.segments
                ],
                record.timestamp_ns if record.HasField("timestamp_ns") else None,
            )
            for record in message.rows
        ],
        array_from_proto(message.indices, spec_for(message, "indices"), "route indices"),
    )
    routes.validate_indices(count)
    return routes
