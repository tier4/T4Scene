# Extracted from tier4/e2e-devkit eff9d2391332f3e96c8d3c42293e5e19a8cf9298.
"""Segment boundaries are route semantics, not recoverable from flat IDs."""

import numpy as np
import pytest

from t4scene.data.route import RouteData, RouteSegment, RouteSequence
from t4scene.data.scene import SceneMetadata, T4Scene


def test_segments_roundtrip_preserves_alternatives_order_and_optional_preference():
    pytest.importorskip("google.protobuf")
    from t4scene.protobuf import from_proto, to_proto

    route = RouteData(
        [RouteSegment([10, 11], 11), RouteSegment([20, 21]), RouteSegment([10], 10)], timestamp_ns=0
    )
    scene = T4Scene(
        SceneMetadata("route"),
        np.array([0], dtype=np.int64),
        0,
        routes=RouteSequence.from_samples([route]),
    )
    restored = from_proto(to_proto(scene)).routes[0]
    assert [tuple(s.lane_ids) for s in restored.segments] == [(10, 11), (20, 21), (10,)]
    assert [s.preferred_lane_id for s in restored.segments] == [11, None, 10]
    assert restored.lane_ids == (10, 11, 20, 21, 10)
    assert restored.preferred_lane_ids == (11, 10)


@pytest.mark.parametrize("segment", [RouteSegment([]), RouteSegment([1], 2), RouteSegment([True])])
def test_invalid_segments_fail(segment):
    with pytest.raises(ValueError):
        RouteData([segment], timestamp_ns=0).validate()
