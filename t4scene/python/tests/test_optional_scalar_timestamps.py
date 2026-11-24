"""Optional scalar timestamp presence matches NumPy missing-value semantics."""

import numpy as np
import pytest

from t4scene import SceneMetadata, T4Frame, T4Scene
from t4scene.data.camera import Camera, Cameras
from t4scene.data.lidar import Lidar
from t4scene.data.objects import Annotations
from t4scene.data.route import RouteData, RouteSequence
from t4scene.data.traffic_light import TrafficLights, TrafficLightSequence


def scene_with_scalar_timestamps(timestamp_ns):
    annotations = Annotations(timestamp_ns=timestamp_ns)
    camera = Camera(
        "front",
        timestamp_ns=timestamp_ns,
        annotations=Annotations(timestamp_ns=timestamp_ns),
    )
    frame = T4Frame(
        0,
        0,
        annotations=annotations,
        route=RouteData([], timestamp_ns=timestamp_ns),
        traffic_lights=TrafficLights(timestamp_ns=timestamp_ns),
        cameras=Cameras({"front": camera}),
        lidar=Lidar(np.empty((0, 5), dtype=np.float32), timestamp_ns=timestamp_ns),
    )
    return T4Scene.from_frames(SceneMetadata("optional-times"), [frame])


@pytest.mark.parametrize(
    ("timestamp_ns", "present", "expected"),
    [
        (np.ma.array(100, dtype=np.int64, mask=True), False, None),
        (0, True, 0),
    ],
)
def test_scalar_timestamp_roundtrip_preserves_unknown_and_known_zero(
    timestamp_ns, present, expected
):
    scene = scene_with_scalar_timestamps(timestamp_ns)
    scene.validate()

    wire = scene.to_proto()
    camera = wire.cameras.rows[0].value.cameras[0]
    assert wire.routes.rows[0].HasField("timestamp_ns") is present
    assert camera.HasField("timestamp_ns") is present
    assert camera.annotations.HasField("timestamp_ns") is present
    assert wire.lidar.rows[0].value.HasField("timestamp_ns") is present

    restored = T4Scene.from_proto(wire).current_frame
    assert restored.annotations.timestamp_ns == expected
    assert restored.route.timestamp_ns == expected
    assert restored.traffic_lights.timestamp_ns == expected
    assert restored.cameras["front"].timestamp_ns == expected
    assert restored.cameras["front"].annotations.timestamp_ns == expected
    assert restored.lidar.timestamp_ns == expected


def test_masked_route_time_deduplicates_as_an_absent_optional_field():
    masked = np.ma.array(100, dtype=np.int64, mask=True)
    routes = RouteSequence.from_samples(
        [RouteData([], timestamp_ns=masked), RouteData([], timestamp_ns=None)]
    )

    assert len(routes.rows) == 1
    np.testing.assert_array_equal(routes.indices, [0, 0])


def test_masked_batch_time_is_not_inherited_as_a_known_element_time():
    masked = np.ma.array(100, dtype=np.int64, mask=True)
    common = {
        "group_ids": np.array([1], dtype=np.int64),
        "element_offsets": np.array([0, 1], dtype=np.int64),
        "element_colors": np.array([1], dtype=np.int64),
    }
    sequence = TrafficLightSequence.from_frames(
        [
            TrafficLights(
                **common,
                element_timestamps_ns=np.array([50], dtype=np.int64),
                timestamp_ns=50,
            ),
            TrafficLights(**common, timestamp_ns=masked),
        ]
    )

    np.testing.assert_array_equal(sequence.values.element_timestamps_ns.compressed(), [50])
    np.testing.assert_array_equal(
        np.ma.getmaskarray(sequence.values.element_timestamps_ns), [False, True]
    )
