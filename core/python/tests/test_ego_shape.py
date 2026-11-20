"""Vehicle dimensions are data; offsets are explicit rather than inferred from config."""

import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence, EgoShape


def test_optional_dimensions_remain_unknown():
    shape = EgoShape()
    assert shape.half_length is None
    assert shape.half_width is None
    assert shape.rear_axle_to_center is None
    shape.length = 4.6
    assert shape.half_length == pytest.approx(2.3)
    assert shape.rear_axle_to_center is None


@pytest.mark.parametrize("offset", [0.0, 0.4, -0.4])
def test_reference_offset_and_derived_dimensions_roundtrip(offset):
    shape = EgoShape(
        length=7.2369,
        width=2.42741,
        wheel_base=4.76012,
        base_link_to_front=5.71111 - offset,
        base_link_to_rear_axle=offset,
    )
    assert shape.half_length == pytest.approx(3.61845)
    assert shape.half_width == pytest.approx(1.213705)
    assert shape.rear_axle_to_center == pytest.approx(2.09266)
    scene = T4Scene(SceneMetadata("vehicle-shape"), np.array([0]), 0, ego=EgoSequence(shape=shape))
    restored = T4Scene.from_proto(scene.to_proto())
    assert restored.ego.shape == shape
    assert restored.current_frame.ego_status.ego_shape.base_link_to_rear_axle == offset


def test_unknown_offsets_are_not_serialized_as_zero():
    scene = T4Scene(
        SceneMetadata("unknown-offset"),
        np.array([0]),
        0,
        ego=EgoSequence(shape=EgoShape(length=4.0, base_link_to_front=3.0)),
    )
    wire = scene.to_proto()
    assert not wire.ego.shape.HasField("base_link_to_rear_axle")
    assert T4Scene.from_proto(wire).ego.shape.rear_axle_to_center is None
