"""A producer's per-object label and existence probabilities travel with the objects."""

import numpy as np
import pytest

from t4scene.data.frame import T4Frame
from t4scene.data.objects import (
    Annotations,
    BoxAnnotations,
    CylinderAnnotations,
    PolygonAnnotations,
)
from t4scene.data.scene import SceneMetadata, T4Scene


def _boxes(count, label=None, existence=None):
    return BoxAnnotations(
        np.arange(count * 3, dtype=np.float64).reshape(count, 3),
        dimensions=np.ones((count, 3)),
        labels=np.ones(count, dtype=np.int64),
        track_ids=[f"b{i}" for i in range(count)],
        label_probabilities=label,
        existence_probabilities=existence,
    )


def test_probabilities_round_trip_with_masks_slices_and_selection():
    pytest.importorskip("google.protobuf")
    from t4scene.protobuf.scene import from_proto, to_proto

    label = np.ma.array([0.9, 0.4, 0.0], mask=[False, True, False])
    first = Annotations(
        boxes=_boxes(3, label, np.array([0.7, 0.7, 0.6])),
        cylinders=CylinderAnnotations(
            np.zeros((1, 3)), dimensions=np.ones((1, 3)), label_probabilities=np.array([1.0])
        ),
        polygons=PolygonAnnotations(
            np.zeros((1, 3)),
            vertices=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            offsets=np.array([0, 3]),
            footprint_available=np.array([True]),
            existence_probabilities=np.array([0.5]),
        ),
        timestamp_ns=100,
    )
    frames = [
        T4Frame(0, 100, annotations=first),
        T4Frame(1, 200, annotations=Annotations(boxes=_boxes(1, np.array([0.25])))),
    ]
    scene = T4Scene.from_frames(SceneMetadata("probabilities"), frames)
    restored = from_proto(to_proto(scene))
    restored.validate()

    boxes = restored.frame_at(0).annotations.boxes
    np.testing.assert_array_equal(np.ma.getmaskarray(boxes.label_probabilities), [0, 1, 0])
    np.testing.assert_array_equal(np.ma.asarray(boxes.label_probabilities).compressed(), [0.9, 0.0])
    np.testing.assert_array_equal(boxes.existence_probabilities, [0.7, 0.7, 0.6])
    assert restored.frame_at(0).annotations.cylinders.existence_probabilities is None
    np.testing.assert_array_equal(
        restored.frame_at(0).annotations.polygons.existence_probabilities, [0.5]
    )
    # A later batch keeps its own values; selecting rows keeps them aligned.
    np.testing.assert_array_equal(
        restored.frame_at(1).annotations.boxes.label_probabilities, [0.25]
    )
    picked = boxes.take([2])
    np.testing.assert_array_equal(picked.existence_probabilities, [0.6])
    one_row = restored.slice_time(1, 2)
    np.testing.assert_array_equal(one_row.frame_at(0).annotations.boxes.label_probabilities, [0.25])


def test_human_labels_state_no_probability_and_old_constructors_still_work():
    boxes = BoxAnnotations(np.zeros((1, 3)), None, None, None, None, None, None, np.ones((1, 3)))
    boxes.validate()
    np.testing.assert_array_equal(boxes.dimensions, np.ones((1, 3)))
    assert boxes.label_probabilities is None and boxes.existence_probabilities is None


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("label_probabilities", np.array([1.2]), r"\[0, 1\]"),
        ("existence_probabilities", np.array([-0.1]), r"\[0, 1\]"),
        ("label_probabilities", np.array([np.nan]), r"\[0, 1\]"),
        ("existence_probabilities", np.array([1], dtype=np.int64), "floating point"),
        ("label_probabilities", np.array([0.5, 0.5]), "label_probabilities"),
    ],
)
def test_an_invalid_probability_is_refused(field, value, message):
    boxes = _boxes(1)
    setattr(boxes, field, value)
    with pytest.raises(ValueError, match=message):
        boxes.validate()
