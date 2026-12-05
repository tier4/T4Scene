"""A Scene states who annotated it, each object's source class, and the recording vehicle."""

import numpy as np
import pytest

from t4scene.data.frame import T4Frame
from t4scene.data.objects import (
    Annotations,
    AnnotationSequence,
    BoxAnnotations,
    CylinderAnnotations,
)
from t4scene.data.scene import SceneMetadata, T4Scene


def _scene():
    first = Annotations(
        boxes=BoxAnnotations(
            np.zeros((2, 3)),
            dimensions=np.ones((2, 3)),
            labels=np.array([2, 3]),
            class_names=("vehicle.car", "vehicle.construction_vehicle"),
        ),
        cylinders=CylinderAnnotations(np.zeros((1, 3)), dimensions=np.ones((1, 3))),
        timestamp_ns=100,
    )
    second = Annotations(
        boxes=BoxAnnotations(np.zeros((1, 3)), class_names=(None,)), timestamp_ns=200
    )
    scene = T4Scene.from_frames(
        SceneMetadata("drive/0001", vehicle_id="vehicle-7"),
        [T4Frame(0, 100, annotations=first), T4Frame(1, 200, annotations=second)],
    )
    scene.annotations.source = "online"
    return scene


def test_source_class_names_and_vehicle_round_trip_and_follow_slices():
    pytest.importorskip("google.protobuf")
    from t4scene.protobuf.scene import from_proto, to_proto

    message = to_proto(_scene())
    assert message.annotations.source == message.annotations.ONLINE
    assert message.scene_metadata.vehicle_id == "vehicle-7"
    restored = from_proto(message)
    restored.validate()
    assert restored.annotations.source == "online"
    assert restored.scene_metadata.vehicle_id == "vehicle-7"
    first = restored.frame_at(0).annotations
    assert tuple(first.boxes.class_names) == ("vehicle.car", "vehicle.construction_vehicle")
    # A group that stated no class names is packed as unknown rows, not dropped.
    assert first.cylinders.class_names is None
    assert tuple(restored.frame_at(1).annotations.boxes.class_names) == (None,)
    assert tuple(first.boxes.take([1]).class_names) == ("vehicle.construction_vehicle",)
    sliced = restored.slice_time(1, 2)
    assert sliced.annotations.source == "online"
    assert tuple(sliced.frame_at(0).annotations.boxes.class_names) == (None,)


def test_absent_facts_stay_absent():
    pytest.importorskip("google.protobuf")
    from t4scene.protobuf.scene import from_proto, to_proto

    scene = _scene()
    scene.annotations.source = None
    scene.scene_metadata = SceneMetadata("drive/0001")
    restored = from_proto(to_proto(scene))
    assert restored.annotations.source is None
    assert restored.scene_metadata.vehicle_id is None


def test_mixed_groups_pack_class_names_with_unknown_rows():
    packed = BoxAnnotations.concatenate(
        [
            BoxAnnotations(np.zeros((1, 3)), class_names=("car",)),
            BoxAnnotations(np.zeros((2, 3))),
        ]
    )
    assert packed.class_names == ("car", None, None)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: setattr(s.annotations, "source", "tracker"), "annotation source"),
        (
            lambda s: setattr(s.annotations.values.boxes, "class_names", ("car",)),
            "class_names must align",
        ),
        (
            lambda s: setattr(s.annotations.values.boxes, "class_names", ("", None, None)),
            "nonempty strings",
        ),
    ],
)
def test_invalid_facts_are_refused(change, message):
    scene = _scene()
    change(scene)
    with pytest.raises(ValueError, match=message):
        scene.validate()


def test_an_empty_vehicle_is_refused():
    with pytest.raises(ValueError, match="vehicle_id"):
        SceneMetadata("drive/0001", vehicle_id="")


def test_from_frames_states_no_source():
    sequence = AnnotationSequence.from_frames([Annotations(timestamp_ns=1)])
    assert sequence.source is None
