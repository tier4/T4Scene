"""A Scene states who annotated it, each object's source class, and the recording vehicle."""

import numpy as np
import pytest

from t4scene.data.frame import T4Frame
from t4scene.data.objects import (
    Objects,
    ObjectSequence,
    BoxObjects,
    CylinderObjects,
)
from t4scene.data.scene import SceneMetadata, T4Scene


def _scene():
    first = Objects(
        boxes=BoxObjects(
            np.zeros((2, 3)),
            dimensions=np.ones((2, 3)),
            labels=np.array([2, 3]),
            source_label=np.ma.array([0, -7], dtype=">i2", mask=[False, True]),
        ),
        cylinders=CylinderObjects(np.zeros((1, 3)), dimensions=np.ones((1, 3))),
        timestamp_ns=100,
        source_label_names={0: "vehicle.emergency"},
    )
    second = Objects(boxes=BoxObjects(np.zeros((1, 3))), timestamp_ns=200)
    scene = T4Scene.from_frames(
        SceneMetadata("drive/0001", vehicle_id="vehicle-7"),
        [T4Frame(0, 100, annotations=first), T4Frame(1, 200, annotations=second)],
    )
    scene.scene_metadata.object_annotation_source = "human"
    return scene


def test_source_label_names_and_vehicle_round_trip_and_follow_slices():
    pytest.importorskip("google.protobuf")
    from t4scene.protobuf.scene import from_proto, to_proto

    message = to_proto(_scene())
    assert message.scene_metadata.object_annotation_source == message.scene_metadata.HUMAN
    assert message.scene_metadata.vehicle_id == "vehicle-7"
    restored = from_proto(message)
    restored.validate()
    seq = restored.annotations
    assert dict(message.annotations.source_label_names) == {0: "vehicle.emergency"}
    assert not message.annotations.values.source_label_names
    column = message.annotations.values.boxes.source_label
    assert column.dtype == column.UINT32 and len(column.data) == 12
    assert seq.values.boxes.source_label.tolist() == [0, None, None]
    assert seq.at(0).boxes.take([1, 0]).source_label.tolist() == [None, 0]
    assert seq.at(0).source_label_names == {0: "vehicle.emergency"}
    assert restored.scene_metadata.object_annotation_source == "human"
    assert restored.scene_metadata.vehicle_id == "vehicle-7"
    sliced = restored.slice_time(1, 2)
    assert sliced.scene_metadata.object_annotation_source == "human"
    assert sliced.annotations.source_label_names == {0: "vehicle.emergency"}
    window = from_proto(message, rows=(0, 1), current_index=0)
    assert window.annotations.at(0).source_label_names == seq.source_label_names


def test_absent_facts_stay_absent():
    pytest.importorskip("google.protobuf")
    from t4scene.protobuf.scene import from_proto, to_proto

    scene = _scene()
    scene.scene_metadata.object_annotation_source = None
    scene.scene_metadata = SceneMetadata("drive/0001")
    restored = from_proto(to_proto(scene))
    assert restored.scene_metadata.object_annotation_source is None
    assert restored.scene_metadata.vehicle_id is None


def test_default_vocabulary_rejects_unmapped_ids():
    scene = _scene()
    scene.annotations.values.boxes.labels[0] = 81
    with pytest.raises(ValueError, match="category index"):
        scene.validate()


def test_an_empty_vehicle_is_refused():
    with pytest.raises(ValueError, match="vehicle_id"):
        SceneMetadata("drive/0001", vehicle_id="")
    scene = _scene()
    scene.scene_metadata.vehicle_id = ""
    with pytest.raises(ValueError, match="vehicle_id"):
        scene.to_proto()


def test_from_frames_states_no_source():
    sequence = ObjectSequence.from_frames([Objects(timestamp_ns=1)])
    assert isinstance(sequence.at(0), Objects)
    assert not hasattr(sequence, "source")


def test_append_only_label_catalog_preserves_released_ids():
    from t4scene.data.objects import ObjectCategory
    from t4scene.taxonomy import PerceptionLabelV1

    assert ObjectCategory is PerceptionLabelV1

    released_names = (
        "unknown",
        "vehicle",
        "car",
        "truck",
        "bus",
        "motorcycle",
        "bicycle",
        "pedestrian",
        "trailer",
        "animal",
        "hazard",
        "over_drivable",
        "under_drivable",
    )
    assert (
        tuple(PerceptionLabelV1(i).name.lower() for i in range(len(released_names)))
        == released_names
    )


def test_packing_frames_preserves_source_ids_and_keeps_masked_rows():
    def batch(names, indices):
        return Objects(
            boxes=BoxObjects(np.zeros((len(indices), 3)), source_label=indices),
            source_label_names=names,
        )

    wide_id = 2**32 - 1
    first = batch({7: "car", 27: "adult"}, np.array([27], dtype=np.int16))
    second = batch(
        {wide_id: "child", 27: "adult", 7: "car"},
        np.ma.array([7, wide_id, 0], dtype=np.uint64, mask=[False, False, True]),
    )
    packed = ObjectSequence.from_frames([first, second])
    packed.validate(2)
    assert packed.values.boxes.source_label.dtype == np.uint32
    assert packed.source_label_names == {7: "car", 27: "adult", wide_id: "child"}
    assert packed.values.boxes.source_label.tolist() == [27, 7, wide_id, None]
    second.source_label_names[27] = "car"
    with pytest.raises(ValueError, match="conflicting source_label_names for ID 27"):
        ObjectSequence.from_frames([first, second])


@pytest.mark.parametrize(
    "names", [{"car", "child"}, ["car"], {"car": 1}, {True: "car"}, {-1: "car"}, {2**32: "car"}]
)
def test_source_vocabulary_requires_a_uint32_to_name_mapping(names):
    with pytest.raises(ValueError, match="source_label_names"):
        Objects(source_label_names=names).validate()
