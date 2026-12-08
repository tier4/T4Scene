import numpy as np
import pytest

from t4scene import PerceptionOutputMetadata, PerceptionOutputs, PlanningOutputMetadata
from t4scene.data.objects import BoxObjects, CylinderObjects
from t4scene.data.perception import Detections, PerceptionOutput
from t4scene.protobuf import perception_output_pb2


def test_independent_groups_and_measurement_time(packed_scene):
    boxes = Detections(BoxObjects(np.zeros((2, 3))), np.ma.array([0.3, 0.9], mask=[True, False]))
    cylinders = Detections(
        CylinderObjects(np.zeros((1, 3))), existence_probabilities=np.array([0.8])
    )
    perception = PerceptionOutput(9, boxes, cylinders)
    batch = PerceptionOutputs(
        PerceptionOutputMetadata(packed_scene.scene_metadata.scene_id), outputs=[perception]
    )
    restored = PerceptionOutputs.from_proto(batch.to_proto()).outputs[0]
    assert restored.timestamp_ns == 9
    assert restored.boxes.label_probabilities.tolist() == [None, 0.9]
    assert restored.cylinders.existence_probabilities.tolist() == [0.8]
    assert restored.cylinders.label_probabilities is None
    assert packed_scene.current_frame.annotations is not None
    assert "outputs" not in packed_scene.to_proto().DESCRIPTOR.fields_by_name


@pytest.mark.parametrize("scores", [[-0.1], [1.1], [np.nan], [0.1, 0.2]])
def test_scores_must_match_the_geometry_group(scores):
    group = Detections(BoxObjects(np.zeros((1, 3))), np.asarray(scores))
    with pytest.raises(ValueError, match="probabilities"):
        PerceptionOutput(0, boxes=group).validate()


@pytest.mark.parametrize("kind", ["planning", "perception"])
def test_checked_batches_reject_one_shot_iterators_before_consuming_any_records(kind):
    from t4scene import PlanningOutput, PlanningOutputs

    if kind == "planning":
        rows = iter([PlanningOutput(i, 1, np.zeros((1, 1, 3))) for i in (1, 2)])
        batch = PlanningOutputs(PlanningOutputMetadata("sample"), rows)
    else:
        rows = iter([PerceptionOutput(i) for i in (1, 2)])
        batch = PerceptionOutputs(PerceptionOutputMetadata("sample"), rows)
    with pytest.raises(ValueError, match="sequence"):
        batch.to_proto()
    batch.outputs = list(rows)
    assert [row.timestamp_ns for row in batch.to_proto().outputs] == [1, 2]


def test_detection_requires_geometry():
    row = PerceptionOutput(0, boxes=Detections(None))
    batch = PerceptionOutputs(PerceptionOutputMetadata("sample"), [row])
    for check in (batch.validate, batch.to_proto, lambda: batch.to_proto(validate=False)):
        with pytest.raises(ValueError, match="requires objects"):
            check()
    wire = perception_output_pb2.PerceptionOutput(timestamp_ns=0)
    wire.boxes.SetInParent()
    with pytest.raises(ValueError, match="requires objects"):
        PerceptionOutput.from_proto(wire, validate=False)


def test_perception_labels_preserve_source_ids_independent_of_map_order():
    for names in ({7: "car", 42: "pedestrian"}, {42: "pedestrian", 7: "car"}):
        row = PerceptionOutput(
            0,
            boxes=Detections(
                BoxObjects(np.zeros((1, 3)), source_label=np.array([42], dtype=np.int16))
            ),
        )
        batch = PerceptionOutputs(
            PerceptionOutputMetadata("sample", source_label_names=names), [row]
        )
        restored = PerceptionOutputs.from_proto(batch.to_proto())
        source_id = restored.outputs[0].boxes.objects.source_label[0]
        assert source_id == 42 and restored.meta.source_label_names[source_id] == "pedestrian"


def test_labels_are_public_in_scenes_and_standalone_outputs():
    with pytest.raises(ValueError, match="category index"):
        PerceptionOutput(
            0, boxes=Detections(BoxObjects(np.zeros((1, 3)), labels=np.array([101])))
        ).validate()


@pytest.mark.parametrize("kind", ["perception", "planning"])
@pytest.mark.parametrize("scene_id", ["scene-1", "ab" * 32])
def test_output_metadata_identity(kind, scene_id):
    from t4scene import PlanningOutputs

    cls = PerceptionOutputs if kind == "perception" else PlanningOutputs
    meta = (PerceptionOutputMetadata if kind == "perception" else PlanningOutputMetadata)(scene_id)
    wrong = (PlanningOutputMetadata if kind == "perception" else PerceptionOutputMetadata)(scene_id)
    with pytest.raises(ValueError, match=type(meta).__name__):
        cls(wrong).validate()
    wire = cls(meta).to_proto()
    assert wire.meta.DESCRIPTOR.name == type(meta).__name__
    assert ("source_label_names" in wire.meta.DESCRIPTOR.fields_by_name) == (kind == "perception")
    assert cls.from_proto(wire).meta == meta
    assert not wire.meta.HasField("producer")
    wire.ClearField("meta")
    with pytest.raises(ValueError, match="meta"):
        cls.from_proto(wire)


@pytest.mark.parametrize("dtype", [np.uint32, np.uint64])
def test_perception_accepts_representable_numpy_timestamp(dtype):
    row = PerceptionOutput(dtype(7))
    row.as_objects(source_label_names={}).validate()
    batch = PerceptionOutputs(PerceptionOutputMetadata("scene"), [row])
    assert PerceptionOutputs.from_proto(batch.to_proto()).outputs[0].timestamp_ns == 7


@pytest.mark.parametrize(
    "ids", [np.array([-1]), np.array([2**32], dtype=np.uint64), np.array([1.5])]
)
def test_perception_rejects_invalid_unmasked_source_ids(ids):
    row = PerceptionOutput(7, boxes=Detections(BoxObjects(np.zeros((1, 3)), source_label=ids)))
    for validate in (True, False):
        with pytest.raises(ValueError, match="source_label"):
            row.to_proto(validate=validate)
    with pytest.raises(ValueError, match="source_label"):
        BoxObjects.concatenate([row.boxes.objects])


@pytest.mark.parametrize("names", [{}, {7: "car", 42: "pedestrian"}])
def test_only_batch_validation_requires_source_ids_to_be_in_its_map(names):
    row = PerceptionOutput(
        7, boxes=Detections(BoxObjects(np.zeros((1, 3)), source_label=np.array([13])))
    )
    row.validate()
    batch = PerceptionOutputs(PerceptionOutputMetadata("scene", source_label_names=names), [row])
    wire = batch.to_proto(validate=False)
    unchecked = PerceptionOutputs.from_proto(wire, validate=False)
    assert unchecked.outputs[0].boxes.objects.source_label.tolist() == [13]
    assert unchecked.to_proto(validate=False) == wire
    for check in (batch.validate, batch.to_proto, lambda: PerceptionOutputs.from_proto(wire)):
        with pytest.raises(ValueError, match="source_label ID missing"):
            check()


def test_extract_objects_with_batch_vocabulary():
    row = PerceptionOutput(
        7, boxes=Detections(BoxObjects(np.zeros((1, 3)), source_label=np.array([13])))
    )
    batch = PerceptionOutputs(
        PerceptionOutputMetadata("scene", source_label_names={13: "car"}), [row]
    )
    with pytest.raises(TypeError, match="source_label_names"):
        row.as_objects()
    objects = row.as_objects(source_label_names=batch.meta.source_label_names)
    objects.validate()
    assert objects.source_label_names[objects.boxes.source_label[0]] == "car"


def test_source_vocabulary_accepts_distinct_ids_with_the_same_name():
    names = dict.fromkeys(range(1, 32770), "car")
    batch = PerceptionOutputs(PerceptionOutputMetadata("scene", source_label_names=names))
    assert PerceptionOutputs.from_proto(batch.to_proto()).meta.source_label_names == names
