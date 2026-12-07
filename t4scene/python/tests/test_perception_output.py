import numpy as np
import pytest

from t4scene import OutputMetadata, PerceptionOutputs, SceneMetadata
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
        OutputMetadata(packed_scene.scene_metadata.scene_id), outputs=[perception]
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


def test_detection_requires_geometry():
    wire = perception_output_pb2.PerceptionOutput(timestamp_ns=0)
    wire.boxes.SetInParent()
    with pytest.raises(ValueError, match="requires objects"):
        PerceptionOutput.from_proto(wire, validate=False)


def test_labels_are_public_in_scenes_and_standalone_outputs():
    with pytest.raises(ValueError, match="source_label_taxonomy"):
        SceneMetadata("drive", source_label_taxonomy="")
    with pytest.raises(ValueError, match="category index"):
        PerceptionOutput(
            0, boxes=Detections(BoxObjects(np.zeros((1, 3)), labels=np.array([101])))
        ).validate()


@pytest.mark.parametrize("kind", ["perception", "planning"])
def test_output_metadata_identity_and_digest(kind):
    from t4scene import PlanningOutputs

    cls = PerceptionOutputs if kind == "perception" else PlanningOutputs
    meta = OutputMetadata("scene-1")
    wire = cls(meta).to_proto()
    assert cls.from_proto(wire).meta == meta
    assert not wire.meta.HasField("scene_sha256") and not wire.meta.HasField("producer")
    digest = "ab" * 32
    with pytest.raises(ValueError, match="digest"):
        cls.from_proto(wire, expected_scene_sha256=digest)
    wire.meta.scene_sha256 = digest
    assert cls.from_proto(wire, expected_scene_sha256=digest).meta.scene_id == "scene-1"
    with pytest.raises(ValueError, match="digest"):
        cls.from_proto(wire, expected_scene_sha256="c" * 64)
    wire.ClearField("meta")
    with pytest.raises(ValueError, match="meta"):
        cls.from_proto(wire)
