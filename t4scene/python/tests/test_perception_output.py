import numpy as np
import pytest

from t4scene import T4SceneOutputs, SceneOutput, SceneMetadata
from t4scene.data.objects import BoxObjects, CylinderObjects
from t4scene.data.perception import Detections, PerceptionOutput
from t4scene.protobuf import output_pb2


def test_independent_groups_and_measurement_time(packed_scene):
    boxes = Detections(BoxObjects(np.zeros((2, 3))), np.ma.array([0.3, 0.9], mask=[True, False]))
    cylinders = Detections(
        CylinderObjects(np.zeros((1, 3))), existence_probabilities=np.array([0.8])
    )
    perception = PerceptionOutput(9, boxes, cylinders)
    row = SceneOutput.for_scene(packed_scene, perception_output=perception)
    batch = T4SceneOutputs(packed_scene.scene_metadata.scene_id, [row])
    restored = T4SceneOutputs.from_proto(batch.to_proto()).find(packed_scene).perception_output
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
        PerceptionOutput(boxes=group).validate()


def test_detection_requires_geometry():
    wire = output_pb2.PerceptionOutput()
    wire.boxes.SetInParent()
    with pytest.raises(ValueError, match="requires objects"):
        PerceptionOutput.from_proto(wire, validate=False)


def test_labels_are_public_in_scenes_and_standalone_outputs():
    with pytest.raises(ValueError, match="public label taxonomy"):
        SceneMetadata("drive", label_taxonomy_version="private@1")
    with pytest.raises(ValueError, match="category index"):
        PerceptionOutput(
            boxes=Detections(BoxObjects(np.zeros((1, 3)), labels=np.array([101])))
        ).validate()
