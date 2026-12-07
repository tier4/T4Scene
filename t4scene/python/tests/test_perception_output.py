from t4scene.data.objects import LabelTaxonomy
import numpy as np
import pytest

from t4scene import T4Scene, SceneOutput
from t4scene.data.objects import Objects, BoxObjects
from t4scene.data.perception import PerceptionOutput


def test_gt_and_perception_are_independent(packed_scene):
    group = BoxObjects(np.zeros((1, 3)), labels=np.array([101]))
    observation = PerceptionOutput(
        Objects(boxes=group, timestamp_ns=9), np.array([0.75]), np.ma.masked_all(1)
    )
    packed_scene.scene_metadata.label_taxonomy = LabelTaxonomy("custom/labels@2", {101: "cart"})
    packed_scene.output = SceneOutput.for_scene(packed_scene)
    packed_scene.output.perception_output = [
        None,
        observation,
        PerceptionOutput(Objects()),
        None,
        None,
    ]
    restored = T4Scene.from_proto(packed_scene.to_proto(), rows=(1, 4), current_index=1)
    frame = restored.frame_at(0)
    assert restored.scene_metadata.label_taxonomy.name_for(101) == "cart"
    assert frame.annotations is not None
    assert frame.perception_output.objects.boxes.labels.tolist() == [101]
    assert frame.perception_output.objects.timestamp_ns == 9
    assert frame.perception_output.label_probabilities.tolist() == [0.75]
    assert frame.perception_output.existence_probabilities.mask.tolist() == [True]
    assert restored.frame_at(1).perception_output.objects.boxes is None
    assert restored.frame_at(2).perception_output is None


@pytest.mark.parametrize("values", [[1.1], [-0.1], [np.nan], [0.1, 0.2]])
def test_invalid_perception_probability(values):
    output = PerceptionOutput(Objects(boxes=BoxObjects(np.zeros((1, 3)))), np.asarray(values))
    with pytest.raises(ValueError, match="probabilities"):
        output.to_proto()


def test_private_vocabulary_validates_both_gt_and_perception(packed_scene):
    from t4scene.data.objects import DEFAULT_LABEL_TAXONOMY, PerceptionLabelV1

    assert LabelTaxonomy(DEFAULT_LABEL_TAXONOMY).name_for(PerceptionLabelV1.CAR) == "car"
    with pytest.raises(ValueError, match="conflicts"):
        LabelTaxonomy(DEFAULT_LABEL_TAXONOMY, {2: "cart"}).validate()
    packed_scene.scene_metadata.label_taxonomy = LabelTaxonomy("example@1", {101: "cart"})
    group = packed_scene.annotations.objects.values.boxes
    group.labels = np.full(len(group), 101)
    detection = PerceptionOutput(
        Objects(boxes=BoxObjects(np.zeros((1, 3)), labels=np.array([101])))
    )
    packed_scene.output = SceneOutput.for_scene(packed_scene)
    packed_scene.output.perception_output = [detection] * len(packed_scene.timestamps_ns)
    wire = packed_scene.to_proto()
    assert dict(wire.scene_metadata.label_taxonomy.mapping) == {101: "cart"}
    assert "label_taxonomy" not in wire.annotations.objects.values.DESCRIPTOR.fields_by_name
    detection.objects.boxes.labels[0] = 102
    with pytest.raises(ValueError, match="category index"):
        packed_scene.validate()
    detection.objects.boxes.labels[0] = 101
    group.labels[0] = 102
    with pytest.raises(ValueError, match="category index"):
        packed_scene.validate()


def test_planning_output_stays_with_its_input_anchor(packed_scene):
    from t4scene import PlanningOutput

    plan = PlanningOutput(20, np.zeros((1, 2, 3)))
    packed_scene.output = SceneOutput.for_scene(packed_scene, planning_output=plan)
    assert packed_scene.current_frame.planning_output is plan
    assert packed_scene.frame_at(0).planning_output is None
    wire = packed_scene.to_proto()
    assert T4Scene.from_proto(wire, rows=(0, 2), current_index=0).output is None
    wire.output.timestamp_ns += 1
    with pytest.raises(ValueError, match="match the Scene ID and anchor"):
        T4Scene.from_proto(wire)
    packed_scene.output.scene_id += "-other"
    with pytest.raises(ValueError, match="match the Scene ID and anchor"):
        packed_scene.to_proto()
