"""A Scene states who annotated it, each object's source class, and the recording vehicle."""

from t4scene.data.objects import LabelTaxonomy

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
            labels=np.array([81, 82]),
        ),
        cylinders=CylinderObjects(np.zeros((1, 3)), dimensions=np.ones((1, 3))),
        timestamp_ns=100,
    )
    second = Objects(boxes=BoxObjects(np.zeros((1, 3))), timestamp_ns=200)
    scene = T4Scene.from_frames(
        SceneMetadata(
            "drive/0001", vehicle_id="vehicle-7", label_taxonomy=LabelTaxonomy("example/objects@1")
        ),
        [T4Frame(0, 100, annotations=first), T4Frame(1, 200, annotations=second)],
    )
    scene.scene_metadata.object_annotation_source = "human"
    return scene


def test_source_taxonomy_and_vehicle_round_trip_and_follow_slices():
    pytest.importorskip("google.protobuf")
    from t4scene.protobuf.scene import from_proto, to_proto

    message = to_proto(_scene())
    assert message.scene_metadata.object_annotation_source == message.scene_metadata.HUMAN
    assert message.scene_metadata.vehicle_id == "vehicle-7"
    restored = from_proto(message)
    restored.validate()
    assert restored.scene_metadata.label_taxonomy.mapping == {}
    assert restored.scene_metadata.object_annotation_source == "human"
    assert restored.scene_metadata.vehicle_id == "vehicle-7"
    assert restored.scene_metadata.label_taxonomy.version == "example/objects@1"
    sliced = restored.slice_time(1, 2)
    assert sliced.scene_metadata.object_annotation_source == "human"
    assert sliced.scene_metadata.label_taxonomy.version == "example/objects@1"


def test_absent_facts_stay_absent():
    pytest.importorskip("google.protobuf")
    from t4scene.protobuf.scene import from_proto, to_proto

    scene = _scene()
    scene.scene_metadata.object_annotation_source = None
    scene.scene_metadata = SceneMetadata(
        "drive/0001", label_taxonomy=scene.scene_metadata.label_taxonomy
    )
    restored = from_proto(to_proto(scene))
    assert restored.scene_metadata.object_annotation_source is None
    assert restored.scene_metadata.vehicle_id is None


def test_default_vocabulary_rejects_unmapped_ids():
    scene = _scene()
    scene.scene_metadata.label_taxonomy = None
    with pytest.raises(ValueError, match="category index"):
        scene.validate()


def test_an_empty_vehicle_is_refused():
    with pytest.raises(ValueError, match="vehicle_id"):
        SceneMetadata("drive/0001", vehicle_id="")


def test_from_frames_states_no_source():
    sequence = ObjectSequence.from_frames([Objects(timestamp_ns=1)])
    assert isinstance(sequence.at(0), Objects)
    assert not hasattr(sequence, "source")


def test_attributes_stay_with_their_owner_through_frame_repacking():
    from t4scene import SceneOutput

    scene = _scene()
    scene.scene_metadata.attributes["collection"] = "urban"
    from t4scene import SceneOutputs

    scene.outputs = SceneOutputs([SceneOutput.for_scene(scene)])
    assert scene.outputs.outputs[0].attributes == {}
    scene.outputs.outputs[0].attributes["collection"] = "experiment"
    assert scene.frame_at(0).output_attributes is None
    restored = T4Scene.from_frames(scene.scene_metadata, [scene.frame_at(0), scene.current_frame])
    assert restored.scene_metadata.attributes == {"collection": "urban"}
    assert restored.outputs.outputs[0].attributes == {"collection": "experiment"}


@pytest.mark.parametrize("attributes", [{1: "x"}, {"x": 1}])
def test_scene_and_output_require_string_attributes(attributes):
    from t4scene import SceneOutput

    with pytest.raises(ValueError, match="string keys and values"):
        SceneMetadata("input", attributes=attributes)
    with pytest.raises(ValueError, match="string keys and values"):
        SceneOutput("input", 0, attributes=attributes).to_proto()
