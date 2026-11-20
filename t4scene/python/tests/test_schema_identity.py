"""Check the schema identity exposed by the installed Python SDK."""

from google.protobuf.descriptor_pb2 import DescriptorProto

from t4scene.protobuf import t4_scene_pb2


def test_generated_schema_uses_the_t4scene_package():
    assert t4_scene_pb2.DESCRIPTOR.name == "t4scene_exchange.proto"
    assert t4_scene_pb2.T4Scene.DESCRIPTOR.full_name == "t4scene.T4Scene"


def test_retired_fields_are_reserved():
    ego = DescriptorProto()
    t4_scene_pb2.EgoSequence.DESCRIPTOR.CopyToProto(ego)
    assert {n for r in ego.reserved_range for n in range(r.start, r.end)} == {1, 2, 3, 6, 7}
    assert set(ego.reserved_name) == {
        "poses",
        "velocities",
        "accelerations",
        "longitudinal_speeds",
        "angular_velocities",
    }
    map_reference = DescriptorProto()
    t4_scene_pb2.MapReference.DESCRIPTOR.CopyToProto(map_reference)
    assert {n for r in map_reference.reserved_range for n in range(r.start, r.end)} == {6}
