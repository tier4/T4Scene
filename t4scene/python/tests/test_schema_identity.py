"""Check the schema identity exposed by the installed Python SDK."""

from google.protobuf.descriptor_pb2 import FileDescriptorProto

from t4scene.protobuf import (
    common_pb2,
    objects_pb2,
    output_pb2,
    t4_scene_pb2,
)


def test_generated_schema_identity():
    assert t4_scene_pb2.DESCRIPTOR.name == "t4_scene.proto"
    assert t4_scene_pb2.T4Scene.DESCRIPTOR.full_name == "t4scene.protobuf.T4Scene"


def test_message_fields_are_numbered_in_declaration_order():
    def check(message):
        numbers = [field.number for field in message.field]
        reserved = {n for span in message.reserved_range for n in range(span.start, span.end)}
        assert numbers == [n for n in range(1, max(numbers, default=0) + 1) if n not in reserved], (
            message.name
        )
        if message.name == "SceneMetadata":
            assert reserved == {3}
            assert "legacy_tags" in message.reserved_name
            assert "legacy_tags" not in {field.name for field in message.field}
        for nested in message.nested_type:
            check(nested)

    for module in (
        common_pb2,
        objects_pb2,
        output_pb2,
        t4_scene_pb2,
    ):
        schema = FileDescriptorProto()
        module.DESCRIPTOR.CopyToProto(schema)
        for message in schema.message_type:
            check(message)
