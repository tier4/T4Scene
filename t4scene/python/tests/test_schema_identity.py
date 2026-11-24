"""Check the schema identity exposed by the installed Python SDK."""

from google.protobuf.descriptor_pb2 import FileDescriptorProto

from t4scene.protobuf import t4_scene_pb2


def test_generated_schema_identity():
    assert t4_scene_pb2.DESCRIPTOR.name == "t4_scene.proto"
    assert t4_scene_pb2.T4Scene.DESCRIPTOR.full_name == "t4scene.protobuf.T4Scene"


def test_message_fields_are_numbered_in_declaration_order():
    schema = FileDescriptorProto()
    t4_scene_pb2.DESCRIPTOR.CopyToProto(schema)

    def check(message):
        assert not message.reserved_range and not message.reserved_name, message.name
        assert [field.number for field in message.field] == list(
            range(1, len(message.field) + 1)
        ), message.name
        for nested in message.nested_type:
            check(nested)

    for message in schema.message_type:
        check(message)
