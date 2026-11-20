"""Portable model-owned dictionary encoding, without model schema dispatch."""

from t4scene.data.model_data import ModelData, validate_model_data
from t4scene.data.array_ops import contains_tensor, to_numpy

from ._generated import t4scene_exchange_pb2 as pb
from .arrays import array_from_proto, array_to_proto


def model_data_to_proto(data: ModelData) -> pb.ModelData:
    """Encode a value snapshot without changing live arrays or tensor graphs."""
    validate_model_data(data)
    if contains_tensor(data):
        data = to_numpy(data, detach=True, copy_arrays=False)
    result = pb.ModelData()
    for key, value in data.items():
        if isinstance(value, str):
            result.entries[key].text = value
        else:
            result.entries[key].tensor.CopyFrom(array_to_proto(value))
    return result


def model_data_from_proto(message: pb.ModelData) -> ModelData:
    result: ModelData = {}
    for key, value in message.entries.items():
        kind = value.WhichOneof("value")
        if kind == "text":
            result[key] = value.text
        elif kind == "tensor":
            result[key] = array_from_proto(value.tensor)
        else:
            raise ValueError(f"model_data[{key!r}] has no supported value")
    return result
