"""Model values use the same Array backends and explicit wire boundary."""

import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene
from t4scene.data.model_data import validate_model_data
from t4scene.protobuf.model_data import model_data_from_proto, model_data_to_proto


def test_numpy_model_values_preserve_masks_scalars_empty_arrays_and_byte_order():
    data = {
        "name": "features-v1",
        "scalar": np.array(7, dtype=np.int64),
        "empty": np.empty((0, 3), dtype=np.float16),
        "values": np.ma.array([0.0, np.nan], mask=[False, True]),
        "big_endian": np.array([1.25, -2.5], dtype=">f4"),
    }
    validate_model_data(data)
    restored = model_data_from_proto(model_data_to_proto(data))
    assert restored["name"] == data["name"]
    assert restored["scalar"].shape == () and restored["scalar"] == 7
    assert restored["empty"].shape == (0, 3)
    np.testing.assert_array_equal(restored["values"].mask, [False, True])
    assert restored["values"][0] == 0
    np.testing.assert_array_equal(restored["big_endian"], data["big_endian"])


@pytest.mark.parametrize(
    "value", [1.0, [1.0], {}, np.array(["text"]), np.array([1 + 2j]), np.array([object()])]
)
def test_unsupported_values_are_rejected_by_direct_and_scene_entry_points(value):
    data = {"bad": value}
    scene = T4Scene(SceneMetadata("invalid"), np.array([0]), 0, model_data=data)
    for check in [
        lambda: validate_model_data(data),
        scene.validate,
        lambda: model_data_to_proto(data),
        scene.to_proto,
        lambda: scene.to_proto(validate=False),
    ]:
        with pytest.raises(ValueError):
            check()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tensor_model_values_validate_and_snapshot_without_changing_the_graph(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    leaf = torch.arange(12, dtype=torch.float64, device=device, requires_grad=True)
    values = (leaf * 2).reshape(3, 4).T  # Non-contiguous, differentiable values.
    data = {
        "latent": values,
        "format": "v1",
        "scalar": torch.tensor(3, device=device),
        "empty": torch.empty((0, 2), device=device),
        "mask": np.ma.array([0.0, 1.0], mask=[False, True]),
    }
    scene = T4Scene(SceneMetadata("tensor-model-values"), np.array([0]), 0, model_data=data)
    validate_model_data(data)
    scene.validate()
    direct = model_data_to_proto(data)
    for validate in [True, False]:
        wire = scene.to_proto(validate=validate)
        assert wire.model_data.SerializeToString(deterministic=True) == direct.SerializeToString(
            deterministic=True
        )
    restored = model_data_from_proto(direct)
    np.testing.assert_array_equal(restored["latent"], values.detach().cpu().numpy())
    np.testing.assert_array_equal(restored["mask"].mask, [False, True])
    assert restored["scalar"].shape == () and restored["empty"].shape == (0, 2)
    assert scene.model_data is data and data["latent"] is values
    assert values.requires_grad and values.grad_fn is not None and values.device.type == device
    values.sum().backward()
    torch.testing.assert_close(leaf.grad, torch.full_like(leaf, 2))
    with torch.no_grad():
        values[0, 0] = 123
    assert restored["latent"][0, 0] == 0


def test_tensor_validation_only_reads_metadata(monkeypatch):
    torch = pytest.importorskip("torch")
    data = {"latent": torch.ones(3, requires_grad=True)}

    def forbidden(*args, **kwargs):
        raise AssertionError("model value validation must not copy or detach tensors")

    with monkeypatch.context() as patch:
        for name in ["cpu", "numpy", "detach", "to"]:
            patch.setattr(torch.Tensor, name, forbidden)
        validate_model_data(data)


def test_bfloat16_model_values_have_an_explicit_float32_wire_snapshot():
    torch = pytest.importorskip("torch")
    value = torch.tensor([1.25, -2.5], dtype=torch.bfloat16, requires_grad=True)
    scene = T4Scene(SceneMetadata("bfloat"), np.array([0]), 0, model_data={"x": value})
    validate_model_data(scene.model_data)
    scene.validate()
    direct = model_data_from_proto(model_data_to_proto(scene.model_data))
    restored = T4Scene.from_proto(scene.to_proto())
    assert direct["x"].dtype == restored.model_data["x"].dtype == np.dtype("float32")
    np.testing.assert_array_equal(restored.model_data["x"], [1.25, -2.5])
    assert value.dtype == torch.bfloat16 and value.requires_grad


@pytest.mark.parametrize("kind", ["complex", "sparse", "meta", "quantized", "float8"])
def test_unsupported_tensor_storage_is_rejected_consistently(kind):
    torch = pytest.importorskip("torch")
    if kind == "complex":
        value = torch.ones(2, dtype=torch.complex64)
    elif kind == "sparse":
        value = torch.ones(2).to_sparse()
    elif kind == "meta":
        value = torch.empty(2, device="meta")
    elif kind == "quantized":
        value = torch.quantize_per_tensor(torch.ones(2), 0.1, 0, torch.qint8)
    else:
        dtype = getattr(torch, "float8_e4m3fn", None)
        if dtype is None:
            pytest.skip("Float8 is unavailable in this Torch version")
        value = torch.empty(2, dtype=dtype)
    data = {"bad": value}
    scene = T4Scene(SceneMetadata("invalid-tensor"), np.array([0]), 0, model_data=data)
    for check in [
        lambda: validate_model_data(data),
        scene.validate,
        lambda: model_data_to_proto(data),
        scene.to_proto,
        lambda: scene.to_proto(validate=False),
    ]:
        with pytest.raises(ValueError):
            check()


def test_boolean_payload_and_mask_use_zero_or_one_on_the_wire():
    values = np.frombuffer(bytes([255, 0, 127]), dtype=np.bool_)
    mask = np.frombuffer(bytes([0, 255, 0]), dtype=np.bool_)
    original = {"flags": values, "masked": np.ma.array(values, mask=mask)}
    message = model_data_to_proto(original)
    assert message.entries["flags"].tensor.data == bytes([1, 0, 1])
    assert message.entries["masked"].tensor.mask == bytes([0, 1, 0])
    restored = model_data_from_proto(message)
    np.testing.assert_array_equal(restored["flags"], [True, False, True])
    np.testing.assert_array_equal(restored["masked"].mask, mask)
