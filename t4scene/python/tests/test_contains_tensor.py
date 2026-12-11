"""The tensor walk finds exactly what the plain recursive walk finds, and validation nests cleanly."""

from dataclasses import dataclass, fields, is_dataclass

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from t4scene.data import array_ops
from t4scene.data.array_ops import contains_tensor, is_tensor, validate_snapshot


def _reference(value):
    if is_tensor(value):
        return True
    if isinstance(value, np.ndarray):
        return False
    if is_dataclass(value) and not isinstance(value, type):
        return any(_reference(getattr(value, field.name)) for field in fields(value))
    if isinstance(value, dict):
        return any(_reference(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return any(_reference(item) for item in value)
    return False


@dataclass
class _Inner:
    a: object = None
    b: object = None


@dataclass(slots=True)
class _Outer:
    inner: _Inner
    rows: list
    table: dict
    ids: tuple = ()


def _cases():
    tensor, array = torch.zeros(2), np.zeros(2)
    names = ["a", None, "b"]
    yield 1
    yield "text"
    yield None
    yield tensor
    yield array
    yield np.ma.masked_all(2)
    yield np.float64(1.0)
    yield _Inner
    yield _Inner(tensor)
    yield _Inner(array, names)
    yield _Outer(_Inner(), [], {}, ())
    yield _Outer(_Inner(array), names, {"k": names}, tuple(names))
    yield _Outer(_Inner(), [[names, (1, 2.0, True, b"x")]], {"k": [{"z": (array,)}]})
    yield _Outer(_Inner(), [[names, (1, tensor)]], {})
    yield _Outer(_Inner(), [], {"k": [{"z": (tensor,)}]})
    yield _Outer(_Inner(), [], {}, (tensor,))


@pytest.mark.parametrize("value", list(_cases()))
def test_walk_matches_the_plain_recursive_walk(value):
    assert contains_tensor(value) is _reference(value)


def test_nothing_is_walked_before_torch_is_imported(monkeypatch):
    monkeypatch.delitem(__import__("sys").modules, "torch")
    assert contains_tensor(_Outer(_Inner(), [object()], {})) is False


def test_nested_validators_run_on_a_clean_record_and_the_flag_resets():
    calls = []

    @dataclass
    class Part:
        values: object

        @validate_snapshot
        def validate(self):
            calls.append(isinstance(self.values, np.ndarray))
            if self.values[0] < 0:
                raise ValueError("negative")

    @dataclass
    class Whole:
        part: Part

        @validate_snapshot
        def validate(self):
            self.part.validate()

    Whole(Part(np.ones(1))).validate()
    Whole(Part(torch.ones(1))).validate()
    assert calls == [True, True]
    with pytest.raises(ValueError, match="negative"):
        Whole(Part(torch.full((1,), -1.0))).validate()
    assert array_ops._validating.clean is False
    # A later tensor record is still snapshotted after a failed validation.
    Whole(Part(torch.ones(1))).validate()
    assert calls[-1] is True


def test_mapping_keeps_plain_list_items_and_converts_arrays_inside_lists():
    record = _Outer(
        _Inner(), ["a", None, 1, 2.5, True, b"x"], {"k": [np.ones(1), "s"]}, ("t", torch.ones(1))
    )
    out = array_ops.to_numpy(record)
    assert out.rows == record.rows
    assert out.table["k"][1] == "s" and out.table["k"][0] is not record.table["k"][0]
    assert out.ids[0] == "t" and isinstance(out.ids[1], np.ndarray)
