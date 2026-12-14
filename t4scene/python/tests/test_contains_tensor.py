"""The tensor walk finds a tensor wherever a record holds one, and validation nests cleanly."""

from dataclasses import dataclass

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from t4scene.data import array_ops
from t4scene.data.array_ops import contains_tensor, validate_snapshot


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
    yield 1, False
    yield "text", False
    yield None, False
    yield tensor, True
    yield array, False
    yield np.ma.masked_all(2), False
    yield np.float64(1.0), False
    yield _Inner, False
    yield _Inner(tensor), True
    yield _Inner(array, names), False
    yield _Outer(_Inner(), [], {}, ()), False
    yield _Outer(_Inner(array), names, {"k": names}, tuple(names)), False
    yield _Outer(_Inner(), [[names, (1, 2.0, True, b"x")]], {"k": [{"z": (array,)}]}), False
    yield _Outer(_Inner(), [[names, (1, tensor)]], {}), True
    yield _Outer(_Inner(), [], {"k": [{"z": (tensor,)}]}), True
    yield _Outer(_Inner(), [], {}, (tensor,)), True


@pytest.mark.parametrize(("value", "expected"), list(_cases()))
def test_walk_finds_a_tensor_wherever_it_is(value, expected):
    assert contains_tensor(value) is expected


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
    assert array_ops._validating.clean is None
    # A later tensor record is still snapshotted after a failed validation.
    Whole(Part(torch.ones(1))).validate()
    assert calls[-1] is True


def test_mapping_keeps_plain_list_items_and_converts_arrays_inside_lists():
    record = _Outer(
        _Inner(),
        ["a", None, 1, 2.5, True, b"x"],
        {"k": [np.ones(1), "s"], "n": 3, "t": torch.ones(1)},
        ("t", torch.ones(1)),
    )
    out = array_ops.to_numpy(record)
    assert out.rows == record.rows
    assert out.table["k"][1] == "s" and out.table["k"][0] is not record.table["k"][0]
    assert out.ids[0] == "t" and isinstance(out.ids[1], np.ndarray)
    assert out.table["n"] == 3 and isinstance(out.table["t"], np.ndarray)


def test_a_nested_validator_on_another_record_still_snapshots_it():
    """A validator whose own record is tensor-free and that validates a separate record holding a
    tensor: the nested validator gets that record's detached NumPy view, as on its own."""
    seen = []

    @dataclass
    class Other:
        values: object

        @validate_snapshot
        def validate(self):
            seen.append(type(self.values))

    other = Other(torch.ones(1, requires_grad=True))

    @dataclass
    class Outer:
        values: object

        @validate_snapshot
        def validate(self):
            other.validate()

    other.validate()
    Outer(np.ones(1)).validate()
    assert seen == [np.ndarray, np.ndarray]
    assert array_ops._validating.clean is None
