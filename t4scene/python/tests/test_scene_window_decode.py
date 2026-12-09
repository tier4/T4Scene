"""Decoding a window of a stored Scene equals decoding all of it and slicing."""

import numpy as np
import pytest

from t4scene import T4Scene
from t4scene.data.camera import Camera, Cameras
from t4scene.data.lidar import Lidar
from t4scene.protobuf import t4_scene_pb2 as pb


def stored(scene):
    """The packed Scene with sensor rows, as a reader gets it from a file."""
    rotation = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    count = len(scene.timestamps_ns)
    scene.cameras = [
        None
        if i == 2
        else Cameras(
            {
                name: Camera(
                    name,
                    camera2ego_rotation=rotation,
                    camera2ego_translation=np.array([1.0, side, 2.0]),
                    intrinsics=np.diag([1000.0, 1000.0, 1.0]),
                    distortion=np.zeros(5),
                    timestamp_ns=i * 10 + 3,
                )
                for name, side in (("front", 0.0), ("left", 0.5))
            }
        )
        for i in range(count)
    ]
    scene.lidar = [None if i == 1 else Lidar(timestamp_ns=i * 10 + 1) for i in range(count)]
    scene.validate()
    return pb.T4Scene.FromString(scene.to_proto().SerializeToString())


def wire(scene):
    return scene.to_proto().SerializeToString(deterministic=True)


@pytest.mark.parametrize("rows", [(0, 5), (1, 4), (3, 4), (2, 5), (0, 3)])
def test_window_equals_whole_decode_then_slice(rows, packed_scene):
    message = stored(packed_scene)
    current = rows[1] - 1
    whole = T4Scene.from_proto(message)
    whole.current_index = current
    expected = whole.slice_time(*rows)
    window = T4Scene.from_proto(message, rows=rows, current_index=current)
    assert wire(window) == wire(expected)
    assert window.current_index == expected.current_index
    for group in ("boxes", "polygons"):
        ids = getattr(window.annotations.values, group).track_ids
        assert isinstance(ids, list)
        assert ids == list(getattr(expected.annotations.values, group).track_ids)
    assert [row is None for row in window.cameras] == [row is None for row in expected.cameras]
    assert [row is None for row in window.lidar] == [row is None for row in expected.lidar]


def test_window_keeps_the_stored_current_row_by_default(packed_scene):
    message = stored(packed_scene)
    window = T4Scene.from_proto(message, rows=(2, 5))
    assert window.current_index == message.current_index - 2 == 1


def test_window_does_not_retain_full_numeric_column_buffers(packed_scene):
    packed_scene.ego.velocities_3d = np.ma.array(np.zeros((5, 3)), mask=False)
    packed_scene.ego.velocities_3d.mask[3, 1] = True
    message = stored(packed_scene)
    window = T4Scene.from_proto(message, rows=(3, 4))
    velocities = window.ego.velocities_3d
    assert velocities.tolist() == [[0.0, None, 0.0]]
    for array in (window.timestamps_ns, velocities.data, velocities.mask):
        assert not array.flags.writeable
        base = array
        while isinstance(base, np.ndarray):
            base = base.base
        assert isinstance(base, bytes)
        assert len(base) == array.nbytes


def test_window_decodes_no_sensor_row_outside_it(monkeypatch, packed_scene):
    from t4scene.protobuf import blocks

    message = stored(packed_scene)
    decoded = []
    read_camera = blocks._read_camera

    def counting(value, calibrations):
        decoded.append(value.timestamp_ns)
        return read_camera(value, calibrations)

    monkeypatch.setattr(blocks, "_read_camera", counting)
    T4Scene.from_proto(message, rows=(3, 5))
    assert decoded == [33, 33, 43, 43]


def test_rows_share_one_decoded_calibration(packed_scene):
    scene = T4Scene.from_proto(stored(packed_scene))
    first, last = scene.cameras[0]["front"], scene.cameras[4]["front"]
    assert first is not last and first.timestamp_ns != last.timestamp_ns
    assert first.intrinsics is last.intrinsics
    assert not first.intrinsics.flags.writeable
    assert scene.cameras[0]["left"].camera2ego_translation[1] == 0.5


@pytest.mark.parametrize(
    ("rows", "current"), [((0, 3), None), ((4, 5), 3), ((0, 6), None), ((3, 3), None)]
)
def test_window_must_contain_the_current_row(rows, current, packed_scene):
    with pytest.raises(ValueError):
        T4Scene.from_proto(stored(packed_scene), rows=rows, current_index=current)


def test_current_index_and_model_data_callback_need_a_window(packed_scene):
    message = stored(packed_scene)
    with pytest.raises(ValueError, match="require rows"):
        T4Scene.from_proto(message, current_index=1)
    with pytest.raises(ValueError, match="require rows"):
        T4Scene.from_proto(message, slice_model_data=lambda *args: None)


def test_model_data_callback_cuts_the_payload_to_the_window(packed_scene):
    packed_scene.model_data = {"rows": np.arange(5), "anchor": np.array([3])}
    message = stored(packed_scene)
    with pytest.raises(ValueError, match="slice_model_data"):
        T4Scene.from_proto(message, rows=(0, 5))
    calls = []

    def cut(data, start, stop):
        calls.append((start, stop))
        return {"rows": data["rows"][start:stop], "anchor": data["anchor"] - start}

    window = T4Scene.from_proto(message, rows=(1, 4), current_index=3, slice_model_data=cut)
    assert calls == [(1, 4)]
    assert window.current_index == 2
    whole = T4Scene.from_proto(message)
    whole.current_index = 3
    assert wire(window) == wire(whole.slice_time(1, 4, slice_model_data=cut))
    np.testing.assert_array_equal(window.model_data["rows"], [1, 2, 3])
    dropped = T4Scene.from_proto(message, rows=(1, 4), slice_model_data=lambda *args: None)
    assert dropped.model_data is None


def test_window_validation_covers_the_window_only(packed_scene):
    packed_scene.goal_poses_3d[0] = np.nan
    message = pb.T4Scene.FromString(packed_scene.to_proto(validate=False).SerializeToString())
    with pytest.raises(ValueError):
        T4Scene.from_proto(message)
    T4Scene.from_proto(message, rows=(1, 5))
    with pytest.raises(ValueError):
        T4Scene.from_proto(message, rows=(0, 5))
    T4Scene.from_proto(message, rows=(0, 5), validate=False)


def set_offsets(array, values):
    array.data = np.array(values, dtype="<i8").tobytes()


@pytest.mark.parametrize(
    ("column", "stored", "malformed"),
    [
        # Python would read [-5:-1] from the end of the column and return other rows' boxes.
        (lambda m: m.annotations.box_offsets, [0, 1, 3, 3, 7, 12], [0, 1, 3, -5, -1, 12]),
        (lambda m: m.annotations.box_offsets, [0, 1, 3, 3, 7, 12], [0, 1, 3, 3, 13, 12]),
        (lambda m: m.annotations.box_offsets, [0, 1, 3, 3, 7, 12], [0, 1, 3, 8, 7, 12]),
        (lambda m: m.annotations.polygon_offsets, [0, 1, 2, 2, 3, 4], [0, 1, 2, -2, -1, 4]),
        (
            lambda m: m.annotations.values.polygons.offsets,
            [0, 3, 6, 9, 12],
            [0, 3, -6, -3, 12],
        ),
        (lambda m: m.traffic_lights.group_offsets, [0, 1, 2, 2, 3, 4], [0, 1, 2, -2, -1, 4]),
        (lambda m: m.traffic_lights.values.element_offsets, [0, 2, 4, 6, 8], [0, 2, -4, -2, 8]),
        (lambda m: m.traffic_lights.values.element_offsets, [0, 2, 4, 6, 8], [0, 2, 4, 9, 8]),
    ],
)
@pytest.mark.parametrize("validate", [True, False])
def test_window_rejects_malformed_offsets_it_would_index_with(
    column, stored, malformed, validate, packed_scene
):
    message = pb.T4Scene.FromString(packed_scene.to_proto().SerializeToString())
    assert np.frombuffer(column(message).data, dtype="<i8").tolist() == stored
    set_offsets(column(message), malformed)
    with pytest.raises(ValueError):
        T4Scene.from_proto(message)
    with pytest.raises(ValueError, match="offsets"):
        T4Scene.from_proto(message, rows=(3, 4), current_index=3, validate=validate)
    # The check is local to the window: rows that do not use the bad boundaries still decode.
    T4Scene.from_proto(message, rows=(0, 1), current_index=0, validate=validate)


def test_window_rejects_offsets_of_the_wrong_length(packed_scene):
    message = pb.T4Scene.FromString(packed_scene.to_proto().SerializeToString())
    set_offsets(message.annotations.box_offsets, [0, 1, 3, 3, 7])
    message.annotations.box_offsets.shape[:] = [5]
    with pytest.raises(ValueError, match="one integer boundary per row"):
        T4Scene.from_proto(message, rows=(0, 2), current_index=1, validate=False)


@pytest.mark.parametrize("column", ["box_offsets", "polygon_offsets"])
@pytest.mark.parametrize("end", [0, -1])
@pytest.mark.parametrize("validate", [True, False])
def test_window_at_an_end_of_the_scene_checks_that_end_of_the_column(
    column, end, validate, packed_scene
):
    message = pb.T4Scene.FromString(packed_scene.to_proto().SerializeToString())
    offsets = getattr(message.annotations, column)
    values = np.frombuffer(offsets.data, dtype="<i8").copy()
    values[end] += 1 if end == 0 else -1
    set_offsets(offsets, values)
    with pytest.raises(ValueError):
        T4Scene.from_proto(message)
    with pytest.raises(ValueError, match="offsets"):
        T4Scene.from_proto(message, rows=(0, 5), validate=validate)
    # A window away from that end does not read the bad boundary.
    rows = (2, 5) if end == 0 else (0, 3)
    T4Scene.from_proto(message, rows=rows, current_index=2, validate=validate)


def test_window_rows_may_be_small_numpy_integers(packed_scene):
    message = stored(packed_scene)
    rows = (np.int8(3), np.int8(5))
    window = T4Scene.from_proto(message, rows=rows, current_index=np.int8(4))
    whole = T4Scene.from_proto(message)
    whole.current_index = 4
    assert wire(window) == wire(whole.slice_time(*rows))


def test_window_rows_must_be_integers_in_bounds(packed_scene):
    message = pb.T4Scene.FromString(packed_scene.to_proto().SerializeToString())
    with pytest.raises(TypeError):
        T4Scene.from_proto(message, rows=(False, True), current_index=0)
    with pytest.raises(ValueError):
        T4Scene.from_proto(message, rows=(-2, 4), current_index=3)
