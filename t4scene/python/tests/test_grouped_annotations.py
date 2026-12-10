"""Geometry-specific object storage, identity, and nested ragged round trips."""

import numpy as np
import pytest

from t4scene.data.frame import T4Frame
from t4scene.data.objects import (
    Objects,
    ObjectSequence,
    BoxObjects,
    CylinderObjects,
    PolygonObjects,
)
from t4scene.data.scene import SceneMetadata, T4Scene


def polygon(track_id="poly"):
    return PolygonObjects(
        positions=np.array([[10.0, 20.0, 3.0]]),
        track_ids=[track_id],
        vertices=np.array([[10.0, 20.0], [14.0, 20.0], [10.0, 22.0]]),
        offsets=np.array([0, 3]),
        footprint_available=np.array([True]),
        heights=np.array([2.0]),
        velocities=np.array([[1.0, 2.0]]),
    )


def mixed():
    return Objects(
        boxes=BoxObjects(
            np.array([[1.0, 2.0, 0.0]]), dimensions=np.array([[2.0, 4.0, 1.0]]), track_ids=["box"]
        ),
        cylinders=CylinderObjects(
            np.array([[3.0, 4.0, 0.0]]),
            dimensions=np.array([[0.9, 0.6, 1.8]]),
            track_ids=["cylinder"],
        ),
        polygons=polygon(),
        timestamp_ns=100,
    )


@pytest.mark.parametrize("frames", [list, iter])
def test_mixed_groups_pack_independently_and_identity_can_change_shape(frames):
    first = mixed()
    # The same identity may change geometry between observations.
    last = Objects(
        cylinders=CylinderObjects(np.array([[12.0, 24.0, 3.0]]), track_ids=["poly"]),
        timestamp_ns=130,
    )
    sequence = ObjectSequence.from_frames(frames([first, None, Objects(), last]))
    sequence.validate(4)
    np.testing.assert_array_equal(sequence.box_offsets, [0, 1, 1, 1, 1])
    np.testing.assert_array_equal(sequence.cylinder_offsets, [0, 1, 1, 1, 2])
    np.testing.assert_array_equal(sequence.polygon_offsets, [0, 1, 1, 1, 1])
    assert sequence.at(1) is None
    assert len(sequence.at(2)) == 0
    assert first.get_by_id("poly")[0] == "polygons"
    assert sequence.at(3).get_by_id("poly")[0] == "cylinders"
    assert first.get_by_id("absent") is None
    assert len(list(first.iter_objects())) == 3
    assert np.shares_memory(sequence.at(0).polygons.vertices, sequence.values.polygons.vertices)
    assert np.shares_memory(sequence.at(0).boxes.positions, sequence.values.boxes.positions)


def test_mixed_scene_and_camera_protobuf_roundtrip():
    pytest.importorskip("google.protobuf")
    from t4scene.data.camera import Camera, Cameras
    from t4scene.protobuf.scene import from_proto, to_proto

    batch = mixed()
    frames = [
        T4Frame(i, 100 + i * 10, annotations=value)
        for i, value in enumerate([batch, None, Objects(), Objects(polygons=polygon("next"))])
    ]
    frames[0].cameras = Cameras({"front": Camera("front", annotations=batch)})
    scene = T4Scene.from_frames(SceneMetadata("mixed"), frames)
    restored = from_proto(to_proto(scene))
    restored.validate()
    assert restored.frame_at(1).annotations is None
    assert len(restored.frame_at(2).annotations) == 0
    for value in (restored.frame_at(0).annotations, restored.cameras[0]["front"].annotations):
        np.testing.assert_array_equal(value.polygons.vertices, batch.polygons.vertices)
        np.testing.assert_array_equal(value.cylinders.dimensions, [[0.9, 0.6, 1.8]])
        assert value.timestamp_ns == 100
    np.testing.assert_array_equal(restored.frame_at(3).annotations.polygons.offsets, [0, 3])
    # Packed polygons have two object rings, independently of time offsets.
    np.testing.assert_array_equal(restored.annotations.values.polygons.offsets, [0, 3, 6])


def test_missing_polygon_geometry_keeps_identity_and_partial_height():
    missing = PolygonObjects(np.zeros((1, 3)), track_ids=["missing"], heights=np.ma.masked_all(1))
    sequence = ObjectSequence.from_frames([Objects(polygons=missing), Objects(polygons=polygon())])
    sequence.validate(2)
    first = sequence.at(0).polygons
    assert first.track_ids == ("missing",)
    assert not first.footprint_available[0]
    assert len(first.vertices) == 0
    assert np.ma.getmaskarray(first.heights)[0]
    subset = sequence.values.polygons.take([1, 0])
    subset.validate()
    np.testing.assert_array_equal(subset.offsets, [0, 3, 3])
    assert subset.track_ids == ("poly", "missing")


@pytest.mark.parametrize("where", ["within", "across"])
def test_duplicate_known_ids_rejected_within_batch_but_not_across_time(where):
    boxes = BoxObjects(
        np.zeros((2 if where == "within" else 1, 3)),
        track_ids=["same"] * (2 if where == "within" else 1),
    )
    batch = Objects(boxes=boxes, polygons=polygon("same") if where == "across" else None)
    with pytest.raises(ValueError, match="unique"):
        batch.validate()
    with pytest.raises(ValueError, match="unique"):
        ObjectSequence.from_frames([batch])
    good = Objects(polygons=polygon())
    ObjectSequence.from_frames([good, good]).validate(2)


def test_trusted_packing_does_not_disable_explicit_sequence_validation():
    batch = Objects(boxes=BoxObjects(np.zeros((2, 3)), track_ids=["same", "same"]))
    sequence = ObjectSequence.from_frames([batch], validate=False)
    with pytest.raises(ValueError, match="unique"):
        sequence.validate(1)


@pytest.mark.parametrize(
    "vertices",
    [
        [[0, 0], [0, 1], [1, 0]],  # Clockwise.
        [[0, 0], [1, 1], [0, 1], [1, 0]],  # Self intersection.
        [[0, 0], [1, 0], [0, 1], [0, 0]],  # Duplicate closing vertex.
        [[0, 0], [1, 0]],
        [[0, 0], [float("nan"), 0], [0, 1]],
    ],
)
def test_invalid_rings_rejected(vertices):
    group = polygon()
    group.vertices = np.array(vertices, dtype=float)
    group.offsets = np.array([0, len(vertices)])
    with pytest.raises(ValueError, match="polygon"):
        group.validate()


SQUARE = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


def polygons(rings, available):
    """A group of one polygon per ring; an unavailable ring keeps the vertices it is given."""
    count = len(rings)
    return PolygonObjects(
        positions=np.zeros((count, 3)),
        track_ids=[f"p{i}" for i in range(count)],
        vertices=np.array([v for ring in rings for v in ring], dtype=float).reshape(-1, 2),
        offsets=np.cumsum([0, *map(len, rings)]),
        footprint_available=np.array(available),
        heights=np.ones(count),
        velocities=np.zeros((count, 2)),
    )


@pytest.mark.parametrize(
    ("rings", "available", "message"),
    [
        # A valid ring, then one with too few vertices, then a clockwise one.
        ([SQUARE, [[0, 0], [1, 0]], SQUARE[::-1]], [True] * 3, "three distinct vertices"),
        # A clockwise ring before a repeated vertex.
        ([SQUARE[::-1], [*SQUARE, [0, 0]]], [True] * 2, "counterclockwise"),
        # An unavailable footprint with vertices before a collinear ring.
        ([SQUARE, [[0, 0], [1, 0], [2, 0]]], [False, True], "no vertices"),
        # A collinear ring has no area.
        ([SQUARE, [[0, 0], [1, 0], [2, 0]]], [True, True], "positive area"),
    ],
)
def test_the_first_broken_polygon_names_the_first_rule_it_breaks(rings, available, message):
    with pytest.raises(ValueError, match=message):
        polygons(rings, available).validate()
    polygons([SQUARE, SQUARE, []], [True, True, False]).validate()


def test_unsigned_offsets_are_accepted_and_complex_vertices_refused():
    group = polygons([SQUARE], [True])
    group.offsets = np.array([0, 4], dtype=np.uint64)
    group.validate()
    group.vertices = np.array(SQUARE, dtype=complex)
    with pytest.raises(ValueError, match="real coordinates"):
        group.validate()


def test_concave_ring_supported_and_unavailable_footprint_requires_no_vertices():
    group = polygon()
    group.vertices = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.0], [2.0, 2.0], [0.0, 2.0]])
    group.offsets = np.array([0, 5])
    group.validate()
    group.footprint_available[0] = False
    with pytest.raises(ValueError, match="no vertices"):
        group.validate()


def test_malformed_sequence_offsets_and_cross_group_ids_are_rejected_on_decode():
    pytest.importorskip("google.protobuf")
    from t4scene.protobuf.scene import from_proto, to_proto

    scene = T4Scene.from_frames(SceneMetadata("bad"), [T4Frame(0, 100, annotations=mixed())])
    wire = to_proto(scene)
    wire.annotations.ClearField("polygon_offsets")
    with pytest.raises(ValueError, match="requires time offsets"):
        from_proto(wire)
    wire = to_proto(scene)
    wire.annotations.values.polygons.track_ids.values[0].value = "box"
    with pytest.raises(ValueError, match="unique"):
        from_proto(wire)


def test_empty_batch_protobuf_roundtrip():
    pytest.importorskip("google.protobuf")
    from t4scene.protobuf.scene import from_proto, to_proto

    scene = T4Scene.from_frames(
        SceneMetadata("empty"), [T4Frame(0, 100, annotations=Objects(timestamp_ns=99))]
    )
    restored = from_proto(to_proto(scene)).current_frame.annotations
    assert restored is not None and len(restored) == 0
    assert restored.timestamp_ns == 99


def test_empty_geometry_selection():
    empty = polygon().take([])
    empty.validate()
    assert len(empty) == 0
    np.testing.assert_array_equal(empty.offsets, [0])
