"""Independent data computation and explicit Protobuf snapshots through T4Scene."""

import numpy as np
import pytest

from t4scene import T4Scene
from t4scene.data.array_ops import to_numpy
from t4scene.data.ego import EgoSequence
from t4scene.data.objects import Objects, ObjectSequence, BoxObjects
from t4scene.data.route import RouteData, RouteSegment, RouteSequence
from t4scene.data.scene import SceneMetadata

BASE = 1_700_000_000_000_000_123


def sample():
    first = Objects(
        boxes=BoxObjects(
            positions=np.ma.array([[1.0, 2.0, 0.0]], mask=[[False, False, True]]),
            dimensions=np.ma.array([[2.0, 4.0, 0.0]], mask=[[False, False, True]]),
            track_ids=["object-a"],
        ),
        timestamp_ns=BASE - 5,
    )
    last = Objects(
        boxes=BoxObjects(positions=np.array([[4.0, 5.0, 6.0]]), track_ids=["object-a"]),
        timestamp_ns=BASE + 195,
    )
    route = RouteData(
        [RouteSegment(np.array([41, 42], dtype=np.int64), 41)],
        timestamp_ns=BASE - 20,
    )
    return T4Scene(
        SceneMetadata("independent-python", "recording"),
        BASE + np.array([0, 100, 200], dtype=np.int64),
        1,
        object_annotations=ObjectSequence.from_frames([first, None, last]),
        routes=RouteSequence.from_samples([route, None, route]),
    )


def test_numpy_compute_roundtrip_preserves_masks_clocks_routes_and_snapshot_ownership():
    from t4scene.protobuf import t4_scene_pb2 as pb

    original = sample()
    original.validate()
    # Public objects participate directly in NumPy computation before exchange.
    original.object_annotations.values.boxes.positions[:, :2] += np.array([10.0, -2.0])
    positions_before = original.object_annotations.values.boxes.positions.copy()
    masks_before = np.ma.getmaskarray(positions_before).copy()
    wire = original.to_proto()
    restored = T4Scene.from_proto(pb.T4Scene.FromString(wire.SerializeToString()))
    restored.validate()

    np.testing.assert_array_equal(restored.timestamps_ns, original.timestamps_ns)
    assert restored.timestamps_ns.dtype == np.int64
    assert restored.current_index == 1
    assert restored.scene_metadata == original.scene_metadata
    np.testing.assert_array_equal(restored.object_annotations.available, [True, False, True])
    np.testing.assert_array_equal(restored.object_annotations.box_offsets, [0, 1, 1, 2])
    np.testing.assert_array_equal(
        restored.object_annotations.values.boxes.positions.data, positions_before.data
    )
    np.testing.assert_array_equal(
        np.ma.getmaskarray(restored.object_annotations.values.boxes.positions), masks_before
    )
    assert restored.frame_at(0).annotations.timestamp_ns == BASE - 5
    assert restored.frame_at(1).annotations is None
    assert restored.frame_at(2).annotations.timestamp_ns == BASE + 195
    assert restored.routes.indices.tolist() == [0, -1, 0]
    assert restored.routes[0] is restored.routes[2]
    assert restored.routes[1] is None
    assert restored.routes[2].timestamp_ns == BASE - 20
    assert restored.routes[2].lane_ids == (41, 42)

    # Encoding does not alter the computational object, and later computation
    # on either data object cannot change an already serialized snapshot.
    np.testing.assert_array_equal(
        original.object_annotations.values.boxes.positions.data, positions_before.data
    )
    computed = to_numpy(restored)
    computed.object_annotations.values.boxes.positions[:, 0] *= 2
    updated_wire = computed.to_proto()
    np.testing.assert_array_equal(
        original.object_annotations.values.boxes.positions[:, 0], [11.0, 14.0]
    )
    restored_again = to_numpy(T4Scene.from_proto(updated_wire))
    np.testing.assert_array_equal(
        restored_again.object_annotations.values.boxes.positions[:, 0], [22.0, 28.0]
    )
    restored_again.object_annotations.values.boxes.positions[0, 0] = 999
    assert T4Scene.from_proto(updated_wire).object_annotations.values.boxes.positions[0, 0] == 22
    assert T4Scene.from_proto(wire).object_annotations.values.boxes.positions[0, 0] == 11


def test_validation_switch_matches_existing_codec_without_weakening_wire_checks():
    from t4scene.protobuf import from_proto, to_proto

    invalid = T4Scene(SceneMetadata("invalid-time-grid"), np.array([20, 10]), 0)
    with pytest.raises(ValueError, match="increase"):
        invalid.to_proto()
    wire = invalid.to_proto(validate=False)
    assert wire == to_proto(invalid, validate=False)
    with pytest.raises(ValueError, match="increase"):
        T4Scene.from_proto(wire)
    restored = T4Scene.from_proto(wire, validate=False)
    np.testing.assert_array_equal(
        restored.timestamps_ns, from_proto(wire, validate=False).timestamps_ns
    )
    wire.ClearField("timestamps_ns")
    with pytest.raises(ValueError, match="timestamps_ns"):
        T4Scene.from_proto(wire, validate=False)


def test_tensor_snapshot_retains_the_original_computation_graph():
    torch = pytest.importorskip("torch")
    from t4scene.data.array_ops import to_torch

    scene = to_torch(sample())
    values = torch.tensor(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float64, requires_grad=True
    )
    scene.object_annotations.values.boxes.positions = values * 2
    tensor_before = scene.object_annotations.values.boxes.positions
    wire = scene.to_proto()
    assert scene.object_annotations.values.boxes.positions is tensor_before
    assert tensor_before.requires_grad and tensor_before.grad_fn is not None
    restored = T4Scene.from_proto(wire)
    assert isinstance(restored.timestamps_ns, np.ndarray)
    assert isinstance(restored.object_annotations.values.boxes.positions, np.ndarray)
    scene.object_annotations.values.boxes.positions.sum().backward()
    torch.testing.assert_close(values.grad, torch.full_like(values, 2))
    with torch.no_grad():
        scene.object_annotations.values.boxes.positions[0, 0] = 123
    assert restored.object_annotations.values.boxes.positions[0, 0] == 2
    assert T4Scene.from_proto(wire).object_annotations.values.boxes.positions[0, 0] == 2


def test_float16_transforms_validate_and_round_trip():
    pose = np.eye(4, dtype=np.float16)
    scene = T4Scene(
        SceneMetadata("half-precision"),
        np.array([0], dtype=np.int64),
        0,
        global_origin_3d=pose,
        goal_poses_3d=pose[None],
        ego=EgoSequence(poses_3d=pose[None]),
    )
    restored = T4Scene.from_proto(scene.to_proto())
    np.testing.assert_array_equal(restored.global_origin_3d, pose)
    np.testing.assert_array_equal(restored.goal_poses_3d, pose[None])
    np.testing.assert_array_equal(restored.ego.poses_3d, pose[None])
    assert scene.global_origin_3d.dtype == np.float16


def test_scene_planar_origin_is_a_derived_projection_of_the_wire_transform():
    scene = T4Scene(SceneMetadata("registration"), np.array([0]), 0)
    assert scene.global_origin is None
    assert not hasattr(scene.current_frame, "global_origin")
    yaw, pitch = 0.7, 0.6
    c, s = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    matrix = np.array(
        [
            [c * cp, -s, c * sp, 10.0],
            [s * cp, c, s * sp, 20.0],
            [-sp, 0.0, cp, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    scene.global_origin_3d = matrix
    expected = np.array([10.0, 20.0, yaw])
    np.testing.assert_allclose(scene.global_origin, expected)
    with pytest.raises(AttributeError):
        scene.global_origin = expected
    derived = scene.global_origin
    derived[0] = 0.0
    np.testing.assert_allclose(scene.global_origin, expected)
    message = scene.to_proto()
    assert "global_origin" not in message.DESCRIPTOR.fields_by_name
    restored = T4Scene.from_proto(message)
    np.testing.assert_array_equal(restored.global_origin_3d, matrix)
    np.testing.assert_allclose(restored.global_origin, expected)


def test_half_precision_planar_origin_matches_wire_round_trip():
    matrix = np.eye(4, dtype=np.float16)
    matrix[:2, :2] = [[-0.64501953125, 0.76416015625], [-0.76416015625, -0.64501953125]]
    matrix[:3, 3] = (10, 20, 3)
    scene = T4Scene(SceneMetadata("half-registration"), np.array([0]), 0, global_origin_3d=matrix)

    restored = T4Scene.from_proto(scene.to_proto())
    origin = scene.global_origin
    np.testing.assert_allclose(origin, restored.global_origin, atol=3e-7, rtol=0)
    assert origin[2] == pytest.approx(np.arctan2(float(matrix[1, 0]), float(matrix[0, 0])))


@pytest.mark.parametrize(
    "route",
    [
        RouteData([RouteSegment((1,), 1)], timestamp_ns=1.5),
        RouteData([RouteSegment((True,), 1)]),
        RouteData([RouteSegment((1,), True)]),
        RouteData([RouteSegment((1,), 1.5)]),
    ],
)
def test_unchecked_route_encoding_still_rejects_invalid_scalar_types(route):
    scene = T4Scene(
        SceneMetadata("route"),
        np.array([0], dtype=np.int64),
        0,
        routes=RouteSequence([route], np.array([0], dtype=np.int64)),
    )
    with pytest.raises(ValueError, match="integer"):
        scene.to_proto(validate=False)


def test_complex_rotation_is_rejected_before_computation():
    pose = np.eye(4, dtype=np.complex128)
    pose[0, 0] += 1j
    scene = T4Scene(SceneMetadata("pose"), np.array([0]), 0, global_origin_3d=pose)
    with pytest.raises(ValueError, match="real numeric"):
        scene.validate()


def test_numeric_writer_keeps_camera_image_dtype_checks():
    from t4scene.protobuf import t4_scene_pb2
    from t4scene.protobuf.arrays import write_numeric

    wire = t4_scene_pb2.Camera()
    image = np.array([[[17, 0, 255]]], dtype=np.int32)
    with pytest.raises(ValueError, match="Camera.image.*uint8"):
        write_numeric(wire, "image", image)
    write_numeric(wire, "image", image.astype(np.uint8))
    assert wire.image.dtype == wire.image.UINT8
