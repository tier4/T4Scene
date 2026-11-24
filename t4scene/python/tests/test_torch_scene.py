"""Public model boundaries preserve tensor gradients without changing NumPy records."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from t4scene.data.array_ops import detach, to_numpy, to_torch
from t4scene.data.ego import EgoSequence, EgoStatus, planar_pose_3d
from t4scene.data.frame import T4Frame
from t4scene.data.lidar import Lidar
from t4scene.data.map import MapReference, map_to_scene
from t4scene.data.objects import Annotations, BoxAnnotations, PolygonAnnotations
from t4scene.data.scene import SceneMetadata, T4Scene

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _ego_pose_matrices(poses):
    # These synthetic records explicitly assume a known zero height.
    result = torch.eye(4, dtype=poses.dtype, device=poses.device).repeat(len(poses), 1, 1)
    result[:, :2, 3] = poses[:, :2]
    c, sn = torch.cos(poses[:, 2]), torch.sin(poses[:, 2])
    result[:, 0, 0], result[:, 1, 1] = c, c
    result[:, 1, 0], result[:, 0, 1] = sn, -sn
    return result


def test_map_conversions_keep_independent_wrappers_without_serializing(monkeypatch):
    def unexpected_serialization(self):
        raise AssertionError("array conversion must not serialize the map reference")

    from t4scene.protobuf import maps

    monkeypatch.setattr(maps, "map_to_proto", unexpected_serialization)
    original = T4Scene(
        SceneMetadata("map"),
        np.arange(2, dtype=np.int64),
        0,
        map=MapReference(
            "a" * 64,
            scope="full",
            has_elevation=True,
            map_id="shared-map",
            global_origin=np.array([0.0, 0.0, 0.0]),
        ),
        model_data={"opaque": np.ones(2)},
    )
    first = to_torch(original, dtype=torch.float32)
    second = to_torch(original, dtype=torch.float64)
    assert first.map is not second.map and first.map is not original.map
    assert first.map.global_origin.dtype == torch.float32
    assert second.map.global_origin.dtype == torch.float64
    assert first.model_data is not original.model_data
    assert second.model_data is not original.model_data
    assert first.model_data is not second.model_data
    assert first.model_data["opaque"].dtype == torch.float32
    assert second.model_data["opaque"].dtype == torch.float64
    np.testing.assert_array_equal(original.model_data["opaque"], np.ones(2))

    left, right = to_numpy(original), to_numpy(original)
    left.map.global_origin[0] = 123
    assert right.map.global_origin[0] == original.map.global_origin[0] == 0

    origin = torch.tensor([0.0, 0.0, 0.7], requires_grad=True)
    first.map.global_origin = origin * 2
    detached = detach(first)
    assert first.map.global_origin.requires_grad
    assert not detached.map.global_origin.requires_grad
    first.map.global_origin.sum().backward()
    torch.testing.assert_close(origin.grad, torch.full_like(origin, 2))
    for scene in (first, second, left, right, detached):
        assert scene.map.sha256 == "a" * 64
        assert scene.map.map_id == "shared-map"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_scene_conversion_preserves_valid_geometry(device, dtype):
    yaw = 0.7
    local = planar_pose_3d(np.array([1.0, 2.0, yaw]))
    local = np.ma.filled(local, 0.0)
    world = local.copy()
    world[1, 3] = 4_500_000.25
    map_pose = world.copy()
    map_pose[1, 3] += 0.25
    quaternion = np.array([[0, 0, np.sin(yaw), np.cos(yaw)]])
    footprint = np.array([[2000, 0], [2000.25, 0], [2000.25, 0.25], [2000, 0.25]])
    frame = T4Frame(
        0,
        0,
        global_origin_3d=world,
        goal_pose_3d=local,
        ego_status=EgoStatus(ego_pose_3d=local),
        map=MapReference(
            "a" * 64,
            scope="full",
            has_elevation=True,
            global_origin=np.array([1, 4_500_000.5, yaw]),
            global_origin_3d=map_pose,
        ),
        annotations=Annotations(
            polygons=PolygonAnnotations(
                positions=np.array([[2000.125, 0.125, 0]]),
                orientations=quaternion,
                vertices=footprint,
                offsets=np.array([0, 4]),
                footprint_available=np.array([True]),
            )
        ),
        model_data={"goal_poses_3d": np.array([0.25])},
    )
    frame.validate()
    to_torch(frame, device=device, dtype=dtype).validate()
    scene = T4Scene.from_frames(SceneMetadata("half-precision"), [frame])
    converted = to_torch(scene, device=device, dtype=dtype)
    assert converted.model_data["goal_poses_3d"].dtype == dtype
    assert converted.map.global_origin.dtype == torch.float64
    assert converted.global_origin_3d.device.type == device
    np.testing.assert_allclose(
        map_to_scene(converted).cpu().numpy(), map_to_scene(scene), atol=1e-12
    )

    restored = T4Scene.from_proto(converted.to_proto())
    np.testing.assert_array_equal(restored.global_origin_3d, world)
    np.testing.assert_array_equal(restored.ego.poses_3d[0], local)
    np.testing.assert_array_equal(restored.goal_poses_3d[0], local)
    np.testing.assert_array_equal(restored.annotations.values.polygons.orientations, quaternion)
    np.testing.assert_array_equal(restored.annotations.values.polygons.vertices, footprint)


@pytest.mark.parametrize("device", DEVICES)
def test_model_arrays_follow_conversion_policies_without_detaching_graphs(device):
    leaf = torch.tensor([1.0, 2.0], dtype=torch.float64, device=device, requires_grad=True)
    masked = np.ma.array([3.0, 4.0], mask=[False, True])
    payload = {
        "scores": leaf * 2,
        "ids": np.array([7, 8], dtype=np.int64),
        "masked": masked,
        "scalar": np.array(0.25, dtype=np.float64),
        "empty": np.empty((0, 2), dtype=np.float64),
        "format": "consumer-owned-v1",
    }
    original = T4Scene(SceneMetadata("model-arrays"), np.array([100]), 0, model_data=payload)
    converted = to_torch(original, device=device, dtype=torch.float32)
    result = converted.model_data
    assert result is not payload
    assert result["scores"].dtype == torch.float32
    assert result["scores"].device.type == device
    assert result["scores"].requires_grad
    assert result["ids"].dtype == torch.int64 and result["ids"].device.type == device
    assert result["masked"] is masked
    assert result["scalar"].shape == () and result["scalar"].dtype == torch.float32
    assert result["empty"].shape == (0, 2) and result["empty"].dtype == torch.float32
    assert result["format"] == payload["format"]
    assert original.model_data is payload and payload["scores"].dtype == torch.float64
    assert isinstance(payload["ids"], np.ndarray)
    with pytest.raises(ValueError, match="availability"):
        to_torch(original, masked="reject")
    with pytest.raises(ValueError, match="detach=True"):
        to_numpy(converted)
    snapshot = to_numpy(converted, detach=True)
    detached = detach(converted)
    assert not detached.model_data["scores"].requires_grad
    assert result["scores"].requires_grad
    result["scores"].sum().backward()
    torch.testing.assert_close(leaf.grad, torch.full_like(leaf, 2))
    with torch.no_grad():
        result["scores"][0] = 99
    np.testing.assert_array_equal(snapshot.model_data["scores"], [2.0, 4.0])
    np.testing.assert_array_equal(snapshot.model_data["masked"].mask, masked.mask)


def test_model_array_conversion_accepts_non_native_numpy_byte_order():
    values = np.array([1.25, -2.5], dtype=np.dtype("f4").newbyteorder("S"))
    values.flags.writeable = False
    scene = T4Scene(SceneMetadata("byte-order"), np.array([100]), 0, model_data={"x": values})
    converted = to_torch(scene)
    torch.testing.assert_close(converted.model_data["x"], torch.tensor([1.25, -2.5]))
    assert not values.dtype.isnative and not values.flags.writeable
    np.testing.assert_array_equal(values, [1.25, -2.5])


def test_numpy_export_resolves_tensor_view_bits_without_changing_live_views():
    source = torch.tensor([1 + 2j, 3 - 4j])
    conjugate = source.conj()
    negative = conjugate.imag
    assert conjugate.is_conj() and negative.is_neg()
    np.testing.assert_array_equal(to_numpy(conjugate), [1 - 2j, 3 + 4j])
    np.testing.assert_array_equal(to_numpy(negative), [-2.0, 4.0])
    assert conjugate.is_conj() and negative.is_neg()
    torch.testing.assert_close(source, torch.tensor([1 + 2j, 3 - 4j]))


def test_mask_and_integer_conversion_are_explicit():
    masked = np.ma.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], mask=[[False] * 3, [True] * 3])
    scene = T4Scene(
        SceneMetadata("mask"),
        np.arange(2, dtype=np.int64),
        1,
        ego=EgoSequence(velocities_3d=masked),
    )
    converted = to_torch(scene, dtype=torch.float32)
    assert converted.timestamps_ns.dtype == torch.int64
    assert converted.ego.velocities_3d is masked
    with pytest.raises(ValueError, match="availability"):
        to_torch(scene, masked="reject")


def test_packed_scene_conversion_slice_and_frame_views(packed_scene):
    tensor = to_torch(packed_scene)
    tensor.validate()
    sliced = tensor.slice_time(1, 4)
    sliced.validate()
    frame = sliced.frame_at(0)
    assert isinstance(frame.annotations.boxes.positions, torch.Tensor)
    assert isinstance(frame.annotations.polygons.vertices, torch.Tensor)
    np.testing.assert_array_equal(to_numpy(sliced).timestamps_ns, packed_scene.timestamps_ns[1:4])
    assert to_numpy(frame).annotations.polygons.vertices.shape == (3, 2)


@pytest.mark.parametrize("device", DEVICES)
def test_tensor_frames_repack_without_detaching(device, packed_scene):
    from t4scene.data.route import RouteData, RouteSegment

    scene = to_torch(packed_scene, device=device)
    scene.ego.poses_3d = scene.ego.poses_3d.detach().requires_grad_()
    scene.annotations.values.boxes.positions = (
        scene.annotations.values.boxes.positions.detach().requires_grad_()
    )
    frames = [scene.frame_at(i) for i in range(len(scene.timestamps_ns))]
    for frame in frames:
        frame.route = to_torch(
            RouteData(
                [RouteSegment(np.array([20, 21], dtype=np.int64), 20)],
                timestamp_ns=np.array(90, dtype=np.int64),
            ),
            device=device,
        )
        frame.validate()
    rebuilt = T4Scene.from_frames(scene.scene_metadata, frames)
    rebuilt.validate()
    assert len(rebuilt.routes.rows) == 1
    assert rebuilt.routes.rows[0] is frames[0].route
    assert rebuilt.routes.indices.tolist() == [0] * len(frames)
    assert rebuilt.routes.rows[0].timestamp_ns is frames[0].route.timestamp_ns
    assert rebuilt.routes.rows[0].timestamp_ns.device.type == device
    assert isinstance(rebuilt.routes.rows[0].segments[0].lane_ids, torch.Tensor)
    assert rebuilt.routes.rows[0].segments[0].lane_ids.device.type == device
    (rebuilt.ego.poses_3d.sum() + rebuilt.annotations.values.boxes.positions.sum()).backward()
    assert scene.ego.poses_3d.grad is not None
    assert scene.annotations.values.boxes.positions.grad is not None


@pytest.mark.parametrize("second", [np.array, torch.tensor])
def test_object_packing_preserves_fractional_coordinates(second):
    frames = [
        T4Frame(0, 10, annotations=Annotations(boxes=BoxAnnotations(torch.tensor([[0, 0, 0]])))),
        T4Frame(1, 20, annotations=Annotations(boxes=BoxAnnotations(second([[1.75, 2.25, 0.25]])))),
    ]
    scene = T4Scene.from_frames(SceneMetadata("mixed-dtypes"), frames)
    restored = T4Scene.from_proto(scene.to_proto())
    np.testing.assert_array_equal(
        restored.current_frame.annotations.boxes.positions, [[1.75, 2.25, 0.25]]
    )


def test_float64_lidar_serializes_only_when_float32_preserves_values():
    points = np.array([[1.0, 2.0, 3.0, 0.5, 0.0]], dtype=np.float32)
    frame = T4Frame(0, 10, lidar=Lidar(points))
    scene = to_torch(T4Scene.from_frames(SceneMetadata("lidar"), [frame]), dtype=torch.float64)
    restored = T4Scene.from_proto(scene.to_proto())
    np.testing.assert_array_equal(restored.current_frame.lidar.lidar_pc, points)
    scene.lidar[0].lidar_pc[0, 0] = 1.0 + 2**-30
    with pytest.raises(ValueError, match="without loss"):
        scene.to_proto()


@pytest.mark.parametrize("validate", [True, False])
@pytest.mark.parametrize("device", DEVICES)
def test_protobuf_snapshots_tensor_recording_without_mutating_graph(validate, device):
    pytest.importorskip("google.protobuf")
    from t4scene.protobuf import from_proto, to_proto

    poses = torch.zeros((100, 3), device=device, requires_grad=True)
    scene = T4Scene(
        SceneMetadata("recording"),
        torch.arange(100, device=device) * 100_000_000,
        0,
        ego=EgoSequence(poses_3d=_ego_pose_matrices(poses * 2)),
    )
    restored = from_proto(to_proto(scene, validate=validate))
    assert restored.current_index == 0
    np.testing.assert_array_equal(restored.timestamps_ns, np.arange(100) * 100_000_000)
    np.testing.assert_array_equal(restored.ego.poses, np.zeros((100, 3)))
    assert scene.ego.poses[0, 0] == 0
    scene.ego.poses.sum().backward()
    torch.testing.assert_close(poses.grad, torch.full_like(poses, 2))
    with torch.no_grad():
        scene.ego.poses_3d[0, 0, 3] = 42
    assert restored.ego.poses[0, 0] == 0


@pytest.mark.parametrize("device", DEVICES)
def test_signal_confidence_packing_keeps_graph(device):
    from t4scene.data.traffic_light import TrafficLights, TrafficLightSequence

    confidence = torch.tensor([0.75], device=device, requires_grad=True)
    lights = TrafficLights(
        group_ids=torch.tensor([1], device=device),
        element_offsets=torch.tensor([0, 1], device=device),
        element_colors=torch.tensor([1], device=device),
        element_confidences=confidence,
    )
    packed = TrafficLightSequence.from_frames([lights, lights])
    packed.validate(2)
    packed.values.element_confidences.sum().backward()
    torch.testing.assert_close(confidence.grad, torch.tensor([2.0], device=device))


@pytest.mark.parametrize("device", DEVICES)
def test_array_mask_retains_tensor_device_without_converting(device):
    from t4scene.data.array_ops import array_mask

    values = torch.ones((2, 3), device=device, requires_grad=True)
    mask = array_mask(values)
    assert mask.device == values.device
    assert mask.dtype == torch.bool and mask.shape == values.shape
    assert not mask.any()
    masked = np.ma.array([1.0, 2.0], mask=[False, True])
    np.testing.assert_array_equal(array_mask(masked), [False, True])
    values.sum().backward()
    torch.testing.assert_close(values.grad, torch.ones_like(values))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("requires_grad", [False, True])
def test_lidar_constructor_preserves_live_tensor(device, requires_grad):
    points = torch.arange(10, dtype=torch.float64, device=device).reshape(2, 5)
    points.requires_grad_(requires_grad)
    lidar = Lidar(points, timestamp_ns=123)
    scene = T4Scene(SceneMetadata("lidar"), np.array([123]), 0, lidar=[lidar])
    assert scene.current_frame.lidar.lidar_pc is points
    assert points.dtype == torch.float64 and points.device.type == device
    if requires_grad:
        scene.current_frame.lidar.lidar_pc[:, :3].sum().backward()
        expected = torch.zeros_like(points)
        expected[:, :3] = 1
        torch.testing.assert_close(points.grad, expected)
    with pytest.raises(ValueError, match="shape"):
        Lidar(points[:, :4])
    with pytest.raises(ValueError, match="floating dtype"):
        Lidar(points.to(torch.int64))


@pytest.mark.parametrize("device", DEVICES)
def test_camera_register_stacks_converted_images_on_their_device(device):
    from t4scene.data.camera import Camera, Cameras

    images = np.arange(24, dtype=np.uint8).reshape(2, 2, 2, 3)
    cameras = Cameras({str(i): Camera(str(i), image=image) for i, image in enumerate(images)})
    converted = to_torch(cameras, device=device)
    stacked = converted.stacked_images()
    assert isinstance(stacked, torch.Tensor)
    assert stacked.dtype == torch.uint8 and stacked.device.type == device
    np.testing.assert_array_equal(stacked.cpu().numpy(), images)
    np.testing.assert_array_equal(cameras.stacked_images(), images)
    with pytest.raises(ValueError, match="empty"):
        Cameras().stacked_images()


@pytest.mark.parametrize("device", DEVICES)
def test_frame_packing_converts_shared_registration_only_once(device):
    from t4scene.data.frame import T4Frame

    class Registration(torch.Tensor):
        transfers = 0

        def cpu(self, *args, **kwargs):
            Registration.transfers += 1
            return super().cpu(*args, **kwargs)

    transform = torch.eye(4, device=device).as_subclass(Registration)
    frames = [T4Frame(i, i * 100_000_000, global_origin_3d=transform) for i in range(32)]
    scene = T4Scene.from_frames(SceneMetadata("shared-registration"), frames)
    assert Registration.transfers <= 1
    assert scene.global_origin_3d is transform
    transform[0, 3] = float("nan")
    with pytest.raises(ValueError, match="shared coordinates"):
        T4Scene.from_frames(SceneMetadata("invalid-registration"), frames)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float16, torch.bfloat16])
def test_scene_planar_origin_preserves_tensor_device_and_gradient(device, dtype):
    transform = torch.tensor(
        [[0.0, -1.0, 0.0, 10.0], [1.0, 0.0, 0.0, 20.0], [0, 0, 1, 3], [0, 0, 0, 1]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    scene = T4Scene(SceneMetadata("spatial-origin"), np.array([0]), 0, global_origin_3d=transform)

    origin = scene.global_origin
    expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    torch.testing.assert_close(
        origin, torch.tensor([10.0, 20.0, np.pi / 2], dtype=expected_dtype, device=device)
    )
    (origin[0] + origin[2]).backward()
    torch.testing.assert_close(transform.grad[0, [0, 3]], transform.new_tensor([-1.0, 1.0]))


def test_tensor_projection_requires_aligned_acceleration_times():
    values = torch.ones((2, 3), requires_grad=True)
    sequence = EgoSequence(
        poses_3d=torch.eye(4).repeat(2, 1, 1),
        accelerations_3d=values,
        odometry_timestamps_ns=np.array([100, 200]),
        acceleration_timestamps_ns=np.array([100, 199]),
    )
    with pytest.raises(ValueError, match="aligned timestamps"):
        _ = sequence.longitudinal_accelerations
    sequence.acceleration_timestamps_ns = np.array([100, 200])
    sequence.longitudinal_accelerations.sum().backward()
    torch.testing.assert_close(values.grad, torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))


def test_tensor_projection_only_requires_the_rotation_not_pose_height():
    velocity = torch.tensor([2.0, 3.0, 4.0], requires_grad=True)
    state = EgoStatus(ego_pose_3d=planar_pose_3d(np.zeros(3)), ego_velocity_3d=velocity)
    state.longitudinal_speed.backward()
    torch.testing.assert_close(velocity.grad, torch.tensor([1.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="component masks"):
        EgoSequence.from_planar(poses=torch.zeros((2, 3)))


@pytest.mark.parametrize("device", DEVICES)
def test_masked_numpy_motion_keeps_timestamp_checks_after_torch_conversion(device):
    original = EgoSequence.from_planar(
        poses=np.zeros((2, 3)),
        velocities=np.ones((2, 2)),
        accelerations=np.full((2, 2), 3.0),
        odometry_timestamps_ns=np.array([100, 200]),
        acceleration_timestamps_ns=np.array([100, 199]),
    )
    converted = to_torch(original, device=device)
    assert converted.accelerations_3d is original.accelerations_3d
    assert isinstance(converted.odometry_timestamps_ns, torch.Tensor)
    projected = converted.longitudinal_accelerations
    np.testing.assert_array_equal(projected.mask, [False, True])
    assert projected[0] == 3
    assert converted.odometry_timestamps_ns.device.type == device


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tilt", [0.0, 0.4])
def test_masked_motion_with_tensor_pose_preserves_projection_dependencies(device, tilt):
    Rotation = pytest.importorskip("scipy.spatial.transform").Rotation

    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("y", tilt).as_matrix()
    original = EgoSequence(
        poses_3d=np.repeat(pose[None], 2, axis=0),
        velocities_3d=np.ma.array([[5.0, 1.0, 0.0]] * 2, mask=[[False, False, True]] * 2),
        accelerations_3d=np.ma.array([[2.0, 1.0, 0.0]] * 2, mask=[[False, False, True]] * 2),
        angular_velocities_3d=np.ma.array([[0.0, 0.0, 0.3]] * 2, mask=[[True, True, False]] * 2),
        odometry_timestamps_ns=np.array([100, 200]),
        acceleration_timestamps_ns=np.array([100, 199]),
    )
    converted = to_torch(original, device=device)
    assert converted.poses_3d.device.type == device
    for name in (
        "longitudinal_speeds",
        "longitudinal_accelerations",
        "angular_velocities",
        "yaw_rates",
    ):
        expected, actual = getattr(original, name), getattr(converted, name)
        np.testing.assert_array_equal(actual.mask, expected.mask)
        np.testing.assert_allclose(actual.compressed(), expected.compressed())
    if tilt == 0:
        np.testing.assert_allclose(converted.longitudinal_speeds, [5, 5])
        np.testing.assert_allclose(converted.yaw_rates, [0.3, 0.3])
        np.testing.assert_array_equal(converted.longitudinal_accelerations.mask, [False, True])
    else:
        assert converted.longitudinal_speeds.mask.all()
        assert converted.yaw_rates.mask.all()
    converted.poses_3d.requires_grad_()
    with pytest.raises(ValueError, match="detach=True"):
        _ = converted.longitudinal_speeds


@pytest.mark.parametrize("device", DEVICES)
def test_constant_tensor_acceleration_masks_unknown_or_mismatched_clocks(device):
    original = EgoSequence(
        poses_3d=np.repeat(np.eye(4)[None], 3, axis=0),
        accelerations_3d=np.tile([2.0, 0.0, 0.0], (3, 1)),
        odometry_timestamps_ns=np.array([100, 200, 300]),
        acceleration_timestamps_ns=np.ma.array([100, 199, 300], mask=[False, False, True]),
    )
    converted = to_torch(original, device=device)
    result = converted.longitudinal_accelerations
    np.testing.assert_array_equal(result.mask, [False, True, True])
    assert result[0] == 2
    converted.acceleration_timestamps_ns = None
    assert converted.longitudinal_accelerations.mask.all()
