"""Camera images and calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .array_ops import Array, stack_optional, validate_shape
from .objects import Annotations
from .timestamps import validate_timestamp


@dataclass
class Camera:
    """One camera view at one frame.

    The extrinsic is camera-to-ego (base_link), matching the stored calibration.
    Camera coordinates are ``(x right, y down, z forward)``; ego coordinates are
    ``(x forward, y left, z up)``.

    ``intrinsics`` is already rescaled to the resolution ``image`` is stored at,
    so no further scaling is needed.
    """

    name: str  # Sensor name/key.
    image: Array | None = None  # uint8 [H, W, 3], RGB
    camera2ego_rotation: Array | None = None  # float64 [3, 3]
    camera2ego_translation: Array | None = None  # float64 [3]
    intrinsics: Array | None = None  # float64 [3, 3], at image resolution
    distortion: Array | None = (
        None  # float64 [D] camera-model distortion coefficients; None when unavailable.
    )
    timestamp_ns: Optional[int] = None  # Image reference time, integer nanoseconds.
    # Objects at this image's reference time, in ego axes at that time.
    annotations: Optional["Annotations"] = None  # None if not provided.

    def __post_init__(self) -> None:
        validate_timestamp(self.timestamp_ns, (), "camera timestamp_ns")

    @property
    def is_present(self) -> bool:
        """Whether this slot carries an image."""
        return self.image is not None

    @property
    def is_calibrated(self) -> bool:
        """Whether intrinsic and camera-to-ego calibration values are present."""
        return (
            self.intrinsics is not None
            and self.camera2ego_rotation is not None
            and self.camera2ego_translation is not None
        )


@dataclass
class Cameras:
    """The ordered camera register for one frame.

    Order is part of the learned camera-register contract, so this preserves
    insertion order and exposes it as :attr:`names`.  Access by name
    (``cameras["CAM_FRONT_WIDE"]``) rather than by position wherever the code
    means a specific view.
    """

    cameras: Dict[str, Camera] = field(
        default_factory=dict
    )  # Sensor name -> Camera; payloads may be absent per sensor.

    def validate(self) -> None:
        for name, camera in self.cameras.items():
            if name != camera.name:
                raise ValueError("camera register key must match camera name")
            validate_timestamp(camera.timestamp_ns, (), "camera timestamp_ns")
            if camera.image is not None and (camera.image.ndim != 3 or camera.image.shape[2] != 3):
                raise ValueError("camera image requires shape [H,W,3]")
            validate_shape(camera.camera2ego_rotation, (3, 3), "camera rotation")
            validate_shape(camera.camera2ego_translation, (3,), "camera translation")
            validate_shape(camera.intrinsics, (3, 3), "camera intrinsics")
            if camera.distortion is not None and camera.distortion.ndim != 1:
                raise ValueError("camera distortion requires a one-dimensional array")
            if camera.annotations is not None:
                camera.annotations.validate()

    def __getitem__(self, name: str) -> Camera:
        return self.cameras[name]

    def __contains__(self, name: str) -> bool:
        return name in self.cameras

    def __len__(self) -> int:
        return len(self.cameras)

    def __iter__(self):
        return iter(self.cameras.values())

    @property
    def names(self) -> List[str]:
        """:return: camera names in register order."""
        return list(self.cameras.keys())

    def stacked_images(self) -> Array:
        """:return: ``[N_cameras, H, W, 3]`` in register order."""
        images = [camera.image for camera in self.cameras.values()]
        if any(image is None for image in images):
            missing = [name for name, cam in self.cameras.items() if cam.image is None]
            raise ValueError(f"cannot stack images, missing views: {missing}")
        present_images = [image for image in images if image is not None]
        if not present_images:
            raise ValueError("cannot stack an empty camera register")
        return stack_optional(present_images)

    @classmethod
    def empty(cls, names: Sequence[str]) -> Cameras:
        """A register with every named slot present but unfilled.

        :param names: the register to create slots for, in order.
        :return: the empty register.
        """
        return cls({name: Camera(name=name) for name in names})
