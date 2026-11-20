"""Point cloud payloads."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .array_ops import Array, is_tensor
from .timestamps import validate_timestamp


class LidarIndex:
    """Columns of the public LiDAR point array.

    Points are ``[x, y, z, intensity, ring_or_time]``. The concatenated cloud
    has no sixth object-id column, so reading column 5 is an error.
    """

    X = 0
    Y = 1
    Z = 2
    INTENSITY = 3
    RING = 4

    POINT2D = slice(0, 2)
    POSITION = slice(0, 3)

    @classmethod
    def size(cls) -> int:
        """:return: number of columns in one point row."""
        return 5


@dataclass
class Lidar:
    """A point cloud at its reference time, optionally motion compensated.

    For a compensated cloud, timestamp_ns is the compensation target. It is not
    a per-point acquisition time; a raw sweep's reference convention is source-owned.
    """

    lidar_pc: Array | None = (
        None  # [N,5]; NumPy normalizes to float32; tensors retain floating dtype/device.
    )

    timestamp_ns: int | None = None  # Cloud reference time, integer nanoseconds.

    def __post_init__(self) -> None:
        if self.lidar_pc is None:
            self.validate()
            return
        values: Array
        if is_tensor(self.lidar_pc):
            values = self.lidar_pc
            if not values.is_floating_point():
                raise ValueError("tensor LiDAR points must have floating dtype")
        else:
            values = (
                np.ma.asarray(self.lidar_pc, dtype=np.float32, order="C")
                if np.ma.isMaskedArray(self.lidar_pc)
                else np.asarray(self.lidar_pc, dtype=np.float32, order="C")
            )
        self.lidar_pc = values
        self.validate()

    def validate(self) -> None:
        validate_timestamp(self.timestamp_ns, (), "lidar timestamp_ns")
        values = self.lidar_pc
        if values is not None and (values.ndim != 2 or values.shape[1] != LidarIndex.size()):
            raise ValueError(
                f"LiDAR points are [x, y, z, intensity, ring_or_time]; got shape {values.shape}"
            )

    @property
    def is_present(self) -> bool:
        """:return: whether a cloud was decoded for this frame."""
        return self.lidar_pc is not None
