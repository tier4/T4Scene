"""Component timestamps identify the time represented by their accompanying data.

Raw samples use their measurement time. A state interpolated, predicted or motion
compensated to a target time uses that target time. Merely selecting a nearby
sample or changing spatial coordinates does not change its reference time.
These fields are not raw acquisition provenance or processing/arrival times.
All public times use integer nanoseconds on a common, source-established clock.
Unknown reference times remain absent or masked, never inferred from a Scene row.
"""

from dataclasses import dataclass

import numpy as np

from .array_ops import array_mask, validate_shape


def as_int64(value, name: str) -> int:
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if not -(1 << 63) <= result < (1 << 63):
        raise ValueError(f"{name} must fit in int64")
    return result


@dataclass(frozen=True, slots=True)
class TimeInterval:
    """Half-open interval [start_ns, end_ns) on the recording clock."""

    start_ns: int
    end_ns: int

    def validate(self) -> None:
        start = as_int64(self.start_ns, "interval start_ns")
        end = as_int64(self.end_ns, "interval end_ns")
        if end <= start:
            raise ValueError("interval end_ns must be greater than start_ns")


def validate_timestamp(value, shape: tuple[int, ...], name: str) -> None:
    """Accept signed integer times, with masks for unknown array entries."""
    if value is None:
        return
    validate_shape(value, shape, name)
    if np.asarray(value).dtype.kind != "i":
        raise ValueError(f"{name} must contain signed integer nanoseconds")


def optional_timestamp(value, name: str) -> int | None:
    """Return one known timestamp, mapping a masked scalar to field absence."""
    validate_timestamp(value, (), name)
    if value is None or array_mask(value).any():
        return None
    return int(value)


def validate_current_index(current_index, row_count: int) -> None:
    if (
        isinstance(current_index, (bool, np.bool_, np.timedelta64))
        or not isinstance(current_index, (int, np.integer))
        or not 0 <= current_index < row_count
    ):
        raise ValueError("current_index must identify a timestamp")


def scene_interval_ns(timestamps) -> int | None:
    """Validate a Scene grid and return its step, unknown for a single row."""
    values = np.asarray(timestamps)
    if (
        values.ndim != 1
        or values.dtype.kind != "i"
        or not len(values)
        or array_mask(timestamps).any()
        or np.any(values[1:] <= values[:-1])
    ):
        raise ValueError("scene timestamps must be known integers and increase strictly")
    if len(values) == 1:
        return None
    # Python integer subtraction preserves differences across the int64 limits.
    step = int(values[1]) - int(values[0])
    if step > np.iinfo(np.int64).max:
        raise ValueError("scene interval exceeds int64")
    if any(int(b) - int(a) != step for a, b in zip(values[:-1], values[1:], strict=True)):
        raise ValueError("scene timestamps must be equally spaced")
    return step
