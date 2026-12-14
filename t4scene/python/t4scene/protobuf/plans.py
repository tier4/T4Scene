"""Exchange a planner's ego plans."""

from t4scene.data.ego import TurnIndicator
from t4scene.data.plan import PlanningOutput
from t4scene.data.timestamps import as_int64

from ._generated import planning_output_pb2 as pb
from .arrays import array_from_proto, array_to_proto, spec_for

_ARRAYS = (
    "poses",
    "scores",
    "longitudinal_velocity_mps",
    "acceleration_mps2",
    "front_wheel_angle_rad",
)


def write_planning(plan: PlanningOutput, target: pb.PlanningOutput) -> None:
    target.timestamp_ns = as_int64(plan.timestamp_ns, "plan timestamp_ns")
    target.interval_ns = as_int64(plan.interval_ns, "plan interval_ns")
    for name in _ARRAYS:
        value = getattr(plan, name)
        if value is not None:
            getattr(target, name).CopyFrom(
                array_to_proto(value, spec_for(target, name), f"PlanningOutput.{name}")
            )
    if plan.turn_indicator is not None:
        target.turn_indicator = int(plan.turn_indicator)


def read_planning(message: pb.PlanningOutput) -> PlanningOutput:
    if not message.HasField("timestamp_ns"):
        raise ValueError("plan timestamp_ns must be present")
    if not message.HasField("poses"):
        raise ValueError("plan poses must be present")

    def array(name):
        if not message.HasField(name):
            return None
        return array_from_proto(
            getattr(message, name), spec_for(message, name), f"PlanningOutput.{name}"
        )

    return PlanningOutput(
        message.timestamp_ns,
        message.interval_ns,
        turn_indicator=_indicator(message.turn_indicator)
        if message.HasField("turn_indicator")
        else None,
        **{name: array(name) for name in _ARRAYS},
    )


def _indicator(value: int) -> TurnIndicator | int:
    # An unknown value stays an int, for validate() to refuse or a lenient reader to keep.
    return TurnIndicator(value) if value in list(TurnIndicator) else value
