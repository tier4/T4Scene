"""Exchange a planner's ego plans."""

from t4scene.data.ego import TurnIndicator
from t4scene.data.plan import PlanningOutput
from t4scene.data.timestamps import as_int64

from ._generated import planning_output_pb2 as pb
from .blocks import read_fields, write_block

_SCALARS = ("timestamp_ns", "interval_ns", "turn_indicator")


def write_planning(plan: PlanningOutput, target: pb.PlanningOutput) -> None:
    target.timestamp_ns = as_int64(plan.timestamp_ns, "plan timestamp_ns")
    target.interval_ns = as_int64(plan.interval_ns, "plan interval_ns")
    write_block(plan, target, exclude=_SCALARS)
    if plan.turn_indicator is not None:
        target.turn_indicator = int(plan.turn_indicator)


def read_planning(message: pb.PlanningOutput) -> PlanningOutput:
    if not message.HasField("timestamp_ns"):
        raise ValueError("plan timestamp_ns must be present")
    if not message.HasField("poses"):
        raise ValueError("plan poses must be present")

    return PlanningOutput(
        message.timestamp_ns,
        message.interval_ns,
        turn_indicator=_indicator(message.turn_indicator)
        if message.HasField("turn_indicator")
        else None,
        **read_fields(message, exclude=_SCALARS),
    )


def _indicator(value: int) -> TurnIndicator | int:
    # An unknown value stays an int, for validate() to refuse or a lenient reader to keep.
    return TurnIndicator(value) if value in list(TurnIndicator) else value
