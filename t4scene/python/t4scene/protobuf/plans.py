"""Exchange a planner's ego plans."""

from t4scene.data.array_ops import contains_tensor, to_numpy
from t4scene.data.ego import TurnIndicator
from t4scene.data.plan import EgoPlan, EgoPlans, PlanSource
from t4scene.data.timestamps import as_int64

from ._generated import t4_scene_pb2 as pb
from .arrays import array_from_proto, array_to_proto, spec_for

_ARRAYS = ("poses", "scores")


def _write_plan(plan: EgoPlan, target: pb.EgoPlan, validate: bool) -> None:
    if contains_tensor(plan):
        plan = to_numpy(plan, detach=True, copy_arrays=False)
    if validate:
        plan.validate()
    target.scene_id = plan.scene_id
    target.timestamp_ns = as_int64(plan.timestamp_ns, "plan timestamp_ns")
    target.interval_ns = as_int64(plan.interval_ns, "plan interval_ns")
    for name in _ARRAYS:
        value = getattr(plan, name)
        if value is not None:
            getattr(target, name).CopyFrom(
                array_to_proto(value, spec_for(target, name), f"EgoPlan.{name}")
            )
    if plan.turn_indicator is not None:
        target.turn_indicator = int(plan.turn_indicator)
    if plan.scene_sha256 is not None:
        target.scene_sha256 = plan.scene_sha256


def _read_plan(message: pb.EgoPlan, validate: bool) -> EgoPlan:
    if not message.HasField("poses"):
        raise ValueError("plan poses must be present")
    if not message.HasField("timestamp_ns"):
        raise ValueError("plan timestamp_ns must be present")

    def array(name):
        if not message.HasField(name):
            return None
        return array_from_proto(getattr(message, name), spec_for(message, name), f"EgoPlan.{name}")

    plan = EgoPlan(
        message.scene_id,
        message.timestamp_ns,
        message.interval_ns,
        *map(array, _ARRAYS),
        _indicator(message.turn_indicator) if message.HasField("turn_indicator") else None,
        message.scene_sha256 if message.HasField("scene_sha256") else None,
    )
    if validate:
        plan.validate()
    return plan


def _indicator(value: int) -> TurnIndicator | int:
    # An unknown value stays an int, for validate() to refuse or a lenient reader to keep.
    return TurnIndicator(value) if value in list(TurnIndicator) else value


def plan_to_proto(plan: EgoPlan, *, validate: bool = True) -> pb.EgoPlan:
    """Encode one plan. ``validate=False`` keeps only the wire dtype and shape checks."""
    result = pb.EgoPlan()
    _write_plan(plan, result, validate)
    return result


def plan_from_proto(message: pb.EgoPlan, *, validate: bool = True) -> EgoPlan:
    """Decode one plan. ``validate=False`` keeps only the wire dtype and shape checks."""
    return _read_plan(message, validate)


def plans_to_proto(plans: EgoPlans, *, validate: bool = True) -> pb.EgoPlans:
    """Encode the plans of one planner."""
    # One CPU snapshot per plan, shared by validation and writing.
    plans = EgoPlans(
        [
            to_numpy(p, detach=True, copy_arrays=False) if contains_tensor(p) else p
            for p in plans.plans
        ],
        plans.source,
    )
    if validate:
        plans.validate()
    result = pb.EgoPlans()
    if plans.source is not None:
        source = plans.source
        result.source.name = source.name
        for name in ("revision", "training_data", "parameters"):
            if getattr(source, name) is not None:
                setattr(result.source, name, getattr(source, name))
        result.source.inputs.extend(source.inputs)
    for plan in plans.plans:
        # The collection check above already validated every plan.
        _write_plan(plan, result.plans.add(), False)
    return result


def plans_from_proto(message: pb.EgoPlans, *, validate: bool = True) -> EgoPlans:
    """Decode the plans of one planner."""
    source = None
    if message.HasField("source"):
        wire = message.source
        source = PlanSource(
            wire.name,
            *(
                getattr(wire, name) if wire.HasField(name) else None
                for name in ("revision", "training_data")
            ),
            tuple(wire.inputs),
            wire.parameters if wire.HasField("parameters") else None,
        )
    plans = EgoPlans([_read_plan(plan, False) for plan in message.plans], source)
    if validate:
        plans.validate()
    return plans
