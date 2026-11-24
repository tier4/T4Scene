"""Public signal semantics, masks and column views."""

import numpy as np
import pytest

from t4scene.data.frame import T4Frame
from t4scene.data.scene import SceneMetadata, T4Scene
from t4scene.data.traffic_light import SignalState as S
from t4scene.data.traffic_light import TrafficLights, TrafficLightSequence


def test_packed_signals_preserve_missing_empty_and_view_storage():
    sequence = TrafficLightSequence.from_frames(
        [
            None,
            TrafficLights(
                group_ids=np.array([], dtype=np.int64),
                element_offsets=np.array([0]),
                element_colors=np.array([], dtype=np.int32),
            ),
            TrafficLights(
                element_colors=np.array([S.GREEN, S.RED]),
                group_ids=np.array([100, 101]),
                element_offsets=np.array([0, 1, 2]),
            ),
        ]
    )
    scene = T4Scene(SceneMetadata("case"), np.arange(3, dtype=np.int64), 2, traffic_lights=sequence)
    scene.validate()
    assert scene.frame_at(0).traffic_lights is None
    assert len(sequence.at(1).group_ids) == 0
    assert sequence.at(2).group_ids[0] == 100
    assert np.shares_memory(sequence.at(2).group_ids, sequence.values.group_ids)


def test_numpy_unsigned_index_reads_signal_observations():
    signals = TrafficLights(
        group_ids=np.array([100]),
        element_offsets=np.array([0, 1]),
        element_colors=np.array([S.RED]),
    )
    sequence = TrafficLightSequence.from_frames([None, signals])
    index = np.uint64(1)
    scene = T4Scene(
        SceneMetadata("unsigned-index"),
        np.arange(2, dtype=np.int64),
        index,
        traffic_lights=sequence,
    )
    scene.validate()

    assert scene.current_frame.traffic_lights.group_ids.tolist() == [100]
    assert scene.frame_at(index).traffic_lights.group_ids.tolist() == [100]
    assert sequence.at(index).group_ids.tolist() == [100]
    for at in (scene.frame_at, sequence.at):
        with pytest.raises(IndexError):
            at(-1)
        with pytest.raises(TypeError):
            at(1.9)


def test_empty_signal_batch_round_trip_preserves_observation_time():
    frame = T4Frame(1, 20, traffic_lights=TrafficLights(timestamp_ns=19))
    frame.validate()
    scene = T4Scene.from_frames(SceneMetadata("empty-signals"), [T4Frame(0, 10), frame])
    restored = T4Scene.from_proto(scene.to_proto())
    assert restored.frame_at(0).traffic_lights is None
    assert restored.current_frame.traffic_lights.group_ids.size == 0
    assert restored.current_frame.traffic_lights.timestamp_ns == 19


def test_raw_elements_cannot_claim_no_signal_or_populate_missing_batches():
    with pytest.raises(ValueError, match="vocabulary"):
        TrafficLights(
            group_ids=np.array([100]),
            element_offsets=np.array([0, 1]),
            element_colors=np.array([S.NO_SIGNAL]),
        ).validate()
    with pytest.raises(ValueError, match="unavailable"):
        TrafficLightSequence(
            values=TrafficLights(
                group_ids=np.array([100]),
                element_offsets=np.array([0, 1]),
                element_colors=np.array([S.RED]),
            ),
            group_offsets=np.array([0, 1]),
            available=np.array([False]),
        ).validate(1)


def test_inconsistent_signal_time_axes_raise():
    sequence = TrafficLightSequence(
        values=TrafficLights(
            group_ids=np.array([100]),
            element_offsets=np.array([0, 1]),
            element_colors=np.array([S.RED]),
        ),
        group_offsets=np.array([0, 1, 1]),
        available=np.array([True]),
    )
    with pytest.raises(ValueError, match="times"):
        sequence.validate(1)
