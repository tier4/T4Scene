"""Labels of a drive are kept apart from Scenes and projected onto a Scene when it is read."""

import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene
from t4scene.data.tag_set import TagInterval, TagSet, TagTaxonomy
from t4scene.protobuf import t4_scene_pb2 as pb

S = 1_000_000_000


def drive():
    return TagSet(
        intervals=[
            TagInterval(0, 10 * S, (("lateral", "follow_lane"), ("event", "cruising")), key_ns=0),
            TagInterval(10 * S, 18 * S, (("lateral", "turn_left"),)),
            TagInterval(18 * S, 30 * S, (("lateral", "follow_lane"),)),
            TagInterval(25 * S, 25 * S, (("event", "stopped"),), key_ns=25 * S),  # one instant
        ],
    )


def scene(first_s, last_s, anchor_s):
    times = np.arange(first_s * 10, last_s * 10 + 1, dtype=np.int64) * (S // 10)
    return T4Scene(SceneMetadata("clip"), times, current_index=int((anchor_s - first_s) * 10))


def test_a_scene_gets_the_tags_of_the_intervals_it_meets():
    tags = drive()
    tags.validate()
    window = scene(8, 12, 9)
    assert tags.scene_tags(window) == ("lateral:follow_lane", "event:cruising", "lateral:turn_left")
    assert tags.scene_tags(window, scope="anchor") == ("lateral:follow_lane", "event:cruising")
    # Boundaries are half open: the anchor at 10 s is in the turn, not the lane before it.
    assert tags.scene_tags(scene(9, 11, 10), scope="anchor") == ("lateral:turn_left",)
    # An instant is met by a window holding it, and held only at that time.
    assert tags.scene_tags(scene(24, 26, 24)) == ("lateral:follow_lane", "event:stopped")
    assert tags.scene_tags(scene(24, 26, 25), scope="anchor") == (
        "lateral:follow_lane",
        "event:stopped",
    )
    assert tags.scene_tags(scene(31, 33, 32)) == ()
    with pytest.raises(ValueError, match="scope"):
        tags.scene_tags(window, scope="row")


def test_a_tag_set_round_trips_as_its_own_message():
    tags = drive()
    restored = TagSet.from_proto(pb.TagSet.FromString(tags.to_proto().SerializeToString()))
    assert restored == tags
    tags.sample = (("weather", "rain"),)
    window = scene(0, 15, 9)
    window.scene_metadata.tags = tags
    assert T4Scene.from_proto(window.to_proto()).scene_metadata.tags == tags


@pytest.mark.parametrize(
    ("interval", "message"),
    [
        (TagInterval(5, 4, (("k", "v"),)), "precede"),
        (TagInterval(0, 4, ()), "at least one tag"),
        (TagInterval(0, 4, (("k:x", "v"),)), "':'"),
        (TagInterval(0, 4, (("k", " v"),)), "surrounding spaces"),
        (TagInterval(0, 4, (("k", ""),)), "nonempty"),
        (TagInterval(0, 4, (("k", "v"), ("k", "v"))), "listed twice"),
        (TagInterval(0, 4, (("k", "v"),), key_ns=-1), "key_ns"),
        (TagInterval(0, 4, (("k", "v"),), key_ns=4), "key_ns"),
        (TagInterval(4, 4, (("k", "v"),), key_ns=3), "key_ns"),
        (TagInterval(0.5, 4, (("k", "v"),)), "integer"),
    ],
)
def test_an_invalid_interval_is_refused(interval, message):
    tags = TagSet(intervals=[interval])
    with pytest.raises(ValueError, match=message):
        tags.validate()


def test_invalid_interval_on_wire():
    message = drive().to_proto()
    message.intervals[0].end_ns = -1
    with pytest.raises(ValueError, match="precede"):
        TagSet.from_proto(message)
    assert TagSet.from_proto(message, validate=False).intervals[0].end_ns == -1


@pytest.mark.parametrize(
    "taxonomy",
    [
        TagTaxonomy(version="team/events@2"),
        TagTaxonomy("team/events@2", "The maneuver key describes the ego vehicle."),
    ],
)
def test_tag_taxonomy_is_carried_once_on_metadata(taxonomy):
    sample = scene(0, 1, 0)
    sample.scene_metadata.tag_taxonomy = taxonomy
    assert T4Scene.from_proto(sample.to_proto()).scene_metadata.tag_taxonomy == taxonomy
