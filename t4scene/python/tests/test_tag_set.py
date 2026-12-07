"""Labels of a drive are kept apart from Scenes and projected onto a Scene when it is read."""

import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene
from t4scene.data.tag_set import Tag, TagInterval, TagSet, TagTaxonomy
from t4scene.protobuf import t4_scene_pb2 as pb

S = 1_000_000_000


def drive():
    return TagSet(
        [
            Tag("lateral", "follow_lane", interval=TagInterval(0, 10 * S, key_ns=0)),
            Tag("event", "cruising", interval=TagInterval(0, 10 * S)),
            Tag("lateral", "turn_left", interval=TagInterval(10 * S, 18 * S)),
            Tag("lateral", "follow_lane", interval=TagInterval(18 * S, 30 * S)),
            Tag("event", "stopped", at_ns=25 * S),
        ]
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


def test_window_includes_an_off_grid_instant_but_anchor_requires_an_exact_match():
    tags = TagSet([Tag("weather", "rain"), Tag("event", "crossing", at_ns=5)])
    sample = T4Scene(SceneMetadata("clip"), np.array([0, 10]), current_index=0)
    assert tags.scene_tags(sample) == ("weather:rain", "event:crossing")
    assert tags.scene_tags(sample, scope="anchor") == ("weather:rain",)


def test_a_tag_set_round_trips_as_its_own_message():
    tags = drive()
    restored = TagSet.from_proto(pb.TagSet.FromString(tags.to_proto().SerializeToString()))
    assert restored == tags
    tags.tags.extend([Tag("weather", "rain"), Tag("event", "start", at_ns=0)])
    window = scene(0, 15, 9)
    window.scene_metadata.tags = tags.tags
    wire = window.to_proto()
    assert [t.WhichOneof("timing") for t in wire.scene_metadata.tags[-2:]] == [None, "at_ns"]
    assert T4Scene.from_proto(wire).scene_metadata.tags == tags.tags


@pytest.mark.parametrize(
    ("tags", "message"),
    [
        ([Tag("k", "v", interval=TagInterval(5, 4))], "greater"),
        ([Tag("k", "v", interval=TagInterval(4, 4))], "greater"),
        ([Tag("k:x", "v")], "':'"),
        ([Tag("k", " v")], "surrounding spaces"),
        ([Tag("k", "")], "nonempty"),
        ([Tag("k", "v"), Tag("k", "v")], "listed twice"),
        ([Tag("k", "v", interval=TagInterval(0, 4, key_ns=-1))], "key_ns"),
        ([Tag("k", "v", interval=TagInterval(0, 4, key_ns=4))], "key_ns"),
        ([Tag("k", "v", at_ns=0, interval=TagInterval(0, 4))], "mutually exclusive"),
        ([Tag("k", "v", at_ns=0.5)], "integer"),
    ],
)
def test_invalid_tags_are_refused(tags, message):
    with pytest.raises(ValueError, match=message):
        TagSet(tags).validate()


def test_invalid_interval_on_wire():
    message = drive().to_proto()
    message.tags[0].interval.end_ns = -1
    with pytest.raises(ValueError, match="greater"):
        TagSet.from_proto(message)
    assert TagSet.from_proto(message, validate=False).tags[0].interval.end_ns == -1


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
