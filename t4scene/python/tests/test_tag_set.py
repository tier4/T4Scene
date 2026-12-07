"""Labels of a drive are kept apart from Scenes and projected onto a Scene when it is read."""

import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene
from t4scene.data.timestamps import TimeInterval
from t4scene.data.tag_set import Tag, TagGroup, T4SceneTags, TagTaxonomy
from t4scene.protobuf import tags_pb2 as pb

S = 1_000_000_000


def drive():
    return T4SceneTags(
        "clip",
        [
            TagGroup(
                (Tag("lateral", "follow_lane"),), at_ns=0, interval_ns=TimeInterval(0, 10 * S)
            ),
            TagGroup((Tag("event", "cruising"),), interval_ns=TimeInterval(0, 10 * S)),
            TagGroup((Tag("lateral", "turn_left"),), interval_ns=TimeInterval(10 * S, 18 * S)),
            TagGroup((Tag("lateral", "follow_lane"),), interval_ns=TimeInterval(18 * S, 30 * S)),
            TagGroup((Tag("event", "stopped"),), at_ns=25 * S),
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


def test_window_includes_an_off_grid_instant_but_anchor_requires_an_exact_match():
    tags = T4SceneTags(
        "clip",
        [TagGroup((Tag("weather", "rain"),)), TagGroup((Tag("event", "crossing"),), at_ns=5)],
    )
    sample = T4Scene(SceneMetadata("clip"), np.array([0, 10]), current_index=0)
    assert tags.scene_tags(sample) == ("weather:rain", "event:crossing")
    assert tags.scene_tags(sample, scope="anchor") == ("weather:rain",)


def test_a_tag_set_round_trips_as_its_own_message():
    tags = drive()
    restored = T4SceneTags.from_proto(
        pb.T4SceneTags.FromString(tags.to_proto().SerializeToString())
    )
    assert restored == tags
    tags.tags.extend(
        [TagGroup((Tag("weather", "rain"),)), TagGroup((Tag("event", "start"),), at_ns=0)]
    )
    window = scene(0, 15, 9)
    wire = tags.to_proto()
    assert [
        (t.HasField("at_ns"), t.HasField("interval_ns"))
        for t in (wire.tags[-2], wire.tags[-1], wire.tags[1], wire.tags[0])
    ] == [(False, False), (True, False), (False, True), (True, True)]
    assert wire.tags[0].at_ns == 0
    assert T4SceneTags.from_proto(wire).tags == tags.tags
    assert "tags" not in window.to_proto().scene_metadata.DESCRIPTOR.fields_by_name


@pytest.mark.parametrize(
    ("tags", "message"),
    [
        ([TagGroup((Tag("k", "v"),), interval_ns=TimeInterval(5, 4))], "greater"),
        ([TagGroup((Tag("k", "v"),), interval_ns=TimeInterval(4, 4))], "greater"),
        ([TagGroup((Tag("k:x", "v"),))], "':'"),
        ([TagGroup((Tag("k", " v"),))], "surrounding spaces"),
        ([TagGroup((Tag("k", ""),))], "nonempty"),
        ([TagGroup((Tag("k", "v"), Tag("k", "v")))], "duplicate tag"),
        ([TagGroup((Tag("k", "v"),), at_ns=-1, interval_ns=TimeInterval(0, 4))], "at_ns"),
        ([TagGroup((Tag("k", "v"),), at_ns=4, interval_ns=TimeInterval(0, 4))], "at_ns"),
        ([TagGroup((Tag("k", "v"),), at_ns=0.5)], "integer"),
    ],
)
def test_invalid_tags_are_refused(tags, message):
    with pytest.raises(ValueError, match=message):
        T4SceneTags("clip", tags).validate()


def test_invalid_interval_on_wire():
    message = drive().to_proto()
    message.tags[0].interval_ns.end_ns = -1
    with pytest.raises(ValueError, match="greater"):
        T4SceneTags.from_proto(message)
    assert T4SceneTags.from_proto(message, validate=False).tags[0].interval_ns.end_ns == -1


@pytest.mark.parametrize(
    "taxonomy",
    [
        TagTaxonomy(version="team/events@2"),
        TagTaxonomy("team/events@2", "The maneuver key describes the ego vehicle."),
    ],
)
def test_tag_collection_carries_one_taxonomy(taxonomy):
    tags = drive()
    tags.tag_taxonomy = taxonomy
    assert T4SceneTags.from_proto(tags.to_proto()).tag_taxonomy == taxonomy
