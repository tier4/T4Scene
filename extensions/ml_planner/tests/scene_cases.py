"""Construct self-contained model inputs without ROS, bag files, or private maps."""

from itertools import count

import numpy as np
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d, Polygon3d, TrafficLight
from t4scene import SceneMetadata, T4Frame, T4Scene
from t4scene.data.ego import EgoShape, EgoStatus, TurnIndicator
from t4scene.data.map import MapData
from t4scene.data.objects import (
    Annotations,
    BoxAnnotations,
    CylinderAnnotations,
    ObjectCategory,
    PolygonAnnotations,
)
from t4scene.data.route import RouteData, RouteSegment
from t4scene.data.traffic_light import SignalShape, SignalState, SignalStatus, TrafficLights

STEP_NS = 100_000_000
ANCHOR = 36
CASE_NAMES = ("urban", "registered_urban", "limits", "crowded")


def pose(x=0.0, y=0.0, z=0.0, yaw=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0, x], [s, c, 0.0, y], [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]])


class Geometry:
    def __init__(self):
        self.map = LaneletMap()
        self.ids = count(10_000)

    def points(self, xyz):
        return [Point3d(next(self.ids), *p) for p in xyz]

    def line(self, points, kind):
        result = LineString3d(next(self.ids), points)
        result.attributes["type"] = kind
        return result

    def lane(self, identity, start, end, *, kind="road", speed=None, turn=None, center=None):
        x, y, z = start
        dx, dy, dz = end
        left = self.line(self.points([(x, y + 1.6, z), (dx, dy + 1.6, dz)]), "line_thin")
        right = self.line(self.points([(x, y - 1.6, z), (dx, dy - 1.6, dz)]), "curbstone")
        lane = Lanelet(identity, left, right)
        lane.attributes["subtype"] = kind
        if speed is not None:
            lane.attributes["speed_limit"] = str(speed)
        if turn is not None:
            lane.attributes["turn_direction"] = turn
        if center is not None:
            custom = self.line(self.points(center[::-1]), "virtual")
            self.map.add(custom)
            lane.centerline = custom.invert()
        self.map.add(lane)
        return lane

    def signal(self, lane, identity):
        line = self.line(self.points([(22, -1, 0), (22, 3, 0), (22.2, 3.5, 0)]), "stop_line")
        rule = TrafficLight(identity, {"subtype": "traffic_light"}, [lane.leftBound], line)
        lane.addRegulatoryElement(rule)
        self.map.add(rule)

    def polygon(self, xyz):
        polygon = Polygon3d(next(self.ids), self.points(xyz))
        polygon.attributes["type"] = "intersection_area"
        self.map.add(polygon)

    def border(self, xyz):
        points = self.points(xyz)
        # One reversed line shares its endpoint with the next line.
        self.map.add(self.line(points[1::-1], "road_border"))
        self.map.add(self.line(points[1:], "road_border"))


def road_map(name, map_origin):
    geo = Geometry()
    if name in ("urban", "registered_urban"):
        first = geo.lane(
            10,
            (-16, 1, 0),
            (30, 1, 0),
            speed=36,
            turn="straight",
            center=[(-16, 0.8, 0), (9, 1.45, 0.2), (30, 1.9, 0.4)],
        )
        geo.signal(first, 900)
        second = geo.lane(11, (30, 1.9, 0.4), (78, 8, 1.3), speed=45, turn="left")
        geo.signal(second, 901)
        geo.lane(12, (-12, 6, 0), (64, 14, 1.4), speed=27, turn="right")
        geo.lane(13, (19, -6, 0), (19.5, 22, 0), kind="crosswalk")
        geo.lane(14, (-4, -10, 0), (18, -9, 0), kind="walkway")
        geo.polygon([(12, -4, 0), (20, -4, 0), (19, 8, 0), (10, 7, 0)])
        geo.polygon([(2, 3, 9), (8, 4, 9), (7, 9, 9), (1, 5, 9)])
        geo.border([(-11, -7, 0), (23, -4, 0.5), (29, -4.1, 0.5), (57, -3, 1)])
        geo.border([(46, 19, 0), (53, 20, 0), (64, 20.4, 0)])
    elif name == "limits":
        # Each row has a unique speed to make inclusion and order observable.
        for identity, (start, end) in enumerate(
            [
                ((-50, 20, 0), (-63, 20, 0)),
                ((-50.01, 25, 0), (-63, 25, 0)),
                ((150, 30, 0), (159, 30, 0)),
                ((150.01, 35, 0), (159, 35, 0)),
                ((10, 100, 0), (18, 100, 0)),
                ((10, -100.01, 0), (18, -100.01, 0)),
                ((2, 0, 4.09), (11, 0, 4.09)),
                ((2, 0, 4.11), (11, 0, 4.11)),
                ((50, 0, -6.49), (56, 0, -6.49)),
                ((50, 0, -6.51), (56, 0, -6.51)),
            ],
            20,
        ):
            geo.lane(identity, start, end, speed=identity * 3.6, center=[start, end])
        for x in (5, 13, 99):
            geo.map.add(geo.line(geo.points([(x, 1, 0), (x, -2.0, 0)]), "stop_line"))
    elif name == "lane_ties":
        # Same first centerline point, different downstream lane geometry and speed.
        # Add the numerically larger ID first and enough candidates to exceed 140 rows.
        geo.lane(30, (6, 0, 0), (12, 3, 0), speed=108)
        geo.lane(20, (6, 0, 0), (10, 1, 0), speed=72)
        for i in range(140):
            x = 0.42 * i + 16
            y = 0.065 * i + 3
            geo.lane(100 + i, (x, y, 0), (x + 6, y, 0), speed=3.6 * (i + 1))
    else:
        for i in range(146):
            x = 0.42 * i + 2
            y = 0.065 * i + 3
            geo.lane(10 + i, (x, y, 0), (x + 6, y, 0), speed=3.6 * (i + 1))
    return MapData(geo.map, scope="full", has_elevation=True, global_origin_3d=map_origin)


def object_group(cls, records, to_scene, angle):
    ids, positions, labels, dims = zip(*records, strict=True)
    positions = np.asarray(positions) @ to_scene[:3, :3].T + to_scene[:3, 3]
    # Deliberately differ from the Scene axes. Model heading comes from quaternion.
    yaw = np.linspace(0.04, 0.35, len(ids)) + angle
    orientations = np.column_stack((np.zeros((len(ids), 2)), np.sin(yaw / 2), np.cos(yaw / 2)))
    if cls is PolygonAnnotations:
        return cls(positions, labels=np.array(labels), track_ids=ids, orientations=orientations)
    dims = np.ma.masked_invalid(np.array(dims))
    return cls(
        positions,
        labels=np.array(labels),
        track_ids=ids,
        orientations=orientations,
        dimensions=dims,
    )


def annotations(name, i, time, to_scene, angle):
    if name in ("limits", "lane_ties"):
        return None
    car, human, bike = ObjectCategory.CAR, ObjectCategory.PEDESTRIAN, ObjectCategory.BICYCLE
    if name == "crowded":
        if i not in (ANCHOR - 4, ANCHOR):
            return None
        records = [
            (f"car-{k:03d}", (100 + 0.35 * k, 0, 0), car, (1.6, 3.9, 1.4))
            for k in reversed(range(327))
        ]
        return Annotations(
            timestamp_ns=time, boxes=object_group(BoxAnnotations, records, to_scene, angle)
        )
    # Two observations 0.5 s and 1.1 s older than their grid test source times.
    # The adapter fills history for selected IDs only, never uses future rows.
    if i in (13, 14, 25, 26):
        return None
    car_id = "through"
    x = 5 + (i - ANCHOR) * 0.06
    polygon_rows = (10, ANCHOR - 2)
    boxes = [] if i in polygon_rows else [(car_id, (x, 0, 0.2), car, (1.8, 4.4, 1.3))]
    if i > 15:
        boxes += [("crossing", (1.5, -4, 0.4), bike, (0.5, 1.7, 1.2))]
    if i == ANCHOR:
        # Equal distances are packed order, not lexicographic track-ID order.
        boxes += [
            ("z-first-at-tie", (3, 0, 0), car, (1.6, 4.2, 1.5)),
            ("a-second-at-tie", (0, 3, 0), car, (1.8, 4.5, 1.4)),
            ("masked-shape", (2, 2, 0), car, (np.nan, 4.4, 1.3)),
            ("masked-heading", (2, 1, 0), car, (1.8, 4.4, 1.3)),
            ("unsupported", (1, 0, 0), ObjectCategory.HAZARD, (1.8, 4.4, 1.3)),
            (None, (0, 1, 0), car, (1.8, 4.4, 1.3)),
        ]
    group = object_group(BoxAnnotations, boxes, to_scene, angle) if boxes else None
    if i == ANCHOR:
        group.orientations = np.ma.array(group.orientations, mask=False)
        group.orientations.mask[5] = True
    cylinders = object_group(
        CylinderAnnotations,
        [("walker", (1, 0, 0.3), human, (np.nan, 0.67, 1.75))],
        to_scene,
        angle,
    )
    polygon = (
        object_group(PolygonAnnotations, [(car_id, (7, 2, 0.1), car, None)], to_scene, angle)
        if i in polygon_rows
        else None
    )
    if i == 17:
        time -= 5 * STEP_NS
    elif i == 24:
        time -= 11 * STEP_NS
    return Annotations(boxes=group, cylinders=cylinders, polygons=polygon, timestamp_ns=time)


def signals(name, i, time):
    is_urban = name in ("urban", "registered_urban")
    ids = (
        ([900, 901] if i % 5 == 0 or i == ANCHOR else [901] if i % 5 <= 2 else [])
        if is_urban
        else []
    )
    main_color = (
        SignalState.GREEN
        if i < ANCHOR - 9
        else SignalState.YELLOW
        if i <= ANCHOR
        else SignalState.RED
    )
    observations = {
        900: [(main_color, SignalShape.CIRCLE, 0.95)],
        901: [
            (SignalState.RED, SignalShape.CIRCLE, 1.0),
            (SignalState.GREEN, SignalShape.LEFT_ARROW, 0.6),
            (SignalState.YELLOW, SignalShape.UP_RIGHT_ARROW, 0.4),
        ],
    }
    elements = [o for identity in ids for o in observations[identity]]
    return TrafficLights(
        group_ids=np.asarray(ids, dtype=np.int64),
        element_offsets=np.r_[0, np.cumsum([len(observations[k]) for k in ids], dtype=np.int64)],
        element_colors=np.array([e[0] for e in elements], dtype=np.int64),
        element_shapes=np.array([e[1] for e in elements], dtype=np.int64),
        element_statuses=np.repeat(int(SignalStatus.ON), len(elements)),
        element_confidences=np.asarray([e[2] for e in elements], dtype=float),
        # Some rows intentionally only have the batch timestamp.
        element_timestamps_ns=np.repeat(time, len(elements)) if i % 2 else None,
        timestamp_ns=time,
    )


def make_scene(name):
    start_ns = 1_700_000_001_000_000_000
    shape = EgoShape(length=4.27, width=1.92, wheel_base=2.36, base_link_to_front=3.11)
    urban = name in ("urban", "registered_urban")
    map_origin = pose(1000, -2000, 15, 0.37) if urban else pose()
    scene_origin = pose(998, -1997, 17, -0.41) if name == "registered_urban" else map_origin
    to_scene = np.linalg.inv(scene_origin) @ map_origin if name == "registered_urban" else pose()
    coordinate_angle = np.arctan2(to_scene[1, 0], to_scene[0, 0])
    map_data = road_map(name, map_origin)
    route_a = RouteData([RouteSegment([10, 12], 10), RouteSegment([11], 11)], start_ns)
    route_b = RouteData([RouteSegment([12], 12)], start_ns + 17 * STEP_NS)
    fixed_lane = {"crowded": 10, "lane_ties": 20}.get(name, 26)
    fixed_route = RouteData([RouteSegment([fixed_lane], fixed_lane)], start_ns)
    frames = []
    for i in range(ANCHOR + 81):
        t = start_ns + i * STEP_NS
        dyaw = (i - ANCHOR) * 0.003 if urban else 0
        ego = EgoStatus(
            ego_pose_3d=to_scene @ pose((i - ANCHOR) * 0.16, 0.0, 0.0, dyaw),
            ego_velocity_3d=to_scene[:3, :3] @ np.array([0.09 if i in (12, 13) else 2.4, 0.3, 0.1]),
            angular_velocity_3d=to_scene[:3, :3] @ np.array([0.01, 0.03, -1.12 if i % 3 else 0.3]),
            tire_steering_angle=0.014 + i * 0.0004,
            turn_indicator=TurnIndicator(1 + (i // 8) % 3),
            odometry_timestamp_ns=t,
            tire_steering_timestamp_ns=t,
            turn_indicator_timestamp_ns=t,
            ego_shape=shape,
        )
        if i == 11:
            ego = None
        elif i == 21:
            ego.ego_velocity_3d = np.ma.masked_all(3)
        goal = to_scene @ pose(69, 3, 0.9, 0.42)
        route = (route_b if 17 <= i < ANCHOR or i > ANCHOR else route_a) if urban else fixed_route
        frames.append(
            T4Frame(
                i,
                t,
                ego_status=ego,
                annotations=annotations(name, i, t, to_scene, coordinate_angle),
                map=map_data,
                route=route,
                goal_pose_3d=goal,
                traffic_lights=signals(name, i, t),
                global_origin_3d=scene_origin,
            )
        )
    return T4Scene.from_frames(
        SceneMetadata(name), frames[: ANCHOR + 1], future_frames=frames[ANCHOR + 1 :]
    )
