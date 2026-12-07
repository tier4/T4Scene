#pragma once

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <t4_scene/array.hpp>
#include <t4_scene/planning_output.hpp>
#include <unordered_map>
#include <vector>

namespace lanelet {
class LaneletMap;
}

namespace t4scene {

// Fixed values use native doubles in row-major order. Transforms include the
// homogeneous bottom row; coordinates and units follow the shared schema.
using Vector3 = std::array<double, 3>;
using Matrix3x3 = std::array<double, 9>;
using Pose2D = std::array<double, 3>; // x and y in metres, yaw in radians.
using Transform3D = std::array<double, 16>;
enum class MapScope { Unspecified, Full, Local };
// Who made a Scene's annotations: people; the vehicle's own perception output,
// recorded while driving (causal); or an offline auto-labeling model.
enum class AnnotationSource { Unspecified, Human, Online, AutoLabel };
using ModelDataValue = std::variant<NumericArray, std::string>;
using ModelData = std::unordered_map<std::string, ModelDataValue>;
using SliceModelData = std::function<std::optional<ModelData>(
    const ModelData &, std::size_t start, std::size_t stop)>;
using ReanchorModelData = std::function<std::optional<ModelData>(
    const ModelData &, const Transform3D &old_to_new)>;
struct T4Frame;

// Records own their metadata. Copying a record shares its array payloads;
// clone an individual array before editing a shared payload. Optional fields
// distinguish absence from a present empty collection or a known zero.

struct T4Scene;
using Tag = std::pair<std::string, std::string>;
enum class TagScope { Window, Anchor };
struct TagInterval {
  int64_t start_ns{}, end_ns{};
  std::vector<Tag> tags{};
  std::optional<int64_t> key_ns{};
  bool contains(int64_t time) const {
    return start_ns == end_ns ? time == start_ns
                              : start_ns <= time && time < end_ns;
  }
  bool meets(int64_t first, int64_t last) const {
    return start_ns <= last &&
           (start_ns == end_ns ? first <= start_ns : end_ns > first);
  }
};
struct TagSet {
  std::vector<Tag> sample{};
  std::vector<TagInterval> intervals{};
  void validate() const;
  std::vector<std::string> scene_tags(const T4Scene &,
                                      TagScope = TagScope::Window) const;
};
struct TagTaxonomy {
  std::string version;
  std::optional<std::string> description{};
};
struct LabelTaxonomy {
  std::string version;
  std::map<int64_t, std::string> mapping{};
};
struct SceneMetadata {
  std::string scene_id{};
  std::optional<std::string> recording_id{};
  TagSet tags{};
  // Nonempty when set: the vehicle that recorded the Scene, as its source names
  // it.
  std::optional<std::string> vehicle_id{};
  std::optional<LabelTaxonomy> label_taxonomy{};
  std::optional<TagTaxonomy> tag_taxonomy{};
};

struct EgoShape {
  // metres
  std::optional<double> length{};
  std::optional<double> width{};
  std::optional<double> wheel_base{};
  std::optional<double> base_link_to_front{};
  std::optional<double> base_link_to_rear_axle{};
};

struct EgoSequence {
  std::optional<EgoShape> shape{};
  // bool [T], no masked elements; absent means every time present.
  std::optional<Array<bool>> available{};
  // float64 [T], rad.
  std::optional<Array<double>> tire_steering_angles{};
  // float64 [T], rad.
  std::optional<Array<double>> steering_wheel_angles{};
  std::optional<Array<int64_t>> turn_indicators{};
  // float64 [T,4,4], vehicle-to-Scene transforms (partial translation allowed),
  // metres.
  std::optional<Array<double>> poses_3d{};
  // int64 [T], reference ns, masks mark unknown.
  std::optional<Array<int64_t>> odometry_timestamps_ns{};
  // int64 [T].
  std::optional<Array<int64_t>> acceleration_timestamps_ns{};
  // int64 [T].
  std::optional<Array<int64_t>> tire_steering_timestamps_ns{};
  // int64 [T].
  std::optional<Array<int64_t>> steering_wheel_timestamps_ns{};
  // int64 [T].
  std::optional<Array<int64_t>> turn_indicator_timestamps_ns{};
  // float64 [T,3], Scene axes, m/s.
  std::optional<Array<double>> velocities_3d{};
  // float64 [T,3], Scene axes, m/s^2.
  std::optional<Array<double>> accelerations_3d{};
  // float64 [T,3], Scene axes, rad/s.
  std::optional<Array<double>> angular_velocities_3d{};
  // float64 [T,3,3], covariance of the ego position in Scene axes, m^2.
  // Symmetric positive semidefinite; a row is fully known or fully masked.
  std::optional<Array<double>> position_covariances_3d{};
};

struct BoxObjects {
  // float64 [N,3], metres, Frame/Scene axes.
  std::optional<Array<double>> positions{};
  // float64 [N], yaw in Frame/Scene axes, radians.
  std::optional<Array<double>> headings{};
  // float64 [N,2], m/s, Frame/Scene axes.
  std::optional<Array<double>> velocities{};
  // float64 [N,2], m/s^2, Frame/Scene axes.
  std::optional<Array<double>> accelerations{};
  // int64 [N], public ObjectCategory values.
  std::optional<Array<int64_t>> labels{};
  // [N], known IDs unique across groups within a batch.
  std::optional<std::vector<std::optional<std::string>>> track_ids{};
  // float64 [N,4], object-to-Frame/Scene xyzw quaternion.
  std::optional<Array<double>> orientations{};
  // float64 [N,3], width/length/height in object axes, metres.
  std::optional<Array<double>> dimensions{};
};

struct CylinderObjects {
  // float64 [N,3], metres, Frame/Scene axes.
  std::optional<Array<double>> positions{};
  // float64 [N], yaw in Frame/Scene axes, radians.
  std::optional<Array<double>> headings{};
  // float64 [N,2], m/s, Frame/Scene axes.
  std::optional<Array<double>> velocities{};
  // float64 [N,2], m/s^2, Frame/Scene axes.
  std::optional<Array<double>> accelerations{};
  // int64 [N], public ObjectCategory values.
  std::optional<Array<int64_t>> labels{};
  // [N], known IDs unique across groups within a batch.
  std::optional<std::vector<std::optional<std::string>>> track_ids{};
  // float64 [N,4], object-to-Frame/Scene xyzw quaternion.
  std::optional<Array<double>> orientations{};
  // float64 [N,3], width/length/height in object axes, metres.
  std::optional<Array<double>> dimensions{};
};

struct PolygonObjects {
  // float64 [N,3], metres, Frame/Scene axes.
  std::optional<Array<double>> positions{};
  // float64 [N], yaw in Frame/Scene axes, radians.
  std::optional<Array<double>> headings{};
  // float64 [N,2], m/s, Frame/Scene axes.
  std::optional<Array<double>> velocities{};
  // float64 [N,2], m/s^2, Frame/Scene axes.
  std::optional<Array<double>> accelerations{};
  // int64 [N], public ObjectCategory values.
  std::optional<Array<int64_t>> labels{};
  // [N], known IDs unique across groups within a batch.
  std::optional<std::vector<std::optional<std::string>>> track_ids{};
  // float64 [N,4], object-to-Frame/Scene xyzw quaternion.
  std::optional<Array<double>> orientations{};
  // float64 [V,2], finite Frame/Scene XY metres; simple CCW rings, no
  // holes/closing duplicate.
  std::optional<Array<double>> vertices{};
  // int64 [N+1], known vertex boundaries.
  std::optional<Array<int64_t>> offsets{};
  // bool [N], known; false requires zero vertices.
  std::optional<Array<bool>> footprint_available{};
  // float64 [N], object-axis height, metres; not a 3D mesh.
  std::optional<Array<double>> heights{};
};

struct Objects {
  std::optional<BoxObjects> boxes{};
  std::optional<CylinderObjects> cylinders{};
  std::optional<PolygonObjects> polygons{};
  // Batch reference ns; unset for packed values.
  std::optional<int64_t> timestamp_ns{};
};

// SDK names used by v0.1.0 callers.
using Annotations = Objects;
using BoxAnnotations = BoxObjects;
using CylinderAnnotations = CylinderObjects;
using PolygonAnnotations = PolygonObjects;

struct PerceptionOutput {
  Objects objects{};
  std::optional<Array<double>> label_probabilities{}, existence_probabilities{};
  void validate() const;
};

struct SceneOutput {
  std::string scene_id{};
  int64_t timestamp_ns{};
  std::optional<std::vector<std::optional<PerceptionOutput>>>
      perception_output{};
  std::optional<PlanningOutput> planning_output{};
  static SceneOutput for_scene(const T4Scene &);
  bool is_for(const T4Scene &) const;
  void validate() const;
};
struct SceneOutputs {
  std::vector<SceneOutput> outputs{};
  const SceneOutput *find(const T4Scene &) const;
  void validate() const;
};

struct ObjectAnnotationSequence {
  // Each geometry group has its own packed object rows.
  Objects values{};
  // bool [T]; false=missing batch, true may be empty.
  Array<bool> available{};
  // int64 [T+1], required exactly when values.boxes exists.
  std::optional<Array<int64_t>> box_offsets{};
  // int64 [T+1].
  std::optional<Array<int64_t>> cylinder_offsets{};
  // int64 [T+1], time-to-object boundaries, not vertex boundaries.
  std::optional<Array<int64_t>> polygon_offsets{};
  // Who made the annotations; Unspecified: not stated.
  AnnotationSource source = AnnotationSource::Unspecified;
  // int64 [T], batch times; mask unknown times.
  std::optional<Array<int64_t>> timestamps_ns{};
};

struct MapData {
  // Encoded resource identity. May be empty for a native-only map.
  std::string sha256{};
  // Source provenance, e.g. original OSM + projection hash.
  std::optional<std::string> map_id{};
  // Map-to-world registration, not part of geometry bytes.
  std::optional<Pose2D> global_origin{};
  std::optional<Transform3D> global_origin_3d{};
  MapScope scope = MapScope::Unspecified;
  // Required; false means z is a planar placeholder.
  std::optional<bool> has_elevation{};
  std::shared_ptr<const lanelet::LaneletMap> lanelet_map{};
};

struct RouteSegment {
  // Nonempty alternatives; IDs refer to Scene.map.
  std::vector<int64_t> lane_ids{};
  // If present, must belong to this segment.
  std::optional<int64_t> preferred_lane_id{};
};

struct RouteData {
  // Route order; empty means an empty route.
  std::vector<RouteSegment> segments{};
  // Original message time, when supplied.
  std::optional<int64_t> timestamp_ns{};
};

struct RouteSequence {
  std::vector<RouteData> rows{};
  // int64 [T], -1 or an index into rows.
  Array<int64_t> indices{};
};

struct TrafficLights {
  // int64 [G], known regulatory-element IDs.
  std::optional<Array<int64_t>> group_ids{};
  // int64 [G+1], known boundaries from 0 to E.
  std::optional<Array<int64_t>> element_offsets{};
  // int64 [E]: unknown=0,red=1,yellow=2,green=3,white=4.
  std::optional<Array<int64_t>> element_colors{};
  // int64 [E]: unknown=0,circle=1,left=2,right=3,up=4,
  std::optional<Array<int64_t>> element_shapes{};
  // int64 [E]: unknown=0,off=1,on=2,flashing=3.
  std::optional<Array<int64_t>> element_statuses{};
  // float64 [E], unitless [0,1].
  std::optional<Array<double>> element_confidences{};
  // int64 [E], reference ns; masks mark unknown.
  std::optional<Array<int64_t>> element_timestamps_ns{};
  // Batch reference ns, also valid for observed empty sets.
  std::optional<int64_t> timestamp_ns{};
};

struct TrafficLightSequence {
  // Required packed observations, without one batch timestamp.
  TrafficLights values{};
  // Required int64 [T+1], known boundaries into group_ids.
  Array<int64_t> group_offsets{};
  // Required bool [T], known; false requires zero rows.
  Array<bool> available{};
  // Optional int64 [T], reference ns; masks mark unknown.
  std::optional<Array<int64_t>> timestamps_ns{};
};

struct Camera {
  std::string name{};
  // uint8 [H,W,3] RGB pixels, inline, uncompressed.
  std::optional<Array<uint8_t>> image{};
  // Camera -> ego.
  std::optional<Matrix3x3> camera2ego_rotation{};
  // Metres in ego axes.
  std::optional<Vector3> camera2ego_translation{};
  // Calibrated to image's resolution.
  std::optional<Matrix3x3> intrinsics{};
  // float64 [D], source camera-model coefficients.
  std::optional<Array<double>> distortion{};
  // Image reference time; may differ from Scene anchor.
  std::optional<int64_t> timestamp_ns{};
  std::optional<Objects> annotations{};
};

struct Cameras {
  // Register order is significant; names are unique.
  std::vector<Camera> cameras{};
};

struct Lidar {
  std::optional<Array<float>> lidar_pc{};
  // Cloud reference ns; compensation target when compensated.
  std::optional<int64_t> timestamp_ns{};
};

struct T4Scene {
  SceneMetadata scene_metadata{};
  Array<int64_t> timestamps_ns{};
  // Decision anchor on the grid; recorded future starts at current_index + 1.
  uint64_t current_index{};
  // int64 [T], original source indices; no masked elements.
  std::optional<Array<int64_t>> frame_indices{};
  std::optional<EgoSequence> ego{};
  std::optional<ObjectAnnotationSequence> object_annotations{};
  // Scene-to-world.
  std::optional<Transform3D> global_origin_3d{};
  // float64 [T,4,4] goal-to-Scene transforms.
  std::optional<Array<double>> goal_poses_3d{};
  // One static map for the interval; no map bytes in a Scene.
  std::optional<MapData> map{};
  // Optional timestamped routes; IDs refer to the static Scene map.
  std::optional<RouteSequence> routes{};
  std::optional<TrafficLightSequence> traffic_lights{};
  // Already-loaded pixels only; no implicit IO.
  std::optional<std::vector<std::optional<Cameras>>> cameras{};
  // Already-loaded arrays only; no implicit IO.
  std::optional<std::vector<std::optional<Lidar>>> lidar{};
  // Absent differs from a present empty dictionary.
  std::optional<ModelData> model_data{};
  // float64 [T,4,4] start-to-Scene transforms of the route each row follows.
  std::optional<Array<double>> start_poses_3d{};

  std::optional<SceneOutput> output{};

  std::size_t size() const { return timestamps_ns.size(); }
  void validate() const;
  // [start, stop) must retain the current row. Only nonempty model_data
  // requires a callback; its return value replaces the payload in the slice.
  T4Scene slice_time(std::size_t start, std::size_t stop) const;
  T4Scene slice_time(std::size_t start, std::size_t stop,
                     const SliceModelData &slice_model_data) const;
  // Planar origin (x, y, yaw) in the old Scene axes; omitted uses current ego.
  T4Scene reanchor(std::optional<Pose2D> origin = std::nullopt,
                   const ReanchorModelData &reanchor_model_data = {}) const;
  T4Frame frame_at(std::size_t index) const;
  T4Frame current_frame() const;
};

// A frame owns small metadata and shared array handles, so it outlives its
// originating Scene. Per-frame ego arrays remove the leading time dimension.
struct EgoStatus {
  std::optional<Array<double>> ego_pose_3d, ego_velocity_3d,
      ego_acceleration_3d, angular_velocity_3d;
  std::optional<double> tire_steering_angle, steering_wheel_angle;
  std::optional<int64_t> turn_indicator, odometry_timestamp_ns,
      acceleration_timestamp_ns, tire_steering_timestamp_ns,
      steering_wheel_timestamp_ns, turn_indicator_timestamp_ns;
  std::optional<EgoShape> ego_shape;
  // float64 [3,3], covariance of the ego position in Scene axes, m^2.
  std::optional<Array<double>> position_covariance_3d{};
};
struct T4Frame {
  int64_t timestamp_ns = 0;
  int64_t frame_index = 0;
  std::optional<EgoStatus> ego_status;
  std::optional<Objects> annotations;
  std::optional<TrafficLights> traffic_lights;
  std::optional<RouteData> route;
  std::optional<MapData> map;
  std::optional<Cameras> cameras;
  std::optional<Lidar> lidar;
  std::optional<Transform3D> global_origin_3d;
  std::optional<Array<double>> goal_pose_3d;
  std::optional<ModelData> model_data;
  std::optional<Array<double>> start_pose_3d{};
  std::optional<PerceptionOutput> perception_output{};
  std::optional<PlanningOutput> planning_output{};
};

} // namespace t4scene
