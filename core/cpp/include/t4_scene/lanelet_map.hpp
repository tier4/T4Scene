#pragma once

#include <lanelet2_core/LaneletMap.h>
#include <t4_scene/scene.hpp>

namespace t4::scene {
// Native map order, including every traffic light controlling this lane.
inline std::vector<int64_t> traffic_light_group_ids(const MapData &map,
                                                    int64_t lane_id) {
  if (!map.lanelet_map)
    throw std::invalid_argument(
        "traffic_light_group_ids requires a loaded map");
  std::vector<int64_t> ids;
  for (const auto &reg :
       map.lanelet_map->laneletLayer.get(lane_id).regulatoryElements())
    if (reg->attributeOr("subtype", std::string{}) == "traffic_light")
      ids.push_back(reg->id());
  return ids;
}
} // namespace t4::scene
