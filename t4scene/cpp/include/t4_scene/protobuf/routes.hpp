#pragma once

#include "t4_scene/protobuf/arrays.hpp"
#include "t4_scene/protobuf/t4_scene.pb.h"

namespace t4scene::protobuf {

// Borrowed from scene. Null selects no observation; an empty route is nonnull.
inline const wire::RouteData *route_at(const wire::T4Scene &scene,
                                     size_t row_index) {
  const ArrayView<int64_t> times(scene.timestamps_ns(), {-1});
  require(row_index < times.size(), "route row is outside Scene timestamps");
  if (!scene.has_routes())
    return nullptr;
  const auto &routes = scene.routes();
  require(routes.has_indices(), "route indices must be present");
  const ArrayView<int64_t> indices(routes.indices(), {int64_t(times.size())});
  const int64_t selected = indices.at(row_index);
  require(selected >= -1 && selected < routes.rows_size(), "route index out of range");
  return selected == -1 ? nullptr : &routes.rows(int(selected));
}

} // namespace t4scene::protobuf
