#include "t4_scene/protobuf/maps.hpp"
#include <algorithm>
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/xml_parser.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <lanelet2_io/Io.h>
#include <lanelet2_io/Projection.h>
#include <locale>
#include <map>
#include <openssl/sha.h>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unistd.h>

namespace t4::scene::protobuf {
namespace pb = t4::devkit::experimental::v1;
namespace pt = boost::property_tree;
namespace {
struct TemporaryMapFile {
  std::string path;
  explicit TemporaryMapFile(const std::string &suffix) {
    std::string pattern = (std::filesystem::temp_directory_path() /
                           ("t4scene-map-XXXXXX" + suffix))
                              .string();
    const int fd = mkstemps(pattern.data(), static_cast<int>(suffix.size()));
    if (fd < 0)
      throw std::runtime_error("cannot create temporary map file");
    close(fd);
    path = std::move(pattern);
  }
  TemporaryMapFile(const TemporaryMapFile &) = delete;
  TemporaryMapFile &operator=(const TemporaryMapFile &) = delete;
  ~TemporaryMapFile() { std::remove(path.c_str()); }
};
std::string number(double value) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(17) << value;
  return out.str();
}
std::string resource_sha256(const std::string &data,
                            pb::MapResource::Encoding encoding) {
  const std::string bytes =
      std::string(encoding == pb::MapResource::LANELET2_BIN ? "lanelet2-bin"
                                                            : "lanelet2-osm") +
      std::string("\0local-meters\0", 14) + data;
  unsigned char digest[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size(),
         digest);
  std::ostringstream hex;
  for (auto byte : digest)
    hex << std::hex << std::setw(2) << std::setfill('0') << int(byte);
  return hex.str();
}
void verify_resource(const pb::MapResource &resource) {
  if (resource.encoding() == pb::MapResource::SIMPLE_LANELET2_SNAPSHOT) {
    throw std::invalid_argument(
        "SIMPLE_LANELET2_SNAPSHOT is not supported by the C++ map reader; "
        "export the map as LANELET2_OSM");
  }
  if ((resource.encoding() != pb::MapResource::LANELET2_OSM &&
       resource.encoding() != pb::MapResource::LANELET2_BIN) ||
      resource.projection() != pb::MapResource::LOCAL_METERS)
    throw std::invalid_argument(
        "unsupported native map encoding or projection");
  if (resource.data().empty() ||
      resource_sha256(resource.data(), resource.encoding()) !=
          resource.sha256())
    throw std::invalid_argument("map resource hash mismatch");
}
} // namespace

lanelet::LaneletMapPtr decode_map(const pb::MapResource &resource) {
  verify_resource(resource);
  if (resource.encoding() == pb::MapResource::LANELET2_BIN) {
    TemporaryMapFile file(".bin");
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(file.path, std::ios::binary);
    out.write(resource.data().data(), resource.data().size());
    out.close();
    return lanelet::load(file.path);
  }
  pt::ptree tree;
  std::istringstream input(resource.data());
  pt::read_xml(input, tree);
  auto &osm = tree.get_child("osm");
  lanelet::projection::SphericalMercatorProjector projector(
      lanelet::Origin({0, 0, 0}));
  std::map<lanelet::Id, lanelet::BasicPoint3d> coordinates;
  std::map<lanelet::Id, std::pair<lanelet::Id, bool>> centerlines;
  for (auto &item : osm) {
    if (item.first == "node") {
      std::map<std::string, std::string> tags;
      for (const auto &tag : item.second)
        if (tag.first == "tag")
          tags[tag.second.get<std::string>("<xmlattr>.k")] =
              tag.second.get<std::string>("<xmlattr>.v");
      for (const auto &key : {"local_x", "local_y", "ele"})
        if (!tags.count(key))
          throw std::invalid_argument("map node is missing local coordinates");
      auto coordinate = [&tags](const char *key) {
        std::istringstream in(tags.at(key));
        in.imbue(std::locale::classic());
        double value;
        if (!(in >> value) || !(in >> std::ws).eof())
          throw std::invalid_argument(std::string("invalid map coordinate: ") +
                                      key);
        return value;
      };
      lanelet::BasicPoint3d point(coordinate("local_x"), coordinate("local_y"),
                                  coordinate("ele"));
      if (!point.allFinite())
        throw std::invalid_argument("nonfinite map coordinate");
      const auto gps = projector.reverse(point);
      if ((projector.forward(gps) - point).head<2>().norm() > 1e-6)
        throw std::invalid_argument(
            "map coordinate exceeds LOCAL_METERS extent");
      coordinates.emplace(item.second.get<lanelet::Id>("<xmlattr>.id"), point);
      item.second.put("<xmlattr>.lat", number(gps.lat));
      item.second.put("<xmlattr>.lon", number(gps.lon));
    } else if (item.first == "relation") {
      bool has_direction = false, inverted = false;
      lanelet::Id center = 0;
      bool has_center = false;
      for (auto it = item.second.begin(); it != item.second.end();) {
        if (it->first == "member" &&
            it->second.get<std::string>("<xmlattr>.role", "") == "centerline") {
          center = it->second.get<lanelet::Id>("<xmlattr>.ref");
          has_center = true;
        }
        if (it->first == "tag" &&
            it->second.get<std::string>("<xmlattr>.k", "") ==
                "devkit:centerline_inverted") {
          auto direction = it->second.get<std::string>("<xmlattr>.v");
          if (direction != "yes" && direction != "no")
            throw std::invalid_argument("invalid centerline direction");
          has_direction = true;
          inverted = direction == "yes";
          it = item.second.erase(it);
        } else
          ++it;
      }
      if (has_direction && !has_center)
        throw std::invalid_argument("centerline direction without member");
      if (has_center) {
        if (!has_direction)
          throw std::invalid_argument("custom centerline requires direction");
        centerlines.emplace(item.second.get<lanelet::Id>("<xmlattr>.id"),
                            std::make_pair(center, inverted));
      }
    }
  }
  TemporaryMapFile file(".osm");
  pt::write_xml(file.path, tree);
  lanelet::ErrorMessages errors;
  auto map = lanelet::load(file.path, projector, &errors);
  if (!errors.empty())
    throw std::invalid_argument("incomplete native map load: " +
                                errors.front());
  for (auto point : map->pointLayer)
    point.basicPoint() = coordinates.at(point.id());
  for (auto lane : map->laneletLayer)
    lane.resetCache();
  for (const auto &[id, spec] : centerlines) {
    auto line = map->lineStringLayer.get(spec.first);
    map->laneletLayer.get(id).setCenterline(spec.second ? line.invert() : line);
  }
  // Rebuild spatial indices after restoring coordinates; retain all primitive
  // layers.
  auto rebuilt = std::make_shared<lanelet::LaneletMap>();
  for (auto point : map->pointLayer)
    rebuilt->add(point);
  for (auto line : map->lineStringLayer)
    rebuilt->add(line);
  for (auto polygon : map->polygonLayer)
    rebuilt->add(polygon);
  for (auto rule : map->regulatoryElementLayer)
    rebuilt->add(rule);
  for (auto lane : map->laneletLayer)
    rebuilt->add(lane);
  for (auto area : map->areaLayer)
    rebuilt->add(area);
  return rebuilt;
}

static std::string encode_osm(const lanelet::LaneletMap &map) {
  TemporaryMapFile file(".osm");
  lanelet::projection::SphericalMercatorProjector projector(
      lanelet::Origin({0, 0, 0}));
  lanelet::ErrorMessages errors;
  lanelet::write(file.path, map, projector, &errors);
  if (!errors.empty())
    throw std::invalid_argument("incomplete map write: " + errors.front());
  pt::ptree tree;
  pt::read_xml(file.path, tree);
  auto tag = [](pt::ptree &node, const std::string &key,
                const std::string &value) {
    for (auto it = node.begin(); it != node.end();) {
      if (it->first == "tag" &&
          it->second.get<std::string>("<xmlattr>.k", "") == key)
        it = node.erase(it);
      else
        ++it;
    }
    pt::ptree entry;
    entry.put("<xmlattr>.k", key);
    entry.put("<xmlattr>.v", value);
    node.add_child("tag", entry);
  };
  for (auto &item : tree.get_child("osm")) {
    const auto id = item.second.get<lanelet::Id>("<xmlattr>.id", 0);
    if (item.first == "node") {
      const auto point = map.pointLayer.get(id).basicPoint();
      if (!point.allFinite())
        throw std::invalid_argument("nonfinite map coordinate");
      tag(item.second, "local_x", number(point.x()));
      tag(item.second, "local_y", number(point.y()));
      tag(item.second, "ele", number(point.z()));
    } else if (item.first == "relation" && map.laneletLayer.exists(id)) {
      const auto lane = map.laneletLayer.get(id);
      if (lane.hasCustomCenterline())
        tag(item.second, "devkit:centerline_inverted",
            lane.centerline().inverted() ? "yes" : "no");
    }
  }
  std::ostringstream output;
  pt::write_xml(output, tree);
  return output.str();
}

pb::MapResource encode_map(const lanelet::LaneletMap &map) {
  return encode_map(map, pb::MapResource::LANELET2_OSM);
}

pb::MapResource encode_map(const lanelet::LaneletMap &map,
                           pb::MapResource::Encoding encoding) {
  pb::MapResource resource;
  if (encoding == pb::MapResource::LANELET2_BIN) {
    TemporaryMapFile file(".bin");
    lanelet::write(file.path, map);
    std::ifstream input(file.path, std::ios::binary | std::ios::ate);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    auto &bytes = *resource.mutable_data();
    bytes.resize(static_cast<std::size_t>(input.tellg()));
    input.seekg(0);
    input.read(bytes.data(), bytes.size());
  } else if (encoding == pb::MapResource::LANELET2_OSM) {
    resource.set_data(encode_osm(map));
  } else {
    throw std::invalid_argument("unsupported C++ map encoding");
  }
  resource.set_encoding(encoding);
  resource.set_projection(pb::MapResource::LOCAL_METERS);
  resource.set_sha256(resource_sha256(resource.data(), resource.encoding()));
  return resource;
}

MapResourceStore::MapResourceStore(std::size_t capacity)
    : MapResourceStore(pb::MapResource::LANELET2_OSM, capacity) {}

MapResourceStore::MapResourceStore(pb::MapResource::Encoding encoding,
                                   std::size_t capacity)
    : encoding_(encoding), capacity_(capacity) {
  if (encoding != pb::MapResource::LANELET2_OSM &&
      encoding != pb::MapResource::LANELET2_BIN)
    throw std::invalid_argument("unsupported C++ map encoding");
  if (capacity == 0)
    throw std::invalid_argument("map capacity must be positive");
}

void MapResourceStore::touch(const std::string &key) const {
  auto hit = std::find(recency_.begin(), recency_.end(), key);
  if (hit != recency_.end())
    std::rotate(hit, hit + 1, recency_.end());
}
void MapResourceStore::bind(
    const std::shared_ptr<const lanelet::LaneletMap> &map,
    const std::string &key) {
  if (!bindings_.empty() && bindings_.back().key == key &&
      bindings_.back().map.lock() == map)
    return;
  bindings_.erase(
      std::remove_if(bindings_.begin(), bindings_.end(), [&](const Binding &b) {
        const auto native = b.map.lock();
        return !native || (native == map && b.key == key);
      }),
      bindings_.end());
  bindings_.push_back({map, key});
}

void MapResourceStore::add(Entry entry) {
  const auto &key = entry.resource.sha256();
  auto hit =
      std::find_if(entries_.begin(), entries_.end(),
                   [&](const Entry &e) { return e.resource.sha256() == key; });
  bind(entry.map, key);
  if (hit != entries_.end()) {
    *hit = std::move(entry);
    touch(hit->resource.sha256());
    return;
  }
  recency_.push_back(key);
  entries_.push_back(std::move(entry));
  if (recency_.size() > capacity_) {
    const auto &evicted = recency_.front();
    auto victim = std::find_if(entries_.begin(), entries_.end(), [&](const Entry &e) {
      return e.resource.sha256() == evicted;
    });
    entries_.erase(victim);
    bindings_.erase(
        std::remove_if(bindings_.begin(), bindings_.end(),
                       [&](const Binding &b) { return b.key == evicted; }),
        bindings_.end());
    recency_.pop_front();
  }
}

wire::MapResource
MapResourceStore::export_map(std::shared_ptr<const lanelet::LaneletMap> map) {
  if (!map)
    throw std::invalid_argument("cannot export a null map");
  bool preferred = true;
  for (auto binding = bindings_.rbegin(); binding != bindings_.rend(); ++binding) {
    if (binding->map.lock() != map)
      continue;
    for (const auto &entry : entries_) {
      if (entry.resource.sha256() == binding->key &&
          entry.resource.encoding() == encoding_) {
        if (!preferred)
          bind(map, entry.resource.sha256());
        touch(entry.resource.sha256());
        return entry.resource;
      }
    }
    preferred = false;
  }
  auto resource = encode_map(*map, encoding_);
  add({std::move(map), resource});
  return resource;
}

std::string
MapResourceStore::adopt(std::shared_ptr<const lanelet::LaneletMap> map,
                        const wire::MapResource &resource) {
  if (!map)
    throw std::invalid_argument("cannot adopt a null map");
  verify_resource(resource);
  add({std::move(map), resource});
  return resource.sha256();
}

void MapResourceStore::register_resource(const wire::MapResource &resource) {
  for (const auto &entry : entries_) {
    if (entry.resource.sha256() == resource.sha256()) {
      if (entry.resource.encoding() != resource.encoding() ||
          entry.resource.projection() != resource.projection() ||
          entry.resource.data() != resource.data())
        throw std::invalid_argument("map resource content mismatch");
      touch(resource.sha256());
      return;
    }
  }
  add({decode_map(resource), resource});
}

std::shared_ptr<const lanelet::LaneletMap>
MapResourceStore::resolve(const std::string &key) const {
  for (auto it = entries_.rbegin(); it != entries_.rend(); ++it)
    if (it->resource.sha256() == key) {
      touch(key);
      return it->map;
    }
  throw std::out_of_range("unregistered map resource: " + key);
}

std::string MapResourceStore::key_for(
    const std::shared_ptr<const lanelet::LaneletMap> &map) const {
  for (auto it = bindings_.rbegin(); map && it != bindings_.rend(); ++it)
    if (it->map.lock() == map) {
      touch(it->key);
      return it->key;
    }
  throw std::out_of_range("unregistered native map; call export_map first");
}
} // namespace t4::scene::protobuf
