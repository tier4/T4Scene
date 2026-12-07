#pragma once

#include <map>
#include <openssl/sha.h>
#include <stdexcept>
#include <string>

namespace t4scene {
// The caller supplies UTF-8 names and values that uniquely determine the input.
inline std::string
generate_scene_id(const std::map<std::string, std::string> &identity) {
  if (identity.empty() || identity.count("scene_id"))
    throw std::invalid_argument(
        "supply identity fields and exclude scene_id itself");
  std::string encoded = "t4scene.scene-id.v1";
  encoded.push_back('\0');
  for (const auto &[key, value] : identity) {
    if (key.empty())
      throw std::invalid_argument("identity field names must be nonempty");
    for (const auto *item : {&key, &value}) {
      encoded += std::to_string(item->size());
      encoded += ':';
      encoded += *item;
    }
  }
  unsigned char digest[SHA256_DIGEST_LENGTH];
  if (!SHA256(reinterpret_cast<const unsigned char *>(encoded.data()),
              encoded.size(), digest))
    throw std::runtime_error("could not compute Scene ID");
  constexpr char hex[] = "0123456789abcdef";
  std::string result;
  result.reserve(2 * SHA256_DIGEST_LENGTH);
  for (const auto byte : digest) {
    result += hex[byte >> 4];
    result += hex[byte & 15];
  }
  return result;
}
} // namespace t4scene
