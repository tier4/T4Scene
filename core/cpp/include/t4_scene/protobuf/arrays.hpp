#pragma once
#include "t4_scene/array.hpp"
#include "t4_scene/protobuf/t4_scene.pb.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace t4::scene::protobuf {
namespace wire = t4::devkit::experimental::v1;
template <typename T> constexpr wire::NumericArray::DType dtype();
#define T4_DTYPE(T, D)                                                         \
  template <> constexpr auto dtype<T>()->wire::NumericArray::DType {           \
    return wire::NumericArray::D;                                              \
  }
T4_DTYPE(bool, BOOL)
T4_DTYPE(int8_t, INT8)
T4_DTYPE(int16_t, INT16)
T4_DTYPE(int32_t, INT32)
T4_DTYPE(int64_t, INT64)
T4_DTYPE(uint8_t, UINT8)
T4_DTYPE(uint16_t, UINT16)
T4_DTYPE(uint32_t, UINT32)
T4_DTYPE(uint64_t, UINT64)
T4_DTYPE(Float16, FLOAT16)
T4_DTYPE(float, FLOAT32)
T4_DTYPE(double, FLOAT64)
#undef T4_DTYPE
inline void require(bool ok, const char *message) {
  if (!ok)
    throw std::invalid_argument(message);
}
inline bool little_endian() {
  const uint16_t one = 1;
  return *reinterpret_cast<const uint8_t *>(&one) == 1;
}
inline size_t element_count(const std::vector<uint64_t> &shape) {
  if (std::find(shape.begin(), shape.end(), 0) != shape.end())
    return 0;
  size_t count = 1;
  for (auto n : shape) {
    require(n <= std::numeric_limits<size_t>::max() / count,
            "numeric shape overflow");
    count *= n;
  }
  return count;
}
template <typename T> class ArrayView {
  const wire::NumericArray &array_;
  size_t count_;

public:
  explicit ArrayView(const wire::NumericArray &array)
      : array_(array),
        count_(element_count({array.shape().begin(), array.shape().end()})) {
    require(array.dtype() == dtype<T>(), "missing/wrong numeric dtype");
    require(count_ <= std::numeric_limits<size_t>::max() / sizeof(T),
            "numeric byte length overflow");
    require(array.data().size() == count_ * sizeof(T),
            "wrong numeric byte length");
    require(!array.has_mask() || array.mask().size() == count_,
            "wrong mask length");
    if (array.has_mask())
      for (unsigned char b : array.mask())
        require(b <= 1, "invalid mask byte");
    if constexpr (std::is_same_v<T, bool>)
      for (unsigned char b : array.data())
        require(b <= 1, "invalid boolean byte");
  }
  ArrayView(const wire::NumericArray &array,
            std::initializer_list<int64_t> expected)
      : ArrayView(array) {
    require(array.shape_size() == static_cast<int>(expected.size()),
            "wrong numeric rank");
    size_t i = 0;
    for (auto n : expected) {
      require(n == -1 || (n >= 0 && array.shape(i) == static_cast<uint64_t>(n)),
              "wrong numeric shape");
      ++i;
    }
  }
  size_t size() const { return count_; }
  bool masked(size_t i) const {
    if (i >= count_)
      throw std::out_of_range("numeric index out of range");
    return array_.has_mask() && array_.mask()[i] != 0;
  }
  T at(size_t i) const {
    require(!masked(i), "required observation is masked");
    char bytes[sizeof(T)];
    std::memcpy(bytes, array_.data().data() + i * sizeof(T), sizeof(T));
    if (!little_endian())
      std::reverse(bytes, bytes + sizeof(T));
    T value;
    std::memcpy(&value, bytes, sizeof(T));
    return value;
  }
};
// A present all-false mask remains present. Missing entries have zeroed data
// bytes.
template <typename T>
wire::NumericArray to_array(const std::vector<T> &values,
                            const std::vector<uint64_t> &shape,
                            const std::vector<uint8_t> *mask = nullptr) {
  require(element_count(shape) == values.size(), "shape does not match values");
  require(!mask || mask->size() == values.size(), "wrong mask length");
  require(values.size() <= std::numeric_limits<size_t>::max() / sizeof(T),
          "numeric byte length overflow");
  wire::NumericArray array;
  array.set_dtype(dtype<T>());
  for (auto n : shape)
    array.add_shape(n);
  std::string bytes(values.size() * sizeof(T), '\0');
  for (size_t i = 0; i < values.size(); ++i) {
    if (mask)
      require((*mask)[i] <= 1, "invalid mask byte");
    if (mask && (*mask)[i])
      continue;
    T value = values[i];
    char raw[sizeof(T)];
    std::memcpy(raw, &value, sizeof(T));
    if (!little_endian())
      std::reverse(raw, raw + sizeof(T));
    std::memcpy(bytes.data() + i * sizeof(T), raw, sizeof(T));
  }
  array.set_data(std::move(bytes));
  if (mask)
    array.set_mask(std::string(mask->begin(), mask->end()));
  return array;
}
} // namespace t4::scene::protobuf
