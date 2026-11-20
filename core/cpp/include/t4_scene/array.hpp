#pragma once

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <variant>
#include <vector>

namespace t4::scene {

// IEEE binary16 storage, not an integer-valued tensor or an arithmetic type.
struct Float16 {
  uint16_t bits = 0;
};

namespace array_detail {
inline std::size_t count(const std::vector<uint64_t> &shape) {
  if (std::find(shape.begin(), shape.end(), 0) != shape.end())
    return 0;
  std::size_t n = 1;
  for (auto dimension : shape) {
    if (dimension > std::numeric_limits<std::size_t>::max() / n)
      throw std::overflow_error("array shape overflow");
    n *= dimension;
  }
  return n;
}
} // namespace array_detail

// Dense C-order CPU storage. Copies and row slices share data; clone() is the
// explicit boundary for independent writes. No hidden copy on mutable access.
template <typename T> class Array {
  static_assert(std::is_same_v<T, bool> || std::is_same_v<T, int8_t> ||
                    std::is_same_v<T, int16_t> || std::is_same_v<T, int32_t> ||
                    std::is_same_v<T, int64_t> || std::is_same_v<T, uint8_t> ||
                    std::is_same_v<T, uint16_t> ||
                    std::is_same_v<T, uint32_t> ||
                    std::is_same_v<T, uint64_t> || std::is_same_v<T, float> ||
                    std::is_same_v<T, double> || std::is_same_v<T, Float16>,
                "Array element type must be supported by the T4Scene contract");

public:
  using value_type = T;

  Array() : Array(std::vector<uint64_t>{0}) {}
  explicit Array(std::vector<uint64_t> shape)
      : shape_(std::move(shape)), size_(array_detail::count(shape_)),
        writable_(true) {
    if (size_ > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::overflow_error("array byte length overflow");
    std::shared_ptr<T> allocation(new T[size_](), std::default_delete<T[]>());
    data_ = allocation.get();
    owner_ = std::move(allocation);
  }

  static Array from_values(std::vector<T> values, std::vector<uint64_t> shape) {
    Array result(std::move(shape));
    if (result.size() != values.size())
      throw std::invalid_argument("shape does not match values");
    std::copy(values.begin(), values.end(), result.mutable_data());
    return result;
  }

  // Borrow a contiguous, native-endian CPU buffer with a retained owner.
  // The caller guarantees capacity, alignment and immutability of all aliases.
  static Array borrow(std::shared_ptr<const void> owner, const T *data,
                      std::vector<uint64_t> shape) {
    const auto size = array_detail::count(shape);
    if (!owner || (size && !data))
      throw std::invalid_argument(
          "borrow requires an owner and a valid buffer");
    if (size > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::overflow_error("array byte length overflow");
    if (data && reinterpret_cast<std::uintptr_t>(data) % alignof(T))
      throw std::invalid_argument("borrow requires aligned storage");
    return Array(std::move(owner), data, std::move(shape), size);
  }

  std::size_t size() const { return size_; }
  const std::vector<uint64_t> &shape() const { return shape_; }
  const T *data() const { return data_; }
  const std::shared_ptr<const void> &owner() const { return owner_; }
  bool is_writable() const { return writable_ && owner_.use_count() == 1; }

  // The returned pointer is a scoped borrow: finish writing before copying,
  // slicing, sharing, moving or destroying this Array. No concurrent writes.
  T *mutable_data() {
    if (!is_writable())
      throw std::logic_error(
          "array is shared or borrowed; clone it before writing");
    return const_cast<T *>(data_);
  }
  bool has_mask() const { return bool(mask_); }
  bool masked(std::size_t index) const {
    check(index);
    return mask_ && (*mask_)[mask_begin_ + index] != 0;
  }
  T at(std::size_t index) const {
    if (masked(index))
      throw std::invalid_argument("observation is masked");
    return data_[index];
  }
  std::optional<T> get(std::size_t index) const {
    return masked(index) ? std::nullopt : std::optional<T>(data_[index]);
  }
  void set(std::size_t index, T value) {
    check(index);
    mutable_data()[index] = value;
  }
  // Replaces only this handle's mask. A present empty/all-false mask is kept.
  void set_mask(std::vector<uint8_t> mask) {
    if (mask.size() != size_ ||
        std::any_of(mask.begin(), mask.end(), [](auto b) { return b > 1; }))
      throw std::invalid_argument("mask must have one 0/1 byte per element");
    mask_ = std::make_shared<const std::vector<uint8_t>>(std::move(mask));
    mask_begin_ = 0;
  }
  void clear_mask() {
    mask_.reset();
    mask_begin_ = 0;
  }

  Array clone() const {
    Array result(shape_);
    if (size_)
      std::copy_n(data_, size_, result.mutable_data());
    if (mask_)
      result.set_mask(std::vector<uint8_t>(
          mask_->begin() + mask_begin_, mask_->begin() + mask_begin_ + size_));
    return result;
  }
  Array slice_rows(std::size_t first, std::size_t count) const {
    if (shape_.empty() || first > shape_[0] || count > shape_[0] - first)
      throw std::out_of_range("array row slice out of range");
    const auto stride =
        shape_[0] ? size_ / shape_[0]
                  : array_detail::count({shape_.begin() + 1, shape_.end()});
    auto shape = shape_;
    shape[0] = count;
    return view(first * stride, count * stride, std::move(shape));
  }
  Array row(std::size_t index) const {
    if (shape_.empty() || index >= shape_[0])
      throw std::out_of_range("array row slice out of range");
    const auto stride = size_ / shape_[0];
    return view(index * stride, stride, {shape_.begin() + 1, shape_.end()});
  }

private:
  std::vector<uint64_t> shape_;
  std::size_t size_ = 0;
  std::shared_ptr<const void> owner_;
  const T *data_ = nullptr;
  bool writable_ = false;
  std::shared_ptr<const std::vector<uint8_t>> mask_;
  std::size_t mask_begin_ = 0;

  Array(std::shared_ptr<const void> owner, const T *data,
        std::vector<uint64_t> shape, std::size_t size)
      : shape_(std::move(shape)), size_(size), owner_(std::move(owner)),
        data_(data) {}
  Array view(std::size_t offset, std::size_t size,
             std::vector<uint64_t> shape) const {
    Array result(owner_, offset ? data_ + offset : data_, std::move(shape),
                 size);
    result.mask_ = mask_;
    result.mask_begin_ = mask_begin_ + offset;
    return result;
  }
  void check(std::size_t index) const {
    if (index >= size_)
      throw std::out_of_range("array index out of range");
  }
};

using NumericArray =
    std::variant<Array<bool>, Array<int8_t>, Array<int16_t>, Array<int32_t>,
                 Array<int64_t>, Array<uint8_t>, Array<uint16_t>,
                 Array<uint32_t>, Array<uint64_t>, Array<Float16>, Array<float>,
                 Array<double>>;

} // namespace t4::scene
