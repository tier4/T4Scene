#pragma once

// Optional adapter: include this header only in consumers that use xtensor.
#include <t4_scene/array.hpp>
#include <xtensor/xadapt.hpp>
#include <xtensor/xarray.hpp>

namespace t4::scene {

// Retain a dense row-major xtensor container as immutable CPU storage.
// No views/expressions: their data() can precede the logical start of a slice.
// The caller must stop mutating/resizing the container through other aliases.
template <class EC, xt::layout_type L, class SC, class Tag>
auto borrow_xtensor(
    std::shared_ptr<const xt::xarray_container<EC, L, SC, Tag>> tensor) {
  using T = typename EC::value_type;
  if (!tensor || !xt::is_contiguous_container<EC>::value ||
      tensor->layout() != xt::layout_type::row_major ||
      !xt::do_strides_match(tensor->shape(), tensor->strides(),
                            xt::layout_type::row_major, true))
    throw std::invalid_argument(
        "borrow_xtensor requires a contiguous row-major container");
  return Array<T>::borrow(tensor, tensor->data(),
                          {tensor->shape().begin(), tensor->shape().end()});
}

// Materialize an expression/view into independent writable C-order storage.
template <class E>
auto copy_from_xtensor(const xt::xexpression<E> &expression) {
  const auto &value = expression.derived_cast();
  using T = typename E::value_type;
  Array<T> out(
      std::vector<uint64_t>(value.shape().begin(), value.shape().end()));
  std::copy(value.template begin<xt::layout_type::row_major>(),
            value.template end<xt::layout_type::row_major>(),
            out.mutable_data());
  return out;
}

// Return a read-only xtensor adaptor retaining the array owner. Missing values
// require a consumer policy and cannot silently become ordinary numbers.
template <typename T> auto as_xtensor(const Array<T> &array) {
  if (array.has_mask())
    for (std::size_t i = 0; i < array.size(); ++i)
      if (array.masked(i))
        throw std::invalid_argument(
            "masked values need an explicit consumer policy");
  return xt::adapt_smart_ptr(array.data(), array.shape(),
                             std::shared_ptr<const void>(array.owner()));
}

} // namespace t4::scene
