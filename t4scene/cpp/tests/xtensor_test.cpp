#include <iostream>
#include <stdexcept>
#include <t4_scene/scene.hpp>
#include <t4_scene/xtensor.hpp>
#include <xtensor/xview.hpp>

int main() {
  using namespace t4::scene;
  // Transfer a computation result into a const owner before sharing it.
  auto tensor = std::make_shared<const xt::xarray<float>>(
      xt::xarray<float>{{1, 2, 3}, {4, 5, 6}});
  auto array = borrow_xtensor(tensor);
  if (array.data() != tensor->data())
    throw std::runtime_error("borrow copied data");
  tensor.reset();
  auto frame = array.row(1);
  auto values = as_xtensor(frame);
  if (values(2) != 6)
    throw std::runtime_error("shared storage lifetime failed");

  auto column = std::make_shared<const xt::xarray<float>>(
      xt::xarray<float>::from_shape({3, 1}));
  auto borrowed = borrow_xtensor(column);
  if (borrowed.data() != column->data() ||
      borrowed.shape() != std::vector<uint64_t>{3, 1})
    throw std::runtime_error("dense singleton axis lost its shape or storage");

  // A strided expression becomes contiguous only at an explicit copy boundary.
  auto edited = copy_from_xtensor(xt::view(values, xt::range(0, 3, 2)));
  edited.set(0, 40);
  if (frame.at(0) != 4 || edited.at(0) != 40)
    throw std::runtime_error("copy did not isolate edits");
  std::cout << "xtensor owner retained; strided copy edits are isolated\n";
}
