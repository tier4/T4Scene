#pragma once
#include "t4_scene/protobuf/arrays.hpp"
#include "t4_scene/protobuf/t4_scene.pb.h"
#include <string>

namespace t4scene::protobuf {
// Generic container validation only; a consumer defines its own keys/shapes.
inline void validate_model_data(const wire::ModelData &data) {
  for (const auto &entry : data.entries()) {
    try {
      const auto &value = entry.second;
      if (value.value_case() == wire::ModelDataValue::kText)
        continue;
      require(value.value_case() == wire::ModelDataValue::kTensor,
              "model_data entry has no supported value");
      const auto &array = value.tensor();
      switch (array.dtype()) {
      case wire::NumericArray::BOOL: {
        ArrayView<bool> checked(array);
        break;
      }
      case wire::NumericArray::INT8: {
        ArrayView<int8_t> checked(array);
        break;
      }
      case wire::NumericArray::INT16: {
        ArrayView<int16_t> checked(array);
        break;
      }
      case wire::NumericArray::INT32: {
        ArrayView<int32_t> checked(array);
        break;
      }
      case wire::NumericArray::INT64: {
        ArrayView<int64_t> checked(array);
        break;
      }
      case wire::NumericArray::UINT8: {
        ArrayView<uint8_t> checked(array);
        break;
      }
      case wire::NumericArray::UINT16: {
        ArrayView<uint16_t> checked(array);
        break;
      }
      case wire::NumericArray::UINT32: {
        ArrayView<uint32_t> checked(array);
        break;
      }
      case wire::NumericArray::UINT64: {
        ArrayView<uint64_t> checked(array);
        break;
      }
      case wire::NumericArray::FLOAT16: {
        ArrayView<::t4scene::Float16> checked(array);
        break;
      }
      case wire::NumericArray::FLOAT32: {
        ArrayView<float> checked(array);
        break;
      }
      case wire::NumericArray::FLOAT64: {
        ArrayView<double> checked(array);
        break;
      }
      default:
        throw std::invalid_argument("unsupported model_data array dtype");
      }
    } catch (const std::invalid_argument &error) {
      throw std::invalid_argument("model_data[" + entry.first +
                                  "]: " + error.what());
    }
  }
}
} // namespace t4scene::protobuf
