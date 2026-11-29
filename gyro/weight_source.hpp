#ifndef GUFO_EXT_FLASH_NEXT_GYRO_WEIGHT_SOURCE_HPP_
#define GUFO_EXT_FLASH_NEXT_GYRO_WEIGHT_SOURCE_HPP_

#include <memory>

#include <gufo/ext/families/qwen/models/flash_next/weight_source.hpp>

#include "gyro/weights.hpp"

namespace gufo::ext::flash_next_gyro {

/// Creates the source that reads a Gyro-M TQ2_T GGUF and a separate shared
/// Q8_0 MTP sidecar. Gufo owns the tokenizer, n-gram table, runtime and
/// drafting; this source only binds descriptors and uploads encoded experts.
[[nodiscard]] std::unique_ptr<::gufo::ext::qwen::flash_next::WeightSource>
CreateGyroWeightSource();

/// GGUF-level probe used by both the path and reader provider hooks.
[[nodiscard]] bool ProbeFlashNextGyroGguf(const ::gufo::core::GgufReader& reader);
[[nodiscard]] bool ProbeFlashNextGyro(std::string_view model_root);

}  // namespace gufo::ext::flash_next_gyro

#endif  // GUFO_EXT_FLASH_NEXT_GYRO_WEIGHT_SOURCE_HPP_
