#ifndef GUFO_EXT_FLASH_NEXT_GYRO_PROBE_HPP_
#include <memory>
#define GUFO_EXT_FLASH_NEXT_GYRO_PROBE_HPP_

#include <string>
#include <string_view>

#include <gufo/ext/gguf_reader.hpp>

namespace gufo::ext::flash_next_gyro {

/// True for a Flash-Next artifact whose every trunk routed-expert tensor is
/// TQ2_T. A partly converted file belongs to neither provider.
[[nodiscard]] bool ProbeFlashNextGyroGguf(const ::gufo::core::GgufReader& reader);
[[nodiscard]] bool ProbeFlashNextGyro(std::string_view model_root);

/// Opens a single-file GGUF with core's unsized tensors allowed.
[[nodiscard]] std::unique_ptr<::gufo::core::GgufReader> OpenGyroModel(
    std::string_view path, std::string* error);

}  // namespace gufo::ext::flash_next_gyro

#endif  // GUFO_EXT_FLASH_NEXT_GYRO_PROBE_HPP_
