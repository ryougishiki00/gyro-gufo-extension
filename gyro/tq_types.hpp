#ifndef GUFO_EXT_FLASH_NEXT_GYRO_TQ_TYPES_HPP_
#define GUFO_EXT_FLASH_NEXT_GYRO_TQ_TYPES_HPP_

#include <cstddef>
#include <cstdint>
#include <string_view>

#include <gufo/ext/gguf_reader.hpp>

#include "gyro/tq_ref.h"

namespace gufo::ext::flash_next_gyro {

/// Gyro trellis GGUF storage types (AgentionAI). Core does not name them, so
/// the reader is opened with `allow_unsized_tensors` and this header, plus the
/// vendored `tq_ref`, owns the layout.
inline constexpr core::GgmlType kTQ2T =
    static_cast<core::GgmlType>(TQ_TYPE_TQ2_T);
inline constexpr std::size_t kBlock = TQ_BLOCK;
inline constexpr std::size_t kTQ2TBlockBytes = 34;

[[nodiscard]] constexpr std::uint16_t TypeId(core::GgmlType type) noexcept {
  return static_cast<std::uint16_t>(type);
}

[[nodiscard]] constexpr bool IsTQ2T(core::GgmlType type) noexcept {
  return TypeId(type) == TQ_TYPE_TQ2_T;
}

[[nodiscard]] inline std::string_view TypeName(core::GgmlType type) noexcept {
  const auto* name = tq_type_name(TypeId(type));
  return name != nullptr ? std::string_view{name} : std::string_view{};
}

/// Encoded bytes for `elements` weights, or 0 when the type is not Gyro.
[[nodiscard]] inline std::size_t EncodedSizeBytes(core::GgmlType type,
                                                  std::uint64_t elements) noexcept {
  return IsTQ2T(type)
             ? tq_row_bytes(TQ_TYPE_TQ2_T, static_cast<std::int64_t>(elements))
             : 0;
}

}  // namespace gufo::ext::flash_next_gyro

#endif  // GUFO_EXT_FLASH_NEXT_GYRO_TQ_TYPES_HPP_
