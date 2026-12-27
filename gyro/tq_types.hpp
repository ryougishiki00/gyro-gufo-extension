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
inline constexpr core::GgmlType kTQP5 =
    static_cast<core::GgmlType>(TQ_TYPE_TQP5);
inline constexpr core::GgmlType kTQP6 =
    static_cast<core::GgmlType>(TQ_TYPE_TQP6);
inline constexpr core::GgmlType kTQP7 =
    static_cast<core::GgmlType>(TQ_TYPE_TQP7);
inline constexpr std::size_t kBlock = TQ_BLOCK;
inline constexpr std::size_t kTQ2TBlockBytes = 34;

[[nodiscard]] constexpr std::uint16_t TypeId(core::GgmlType type) noexcept {
  return static_cast<std::uint16_t>(type);
}

[[nodiscard]] constexpr bool IsTQ2T(core::GgmlType type) noexcept {
  return TypeId(type) == TQ_TYPE_TQ2_T;
}

[[nodiscard]] constexpr bool IsTQP5(core::GgmlType type) noexcept {
  return TypeId(type) == TQ_TYPE_TQP5;
}

[[nodiscard]] constexpr bool IsTQP6(core::GgmlType type) noexcept {
  return TypeId(type) == TQ_TYPE_TQP6;
}

[[nodiscard]] constexpr bool IsTQP7(core::GgmlType type) noexcept {
  return TypeId(type) == TQ_TYPE_TQP7;
}

/// Pair-trellis TQP5/6/7: K bits per step, 64 steps, one codebook pair.
[[nodiscard]] constexpr bool IsTQP(core::GgmlType type) noexcept {
  return IsTQP5(type) || IsTQP6(type) || IsTQP7(type);
}

[[nodiscard]] constexpr int TqpK(core::GgmlType type) noexcept {
  return IsTQP5(type) ? 5 : IsTQP6(type) ? 6 : IsTQP7(type) ? 7 : 0;
}

/// The four Gyro trellis encodings the extension decodes.
[[nodiscard]] constexpr bool IsGyro(core::GgmlType type) noexcept {
  return IsTQ2T(type) || IsTQP(type);
}

[[nodiscard]] inline std::string_view TypeName(core::GgmlType type) noexcept {
  const auto* name = tq_type_name(TypeId(type));
  return name != nullptr ? std::string_view{name} : std::string_view{};
}

/// Encoded bytes for `elements` weights, or 0 when the type is not Gyro.
[[nodiscard]] inline std::size_t EncodedSizeBytes(core::GgmlType type,
                                                  std::uint64_t elements) noexcept {
  if (IsTQ2T(type))
    return tq_row_bytes(TQ_TYPE_TQ2_T, static_cast<std::int64_t>(elements));
  if (IsTQP(type))
    return tq_row_bytes(TypeId(type), static_cast<std::int64_t>(elements));
  return 0;
}

}  // namespace gufo::ext::flash_next_gyro

#endif  // GUFO_EXT_FLASH_NEXT_GYRO_TQ_TYPES_HPP_
