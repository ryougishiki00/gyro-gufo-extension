// Extension-owned description of a TQ2_T tensor and the artifact's
// block-Hadamard rotation. The public Flash-Next TensorRef has no field for
// Gyro's sign vector, so the binder stores one of these in `format_state`.
#ifndef GUFO_EXT_FLASH_NEXT_GYRO_FORMAT_HPP_
#define GUFO_EXT_FLASH_NEXT_GYRO_FORMAT_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gufo::ext::flash_next_gyro {

/// Which routed projection a bound TQ2_T tensor is.
enum class Role : std::uint8_t { kGate, kUp, kDown };

/// Stable, source-owned descriptor carried by TensorRef::format_state.
struct TqFormat {
  const float* signs{nullptr};   ///< Host signs of `width`, or null.
  std::uint32_t width{0};        ///< Reduction dimension of the tensor.
  std::uint32_t experts{0};      ///< Stacked expert matrices.
  std::size_t row_bytes{0};      ///< Encoded bytes of one expert row.
  Role role{Role::kGate};
  bool tqp6{false};              ///< TQP6 (TQ3) pair-trellis layout, 50 B block.
};

/// The artifact's `prism.hadamard.*` metadata, decoded once at bind time.
struct RotationState {
  static constexpr std::uint32_t kBlock = 128;
  std::vector<float> hidden;   ///< Signs over the reduction width of gate/up.
  std::vector<float> expert;   ///< Signs over the reduction width of down.
  std::vector<std::string> names;  ///< Tensor names listed as rotated.

  [[nodiscard]] const float* For(std::uint32_t width) const noexcept {
    if (!names.empty() && width == hidden.size())
      return hidden.data();
    if (!names.empty() && width == expert.size())
      return expert.data();
    return nullptr;
  }
};

[[nodiscard]] inline const TqFormat* FormatOf(const void* state) noexcept {
  return static_cast<const TqFormat*>(state);
}

}  // namespace gufo::ext::flash_next_gyro

#endif  // GUFO_EXT_FLASH_NEXT_GYRO_FORMAT_HPP_
