// Binds the Gyro-M GGUF trunk to the public Flash-Next weight descriptors.
// It is upstream's weights.cpp with exactly one delta: the three routed
// expert tensors may be TQ2_T (GGML id 144), whose encoded size comes from
// the vendored codec and whose rotation signs live in the extension-owned
// format_state. Everything else is upstream's binding, unchanged.
#ifndef GUFO_EXT_FLASH_NEXT_GYRO_WEIGHTS_HPP_
#define GUFO_EXT_FLASH_NEXT_GYRO_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>

#include <gufo/ext/families/qwen/models/flash_next/config.hpp>
#include <gufo/ext/families/qwen/models/flash_next/weights.hpp>

#include "gyro/format.hpp"

namespace gufo::ext::flash_next_gyro {

using ::gufo::core::GgufReader;
using ::gufo::models::qwen38_flash_next::Config;
using ::gufo::models::qwen38_flash_next::HcMixer;
using ::gufo::models::qwen38_flash_next::LayerWeights;
using ::gufo::models::qwen38_flash_next::ModelWeights;
using ::gufo::models::qwen38_flash_next::MtpWeights;
using ::gufo::models::qwen38_flash_next::TensorRef;

/// Host-owned storage the bound descriptors point into: TQ2_T formats outlive
/// the binder, so both the descriptors and the decoded signs live here.
struct BindState {
  std::deque<TqFormat> formats;
  RotationState rotation;
};

[[nodiscard]] std::optional<ModelWeights> BindGyroTrunk(const GgufReader& reader,
                                                        BindState* state,
                                                        std::string* error);

[[nodiscard]] std::optional<MtpWeights> BindGyroMtp(const GgufReader& reader,
                                                    const Config& trunk,
                                                    std::string* error);

/// Encoded bytes of a bound TQ2_T TensorRef, or 0 for any other format.
[[nodiscard]] std::size_t GyroBytes(const TensorRef& t) noexcept;

}  // namespace gufo::ext::flash_next_gyro

#endif  // GUFO_EXT_FLASH_NEXT_GYRO_WEIGHTS_HPP_
