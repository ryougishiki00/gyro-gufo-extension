// The vendored Gyro codec against fixed golden values from the reference
// implementation (tq_ref.c): block geometry, TQ2_T decode and the block-
// Hadamard rotation used by the trellis kernels. No GPU or model weights.
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "gyro/tq_types.hpp"

namespace {

namespace gyro = gufo::ext::flash_next_gyro;

void Require(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    std::abort();
  }
}

}  // namespace

int main() {
  Require(std::string(gyro::TypeName(gyro::kTQ2T)) == "TQ2_T",
          "TQ2_T type name");
  Require(tq_type_k(TQ_TYPE_TQ2_T) == 8, "TQ2_T trellis width");
  Require(gyro::kTQ2TBlockBytes == 34, "TQ2_T block bytes");
  Require(tq_row_bytes(TQ_TYPE_TQ2_T, 128) == 34, "one block is 34 bytes");
  Require(tq_row_bytes(TQ_TYPE_TQ2_T, 2560) == 680, "2560-wide row bytes");
  Require(gyro::EncodedSizeBytes(gyro::kTQ2T, 640) == 170,
          "640-wide expert row bytes");

  // Golden: one block, F16 scale 1.0 and code bytes 0..31.
  std::uint8_t block[34] = {};
  const std::uint16_t one = 0x3C00U;
  std::memcpy(block, &one, 2);
  for (int i = 0; i < 32; ++i)
    block[2 + i] = static_cast<std::uint8_t>(i);
  float out[128] = {};
  Require(tq_dequantize_row(TQ_TYPE_TQ2_T, block, out, 128) == 0,
          "reference decode");
  static constexpr float kGolden[8] = {
      0.457275391F, 0.0867919922F, 0.743164062F, -0.269775391F,
      1.06445312F, 0.164306641F, -0.899902344F, 0.365966797F};
  for (int i = 0; i < 8; ++i) {
    Require(std::fabs(out[i] - kGolden[i]) < 1e-6F,
            "decoded weight " + std::to_string(i));
  }

  // T is orthonormal: unrotate(rotate(v)) == v.
  float v[128];
  float original[128];
  std::int8_t signs[128];
  for (int i = 0; i < 128; ++i) {
    v[i] = static_cast<float>(i % 8) + 1.0F;
    original[i] = v[i];
    signs[i] = (i & 1) != 0 ? -1 : 1;
  }
  Require(tq_hadamard_rotate(v, 128, 128, signs) == 0, "rotate");
  Require(tq_hadamard_unrotate(v, 128, 128, signs) == 0, "unrotate");
  for (int i = 0; i < 128; ++i) {
    Require(std::fabs(v[i] - original[i]) < 1e-4F,
            "hadamard round trip " + std::to_string(i));
  }
  std::printf("PASS: Gyro codec goldens and Hadamard round trip\n");
  return 0;
}
