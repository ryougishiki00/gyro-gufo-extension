// TQ2_T trellis gate/up and down kernels against the vendored scalar codec.
// Rotated weights hold T·w, so every reference dots the decoded rows with
// the CPU-rotated input (T·x). No model weights are needed.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gyro/tq_ref.h"
#include "gyro/trellis.hpp"

namespace q = gufo::ext::flash_next_gyro::rocm;
namespace {

void CheckHip(hipError_t err, const char* what) {
  if (err != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(err));
}

std::uint32_t Next(std::uint32_t* s) {
  *s ^= *s << 13;
  *s ^= *s >> 17;
  *s ^= *s << 5;
  return *s;
}

class Arena {
public:
  ~Arena() {
    for (void* p : owned_)
      (void)hipFree(p);
  }
  template<typename T>
  T* Upload(const std::vector<T>& v) {
    void* p = nullptr;
    CheckHip(hipMalloc(&p, v.size() * sizeof(T) + 4096), "hipMalloc");
    owned_.push_back(p);
    CheckHip(hipMemcpy(p, v.data(), v.size() * sizeof(T),
                       hipMemcpyHostToDevice),
             "upload");
    return static_cast<T*>(p);
  }

private:
  std::vector<void*> owned_;
};

template<typename T>
std::vector<T> Download(const T* p, std::size_t n) {
  std::vector<T> v(n);
  CheckHip(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost),
           "download");
  return v;
}

/// Packed [experts][rows][k] blocks and their decoded rows.
struct Weights {
  std::vector<std::uint8_t> bytes;
  std::vector<float> rows;
};

Weights MakeWeights(std::size_t experts, std::size_t rows, std::size_t k,
                    std::uint32_t seed) {
  Weights w;
  const std::size_t blocks = experts * rows * (k / TQ_BLOCK);
  w.bytes.resize(blocks * 34);
  for (std::size_t b = 0; b < blocks; ++b) {
    const std::uint16_t d = tq_fp32_to_fp16(0.02F + 0.03F *
        static_cast<float>(Next(&seed) & 0xFFFFU) / 65535.0F);
    std::memcpy(w.bytes.data() + b * 34, &d, 2);
    for (int i = 0; i < 32; ++i)
      w.bytes[b * 34 + 2 + i] = static_cast<std::uint8_t>(Next(&seed));
  }
  w.rows.resize(experts * rows * k);
  if (tq_dequantize_row(TQ_TYPE_TQ2_T, w.bytes.data(), w.rows.data(),
                        static_cast<std::int64_t>(w.rows.size())) != 0)
    throw std::runtime_error("reference decode failed");
  return w;
}

std::vector<float> MakeRows(std::size_t rows, std::size_t k,
                            std::uint32_t seed) {
  std::vector<float> v(rows * k);
  for (auto& x : v)
    x = static_cast<float>(static_cast<int>(Next(&seed) & 0xFFFFU) - 32768) /
        32768.0F;
  return v;
}

std::vector<float> MakeSigns(std::size_t k, std::uint32_t seed) {
  std::vector<float> s(k);
  for (auto& x : s)
    x = (Next(&seed) & 1U) != 0 ? 1.0F : -1.0F;
  return s;
}

/// T·x of every row; empty signs give the identity.
std::vector<float> Rotate(std::vector<float> x, std::size_t k,
                          const std::vector<float>& signs) {
  if (signs.empty())
    return x;
  std::vector<std::int8_t> s(k);
  for (std::size_t i = 0; i < k; ++i)
    s[i] = signs[i] < 0 ? -1 : 1;
  for (std::size_t r = 0; r < x.size() / k; ++r)
    tq_hadamard_rotate(x.data() + r * k, static_cast<std::int64_t>(k),
                       TQ_BLOCK, s.data());
  return x;
}

double Dot(const float* w, const float* x, std::size_t k) {
  double sum = 0.0;
  for (std::size_t i = 0; i < k; ++i)
    sum += static_cast<double>(w[i]) * x[i];
  return sum;
}

void CheckClose(double got, double want, const char* what) {
  const double scale = std::max(1.0, std::fabs(want) * 8.0);
  if (std::fabs(got - want) > 1e-3 * scale)
    throw std::runtime_error(std::string("mismatch in ") + what +
                             ": got " + std::to_string(got) + " want " +
                             std::to_string(want));
}

}  // namespace

int main() {
  hipDeviceProp_t prop{};
  CheckHip(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
  constexpr std::size_t kExperts = 4;
  constexpr std::uint32_t kHidden = 2560;
  constexpr std::uint32_t kFfn = 640;
  constexpr std::uint32_t kDownRows = 256;
  constexpr std::uint32_t kTokens = 3;
  constexpr std::uint32_t kUsed = 4;
  constexpr std::uint32_t kSlots = kTokens * kUsed;

  Arena arena;
  const auto gate_w = MakeWeights(kExperts, kFfn, kHidden, 11);
  const auto up_w = MakeWeights(kExperts, kFfn, kHidden, 23);
  const auto down_w = MakeWeights(kExperts, kDownRows, kFfn, 37);
  const auto signs_h = MakeSigns(kHidden, 41);
  const auto signs_f = MakeSigns(kFfn, 43);
  auto x = MakeRows(kTokens, kHidden, 53);
  const auto xr = Rotate(x, kHidden, signs_h);
  const std::int32_t ids[kSlots] = {0, 1, 2, 3, 3, 2, 1, 0, 2, 0, 3, 1};

  auto* gate_d = arena.Upload(gate_w.bytes);
  auto* up_d = arena.Upload(up_w.bytes);
  auto* down_d = arena.Upload(down_w.bytes);
  auto* x_d = arena.Upload(x);
  auto* ids_d = arena.Upload(std::vector<std::int32_t>(ids, ids + kSlots));
  auto* sh_d = arena.Upload(signs_h);
  auto* sf_d = arena.Upload(signs_f);
  auto* cb_d = arena.Upload(std::vector<std::uint32_t>(
      reinterpret_cast<const std::uint32_t*>(tq_codebook_f16),
      reinterpret_cast<const std::uint32_t*>(tq_codebook_f16) +
          2 * TQ_CB_SIZE / 2));
  std::vector<float> gate_out(kSlots * kFfn, -1.0F);
  std::vector<float> up_out(kSlots * kFfn, -1.0F);
  std::vector<float> down_out(kSlots * kDownRows, -1.0F);
  auto* gate_o = arena.Upload(gate_out);
  auto* up_o = arena.Upload(up_out);
  auto* down_o = arena.Upload(down_out);

  hipStream_t stream = nullptr;
  CheckHip(hipStreamCreate(&stream), "hipStreamCreate");
  if (!q::TrellisGatedProj(gate_d, up_d, x_d, sh_d, cb_d, ids_d, gate_o, up_o,
                           kFfn, kHidden, kTokens, kUsed, stream))
    throw std::runtime_error("gated projection was rejected");

  // Form SwiGLU on the host: this is what the runner's own MoE does.
  auto g = Download(gate_o, gate_out.size());
  auto u = Download(up_o, up_out.size());
  std::vector<float> act(kSlots * kFfn);
  for (std::size_t i = 0; i < act.size(); ++i)
    act[i] = g[i] / (1.0F + std::exp(-g[i])) * u[i];
  for (std::size_t s = 0; s < kSlots; ++s) {
    const std::size_t e = static_cast<std::size_t>(ids[s]);
    for (std::uint32_t r = 0; r < kFfn; ++r) {
      CheckClose(g[s * kFfn + r],
                 Dot(gate_w.rows.data() + (e * kFfn + r) * kHidden,
                     xr.data() + (s / kUsed) * kHidden, kHidden),
                 "gate output");
      CheckClose(u[s * kFfn + r],
                 Dot(up_w.rows.data() + (e * kFfn + r) * kHidden,
                     xr.data() + (s / kUsed) * kHidden, kHidden),
                 "up output");
    }
  }

  auto* act_d = arena.Upload(act);
  const auto act_rot = Rotate(act, kFfn, signs_f);
  if (!q::TrellisDownVec(down_d, act_d, sf_d, cb_d, ids_d, down_o, kDownRows,
                         kFfn, kSlots, 1, stream))
    throw std::runtime_error("down projection was rejected");
  auto d = Download(down_o, down_out.size());
  for (std::size_t s = 0; s < kSlots; ++s) {
    const std::size_t e = static_cast<std::size_t>(ids[s]);
    for (std::uint32_t r = 0; r < kDownRows; r += 32) {
      CheckClose(d[s * kDownRows + r],
                 Dot(down_w.rows.data() + (e * kDownRows + r) * kFfn,
                     act_rot.data() + s * kFfn, kFfn),
                 "down output");
    }
  }
  CheckHip(hipStreamDestroy(stream), "hipStreamDestroy");
  std::cout << "PASS: TQ2_T gate/up and down kernels match the scalar codec on "
            << prop.gcnArchName << "\n";
  return 0;
}
