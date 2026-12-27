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
                    std::uint32_t seed, int type = TQ_TYPE_TQ2_T) {
  Weights w;
  const std::size_t blocks = experts * rows * (k / TQ_BLOCK);
  const std::size_t block_bytes = tq_block_bytes(type);
  w.bytes.resize(blocks * block_bytes);
  for (std::size_t b = 0; b < blocks; ++b) {
    const std::uint16_t d = tq_fp32_to_fp16(0.02F + 0.03F *
        static_cast<float>(Next(&seed) & 0xFFFFU) / 65535.0F);
    std::memcpy(w.bytes.data() + b * block_bytes, &d, 2);
    for (std::size_t i = 0; i + 2 < block_bytes; ++i)
      w.bytes[b * block_bytes + 2 + i] = static_cast<std::uint8_t>(Next(&seed));
  }
  w.rows.resize(experts * rows * k);
  if (tq_dequantize_row(type, w.bytes.data(), w.rows.data(),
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

void TestTqp(int tqp_k, int type, const char* label) {
  constexpr std::size_t kExperts = 2;
  constexpr std::uint32_t kHidden = 2560;
  constexpr std::uint32_t kFfn = 640;
  constexpr std::uint32_t kDownRows = 256;
  constexpr std::uint32_t kTokens = 40;
  constexpr std::uint32_t kUsed = 4;
  constexpr std::uint32_t kSlots = kTokens * kUsed;

  Arena arena;
  const auto gate_w = MakeWeights(kExperts, kFfn, kHidden, 101, type);
  const auto up_w = MakeWeights(kExperts, kFfn, kHidden, 103, type);
  const auto down_w = MakeWeights(kExperts, kDownRows, kFfn, 107, type);
  const auto signs_h = MakeSigns(kHidden, 109);
  const auto signs_f = MakeSigns(kFfn, 113);
  const auto x = MakeRows(kTokens, kHidden, 127);
  const auto xr = Rotate(x, kHidden, signs_h);
  std::vector<std::int32_t> ids(kSlots);
  for (std::uint32_t s = 0; s < kSlots; ++s)
    ids[s] = static_cast<std::int32_t>(s % kExperts);

  auto* gate_d = arena.Upload(gate_w.bytes);
  auto* up_d = arena.Upload(up_w.bytes);
  auto* down_d = arena.Upload(down_w.bytes);
  auto* x_d = arena.Upload(x);
  auto* ids_d = arena.Upload(ids);
  auto* sh_d = arena.Upload(signs_h);
  auto* sf_d = arena.Upload(signs_f);
  auto* cb_d = arena.Upload(std::vector<std::uint32_t>(
      reinterpret_cast<const std::uint32_t*>(tq_codebook_f16),
      reinterpret_cast<const std::uint32_t*>(tq_codebook_f16) +
          2 * TQ_CB_SIZE / 2));

  std::vector<float> gate_out(kSlots * kFfn, -1.0F);
  std::vector<float> up_out(kSlots * kFfn, -1.0F);
  auto* gate_o = arena.Upload(gate_out);
  auto* up_o = arena.Upload(up_out);
  hipStream_t stream = nullptr;
  CheckHip(hipStreamCreate(&stream), "hipStreamCreate");
  if (!q::TrellisGatedProj(gate_d, up_d, x_d, sh_d, cb_d, ids_d, gate_o, up_o,
                           kFfn, kHidden, kTokens, kUsed, stream, tqp_k))
    throw std::runtime_error("TQP6 gated projection was rejected");
  auto g = Download(gate_o, gate_out.size());
  auto u = Download(up_o, up_out.size());
  for (std::uint32_t s = 0; s < kSlots; ++s) {
    const std::size_t e = static_cast<std::size_t>(ids[s]);
    for (std::uint32_t r = 0; r < kFfn; r += 32) {
      CheckClose(g[s * kFfn + r],
                 Dot(gate_w.rows.data() + (e * kFfn + r) * kHidden,
                     xr.data() + (s / kUsed) * kHidden, kHidden),
                 "TQP6 gate output");
      CheckClose(u[s * kFfn + r],
                 Dot(up_w.rows.data() + (e * kFfn + r) * kHidden,
                     xr.data() + (s / kUsed) * kHidden, kHidden),
                 "TQP6 up output");
    }
  }

  auto* offsets_d = arena.Upload(std::vector<std::int32_t>(kExperts + 1));
  auto* sorted_d = arena.Upload(std::vector<std::int32_t>(kSlots));
  if (!q::TrellisBucket(ids_d, kSlots, kExperts, offsets_d, sorted_d, kSlots,
                        stream))
    throw std::runtime_error("TQP6 bucket sort was rejected");
  auto* xr_d = arena.Upload(std::vector<__half>(kTokens * kHidden));
  q::TrellisRotateRows(x_d, nullptr, xr_d, sh_d, kTokens, kHidden, stream);
  std::vector<float> gb_v(kSlots * kFfn, -1.0F);
  std::vector<float> ub_v(kSlots * kFfn, -1.0F);
  std::vector<float> gw_v(kSlots * kFfn, -1.0F);
  std::vector<float> uw_v(kSlots * kFfn, -1.0F);
  auto* gb_d = arena.Upload(gb_v);
  auto* ub_d = arena.Upload(ub_v);
  auto* gw_d = arena.Upload(gw_v);
  auto* uw_d = arena.Upload(uw_v);
  if (!q::TrellisGatedProjBucketed(
          gate_d, up_d, xr_d, cb_d, sorted_d, offsets_d, kExperts, gb_d, ub_d,
          kFfn, kHidden, kTokens, kUsed, stream, tqp_k))
    throw std::runtime_error("TQP6 bucketed gated projection was rejected");
  if (!q::TrellisGatedProjBucketedWmma(
          gate_d, up_d, xr_d, cb_d, sorted_d, offsets_d, kExperts, gw_d, uw_d,
          kFfn, kHidden, kTokens, kUsed, stream, tqp_k))
    throw std::runtime_error("TQP6 WMMA gated projection was rejected");
  auto gb = Download(gb_d, gb_v.size());
  auto ub = Download(ub_d, ub_v.size());
  auto gw = Download(gw_d, gw_v.size());
  auto uw = Download(uw_d, uw_v.size());
  double gate_diff = 0.0;
  double up_diff = 0.0;
  double wm_gate_diff = 0.0;
  double wm_up_diff = 0.0;
  for (std::size_t i = 0; i < g.size(); ++i) {
    gate_diff = std::max(gate_diff,
                         static_cast<double>(std::fabs(gb[i] - g[i])));
    up_diff = std::max(up_diff, static_cast<double>(std::fabs(ub[i] - u[i])));
    wm_gate_diff = std::max(
        wm_gate_diff, static_cast<double>(std::fabs(gw[i] - gb[i])));
    wm_up_diff =
        std::max(wm_up_diff, static_cast<double>(std::fabs(uw[i] - ub[i])));
  }
  if (gate_diff > 1e-4 || up_diff > 1e-4 || wm_gate_diff > 1e-4 ||
      wm_up_diff > 1e-4)
    throw std::runtime_error("TQP6 gate paths disagree");

  const auto act = MakeRows(kSlots, kFfn, 131);
  const auto act_rot = Rotate(act, kFfn, signs_f);
  auto* act_d = arena.Upload(act);
  auto* act_rot_d = arena.Upload(std::vector<__half>(kSlots * kFfn));
  q::TrellisRotateRows(act_d, nullptr, act_rot_d, sf_d, kSlots, kFfn, stream);
  std::vector<float> down_v(kSlots * kDownRows, -1.0F);
  std::vector<float> down_wm(kSlots * kDownRows, -1.0F);
  auto* down_v_d = arena.Upload(down_v);
  auto* down_wm_d = arena.Upload(down_wm);
  if (!q::TrellisDownVec(down_d, act_d, sf_d, cb_d, ids_d, down_v_d, kDownRows,
                         kFfn, kSlots, 1, stream, tqp_k))
    throw std::runtime_error("TQP6 down vector projection was rejected");
  if (!q::TrellisDownWmmaBucketed(
          down_d, act_rot_d, cb_d, sorted_d, offsets_d, kExperts, down_wm_d,
          kDownRows, kFfn, kSlots, stream, tqp_k))
    throw std::runtime_error("TQP6 WMMA down projection was rejected");
  auto dv = Download(down_v_d, down_v.size());
  auto dw = Download(down_wm_d, down_wm.size());
  double down_diff = 0.0;
  double wm_down_diff = 0.0;
  for (std::size_t i = 0; i < dv.size(); ++i) {
    down_diff =
        std::max(down_diff, static_cast<double>(std::fabs(dv[i] - dw[i])));
  }
  for (std::size_t s = 0; s < kSlots; ++s) {
    const std::size_t e = static_cast<std::size_t>(ids[s]);
    for (std::uint32_t r = 0; r < kDownRows; r += 32) {
      CheckClose(dv[s * kDownRows + r],
                 Dot(down_w.rows.data() + (e * kDownRows + r) * kFfn,
                     act_rot.data() + s * kFfn, kFfn),
                 "TQP6 down output");
    }
  }
  if (down_diff > 1e-4)
    throw std::runtime_error("TQP6 down WMMA and vector disagree");
  (void)wm_down_diff;
  std::cout << label << ": gate " << gate_diff << " up " << up_diff
            << " wmma gate " << wm_gate_diff << " wmma up " << wm_up_diff
            << " down " << down_diff << "\n";
  CheckHip(hipStreamDestroy(stream), "hipStreamDestroy");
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
  // Expert-bucketed prefill path (bucket sort + full-width gate/down groups).
  auto* offsets_d = arena.Upload(std::vector<std::int32_t>(kExperts + 1));
  auto* sorted_d = arena.Upload(std::vector<std::int32_t>(kSlots));
  if (!q::TrellisBucket(ids_d, kSlots, kExperts, offsets_d, sorted_d, kSlots,
                        stream))
    throw std::runtime_error("bucket sort was rejected");
  auto offsets = Download(offsets_d, kExperts + 1);
  auto sorted = Download(sorted_d, kSlots);
  for (std::uint32_t e = 0; e < kExperts; ++e) {
    if (offsets[e] > offsets[e + 1] || offsets[e + 1] > kSlots)
      throw std::runtime_error("bucket offsets are not monotonic");
    for (std::int32_t i = offsets[e]; i < offsets[e + 1]; ++i) {
      if (static_cast<std::uint32_t>(ids[sorted[i]]) != e)
        throw std::runtime_error("bucket sort placed an id in the wrong bucket");
    }
  }
  if (offsets[kExperts] != kSlots)
    throw std::runtime_error("bucket sort lost assignments");

  auto* xr_d = arena.Upload(std::vector<__half>(kTokens * kHidden));
  q::TrellisRotateRows(x_d, nullptr, xr_d, sh_d, kTokens, kHidden, stream);

  std::vector<float> gate_b(kSlots * kFfn, -1.0F);
  std::vector<float> up_b(kSlots * kFfn, -1.0F);
  std::vector<float> down_b(kSlots * kDownRows, -1.0F);
  auto* gate_b_d = arena.Upload(gate_b);
  auto* up_b_d = arena.Upload(up_b);
  auto* down_b_d = arena.Upload(down_b);
  if (!q::TrellisGatedProjBucketed(
          gate_d, up_d, xr_d, cb_d, sorted_d, offsets_d, kExperts, gate_b_d,
          up_b_d, kFfn, kHidden, kTokens, kUsed, stream))
    throw std::runtime_error("bucketed gated projection was rejected");
  auto gb = Download(gate_b_d, gate_b.size());
  auto ub = Download(up_b_d, up_b.size());
  for (std::size_t s = 0; s < kSlots; ++s) {
    const std::size_t e = static_cast<std::size_t>(ids[s]);
    for (std::uint32_t r = 0; r < kFfn; r += 32) {
      CheckClose(gb[s * kFfn + r],
                 Dot(gate_w.rows.data() + (e * kFfn + r) * kHidden,
                     xr.data() + (s / kUsed) * kHidden, kHidden),
                 "bucketed gate output");
      CheckClose(ub[s * kFfn + r],
                 Dot(up_w.rows.data() + (e * kFfn + r) * kHidden,
                     xr.data() + (s / kUsed) * kHidden, kHidden),
                 "bucketed up output");
    }
  }

  std::vector<float> gate_wm(kSlots * kFfn, -1.0F);
  std::vector<float> up_wm(kSlots * kFfn, -1.0F);
  auto* gate_wm_d = arena.Upload(gate_wm);
  auto* up_wm_d = arena.Upload(up_wm);
  if (!q::TrellisGatedProjBucketedWmma(
          gate_d, up_d, xr_d, cb_d, sorted_d, offsets_d, kExperts, gate_wm_d,
          up_wm_d, kFfn, kHidden, kTokens, kUsed, stream))
    throw std::runtime_error("WMMA bucketed gated projection was rejected");
  auto gwm = Download(gate_wm_d, gate_wm.size());
  auto uwm = Download(up_wm_d, up_wm.size());
  double wm_max_abs = 0.0;
  double wm_max_norm = 0.0;
  for (std::size_t s = 0; s < kSlots; ++s) {
    const std::size_t e = static_cast<std::size_t>(ids[s]);
    for (std::uint32_t r = 0; r < kFfn; ++r) {
      const double wg = Dot(gate_w.rows.data() + (e * kFfn + r) * kHidden,
                            xr.data() + (s / kUsed) * kHidden, kHidden);
      const double wu = Dot(up_w.rows.data() + (e * kFfn + r) * kHidden,
                            xr.data() + (s / kUsed) * kHidden, kHidden);
      const double dg = std::fabs(gwm[s * kFfn + r] - wg);
      const double du = std::fabs(uwm[s * kFfn + r] - wu);
      wm_max_abs = std::max(wm_max_abs, std::max(dg, du));
      wm_max_norm = std::max(wm_max_norm,
                             std::max(dg / std::max(1.0, std::fabs(wg)),
                                      du / std::max(1.0, std::fabs(wu))));
      if (dg > 2e-2 || du > 2e-2)
        throw std::runtime_error("WMMA output error too large");
    }
  }
  double wm_vec_max = 0.0;
  for (std::size_t i = 0; i < gate_wm.size(); ++i) {
    wm_vec_max = std::max(wm_vec_max,
                          static_cast<double>(std::fabs(gwm[i] - gb[i])));
    wm_vec_max = std::max(wm_vec_max,
                          static_cast<double>(std::fabs(uwm[i] - ub[i])));
  }
  if (wm_vec_max > 1e-4)
    throw std::runtime_error("WMMA and vector gate outputs disagree");
  std::cout << "WMMA max abs error " << wm_max_abs << " normalized "
            << wm_max_norm << " vs vector " << wm_vec_max << "\n";

  if (!q::TrellisDownVecBucketed(
          down_d, act_d, sf_d, cb_d, sorted_d, offsets_d, kExperts, down_b_d,
          kDownRows, kFfn, kSlots, stream))
    throw std::runtime_error("bucketed down projection was rejected");
  auto db = Download(down_b_d, down_b.size());
  for (std::size_t s = 0; s < kSlots; ++s) {
    const std::size_t e = static_cast<std::size_t>(ids[s]);
    for (std::uint32_t r = 0; r < kDownRows; r += 32) {
      CheckClose(db[s * kDownRows + r],
                 Dot(down_w.rows.data() + (e * kDownRows + r) * kFfn,
                     act_rot.data() + s * kFfn, kFfn),
                 "bucketed down output");
    }
  }

  auto* act_rot_d = arena.Upload(std::vector<__half>(kSlots * kFfn));
  q::TrellisRotateRows(act_d, nullptr, act_rot_d, sf_d, kSlots, kFfn, stream);
  std::vector<float> down_wm(kSlots * kDownRows, -1.0F);
  auto* down_wm_d = arena.Upload(down_wm);
  if (!q::TrellisDownWmmaBucketed(
          down_d, act_rot_d, cb_d, sorted_d, offsets_d, kExperts, down_wm_d,
          kDownRows, kFfn, kSlots, stream))
    throw std::runtime_error("WMMA bucketed down was rejected");
  auto dwm = Download(down_wm_d, down_wm.size());
  double dwm_vec_max = 0.0;
  for (std::size_t i = 0; i < dwm.size(); ++i)
    dwm_vec_max =
        std::max(dwm_vec_max, static_cast<double>(std::fabs(dwm[i] - db[i])));
  if (dwm_vec_max > 1e-4)
    throw std::runtime_error("WMMA and vector down outputs disagree");
  std::cout << "WMMA down vs vector max diff " << dwm_vec_max << "\n";

  // Large expert buckets (>128 slots per expert) exercise the two-token-tile
  // WMMA path, including the second 64-token tile and more than one 128-token
  // outer iteration.
  constexpr std::uint32_t kLargeTokens = 70;
  constexpr std::uint32_t kLargeUsed = 8;
  constexpr std::uint32_t kLargeSlots = kLargeTokens * kLargeUsed;
  std::vector<std::int32_t> ids_large(kLargeSlots);
  for (std::uint32_t s = 0; s < kLargeSlots; ++s)
    ids_large[s] = static_cast<std::int32_t>(s % kExperts);
  auto* ids_large_d = arena.Upload(ids_large);
  auto* offsets_large_d =
      arena.Upload(std::vector<std::int32_t>(kExperts + 1));
  auto* sorted_large_d = arena.Upload(std::vector<std::int32_t>(kLargeSlots));
  if (!q::TrellisBucket(ids_large_d, kLargeSlots,
                        static_cast<std::uint32_t>(kExperts), offsets_large_d,
                        sorted_large_d, kLargeSlots, stream))
    throw std::runtime_error("large bucket sort was rejected");
  auto x_large = MakeRows(kLargeTokens, kHidden, 61);
  auto* x_large_d = arena.Upload(x_large);
  auto* xr_large_d =
      arena.Upload(std::vector<__half>(kLargeTokens * kHidden));
  q::TrellisRotateRows(x_large_d, nullptr, xr_large_d, sh_d, kLargeTokens,
                       kHidden, stream);
  std::vector<float> gate_large_v(kLargeSlots * kFfn, -1.0F);
  std::vector<float> up_large_v(kLargeSlots * kFfn, -1.0F);
  std::vector<float> gate_large_wm(kLargeSlots * kFfn, -1.0F);
  std::vector<float> up_large_wm(kLargeSlots * kFfn, -1.0F);
  auto* gate_lv_d = arena.Upload(gate_large_v);
  auto* up_lv_d = arena.Upload(up_large_v);
  auto* gate_lw_d = arena.Upload(gate_large_wm);
  auto* up_lw_d = arena.Upload(up_large_wm);
  if (!q::TrellisGatedProjBucketed(
          gate_d, up_d, xr_large_d, cb_d, sorted_large_d, offsets_large_d,
          kExperts, gate_lv_d, up_lv_d, kFfn, kHidden, kLargeTokens,
          kLargeUsed, stream))
    throw std::runtime_error("large bucketed gated projection was rejected");
  if (!q::TrellisGatedProjBucketedWmma(
          gate_d, up_d, xr_large_d, cb_d, sorted_large_d, offsets_large_d,
          kExperts, gate_lw_d, up_lw_d, kFfn, kHidden, kLargeTokens,
          kLargeUsed, stream))
    throw std::runtime_error("large WMMA gated projection was rejected");
  auto g_lv = Download(gate_lv_d, gate_large_v.size());
  auto u_lv = Download(up_lv_d, up_large_v.size());
  auto g_lw = Download(gate_lw_d, gate_large_wm.size());
  auto u_lw = Download(up_lw_d, up_large_wm.size());
  double large_gate_diff = 0.0;
  double large_up_diff = 0.0;
  for (std::size_t i = 0; i < g_lv.size(); ++i) {
    large_gate_diff = std::max(
        large_gate_diff, static_cast<double>(std::fabs(g_lv[i] - g_lw[i])));
    large_up_diff = std::max(
        large_up_diff, static_cast<double>(std::fabs(u_lv[i] - u_lw[i])));
  }
  if (large_gate_diff > 1e-4 || large_up_diff > 1e-4)
    throw std::runtime_error("large WMMA and vector gate/up outputs disagree");

  const auto act_large = MakeRows(kLargeSlots, kFfn, 67);
  auto* act_large_d = arena.Upload(act_large);
  auto* act_large_rot_d =
      arena.Upload(std::vector<__half>(kLargeSlots * kFfn));
  q::TrellisRotateRows(act_large_d, nullptr, act_large_rot_d, sf_d, kLargeSlots,
                       kFfn, stream);
  std::vector<float> down_large_v(kLargeSlots * kDownRows, -1.0F);
  std::vector<float> down_large_wm(kLargeSlots * kDownRows, -1.0F);
  auto* down_lv_d = arena.Upload(down_large_v);
  auto* down_lw_d = arena.Upload(down_large_wm);
  if (!q::TrellisDownVecBucketed(
          down_d, act_large_d, sf_d, cb_d, sorted_large_d, offsets_large_d,
          kExperts, down_lv_d, kDownRows, kFfn, kLargeSlots, stream))
    throw std::runtime_error("large bucketed down projection was rejected");
  if (!q::TrellisDownWmmaBucketed(
          down_d, act_large_rot_d, cb_d, sorted_large_d, offsets_large_d,
          kExperts, down_lw_d, kDownRows, kFfn, kLargeSlots, stream))
    throw std::runtime_error("large WMMA down projection was rejected");
  auto d_lv = Download(down_lv_d, down_large_v.size());
  auto d_lw = Download(down_lw_d, down_large_wm.size());
  double large_down_diff = 0.0;
  for (std::size_t i = 0; i < d_lv.size(); ++i)
    large_down_diff = std::max(
        large_down_diff, static_cast<double>(std::fabs(d_lv[i] - d_lw[i])));
  if (large_down_diff > 1e-4)
    throw std::runtime_error("large WMMA and vector down outputs disagree");
  std::cout << "large buckets: gate " << large_gate_diff << " up "
            << large_up_diff << " down " << large_down_diff << "\n";

  TestTqp(5, TQ_TYPE_TQP5, "TQP5");
  TestTqp(6, TQ_TYPE_TQP6, "TQP6");
  TestTqp(7, TQ_TYPE_TQP7, "TQP7");
  CheckHip(hipStreamDestroy(stream), "hipStreamDestroy");
  std::cout << "PASS: TQ2_T/TQP5/TQP6/TQP7 gate/up and down kernels match the scalar codec on "
            << prop.gcnArchName << " (flat, bucketed and large-bucket paths)\n";
  return 0;
}
