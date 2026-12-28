#include "gyro/stages.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "gyro/format.hpp"
#include "gyro/tq_ref.h"
#include "gyro/trellis.hpp"

namespace gufo::ext::flash_next_gyro {
namespace {

namespace fn = ::gufo::ext::qwen::qwen4exp;
namespace rocm = gufo::ext::flash_next_gyro::rocm;
using fn::LinearInput;
using fn::LinearJob;
using fn::StageContext;
using fn::Tensor;

constexpr std::size_t kCodebookBytes = 2 * TQ_CB_SIZE * sizeof(std::uint16_t);
constexpr std::uint32_t kMaxGroupSlots = 512;

[[nodiscard]] bool Fail(const StageContext& ctx, const char* message) {
  if (ctx.error != nullptr)
    *ctx.error = message;
  return false;
}

/// Device codebook and one sign vector per distinct bound width, all in the
/// executor-owned scratch (attached once, never allocated in a stage).
struct Layout {
  std::size_t codebook{0};
  std::size_t offsets{0};
  std::size_t sorted{0};
  std::size_t rotated{0};
  std::uint32_t num_experts{0};
  std::uint32_t max_slots{0};
  struct Signs {
    const float* host{nullptr};
    std::uint32_t width{0};
    std::size_t at{0};
  };
  std::vector<Signs> signs;
  std::size_t total{0};
  bool gyro{false};
};

Layout Plan(const fn::Limits& limits) {
  Layout p;
  const auto see = [&](const Tensor& t) {
    p.num_experts = std::max(p.num_experts, t.experts());
    const TqFormat* format = FormatOf(t.format_state());
    if (format == nullptr)
      return;
    p.gyro = true;
    if (format->signs == nullptr)
      return;
    for (const auto& s : p.signs)
      if (s.host == format->signs)
        return;
    p.signs.push_back({format->signs, format->width, 0});
  };
  const auto layer = [&](const fn::Layer& l) {
    if (!l.valid())
      return;
    see(l.tensor(fn::TensorId::kFfnGateExps));
    see(l.tensor(fn::TensorId::kFfnUpExps));
    see(l.tensor(fn::TensorId::kFfnDownExps));
  };
  for (const fn::Layer& l : limits.layers)
    layer(l);
  layer(limits.mtp);
  if (!p.gyro)
    return p;
  std::size_t at = 0;
  p.codebook = at;
  at = (at + kCodebookBytes + 255) / 256 * 256;
  for (auto& s : p.signs) {
    s.at = at;
    at = (at + static_cast<std::size_t>(s.width) * sizeof(float) + 255) / 256 *
         256;
  }
  p.max_slots = std::max<std::uint32_t>(1, limits.max_batch) * 32;
  p.offsets = at;
  at = (at + (static_cast<std::size_t>(p.num_experts) + 1) * sizeof(std::int32_t) +
              255) / 256 * 256;
  p.sorted = at;
  at = (at + static_cast<std::size_t>(p.max_slots) * sizeof(std::int32_t) + 255) /
           256 * 256;
  p.rotated = at;
  at = (at + static_cast<std::size_t>(std::max<std::uint32_t>(1, limits.max_batch)) *
                 2560 * sizeof(std::uint16_t) +
       255) /
       256 * 256;
  p.total = at;
  return p;
}

class GyroStages final : public fn::Stages {
public:
  [[nodiscard]] std::uint32_t Hooks() const override {
    return fn::kSteering;
  }

  [[nodiscard]] std::size_t ScratchBytes(const fn::Limits& limits) const override {
    return Plan(limits).total;
  }

  bool Attach(const fn::Attachment& a, std::string* error) override {
    const Layout layout = Plan(a.limits);
    if (!layout.gyro)
      return true;
    if (a.scratch == nullptr || a.scratch_bytes < layout.total) {
      if (error != nullptr)
        *error = "Gyro stage scratch is missing";
      return false;
    }
    auto* base = static_cast<std::uint8_t*>(a.scratch);
    codebook_ = reinterpret_cast<const std::uint32_t*>(base + layout.codebook);
    offsets_ = reinterpret_cast<std::int32_t*>(base + layout.offsets);
    sorted_ = reinterpret_cast<std::int32_t*>(base + layout.sorted);
    rotated_ = reinterpret_cast<__half*>(base + layout.rotated);
    num_experts_ = layout.num_experts;
    max_slots_ = layout.max_slots;
    device_signs_.clear();
    for (const auto& s : layout.signs) {
      auto* device = reinterpret_cast<float*>(base + s.at);
      device_signs_[s.host] = device;
      if (hipMemcpyAsync(device, s.host,
                         static_cast<std::size_t>(s.width) * sizeof(float),
                         hipMemcpyHostToDevice, a.stream) != hipSuccess) {
        if (error != nullptr)
          *error = "Gyro sign upload failed";
        return false;
      }
    }
    if (hipMemcpyAsync(const_cast<std::uint32_t*>(codebook_), tq_codebook_f16,
                       kCodebookBytes, hipMemcpyHostToDevice, a.stream) !=
            hipSuccess ||
        hipStreamSynchronize(a.stream) != hipSuccess) {
      if (error != nullptr)
        *error = "Gyro codebook upload failed";
      return false;
    }
    return true;
  }

  bool Linear(const StageContext& ctx, const Tensor& w, const LinearInput& in,
              float* out) override {
    const TqFormat* format = FormatOf(w.format_state());
    if (format == nullptr)
      return ctx.defaults.Linear(ctx, w, in, out);
    if (in.ids == nullptr)
      return Fail(ctx, "a dense projection has no Gyro trellis kernel");
    if (format->role != Role::kDown)
      return Fail(ctx, "a routed Gyro gate/up projection needs its pair");
    return Down(ctx, w, format, in, out);
  }

  bool LinearGroup(const StageContext& ctx,
                   std::span<const LinearJob> jobs,
                   const LinearInput& in) override {
    if (jobs.size() == 2 && in.ids != nullptr &&
        FormatOf(jobs[0].w.format_state()) != nullptr &&
        FormatOf(jobs[1].w.format_state()) != nullptr) {
      const TqFormat* gate = FormatOf(jobs[0].w.format_state());
      const TqFormat* up = FormatOf(jobs[1].w.format_state());
      if (gate->role == Role::kGate && up->role == Role::kUp)
        return Gated(ctx, jobs, in, gate);
      if (gate->role == Role::kUp && up->role == Role::kGate) {
        const std::array<LinearJob, 2> swapped{{
            {jobs[1].w, jobs[1].out}, {jobs[0].w, jobs[0].out}}};
        return Gated(ctx, std::span<const LinearJob>(swapped), in, up);
      }
    }
    for (const LinearJob& job : jobs)
      if (!Linear(ctx, job.w, in, job.out))
        return false;
    return true;
  }

private:
  [[nodiscard]] const float* Signs(const TqFormat* format) const noexcept {
    if (format->signs == nullptr)
      return nullptr;
    const auto found = device_signs_.find(format->signs);
    return found == device_signs_.end() ? nullptr : found->second;
  }

  /// Gated pair: raw gate and up rows, with the executor's SwiGLU following.
  bool Gated(const StageContext& ctx, std::span<const LinearJob> jobs,
             const LinearInput& in, const TqFormat* format) {
    const Tensor& gate = jobs[0].w;
    const Tensor& up = jobs[1].w;
    const std::uint32_t m = gate.rows();
    const std::uint32_t k = gate.cols();
    const std::uint32_t used = in.slots;
    const std::uint32_t chunk = std::max<std::uint32_t>(1, kMaxGroupSlots / used);
    const float* signs = Signs(format);
    if (format->signs != nullptr && signs == nullptr)
      return Fail(ctx, "Gyro gate signs were not attached");
    const std::uint64_t slot_count =
        static_cast<std::uint64_t>(in.rows) * used;
    if (slot_count > kMaxGroupSlots && num_experts_ != 0 &&
        slot_count <= max_slots_) {
      rocm::TrellisRotateRows(in.x, nullptr, rotated_, signs, in.rows, k,
                              ctx.stream);
      if (!rocm::TrellisBucket(in.ids, static_cast<std::uint32_t>(slot_count),
                               num_experts_, offsets_, sorted_, max_slots_,
                               ctx.stream))
        return Fail(ctx, "Gyro prefill bucket failed");
      if (!rocm::TrellisGatedProjBucketedWmma(
              gate.data(), up.data(), rotated_, codebook_, sorted_, offsets_,
              num_experts_, jobs[0].out, jobs[1].out, m, k, in.rows, used,
              ctx.stream, format->tqp_k))
        return Fail(ctx, "Gyro prefill gate/up projection failed");
      rocm::TrellisZeroInvalidRows(in.ids,
                                   static_cast<std::uint32_t>(slot_count),
                                   num_experts_, jobs[0].out, jobs[1].out, m,
                                   ctx.stream);
      return true;
    }
    for (std::uint32_t at = 0; at < in.rows; at += chunk) {
      const std::uint32_t rows = std::min(chunk, in.rows - at);
      const std::size_t slot_offset = static_cast<std::size_t>(at) * used * m;
      if (!rocm::TrellisGatedProj(
              gate.data(), up.data(), in.x + static_cast<std::size_t>(at) * k,
              signs, codebook_, in.ids + static_cast<std::size_t>(at) * used,
              jobs[0].out + slot_offset, jobs[1].out + slot_offset, m, k, rows,
              used, ctx.stream, format->tqp_k))
        return Fail(ctx, "Gyro trellis gate/up projection failed");
    }
    return true;
  }

  /// Routed down projection of one slot per row, after the executor's SwiGLU.
  bool Down(const StageContext& ctx, const Tensor& w, const TqFormat* format,
            const LinearInput& in, float* out) {
    const std::uint32_t m = w.rows();
    const std::uint32_t k = w.cols();
    const float* signs = Signs(format);
    if (format->signs != nullptr && signs == nullptr)
      return Fail(ctx, "Gyro down signs were not attached");
    if (in.rows > kMaxGroupSlots && num_experts_ != 0 &&
        in.rows <= max_slots_) {
      // rotated_ holds max_batch * 2560 halfs; one down row needs only k=640,
      // so process max_batch * 4 slot rows per chunk.
      const std::uint32_t chunk = std::max<std::uint32_t>(1, max_slots_ / 8);
      for (std::uint32_t at = 0; at < in.rows; at += chunk) {
        const std::uint32_t rows = std::min(chunk, in.rows - at);
        rocm::TrellisRotateRows(in.x + static_cast<std::size_t>(at) * k, nullptr,
                                rotated_, signs, rows, k, ctx.stream);
        if (!rocm::TrellisBucket(in.ids + at, rows, num_experts_, offsets_,
                                 sorted_, max_slots_, ctx.stream))
          return Fail(ctx, "Gyro prefill bucket failed");
        if (!rocm::TrellisDownWmmaBucketed(
                w.data(), rotated_, codebook_, sorted_, offsets_, num_experts_,
                out + static_cast<std::size_t>(at) * m, m, k, rows,
                ctx.stream, format->tqp_k))
          return Fail(ctx, "Gyro prefill down projection failed");
        rocm::TrellisZeroInvalidRows(in.ids + at, rows, num_experts_,
                                     out + static_cast<std::size_t>(at) * m,
                                     nullptr, m, ctx.stream);
      }
      return true;
    }
    for (std::uint32_t at = 0; at < in.rows; at += kMaxGroupSlots) {
      const std::uint32_t rows = std::min(kMaxGroupSlots, in.rows - at);
      if (!rocm::TrellisDownVec(w.data(),
                                in.x + static_cast<std::size_t>(at) * k, signs,
                                codebook_, in.ids + at,
                                out + static_cast<std::size_t>(at) * m, m, k,
                                rows, 1, ctx.stream, format->tqp_k))
        return Fail(ctx, "Gyro trellis down projection failed");
    }
    return true;
  }

  const std::uint32_t* codebook_{nullptr};
  std::int32_t* offsets_{nullptr};
  std::int32_t* sorted_{nullptr};
  __half* rotated_{nullptr};
  std::uint32_t num_experts_{0};
  std::uint32_t max_slots_{0};
  std::unordered_map<const float*, float*> device_signs_;
};

}  // namespace

std::unique_ptr<fn::Stages> CreateGyroStages() {
  return std::make_unique<GyroStages>();
}

}  // namespace gufo::ext::flash_next_gyro
