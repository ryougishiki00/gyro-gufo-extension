#ifndef GYRO_FN_EXPERT_STREAM_HPP_
#define GYRO_FN_EXPERT_STREAM_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

// Gufo core owns the audited cache/VMM substrate and forwards it through its
// public experimental surface. Include those forwarding headers rather than
// reaching into core's `src/...` tree: the extension only sees the audited
// include directories (GFN_PUBLIC_INCLUDE).
#include <gufo/ext/experimental/expert_cache.hpp>
#include <gufo/ext/experimental/vmm_backing.hpp>

namespace gufo::gyro {

/// A routed expert tensor whose device copy holds whole experts, read from the
/// GGUF file on demand and dropped when the budget needs the slot.
///
/// Each expert occupies one chunk of a reservation whose base address never
/// moves, so a kernel reads expert `e` at `base() + e * stride_bytes()` and
/// needs no lookup table. The stride is the chunk size, which is the expert's
/// encoded size rounded up to the device's mapping granularity: launches must
/// use `stride_bytes()` rather than the tensor's own row product, and an
/// expert must be ensured before any launch that reads it. A miss costs one
/// aligned direct read plus a host-to-device copy, both on `stream`, so the
/// experts a batch needs should be ensured while earlier layers compute.
class StreamedExperts {
public:
  struct Source {
    int fd{-1};                   ///< direct-read descriptor of the shard
    std::uint64_t offset{0};      ///< tensor data start inside the file
    std::size_t expert_bytes{0};  ///< encoded bytes of one expert matrix
    std::size_t n_experts{0};
  };

  /// Streams the tensor within `budget_bytes` of device memory. A budget that
  /// already covers the whole tensor is refused: the caller should upload it
  /// once instead of streaming it.
  [[nodiscard]] static std::unique_ptr<StreamedExperts> Open(
      const Source& source, std::size_t budget_bytes, int device,
      std::string* error_msg);

  ~StreamedExperts();
  StreamedExperts(const StreamedExperts&) = delete;
  StreamedExperts& operator=(const StreamedExperts&) = delete;

  /// Backs one expert, loading it from disk on a miss and evicting the least
  /// recently used expert when the cache is full. Queued work on `stream` must
  /// have drained before a victim's pages go away, and a returned expert must
  /// not be read before this call succeeds. Outside a batch only.
  [[nodiscard]] bool Ensure(std::size_t expert, hipStream_t stream,
                            std::string* error_msg);

  /// Opens a batch: every expert named before EndBatch stays backed, even
  /// past the budget, because the launches that follow read all of them at
  /// once. Prefill reaches most experts of a tensor, so this is what keeps a
  /// GEMM from reading a page dropped to make room for another.
  void BeginBatch() { cache_.BeginBatch(); }
  /// Closes a batch and brings the cache back inside its budget. Waits for
  /// `stream` first: the pages it drops belong to work that has to finish.
  /// Returns without synchronizing when the batch already fit.
  [[nodiscard]] bool EndBatch(hipStream_t stream, std::string* error_msg);

  [[nodiscard]] void* base() const noexcept { return region_.base(); }
  /// Device bytes per expert slot: the encoded size rounded to the mapping
  /// granularity.
  [[nodiscard]] std::size_t stride_bytes() const noexcept {
    return region_.ChunkBytes();
  }
  [[nodiscard]] std::size_t expert_bytes() const noexcept {
    return source_.expert_bytes;
  }
  [[nodiscard]] std::size_t n_experts() const noexcept {
    return source_.n_experts;
  }
  /// Experts that fit the budget, and those currently backed.
  [[nodiscard]] std::size_t capacity() const noexcept {
    return cache_.capacity();
  }
  [[nodiscard]] std::size_t resident_experts() const noexcept {
    return cache_.resident_count();
  }
  [[nodiscard]] std::size_t hits() const noexcept { return cache_.hits(); }
  [[nodiscard]] std::size_t misses() const noexcept { return cache_.misses(); }
  [[nodiscard]] double hit_rate() const noexcept { return cache_.hit_rate(); }
  /// Bytes read from the file so far, including alignment padding.
  [[nodiscard]] std::uint64_t read_bytes() const noexcept {
    return read_bytes_;
  }

private:
  StreamedExperts() = default;

  [[nodiscard]] bool Load(std::size_t expert, hipStream_t stream,
                          std::string* error_msg);

  Source source_{};
  ::gufo::hip::VmmRegion region_;
  ::gufo::hip::ExpertCache cache_{0, 1, 0};
  void* staging_{nullptr};
  std::size_t staging_bytes_{0};
  std::uint64_t read_bytes_{0};
};

}  // namespace gufo::gyro

#endif  // GYRO_FN_EXPERT_STREAM_HPP_
