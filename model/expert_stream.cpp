#include "model/expert_stream.hpp"

#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace gufo::gyro {
namespace {

// Optional observability for the serving smoke tests: set
// GUFO_EXPERT_STREAM_LOG=1 to trace loads, hits and evictions. Off by default
// so a serving process stays quiet.
bool StreamLog() {
  static const bool enabled = [] {
    const char* value = std::getenv("GUFO_EXPERT_STREAM_LOG");
    return value != nullptr && value[0] != '\0' &&
           std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

// O_DIRECT demands a block-aligned offset, length and buffer.
constexpr std::size_t kAlign = 4096;

std::size_t AlignUp(std::size_t value) {
  return (value + kAlign - 1) / kAlign * kAlign;
}

// Reads `[offset, offset + length)` into an aligned buffer, reporting where
// the requested slice starts inside it. A whole expert is one call: direct
// reads of this size either complete or fail, and a short read would leave an
// unaligned continuation.
bool ReadSlice(int fd, std::uint64_t offset, std::size_t length, char* buffer,
               std::size_t& head, std::uint64_t& bytes_read) {
  const std::uint64_t start = offset & ~(std::uint64_t)(kAlign - 1);
  head = static_cast<std::size_t>(offset - start);
  const std::size_t want = AlignUp(head + length);
  std::size_t done = 0;
  while (done < want) {
    const auto got =
        pread(fd, buffer + done, want - done, static_cast<off_t>(start + done));
    if (got < 0 && errno == EINTR)
      continue;
    if (got <= 0)
      return false;
    done += static_cast<std::size_t>(got);
  }
  bytes_read += want;
  return true;
}

}  // namespace

StreamedExperts::~StreamedExperts() {
  if (staging_ != nullptr)
    (void)hipHostFree(staging_);
}

std::unique_ptr<StreamedExperts> StreamedExperts::Open(const Source& source,
                                                       std::size_t budget_bytes,
                                                       int device,
                                                       std::string* error_msg) {
  const auto fail = [&](const std::string& message) {
    if (error_msg != nullptr)
      *error_msg = message;
    return nullptr;
  };
  if (source.fd < 0 || source.expert_bytes == 0 || source.n_experts == 0)
    return fail("invalid expert stream source");
  const std::size_t total = source.expert_bytes * source.n_experts;
  if (budget_bytes >= total)
    return fail("expert cache budget covers the whole tensor");
  std::unique_ptr<StreamedExperts> streamed(new StreamedExperts());
  streamed->source_ = source;
  const auto reserved = streamed->region_.ReserveChunks(
      source.expert_bytes, source.n_experts, device);
  if (reserved != hipSuccess)
    return fail("expert address reservation failed: " +
                std::string(hipGetErrorString(reserved)));
  streamed->cache_ = ::gufo::hip::ExpertCache(
      source.n_experts, streamed->region_.ChunkBytes(), budget_bytes);
  if (streamed->cache_.capacity() == 0)
    return fail("expert cache budget holds less than one expert slot");
  if (streamed->cache_.capacity() >= source.n_experts)
    return fail("expert cache budget holds every expert; upload the tensor");
  // Page-aligned pinned staging, with room for the alignment head.
  const std::size_t staging = AlignUp(streamed->region_.ChunkBytes()) + kAlign;
  void* raw = nullptr;
  const auto allocated = hipHostAlloc(&raw, staging, hipHostAllocDefault);
  if (allocated != hipSuccess)
    return fail("expert staging allocation failed: " +
                std::string(hipGetErrorString(allocated)));
  streamed->staging_ = raw;
  streamed->staging_bytes_ = staging;
  if (StreamLog()) {
    std::fprintf(stderr,
                 "[expert-stream] open n_experts=%zu budget=%zu capacity=%zu "
                 "stride=%zu\n",
                 source.n_experts, budget_bytes,
                 streamed->cache_.capacity(), streamed->region_.ChunkBytes());
  }
  return streamed;
}

bool StreamedExperts::Ensure(std::size_t expert, hipStream_t stream,
                             std::string* error_msg) {
  std::size_t victim = ::gufo::hip::ExpertCache::kNoExpert;
  if (cache_.Use(expert, victim))
    return true;
  const auto fail = [&](const std::string& message) {
    if (error_msg != nullptr)
      *error_msg = message;
    return false;
  };
  if (victim != ::gufo::hip::ExpertCache::kNoExpert) {
    // Queued work must have drained before a victim's pages go away.
    const auto unmapped = region_.UnmapChunk(victim);
    if (unmapped != hipSuccess)
      return fail("expert eviction failed: " +
                  std::string(hipGetErrorString(unmapped)));
    cache_.Drop(victim);
  }
  const auto mapped = region_.MapChunk(expert, stream, /*zero=*/false);
  if (mapped != hipSuccess)
    return fail("expert page mapping failed: " +
                std::string(hipGetErrorString(mapped)));
  if (!Load(expert, stream, error_msg)) {
    (void)region_.UnmapChunk(expert);
    return false;
  }
  cache_.Admit(expert);
  return true;
}

bool StreamedExperts::EndBatch(hipStream_t stream, std::string* error_msg) {
  cache_.EndBatch();
  const auto victims = cache_.Overflow();
  if (StreamLog()) {
    std::fprintf(stderr,
                 "[expert-stream] batch hits=%zu misses=%zu resident=%zu/%zu "
                 "read_bytes=%llu evicted=%zu\n",
                 cache_.hits(), cache_.misses(), cache_.resident_count(),
                 cache_.capacity(),
                 static_cast<unsigned long long>(read_bytes_),
                 victims.size());
  }
  if (victims.empty())
    return true;
  // The batch's launches own these pages until the stream drains.
  const auto drained = hipStreamSynchronize(stream);
  if (drained != hipSuccess) {
    if (error_msg != nullptr)
      *error_msg = "expert batch did not drain: " +
                   std::string(hipGetErrorString(drained));
    return false;
  }
  for (const auto expert : victims) {
    if (region_.UnmapChunk(expert) != hipSuccess) {
      if (error_msg != nullptr)
        *error_msg = "expert release failed for slot " + std::to_string(expert);
      return false;
    }
    cache_.Drop(expert);
  }
  return true;
}

bool StreamedExperts::Load(std::size_t expert, hipStream_t stream,
                           std::string* error_msg) {
  if (expert >= source_.n_experts) {
    if (error_msg != nullptr)
      *error_msg = "expert index out of range";
    return false;
  }
  char* buffer = static_cast<char*>(staging_);
  const std::uintptr_t aligned =
      (reinterpret_cast<std::uintptr_t>(buffer) + (kAlign - 1)) &
      ~(std::uintptr_t)(kAlign - 1);
  std::size_t head = 0;
  const auto before = read_bytes_;
  if (!ReadSlice(source_.fd, source_.offset + expert * source_.expert_bytes,
                 source_.expert_bytes, reinterpret_cast<char*>(aligned), head,
                 read_bytes_)) {
    if (error_msg != nullptr)
      *error_msg = "direct read of expert " + std::to_string(expert) +
                   " failed: " + std::string(strerror(errno));
    return false;
  }
  if (StreamLog()) {
    std::fprintf(stderr, "[expert-stream] direct-read expert=%zu bytes=%llu\n",
                 expert, static_cast<unsigned long long>(read_bytes_ - before));
  }
  const auto copied =
      hipMemcpyAsync(reinterpret_cast<void*>(region_.chunk_address(expert)),
                     reinterpret_cast<void*>(aligned + head),
                     source_.expert_bytes, hipMemcpyHostToDevice, stream);
  if (copied != hipSuccess) {
    if (error_msg != nullptr)
      *error_msg =
          "expert upload failed: " + std::string(hipGetErrorString(copied));
    return false;
  }
  // The staging buffer is reused by the next load, so this one must land.
  const auto drained = hipStreamSynchronize(stream);
  if (drained != hipSuccess) {
    if (error_msg != nullptr)
      *error_msg = "expert upload did not complete: " +
                   std::string(hipGetErrorString(drained));
    return false;
  }
  return true;
}

}  // namespace gufo::gyro
