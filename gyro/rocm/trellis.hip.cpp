#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>

#include "gyro/rocm/trellis_device.hpp"

// Vector (decode and verification) kernels for Gyro TQ2_T routed experts.
// Every block copies the 8 KB codebook into LDS once and serves many rows
// from it; each lane decodes 16 weights per block-row step and takes exact
// F16 codebook products against F16 activations (v_dot2_f32_f16, F32
// accumulation). Rows routed to the same expert share one decode of its
// weights: the block of the expert's first slot serves all of them, with
// their rotated input rows built in its LDS.

namespace gufo::ext::flash_next_gyro::rocm {
namespace {

using trellis::Half2;

constexpr int kWaves = 16;
constexpr int kBlockThreads = kWaves * 32;

/// One row's code bytes for this lane: the F16 scale of block `b` and bytes
/// 4l..4l+3 of its codes. Blocks are 34 bytes, so the code word is only
/// 2-byte aligned.
__device__ __forceinline__ void LoadLane(const std::uint8_t* row, int b, int l,
                                         float& d, std::uint32_t& w) {
  const auto* block = reinterpret_cast<const std::uint16_t*>(
      row + static_cast<std::size_t>(b) * kTrellisBlockBytes);
  d = __half2float(__ushort_as_half(block[0]));
  w = static_cast<std::uint32_t>(block[1 + 2 * l]) |
      (static_cast<std::uint32_t>(block[2 + 2 * l]) << 16);
}

__device__ __forceinline__ std::uint32_t LoadCode(const std::uint8_t* row,
                                                  int b, int l) {
  const auto* block = reinterpret_cast<const std::uint16_t*>(
      row + static_cast<std::size_t>(b) * kTrellisBlockBytes);
  return static_cast<std::uint32_t>(block[1 + 2 * l]) |
      (static_cast<std::uint32_t>(block[2 + 2 * l]) << 16);
}

__device__ __forceinline__ float SumLanes(float v, int width) {
  for (int offset = width / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset, 32);
  }
  return v;
}

/// Rotates 128-element block `b` of a k-wide F32 row into F16 LDS (one wave).
__device__ __forceinline__ void RotateBlockToLds(const float* row,
                                                 const float* signs, int b,
                                                 __half* lds) {
  const int lane = static_cast<int>(threadIdx.x & 31U);
  const float4 x4 =
      reinterpret_cast<const float4*>(row + b * kTrellisBlock)[lane];
  float v[4] = {x4.x, x4.y, x4.z, x4.w};
  if (signs != nullptr) {
    const float4 s4 =
        reinterpret_cast<const float4*>(signs + b * kTrellisBlock)[lane];
    v[0] *= s4.x;
    v[1] *= s4.y;
    v[2] *= s4.z;
    v[3] *= s4.w;
    trellis::Fwht128(v);
  }
  auto* dst = reinterpret_cast<__half2*>(lds + b * kTrellisBlock + 4 * lane);
  dst[0] = __floats2half2_rn(v[0], v[1]);
  dst[1] = __floats2half2_rn(v[2], v[3]);
}

/// Sixteen F16 activations from LDS as eight pairs.
__device__ __forceinline__ void LoadPairs(const __half* lds, Half2 out[8]) {
  const uint4* src = reinterpret_cast<const uint4*>(lds);
  const uint4 a = src[0];
  const uint4 b = src[1];
  const std::uint32_t words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    out[i] = __builtin_bit_cast(Half2, words[i]);
  }
}

/// The 16 weights of one lane (four steps, code bytes `w`) as codebook F16
/// pairs in weight order, unscaled.
__device__ __forceinline__ void DecodeLane(std::uint32_t w,
                                           const std::uint32_t* lut,
                                           Half2 out[8]) {
  std::uint32_t s[4];
  trellis::LaneStates(w, trellis::PrevCodeByte(w), s);
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    std::uint32_t a;
    std::uint32_t b;
    trellis::StepIndices(s[t], a, b);
    out[2 * t] = __builtin_bit_cast(Half2, lut[a]);
    out[(2 * t) + 1] = __builtin_bit_cast(Half2, lut[b]);
  }
}

/// TQ2_T policy: 34-byte blocks, 4 steps per lane, two codebook pairs per
/// step. The existing kernels are the TQ2_T implementation.
struct Tq2Traits {
  using Code = std::uint32_t;
  static constexpr int kBlockBytes = kTrellisBlockBytes;

  __device__ __forceinline__ static void LoadLane(const std::uint8_t* row,
                                                  int b, int l, float& d,
                                                  Code& code) {
    ::gufo::ext::flash_next_gyro::rocm::LoadLane(row, b, l, d, code);
  }
  __device__ __forceinline__ static Code LoadCode(const std::uint8_t* row,
                                                  int b, int l) {
    return ::gufo::ext::flash_next_gyro::rocm::LoadCode(row, b, l);
  }
  __device__ __forceinline__ static void DecodeLane(Code code,
                                                    const std::uint32_t* lut,
                                                    Half2 out[8]) {
    ::gufo::ext::flash_next_gyro::rocm::DecodeLane(code, lut, out);
  }
};

/// TQP5/6/7 policy: a (2 + 8K)-byte block is an F16 scale and 8K code bytes
/// holding 64 K-bit steps; each step has one 16-bit state and yields one
/// codebook pair (two weights). Lane l owns steps 8l..8l+7, so its 16 weights
/// are contiguous like TQ2_T's. The 8 states span 7K+16 bits starting at byte
/// (7-l)K (circularly); a 9-byte window covers K=7 as well, with step i at
/// bit offset K*(7-i).
template<int K>
struct TqpTraits {
  using Code = unsigned __int128;
  static constexpr int kBlockBytes = 2 + 8 * K;

  __device__ __forceinline__ static Code LoadCode(const std::uint8_t* row,
                                                  int b, int l) {
    const std::uint8_t* qs =
        row + static_cast<std::size_t>(b) * kBlockBytes + 2;
    const int qs_bytes = 8 * K;
    const int i0 = (7 - l) * K;
    unsigned __int128 bits = 0;
#pragma unroll
    for (int j = 0; j < 9; ++j) {
      int index = i0 + j;
      if (index >= qs_bytes)
        index -= qs_bytes;
      bits |= static_cast<unsigned __int128>(qs[index]) << (8 * j);
    }
    return bits;
  }
  __device__ __forceinline__ static void LoadLane(const std::uint8_t* row,
                                                  int b, int l, float& d,
                                                  Code& code) {
    const auto* block = reinterpret_cast<const std::uint16_t*>(
        row + static_cast<std::size_t>(b) * kBlockBytes);
    d = __half2float(__ushort_as_half(block[0]));
    code = LoadCode(row, b, l);
  }
  __device__ __forceinline__ static void DecodeLane(Code code,
                                                    const std::uint32_t* lut,
                                                    Half2 out[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t s =
          static_cast<std::uint32_t>(code >> (K * (7 - i))) & 0xFFFFU;
      const std::uint32_t x = (s & 0x7FFFU) * 0x9E3779B1U;
      out[i] = __builtin_bit_cast(Half2, lut[x >> 21]);
    }
  }
};

/// Dispatches the four policy types without duplicating every host body.
template<class Run>
inline bool DispatchTqp(int tqp_k, Run&& run) {
  switch (tqp_k) {
    case 5:
      return run(TqpTraits<5>{});
    case 6:
      return run(TqpTraits<6>{});
    case 7:
      return run(TqpTraits<7>{});
    default:
      return run(Tq2Traits{});
  }
}

/// Unscaled dot of decoded weights with sixteen activations, accumulated
/// in F32 in weight order.
__device__ __forceinline__ float Dot16(const Half2 w[8], const Half2 x[8]) {
  float acc = 0.0F;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc = __builtin_amdgcn_fdot2(w[i], x[i], acc, false);
  }
  return acc;
}

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

/// One 16x16x16 F16 WMMA.  A holds 16 weight values of the lane's row, B
/// holds 16 activation values of the lane's token; C maps lane `sub =
/// lane & 15` to the token and `2*i + (lane >> 4)` to the row.
__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

/// Accumulate one 64-token tile through the 128x64 WMMA layout: eight K
/// slices of 16, then the TQ2 block scale for every output row.
__device__ __forceinline__ void WmmaAccumulateTile(
    const __half* s_w, const __half* s_act, const float* s_d, int rg, int ct,
    int sub, int half_id, int valid, v8f* acc) {
  constexpr int kLdsStride = 144;
  const int token_base = ct * 32;
  if (token_base >= valid)
    return;
  const bool second_cc = token_base + 16 < valid;
  const v8f zero{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  v8f pl[2][2];
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
#pragma unroll
    for (int cc = 0; cc < 2; ++cc)
      pl[rr][cc] = zero;
  }
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    v16h a[2];
    v16h bv[2];
#pragma unroll
    for (int rr = 0; rr < 2; ++rr)
      __builtin_memcpy(
          &a[rr],
          s_w + (rg * 32 + rr * 16 + sub) * kLdsStride + q * 16,
          sizeof(v16h));
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      if (cc == 1 && !second_cc)
        continue;
      __builtin_memcpy(
          &bv[cc],
          s_act + (ct * 32 + cc * 16 + sub) * kLdsStride + q * 16,
          sizeof(v16h));
    }
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        if (cc == 1 && !second_cc)
          continue;
        pl[rr][cc] = Wmma(a[rr], bv[cc], pl[rr][cc]);
      }
    }
  }
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    float drow[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      drow[i] = s_d[rg * 32 + rr * 16 + 2 * i + half_id];
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      if (cc == 1 && !second_cc)
        continue;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc[rr * 2 + cc][i] =
            __builtin_fmaf(drow[i], pl[rr][cc][i], acc[rr * 2 + cc][i]);
    }
  }
}

/// Routing entries a grouped block copies to LDS: tokens * used for the
/// gate/up projection, the slots for the down projection.
constexpr std::uint32_t kMaxGroupSlots = 512;

/// LDS bookkeeping of a block's expert group: the batch's routing (grouped
/// kernels only) and the current members, up to G token (or slot) indices
/// in ascending order with, per member, the mask of its `used` slots routed
/// to the expert.
template<int G>
struct Group {
  std::int32_t ids[G > 1 ? kMaxGroupSlots : 1];
  int member[G];
  std::uint32_t mask[G];
  int count;
  int next;  ///< where the scan for further members resumes
};

/// Wave 0: the next members of `expert`'s group from row `start` on.
template<int G>
__device__ __forceinline__ void NextMembers(Group<G>& group,
                                            std::int32_t expert, int start,
                                            std::uint32_t rows,
                                            std::uint32_t used) {
  const int lane = static_cast<int>(threadIdx.x & 31U);
  int found = 0;
  int next = start;
  while (found < G && next < static_cast<int>(rows)) {
    const int index = next + lane;
    std::uint32_t bits = 0;
    if (index < static_cast<int>(rows)) {
      for (std::uint32_t j = 0; j < used; ++j) {
        bits |=
            static_cast<std::uint32_t>(group.ids[index * used + j] == expert)
            << j;
      }
    }
    const auto hits = static_cast<std::uint32_t>(__ballot(bits != 0));
    const int take = min(G - found, __popc(hits));
    const int rank = __popc(hits & ((1U << lane) - 1U));
    if (bits != 0 && rank < take) {
      group.member[found + rank] = index;
      group.mask[found + rank] = bits;
    }
    found += take;
    if (take < static_cast<int>(__popc(hits))) {
      // Stopped inside this window: resume at its first untaken member.
      std::uint32_t rest = hits;
      for (int i = 0; i < take; ++i) {
        rest &= rest - 1U;
      }
      next += __ffs(static_cast<int>(rest)) - 1;
    } else {
      next += 32;
    }
  }
  if (lane == 0) {
    group.count = found;
    group.next = next;
  }
}

/// Wave 0: the first members of the group of `slot`'s expert, starting with
/// slot's own row, if `slot` is the first slot (in token-major order) routed
/// to it; otherwise no members, as another block serves the expert.
template<int G>
__device__ __forceinline__ void FirstMembers(Group<G>& group,
                                             std::int32_t expert,
                                             std::uint32_t slot,
                                             std::uint32_t rows,
                                             std::uint32_t used) {
  bool earlier = false;
  for (std::uint32_t a = threadIdx.x & 31U; a < slot; a += 32) {
    earlier |= group.ids[a] == expert;
  }
  if (__any(earlier)) {
    if ((threadIdx.x & 31U) == 0) {
      group.count = 0;
    }
    return;
  }
  NextMembers<G>(group, expert, static_cast<int>(slot / used), rows, used);
}

/// Gate/up: one wave per row; lane l of 8-lane group g takes code bytes
/// 4l..4l+3 of blocks g, g + 4, ... (kUnits = K / 512 of them). With G > 1
/// the block of the first slot routed to an expert serves every token
/// routed to it, G at a time: each weight is decoded once and dotted with
/// all of their rotated rows; the other blocks of that expert exit. A
/// token's sums keep the single-token order at any G.
template<class Traits, int K, int kRowsPerWave, int G>
__launch_bounds__(kBlockThreads) __global__
    void TrellisGatedVecKernel(const std::uint8_t* __restrict__ gate,
                               const std::uint8_t* __restrict__ up,
                               const float* __restrict__ x,
                               const float* __restrict__ signs,
                               const std::uint32_t* __restrict__ codebook,
                               const std::int32_t* __restrict__ ids,
                               float* __restrict__ gate_out,
                               float* __restrict__ up_out, std::uint32_t m,
                               std::uint32_t tokens, std::uint32_t used,
                               std::size_t expert_stride) {
  static_assert(K % 512 == 0 && kRowsPerWave % 2 == 0);
  constexpr int kUnits = K / 512;
  constexpr int kBlocks = K / kTrellisBlock;
  constexpr std::size_t kRowBytes = kBlocks * Traits::kBlockBytes;
  const std::size_t stride = expert_stride != 0
                                 ? expert_stride
                                 : static_cast<std::size_t>(m) * kRowBytes;
  __shared__ __attribute__((aligned(16))) std::uint32_t lut[2048];
  __shared__ __attribute__((aligned(16))) __half xh[G][K];
  __shared__ Group<G> group;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const std::uint32_t slot = blockIdx.y;
  const std::int32_t expert = ids[slot];
  const std::uint32_t row0 =
      (blockIdx.x * kWaves + wave) * static_cast<std::uint32_t>(kRowsPerWave);
  if (expert < 0) {
    // An inactive slot still defines its output rows.
    if (lane < kRowsPerWave) {
      gate_out[static_cast<std::size_t>(slot) * m + row0 + lane] = 0.0F;
      up_out[static_cast<std::size_t>(slot) * m + row0 + lane] = 0.0F;
    }
    return;
  }
  const std::uint32_t own = slot / used;
  int n = 1;
  bool last = true;
  if constexpr (G > 1) {
    // Only the expert's first slot continues, before any codebook or
    // activation traffic.
    for (std::uint32_t a = tid; a < tokens * used; a += kBlockThreads) {
      group.ids[a] = ids[a];
    }
    __syncthreads();
    if (wave == 0) {
      FirstMembers<G>(group, expert, slot, tokens, used);
    }
    __syncthreads();
    // Read once: wave 0 rewrites both for the next members.
    n = group.count;
    last = group.next >= static_cast<int>(tokens);
    if (n == 0) {
      return;
    }
  }
  trellis::LoadCodebook(lut, codebook, tid, kBlockThreads);
  for (int task = wave; task < n * kBlocks; task += kWaves) {
    const int g = task / kBlocks;
    RotateBlockToLds(
        x + static_cast<std::size_t>(G == 1 ? own : group.member[g]) * K, signs,
        task % kBlocks, xh[g]);
  }
  __syncthreads();

  const int lane_group = lane >> 3;
  const int l = lane & 7;
  const std::size_t expert_offset = static_cast<std::size_t>(expert) * stride;
  for (bool first = true;; first = false) {
    if constexpr (G > 1) {
      if (!first) {
        // The previous members' rows are done; xh and the lists are free.
        __syncthreads();
        if (wave == 0) {
          NextMembers<G>(group, expert, group.next, tokens, used);
        }
        __syncthreads();
        n = group.count;
        last = group.next >= static_cast<int>(tokens);
        if (n == 0) {
          return;
        }
        for (int task = wave; task < n * kBlocks; task += kWaves) {
          RotateBlockToLds(
              x + static_cast<std::size_t>(group.member[task / kBlocks]) * K,
              signs, task % kBlocks, xh[task / kBlocks]);
        }
        __syncthreads();
      }
    }
    // A single token keeps its activations in registers.
    Half2 xr[G == 1 ? kUnits : 1][8];
    if constexpr (G == 1) {
#pragma unroll
      for (int j = 0; j < kUnits; ++j) {
        LoadPairs(xh[0] + (lane_group + 4 * j) * kTrellisBlock + 16 * l, xr[j]);
      }
    }
    for (int i = 0; i < kRowsPerWave; i += 2) {
      if constexpr (G == 1) {
        // One row at a time, as its loads, decode and dots chain.
        float sums[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const std::size_t offset =
              expert_offset +
              static_cast<std::size_t>(row0 + i + r) * kRowBytes;
          float d[2][kUnits];
          typename Traits::Code w[2][kUnits];
#pragma unroll
          for (int p = 0; p < 2; ++p) {
#pragma unroll
            for (int j = 0; j < kUnits; ++j) {
              Traits::LoadLane((p == 0 ? gate : up) + offset, lane_group + 4 * j, l,
                       d[p][j], w[p][j]);
            }
          }
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            float acc = 0.0F;
#pragma unroll
            for (int j = 0; j < kUnits; ++j) {
              Half2 wv[8];
              Traits::DecodeLane(w[p][j], lut, wv);
              acc = __builtin_fmaf(d[p][j], Dot16(wv, xr[j]), acc);
            }
            sums[r][p] = SumLanes(acc, 32);
          }
        }
        if (lane < 2) {
          const float gv = sums[lane][0];
          const float uv = sums[lane][1];
          const std::size_t at =
              static_cast<std::size_t>(slot) * m + row0 + i + lane;
          gate_out[at] = std::isfinite(gv) ? gv : 0.0F;
          up_out[at] = std::isfinite(uv) ? uv : 0.0F;
        }
        continue;
      }
      // Code words and scales of rows (row0 + i + r), gate (p = 0) and up.
      float d[2][2][kUnits];
      typename Traits::Code w[2][2][kUnits];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const std::size_t offset =
            expert_offset + static_cast<std::size_t>(row0 + i + r) * kRowBytes;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const std::uint8_t* row = (p == 0 ? gate : up) + offset;
#pragma unroll
          for (int j = 0; j < kUnits; ++j) {
            Traits::LoadLane(row, lane_group + 4 * j, l, d[r][p][j], w[r][p][j]);
          }
        }
      }
      float acc[G][2][2] = {};
#pragma unroll
      for (int j = 0; j < kUnits; ++j) {
        Half2 wv[2][2][8];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            Traits::DecodeLane(w[r][p][j], lut, wv[r][p]);
          }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
          if (g < n) {
            Half2 xv[8];
            LoadPairs(xh[g] + (lane_group + 4 * j) * kTrellisBlock + 16 * l,
                      xv);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
              for (int p = 0; p < 2; ++p) {
                acc[g][r][p] = __builtin_fmaf(d[r][p][j], Dot16(wv[r][p], xv),
                                              acc[g][r][p]);
              }
            }
          }
        }
      }
#pragma unroll
      for (int g = 0; g < G; ++g) {
        if (g < n) {
          float sums[2][2];
#pragma unroll
          for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
              sums[r][p] = SumLanes(acc[g][r][p], 32);
            }
          }
          if (lane < 2) {
            const float gv = sums[lane][0];
            const float uv = sums[lane][1];
            const float gate_value = std::isfinite(gv) ? gv : 0.0F;
            const float up_value = std::isfinite(uv) ? uv : 0.0F;
            const auto token = static_cast<std::size_t>(group.member[g]);
            for (std::uint32_t bits = group.mask[g]; bits != 0;
                 bits &= bits - 1U) {
              const std::size_t dst_slot =
                  token * used + static_cast<std::size_t>(__ffs(bits) - 1);
              const std::size_t at = dst_slot * m + row0 + i + lane;
              gate_out[at] = gate_value;
              up_out[at] = up_value;
            }
          }
        }
      }
    }
    if (last) {
      return;
    }
  }
}

/// Down: eight lanes per row, four rows per wave at a time; lane l of
/// group g takes code bytes 4l..4l+3 of every block of row (row + g). With
/// G > 1 the block of the first slot routed to an expert serves every slot
/// routed to it, G at a time, as in the gate/up kernel.
template<class Traits, int K, int kRowsPerWave, int G>
__launch_bounds__(kBlockThreads) __global__
    void TrellisDownVecKernel(const std::uint8_t* __restrict__ w,
                              const float* __restrict__ x,
                              const float* __restrict__ signs,
                              const std::uint32_t* __restrict__ codebook,
                              const std::int32_t* __restrict__ ids,
                              float* __restrict__ out, std::uint32_t m,
                              std::uint32_t slots, std::size_t expert_stride) {
  static_assert(K % kTrellisBlock == 0 && kRowsPerWave % 8 == 0);
  constexpr int kBlocks = K / kTrellisBlock;
  constexpr std::size_t kRowBytes = kBlocks * Traits::kBlockBytes;
  const std::size_t stride = expert_stride != 0
                                 ? expert_stride
                                 : static_cast<std::size_t>(m) * kRowBytes;
  __shared__ __attribute__((aligned(16))) std::uint32_t lut[2048];
  __shared__ __attribute__((aligned(16))) __half xh[G][K];
  __shared__ Group<G> group;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const std::uint32_t slot = blockIdx.y;
  const std::int32_t expert = ids[slot];
  const std::uint32_t row0 =
      (blockIdx.x * kWaves + wave) * static_cast<std::uint32_t>(kRowsPerWave);
  if (expert < 0) {
    if (lane < kRowsPerWave) {
      out[static_cast<std::size_t>(slot) * m + row0 + lane] = 0.0F;
    }
    return;
  }
  int n = 1;
  bool last = true;
  if constexpr (G > 1) {
    for (std::uint32_t a = tid; a < slots; a += kBlockThreads) {
      group.ids[a] = ids[a];
    }
    __syncthreads();
    if (wave == 0) {
      FirstMembers<G>(group, expert, slot, slots, 1);
    }
    __syncthreads();
    n = group.count;
    last = group.next >= static_cast<int>(slots);
    if (n == 0) {
      return;
    }
  }
  trellis::LoadCodebook(lut, codebook, tid, kBlockThreads);
  for (int task = wave; task < n * kBlocks; task += kWaves) {
    const int g = task / kBlocks;
    RotateBlockToLds(
        x + static_cast<std::size_t>(G == 1 ? slot : group.member[g]) * K,
        signs, task % kBlocks, xh[g]);
  }
  __syncthreads();

  const int lane_group = lane >> 3;
  const int l = lane & 7;
  const std::uint8_t* base = w + static_cast<std::size_t>(expert) * stride;
  for (bool first = true;; first = false) {
    if constexpr (G > 1) {
      if (!first) {
        __syncthreads();
        if (wave == 0) {
          NextMembers<G>(group, expert, group.next, slots, 1);
        }
        __syncthreads();
        n = group.count;
        last = group.next >= static_cast<int>(slots);
        if (n == 0) {
          return;
        }
        for (int task = wave; task < n * kBlocks; task += kWaves) {
          RotateBlockToLds(
              x + static_cast<std::size_t>(group.member[task / kBlocks]) * K,
              signs, task % kBlocks, xh[task / kBlocks]);
        }
        __syncthreads();
      }
    }
    Half2 xr[G == 1 ? kBlocks : 1][8];
    if constexpr (G == 1) {
#pragma unroll
      for (int b = 0; b < kBlocks; ++b) {
        LoadPairs(xh[0] + b * kTrellisBlock + 16 * l, xr[b]);
      }
    }
    for (int i = 0; i < kRowsPerWave; i += 8) {
      if constexpr (G == 1) {
        // One row at a time, as its loads, decode and dots chain.
        float sums[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const std::uint8_t* row =
              base + static_cast<std::size_t>(row0 + i + 4 * r + lane_group) *
                         kRowBytes;
          float d[kBlocks];
          typename Traits::Code code[kBlocks];
#pragma unroll
          for (int b = 0; b < kBlocks; ++b) {
            Traits::LoadLane(row, b, l, d[b], code[b]);
          }
          float acc = 0.0F;
#pragma unroll
          for (int b = 0; b < kBlocks; ++b) {
            Half2 wv[8];
            Traits::DecodeLane(code[b], lut, wv);
            acc = __builtin_fmaf(d[b], Dot16(wv, xr[b]), acc);
          }
          sums[r] = SumLanes(acc, 8);
        }
        if (l == 0) {
          float* dst = out + static_cast<std::size_t>(slot) * m;
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            dst[row0 + i + 4 * r + lane_group] =
                std::isfinite(sums[r]) ? sums[r] : 0.0F;
          }
        }
        continue;
      }
      float d[2][kBlocks];
      typename Traits::Code code[2][kBlocks];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const std::uint8_t* row =
            base +
            static_cast<std::size_t>(row0 + i + 4 * r + lane_group) * kRowBytes;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
          Traits::LoadLane(row, b, l, d[r][b], code[r][b]);
        }
      }
      float acc[G][2] = {};
#pragma unroll
      for (int b = 0; b < kBlocks; ++b) {
        Half2 wv[2][8];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          Traits::DecodeLane(code[r][b], lut, wv[r]);
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
          if (g < n) {
            Half2 xv[8];
            LoadPairs(xh[g] + b * kTrellisBlock + 16 * l, xv);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              acc[g][r] = __builtin_fmaf(d[r][b], Dot16(wv[r], xv), acc[g][r]);
            }
          }
        }
      }
#pragma unroll
      for (int g = 0; g < G; ++g) {
        if (g < n) {
          float sums[2];
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            sums[r] = SumLanes(acc[g][r], 8);
          }
          if (l == 0) {
            float* dst = out + static_cast<std::size_t>(group.member[g]) * m;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              dst[row0 + i + 4 * r + lane_group] =
                  std::isfinite(sums[r]) ? sums[r] : 0.0F;
            }
          }
        }
      }
    }
    if (last) {
      return;
    }
  }
}

/// One wave per 128-element block of a row.
template<typename T>
__launch_bounds__(kBlockThreads) __global__
    void TrellisRotateKernel(const T* __restrict__ in, __half* out,
                             const float* __restrict__ signs,
                             std::uint32_t blocks, std::uint32_t k) {
  const std::uint32_t index = blockIdx.x * kWaves + (threadIdx.x >> 5);
  if (index >= blocks) {
    return;
  }
  const std::uint32_t per_row = k / kTrellisBlock;
  const std::size_t base =
      static_cast<std::size_t>(index / per_row) * k +
      static_cast<std::size_t>(index % per_row) * kTrellisBlock;
  const int lane = static_cast<int>(threadIdx.x & 31U);
  float v[4];
  if constexpr (sizeof(T) == sizeof(float)) {
    const float4 x4 = reinterpret_cast<const float4*>(in + base)[lane];
    v[0] = x4.x;
    v[1] = x4.y;
    v[2] = x4.z;
    v[3] = x4.w;
  } else {
    const auto* src = reinterpret_cast<const __half2*>(in + base) + 2 * lane;
    const float2 a = __half22float2(src[0]);
    const float2 b = __half22float2(src[1]);
    v[0] = a.x;
    v[1] = a.y;
    v[2] = b.x;
    v[3] = b.y;
  }
  if (signs != nullptr) {
    const float4 s4 = reinterpret_cast<const float4*>(
        signs + (index % per_row) * kTrellisBlock)[lane];
    v[0] *= s4.x;
    v[1] *= s4.y;
    v[2] *= s4.z;
    v[3] *= s4.w;
    trellis::Fwht128(v);
  }
  auto* dst = reinterpret_cast<__half2*>(out + base) + 2 * lane;
  dst[0] = __floats2half2_rn(v[0], v[1]);
  dst[1] = __floats2half2_rn(v[2], v[3]);
}

/// Device-side counting sort of routed assignments by expert. One block owns
/// the whole batch: counts and cursors live in LDS and `sorted` is written
/// straight to the caller's scratch. Result order within a bucket is atomics
/// order, which does not affect any output row.
__launch_bounds__(512) __global__ void TrellisBucketKernel(
    const std::int32_t* __restrict__ ids, std::uint32_t ids_count,
    std::uint32_t num_experts, std::int32_t* __restrict__ offsets,
    std::int32_t* __restrict__ sorted, std::uint32_t max_sorted) {
  extern __shared__ std::uint32_t smem[];
  std::uint32_t* counts = smem;
  std::uint32_t* cursors = smem + num_experts;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t stride = blockDim.x;
  for (std::uint32_t e = tid; e < num_experts; e += stride) {
    counts[e] = 0;
  }
  __syncthreads();
  for (std::uint32_t i = tid; i < ids_count; i += stride) {
    const std::int32_t e = ids[i];
    if (e >= 0 && static_cast<std::uint32_t>(e) < num_experts)
      atomicAdd(&counts[e], 1U);
  }
  __syncthreads();
  if (tid == 0) {
    std::uint32_t at = 0;
    for (std::uint32_t e = 0; e < num_experts; ++e) {
      offsets[e] = static_cast<std::int32_t>(at);
      at += counts[e];
      cursors[e] = 0;
    }
    offsets[num_experts] = static_cast<std::int32_t>(at);
  }
  __syncthreads();
  if (ids_count > max_sorted)
    return;
  for (std::uint32_t i = tid; i < ids_count; i += stride) {
    const std::int32_t e = ids[i];
    if (e >= 0 && static_cast<std::uint32_t>(e) < num_experts) {
      const std::uint32_t at =
          static_cast<std::uint32_t>(offsets[e]) +
          atomicAdd(&cursors[e], 1U);
      sorted[at] = static_cast<std::int32_t>(i);
    }
  }
}

/// Gate/up over one expert's bucket: blockIdx.y is the expert, blockIdx.x is
/// the row tile. The bucket is walked in G token-slot groups; every weight
/// row is decoded once per group and dotted with all G rotated input rows.
template<class Traits, int K, int kRowsPerWave, int G>
__launch_bounds__(kBlockThreads) __global__ void TrellisGatedBucketKernel(
    const std::uint8_t* __restrict__ gate,
    const std::uint8_t* __restrict__ up, const __half* __restrict__ x_rot,
    const std::uint32_t* __restrict__ codebook,
    const std::int32_t* __restrict__ sorted,
    const std::int32_t* __restrict__ offsets,
    float* __restrict__ gate_out, float* __restrict__ up_out,
    std::uint32_t m, std::uint32_t used, std::size_t expert_stride) {
  static_assert(K % 512 == 0 && kRowsPerWave % 2 == 0);
  constexpr int kUnits = K / 512;
  constexpr int kBlocks = K / kTrellisBlock;
  constexpr std::size_t kRowBytes = kBlocks * Traits::kBlockBytes;
  const std::uint32_t expert = blockIdx.y;
  const std::int32_t begin = offsets[expert];
  const std::int32_t end = offsets[expert + 1];
  if (begin >= end)
    return;
  const std::uint32_t total = static_cast<std::uint32_t>(end - begin);
  const std::size_t stride =
      expert_stride != 0 ? expert_stride
                         : static_cast<std::size_t>(m) * kRowBytes;
  __shared__ __attribute__((aligned(16))) __half xh[G][K];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const std::uint32_t row0 =
      (blockIdx.x * kWaves + wave) * static_cast<std::uint32_t>(kRowsPerWave);
  const std::uint32_t* lut = codebook;
  const int lane_group = lane >> 3;
  const int l = lane & 7;
  const std::size_t expert_offset = static_cast<std::size_t>(expert) * stride;
  for (std::uint32_t base = 0; base < total; base += G) {
    if (base != 0)
      __syncthreads();
    const int n = min<int>(G, static_cast<int>(total - base));
    for (int task = wave; task < n * kBlocks; task += kWaves) {
      const int g = task / kBlocks;
      const int b = task % kBlocks;
      const std::int32_t slot = sorted[begin + base + g];
      const std::uint32_t token = static_cast<std::uint32_t>(slot) / used;
      const auto* src = reinterpret_cast<const uint2*>(
          x_rot + static_cast<std::size_t>(token) * K + b * kTrellisBlock);
      auto* dst = reinterpret_cast<uint2*>(xh[g] + b * kTrellisBlock);
      dst[lane] = src[lane];
    }
    __syncthreads();
    for (int i = 0; i < kRowsPerWave; i += 2) {
      float d[2][2][kUnits];
      typename Traits::Code w[2][2][kUnits];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const std::size_t offset =
            expert_offset +
            static_cast<std::size_t>(row0 + i + r) * kRowBytes;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const std::uint8_t* row = (p == 0 ? gate : up) + offset;
#pragma unroll
          for (int j = 0; j < kUnits; ++j) {
            Traits::LoadLane(row, lane_group + 4 * j, l, d[r][p][j], w[r][p][j]);
          }
        }
      }
      float acc[G][2][2] = {};
#pragma unroll
      for (int j = 0; j < kUnits; ++j) {
        Half2 wv[2][2][8];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            Traits::DecodeLane(w[r][p][j], lut, wv[r][p]);
          }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
          if (g < n) {
            Half2 xv[8];
            LoadPairs(xh[g] + (lane_group + 4 * j) * kTrellisBlock + 16 * l,
                      xv);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
              for (int p = 0; p < 2; ++p) {
                acc[g][r][p] = __builtin_fmaf(d[r][p][j], Dot16(wv[r][p], xv),
                                              acc[g][r][p]);
              }
            }
          }
        }
      }
#pragma unroll
      for (int g = 0; g < G; ++g) {
        if (g < n) {
          float sums[2][2];
#pragma unroll
          for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
              sums[r][p] = SumLanes(acc[g][r][p], 32);
            }
          }
          if (lane < 2) {
            const float gv = sums[lane][0];
            const float uv = sums[lane][1];
            const std::size_t at =
                static_cast<std::size_t>(sorted[begin + base + g]) * m +
                row0 + i + lane;
            gate_out[at] = std::isfinite(gv) ? gv : 0.0F;
            up_out[at] = std::isfinite(uv) ? uv : 0.0F;
          }
        }
      }
    }
  }
}

/// WMMA prefill for one of gate/up (blockIdx.z): a block owns an expert,
/// 128 weight rows and a 64-token tile.  Eight waves cover the 128x64 output
/// as four 32x32 quadrants, each quadrant a 2x2 set of 16x16 WMMA tiles.
/// Weights are decoded once per K block into F16 LDS with the TQ2 block scale
/// folded in; activations are staged as F16 rows.  LDS rows are padded by 16
/// halfs so lanes addressing different rows hit different banks.
template<class Traits, int K>
__launch_bounds__(256) __global__ void TrellisGatedWmma64Kernel(
    const std::uint8_t* __restrict__ gate,
    const std::uint8_t* __restrict__ up, const __half* __restrict__ x_rot,
    const std::uint32_t* __restrict__ codebook,
    const std::int32_t* __restrict__ sorted,
    const std::int32_t* __restrict__ offsets,
    float* __restrict__ gate_out, float* __restrict__ up_out,
    std::uint32_t m, std::uint32_t used, std::size_t expert_stride) {
  static_assert(K % kTrellisBlock == 0);
  constexpr int kLdsStride = 144;
  constexpr int kBlocks = K / kTrellisBlock;
  constexpr std::size_t kRowBytes = kBlocks * Traits::kBlockBytes;
  const std::uint32_t expert = blockIdx.y;
  const std::int32_t begin = offsets[expert];
  const std::int32_t end = offsets[expert + 1];
  if (begin >= end)
    return;
  const std::uint32_t total = static_cast<std::uint32_t>(end - begin);
  const std::size_t stride =
      expert_stride != 0 ? expert_stride
                         : static_cast<std::size_t>(m) * kRowBytes;
  const bool is_up = blockIdx.z != 0;
  const std::uint8_t* matrix =
      (is_up ? up : gate) + static_cast<std::size_t>(expert) * stride;
  float* out = is_up ? up_out : gate_out;
  __shared__ __attribute__((aligned(16))) __half s_act[64][kLdsStride];
  __shared__ __attribute__((aligned(16))) __half s_w[128][kLdsStride];
  __shared__ __attribute__((aligned(16))) float s_d[128];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int sub = lane & 15;
  const int half_id = lane >> 4;
  const int rg = wave & 3;
  const int ct = wave >> 2;
  const std::uint32_t row_base = blockIdx.x * 128;
  __shared__ __attribute__((aligned(16))) std::uint32_t s_lut[2048];
  trellis::LoadCodebook(s_lut, codebook, tid, 256);
  __syncthreads();
  const std::uint32_t* lut = s_lut;
  const v8f zero{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  for (std::uint32_t t0 = 0; t0 < total; t0 += 128) {
    const bool second = t0 + 64 < total;
    const int valid0 = min<int>(64, static_cast<int>(total - t0));
    const int valid1 =
        second ? min<int>(64, static_cast<int>(total - t0 - 64)) : 0;
    v8f acc[2][2][2];
#pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc)
          acc[ti][rr][cc] = zero;
      }
    }
    for (int b = 0; b < kBlocks; ++b) {
      for (int task = tid; task < 128 * 8; task += 256) {
        const int row = task >> 3;
        const int seg = task & 7;
        const auto* rowp =
            matrix + static_cast<std::size_t>(row_base + row) * kRowBytes;
        typename Traits::Code code;
        if (seg == 0) {
          float d;
          Traits::LoadLane(rowp, b, seg, d, code);
          s_d[row] = d;
        } else {
          code = Traits::LoadCode(rowp, b, seg);
        }
        Half2 h[8];
        Traits::DecodeLane(code, lut, h);
        auto* dst = reinterpret_cast<Half2*>(&s_w[row][seg * 16]);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          dst[i] = h[i];
      }
      for (int idx = tid; idx < 64 * 16; idx += 256) {
        const int tok = idx >> 4;
        const int seg = idx & 15;
        auto* dst = reinterpret_cast<uint4*>(&s_act[tok][seg * 8]);
        uint4 val = make_uint4(0U, 0U, 0U, 0U);
        const std::uint32_t pos = t0 + static_cast<std::uint32_t>(tok);
        if (pos < total) {
          const std::int32_t slot = sorted[begin + pos];
          const std::uint32_t token = static_cast<std::uint32_t>(slot) / used;
          const auto* src = reinterpret_cast<const uint4*>(
              x_rot + static_cast<std::size_t>(token) * K +
              static_cast<std::size_t>(b) * kTrellisBlock + seg * 8);
          val = *src;
        }
        *dst = val;
      }
      __syncthreads();
      WmmaAccumulateTile(&s_w[0][0], &s_act[0][0], &s_d[0], rg, ct, sub,
                         half_id, valid0, &acc[0][0][0]);
      __syncthreads();
      if (second) {
        for (int idx = tid; idx < 64 * 16; idx += 256) {
          const int tok = idx >> 4;
          const int seg = idx & 15;
          auto* dst = reinterpret_cast<uint4*>(&s_act[tok][seg * 8]);
          uint4 val = make_uint4(0U, 0U, 0U, 0U);
          const std::uint32_t pos =
              t0 + 64 + static_cast<std::uint32_t>(tok);
          if (pos < total) {
            const std::int32_t slot = sorted[begin + pos];
            const std::uint32_t token =
                static_cast<std::uint32_t>(slot) / used;
            const auto* src = reinterpret_cast<const uint4*>(
                x_rot + static_cast<std::size_t>(token) * K +
                static_cast<std::size_t>(b) * kTrellisBlock + seg * 8);
            val = *src;
          }
          *dst = val;
        }
        __syncthreads();
        WmmaAccumulateTile(&s_w[0][0], &s_act[0][0], &s_d[0], rg, ct, sub,
                           half_id, valid1, &acc[1][0][0]);
        __syncthreads();
      }
    }
#pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
      if (ti == 1 && !second)
        break;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const int pos = static_cast<int>(t0) + ti * 64 + ct * 32 + cc * 16 +
                          sub;
          if (pos < static_cast<int>(total)) {
            const std::int32_t slot = sorted[begin + pos];
            float* base = out + static_cast<std::size_t>(slot) * m;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const std::uint32_t row =
                  row_base + rg * 32 + rr * 16 + 2 * i + half_id;
              const float v = acc[ti][rr][cc][i];
              base[row] = std::isfinite(v) ? v : 0.0F;
            }
          }
        }
      }
    }
  }
}

/// Down projection on one expert's bucket with the same 128x64 WMMA tile as
/// the gate/up kernel. `x_rot` holds the already-rotated per-slot inputs, one
/// row per slot; `sorted` maps bucket positions back to those slot rows.
template<class Traits, int K>
__launch_bounds__(256) __global__ void TrellisDownWmma64Kernel(
    const std::uint8_t* __restrict__ w,
    const __half* __restrict__ x_rot,
    const std::uint32_t* __restrict__ codebook,
    const std::int32_t* __restrict__ sorted,
    const std::int32_t* __restrict__ offsets,
    float* __restrict__ out, std::uint32_t m, std::size_t expert_stride) {
  static_assert(K % kTrellisBlock == 0);
  constexpr int kLdsStride = 144;
  constexpr int kBlocks = K / kTrellisBlock;
  constexpr std::size_t kRowBytes = kBlocks * Traits::kBlockBytes;
  const std::uint32_t expert = blockIdx.y;
  const std::int32_t begin = offsets[expert];
  const std::int32_t end = offsets[expert + 1];
  if (begin >= end)
    return;
  const std::uint32_t total = static_cast<std::uint32_t>(end - begin);
  const std::size_t stride =
      expert_stride != 0 ? expert_stride
                         : static_cast<std::size_t>(m) * kRowBytes;
  const std::uint8_t* matrix =
      w + static_cast<std::size_t>(expert) * stride;
  __shared__ __attribute__((aligned(16))) __half s_act[64][kLdsStride];
  __shared__ __attribute__((aligned(16))) __half s_w[128][kLdsStride];
  __shared__ __attribute__((aligned(16))) float s_d[128];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int sub = lane & 15;
  const int half_id = lane >> 4;
  const int rg = wave & 3;
  const int ct = wave >> 2;
  const std::uint32_t row_base = blockIdx.x * 128;
  __shared__ __attribute__((aligned(16))) std::uint32_t s_lut[2048];
  trellis::LoadCodebook(s_lut, codebook, tid, 256);
  __syncthreads();
  const std::uint32_t* lut = s_lut;
  const v8f zero{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  for (std::uint32_t t0 = 0; t0 < total; t0 += 128) {
    const bool second = t0 + 64 < total;
    const int valid0 = min<int>(64, static_cast<int>(total - t0));
    const int valid1 =
        second ? min<int>(64, static_cast<int>(total - t0 - 64)) : 0;
    v8f acc[2][2][2];
#pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc)
          acc[ti][rr][cc] = zero;
      }
    }
    for (int b = 0; b < kBlocks; ++b) {
      for (int task = tid; task < 128 * 8; task += 256) {
        const int row = task >> 3;
        const int seg = task & 7;
        const auto* rowp =
            matrix + static_cast<std::size_t>(row_base + row) * kRowBytes;
        typename Traits::Code code;
        if (seg == 0) {
          float d;
          Traits::LoadLane(rowp, b, seg, d, code);
          s_d[row] = d;
        } else {
          code = Traits::LoadCode(rowp, b, seg);
        }
        Half2 h[8];
        Traits::DecodeLane(code, lut, h);
        auto* dst = reinterpret_cast<Half2*>(&s_w[row][seg * 16]);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          dst[i] = h[i];
      }
      for (int idx = tid; idx < 64 * 16; idx += 256) {
        const int tok = idx >> 4;
        const int seg = idx & 15;
        auto* dst = reinterpret_cast<uint4*>(&s_act[tok][seg * 8]);
        uint4 val = make_uint4(0U, 0U, 0U, 0U);
        const std::uint32_t pos = t0 + static_cast<std::uint32_t>(tok);
        if (pos < total) {
          const std::int32_t slot = sorted[begin + pos];
          const auto* src = reinterpret_cast<const uint4*>(
              x_rot + static_cast<std::size_t>(slot) * K +
              static_cast<std::size_t>(b) * kTrellisBlock + seg * 8);
          val = *src;
        }
        *dst = val;
      }
      __syncthreads();
      WmmaAccumulateTile(&s_w[0][0], &s_act[0][0], &s_d[0], rg, ct, sub,
                         half_id, valid0, &acc[0][0][0]);
      __syncthreads();
      if (second) {
        for (int idx = tid; idx < 64 * 16; idx += 256) {
          const int tok = idx >> 4;
          const int seg = idx & 15;
          auto* dst = reinterpret_cast<uint4*>(&s_act[tok][seg * 8]);
          uint4 val = make_uint4(0U, 0U, 0U, 0U);
          const std::uint32_t pos =
              t0 + 64 + static_cast<std::uint32_t>(tok);
          if (pos < total) {
            const std::int32_t slot = sorted[begin + pos];
            const auto* src = reinterpret_cast<const uint4*>(
                x_rot + static_cast<std::size_t>(slot) * K +
                static_cast<std::size_t>(b) * kTrellisBlock + seg * 8);
            val = *src;
          }
          *dst = val;
        }
        __syncthreads();
        WmmaAccumulateTile(&s_w[0][0], &s_act[0][0], &s_d[0], rg, ct, sub,
                           half_id, valid1, &acc[1][0][0]);
        __syncthreads();
      }
    }
#pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
      if (ti == 1 && !second)
        break;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const int pos = static_cast<int>(t0) + ti * 64 + ct * 32 + cc * 16 +
                          sub;
          if (pos < static_cast<int>(total)) {
            const std::int32_t slot = sorted[begin + pos];
            float* base = out + static_cast<std::size_t>(slot) * m;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const std::uint32_t row =
                  row_base + rg * 32 + rr * 16 + 2 * i + half_id;
              const float v = acc[ti][rr][cc][i];
              base[row] = std::isfinite(v) ? v : 0.0F;
            }
          }
        }
      }
    }
  }
}

/// Down over one expert's bucket: blockIdx.y is the expert, blockIdx.x is the
template<class Traits, int K, int kRowsPerWave, int G>
__launch_bounds__(kBlockThreads) __global__ void TrellisDownBucketKernel(
    const std::uint8_t* __restrict__ w, const float* __restrict__ x,
    const float* __restrict__ signs,
    const std::uint32_t* __restrict__ codebook,
    const std::int32_t* __restrict__ sorted,
    const std::int32_t* __restrict__ offsets, float* __restrict__ out,
    std::uint32_t m, std::size_t expert_stride) {
  static_assert(K % kTrellisBlock == 0 && kRowsPerWave % 8 == 0);
  constexpr int kBlocks = K / kTrellisBlock;
  constexpr std::size_t kRowBytes = kBlocks * Traits::kBlockBytes;
  const std::uint32_t expert = blockIdx.y;
  const std::int32_t begin = offsets[expert];
  const std::int32_t end = offsets[expert + 1];
  if (begin >= end)
    return;
  const std::uint32_t total = static_cast<std::uint32_t>(end - begin);
  const std::size_t stride =
      expert_stride != 0 ? expert_stride
                         : static_cast<std::size_t>(m) * kRowBytes;
  __shared__ __attribute__((aligned(16))) std::uint32_t lut[2048];
  __shared__ __attribute__((aligned(16))) __half xh[G][K];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const std::uint32_t row0 =
      (blockIdx.x * kWaves + wave) * static_cast<std::uint32_t>(kRowsPerWave);
  trellis::LoadCodebook(lut, codebook, tid, kBlockThreads);
  const int lane_group = lane >> 3;
  const int l = lane & 7;
  const std::uint8_t* base = w + static_cast<std::size_t>(expert) * stride;
  for (std::uint32_t pos = 0; pos < total; pos += G) {
    if (pos != 0)
      __syncthreads();
    const int n = min<int>(G, static_cast<int>(total - pos));
    for (int task = wave; task < n * kBlocks; task += kWaves) {
      const int g = task / kBlocks;
      const std::int32_t slot = sorted[begin + pos + g];
      RotateBlockToLds(x + static_cast<std::size_t>(slot) * K, signs,
                       task % kBlocks, xh[g]);
    }
    __syncthreads();
    for (int i = 0; i < kRowsPerWave; i += 8) {
      float d[2][kBlocks];
      typename Traits::Code code[2][kBlocks];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const std::uint8_t* row =
            base +
            static_cast<std::size_t>(row0 + i + 4 * r + lane_group) * kRowBytes;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
          Traits::LoadLane(row, b, l, d[r][b], code[r][b]);
        }
      }
      float acc[G][2] = {};
#pragma unroll
      for (int b = 0; b < kBlocks; ++b) {
        Half2 wv[2][8];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          Traits::DecodeLane(code[r][b], lut, wv[r]);
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
          if (g < n) {
            Half2 xv[8];
            LoadPairs(xh[g] + b * kTrellisBlock + 16 * l, xv);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              acc[g][r] = __builtin_fmaf(d[r][b], Dot16(wv[r], xv), acc[g][r]);
            }
          }
        }
      }
#pragma unroll
      for (int g = 0; g < G; ++g) {
        if (g < n) {
          float sums[2];
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            sums[r] = SumLanes(acc[g][r], 8);
          }
          if (l == 0) {
            float* dst =
                out + static_cast<std::size_t>(sorted[begin + pos + g]) * m;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              dst[row0 + i + 4 * r + lane_group] =
                  std::isfinite(sums[r]) ? sums[r] : 0.0F;
            }
          }
        }
      }
    }
  }
}

__launch_bounds__(256) __global__ void TrellisZeroInvalidRowsKernel(
    const std::int32_t* __restrict__ ids, std::uint32_t rows,
    std::uint32_t num_experts, float* __restrict__ out0,
    float* __restrict__ out1, std::uint32_t width) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows)
    return;
  const std::int32_t e = ids[i];
  if (e >= 0 && static_cast<std::uint32_t>(e) < num_experts)
    return;
  float* dst = out0 + static_cast<std::size_t>(i) * width;
  for (std::uint32_t r = 0; r < width; ++r)
    dst[r] = 0.0F;
  if (out1 != nullptr) {
    dst = out1 + static_cast<std::size_t>(i) * width;
    for (std::uint32_t r = 0; r < width; ++r)
      dst[r] = 0.0F;
  }
}

}  // namespace

namespace {

/// Rows per expert group: the batch rounded up to a power of two, capped at
/// `limit` (larger groups take several passes over the expert's weights).
/// Gate/up groups stop at four: eight rotated 2560-wide rows would take
/// 40 KB of LDS and halve the resident waves.
std::uint32_t GroupRows(std::uint32_t tokens, std::uint32_t limit) {
  std::uint32_t g = 1;
  while (g < tokens && g < limit) {
    g *= 2;
  }
  return g;
}

}  // namespace

bool TrellisGatedProj(const void* gate, const void* up, const float* x,
                      const float* signs, const std::uint32_t* codebook,
                      const std::int32_t* ids, float* gate_out, float* up_out,
                      std::uint32_t m, std::uint32_t k, std::uint32_t tokens,
                      std::uint32_t used, hipStream_t stream, int tqp_k) {
  constexpr int kRowsPerWave = 8;
  constexpr std::uint32_t kRows = kWaves * kRowsPerWave;
  const auto run = [&](auto traits) -> bool {
    using Traits = decltype(traits);
    if (codebook == nullptr || k != 2560 || m % kRows != 0 || tokens == 0 ||
        used == 0 || used > 32 || tokens * used > kMaxGroupSlots) {
      return false;
    }
    const dim3 grid(m / kRows, tokens * used);
    const auto launch = [&](auto kernel) {
      hipLaunchKernelGGL(kernel, grid, dim3(kBlockThreads), 0, stream,
                         static_cast<const std::uint8_t*>(gate),
                         static_cast<const std::uint8_t*>(up), x, signs,
                         codebook, ids, gate_out, up_out, m, tokens, used,
                         std::size_t{0});
    };
    switch (GroupRows(tokens, 4)) {
      case 1:
        launch(TrellisGatedVecKernel<Traits, 2560, kRowsPerWave, 1>);
        break;
      case 2:
        launch(TrellisGatedVecKernel<Traits, 2560, kRowsPerWave, 2>);
        break;
      default:
        launch(TrellisGatedVecKernel<Traits, 2560, kRowsPerWave, 4>);
        break;
    }
    return true;
  };
  return DispatchTqp(tqp_k, run);
}

bool TrellisDownVec(const void* w, const float* x, const float* signs,
                    const std::uint32_t* codebook, const std::int32_t* ids,
                    float* out, std::uint32_t m, std::uint32_t k,
                    std::uint32_t tokens, std::uint32_t used,
                    hipStream_t stream, int tqp_k,
                    std::size_t expert_stride) {
  constexpr int kRowsPerWave = 16;
  constexpr std::uint32_t kRows = kWaves * kRowsPerWave;
  const auto run = [&](auto traits) -> bool {
    using Traits = decltype(traits);
    if (codebook == nullptr || k != 640 || m % kRows != 0 || tokens == 0 ||
        used == 0 || tokens * used > kMaxGroupSlots) {
      return false;
    }
    const std::uint32_t slots = tokens * used;
    const dim3 grid(m / kRows, slots);
    const auto launch = [&](auto kernel) {
      hipLaunchKernelGGL(kernel, grid, dim3(kBlockThreads), 0, stream,
                         static_cast<const std::uint8_t*>(w), x, signs,
                         codebook, ids, out, m, slots, expert_stride);
    };
    switch (GroupRows(tokens, 8)) {
      case 1:
        launch(TrellisDownVecKernel<Traits, 640, kRowsPerWave, 1>);
        break;
      case 2:
        launch(TrellisDownVecKernel<Traits, 640, kRowsPerWave, 2>);
        break;
      case 4:
        launch(TrellisDownVecKernel<Traits, 640, kRowsPerWave, 4>);
        break;
      default:
        launch(TrellisDownVecKernel<Traits, 640, kRowsPerWave, 8>);
        break;
    }
    return true;
  };
  return DispatchTqp(tqp_k, run);
}

void TrellisRotateRows(const float* in_f32, const __half* in_f16, __half* out,
                       const float* signs, std::uint32_t rows, std::uint32_t k,
                       hipStream_t stream) {
  const std::uint32_t blocks = rows * (k / kTrellisBlock);
  if (blocks == 0) {
    return;
  }
  const dim3 grid((blocks + kWaves - 1) / kWaves);
  if (in_f32 != nullptr) {
    hipLaunchKernelGGL(TrellisRotateKernel<float>, grid, dim3(kBlockThreads), 0,
                       stream, in_f32, out, signs, blocks, k);
  } else {
    hipLaunchKernelGGL(TrellisRotateKernel<__half>, grid, dim3(kBlockThreads),
                       0, stream, in_f16, out, signs, blocks, k);
  }
}

bool TrellisBucket(const std::int32_t* ids, std::uint32_t ids_count,
                   std::uint32_t num_experts, std::int32_t* offsets,
                   std::int32_t* sorted, std::uint32_t max_sorted,
                   hipStream_t stream) {
  if (ids == nullptr || offsets == nullptr || sorted == nullptr ||
      num_experts == 0 || num_experts > 4096 || ids_count > max_sorted) {
    return false;
  }
  const std::size_t shared = std::size_t{num_experts} * 2 * sizeof(std::uint32_t);
  hipLaunchKernelGGL(TrellisBucketKernel, dim3(1), dim3(512), shared, stream,
                     ids, ids_count, num_experts, offsets, sorted, max_sorted);
  return true;
}

bool TrellisGatedProjBucketed(
    const void* gate, const void* up, const __half* x_rot,
    const std::uint32_t* codebook, const std::int32_t* sorted,
    const std::int32_t* offsets, std::uint32_t num_experts, float* gate_out,
    float* up_out, std::uint32_t m, std::uint32_t k, std::uint32_t tokens,
    std::uint32_t used, hipStream_t stream, int tqp_k) {
  constexpr int kRowsPerWave = 8;
  constexpr std::uint32_t kRows = kWaves * kRowsPerWave;
  const auto run = [&](auto traits) -> bool {
    using Traits = decltype(traits);
    if (gate == nullptr || up == nullptr || x_rot == nullptr ||
        codebook == nullptr || sorted == nullptr || offsets == nullptr ||
        num_experts == 0 || k != 2560 || m % kRows != 0 || tokens == 0 ||
        used == 0 || used > 32) {
      return false;
    }
    const dim3 grid(m / kRows, num_experts);
    hipLaunchKernelGGL((TrellisGatedBucketKernel<Traits, 2560, kRowsPerWave, 12>),
                       grid, dim3(kBlockThreads), 0, stream,
                       static_cast<const std::uint8_t*>(gate),
                       static_cast<const std::uint8_t*>(up), x_rot, codebook,
                       sorted, offsets, gate_out, up_out, m, used,
                       std::size_t{0});
    return true;
  };
  return DispatchTqp(tqp_k, run);
}

bool TrellisGatedProjBucketedWmma(
    const void* gate, const void* up, const __half* x_rot,
    const std::uint32_t* codebook, const std::int32_t* sorted,
    const std::int32_t* offsets, std::uint32_t num_experts, float* gate_out,
    float* up_out, std::uint32_t m, std::uint32_t k, std::uint32_t tokens,
    std::uint32_t used, hipStream_t stream, int tqp_k) {
  const auto run = [&](auto traits) -> bool {
    using Traits = decltype(traits);
    if (gate == nullptr || up == nullptr || x_rot == nullptr ||
        codebook == nullptr || sorted == nullptr || offsets == nullptr ||
        num_experts == 0 || k != 2560 || m % 128 != 0 || tokens == 0 ||
        used == 0 || used > 32) {
      return false;
    }
    const dim3 grid(m / 128, num_experts, 2);
    hipLaunchKernelGGL((TrellisGatedWmma64Kernel<Traits, 2560>), grid,
                       dim3(256), 0, stream,
                       static_cast<const std::uint8_t*>(gate),
                       static_cast<const std::uint8_t*>(up), x_rot, codebook,
                       sorted, offsets, gate_out, up_out, m, used,
                       std::size_t{0});
    return true;
  };
  return DispatchTqp(tqp_k, run);
}

bool TrellisDownVecBucketed(const void* w, const float* x,
                            const float* signs,
                            const std::uint32_t* codebook,
                            const std::int32_t* sorted,
                            const std::int32_t* offsets,
                            std::uint32_t num_experts, float* out,
                            std::uint32_t m, std::uint32_t k,
                            std::uint32_t rows, hipStream_t stream, int tqp_k,
                            std::size_t expert_stride) {
  constexpr int kRowsPerWave = 16;
  constexpr std::uint32_t kRows = kWaves * kRowsPerWave;
  const auto run = [&](auto traits) -> bool {
    using Traits = decltype(traits);
    if (w == nullptr || x == nullptr || signs == nullptr ||
        codebook == nullptr || sorted == nullptr || offsets == nullptr ||
        num_experts == 0 || k != 640 || m % kRows != 0 || rows == 0) {
      return false;
    }
    const dim3 grid(m / kRows, num_experts);
    hipLaunchKernelGGL((TrellisDownBucketKernel<Traits, 640, kRowsPerWave, 24>),
                       grid, dim3(kBlockThreads), 0, stream,
                       static_cast<const std::uint8_t*>(w), x, signs, codebook,
                       sorted, offsets, out, m, expert_stride);
    return true;
  };
  return DispatchTqp(tqp_k, run);
}

bool TrellisDownWmmaBucketed(const void* w, const __half* x_rot,
                             const std::uint32_t* codebook,
                             const std::int32_t* sorted,
                             const std::int32_t* offsets,
                             std::uint32_t num_experts, float* out,
                             std::uint32_t m, std::uint32_t k,
                             std::uint32_t rows, hipStream_t stream, int tqp_k,
                             std::size_t expert_stride) {
  const auto run = [&](auto traits) -> bool {
    using Traits = decltype(traits);
    if (w == nullptr || x_rot == nullptr || codebook == nullptr ||
        sorted == nullptr || offsets == nullptr || num_experts == 0 ||
        k != 640 || m % 128 != 0 || rows == 0) {
      return false;
    }
    const dim3 grid(m / 128, num_experts);
    hipLaunchKernelGGL((TrellisDownWmma64Kernel<Traits, 640>), grid, dim3(256),
                       0, stream, static_cast<const std::uint8_t*>(w), x_rot,
                       codebook, sorted, offsets, out, m, expert_stride);
    return true;
  };
  return DispatchTqp(tqp_k, run);
}

void TrellisZeroInvalidRows(const std::int32_t* ids, std::uint32_t rows,
                            std::uint32_t num_experts, float* out0,
                            float* out1, std::uint32_t width,
                            hipStream_t stream) {
  if (ids == nullptr || out0 == nullptr || rows == 0) {
    return;
  }
  const dim3 grid((rows + 255) / 256);
  hipLaunchKernelGGL(TrellisZeroInvalidRowsKernel, grid, dim3(256), 0, stream,
                     ids, rows, num_experts, out0, out1, width);
}

}  // namespace gufo::ext::flash_next_gyro::rocm


