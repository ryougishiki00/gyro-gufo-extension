#ifndef GUFO_EXT_FLASH_NEXT_GYRO_TRELLIS_HPP_
#define GUFO_EXT_FLASH_NEXT_GYRO_TRELLIS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

/// Gyro trellis expert weights (TQ2_T, GGUF type 144) and their block-Hadamard
/// rotation; the vendored gyro/tq_ref.c is the normative decoder.
///
/// A 34-byte block holds an F16 scale d and 32 code bytes qs for 128 weights.
/// Step t (0..31) yields four weights from the 16-bit state
/// s = qs[(t + 31) % 32] << 8 | qs[t]: with x = (s & 0x7FFF) * 0x9E3779B1
/// they are d * cb[x >> 21] and d * cb[(x >> 10) & 2047], where cb is the
/// 2048-point F16-pair codebook.
///
/// Rotated tensors store each row as T·w with T = H_128·diag(signs) over the
/// reduction dimension. T is orthonormal, so the kernels rotate the input
/// once per row instead: (T·w)·(T·x) = w·x.
namespace gufo::ext::flash_next_gyro::rocm {

inline constexpr int kTrellisBlock = 128;
inline constexpr int kTrellisBlockBytes = 34;
inline constexpr int kTrellisCodebookPoints = 2048;

/// Routed TQ2_T gate and up projections of 1..N token rows, without SwiGLU:
/// gate[t][u][r] = gate_e·x_t, up[t][u][r] = up_e·x_t, e = ids[t * used + u].
/// Gufo's default MoeFfn applies SwiGLU between the two outputs, which is why
/// they are written separately. Inactive ids (< 0) write zeros. `signs`
/// rotates x when the weights are stored rotated (else null). Tokens routed
/// to the same expert share each weight decode; a token's result does not
/// depend on the others. Requires k == 2560, m % 64 == 0, used <= 32 and
/// tokens * used <= 512 (callers chunk wider passes into launches).
bool TrellisGatedProj(const void* gate, const void* up, const float* x,
                      const float* signs, const std::uint32_t* codebook,
                      const std::int32_t* ids, float* gate_out, float* up_out,
                      std::uint32_t m, std::uint32_t k, std::uint32_t tokens,
                      std::uint32_t used, hipStream_t stream,
                      bool tqp6 = false);

/// Routed TQ2_T down projection of the tokens * used independent slot rows:
/// out[s][r] = w_e·x_s, e = ids[s], for m = hidden rows of k = expert width
/// columns. Requires k == 640, m % 128 == 0 and tokens * used <= 512.
bool TrellisDownVec(const void* w, const float* x, const float* signs,
                    const std::uint32_t* codebook, const std::int32_t* ids,
                    float* out, std::uint32_t m, std::uint32_t k,
                    std::uint32_t tokens, std::uint32_t used,
                    hipStream_t stream, bool tqp6 = false,
                    std::size_t expert_stride = 0);

/// out[r] = T·x[r] as F16 for `rows` rows of k (k % 128 == 0), for direct
/// comparisons against the rotated-weight reference.
void TrellisRotateRows(const float* in_f32, const __half* in_f16, __half* out,
                       const float* signs, std::uint32_t rows, std::uint32_t k,
                       hipStream_t stream);

/// Compacts routed assignments by expert: `sorted[offsets[e] .. offsets[e+1])`
/// lists the input indices assigned to expert e. This is a single-block
/// device-side counting sort; it never synchronizes or copies ids to the host.
/// `max_sorted` bounds the ids that may be compacted.
bool TrellisBucket(const std::int32_t* ids, std::uint32_t ids_count,
                   std::uint32_t num_experts, std::int32_t* offsets,
                   std::int32_t* sorted, std::uint32_t max_sorted,
                   hipStream_t stream);

/// Expert-bucketed routed gate/up projections for full prefill batches: each
/// block owns one expert and a row tile, and walks every assignment in the
/// expert's bucket in G-token groups. Expert weights are decoded once per
/// group; the input token of assignment `i` is `i / used`.
bool TrellisGatedProjBucketed(
    const void* gate, const void* up, const __half* x_rot,
    const std::uint32_t* codebook, const std::int32_t* sorted,
    const std::int32_t* offsets, std::uint32_t num_experts, float* gate_out,
    float* up_out, std::uint32_t m, std::uint32_t k, std::uint32_t tokens,
    std::uint32_t used, hipStream_t stream, bool tqp6 = false);

/// WMMA variant of TrellisGatedProjBucketed: 128 weight rows x 64 tokens per
/// block, F16 weights decoded into LDS and F16 WMMA over 16x16 tiles. Requires
/// m % 128 == 0 and k == 2560.
bool TrellisGatedProjBucketedWmma(
    const void* gate, const void* up, const __half* x_rot,
    const std::uint32_t* codebook, const std::int32_t* sorted,
    const std::int32_t* offsets, std::uint32_t num_experts, float* gate_out,
    float* up_out, std::uint32_t m, std::uint32_t k, std::uint32_t tokens,
    std::uint32_t used, hipStream_t stream, bool tqp6 = false);

/// Expert-bucketed routed down projection for full prefill batches: each
/// block owns one expert and a row tile, and walks its sorted slot rows in
/// G-slot groups. `rows` is the number of independent slot rows.
bool TrellisDownVecBucketed(const void* w, const float* x, const float* signs,
                            const std::uint32_t* codebook,
                            const std::int32_t* sorted,
                            const std::int32_t* offsets,
                            std::uint32_t num_experts, float* out,
                            std::uint32_t m, std::uint32_t k,
                            std::uint32_t rows, hipStream_t stream,
                            bool tqp6 = false,
                            std::size_t expert_stride = 0);

/// WMMA variant of TrellisDownVecBucketed: 128 output rows x 64 slots per
/// block, with rotated F16 inputs supplied by the caller. Requires k == 640
/// and m % 128 == 0.
bool TrellisDownWmmaBucketed(const void* w, const __half* x_rot,
                             const std::uint32_t* codebook,
                             const std::int32_t* sorted,
                             const std::int32_t* offsets,
                             std::uint32_t num_experts, float* out,
                             std::uint32_t m, std::uint32_t k,
                             std::uint32_t rows, hipStream_t stream,
                             bool tqp6 = false,
                             std::size_t expert_stride = 0);

/// Writes zero output rows for assignments whose expert id is outside
/// `[0, num_experts)`; valid assignments are left for the bucketed kernels.
void TrellisZeroInvalidRows(const std::int32_t* ids, std::uint32_t rows,
                            std::uint32_t num_experts, float* out0,
                            float* out1, std::uint32_t width,
                            hipStream_t stream);

}  // namespace gufo::ext::flash_next_gyro::rocm

#endif  // GUFO_EXT_FLASH_NEXT_GYRO_TRELLIS_HPP_
