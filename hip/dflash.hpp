#ifndef GUFO_MODELS_GEMMA4_HIP_DFLASH_HPP_
#define GUFO_MODELS_GEMMA4_HIP_DFLASH_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::gemma4::rocm {

/// DFlash per-head Q post-processing: Q = rope(rms(q) * q_norm) at positions
/// first_position + row, then scaled by `scale`. One block per (row, head);
/// head_dim must be 128.
void DflashQPost(float* q, const float* q_norm, const float* inv_freq,
                 std::uint32_t rows, std::uint32_t heads,
                 std::uint32_t head_dim, std::uint32_t first_position,
                 float eps, float scale, hipStream_t stream);

/// DFlash K/V post-processing: K = rope(rms(k) * k_norm) and V = v (no
/// norm), both written as binary16 into the context ring at slot
/// (first_position + row) % ring. One block per (row, KV head).
void DflashKVPost(const float* k, const float* v, const float* k_norm,
                  const float* inv_freq, std::uint16_t* k_cache,
                  std::uint16_t* v_cache, std::uint32_t rows,
                  std::uint32_t kv_heads, std::uint32_t head_dim,
                  std::uint32_t first_position, std::uint32_t ring, float eps,
                  bool linear, hipStream_t stream);

/// Non-causal block attention: row r (position context_end + r) attends
/// every context key in [context_end + rows - window, context_end) from the
/// ring and every block key in [context_end, context_end + rows) from the
/// linear block buffer. Q is already scaled. One block per (row, head).
void DflashAttention(const float* q, const std::uint16_t* k_cache,
                     const std::uint16_t* v_cache, const std::uint16_t* block_k,
                     const std::uint16_t* block_v, float* out,
                     std::uint32_t rows, std::uint32_t heads,
                     std::uint32_t kv_heads, std::uint32_t head_dim,
                     std::uint32_t context_end, std::uint32_t window,
                     std::uint32_t ring, hipStream_t stream);

/// out = silu(gate) * up, elementwise over `count` values.
void DflashSiluMul(const float* gate, const float* up, float* out,
                   std::size_t count, hipStream_t stream);

/// out = a + b, elementwise over `count` values (out may alias a or b).
void DflashAdd(const float* a, const float* b, float* out, std::size_t count,
               hipStream_t stream);

}  // namespace gufo::models::gemma4::rocm

#endif  // GUFO_MODELS_GEMMA4_HIP_DFLASH_HPP_
