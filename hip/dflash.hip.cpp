// DFlash block-diffusion kernels: per-head Q/K RMS norms with standard RoPE,
// binary16 K/V context rings, non-causal block attention, SwiGLU and a plain
// residual add. The E4B drafter fixes head_dim at 128, so these kernels are
// written for that width.
#include "hip/dflash.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace gufo::models::gemma4::rocm {
namespace {

constexpr int kThreads = 128;
constexpr int kWave = 32;
constexpr int kWaves = kThreads / kWave;
constexpr int kHeadDim = 128;

template<int M>
__device__ __forceinline__ float XorLane(float v) {
  static_assert(M > 0 && M < kWave && (M & (M - 1)) == 0);
  const int x = __float_as_int(v);
  if constexpr (M == 16) {
    return __int_as_float(__builtin_amdgcn_permlanex16(
        x, x, 0x76543210, 0xfedcba98, false, false));
  } else {
    return __int_as_float(
        __builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xf, 0xf, true));
  }
}

__device__ __forceinline__ float WaveSum(float v) {
  v += XorLane<16>(v);
  v += XorLane<8>(v);
  v += XorLane<4>(v);
  v += XorLane<2>(v);
  return v + XorLane<1>(v);
}

__device__ inline float BlockSum(float v, float* scratch) {
  v = WaveSum(v);
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  __syncthreads();
  if (lane == 0) {
    scratch[wave] = v;
  }
  __syncthreads();
  float total = 0.0F;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    total += scratch[w];
  }
  return total;
}

__device__ __forceinline__ float RmsScale(float sum_squares, float eps) {
  return rsqrtf(sum_squares / static_cast<float>(kHeadDim) + eps);
}

struct QPostArgs {
  float* q;
  const float* q_norm;
  const float* inv_freq;
  std::uint32_t rows;
  std::uint32_t heads;
  std::uint32_t first_position;
  float eps;
  float scale;
};

struct KVPostArgs {
  const float* k;
  const float* v;
  const float* k_norm;
  const float* inv_freq;
  std::uint16_t* k_cache;
  std::uint16_t* v_cache;
  std::uint32_t rows;
  std::uint32_t kv_heads;
  std::uint32_t first_position;
  std::uint32_t ring;
  float eps;
  bool linear;
};

__global__ void __launch_bounds__(kThreads) QPostKernel(QPostArgs a) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::size_t base =
      (static_cast<std::size_t>(row) * a.heads + head) * kHeadDim;
  __shared__ float scratch[kWaves];
  __shared__ float norm[kHeadDim];
  const float x = a.q[base + tid];
  const float r = RmsScale(BlockSum(x * x, scratch), a.eps);
  norm[tid] = x * r * a.q_norm[tid];
  __syncthreads();
  if (tid < kHeadDim / 2) {
    const float angle =
        static_cast<float>(a.first_position + row) * a.inv_freq[tid];
    float s = 0.0F;
    float c = 0.0F;
    sincosf(angle, &s, &c);
    const float x0 = norm[tid];
    const float x1 = norm[tid + kHeadDim / 2];
    a.q[base + tid] = (x0 * c - x1 * s) * a.scale;
    a.q[base + tid + kHeadDim / 2] = (x0 * s + x1 * c) * a.scale;
  }
}

__global__ void __launch_bounds__(kThreads) KVPostKernel(KVPostArgs a) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::size_t base =
      (static_cast<std::size_t>(row) * a.kv_heads + head) * kHeadDim;
  const std::uint32_t slot = a.linear ? row : (a.first_position + row) % a.ring;
  const std::size_t cache_base =
      static_cast<std::size_t>(slot) * a.kv_heads * kHeadDim + head * kHeadDim;
  auto* v_cache = reinterpret_cast<__half*>(a.v_cache);
  v_cache[cache_base + tid] = __float2half(a.v[base + tid]);

  __shared__ float scratch[kWaves];
  __shared__ float norm[kHeadDim];
  const float x = a.k[base + tid];
  const float r = RmsScale(BlockSum(x * x, scratch), a.eps);
  norm[tid] = x * r * a.k_norm[tid];
  __syncthreads();
  if (tid < kHeadDim / 2) {
    const float angle =
        static_cast<float>(a.first_position + row) * a.inv_freq[tid];
    float s = 0.0F;
    float c = 0.0F;
    sincosf(angle, &s, &c);
    const float x0 = norm[tid];
    const float x1 = norm[tid + kHeadDim / 2];
    auto* k_cache = reinterpret_cast<__half*>(a.k_cache);
    k_cache[cache_base + tid] = __float2half(x0 * c - x1 * s);
    k_cache[cache_base + tid + kHeadDim / 2] = __float2half(x0 * s + x1 * c);
  }
}

struct AttentionArgs {
  const float* q;
  const std::uint16_t* k_cache;
  const std::uint16_t* v_cache;
  const std::uint16_t* block_k;
  const std::uint16_t* block_v;
  float* out;
  std::uint32_t rows;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t context_end;
  std::uint32_t window;
  std::uint32_t ring;
};

template<int D>
struct WaveState {
  static constexpr int kPerLane = D / kWave;
  float m;
  float l;
  float acc[kPerLane];
};

template<int D>
__device__ inline void Attend(const AttentionArgs& a, const float* q_lane,
                              std::uint32_t kvh, std::uint32_t begin,
                              std::uint32_t end, WaveState<D>& st) {
  constexpr int P = D / kWave;
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const std::size_t stride = static_cast<std::size_t>(a.kv_heads) * D;
  std::uint32_t first =
      begin + ((wave - static_cast<int>(begin % kWaves)) + kWaves) % kWaves;
  for (std::uint32_t key = first; key < end; key += kWaves) {
    const bool context = key < a.context_end;
    const std::uint32_t slot =
        context ? (a.ring != 0 ? key % a.ring : key) : key - a.context_end;
    const std::uint16_t* k_base = context ? a.k_cache : a.block_k;
    const std::uint16_t* v_base = context ? a.v_cache : a.block_v;
    const auto* k = reinterpret_cast<const __half*>(k_base) + slot * stride +
                    kvh * D + lane * P;
    const auto* v = reinterpret_cast<const __half*>(v_base) + slot * stride +
                    kvh * D + lane * P;
    float dot = 0.0F;
#pragma unroll
    for (int i = 0; i < P; ++i) {
      dot += q_lane[i] * __half2float(k[i]);
    }
    const float s = WaveSum(dot);
    const float m_new = fmaxf(st.m, s);
    const float correction = expf(st.m - m_new);
    const float p = expf(s - m_new);
    st.l = st.l * correction + p;
#pragma unroll
    for (int i = 0; i < P; ++i) {
      st.acc[i] = st.acc[i] * correction + p * __half2float(v[i]);
    }
    st.m = m_new;
  }
}

template<int D>
__device__ inline void Merge(const WaveState<D>& st, float* dst) {
  constexpr int P = D / kWave;
  __shared__ float s_m[kWaves];
  __shared__ float s_l[kWaves];
  __shared__ float s_acc[kWaves * D];
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  if (lane == 0) {
    s_m[wave] = st.m;
    s_l[wave] = st.l;
  }
#pragma unroll
  for (int i = 0; i < P; ++i) {
    s_acc[wave * D + lane * P + i] = st.acc[i];
  }
  __syncthreads();
  float m = -INFINITY;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    m = fmaxf(m, s_m[w]);
  }
  float l = 0.0F;
  float scale[kWaves];
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    scale[w] = s_m[w] == -INFINITY ? 0.0F : expf(s_m[w] - m);
    l += s_l[w] * scale[w];
  }
  for (int d = threadIdx.x; d < D; d += kThreads) {
    float acc = 0.0F;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) {
      acc += s_acc[w * D + d] * scale[w];
    }
    dst[d] = l > 0.0F ? acc / l : 0.0F;
  }
}

__global__ void __launch_bounds__(kThreads) AttentionKernel(AttentionArgs a) {
  constexpr int D = kHeadDim;
  constexpr int P = D / kWave;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t row = blockIdx.z;
  const std::uint32_t kvh = head / (a.heads / a.kv_heads);
  const std::uint32_t hi = a.context_end + a.rows;
  const std::uint32_t lo = a.window != 0 && hi > a.window ? hi - a.window : 0;
  const int lane = threadIdx.x % kWave;
  const float* qh =
      a.q + (static_cast<std::size_t>(row) * a.heads + head) * D + lane * P;
  float q_lane[P];
#pragma unroll
  for (int i = 0; i < P; ++i) {
    q_lane[i] = qh[i];
  }
  WaveState<D> st;
  st.m = -INFINITY;
  st.l = 0.0F;
#pragma unroll
  for (int i = 0; i < P; ++i) {
    st.acc[i] = 0.0F;
  }
  if (lo < hi) {
    Attend<D>(a, q_lane, kvh, lo, hi, st);
  }
  float* dst = a.out + (static_cast<std::size_t>(row) * a.heads + head) * D;
  Merge<D>(st, dst);
}

__global__ void SiluMulKernel(const float* gate, const float* up, float* out,
                              std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const float g = gate[i];
    out[i] = (g / (1.0F + expf(-g))) * up[i];
  }
}

__global__ void AddKernel(const float* a, const float* b, float* out,
                          std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    out[i] = a[i] + b[i];
  }
}

}  // namespace

void DflashQPost(float* q, const float* q_norm, const float* inv_freq,
                 std::uint32_t rows, std::uint32_t heads,
                 std::uint32_t head_dim, std::uint32_t first_position,
                 float eps, float scale, hipStream_t stream) {
  if (head_dim != kHeadDim || rows == 0 || heads == 0) {
    throw std::invalid_argument("DFlash Q post expects head_dim 128");
  }
  const dim3 grid(rows, heads);
  QPostKernel<<<grid, kThreads, 0, stream>>>(
      {q, q_norm, inv_freq, rows, heads, first_position, eps, scale});
}

void DflashKVPost(const float* k, const float* v, const float* k_norm,
                  const float* inv_freq, std::uint16_t* k_cache,
                  std::uint16_t* v_cache, std::uint32_t rows,
                  std::uint32_t kv_heads, std::uint32_t head_dim,
                  std::uint32_t first_position, std::uint32_t ring, float eps,
                  bool linear, hipStream_t stream) {
  if (head_dim != kHeadDim || rows == 0 || kv_heads == 0 ||
      (!linear && ring == 0)) {
    throw std::invalid_argument("DFlash KV post expects head_dim 128");
  }
  const dim3 grid(rows, kv_heads);
  KVPostKernel<<<grid, kThreads, 0, stream>>>(
      {k, v, k_norm, inv_freq, k_cache, v_cache, rows, kv_heads, first_position,
       ring, eps, linear});
}

void DflashAttention(const float* q, const std::uint16_t* k_cache,
                     const std::uint16_t* v_cache, const std::uint16_t* block_k,
                     const std::uint16_t* block_v, float* out,
                     std::uint32_t rows, std::uint32_t heads,
                     std::uint32_t kv_heads, std::uint32_t head_dim,
                     std::uint32_t context_end, std::uint32_t window,
                     std::uint32_t ring, hipStream_t stream) {
  if (head_dim != kHeadDim || rows == 0 || heads == 0 || kv_heads == 0 ||
      ring == 0) {
    throw std::invalid_argument("DFlash attention expects head_dim 128");
  }
  const dim3 grid(1, heads, rows);
  AttentionKernel<<<grid, kThreads, 0, stream>>>(
      {q, k_cache, v_cache, block_k, block_v, out, rows, heads, kv_heads,
       context_end, window, ring});
}

void DflashSiluMul(const float* gate, const float* up, float* out,
                   std::size_t count, hipStream_t stream) {
  if (count == 0) {
    return;
  }
  constexpr std::size_t kBlock = 256;
  const auto blocks = static_cast<unsigned int>((count + kBlock - 1) / kBlock);
  SiluMulKernel<<<blocks, kBlock, 0, stream>>>(gate, up, out, count);
}

void DflashAdd(const float* a, const float* b, float* out, std::size_t count,
               hipStream_t stream) {
  if (count == 0) {
    return;
  }
  constexpr std::size_t kBlock = 256;
  const auto blocks = static_cast<unsigned int>((count + kBlock - 1) / kBlock);
  AddKernel<<<blocks, kBlock, 0, stream>>>(a, b, out, count);
}

}  // namespace gufo::models::gemma4::rocm
