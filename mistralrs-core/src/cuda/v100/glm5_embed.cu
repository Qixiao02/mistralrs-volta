// GLM-5.3 token embedding rows gathered from an f16 table in pinned host memory that the device reads over UVA, so the
// table takes no device memory; and the greedy head: final norm, per-shard argmax and the combined token ids. The C ABI
// mirrors v100/glm5_embed.rs.

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 256;
constexpr int VEC_HALVES = 8;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int WARP = 32;

constexpr int HEAD_STREAMS = 4;
constexpr int NORM_THREADS = 256;
constexpr int NORM_WARPS = NORM_THREADS / WARP;
constexpr int ARGMAX_THREADS = 1024;
constexpr int ARGMAX_UNROLL = 4;
constexpr int ARGMAX_WARPS = ARGMAX_THREADS / WARP;
constexpr int COMBINE_MAX_ROWS = 64;
constexpr int CELL_FLAG_WORDS = 16;
constexpr uint32_t CELL_READY = 1u;
constexpr uint32_t F32_SIGN = 0x80000000u;
constexpr uint32_t LOW_ALL = 0xffffffffu;
constexpr int KEY_SHIFT = 32;
constexpr float FP16_FINITE_MAX = 65504.0f;

__device__ __forceinline__ float saturate_f16(float x) {
  return fminf(fmaxf(x, -FP16_FINITE_MAX), FP16_FINITE_MAX);
}

// One block per row; a row is `vecs` 16-byte vectors.
__global__ void __launch_bounds__(THREADS) gather_kernel(const uint4 *table, const uint32_t *ids, uint4 *out, int vecs) {
  const uint4 *src = table + (size_t)ids[blockIdx.x] * vecs;
  uint4 *dst = out + (size_t)blockIdx.x * vecs;
  for (int v = threadIdx.x; v < vecs; v += THREADS) {
    dst[v] = src[v];
  }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int mask = WARP / 2; mask > 0; mask >>= 1) {
    v = __fadd_rn(v, __shfl_xor_sync(FULL_MASK, v, mask));
  }
  return v;
}

__device__ __forceinline__ float block_sum(float v, float *s_warp) {
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  v = warp_sum(v);
  if (lane == 0) {
    s_warp[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < NORM_WARPS; ++w) {
    total = __fadd_rn(total, s_warp[w]);
  }
  return total;
}

// Same arithmetic, in the same order, as the generic mean-over-streams + RMS norm followed by a cast to f16, with the
// row's means kept in registers between the two passes. One block per row.
template <int COLS>
__global__ void __launch_bounds__(NORM_THREADS)
    head_norm_kernel(const float *__restrict__ h, const float *__restrict__ norm_w, __half *__restrict__ out, int hidden,
                     float eps) {
  __shared__ float s_warp[NORM_WARPS];
  const int tid = threadIdx.x;
  const float *h_row = h + static_cast<size_t>(blockIdx.x) * HEAD_STREAMS * hidden;
  __half *out_row = out + static_cast<size_t>(blockIdx.x) * hidden;
  const float inv_n = __fdiv_rn(1.0f, static_cast<float>(HEAD_STREAMS));
  float v[COLS][HEAD_STREAMS];
#pragma unroll
  for (int k = 0; k < COLS; ++k) {
#pragma unroll
    for (int s = 0; s < HEAD_STREAMS; ++s) {
      v[k][s] = h_row[s * hidden + tid + k * NORM_THREADS];
    }
  }
  float mean[COLS];
  float local_sq = 0.0f;
#pragma unroll
  for (int k = 0; k < COLS; ++k) {
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < HEAD_STREAMS; ++s) {
      sum = __fadd_rn(sum, v[k][s]);
    }
    mean[k] = __fmul_rn(sum, inv_n);
    local_sq = __fmaf_rn(mean[k], mean[k], local_sq);
  }
  const float total_sq = block_sum(local_sq, s_warp);
  const float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total_sq, static_cast<float>(hidden)), eps)));
#pragma unroll
  for (int k = 0; k < COLS; ++k) {
    const int c = tid + k * NORM_THREADS;
    out_row[c] = __float2half_rn(saturate_f16(__fmul_rn(__fmul_rn(mean[k], inv_rms), norm_w[c])));
  }
}

// Order-preserving key of a logit with ties to the lower index: a larger key wins. NaN loses to everything, -0 equals +0.
__device__ __forceinline__ unsigned long long score_key(float v, uint32_t index) {
  uint32_t u = 0u;
  if (v == v) {
    v = v == 0.0f ? 0.0f : v;
    u = __float_as_uint(v);
    u = (u & F32_SIGN) != 0u ? ~u : (u | F32_SIGN);
  }
  return (static_cast<unsigned long long>(u) << KEY_SHIFT) | static_cast<unsigned long long>(LOW_ALL - index);
}

__device__ __forceinline__ unsigned long long umax64(unsigned long long a, unsigned long long b) { return a > b ? a : b; }

__device__ __forceinline__ unsigned long long warp_max_key(unsigned long long key) {
#pragma unroll
  for (int mask = WARP / 2; mask > 0; mask >>= 1) {
    key = umax64(key, __shfl_xor_sync(FULL_MASK, key, mask));
  }
  return key;
}

// One block per row: the best key of the row's `cols` logits, whose first element has global index `index_base`.
template <bool VECTOR>
__global__ void __launch_bounds__(ARGMAX_THREADS)
    shard_argmax_kernel(const __half *__restrict__ logits, unsigned long long *__restrict__ keys, int cols,
                        uint32_t index_base) {
  __shared__ unsigned long long s_warp[ARGMAX_WARPS];
  const __half *row = logits + static_cast<size_t>(blockIdx.x) * cols;
  const int tid = threadIdx.x;
  unsigned long long best = 0ull;
  if (VECTOR) {
    const uint4 *vecs = reinterpret_cast<const uint4 *>(row);
#pragma unroll ARGMAX_UNROLL
    for (int v = tid; v < cols / VEC_HALVES; v += ARGMAX_THREADS) {
      const uint4 raw = vecs[v];
      const __half2 *pairs = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
      for (int p = 0; p < VEC_HALVES / 2; ++p) {
        const float2 f = __half22float2(pairs[p]);
        const uint32_t i = index_base + static_cast<uint32_t>(v * VEC_HALVES + 2 * p);
        best = umax64(best, umax64(score_key(f.x, i), score_key(f.y, i + 1)));
      }
    }
  } else {
    for (int i = tid; i < cols; i += ARGMAX_THREADS) {
      best = umax64(best, score_key(__half2float(row[i]), index_base + static_cast<uint32_t>(i)));
    }
  }
  best = warp_max_key(best);
  if (tid % WARP == 0) {
    s_warp[tid / WARP] = best;
  }
  __syncthreads();
  if (tid < WARP) {
    best = tid < ARGMAX_WARPS ? s_warp[tid] : 0ull;
    best = warp_max_key(best);
    if (tid == 0) {
      keys[blockIdx.x] = best;
    }
  }
}

// One thread per row: the best key over the ranks' keys (`[world][rows]`) as a token id, also published to the pinned
// host cell when there is one: ids first, then the ready flag.
__global__ void __launch_bounds__(COMBINE_MAX_ROWS)
    combine_kernel(const unsigned long long *__restrict__ keys, uint32_t *__restrict__ tokens, uint32_t *cell, int rows,
                   int world) {
  const int row = threadIdx.x;
  if (row < rows) {
    unsigned long long best = 0ull;
    for (int r = 0; r < world; ++r) {
      best = umax64(best, keys[r * rows + row]);
    }
    const uint32_t token = LOW_ALL - static_cast<uint32_t>(best & 0xffffffffull);
    tokens[row] = token;
    if (cell != nullptr) {
      volatile uint32_t *slot = cell + CELL_FLAG_WORDS + row;
      *slot = token;
    }
  }
  if (cell != nullptr) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
      volatile uint32_t *flag = cell;
      *flag = CELL_READY;
      __threadfence_system();
    }
  }
}

int launch_head_norm(const float *h, const float *norm_w, __half *out, int rows, int hidden, float eps,
                     cudaStream_t stream) {
  switch (hidden / NORM_THREADS) {
    case 8:
      head_norm_kernel<8><<<rows, NORM_THREADS, 0, stream>>>(h, norm_w, out, hidden, eps);
      break;
    case 16:
      head_norm_kernel<16><<<rows, NORM_THREADS, 0, stream>>>(h, norm_w, out, hidden, eps);
      break;
    case 24:
      head_norm_kernel<24><<<rows, NORM_THREADS, 0, stream>>>(h, norm_w, out, hidden, eps);
      break;
    case 32:
      head_norm_kernel<32><<<rows, NORM_THREADS, 0, stream>>>(h, norm_w, out, hidden, eps);
      break;
    default:
      return static_cast<int>(cudaErrorInvalidValue);
  }
  return static_cast<int>(cudaGetLastError());
}

} // namespace

extern "C" int mistralrs_v100_glm5_embed_gather(const void *table, const uint32_t *ids, void *out, int32_t rows,
                                                int32_t hidden, int64_t stream) {
  if (rows <= 0 || hidden <= 0 || hidden % VEC_HALVES != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  gather_kernel<<<rows, THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint4 *>(table), ids, static_cast<uint4 *>(out), hidden / VEC_HALVES);
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? 0 : static_cast<int>(err);
}

extern "C" int mistralrs_v100_glm5_head_norm(const float *h, const float *norm_w, void *out, int32_t rows,
                                             int32_t hidden, float eps, int64_t stream) {
  if (rows <= 0 || hidden <= 0 || hidden % NORM_THREADS != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  return launch_head_norm(h, norm_w, static_cast<__half *>(out), rows, hidden, eps,
                          reinterpret_cast<cudaStream_t>(stream));
}

extern "C" int mistralrs_v100_glm5_head_argmax(const void *logits, unsigned long long *keys, int32_t rows,
                                               int32_t cols, uint32_t index_base, int64_t stream) {
  if (rows <= 0 || cols <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const bool vector = cols % VEC_HALVES == 0 && reinterpret_cast<uintptr_t>(logits) % sizeof(uint4) == 0;
  if (vector) {
    shard_argmax_kernel<true><<<rows, ARGMAX_THREADS, 0, st>>>(static_cast<const __half *>(logits), keys, cols,
                                                                  index_base);
  } else {
    shard_argmax_kernel<false><<<rows, ARGMAX_THREADS, 0, st>>>(static_cast<const __half *>(logits), keys, cols,
                                                                   index_base);
  }
  return static_cast<int>(cudaGetLastError());
}

extern "C" int mistralrs_v100_glm5_head_combine(const unsigned long long *keys, uint32_t *tokens, uint32_t *cell,
                                                int32_t rows, int32_t world, int64_t stream) {
  if (rows <= 0 || rows > COMBINE_MAX_ROWS || world <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  combine_kernel<<<1, COMBINE_MAX_ROWS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(keys, tokens, cell, rows, world);
  return static_cast<int>(cudaGetLastError());
}

extern "C" uint32_t mistralrs_v100_glm5_head_cell_ready() { return CELL_READY; }
extern "C" int32_t mistralrs_v100_glm5_head_cell_flag_words() { return CELL_FLAG_WORDS; }
extern "C" int32_t mistralrs_v100_glm5_head_max_rows() { return COMBINE_MAX_ROWS; }
