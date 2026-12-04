// QSA indexer helpers on SM70: the query RMSNorm + partial NeoX RoPE in one kernel (keeping the f16 roundings
// of the separate ops, one warp per (token, head) row), and each token's selected key blocks as a bitmask.

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int ROWS_PER_BLOCK = 4;
constexpr int MAX_HEAD_DIM = 256;
constexpr int BITS_THREADS = 128;
// 8192 words cover 262144 4-key blocks, i.e. 1M keys (compress_ratio=4), in 32 KiB dynamic SMEM.
constexpr int MAX_SELECT_WORDS = 8192;
static_assert(MAX_SELECT_WORDS * sizeof(uint32_t) <= 48 * 1024, "1M select_bits smem fits 48 KiB");

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = WARP / 2; o > 0; o >>= 1) {
    v += __shfl_xor_sync(FULL_MASK, v, o);
  }
  return v;
}

// x rows: token t, head h at x + t * token_stride + h * head_dim. cos/sin: [tokens, half]. out: [rows, head_dim].
__global__ void __launch_bounds__(ROWS_PER_BLOCK *WARP)
    qsa_index_query_kernel(const __half *__restrict__ x, int64_t token_stride,
                           int heads, int head_dim,
                           const __half *__restrict__ weight,
                           const __half *__restrict__ cos,
                           const __half *__restrict__ sin, int half, float eps,
                           __half *__restrict__ out, int rows) {
  __shared__ float normed[ROWS_PER_BLOCK][MAX_HEAD_DIM];
  const int w = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int row = blockIdx.x * ROWS_PER_BLOCK + w;
  if (row >= rows) {
    return;
  }
  const int token = row / heads;
  const __half *xr = x + token * token_stride + (int64_t)(row % heads) * head_dim;
  float ss = 0.0f;
  for (int i = lane; i < head_dim; i += WARP) {
    const float v = __half2float(xr[i]);
    normed[w][i] = v;
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(warp_sum(ss) / (float)head_dim + eps);
  for (int i = lane; i < head_dim; i += WARP) {
    normed[w][i] =
        __half2float(__float2half_rn(normed[w][i] * inv * __half2float(weight[i])));
  }
  __syncwarp();
  const __half *c = cos + (size_t)token * half;
  const __half *s = sin + (size_t)token * half;
  __half *o = out + (size_t)row * head_dim;
  for (int i = lane; i < head_dim; i += WARP) {
    float v = normed[w][i];
    if (i < half) {
      v = v * __half2float(c[i]) - normed[w][i + half] * __half2float(s[i]);
    } else if (i < 2 * half) {
      const int j = i - half;
      v = v * __half2float(c[j]) + normed[w][j] * __half2float(s[j]);
    }
    o[i] = __float2half_rn(v);
  }
}

// bits[t, :] has bit b set for every block b among token t's n_selected[t] selections.
__global__ void __launch_bounds__(BITS_THREADS)
    qsa_select_bits_kernel(const int32_t *__restrict__ selected,
                           const int32_t *__restrict__ n_selected,
                           uint32_t *__restrict__ bits, int topk, int words) {
  extern __shared__ uint32_t row[];
  const int t = blockIdx.x;
  for (int w = threadIdx.x; w < words; w += BITS_THREADS) {
    row[w] = 0u;
  }
  __syncthreads();
  const int n = n_selected[t];
  for (int j = threadIdx.x; j < n; j += BITS_THREADS) {
    const int blk = selected[(size_t)t * topk + j];
    if (blk >= 0 && blk < words * 32) {
      atomicOr(&row[blk >> 5], 1u << (blk & 31));
    }
  }
  __syncthreads();
  for (int w = threadIdx.x; w < words; w += BITS_THREADS) {
    bits[(size_t)t * words + w] = row[w];
  }
}

}  // namespace

extern "C" bool mistralrs_v100_qsa_index_query_supported(int32_t head_dim,
                                                        int32_t half) {
  return head_dim >= 1 && head_dim <= MAX_HEAD_DIM && half >= 0 &&
         2 * half <= head_dim;
}

extern "C" int32_t mistralrs_v100_qsa_index_query(
    const void *x, int64_t token_stride, int32_t tokens, int32_t heads,
    int32_t head_dim, const void *weight, const void *cos, const void *sin,
    int32_t half, float eps, void *out, int64_t stream) {
  if (!mistralrs_v100_qsa_index_query_supported(head_dim, half)) {
    return cudaErrorInvalidValue;
  }
  const int rows = tokens * heads;
  if (rows == 0) {
    return cudaSuccess;
  }
  qsa_index_query_kernel<<<(rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK,
                           ROWS_PER_BLOCK * WARP, 0, (cudaStream_t)stream>>>(
      static_cast<const __half *>(x), token_stride, heads, head_dim,
      static_cast<const __half *>(weight), static_cast<const __half *>(cos),
      static_cast<const __half *>(sin), half, eps, static_cast<__half *>(out),
      rows);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_qsa_select_bits_max_words() {
  return MAX_SELECT_WORDS;
}

// selected: [tokens, topk] i32 block ids, the first n_selected[t] valid; bits: [tokens, words] u32.
extern "C" int32_t mistralrs_v100_qsa_select_bits(const int32_t *selected,
                                                  const int32_t *n_selected,
                                                  uint32_t *bits, int32_t tokens,
                                                  int32_t topk, int32_t words,
                                                  int64_t stream) {
  if (words < 1 || words > MAX_SELECT_WORDS) {
    return cudaErrorInvalidValue;
  }
  if (tokens == 0) {
    return cudaSuccess;
  }
  const size_t smem = static_cast<size_t>(words) * sizeof(uint32_t);
  qsa_select_bits_kernel<<<tokens, BITS_THREADS, smem, (cudaStream_t)stream>>>(
      selected, n_selected, bits, topk, words);
  return cudaGetLastError();
}
