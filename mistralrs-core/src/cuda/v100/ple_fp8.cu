// Gather of n-gram (PLE) table rows that live in pinned host memory and are read over UVA, plus SM70 PLE ring,
// lossless GDN fast ring, and sharded W8 head top-k/sampling kernels.

#include <cfloat>
#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int WARPS_PER_BLOCK = 8;
constexpr int BYTES_PER_WORD = 4;
constexpr int LOOKUPS_PER_WARP = 4;
constexpr int FP8_HEAD_DIM_128 = 128;
constexpr int FP8_128_LANES_PER_ROW = 8;
constexpr int FP8_128_BYTES_PER_LANE = FP8_HEAD_DIM_128 / FP8_128_LANES_PER_ROW;
constexpr unsigned short F16_256_BITS = 0x5c00;
constexpr unsigned short E4M3_TO_F16_BIAS = 0x2000;
constexpr float E4M3_SUBNORMAL_STEP = 0.001953125f;
constexpr int E4M3_NAN = 0x7f;
constexpr int E4M3_MIN_NORMAL = 8;
constexpr int Q4_BLOCK = 32;
constexpr int Q4_BLOCK_BYTES = 18;
constexpr int Q4_HALF = 16;
constexpr int Q4_MAX_ROW_BLOCKS = 8;
constexpr float Q4_0_ZERO = 8.0f;
constexpr int CODEBOOK_IQ4_NL = 0;
constexpr int CODEBOOK_Q4_0 = 1;

constexpr unsigned int PAD_SLOT = 0xffffffffu;
constexpr int DTYPE_F16 = 0;
constexpr int DTYPE_BF16 = 1;
constexpr int DTYPE_F32 = 2;

constexpr int PLE_MAX_NGRAM = 8;
constexpr int PLE_MAX_HEADS = 64;
constexpr int PLE_MAX_HC = 8;
constexpr int PLE_RING_LEN = 32;
constexpr int PLE_RING_MASK = PLE_RING_LEN - 1;
constexpr int PLE_META_STRIDE = PLE_RING_LEN + 1;
constexpr int PLE_GATE_THREADS = 256;
constexpr int PLE_FUSED_CH_TILE = 64;
constexpr float PLE_GATE_MAG_FLOOR = 1.0e-6f;

constexpr int GDN_DIM = 128;
constexpr int GDN_HALF_DIM = GDN_DIM / 2;
constexpr int GDN_CONV_THREADS = 64;
constexpr int GDN_V_SPLITS = 8;
constexpr int GDN_V_TILE = GDN_DIM / GDN_V_SPLITS;
constexpr int GDN_V_PAIRS = GDN_V_TILE / 2;
constexpr int GDN_TILE_PAIRS = GDN_DIM * GDN_V_PAIRS;
constexpr int GDN_K_SPLITS = 16;
constexpr int GDN_K_PER_THREAD = GDN_DIM / GDN_K_SPLITS;
constexpr int GDN_VSPLIT_THREADS = GDN_K_SPLITS * GDN_V_PAIRS;
constexpr int GDN_VSPLIT_MIN_BLOCKS = 6;
constexpr int GDN_HALF_DIM_SHIFT = 6;
constexpr int GDN_HEAD_PAIRS_SHIFT = 13;
constexpr int GDN_V_PAIRS_SHIFT = 3;
constexpr int GDN_MAX_ROWS = 8;
constexpr int GDN_MAX_CONV_WIDTH = 4;
constexpr int GDN_FUSED_V_SPLITS_8 = 8;
constexpr int GDN_FUSED_V_SPLITS_4 = 4;
constexpr int GDN_FUSED_V4_MIN_HEADS = 11;
constexpr int GDN_FUSED_V8_MIN_BLOCKS = 6;
constexpr int GDN_FUSED_V4_MIN_BLOCKS = 4;
constexpr int GDN_L2_SYNC_MAX_HEADS = 256;
constexpr int PLE_FUSED_MAX_QLEN = 16;
constexpr float GDN_L2_EPS = 1.0e-6f;
constexpr float GDN_INV_SQRT_K = 0.08838834764831845f;
constexpr float GDN_INV_V = 1.0f / 128.0f;
constexpr float GDN_SOFTPLUS_MAX = 20.0f;
constexpr float GDN_F16_MAX = 65504.0f;
static_assert(GDN_V_TILE == 16 && GDN_V_PAIRS == 8, "V_SPLITS=8 covers 16 cols / 8 pairs per CTA");
static_assert(GDN_VSPLIT_THREADS == GDN_DIM, "128 threads map 1:1 to GDN_DIM");
static_assert((1 << GDN_HALF_DIM_SHIFT) == GDN_HALF_DIM, "GDN_HALF_DIM_SHIFT matches 64");
static_assert((1 << GDN_HEAD_PAIRS_SHIFT) == GDN_DIM * GDN_HALF_DIM, "GDN_HEAD_PAIRS_SHIFT matches 8192");
static_assert((1 << GDN_V_PAIRS_SHIFT) == GDN_V_PAIRS, "GDN_V_PAIRS_SHIFT matches 8");

constexpr int TOPK_THREADS = 256;
constexpr int TOPK_SORT_CAP = 512;
constexpr int TOPK_MERGE_CAP = 1024;
constexpr int TOPK_FLUSH_WATERMARK = 256;
constexpr int TOPK_MAX_K = 64;
constexpr int TOPK_RADIX_SPLITS = 16;
constexpr int TOPK_RADIX_BINS = 256;
constexpr int ARGMAX_SPLITS = 16;
static_assert(TOPK_RADIX_SPLITS * TOPK_MAX_K <= TOPK_MERGE_CAP,
              "radix merge shared buffer covers all 16 split top-k");
// Push-allreduce slot layout matching v100_push_allreduce.cu; stripes 896..1023 are reserved for P2P top-k.
constexpr int TOPK_AR_PUSH_THREADS = 128;
constexpr int TOPK_AR_MAX_CTAS = 2048;
constexpr int TOPK_AR_MAX_PACKS = TOPK_AR_MAX_CTAS * TOPK_AR_PUSH_THREADS;
constexpr size_t TOPK_AR_HEADER_BYTES = TOPK_AR_MAX_CTAS * sizeof(unsigned int);
constexpr int TOPK_AR_MAX_RANKS = 8;
constexpr unsigned int TOPK_AR_SENTINEL_WORD = 0x7f7f7f7fu;
constexpr unsigned int TOPK_AR_F32_ESCAPE = TOPK_AR_SENTINEL_WORD - 1u;
constexpr int TOPK_AR_MAX_ROWS = 128;
constexpr int TOPK_AR_BASE_STRIPE = 1024 - TOPK_AR_MAX_ROWS;
static_assert(TOPK_AR_BASE_STRIPE == 896, "P2P top-k stripes sit at 896..1023 below PLE stripes");
static_assert(TOPK_AR_MAX_RANKS * TOPK_MAX_K <= TOPK_SORT_CAP,
              "global merge shared buffer covers all rank top-k");
constexpr float MAX_SAMPLE_UNIFORM = 0.99999994f;
constexpr int POS_DTYPE_F32 = 0;
constexpr int POS_DTYPE_I64 = 1;
constexpr int POS_DTYPE_U32 = 2;
constexpr int MROPE_SINCOS_THREADS = 256;
constexpr int SPEC_CURSORS_INLINE_MAX = 16;
constexpr double MROPE_INV_TWO_PI = 0.15915494309189533577;
constexpr double MROPE_TWO_PI = 6.283185307179586476925286766559;

__constant__ float KVALUES_IQ4_NL[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
                                         1.f,    13.f,   25.f,  38.f,  53.f,  69.f,  89.f,  113.f};

__device__ __forceinline__ float e4m3_to_float(unsigned int code) {
  const int mag = code & 0x7f;
  float value;
  if (mag == E4M3_NAN) {
    value = NAN;
  } else if (mag >= E4M3_MIN_NORMAL) {
    value = __half2float(
        __ushort_as_half((unsigned short)((mag << 7) + E4M3_TO_F16_BIAS)));
  } else {
    value = (float)mag * E4M3_SUBNORMAL_STEP;
  }
  return (code & 0x80) ? -value : value;
}

template <typename T>
__device__ __forceinline__ float to_f32(T v) {
  return static_cast<float>(v);
}

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
  return __half2float(v);
}

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ float ldg_to_f32(const T *ptr) {
  return to_f32(__ldg(ptr));
}

template <>
__device__ __forceinline__ float ldg_to_f32<__half>(const __half *ptr) {
  return __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short *>(ptr))));
}

template <>
__device__ __forceinline__ float ldg_to_f32<__nv_bfloat16>(const __nv_bfloat16 *ptr) {
  return __bfloat162float(__ushort_as_bfloat16(__ldg(reinterpret_cast<const unsigned short *>(ptr))));
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ float from_f32<float>(float v) {
  return v;
}

template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
  return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  if (x >= 0.0f) {
    return 1.0f / (1.0f + expf(-x));
  }
  const float ex = expf(x);
  return ex / (1.0f + ex);
}

__device__ __forceinline__ float fast_silu(float x) {
  if (x >= 0.0f) {
    return x / (1.0f + expf(-x));
  }
  const float ex = expf(x);
  return (x * ex) / (1.0f + ex);
}

__device__ __forceinline__ float fast_softplus(float x) {
  if (x > GDN_SOFTPLUS_MAX) {
    return x;
  }
  if (x > 0.0f) {
    return x + log1pf(expf(-x));
  }
  return log1pf(expf(x));
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float block_sum_256(float v, float *smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) {
    smem[warp] = v;
  }
  __syncthreads();
  v = threadIdx.x < (PLE_GATE_THREADS >> 5) ? smem[threadIdx.x] : 0.0f;
  if (warp == 0) {
    v = warp_sum(v);
    if (lane == 0) {
      smem[0] = v;
    }
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ bool is_duplicate_u32_slot(const uint32_t *slots, int seq, uint32_t slot) {
  for (int p = 0; p < seq; ++p) {
    if (slots[p] == slot) {
      return true;
    }
  }
  return false;
}

__global__ void ple_gather_fp8_kernel(const long long *__restrict__ rows,
                                      int n_lookups,
                                      const unsigned long long *__restrict__ shard_ptrs,
                                      const long long *__restrict__ shard_starts,
                                      int n_shards, int head_dim, float scale,
                                      __half *__restrict__ out) {
  const int first = (blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5)) * LOOKUPS_PER_WARP;
  const int lane = threadIdx.x & 31;
  if (first >= n_lookups) {
    return;
  }
  const int count = (n_lookups - first < LOOKUPS_PER_WARP) ? n_lookups - first : LOOKUPS_PER_WARP;
  const unsigned char *src[LOOKUPS_PER_WARP];
  __half *dst[LOOKUPS_PER_WARP];
  int mode[LOOKUPS_PER_WARP];
#pragma unroll
  for (int k = 0; k < LOOKUPS_PER_WARP; ++k) {
    mode[k] = 0;
    if (k < count) {
      const long long r = rows[first + k];
      int lo = 0;
      int hi = n_shards - 1;
      while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (shard_starts[mid] <= r) {
          lo = mid;
        } else {
          hi = mid - 1;
        }
      }
      __half *const row = out + (size_t)(first + k) * head_dim;
      if (shard_ptrs[lo] == 0) {
        for (int b = lane; b < head_dim; b += 32) {
          row[b] = __float2half(0.0f);
        }
      } else {
        const unsigned char *bytes =
            reinterpret_cast<const unsigned char *>(shard_ptrs[lo]) +
            (size_t)(r - shard_starts[lo]) * head_dim;
        src[k] = bytes;
        dst[k] = row;
        mode[k] = (reinterpret_cast<uintptr_t>(bytes) & (BYTES_PER_WORD - 1)) == 0 ? 1 : 2;
      }
    }
  }
  const int whole = head_dim / BYTES_PER_WORD;
  for (int w = lane; w < whole; w += 32) {
    unsigned int word[LOOKUPS_PER_WARP];
#pragma unroll
    for (int k = 0; k < LOOKUPS_PER_WARP; ++k) {
      if (mode[k] == 1) {
        word[k] = reinterpret_cast<const unsigned int *>(src[k])[w];
      }
    }
#pragma unroll
    for (int k = 0; k < LOOKUPS_PER_WARP; ++k) {
      if (mode[k] == 1) {
#pragma unroll
        for (int b = 0; b < BYTES_PER_WORD; ++b) {
          dst[k][w * BYTES_PER_WORD + b] =
              __float2half_rn(e4m3_to_float((word[k] >> (8 * b)) & 0xff) * scale);
        }
      }
    }
  }
#pragma unroll
  for (int k = 0; k < LOOKUPS_PER_WARP; ++k) {
    if (mode[k] == 1) {
      for (int b = whole * BYTES_PER_WORD + lane; b < head_dim; b += 32) {
        dst[k][b] = __float2half_rn(e4m3_to_float(src[k][b]) * scale);
      }
    } else if (mode[k] == 2) {
      for (int b = lane; b < head_dim; b += 32) {
        dst[k][b] = __float2half_rn(e4m3_to_float(src[k][b]) * scale);
      }
    }
  }
}

__device__ __forceinline__ int shard_of(long long r, const long long *__restrict__ shard_starts,
                                        int n_shards) {
  int lo = 0;
  int hi = n_shards - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (shard_starts[mid] <= r) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

__device__ __forceinline__ __half2 u32_as_half2(unsigned int bits) {
  return __halves2half2(__ushort_as_half(static_cast<unsigned short>(bits & 0xffffu)),
                        __ushort_as_half(static_cast<unsigned short>(bits >> 16)));
}

// Branchless E4M3FN pair decode via FP16 exponent shift + 256.0f16 scale; preserves subnormals and NaN codes.
__device__ __forceinline__ unsigned int decode_e4m3_pair_u32(unsigned int packed_two_bytes,
                                                             __half2 h256, float scale) {
  const unsigned int mag = packed_two_bytes & 0x007f007fu;
  const unsigned int nan_bit = (mag + 0x00010001u) & 0x00800080u;
  const unsigned int bits =
      ((packed_two_bytes & 0x00800080u) << 8) | (mag << 7) | (nan_bit << 7);
  const __half2 val = __hmul2(u32_as_half2(bits), h256);
  const float2 f = __half22float2(val);
  const unsigned int lo =
      static_cast<unsigned int>(__half_as_ushort(__float2half_rn(f.x * scale)));
  const unsigned int hi =
      static_cast<unsigned int>(__half_as_ushort(__float2half_rn(f.y * scale)));
  return lo | (hi << 16);
}

__device__ __forceinline__ unsigned int load_unaligned_u32(const unsigned char *p) {
  return static_cast<unsigned int>(p[0]) | (static_cast<unsigned int>(p[1]) << 8) |
         (static_cast<unsigned int>(p[2]) << 16) | (static_cast<unsigned int>(p[3]) << 24);
}

__global__ void ple_gather_fp8_128_kernel(const long long *__restrict__ rows, int n_lookups,
                                          const unsigned long long *__restrict__ shard_ptrs,
                                          const long long *__restrict__ shard_starts, int n_shards,
                                          float scale, __half *__restrict__ out) {
  const int lane = threadIdx.x & 31;
  const int sub_row = lane >> 3;
  const int sub_lane = lane & 7;
  const int lookup =
      (blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5)) * LOOKUPS_PER_WARP + sub_row;
  if (lookup >= n_lookups) {
    return;
  }
  const long long r = rows[lookup];
  const int shard = shard_of(r, shard_starts, n_shards);
  const unsigned long long base_ptr = shard_ptrs[shard];
  uint4 *const dst_vec = reinterpret_cast<uint4 *>(
      out + static_cast<size_t>(lookup) * FP8_HEAD_DIM_128 + sub_lane * FP8_128_BYTES_PER_LANE);
  if (base_ptr == 0) {
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    dst_vec[0] = zero;
    dst_vec[1] = zero;
    return;
  }
  const unsigned char *const src =
      reinterpret_cast<const unsigned char *>(base_ptr) +
      static_cast<size_t>(r - shard_starts[shard]) * FP8_HEAD_DIM_128 +
      sub_lane * FP8_128_BYTES_PER_LANE;
  uint4 raw;
  if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
    raw = *reinterpret_cast<const uint4 *>(src);
  } else if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0) {
    const unsigned int *w = reinterpret_cast<const unsigned int *>(src);
    raw = make_uint4(w[0], w[1], w[2], w[3]);
  } else {
    raw = make_uint4(load_unaligned_u32(src), load_unaligned_u32(src + 4),
                     load_unaligned_u32(src + 8), load_unaligned_u32(src + 12));
  }
  const __half h256_s = __ushort_as_half(F16_256_BITS);
  const __half2 h256 = __halves2half2(h256_s, h256_s);
  dst_vec[0] = make_uint4(decode_e4m3_pair_u32(__byte_perm(raw.x, 0u, 0x4140u), h256, scale),
                          decode_e4m3_pair_u32(__byte_perm(raw.x, 0u, 0x4342u), h256, scale),
                          decode_e4m3_pair_u32(__byte_perm(raw.y, 0u, 0x4140u), h256, scale),
                          decode_e4m3_pair_u32(__byte_perm(raw.y, 0u, 0x4342u), h256, scale));
  dst_vec[1] = make_uint4(decode_e4m3_pair_u32(__byte_perm(raw.z, 0u, 0x4140u), h256, scale),
                          decode_e4m3_pair_u32(__byte_perm(raw.z, 0u, 0x4342u), h256, scale),
                          decode_e4m3_pair_u32(__byte_perm(raw.w, 0u, 0x4140u), h256, scale),
                          decode_e4m3_pair_u32(__byte_perm(raw.w, 0u, 0x4342u), h256, scale));
}

__global__ void ple_gather_q4_kernel(const long long *__restrict__ rows, int n_lookups,
                                     const unsigned long long *__restrict__ shard_ptrs,
                                     const long long *__restrict__ shard_starts, int n_shards,
                                     int head_dim, int codebook, float *__restrict__ out) {
  const int lookup = blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (lookup >= n_lookups) {
    return;
  }
  const long long r = rows[lookup];
  const int shard = shard_of(r, shard_starts, n_shards);
  float *const row = out + (size_t)lookup * head_dim;
  if (shard_ptrs[shard] == 0) {
    for (int i = lane; i < head_dim; i += 32) {
      row[i] = 0.0f;
    }
    return;
  }
  const int blocks = head_dim / Q4_BLOCK;
  const unsigned char *src = reinterpret_cast<const unsigned char *>(shard_ptrs[shard]) +
                             (size_t)(r - shard_starts[shard]) * blocks * Q4_BLOCK_BYTES;
  const int byte = lane & (Q4_HALF - 1);
  const int high = lane >> 4;
  unsigned int scale_lo[Q4_MAX_ROW_BLOCKS];
  unsigned int scale_hi[Q4_MAX_ROW_BLOCKS];
  unsigned int code[Q4_MAX_ROW_BLOCKS];
#pragma unroll
  for (int b = 0; b < Q4_MAX_ROW_BLOCKS; ++b) {
    if (b < blocks) {
      const unsigned char *block = src + b * Q4_BLOCK_BYTES;
      scale_lo[b] = block[0];
      scale_hi[b] = block[1];
      code[b] = block[2 + byte];
    }
  }
#pragma unroll
  for (int b = 0; b < Q4_MAX_ROW_BLOCKS; ++b) {
    if (b < blocks) {
      const float d = __half2float(__ushort_as_half((unsigned short)(scale_lo[b] | (scale_hi[b] << 8))));
      const int q = high ? (int)(code[b] >> 4) : (int)(code[b] & 0xf);
      const float value = codebook == CODEBOOK_IQ4_NL ? KVALUES_IQ4_NL[q] : (float)q - Q4_0_ZERO;
      row[b * Q4_BLOCK + high * Q4_HALF + byte] = d * value;
    }
  }
}

template <typename T>
__global__ void ple_overlay_kernel(const long long *__restrict__ rows, int n_lookups,
                                   const long long *__restrict__ overlay_rows,
                                   const float *__restrict__ values, int n_overlay,
                                   int head_dim, const T *__restrict__ gathered,
                                   T *__restrict__ out) {
  const int lookup = blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (lookup >= n_lookups) {
    return;
  }
  int index = -1;
  if (lane == 0) {
    const long long row = rows[lookup];
    int lo = 0;
    int hi = n_overlay;
    while (lo < hi) {
      const int mid = lo + (hi - lo) / 2;
      if (overlay_rows[mid] < row) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    if (lo < n_overlay && overlay_rows[lo] == row) {
      index = lo;
    }
  }
  index = __shfl_sync(0xffffffff, index, 0);
  const size_t base = (size_t)lookup * head_dim;
  for (int d = lane; d < head_dim; d += 32) {
    out[base + d] = index >= 0 ? T(values[(size_t)index * head_dim + d]) : gathered[base + d];
  }
}

struct PleTokensLayout {
  const int *tok_seq;
  const int *tok_local;
  const int *seq_start;
  const int *seq_len;
  int n_tokens;
  int n_seqs;
  int q_len;
};

struct PleHashParams {
  unsigned long long multipliers[PLE_MAX_NGRAM];
  unsigned long long vocab_sizes[PLE_MAX_HEADS];
  unsigned long long offsets[PLE_MAX_HEADS];
  int ngram_size;
  int heads_per_ngram;
  int num_heads;
  unsigned int eos;
};

__device__ __forceinline__ int ple_seq_of(const PleTokensLayout &l, int t) {
  return l.tok_seq ? l.tok_seq[t] : t / l.q_len;
}
__device__ __forceinline__ int ple_local_of(const PleTokensLayout &l, int t) {
  return l.tok_seq ? l.tok_local[t] : t % l.q_len;
}
__device__ __forceinline__ int ple_start_of(const PleTokensLayout &l, int seq) {
  return l.seq_start ? l.seq_start[seq] : seq * l.q_len;
}
__device__ __forceinline__ int ple_len_of(const PleTokensLayout &l, int seq) {
  return l.seq_len ? l.seq_len[seq] : l.q_len;
}

// Ring slot 32 holds ring_head as float; entries (ring_head - d) & 31 hold token_id + 1.0f.
__global__ void ple_hash_ring_kernel(const uint32_t *__restrict__ tokens,
                                     PleTokensLayout l,
                                     const float *__restrict__ hist_meta,
                                     const uint32_t *__restrict__ slots,
                                     PleHashParams p,
                                     long long *__restrict__ rows_out) {
  __shared__ unsigned long long sh_mult[PLE_MAX_NGRAM];
  __shared__ unsigned long long sh_vocab[PLE_MAX_HEADS];
  __shared__ unsigned long long sh_off[PLE_MAX_HEADS];
  if (threadIdx.x == 0) {
#pragma unroll
    for (int i = 0; i < PLE_MAX_NGRAM; ++i) {
      sh_mult[i] = p.multipliers[i];
    }
#pragma unroll
    for (int i = 0; i < PLE_MAX_HEADS; ++i) {
      sh_vocab[i] = p.vocab_sizes[i];
      sh_off[i] = p.offsets[i];
    }
  }
  __syncthreads();

  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= l.n_tokens) {
    return;
  }
  long long *out = rows_out + static_cast<size_t>(t) * p.num_heads;
  const int seq = ple_seq_of(l, t);
  if (seq < 0) {
    for (int h = 0; h < p.num_heads; ++h) {
      out[h] = static_cast<long long>(sh_off[h]);
    }
    return;
  }
  const int local = ple_local_of(l, t);
  const uint32_t slot = slots[seq];
  const int head = (slot != PAD_SLOT)
                       ? (static_cast<int>(hist_meta[static_cast<size_t>(slot) * PLE_META_STRIDE + PLE_RING_LEN]) &
                          PLE_RING_MASK)
                       : 0;
  unsigned long long ctx[PLE_MAX_NGRAM];
  ctx[0] = tokens[t];
  bool cut = false;
#pragma unroll
  for (int s = 1; s < PLE_MAX_NGRAM; ++s) {
    if (s < p.ngram_size) {
      const int j = local - s;
      bool none = false;
      unsigned int tok = p.eos;
      if (j >= 0) {
        tok = tokens[t - s];
      } else if (slot == PAD_SLOT) {
        none = true;
      } else {
        const int idx = (head + PLE_RING_LEN + j) & PLE_RING_MASK;
        const float stored = hist_meta[static_cast<size_t>(slot) * PLE_META_STRIDE + idx];
        if (stored <= 0.0f) {
          none = true;
        } else {
          tok = static_cast<unsigned int>(stored) - 1u;
        }
      }
      cut = cut || none || tok == p.eos;
      ctx[s] = cut ? p.eos : tok;
    } else {
      ctx[s] = p.eos;
    }
  }
  for (int n = 2; n <= p.ngram_size; ++n) {
    unsigned long long mixed = ctx[0] * sh_mult[0];
#pragma unroll
    for (int j = 1; j < PLE_MAX_NGRAM; ++j) {
      if (j < n) {
        mixed ^= ctx[j] * sh_mult[j];
      }
    }
    const int base = (n - 2) * p.heads_per_ngram;
    for (int g = 0; g < p.heads_per_ngram; ++g) {
      const int h = base + g;
      out[h] = static_cast<long long>(mixed % sh_vocab[h] + sh_off[h]);
    }
  }
}

// Writes up to the trailing PLE_RING_LEN tokens into hist_ring without advancing ring_head yet.
__global__ void ple_hist_ring_stage_kernel(const uint32_t *__restrict__ tokens,
                                           PleTokensLayout l,
                                           float *__restrict__ hist_meta,
                                           const uint32_t *__restrict__ slots,
                                           int is_verify) {
  const int seq = blockIdx.x * blockDim.x + threadIdx.x;
  if (seq >= l.n_seqs) {
    return;
  }
  const uint32_t slot = slots[seq];
  if (slot == PAD_SLOT || is_duplicate_u32_slot(slots, seq, slot)) {
    return;
  }
  const int start = ple_start_of(l, seq);
  const int len = ple_len_of(l, seq);
  if (len <= 0) {
    return;
  }
  float *meta = hist_meta + static_cast<size_t>(slot) * PLE_META_STRIDE;
  const int head = static_cast<int>(meta[PLE_RING_LEN]) & PLE_RING_MASK;
  if (is_verify != 0) {
    const int cap = len < PLE_RING_LEN ? len : PLE_RING_LEN;
    for (int q = 0; q < cap; ++q) {
      meta[(head + q) & PLE_RING_MASK] = static_cast<float>(tokens[start + q]) + 1.0f;
    }
  } else {
    const int next_head = (head + len) & PLE_RING_MASK;
    const int write_n = len < PLE_RING_LEN ? len : PLE_RING_LEN;
    for (int d = 1; d <= write_n; ++d) {
      meta[(next_head + PLE_RING_LEN - d) & PLE_RING_MASK] =
          static_cast<float>(tokens[start + len - d]) + 1.0f;
    }
  }
}

template <typename T>
__global__ void __launch_bounds__(PLE_GATE_THREADS)
    ple_gate_stats_kernel(const T *__restrict__ key_local,
                          const T *__restrict__ hidden_states,
                          const T *__restrict__ value_local,
                          const float *__restrict__ w_key_local,
                          const float *__restrict__ w_query_local,
                          float *__restrict__ stats_out,
                          int hc,
                          int hidden_total,
                          int hidden_local,
                          int col_offset) {
  __shared__ float smem[32];
  const size_t t = blockIdx.x;
  const int stats_stride = (3 * hc + 4) & ~3;
  float *out = stats_out + t * stats_stride;
  const T *kr = key_local + t * static_cast<size_t>(hc) * hidden_local;
  const T *hr = hidden_states + t * static_cast<size_t>(hc) * hidden_total;
  const T *vr = value_local + t * static_cast<size_t>(hidden_local);

  float vv = 0.0f;
  for (int i = threadIdx.x; i < hidden_local; i += PLE_GATE_THREADS) {
    const float v = to_f32(vr[i]);
    vv = fmaf(v, v, vv);
  }
  vv = block_sum_256(vv, smem);
  if (threadIdx.x == 0) {
    out[3 * hc] = vv;
    for (int pad = 3 * hc + 1; pad < stats_stride; ++pad) {
      out[pad] = 0.0f;
    }
  }

  for (int c = 0; c < hc; ++c) {
    float kk = 0.0f;
    float qq = 0.0f;
    float kq = 0.0f;
    const T *kc = kr + static_cast<size_t>(c) * hidden_local;
    const T *hc_ptr = hr + static_cast<size_t>(c) * hidden_total + col_offset;
    const float *wk = w_key_local + static_cast<size_t>(c) * hidden_local;
    const float *wq = w_query_local + static_cast<size_t>(c) * hidden_local;
    for (int i = threadIdx.x; i < hidden_local; i += PLE_GATE_THREADS) {
      const float k = to_f32(kc[i]);
      const float q = to_f32(hc_ptr[i]);
      kk = fmaf(k, k, kk);
      qq = fmaf(q, q, qq);
      kq = fmaf(k * wk[i], q * wq[i], kq);
    }
    kk = block_sum_256(kk, smem);
    qq = block_sum_256(qq, smem);
    kq = block_sum_256(kq, smem);
    if (threadIdx.x == 0) {
      out[3 * c] = kk;
      out[3 * c + 1] = qq;
      out[3 * c + 2] = kq;
    }
  }
}

__device__ __forceinline__ void ple_eval_stream_gate(const float *stats_row, int c, int hc,
                                                     int hidden_total, float eps, float &sig_out,
                                                     float &inv_g_out) {
  const float inv_hidden = 1.0f / static_cast<float>(hidden_total);
  const float mean_vv = stats_row[3 * hc] * inv_hidden;
  const float inv_k = rsqrtf(stats_row[3 * c] * inv_hidden + eps);
  const float inv_q = rsqrtf(stats_row[3 * c + 1] * inv_hidden + eps);
  const float g = stats_row[3 * c + 2] * inv_k * inv_q * sqrtf(inv_hidden);
  const float mag = sqrtf(fmaxf(fabsf(g), PLE_GATE_MAG_FLOOR));
  const float sig = fast_sigmoid(g > 0.0f ? mag : (g < 0.0f ? -mag : 0.0f));
  sig_out = sig;
  inv_g_out = rsqrtf(sig * sig * mean_vv + eps);
}

// Fuses PLE 3-norm gate, dilated causal conv1d, and 32-slot ring write for decode and verify steps.
template <typename T>
__global__ void __launch_bounds__(PLE_FUSED_CH_TILE)
    ple_fused_gate_conv_ring_kernel(const float *__restrict__ stats,
                                    const T *__restrict__ value_local,
                                    const T *__restrict__ residual,
                                    const float *__restrict__ w_conv_local,
                                    const T *__restrict__ conv_weight_local,
                                    T *__restrict__ conv_ring,
                                    const float *__restrict__ hist_meta,
                                    const uint32_t *__restrict__ slots,
                                    T *__restrict__ out_buf,
                                    int n_seqs,
                                    int q_len,
                                    int hc,
                                    int hidden_total,
                                    int hidden_local,
                                    int kernel_size,
                                    int dilation,
                                    float eps,
                                    int add_residual_inline) {
  __shared__ float sh_staged[PLE_FUSED_MAX_QLEN][PLE_FUSED_CH_TILE];
  const int seq = blockIdx.x;
  const int ch = blockIdx.y * PLE_FUSED_CH_TILE + threadIdx.x;
  const int local_channels = hc * hidden_local;
  if (seq >= n_seqs || ch >= local_channels) {
    return;
  }
  const int c = ch / hidden_local;
  const int d = ch - c * hidden_local;
  const uint32_t slot = slots[seq];
  const bool valid_slot = (slot != PAD_SLOT);
  const bool write_ring = valid_slot && !is_duplicate_u32_slot(slots, seq, slot);
  const int head =
      valid_slot
          ? (static_cast<int>(hist_meta[static_cast<size_t>(slot) * PLE_META_STRIDE + PLE_RING_LEN]) &
             PLE_RING_MASK)
          : 0;

  const float wc = w_conv_local[ch];
  const T *cw = conv_weight_local + static_cast<size_t>(ch) * kernel_size;
  T *ring_ch = valid_slot
                   ? (conv_ring + (static_cast<size_t>(slot) * local_channels + ch) * PLE_RING_LEN)
                   : nullptr;
  const int stats_stride = (3 * hc + 4) & ~3;

  for (int q = 0; q < q_len; ++q) {
    const size_t t = static_cast<size_t>(seq) * q_len + q;
    float sig = 0.0f;
    float inv_g = 0.0f;
    ple_eval_stream_gate(stats + t * stats_stride, c, hc, hidden_total, eps, sig, inv_g);
    const float v_raw = to_f32(value_local[t * hidden_local + d]);
    const float gv_raw = sig * v_raw;
    const T gated_t = from_f32<T>(gv_raw);
    const T normed_t = from_f32<T>(gv_raw * inv_g * wc);
    const float nr_f = to_f32(normed_t);
    sh_staged[q][threadIdx.x] = nr_f;
    if (write_ring) {
      ring_ch[(head + q) & PLE_RING_MASK] = normed_t;
    }

    float acc = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
      const int rel = q - (kernel_size - 1 - k) * dilation;
      float x_tap = 0.0f;
      if (rel >= 0) {
        x_tap = sh_staged[rel][threadIdx.x];
      } else if (valid_slot) {
        x_tap = to_f32(ring_ch[(head + PLE_RING_LEN + rel) & PLE_RING_MASK]);
      }
      acc = fmaf(to_f32(cw[k]), x_tap, acc);
    }
    const float delta = to_f32(gated_t) + fast_silu(acc);
    if (add_residual_inline != 0) {
      const size_t idx = t * local_channels + ch;
      out_buf[idx] = from_f32<T>( valid_slot ? (to_f32(residual[idx]) + delta) : to_f32(residual[idx]) );
    } else {
      out_buf[t * local_channels + ch] = from_f32<T>(valid_slot ? delta : 0.0f);
    }
  }
}

template <typename T>
__global__ void ple_gate_local_kernel(const float *__restrict__ stats,
                                      const T *__restrict__ value_local,
                                      const float *__restrict__ w_conv_local,
                                      T *__restrict__ gated_local,
                                      T *__restrict__ normed_local,
                                      int hc,
                                      int hidden_total,
                                      int hidden_local,
                                      float eps) {
  const size_t t = blockIdx.x;
  const int local_channels = hc * hidden_local;
  const int stats_stride = (3 * hc + 4) & ~3;
  const float *srow = stats + t * stats_stride;
  const T *vr = value_local + t * hidden_local;
  for (int ch = threadIdx.x; ch < local_channels; ch += blockDim.x) {
    const int c = ch / hidden_local;
    const int d = ch - c * hidden_local;
    float sig = 0.0f;
    float inv_g = 0.0f;
    ple_eval_stream_gate(srow, c, hc, hidden_total, eps, sig, inv_g);
    const float gv = sig * to_f32(vr[d]);
    gated_local[t * local_channels + ch] = from_f32<T>(gv);
    normed_local[t * local_channels + ch] = from_f32<T>(gv * inv_g * w_conv_local[ch]);
  }
}

template <typename T>
__global__ void ple_conv_prefill_ring_kernel(const T *__restrict__ normed_local,
                                             const T *__restrict__ gated_local,
                                             const T *__restrict__ residual,
                                             const T *__restrict__ conv_weight_local,
                                             const T *__restrict__ conv_ring,
                                             const float *__restrict__ hist_meta,
                                             const uint32_t *__restrict__ slots,
                                             T *__restrict__ out_buf,
                                             PleTokensLayout l,
                                             int local_channels,
                                             int kernel_size,
                                             int dilation,
                                             int state_len,
                                             int add_residual_inline) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(l.n_tokens) * local_channels) {
    return;
  }
  const int t = static_cast<int>(idx / local_channels);
  const int ch = static_cast<int>(idx - static_cast<size_t>(t) * local_channels);
  const int seq = ple_seq_of(l, t);
  if (seq < 0) {
    out_buf[idx] = add_residual_inline != 0 ? residual[idx] : from_f32<T>(0.0f);
    return;
  }
  const int local = ple_local_of(l, t);
  const uint32_t slot = slots[seq];
  const int head =
      (slot != PAD_SLOT)
          ? (static_cast<int>(hist_meta[static_cast<size_t>(slot) * PLE_META_STRIDE + PLE_RING_LEN]) &
             PLE_RING_MASK)
          : 0;
  float acc = 0.0f;
  for (int k = 0; k < kernel_size; ++k) {
    const int rel = local - (kernel_size - 1 - k) * dilation;
    float x_tap = 0.0f;
    if (rel >= 0) {
      x_tap = to_f32(normed_local[static_cast<size_t>(t - (local - rel)) * local_channels + ch]);
    } else if (slot != PAD_SLOT && state_len + rel >= 0) {
      const int r_idx = (head + PLE_RING_LEN + rel) & PLE_RING_MASK;
      x_tap = to_f32(conv_ring[(static_cast<size_t>(slot) * local_channels + ch) * PLE_RING_LEN + r_idx]);
    }
    acc = fmaf(to_f32(conv_weight_local[static_cast<size_t>(ch) * kernel_size + k]), x_tap, acc);
  }
  const float delta = to_f32(gated_local[idx]) + fast_silu(acc);
  out_buf[idx] = from_f32<T>(add_residual_inline != 0 ? (to_f32(residual[idx]) + delta) : delta);
}

template <typename T>
__global__ void ple_conv_ring_prefill_update_kernel(const T *__restrict__ normed_local,
                                                    T *__restrict__ conv_ring,
                                                    const float *__restrict__ hist_meta,
                                                    const uint32_t *__restrict__ slots,
                                                    PleTokensLayout l,
                                                    int local_channels) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(l.n_seqs) * local_channels) {
    return;
  }
  const int seq = static_cast<int>(idx / local_channels);
  const int ch = static_cast<int>(idx - static_cast<size_t>(seq) * local_channels);
  const uint32_t slot = slots[seq];
  if (slot == PAD_SLOT || is_duplicate_u32_slot(slots, seq, slot)) {
    return;
  }
  const int start = ple_start_of(l, seq);
  const int len = ple_len_of(l, seq);
  if (len <= 0) {
    return;
  }
  const int head =
      static_cast<int>(hist_meta[static_cast<size_t>(slot) * PLE_META_STRIDE + PLE_RING_LEN]) &
      PLE_RING_MASK;
  const int next_head = (head + len) & PLE_RING_MASK;
  const int write_n = len < PLE_RING_LEN ? len : PLE_RING_LEN;
  T *ring_ch = conv_ring + (static_cast<size_t>(slot) * local_channels + ch) * PLE_RING_LEN;
  for (int d = 1; d <= write_n; ++d) {
    ring_ch[(next_head + PLE_RING_LEN - d) & PLE_RING_MASK] =
        normed_local[static_cast<size_t>(start + len - d) * local_channels + ch];
  }
}

__global__ void ple_ring_advance_from_layout_kernel(float *__restrict__ hist_meta,
                                                    const uint32_t *__restrict__ slots,
                                                    PleTokensLayout l) {
  const int seq = blockIdx.x * blockDim.x + threadIdx.x;
  if (seq >= l.n_seqs) {
    return;
  }
  const uint32_t slot = slots[seq];
  if (slot == PAD_SLOT || is_duplicate_u32_slot(slots, seq, slot)) {
    return;
  }
  const int len = ple_len_of(l, seq);
  if (len <= 0) {
    return;
  }
  float *head_ptr = hist_meta + static_cast<size_t>(slot) * PLE_META_STRIDE + PLE_RING_LEN;
  const int head = static_cast<int>(*head_ptr) & PLE_RING_MASK;
  *head_ptr = static_cast<float>((head + len) & PLE_RING_MASK);
}

template <typename T>
__global__ void ple_scatter_add_residual_kernel(const T *__restrict__ residual,
                                                const T *__restrict__ gathered_deltas,
                                                T *__restrict__ out,
                                                int n_tokens,
                                                int world_size,
                                                int hc,
                                                int hidden_local) {
  const int hidden_total = world_size * hidden_local;
  const size_t total = static_cast<size_t>(n_tokens) * hc * hidden_total;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const size_t tc = idx / hidden_total;
  const int col = static_cast<int>(idx - tc * hidden_total);
  const int t = static_cast<int>(tc / hc);
  const int c = static_cast<int>(tc - static_cast<size_t>(t) * hc);
  const int rank = col / hidden_local;
  const int d = col - rank * hidden_local;
  const size_t g_idx =
      ((static_cast<size_t>(rank) * n_tokens + t) * hc + c) * hidden_local + d;
  out[idx] = from_f32<T>(to_f32(residual[idx]) + to_f32(gathered_deltas[g_idx]));
}

// Lossless 6-slot GDN fast ring kernels: verify writes (r0 + 1 + t) % ring_lanes without advancing r0.
template <typename T>
__global__ void gdn_fast_ring_conv_kernel(const T *__restrict__ x,
                                          const T *__restrict__ weight,
                                          T *__restrict__ conv_ring,
                                          const uint32_t *__restrict__ ring_cursor,
                                          const int32_t *__restrict__ slot_indices,
                                          T *__restrict__ convolved_out,
                                          int batch_size,
                                          int rows,
                                          int conv_dim,
                                          int conv_width,
                                          int ring_lanes,
                                          int64_t x_stride_b,
                                          int64_t x_stride_s) {
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (ch >= conv_dim || b >= batch_size) {
    return;
  }
  const int32_t slot = slot_indices[b];
  if (slot < 0) {
    for (int t = 0; t < rows; ++t) {
      convolved_out[(static_cast<size_t>(b) * rows + t) * conv_dim + ch] = from_f32<T>(0.0f);
    }
    return;
  }
  bool dup = false;
  for (int p = 0; p < b; ++p) {
    if (slot_indices[p] == slot) {
      dup = true;
      break;
    }
  }
  const int r0 = static_cast<int>(ring_cursor[slot] % static_cast<uint32_t>(ring_lanes));
  const size_t slot_stride = static_cast<size_t>(ring_lanes) * conv_dim * conv_width;
  const size_t lane_stride = static_cast<size_t>(conv_dim) * conv_width;
  T *slot_base = conv_ring + static_cast<size_t>(slot) * slot_stride;
  const T *src_ch = slot_base + static_cast<size_t>(r0) * lane_stride + static_cast<size_t>(ch) * conv_width;
  const T *w_ch = weight + static_cast<size_t>(ch) * conv_width;

  float w[GDN_MAX_CONV_WIDTH] = {0.0f, 0.0f, 0.0f, 0.0f};
  float taps[GDN_MAX_CONV_WIDTH] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int i = 0; i < GDN_MAX_CONV_WIDTH; ++i) {
    if (i < conv_width) {
      w[i] = to_f32(w_ch[i]);
      taps[i] = to_f32(src_ch[i]);
    }
  }
  for (int t = 0; t < rows; ++t) {
    const float x_f = to_f32(
        x[static_cast<size_t>(b) * x_stride_b + static_cast<size_t>(t) * x_stride_s + ch]);
#pragma unroll
    for (int i = 0; i < GDN_MAX_CONV_WIDTH; ++i) {
      if (i + 1 < conv_width) {
        taps[i] = taps[i + 1];
      } else if (i + 1 == conv_width) {
        taps[i] = x_f;
      }
    }

    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < GDN_MAX_CONV_WIDTH; ++i) {
      if (i < conv_width) {
        acc = fmaf(taps[i], w[i], acc);
      }
    }
    convolved_out[(static_cast<size_t>(b) * rows + t) * conv_dim + ch] = from_f32<T>(fast_silu(acc));
    if (!dup) {
      const int dst_lane = ring_lanes > 1 ? ((r0 + 1 + t) % ring_lanes) : 0;
      T *dst_ch =
          slot_base + static_cast<size_t>(dst_lane) * lane_stride + static_cast<size_t>(ch) * conv_width;
#pragma unroll
      for (int i = 0; i < GDN_MAX_CONV_WIDTH; ++i) {
        if (i < conv_width) {
          dst_ch[i] = from_f32<T>(taps[i]);
        }
      }
    }
  }
}

__device__ __forceinline__ float clamp_f16(float x) {
  return fminf(fmaxf(x, -GDN_F16_MAX), GDN_F16_MAX);
}

__device__ __forceinline__ void store_ring_streaming_u32(uint32_t *ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
  __stcs(ptr, val);
#else
  *ptr = val;
#endif
}

__device__ __forceinline__ void store_ring_streaming_f2(float2 *ptr, float2 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
  __stcs(ptr, val);
#else
  *ptr = val;
#endif
}

// 8 V-tiles of 16 cols (64 CTAs on 80 SMs) with 128B-coalesced tiled ring I/O and zero cross-CTA stalls.
template <typename T, bool FP16_RING>
__global__ void __launch_bounds__(GDN_VSPLIT_THREADS, GDN_VSPLIT_MIN_BLOCKS)
    gdn_fast_ring_recurrence_vsplit_kernel(const T *__restrict__ convolved_qkv,
                                           const T *__restrict__ b_gate,
                                           const T *__restrict__ a_gate,
                                           const float *__restrict__ a_log,
                                           const float *__restrict__ dt_bias,
                                           float *__restrict__ rec_ring,
                                           const uint32_t *__restrict__ ring_cursor,
                                           const int32_t *__restrict__ slot_indices,
                                           float *__restrict__ o_tmp,
                                           int batch_size,
                                           int rows,
                                           int num_k_heads,
                                           int num_v_heads,
                                           int ring_lanes,
                                           int tiled_v_heads,
                                           int64_t b_stride_b,
                                           int64_t b_stride_s,
                                           int64_t a_stride_b,
                                           int64_t a_stride_s) {
  const int hv = blockIdx.x;
  const int b = blockIdx.y;
  const int v_blk = blockIdx.z;
  const int tid = threadIdx.x;
  if (hv >= num_v_heads || b >= batch_size || v_blk >= GDN_V_SPLITS) {
    return;
  }
  const int32_t slot = slot_indices[b];
  if (slot < 0) {
    return;
  }
  bool dup = false;
  for (int p = 0; p < b; ++p) {
    if (slot_indices[p] == slot) {
      dup = true;
      break;
    }
  }

  __shared__ float sh_q[GDN_MAX_ROWS][GDN_DIM];
  __shared__ float sh_k[GDN_MAX_ROWS][GDN_DIM];
  __shared__ float sh_decay[GDN_MAX_ROWS];
  __shared__ float sh_beta[GDN_MAX_ROWS];
  __shared__ float sh_qk_norm[2][GDN_MAX_ROWS * 4];
  __shared__ float sh_part_m[4][GDN_V_TILE];
  __shared__ float sh_part_o[4][GDN_V_TILE];

  const int key_dim = num_k_heads * GDN_DIM;
  const int value_dim = num_v_heads * GDN_DIM;
  const int conv_dim = 2 * key_dim + value_dim;
  const int v_per_k = num_v_heads / num_k_heads;
  const int hk = tiled_v_heads != 0 ? (hv % num_k_heads) : (hv / v_per_k);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  if (tid < rows) {
    const float a_val =
        to_f32(a_gate[static_cast<size_t>(b) * a_stride_b + static_cast<size_t>(tid) * a_stride_s + hv]) +
        dt_bias[hv];
    const float b_val =
        to_f32(b_gate[static_cast<size_t>(b) * b_stride_b + static_cast<size_t>(tid) * b_stride_s + hv]);
    sh_decay[tid] = expf(-expf(a_log[hv]) * fast_softplus(a_val));
    sh_beta[tid] = fast_sigmoid(b_val);
  }

  for (int t = 0; t < rows; ++t) {
    const T *row_ptr = convolved_qkv + (static_cast<size_t>(b) * rows + t) * conv_dim;
    const float qr = to_f32(row_ptr[hk * GDN_DIM + tid]);
    const float kr = to_f32(row_ptr[key_dim + hk * GDN_DIM + tid]);
    const float qs = warp_sum(qr * qr);
    const float ks = warp_sum(kr * kr);
    if (lane == 0) {
      sh_qk_norm[0][t * 4 + warp] = qs;
      sh_qk_norm[1][t * 4 + warp] = ks;
    }
    sh_q[t][tid] = qr;
    sh_k[t][tid] = kr;
  }
  __syncthreads();

  for (int t = 0; t < rows; ++t) {
    const float q_sum =
        sh_qk_norm[0][t * 4 + 0] + sh_qk_norm[0][t * 4 + 1] + sh_qk_norm[0][t * 4 + 2] + sh_qk_norm[0][t * 4 + 3];
    const float k_sum =
        sh_qk_norm[1][t * 4 + 0] + sh_qk_norm[1][t * 4 + 1] + sh_qk_norm[1][t * 4 + 2] + sh_qk_norm[1][t * 4 + 3];
    sh_q[t][tid] *= rsqrtf(q_sum + GDN_L2_EPS) * GDN_INV_SQRT_K;
    sh_k[t][tid] *= rsqrtf(k_sum + GDN_L2_EPS);
  }
  __syncthreads();

  // Tile layout [hv][v_blk][k][vp] maps warp lanes to 4 adjacent k rows x 16 cols (1 full 128B line in FP16).
  const int sub_kh = lane >> 3;
  const int vp = lane & (GDN_V_PAIRS - 1);
  const int k_off = warp * 4 + sub_kh;
  const int v0 = v_blk * GDN_V_TILE + 2 * vp;
  const int r0 = static_cast<int>(ring_cursor[slot] % static_cast<uint32_t>(ring_lanes));
  const size_t head_elems = static_cast<size_t>(GDN_DIM) * GDN_DIM;
  const size_t lane_elems = static_cast<size_t>(num_v_heads) * head_elems;
  const size_t slot_base_f32 = static_cast<size_t>(slot) * ring_lanes * lane_elems;
  const size_t tile_pair_off =
      (static_cast<size_t>(hv) * GDN_V_SPLITS + v_blk) * GDN_TILE_PAIRS + tid;
  const float *r0_lane = rec_ring + slot_base_f32 + static_cast<size_t>(r0) * lane_elems;

  float s_reg0[GDN_K_PER_THREAD];
  float s_reg1[GDN_K_PER_THREAD];
  if constexpr (FP16_RING) {
    const uint32_t *src_h2 = reinterpret_cast<const uint32_t *>(r0_lane) + tile_pair_off;
#pragma unroll
    for (int c = 0; c < GDN_K_PER_THREAD; ++c) {
      const uint32_t raw = __ldg(src_h2 + static_cast<size_t>(c) * GDN_VSPLIT_THREADS);
      const float2 fv = __half22float2(*reinterpret_cast<const __half2 *>(&raw));
      s_reg0[c] = fv.x;
      s_reg1[c] = fv.y;
    }
  } else {
    const float2 *src_f2 = reinterpret_cast<const float2 *>(r0_lane) + tile_pair_off;
#pragma unroll
    for (int c = 0; c < GDN_K_PER_THREAD; ++c) {
      const float2 fv = __ldg(src_f2 + static_cast<size_t>(c) * GDN_VSPLIT_THREADS);
      s_reg0[c] = fv.x;
      s_reg1[c] = fv.y;
    }
  }

  const T *v_in_ptr =
      convolved_qkv + static_cast<size_t>(b) * rows * conv_dim + 2 * key_dim + hv * GDN_DIM + v0;
  int dst_lane = ring_lanes > 1 ? ((r0 + 1) % ring_lanes) : 0;

  for (int t = 0; t < rows; ++t) {
    const float decay = sh_decay[t];
    float m0 = 0.0f;
    float m1 = 0.0f;
#pragma unroll
    for (int c = 0; c < GDN_K_PER_THREAD; ++c) {
      const float sd0 = s_reg0[c] * decay;
      const float sd1 = s_reg1[c] * decay;
      s_reg0[c] = sd0;
      s_reg1[c] = sd1;
      const float kc = sh_k[t][c * GDN_K_SPLITS + k_off];
      m0 = fmaf(sd0, kc, m0);
      m1 = fmaf(sd1, kc, m1);
    }
    m0 += __shfl_xor_sync(0xffffffffu, m0, 8);
    m0 += __shfl_xor_sync(0xffffffffu, m0, 16);
    m1 += __shfl_xor_sync(0xffffffffu, m1, 8);
    m1 += __shfl_xor_sync(0xffffffffu, m1, 16);
    if (sub_kh == 0) {
      sh_part_m[warp][2 * vp] = m0;
      sh_part_m[warp][2 * vp + 1] = m1;
    }
    __syncthreads();

    const float m_v0 =
        sh_part_m[0][2 * vp] + sh_part_m[1][2 * vp] + sh_part_m[2][2 * vp] + sh_part_m[3][2 * vp];
    const float m_v1 = sh_part_m[0][2 * vp + 1] + sh_part_m[1][2 * vp + 1] +
                       sh_part_m[2][2 * vp + 1] + sh_part_m[3][2 * vp + 1];
    const float v_raw0 = to_f32(v_in_ptr[0]);
    const float v_raw1 = to_f32(v_in_ptr[1]);
    v_in_ptr += conv_dim;
    const float beta = sh_beta[t];
    const float u0 = beta * (v_raw0 - m_v0);
    const float u1 = beta * (v_raw1 - m_v1);

    float *dst_lane_ptr = rec_ring + slot_base_f32 + static_cast<size_t>(dst_lane) * lane_elems;
    if (ring_lanes > 1) {
      dst_lane = (dst_lane + 1 < ring_lanes) ? (dst_lane + 1) : 0;
    }

    float o0 = 0.0f;
    float o1 = 0.0f;
    if constexpr (FP16_RING) {
      uint32_t *dst_h2 = reinterpret_cast<uint32_t *>(dst_lane_ptr) + tile_pair_off;
#pragma unroll
      for (int c = 0; c < GDN_K_PER_THREAD; ++c) {
        const int k_idx = c * GDN_K_SPLITS + k_off;
        const float kc = sh_k[t][k_idx];
        const float qc = sh_q[t][k_idx];
        const float s0 = fmaf(kc, u0, s_reg0[c]);
        const float s1 = fmaf(kc, u1, s_reg1[c]);
        s_reg0[c] = s0;
        s_reg1[c] = s1;
        o0 = fmaf(s0, qc, o0);
        o1 = fmaf(s1, qc, o1);
        if (!dup) {
          const __half2 h2 = __floats2half2_rn(clamp_f16(s0), clamp_f16(s1));
          store_ring_streaming_u32(dst_h2 + static_cast<size_t>(c) * GDN_VSPLIT_THREADS,
                                   *reinterpret_cast<const uint32_t *>(&h2));
        }
      }
    } else {
      float2 *dst_f2 = reinterpret_cast<float2 *>(dst_lane_ptr) + tile_pair_off;
#pragma unroll
      for (int c = 0; c < GDN_K_PER_THREAD; ++c) {
        const int k_idx = c * GDN_K_SPLITS + k_off;
        const float kc = sh_k[t][k_idx];
        const float qc = sh_q[t][k_idx];
        const float s0 = fmaf(kc, u0, s_reg0[c]);
        const float s1 = fmaf(kc, u1, s_reg1[c]);
        s_reg0[c] = s0;
        s_reg1[c] = s1;
        o0 = fmaf(s0, qc, o0);
        o1 = fmaf(s1, qc, o1);
        if (!dup) {
          store_ring_streaming_f2(dst_f2 + static_cast<size_t>(c) * GDN_VSPLIT_THREADS,
                                  make_float2(s0, s1));
        }
      }
    }
    o0 += __shfl_xor_sync(0xffffffffu, o0, 8);
    o0 += __shfl_xor_sync(0xffffffffu, o0, 16);
    o1 += __shfl_xor_sync(0xffffffffu, o1, 8);
    o1 += __shfl_xor_sync(0xffffffffu, o1, 16);
    if (sub_kh == 0) {
      sh_part_o[warp][2 * vp] = o0;
      sh_part_o[warp][2 * vp + 1] = o1;
    }
    __syncthreads();

    if (tid < GDN_V_TILE) {
      o_tmp[(static_cast<size_t>(b) * rows + t) * value_dim + hv * GDN_DIM +
            v_blk * GDN_V_TILE + tid] =
          sh_part_o[0][tid] + sh_part_o[1][tid] + sh_part_o[2][tid] + sh_part_o[3][tid];
    }
  }
}

template <typename T>
__global__ void gdn_fast_ring_norm_gate_kernel(const float *__restrict__ o_tmp,
                                               const T *__restrict__ z_gate,
                                               const T *__restrict__ norm_weight,
                                               const int32_t *__restrict__ slot_indices,
                                               T *__restrict__ out,
                                               int batch_size,
                                               int rows,
                                               int num_v_heads,
                                               int sigmoid_gate,
                                               float rms_eps,
                                               int64_t z_stride_b,
                                               int64_t z_stride_s) {
  const int hv = blockIdx.x;
  const int bt = blockIdx.y;
  const int tid = threadIdx.x;
  const int b = bt / rows;
  const int t = bt - b * rows;
  if (hv >= num_v_heads || b >= batch_size || tid >= GDN_DIM) {
    return;
  }
  const int value_dim = num_v_heads * GDN_DIM;
  const size_t out_idx = static_cast<size_t>(bt) * value_dim + hv * GDN_DIM + tid;
  if (slot_indices[b] < 0) {
    out[out_idx] = from_f32<T>(0.0f);
    return;
  }
  __shared__ float sh_rms[4];
  const float o_v = o_tmp[out_idx];
  const float sq = warp_sum(o_v * o_v);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) {
    sh_rms[warp] = sq;
  }
  __syncthreads();
  const float rms_sum = sh_rms[0] + sh_rms[1] + sh_rms[2] + sh_rms[3];
  const float inv_rms = rsqrtf(rms_sum * GDN_INV_V + rms_eps);
  const float nw_v = ldg_to_f32(norm_weight + tid);
  const float z_val = ldg_to_f32(
      z_gate + static_cast<size_t>(b) * z_stride_b + static_cast<size_t>(t) * z_stride_s +
      hv * GDN_DIM + tid);
  const float g_act = sigmoid_gate != 0 ? fast_sigmoid(z_val) : fast_silu(z_val);
  out[out_idx] = from_f32<T>(o_v * inv_rms * nw_v * g_act);
}

__device__ __forceinline__ uint32_t ld_volatile_u32(const uint32_t *ptr) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ float ld_volatile_f32(const float *ptr) {
  float v;
  asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void st_volatile_u32(uint32_t *ptr, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_volatile_f32(float *ptr, float v) {
  asm volatile("st.volatile.global.f32 [%0], %1;" ::"l"(ptr), "f"(v) : "memory");
}

template <typename T>
__device__ __forceinline__ void gdn_conv_load_init(const T *__restrict__ src_ch,
                                                   const T *__restrict__ w_ch,
                                                   int conv_width,
                                                   float (&w)[GDN_MAX_CONV_WIDTH],
                                                   float (&taps)[GDN_MAX_CONV_WIDTH]) {
#pragma unroll
  for (int i = 0; i < GDN_MAX_CONV_WIDTH; ++i) {
    if (i < conv_width) {
      w[i] = ldg_to_f32(w_ch + i);
      taps[i] = to_f32(src_ch[i]);
    } else {
      w[i] = 0.0f;
      taps[i] = 0.0f;
    }
  }
}

template <typename T>
__device__ __forceinline__ float gdn_conv_advance(float x_f,
                                                  int conv_width,
                                                  const float (&w)[GDN_MAX_CONV_WIDTH],
                                                  float (&taps)[GDN_MAX_CONV_WIDTH],
                                                  T *__restrict__ dst_ch) {
#pragma unroll
  for (int i = 0; i < GDN_MAX_CONV_WIDTH; ++i) {
    if (i + 1 < conv_width) {
      taps[i] = taps[i + 1];
    } else if (i + 1 == conv_width) {
      taps[i] = x_f;
    }
  }
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < GDN_MAX_CONV_WIDTH; ++i) {
    if (i < conv_width) {
      acc = fmaf(taps[i], w[i], acc);
    }
  }
  if (dst_ch != nullptr) {
    if constexpr (sizeof(T) == 2) {
      if (conv_width == 4 && (reinterpret_cast<uintptr_t>(dst_ch) & 7u) == 0u) {
        T tmp[4] = {from_f32<T>(taps[0]), from_f32<T>(taps[1]),
                    from_f32<T>(taps[2]), from_f32<T>(taps[3])};
        *reinterpret_cast<uint2 *>(dst_ch) = *reinterpret_cast<const uint2 *>(tmp);
      } else {
#pragma unroll
        for (int i = 0; i < GDN_MAX_CONV_WIDTH; ++i) {
          if (i < conv_width) {
            dst_ch[i] = from_f32<T>(taps[i]);
          }
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < GDN_MAX_CONV_WIDTH; ++i) {
        if (i < conv_width) {
          dst_ch[i] = from_f32<T>(taps[i]);
        }
      }
    }
  }
  return fast_silu(acc);
}

// Single-launch co-resident GDN mega-kernel: inline conv1d+SiLU, optional zero-snap recurrence, and L2 norm+gate.
// Grid dim3(V_SPLITS, num_v_heads, batch_size) keeps sibling V-tiles consecutive so the per-head L2 barrier never deadlocks.
template <typename T, bool FP16_RING, int V_SPLITS, bool ZERO_SNAP, int MIN_BLOCKS>
__global__ void __launch_bounds__(GDN_VSPLIT_THREADS, MIN_BLOCKS)
    gdn_conv_rec_norm_gate_fused_kernel(const T *__restrict__ mixed_qkv,
                                        const T *__restrict__ conv_weight,
                                        T *__restrict__ conv_ring,
                                        const T *__restrict__ b_gate,
                                        const T *__restrict__ a_gate,
                                        const float *__restrict__ a_log,
                                        const float *__restrict__ dt_bias,
                                        const T *__restrict__ z_gate,
                                        const T *__restrict__ norm_weight,
                                        float *__restrict__ rec_ring,
                                        const uint32_t *__restrict__ ring_cursor,
                                        const int32_t *__restrict__ slot_indices,
                                        T *__restrict__ out,
                                        T *__restrict__ saved_k,
                                        T *__restrict__ saved_v,
                                        float *__restrict__ saved_gb,
                                        float *__restrict__ l2_sum_sq,
                                        uint32_t *__restrict__ l2_arrived,
                                        uint32_t *__restrict__ l2_epoch,
                                        int batch_size,
                                        int rows,
                                        int conv_dim,
                                        int conv_width,
                                        int num_k_heads,
                                        int num_v_heads,
                                        int ring_lanes,
                                        int stash_max_rows,
                                        int tiled_v_heads,
                                        int sigmoid_gate,
                                        float rms_eps,
                                        int64_t qkv_stride_b,
                                        int64_t qkv_stride_s,
                                        int64_t b_stride_b,
                                        int64_t b_stride_s,
                                        int64_t a_stride_b,
                                        int64_t a_stride_s,
                                        int64_t z_stride_b,
                                        int64_t z_stride_s) {
  static_assert(V_SPLITS == GDN_FUSED_V_SPLITS_8 || V_SPLITS == GDN_FUSED_V_SPLITS_4,
                "V_SPLITS must be 8 or 4");
  constexpr int V_TILE = GDN_DIM / V_SPLITS;
  constexpr int V_PAIRS = V_TILE / 2;
  constexpr int K_SPLITS = GDN_VSPLIT_THREADS / V_PAIRS;
  constexpr int K_PER_THREAD = GDN_DIM / K_SPLITS;

  const int v_blk = blockIdx.x;
  const int hv = blockIdx.y;
  const int b = blockIdx.z;
  const int tid = threadIdx.x;
  if (v_blk >= V_SPLITS || hv >= num_v_heads || b >= batch_size) {
    return;
  }

  const int32_t slot = slot_indices[b];
  const int value_dim = num_v_heads * GDN_DIM;
  if (slot < 0) {
    const int total_out = rows * V_TILE;
    for (int i = tid; i < total_out; i += GDN_VSPLIT_THREADS) {
      const int t = i / V_TILE;
      const int v_loc = i - t * V_TILE;
      out[(static_cast<size_t>(b) * rows + t) * value_dim + hv * GDN_DIM + v_blk * V_TILE + v_loc] =
          from_f32<T>(0.0f);
    }
    return;
  }

  bool dup = false;
  for (int p = 0; p < b; ++p) {
    if (slot_indices[p] == slot) {
      dup = true;
      break;
    }
  }

  __shared__ float sh_q[GDN_MAX_ROWS][GDN_DIM];
  __shared__ float sh_k[GDN_MAX_ROWS][GDN_DIM];
  __shared__ float sh_vo[GDN_MAX_ROWS][V_TILE + 1];
  __shared__ float sh_part[4][V_TILE + 1];
  __shared__ float sh_decay[GDN_MAX_ROWS];
  __shared__ float sh_beta[GDN_MAX_ROWS];
  __shared__ float sh_qk_norm[2][GDN_MAX_ROWS * 4];
  __shared__ float sh_inv_rms[GDN_MAX_ROWS];
  __shared__ uint32_t sh_epoch;

  const int head_id = b * num_v_heads + hv;
  if (tid == 0) {
    sh_epoch = ld_volatile_u32(l2_epoch + head_id) & 1u;
  }

  if (tid < rows) {
    const float a_val =
        to_f32(a_gate[static_cast<size_t>(b) * a_stride_b + static_cast<size_t>(tid) * a_stride_s +
                      hv]) +
        dt_bias[hv];
    const float b_val =
        to_f32(b_gate[static_cast<size_t>(b) * b_stride_b + static_cast<size_t>(tid) * b_stride_s +
                      hv]);
    const float dec = expf(-expf(a_log[hv]) * fast_softplus(a_val));
    const float bet = fast_sigmoid(b_val);
    sh_decay[tid] = dec;
    sh_beta[tid] = bet;
    if constexpr (ZERO_SNAP) {
      if (!dup && v_blk == 0) {
        const size_t gb_off =
            ((static_cast<size_t>(slot) * stash_max_rows + tid) * num_v_heads + hv) * 2;
        saved_gb[gb_off] = dec;
        saved_gb[gb_off + 1] = bet;
      }
    }
  }

  const int key_dim = num_k_heads * GDN_DIM;
  const int v_per_k = num_v_heads / num_k_heads;
  const int hk = tiled_v_heads != 0 ? (hv % num_k_heads) : (hv / v_per_k);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int r0 = static_cast<int>(ring_cursor[slot] % static_cast<uint32_t>(ring_lanes));
  const size_t conv_lane_stride = static_cast<size_t>(conv_dim) * conv_width;
  const size_t conv_slot_stride = static_cast<size_t>(ring_lanes) * conv_lane_stride;
  T *conv_slot_base = conv_ring + static_cast<size_t>(slot) * conv_slot_stride;
  const T *conv_src_lane = conv_slot_base + static_cast<size_t>(r0) * conv_lane_stride;
  const bool own_qk = (!dup) && (v_blk == 0) &&
                      (tiled_v_heads != 0 ? (hv == hk) : (hv == hk * v_per_k));
  const bool own_v = !dup;

  // Stage 1: inline conv1d+SiLU directly from L2-hot mixed_qkv into SMEM (Q, K, V in separate scopes to cap regs).
  {
    const int ch_q = hk * GDN_DIM + tid;
    float w[GDN_MAX_CONV_WIDTH];
    float taps[GDN_MAX_CONV_WIDTH];
    gdn_conv_load_init(conv_src_lane + static_cast<size_t>(ch_q) * conv_width,
                       conv_weight + static_cast<size_t>(ch_q) * conv_width, conv_width, w, taps);
    for (int t = 0; t < rows; ++t) {
      const float x_f = ldg_to_f32(mixed_qkv + static_cast<size_t>(b) * qkv_stride_b +
                                   static_cast<size_t>(t) * qkv_stride_s + ch_q);
      T *dst_ch = nullptr;
      if (own_qk) {
        const int dst_lane = ring_lanes > 1 ? ((r0 + 1 + t) % ring_lanes) : 0;
        dst_ch = conv_slot_base + static_cast<size_t>(dst_lane) * conv_lane_stride +
                 static_cast<size_t>(ch_q) * conv_width;
      }
      const float qr = gdn_conv_advance(x_f, conv_width, w, taps, dst_ch);
      const float qs = warp_sum(qr * qr);
      if (lane == 0) {
        sh_qk_norm[0][t * 4 + warp] = qs;
      }
      sh_q[t][tid] = qr;
    }
  }

  {
    const int ch_k = key_dim + hk * GDN_DIM + tid;
    float w[GDN_MAX_CONV_WIDTH];
    float taps[GDN_MAX_CONV_WIDTH];
    gdn_conv_load_init(conv_src_lane + static_cast<size_t>(ch_k) * conv_width,
                       conv_weight + static_cast<size_t>(ch_k) * conv_width, conv_width, w, taps);
    for (int t = 0; t < rows; ++t) {
      const float x_f = ldg_to_f32(mixed_qkv + static_cast<size_t>(b) * qkv_stride_b +
                                   static_cast<size_t>(t) * qkv_stride_s + ch_k);
      T *dst_ch = nullptr;
      if (own_qk) {
        const int dst_lane = ring_lanes > 1 ? ((r0 + 1 + t) % ring_lanes) : 0;
        dst_ch = conv_slot_base + static_cast<size_t>(dst_lane) * conv_lane_stride +
                 static_cast<size_t>(ch_k) * conv_width;
      }
      const float kr = gdn_conv_advance(x_f, conv_width, w, taps, dst_ch);
      const float ks = warp_sum(kr * kr);
      if (lane == 0) {
        sh_qk_norm[1][t * 4 + warp] = ks;
      }
      sh_k[t][tid] = kr;
    }
  }

  if (tid < V_TILE) {
    const int v_col = v_blk * V_TILE + tid;
    const int ch_v = 2 * key_dim + hv * GDN_DIM + v_col;
    float w[GDN_MAX_CONV_WIDTH];
    float taps[GDN_MAX_CONV_WIDTH];
    gdn_conv_load_init(conv_src_lane + static_cast<size_t>(ch_v) * conv_width,
                       conv_weight + static_cast<size_t>(ch_v) * conv_width, conv_width, w, taps);
    for (int t = 0; t < rows; ++t) {
      const float x_f = ldg_to_f32(mixed_qkv + static_cast<size_t>(b) * qkv_stride_b +
                                   static_cast<size_t>(t) * qkv_stride_s + ch_v);
      T *dst_ch = nullptr;
      if (own_v) {
        const int dst_lane = ring_lanes > 1 ? ((r0 + 1 + t) % ring_lanes) : 0;
        dst_ch = conv_slot_base + static_cast<size_t>(dst_lane) * conv_lane_stride +
                 static_cast<size_t>(ch_v) * conv_width;
      }
      const float vr = gdn_conv_advance(x_f, conv_width, w, taps, dst_ch);
      sh_vo[t][tid] = vr;
      if constexpr (ZERO_SNAP) {
        if (own_v) {
          saved_v[((static_cast<size_t>(slot) * stash_max_rows + t) * num_v_heads + hv) * GDN_DIM +
                  v_col] = from_f32<T>(vr);
        }
      }
    }
  }
  __syncthreads();

  for (int t = 0; t < rows; ++t) {
    const float q_sum = sh_qk_norm[0][t * 4 + 0] + sh_qk_norm[0][t * 4 + 1] +
                        sh_qk_norm[0][t * 4 + 2] + sh_qk_norm[0][t * 4 + 3];
    const float k_sum = sh_qk_norm[1][t * 4 + 0] + sh_qk_norm[1][t * 4 + 1] +
                        sh_qk_norm[1][t * 4 + 2] + sh_qk_norm[1][t * 4 + 3];
    const float qn = sh_q[t][tid] * rsqrtf(q_sum + GDN_L2_EPS) * GDN_INV_SQRT_K;
    const float kn = sh_k[t][tid] * rsqrtf(k_sum + GDN_L2_EPS);
    sh_q[t][tid] = qn;
    sh_k[t][tid] = kn;
    if constexpr (ZERO_SNAP) {
      if (own_qk) {
        saved_k[((static_cast<size_t>(slot) * stash_max_rows + t) * num_k_heads + hk) * GDN_DIM +
                tid] = from_f32<T>(kn);
      }
    }
  }
  __syncthreads();

  // Stage 2: register-resident recurrence over tiled rec_ring layout [hv][tile8][k][vp8].
  const int sub_tile = (V_SPLITS == GDN_FUSED_V_SPLITS_8) ? 0 : (lane >> 4);
  const int sub_kh = (V_SPLITS == GDN_FUSED_V_SPLITS_8) ? (lane >> 3) : ((lane >> 3) & 1);
  const int vp8 = lane & (GDN_V_PAIRS - 1);
  const int vp = sub_tile * GDN_V_PAIRS + vp8;
  const int k_off = (V_SPLITS == GDN_FUSED_V_SPLITS_8) ? (warp * 4 + sub_kh) : (warp * 2 + sub_kh);
  const int tile8 = (V_SPLITS == GDN_FUSED_V_SPLITS_8) ? v_blk : (2 * v_blk + sub_tile);
  constexpr int TILE_PAIR_STRIDE = K_SPLITS * GDN_V_PAIRS;
  const size_t head_elems = static_cast<size_t>(GDN_DIM) * GDN_DIM;
  const size_t lane_elems = static_cast<size_t>(num_v_heads) * head_elems;
  const size_t slot_base_f32 = static_cast<size_t>(slot) * ring_lanes * lane_elems;
  const size_t tile_pair_off = (static_cast<size_t>(hv) * GDN_V_SPLITS + tile8) * GDN_TILE_PAIRS +
                               static_cast<size_t>(k_off) * GDN_V_PAIRS + vp8;
  const float *r0_lane = rec_ring + slot_base_f32 + static_cast<size_t>(r0) * lane_elems;

  float s_reg0[K_PER_THREAD];
  float s_reg1[K_PER_THREAD];
  if constexpr (FP16_RING) {
    const uint32_t *src_h2 = reinterpret_cast<const uint32_t *>(r0_lane) + tile_pair_off;
#pragma unroll
    for (int c = 0; c < K_PER_THREAD; ++c) {
      const uint32_t raw = __ldg(src_h2 + static_cast<size_t>(c) * TILE_PAIR_STRIDE);
      const float2 fv = __half22float2(*reinterpret_cast<const __half2 *>(&raw));
      s_reg0[c] = fv.x;
      s_reg1[c] = fv.y;
    }
  } else {
    const float2 *src_f2 = reinterpret_cast<const float2 *>(r0_lane) + tile_pair_off;
#pragma unroll
    for (int c = 0; c < K_PER_THREAD; ++c) {
      const float2 fv = __ldg(src_f2 + static_cast<size_t>(c) * TILE_PAIR_STRIDE);
      s_reg0[c] = fv.x;
      s_reg1[c] = fv.y;
    }
  }

  int dst_lane = ring_lanes > 1 ? ((r0 + 1) % ring_lanes) : 0;
  (void)dst_lane;
  for (int t = 0; t < rows; ++t) {
    const float decay = sh_decay[t];
    float m0 = 0.0f;
    float m1 = 0.0f;
#pragma unroll
    for (int c = 0; c < K_PER_THREAD; ++c) {
      const float sd0 = s_reg0[c] * decay;
      const float sd1 = s_reg1[c] * decay;
      s_reg0[c] = sd0;
      s_reg1[c] = sd1;
      const float kc = sh_k[t][c * K_SPLITS + k_off];
      m0 = fmaf(sd0, kc, m0);
      m1 = fmaf(sd1, kc, m1);
    }
    m0 += __shfl_xor_sync(0xffffffffu, m0, 8);
    m1 += __shfl_xor_sync(0xffffffffu, m1, 8);
    if constexpr (V_SPLITS == GDN_FUSED_V_SPLITS_8) {
      m0 += __shfl_xor_sync(0xffffffffu, m0, 16);
      m1 += __shfl_xor_sync(0xffffffffu, m1, 16);
    }
    if (sub_kh == 0) {
      sh_part[warp][2 * vp] = m0;
      sh_part[warp][2 * vp + 1] = m1;
    }
    __syncthreads();

    const float m_v0 =
        sh_part[0][2 * vp] + sh_part[1][2 * vp] + sh_part[2][2 * vp] + sh_part[3][2 * vp];
    const float m_v1 = sh_part[0][2 * vp + 1] + sh_part[1][2 * vp + 1] + sh_part[2][2 * vp + 1] +
                       sh_part[3][2 * vp + 1];
    const float v_raw0 = sh_vo[t][2 * vp];
    const float v_raw1 = sh_vo[t][2 * vp + 1];
    const float beta = sh_beta[t];
    const float u0 = beta * (v_raw0 - m_v0);
    const float u1 = beta * (v_raw1 - m_v1);

    float o0 = 0.0f;
    float o1 = 0.0f;
    if constexpr (!ZERO_SNAP) {
      float *dst_lane_ptr = rec_ring + slot_base_f32 + static_cast<size_t>(dst_lane) * lane_elems;
      if (ring_lanes > 1) {
        dst_lane = (dst_lane + 1 < ring_lanes) ? (dst_lane + 1) : 0;
      }
      if constexpr (FP16_RING) {
        uint32_t *dst_h2 = reinterpret_cast<uint32_t *>(dst_lane_ptr) + tile_pair_off;
#pragma unroll
        for (int c = 0; c < K_PER_THREAD; ++c) {
          const int k_idx = c * K_SPLITS + k_off;
          const float kc = sh_k[t][k_idx];
          const float qc = sh_q[t][k_idx];
          const float s0 = fmaf(kc, u0, s_reg0[c]);
          const float s1 = fmaf(kc, u1, s_reg1[c]);
          s_reg0[c] = s0;
          s_reg1[c] = s1;
          o0 = fmaf(s0, qc, o0);
          o1 = fmaf(s1, qc, o1);
          if (!dup) {
            const __half2 h2 = __floats2half2_rn(clamp_f16(s0), clamp_f16(s1));
            store_ring_streaming_u32(dst_h2 + static_cast<size_t>(c) * TILE_PAIR_STRIDE,
                                     *reinterpret_cast<const uint32_t *>(&h2));
          }
        }
      } else {
        float2 *dst_f2 = reinterpret_cast<float2 *>(dst_lane_ptr) + tile_pair_off;
#pragma unroll
        for (int c = 0; c < K_PER_THREAD; ++c) {
          const int k_idx = c * K_SPLITS + k_off;
          const float kc = sh_k[t][k_idx];
          const float qc = sh_q[t][k_idx];
          const float s0 = fmaf(kc, u0, s_reg0[c]);
          const float s1 = fmaf(kc, u1, s_reg1[c]);
          s_reg0[c] = s0;
          s_reg1[c] = s1;
          o0 = fmaf(s0, qc, o0);
          o1 = fmaf(s1, qc, o1);
          if (!dup) {
            store_ring_streaming_f2(dst_f2 + static_cast<size_t>(c) * TILE_PAIR_STRIDE,
                                    make_float2(s0, s1));
          }
        }
      }
    } else {
#pragma unroll
      for (int c = 0; c < K_PER_THREAD; ++c) {
        const int k_idx = c * K_SPLITS + k_off;
        const float kc = sh_k[t][k_idx];
        const float qc = sh_q[t][k_idx];
        const float s0 = fmaf(kc, u0, s_reg0[c]);
        const float s1 = fmaf(kc, u1, s_reg1[c]);
        s_reg0[c] = s0;
        s_reg1[c] = s1;
        o0 = fmaf(s0, qc, o0);
        o1 = fmaf(s1, qc, o1);
      }
    }

    o0 += __shfl_xor_sync(0xffffffffu, o0, 8);
    o1 += __shfl_xor_sync(0xffffffffu, o1, 8);
    if constexpr (V_SPLITS == GDN_FUSED_V_SPLITS_8) {
      o0 += __shfl_xor_sync(0xffffffffu, o0, 16);
      o1 += __shfl_xor_sync(0xffffffffu, o1, 16);
    }
    __syncthreads();
    if (sub_kh == 0) {
      sh_part[warp][2 * vp] = o0;
      sh_part[warp][2 * vp + 1] = o1;
    }
    __syncthreads();

    if (tid < V_TILE) {
      sh_vo[t][tid] = sh_part[0][tid] + sh_part[1][tid] + sh_part[2][tid] + sh_part[3][tid];
    }
    __syncthreads();
  }

  if constexpr (ZERO_SNAP) {
    if (!dup) {
      const int final_lane = ring_lanes > 1 ? ((r0 + rows) % ring_lanes) : 0;
      float *dst_lane_ptr = rec_ring + slot_base_f32 + static_cast<size_t>(final_lane) * lane_elems;
      if constexpr (FP16_RING) {
        uint32_t *dst_h2 = reinterpret_cast<uint32_t *>(dst_lane_ptr) + tile_pair_off;
#pragma unroll
        for (int c = 0; c < K_PER_THREAD; ++c) {
          const __half2 h2 = __floats2half2_rn(clamp_f16(s_reg0[c]), clamp_f16(s_reg1[c]));
          store_ring_streaming_u32(dst_h2 + static_cast<size_t>(c) * TILE_PAIR_STRIDE,
                                   *reinterpret_cast<const uint32_t *>(&h2));
        }
      } else {
        float2 *dst_f2 = reinterpret_cast<float2 *>(dst_lane_ptr) + tile_pair_off;
#pragma unroll
        for (int c = 0; c < K_PER_THREAD; ++c) {
          store_ring_streaming_f2(dst_f2 + static_cast<size_t>(c) * TILE_PAIR_STRIDE,
                                  make_float2(s_reg0[c], s_reg1[c]));
        }
      }
    }
  }

  // Stage 3: capture-safe dual-epoch L2 RMSNorm + gate; disjoint per-CTA slots keep FP32 inv_rms bit-exact.
  const uint32_t ep = sh_epoch;
  const size_t ep_head_base =
      (static_cast<size_t>(ep) * GDN_L2_SYNC_MAX_HEADS + head_id) * GDN_MAX_ROWS * GDN_V_SPLITS;
  if (tid < rows) {
    float sq = 0.0f;
#pragma unroll
    for (int v = 0; v < V_TILE; ++v) {
      const float ov = sh_vo[tid][v];
      sq = fmaf(ov, ov, sq);
    }
    st_volatile_f32(l2_sum_sq + ep_head_base + static_cast<size_t>(tid) * GDN_V_SPLITS + v_blk,
                    sq);
  }
  __syncthreads();
  __threadfence();
  if (tid == 0) {
    uint32_t *arr_ptr = l2_arrived + static_cast<size_t>(ep) * GDN_L2_SYNC_MAX_HEADS + head_id;
    atomicAdd(arr_ptr, 1u);
    while (ld_volatile_u32(arr_ptr) < static_cast<uint32_t>(V_SPLITS)) {
    }
  }
  __syncthreads();
  if (tid < rows) {
    const float *row_sq = l2_sum_sq + ep_head_base + static_cast<size_t>(tid) * GDN_V_SPLITS;
    float rms_sum = 0.0f;
#pragma unroll
    for (int vb = 0; vb < V_SPLITS; ++vb) {
      rms_sum += ld_volatile_f32(row_sq + vb);
    }
    sh_inv_rms[tid] = rsqrtf(rms_sum * GDN_INV_V + rms_eps);
  }
  // Safe to clear next_ep arrival and flip epoch here: all V_SPLITS siblings already passed arrival.
  if (v_blk == 0 && tid == 0) {
    const uint32_t next_ep = ep ^ 1u;
    st_volatile_u32(
        l2_arrived + static_cast<size_t>(next_ep) * GDN_L2_SYNC_MAX_HEADS + head_id, 0u);
    st_volatile_u32(l2_epoch + head_id, next_ep);
  }
  __syncthreads();

  const int total_out = rows * V_TILE;
  for (int i = tid; i < total_out; i += GDN_VSPLIT_THREADS) {
    const int t = i / V_TILE;
    const int v_loc = i - t * V_TILE;
    const int v_col = v_blk * V_TILE + v_loc;
    const float o_v = sh_vo[t][v_loc];
    const float nw_v = ldg_to_f32(norm_weight + v_col);
    const float z_val = ldg_to_f32(
        z_gate + static_cast<size_t>(b) * z_stride_b + static_cast<size_t>(t) * z_stride_s +
        hv * GDN_DIM + v_col);
    const float g_act = sigmoid_gate != 0 ? fast_sigmoid(z_val) : fast_silu(z_val);
    out[(static_cast<size_t>(b) * rows + t) * value_dim + hv * GDN_DIM + v_col] =
        from_f32<T>(o_v * sh_inv_rms[t] * nw_v * g_act);
  }
}

template <typename T>
__global__ void gdn_fast_ring_sync_conv_kernel(T *__restrict__ pool_conv,
                                               T *__restrict__ conv_ring,
                                               const uint32_t *__restrict__ ring_cursor,
                                               const uint32_t *__restrict__ slots,
                                               int n_slots,
                                               int conv_elems,
                                               int ring_lanes,
                                               int to_pool) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int s_idx = blockIdx.y;
  if (idx >= conv_elems || s_idx >= n_slots) {
    return;
  }
  const uint32_t slot = slots[s_idx];
  if (slot == PAD_SLOT || is_duplicate_u32_slot(slots, s_idx, slot)) {
    return;
  }
  const int r0 = static_cast<int>(ring_cursor[slot] % static_cast<uint32_t>(ring_lanes));
  T *p_ptr = pool_conv + static_cast<size_t>(slot) * conv_elems;
  T *r_ptr = conv_ring + (static_cast<size_t>(slot) * ring_lanes + r0) * conv_elems;
  if (to_pool != 0) {
    p_ptr[idx] = r_ptr[idx];
  } else {
    r_ptr[idx] = p_ptr[idx];
  }
}

__global__ void gdn_fast_ring_sync_rec_kernel(float *__restrict__ pool_rec,
                                              float *__restrict__ rec_ring,
                                              const uint32_t *__restrict__ ring_cursor,
                                              const uint32_t *__restrict__ slots,
                                              int n_slots,
                                              size_t rec_elems,
                                              int ring_lanes,
                                              int to_pool) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int s_idx = blockIdx.y;
  if (idx >= rec_elems || s_idx >= n_slots) {
    return;
  }
  const uint32_t slot = slots[s_idx];
  if (slot == PAD_SLOT || is_duplicate_u32_slot(slots, s_idx, slot)) {
    return;
  }
  const int r0 = static_cast<int>(ring_cursor[slot] % static_cast<uint32_t>(ring_lanes));
  float *p_ptr = pool_rec + static_cast<size_t>(slot) * rec_elems;
  float *r_ptr = rec_ring + (static_cast<size_t>(slot) * ring_lanes + r0) * rec_elems;
  if (to_pool != 0) {
    p_ptr[idx] = r_ptr[idx];
  } else {
    r_ptr[idx] = p_ptr[idx];
  }
}

template <bool FP16_RING>
__global__ void gdn_fast_ring_sync_rec_tiled_kernel(float *__restrict__ pool_rec,
                                                    float *__restrict__ rec_ring,
                                                    const uint32_t *__restrict__ ring_cursor,
                                                    const uint32_t *__restrict__ slots,
                                                    int n_slots,
                                                    size_t rec_elems,
                                                    int ring_lanes,
                                                    int to_pool) {
  const size_t pair_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t rec_pairs = rec_elems >> 1;
  const int s_idx = blockIdx.y;
  if (pair_idx >= rec_pairs || s_idx >= n_slots) {
    return;
  }
  const uint32_t slot = slots[s_idx];
  if (slot == PAD_SLOT || is_duplicate_u32_slot(slots, s_idx, slot)) {
    return;
  }
  const size_t vp_full = pair_idx & static_cast<size_t>(GDN_HALF_DIM - 1);
  const size_t k = (pair_idx >> GDN_HALF_DIM_SHIFT) & static_cast<size_t>(GDN_DIM - 1);
  const size_t hv = pair_idx >> GDN_HEAD_PAIRS_SHIFT;
  const size_t v_blk = vp_full >> GDN_V_PAIRS_SHIFT;
  const size_t vp = vp_full & static_cast<size_t>(GDN_V_PAIRS - 1);
  const size_t tiled_pair_idx =
      ((hv * GDN_V_SPLITS + v_blk) * GDN_DIM + k) * GDN_V_PAIRS + vp;
  const int r0 = static_cast<int>(ring_cursor[slot] % static_cast<uint32_t>(ring_lanes));
  float2 *p_f2 = reinterpret_cast<float2 *>(pool_rec + static_cast<size_t>(slot) * rec_elems);
  float *ring_lane = rec_ring + (static_cast<size_t>(slot) * ring_lanes + r0) * rec_elems;
  if constexpr (FP16_RING) {
    __half2 *r_h2 = reinterpret_cast<__half2 *>(ring_lane);
    if (to_pool != 0) {
      p_f2[pair_idx] = __half22float2(r_h2[tiled_pair_idx]);
    } else {
      const float2 fv = p_f2[pair_idx];
      r_h2[tiled_pair_idx] = __floats2half2_rn(clamp_f16(fv.x), clamp_f16(fv.y));
    }
  } else {
    float2 *r_f2 = reinterpret_cast<float2 *>(ring_lane);
    if (to_pool != 0) {
      p_f2[pair_idx] = r_f2[tiled_pair_idx];
    } else {
      r_f2[tiled_pair_idx] = p_f2[pair_idx];
    }
  }
}

struct SpecCursorsInline {
  uint4 slots[4];
  uint4 keep_rows[4];
};

__device__ __forceinline__ void apply_spec_cursor_advance(uint32_t slot,
                                                          uint32_t keep,
                                                          uint32_t *__restrict__ gdn_cursor,
                                                          int gdn_lanes,
                                                          float *__restrict__ ple_hist_meta,
                                                          uint32_t *__restrict__ qsa_commit_state) {
  if (gdn_cursor != nullptr && gdn_lanes > 1) {
    gdn_cursor[slot] = (gdn_cursor[slot] + keep) % static_cast<uint32_t>(gdn_lanes);
  }
  if (ple_hist_meta != nullptr) {
    float *h_ptr = ple_hist_meta + static_cast<size_t>(slot) * PLE_META_STRIDE + PLE_RING_LEN;
    const int head = static_cast<int>(*h_ptr) & PLE_RING_MASK;
    *h_ptr = static_cast<float>((head + static_cast<int>(keep)) & PLE_RING_MASK);
  }
  if (qsa_commit_state != nullptr) {
    qsa_commit_state[static_cast<size_t>(slot) * 2 + 1] = keep;
    qsa_commit_state[static_cast<size_t>(slot) * 2 + 0] += 1u;
  }
}

// Single O(1) commit kernel advancing GDN fast-ring cursor, PLE ring head, and QSA raw-tail commit epoch.
__global__ void spec_cursors_advance_kernel(const uint32_t *__restrict__ slots,
                                            const uint32_t *__restrict__ keep_rows,
                                            int n_rows,
                                            uint32_t uniform_keep,
                                            uint32_t *__restrict__ gdn_cursor,
                                            int gdn_lanes,
                                            float *__restrict__ ple_hist_meta,
                                            uint32_t *__restrict__ qsa_commit_state) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_rows) {
    return;
  }
  const uint32_t slot = slots[i];
  if (slot == PAD_SLOT || is_duplicate_u32_slot(slots, i, slot)) {
    return;
  }
  const uint32_t keep = keep_rows ? keep_rows[i] : uniform_keep;
  if (keep == 0) {
    return;
  }
  apply_spec_cursor_advance(slot, keep, gdn_cursor, gdn_lanes, ple_hist_meta, qsa_commit_state);
}

__global__ void spec_cursors_advance_inline_kernel(SpecCursorsInline args,
                                                   int n_rows,
                                                   int has_keep,
                                                   uint32_t uniform_keep,
                                                   uint32_t *__restrict__ gdn_cursor,
                                                   int gdn_lanes,
                                                   float *__restrict__ ple_hist_meta,
                                                   uint32_t *__restrict__ qsa_commit_state) {
  __shared__ uint4 sh_slots_v[4];
  __shared__ uint4 sh_keep_v[4];
  const int i = threadIdx.x;
  if (i == 0) {
    sh_slots_v[0] = args.slots[0];
    sh_slots_v[1] = args.slots[1];
    sh_slots_v[2] = args.slots[2];
    sh_slots_v[3] = args.slots[3];
    sh_keep_v[0] = args.keep_rows[0];
    sh_keep_v[1] = args.keep_rows[1];
    sh_keep_v[2] = args.keep_rows[2];
    sh_keep_v[3] = args.keep_rows[3];
  }
  __syncwarp();
  if (i >= n_rows) {
    return;
  }
  const uint32_t *sh_slots = reinterpret_cast<const uint32_t *>(sh_slots_v);
  const uint32_t *sh_keep = reinterpret_cast<const uint32_t *>(sh_keep_v);
  const uint32_t slot = sh_slots[i];
  if (slot == PAD_SLOT) {
    return;
  }
  for (int p = 0; p < i; ++p) {
    if (sh_slots[p] == slot) {
      return;
    }
  }
  const uint32_t keep = has_keep != 0 ? sh_keep[i] : uniform_keep;
  if (keep == 0) {
    return;
  }
  apply_spec_cursor_advance(slot, keep, gdn_cursor, gdn_lanes, ple_hist_meta, qsa_commit_state);
}

struct GdnReplayLayerDesc {
  uint64_t rec_ring;
  uint64_t saved_k;
  uint64_t saved_v;
  uint64_t saved_gb;
  int32_t num_k_heads;
  int32_t num_v_heads;
  int32_t max_rows;
  int32_t tiled_v_heads;
};
static_assert(sizeof(GdnReplayLayerDesc) == 48, "GdnReplayLayerDesc matches Rust repr(C)");

// Replays 0..keep-1 from r0 into (r0 + keep) % ring_lanes using saved normalized k, convolved v, and decay/beta.
template <typename T, bool FP16_RING>
__device__ __forceinline__ void gdn_fast_ring_replay_core(const GdnReplayLayerDesc &desc,
                                                          const uint32_t *__restrict__ ring_cursor,
                                                          int ring_lanes,
                                                          uint32_t slot,
                                                          uint32_t keep,
                                                          int hv,
                                                          int v_blk) {
  __shared__ float sh_k[GDN_DIM];
  __shared__ float sh_part_m[4][GDN_V_TILE + 1];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int sub_kh = lane >> 3;
  const int vp = lane & (GDN_V_PAIRS - 1);
  const int k_off = warp * 4 + sub_kh;
  const int v0 = v_blk * GDN_V_TILE + 2 * vp;
  const int v_per_k = desc.num_v_heads / desc.num_k_heads;
  const int hk = desc.tiled_v_heads != 0 ? (hv % desc.num_k_heads) : (hv / v_per_k);
  const int r0 = static_cast<int>(ring_cursor[slot] % static_cast<uint32_t>(ring_lanes));
  const int dst_lane = ring_lanes > 1 ? ((r0 + static_cast<int>(keep)) % ring_lanes) : 0;

  float *rec_ring = reinterpret_cast<float *>(desc.rec_ring);
  const T *saved_k = reinterpret_cast<const T *>(desc.saved_k);
  const T *saved_v = reinterpret_cast<const T *>(desc.saved_v);
  const float *saved_gb = reinterpret_cast<const float *>(desc.saved_gb);

  const size_t head_elems = static_cast<size_t>(GDN_DIM) * GDN_DIM;
  const size_t lane_elems = static_cast<size_t>(desc.num_v_heads) * head_elems;
  const size_t slot_base_f32 = static_cast<size_t>(slot) * ring_lanes * lane_elems;
  const size_t tile_pair_off = (static_cast<size_t>(hv) * GDN_V_SPLITS + v_blk) * GDN_TILE_PAIRS + tid;
  const float *r0_lane = rec_ring + slot_base_f32 + static_cast<size_t>(r0) * lane_elems;

  float s_reg0[GDN_K_PER_THREAD];
  float s_reg1[GDN_K_PER_THREAD];
  if constexpr (FP16_RING) {
    const uint32_t *src_h2 = reinterpret_cast<const uint32_t *>(r0_lane) + tile_pair_off;
#pragma unroll
    for (int c = 0; c < GDN_K_PER_THREAD; ++c) {
      const uint32_t raw = __ldg(src_h2 + static_cast<size_t>(c) * GDN_VSPLIT_THREADS);
      const float2 fv = __half22float2(*reinterpret_cast<const __half2 *>(&raw));
      s_reg0[c] = fv.x;
      s_reg1[c] = fv.y;
    }
  } else {
    const float2 *src_f2 = reinterpret_cast<const float2 *>(r0_lane) + tile_pair_off;
#pragma unroll
    for (int c = 0; c < GDN_K_PER_THREAD; ++c) {
      const float2 fv = __ldg(src_f2 + static_cast<size_t>(c) * GDN_VSPLIT_THREADS);
      s_reg0[c] = fv.x;
      s_reg1[c] = fv.y;
    }
  }

  for (uint32_t t = 0; t < keep; ++t) {
    const size_t k_off_t =
        ((static_cast<size_t>(slot) * desc.max_rows + t) * desc.num_k_heads + hk) * GDN_DIM + tid;
    sh_k[tid] = ldg_to_f32(saved_k + k_off_t);
    __syncthreads();

    const size_t gb_off =
        ((static_cast<size_t>(slot) * desc.max_rows + t) * desc.num_v_heads + hv) * 2;
    const float decay = __ldg(saved_gb + gb_off);
    const float beta = __ldg(saved_gb + gb_off + 1);

    float m0 = 0.0f;
    float m1 = 0.0f;
#pragma unroll
    for (int c = 0; c < GDN_K_PER_THREAD; ++c) {
      const float sd0 = s_reg0[c] * decay;
      const float sd1 = s_reg1[c] * decay;
      s_reg0[c] = sd0;
      s_reg1[c] = sd1;
      const float kc = sh_k[c * GDN_K_SPLITS + k_off];
      m0 = fmaf(sd0, kc, m0);
      m1 = fmaf(sd1, kc, m1);
    }
    m0 += __shfl_xor_sync(0xffffffffu, m0, 8);
    m0 += __shfl_xor_sync(0xffffffffu, m0, 16);
    m1 += __shfl_xor_sync(0xffffffffu, m1, 8);
    m1 += __shfl_xor_sync(0xffffffffu, m1, 16);
    if (sub_kh == 0) {
      sh_part_m[warp][2 * vp] = m0;
      sh_part_m[warp][2 * vp + 1] = m1;
    }
    __syncthreads();

    const float m_v0 = sh_part_m[0][2 * vp] + sh_part_m[1][2 * vp] + sh_part_m[2][2 * vp] +
                       sh_part_m[3][2 * vp];
    const float m_v1 = sh_part_m[0][2 * vp + 1] + sh_part_m[1][2 * vp + 1] +
                       sh_part_m[2][2 * vp + 1] + sh_part_m[3][2 * vp + 1];
    const size_t v_off_t =
        ((static_cast<size_t>(slot) * desc.max_rows + t) * desc.num_v_heads + hv) * GDN_DIM + v0;
    const float u0 = beta * (ldg_to_f32(saved_v + v_off_t) - m_v0);
    const float u1 = beta * (ldg_to_f32(saved_v + v_off_t + 1) - m_v1);

#pragma unroll
    for (int c = 0; c < GDN_K_PER_THREAD; ++c) {
      const float kc = sh_k[c * GDN_K_SPLITS + k_off];
      s_reg0[c] = fmaf(kc, u0, s_reg0[c]);
      s_reg1[c] = fmaf(kc, u1, s_reg1[c]);
    }
    __syncthreads();
  }

  float *dst_lane_ptr = rec_ring + slot_base_f32 + static_cast<size_t>(dst_lane) * lane_elems;
  if constexpr (FP16_RING) {
    uint32_t *dst_h2 = reinterpret_cast<uint32_t *>(dst_lane_ptr) + tile_pair_off;
#pragma unroll
    for (int c = 0; c < GDN_K_PER_THREAD; ++c) {
      const __half2 h2 = __floats2half2_rn(clamp_f16(s_reg0[c]), clamp_f16(s_reg1[c]));
      store_ring_streaming_u32(dst_h2 + static_cast<size_t>(c) * GDN_VSPLIT_THREADS,
                               *reinterpret_cast<const uint32_t *>(&h2));
    }
  } else {
    float2 *dst_f2 = reinterpret_cast<float2 *>(dst_lane_ptr) + tile_pair_off;
#pragma unroll
    for (int c = 0; c < GDN_K_PER_THREAD; ++c) {
      store_ring_streaming_f2(dst_f2 + static_cast<size_t>(c) * GDN_VSPLIT_THREADS,
                              make_float2(s_reg0[c], s_reg1[c]));
    }
  }
}

template <typename T, bool FP16_RING>
__global__ void __launch_bounds__(GDN_VSPLIT_THREADS, GDN_VSPLIT_MIN_BLOCKS)
    gdn_fast_ring_replay_batch_inline_kernel(const GdnReplayLayerDesc *__restrict__ layers,
                                             int num_layers,
                                             const uint32_t *__restrict__ ring_cursor,
                                             int ring_lanes,
                                             SpecCursorsInline args,
                                             int n_rows,
                                             uint32_t written_rows) {
  const int hv = blockIdx.x;
  const int v_blk = blockIdx.y;
  const int bl = blockIdx.z;
  const int b = bl / num_layers;
  const int layer_idx = bl - b * num_layers;
  if (b >= n_rows || layer_idx >= num_layers || v_blk >= GDN_V_SPLITS) {
    return;
  }
  const uint32_t *slots = reinterpret_cast<const uint32_t *>(args.slots);
  const uint32_t *keeps = reinterpret_cast<const uint32_t *>(args.keep_rows);
  const uint32_t slot = slots[b];
  if (slot == PAD_SLOT) {
    return;
  }
  for (int p = 0; p < b; ++p) {
    if (slots[p] == slot) {
      return;
    }
  }
  uint32_t keep = keeps[b];
  if (keep == 0 || (written_rows > 0 && keep >= written_rows)) {
    return;
  }
  const GdnReplayLayerDesc desc = layers[layer_idx];
  if (hv >= desc.num_v_heads) {
    return;
  }
  if (keep > static_cast<uint32_t>(desc.max_rows)) {
    keep = static_cast<uint32_t>(desc.max_rows);
  }
  gdn_fast_ring_replay_core<T, FP16_RING>(desc, ring_cursor, ring_lanes, slot, keep, hv, v_blk);
}

template <typename T, bool FP16_RING>
__global__ void __launch_bounds__(GDN_VSPLIT_THREADS, GDN_VSPLIT_MIN_BLOCKS)
    gdn_fast_ring_replay_batch_device_kernel(const GdnReplayLayerDesc *__restrict__ layers,
                                             int num_layers,
                                             const uint32_t *__restrict__ ring_cursor,
                                             int ring_lanes,
                                             const uint32_t *__restrict__ slots,
                                             const uint32_t *__restrict__ keep_rows,
                                             int n_rows,
                                             uint32_t written_rows) {
  const int hv = blockIdx.x;
  const int v_blk = blockIdx.y;
  const int bl = blockIdx.z;
  const int b = bl / num_layers;
  const int layer_idx = bl - b * num_layers;
  if (b >= n_rows || layer_idx >= num_layers || v_blk >= GDN_V_SPLITS) {
    return;
  }
  const uint32_t slot = slots[b];
  if (slot == PAD_SLOT || is_duplicate_u32_slot(slots, b, slot)) {
    return;
  }
  uint32_t keep = keep_rows[b];
  if (keep == 0 || (written_rows > 0 && keep >= written_rows)) {
    return;
  }
  const GdnReplayLayerDesc desc = layers[layer_idx];
  if (hv >= desc.num_v_heads) {
    return;
  }
  if (keep > static_cast<uint32_t>(desc.max_rows)) {
    keep = static_cast<uint32_t>(desc.max_rows);
  }
  gdn_fast_ring_replay_core<T, FP16_RING>(desc, ring_cursor, ring_lanes, slot, keep, hv, v_blk);
}

template <typename OutT>
__global__ void __launch_bounds__(MROPE_SINCOS_THREADS)
    qwen3_vl_mrope_sincos_kernel(const void *__restrict__ pos_ids,
                                 const float *__restrict__ inv_freq,
                                 OutT *__restrict__ cos_out,
                                 OutT *__restrict__ sin_out,
                                 int n_tokens,
                                 int half_dim,
                                 int sec_h,
                                 int sec_w,
                                 float attn_factor,
                                 int pos_dtype) {
  const size_t total = static_cast<size_t>(n_tokens) * half_dim;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int tok = static_cast<int>(idx / half_dim);
  const int d = static_cast<int>(idx - static_cast<size_t>(tok) * half_dim);
  const int rem = d % 3;
  const int grp = d / 3;
  int plane = 0;
  if (rem == 1 && grp < sec_h) {
    plane = 1;
  } else if (rem == 2 && grp < sec_w) {
    plane = 2;
  }
  const size_t pos_idx = static_cast<size_t>(plane) * n_tokens + tok;
  float pos;
  if (pos_dtype == POS_DTYPE_F32) {
    pos = static_cast<const float *>(pos_ids)[pos_idx];
  } else if (pos_dtype == POS_DTYPE_I64) {
    pos = static_cast<float>(static_cast<const int64_t *>(pos_ids)[pos_idx]);
  } else {
    pos = static_cast<float>(static_cast<const uint32_t *>(pos_ids)[pos_idx]);
  }
  const double angle = static_cast<double>(pos) * static_cast<double>(inv_freq[d]);
  const double periods = rint(angle * MROPE_INV_TWO_PI);
  const float reduced = static_cast<float>(fma(-periods, MROPE_TWO_PI, angle));
  float s;
  float c;
  sincosf(reduced, &s, &c);
  if (attn_factor != 1.0f) {
    c *= attn_factor;
    s *= attn_factor;
  }
  cos_out[idx] = from_f32<OutT>(c);
  sin_out[idx] = from_f32<OutT>(s);
}

__device__ __forceinline__ float sanitize_logit(float raw) {
  return isfinite(raw) ? raw : (raw > 0.0f ? FLT_MAX : -FLT_MAX);
}

template <int CAP>
__device__ __forceinline__ void bitonic_sort_desc(float *sh_val, uint32_t *sh_id, int count) {
  const int tid = threadIdx.x;
  int sort_n = 2;
  while (sort_n < count && sort_n < CAP) {
    sort_n <<= 1;
  }
  for (int i = count + tid; i < sort_n; i += TOPK_THREADS) {
    sh_val[i] = -FLT_MAX;
    sh_id[i] = 0xffffffffu;
  }
  __syncthreads();
  const int half = sort_n >> 1;
  for (int size = 2; size <= sort_n; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int p = tid; p < half; p += TOPK_THREADS) {
        const int pos = 2 * p - (p & (stride - 1));
        const int partner = pos + stride;
        const bool desc = ((pos & size) == 0);
        const float va = sh_val[pos];
        const float vb = sh_val[partner];
        const uint32_t ia = sh_id[pos];
        const uint32_t ib = sh_id[partner];
        const bool a_better = (va > vb) || (va == vb && ia < ib);
        if (a_better != desc) {
          sh_val[pos] = vb;
          sh_id[pos] = ib;
          sh_val[partner] = va;
          sh_id[partner] = ia;
        }
      }
      __syncthreads();
    }
  }
}

template <typename T>
__device__ __forceinline__ int logit_radix_bin(T raw);

template <>
__device__ __forceinline__ int logit_radix_bin<__half>(__half raw) {
  const uint16_t h = __half_as_ushort(raw);
  const uint16_t abs_h = h & 0x7fffu;
  if (abs_h >= 0x7c00u) {
    return (h == 0x7c00u) ? 255 : 0;
  }
  if (abs_h == 0u) {
    return 0x80;
  }
  const uint16_t ord =
      (h & 0x8000u) ? static_cast<uint16_t>(~h) : static_cast<uint16_t>(h ^ 0x8000u);
  return static_cast<int>(ord >> 8);
}

template <>
__device__ __forceinline__ int logit_radix_bin<__nv_bfloat16>(__nv_bfloat16 raw) {
  const uint16_t h = __bfloat16_as_ushort(raw);
  const uint16_t abs_h = h & 0x7fffu;
  if (abs_h >= 0x7f80u) {
    return (h == 0x7f80u) ? 255 : 0;
  }
  if (abs_h == 0u) {
    return 0x80;
  }
  const uint16_t ord =
      (h & 0x8000u) ? static_cast<uint16_t>(~h) : static_cast<uint16_t>(h ^ 0x8000u);
  return static_cast<int>(ord >> 8);
}

template <>
__device__ __forceinline__ int logit_radix_bin<float>(float raw) {
  const float v = sanitize_logit(raw);
  if (v > GDN_F16_MAX) {
    return 255;
  }
  if (v < -GDN_F16_MAX) {
    return 0;
  }
  return logit_radix_bin<__half>(__float2half_rn(v));
}

// 16-split radix histogram top-k (128 CTAs at r=8): 1KB SMEM histogram finds exact cutoff, then gathers and sorts once.
template <typename T>
__global__ void __launch_bounds__(TOPK_THREADS)
    local_vocab_radix_topk_kernel(const T *__restrict__ logits,
                                  uint2 *__restrict__ part_out,
                                  int rows,
                                  int local_vocab,
                                  int k,
                                  uint32_t vocab_offset) {
  __shared__ float sh_val[TOPK_SORT_CAP];
  __shared__ uint32_t sh_id[TOPK_SORT_CAP];
  __shared__ int sh_hist[TOPK_RADIX_BINS];
  __shared__ int sh_cnt;
  __shared__ int sh_cutoff_bin;
  __shared__ int sh_cutoff_total;
  __shared__ float sh_thresh;
  __shared__ uint32_t sh_thresh_id;

  const int split = blockIdx.x;
  const int row = blockIdx.y;
  const int tid = threadIdx.x;
  if (row >= rows) {
    return;
  }
  const int chunk = (local_vocab + TOPK_RADIX_SPLITS - 1) / TOPK_RADIX_SPLITS;
  const int col_begin = split * chunk;
  const int col_end = (col_begin + chunk < local_vocab) ? (col_begin + chunk) : local_vocab;
  const int span = col_end - col_begin;
  uint2 *dst = part_out + (static_cast<size_t>(row) * TOPK_RADIX_SPLITS + split) * k;

  if (span <= 0) {
    const uint2 empty = make_uint2(__float_as_uint(-FLT_MAX), 0xffffffffu);
    for (int i = tid; i < k; i += TOPK_THREADS) {
      dst[i] = empty;
    }
    return;
  }

  const T *row_ptr = logits + static_cast<size_t>(row) * local_vocab;
  if (span <= TOPK_SORT_CAP) {
    for (int i = tid; i < span; i += TOPK_THREADS) {
      const int col = col_begin + i;
      sh_val[i] = sanitize_logit(to_f32(row_ptr[col]));
      sh_id[i] = vocab_offset + static_cast<uint32_t>(col);
    }
    __syncthreads();
    bitonic_sort_desc<TOPK_SORT_CAP>(sh_val, sh_id, span);
    const int valid = span < k ? span : k;
    for (int i = tid; i < k; i += TOPK_THREADS) {
      if (i < valid && sh_id[i] != 0xffffffffu) {
        dst[i] = make_uint2(__float_as_uint(sh_val[i]), sh_id[i]);
      } else {
        dst[i] = make_uint2(__float_as_uint(-FLT_MAX), 0xffffffffu);
      }
    }
    return;
  }

  // Pass 1: 256-bin histogram on order-preserving upper byte (1KB SMEM).
  sh_hist[tid] = 0;
  __syncthreads();

  const bool aligned_u4 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;
  if constexpr (sizeof(T) == 2) {
    const int vec_begin = (col_begin + 7) & ~7;
    const int vec_end = col_end & ~7;
    if (aligned_u4 && vec_begin < vec_end) {
      if (col_begin + tid < vec_begin) {
        atomicAdd(&sh_hist[logit_radix_bin(row_ptr[col_begin + tid])], 1);
      }
      for (int col8 = vec_begin + tid * 8; col8 < vec_end; col8 += TOPK_THREADS * 8) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(row_ptr + col8));
        const T *el = reinterpret_cast<const T *>(&raw);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          atomicAdd(&sh_hist[logit_radix_bin(el[e])], 1);
        }
      }
      if (vec_end + tid < col_end) {
        atomicAdd(&sh_hist[logit_radix_bin(row_ptr[vec_end + tid])], 1);
      }
    } else {
      for (int col = col_begin + tid; col < col_end; col += TOPK_THREADS) {
        atomicAdd(&sh_hist[logit_radix_bin(row_ptr[col])], 1);
      }
    }
  } else {
    const int vec_begin = (col_begin + 3) & ~3;
    const int vec_end = col_end & ~3;
    if (aligned_u4 && vec_begin < vec_end) {
      if (col_begin + tid < vec_begin) {
        atomicAdd(&sh_hist[logit_radix_bin(row_ptr[col_begin + tid])], 1);
      }
      for (int col4 = vec_begin + tid * 4; col4 < vec_end; col4 += TOPK_THREADS * 4) {
        const float4 raw = __ldg(reinterpret_cast<const float4 *>(row_ptr + col4));
        atomicAdd(&sh_hist[logit_radix_bin(raw.x)], 1);
        atomicAdd(&sh_hist[logit_radix_bin(raw.y)], 1);
        atomicAdd(&sh_hist[logit_radix_bin(raw.z)], 1);
        atomicAdd(&sh_hist[logit_radix_bin(raw.w)], 1);
      }
      if (vec_end + tid < col_end) {
        atomicAdd(&sh_hist[logit_radix_bin(row_ptr[vec_end + tid])], 1);
      }
    } else {
      for (int col = col_begin + tid; col < col_end; col += TOPK_THREADS) {
        atomicAdd(&sh_hist[logit_radix_bin(row_ptr[col])], 1);
      }
    }
  }
  __syncthreads();

  // 1-warp descending prefix scan over 256 bins finds exact cutoff bin for k-th largest element.
  if (tid < 32) {
    int running = 0;
    int found_bin = 0;
    int found_total = 0;
    bool found = false;
    for (int blk = 7; blk >= 0; --blk) {
      const int b = blk * 32 + (31 - tid);
      int psum = sh_hist[b];
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffu, psum, off);
        if (tid >= off) {
          psum += prev;
        }
      }
      const int cum = running + psum;
      const unsigned int ge_mask = __ballot_sync(0xffffffffu, cum >= k);
      if (!found && ge_mask != 0u) {
        const int first_lane = __ffs(static_cast<int>(ge_mask)) - 1;
        found_bin = blk * 32 + (31 - first_lane);
        found_total = __shfl_sync(0xffffffffu, cum, first_lane);
        found = true;
      }
      running += __shfl_sync(0xffffffffu, psum, 31);
    }
    if (tid == 0) {
      sh_cutoff_bin = found ? found_bin : 0;
      sh_cutoff_total = found ? found_total : running;
      sh_cnt = 0;
      sh_thresh = -FLT_MAX;
      sh_thresh_id = 0xffffffffu;
    }
  }
  __syncthreads();

  const int cutoff_bin = sh_cutoff_bin;
  const int cutoff_total = sh_cutoff_total;

  // Pass 2: fast single-sort gather when candidates fit in TOPK_SORT_CAP, else watermark fallback for dense ties.
  if (cutoff_total <= TOPK_SORT_CAP) {
    auto push_direct = [&](T el, int col) {
      if (logit_radix_bin(el) >= cutoff_bin) {
        const int idx = atomicAdd(&sh_cnt, 1);
        sh_val[idx] = sanitize_logit(to_f32(el));
        sh_id[idx] = vocab_offset + static_cast<uint32_t>(col);
      }
    };
    if constexpr (sizeof(T) == 2) {
      const int vec_begin = (col_begin + 7) & ~7;
      const int vec_end = col_end & ~7;
      if (aligned_u4 && vec_begin < vec_end) {
        if (col_begin + tid < vec_begin) {
          push_direct(row_ptr[col_begin + tid], col_begin + tid);
        }
        for (int col8 = vec_begin + tid * 8; col8 < vec_end; col8 += TOPK_THREADS * 8) {
          const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(row_ptr + col8));
          const T *el = reinterpret_cast<const T *>(&raw);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            push_direct(el[e], col8 + e);
          }
        }
        if (vec_end + tid < col_end) {
          push_direct(row_ptr[vec_end + tid], vec_end + tid);
        }
      } else {
        for (int col = col_begin + tid; col < col_end; col += TOPK_THREADS) {
          push_direct(row_ptr[col], col);
        }
      }
    } else {
      const int vec_begin = (col_begin + 3) & ~3;
      const int vec_end = col_end & ~3;
      if (aligned_u4 && vec_begin < vec_end) {
        if (col_begin + tid < vec_begin) {
          push_direct(row_ptr[col_begin + tid], col_begin + tid);
        }
        for (int col4 = vec_begin + tid * 4; col4 < vec_end; col4 += TOPK_THREADS * 4) {
          const float4 raw = __ldg(reinterpret_cast<const float4 *>(row_ptr + col4));
          push_direct(raw.x, col4 + 0);
          push_direct(raw.y, col4 + 1);
          push_direct(raw.z, col4 + 2);
          push_direct(raw.w, col4 + 3);
        }
        if (vec_end + tid < col_end) {
          push_direct(row_ptr[vec_end + tid], vec_end + tid);
        }
      } else {
        for (int col = col_begin + tid; col < col_end; col += TOPK_THREADS) {
          push_direct(row_ptr[col], col);
        }
      }
    }
    __syncthreads();
  } else {
    for (int base = col_begin; base < col_end; base += TOPK_THREADS) {
      const int col = base + tid;
      bool valid = col < col_end;
      float v = -FLT_MAX;
      if (valid) {
        const T el = row_ptr[col];
        if (logit_radix_bin(el) >= cutoff_bin) {
          v = sanitize_logit(to_f32(el));
        } else {
          valid = false;
        }
      }
      const uint32_t gid = vocab_offset + static_cast<uint32_t>(col);
      const bool hit = valid && ((v > sh_thresh) || (v == sh_thresh && gid < sh_thresh_id));
      if (__syncthreads_or(hit) != 0) {
        if (hit) {
          const int idx = atomicAdd(&sh_cnt, 1);
          sh_val[idx] = v;
          sh_id[idx] = gid;
        }
        __syncthreads();
        if (sh_cnt > TOPK_FLUSH_WATERMARK) {
          bitonic_sort_desc<TOPK_SORT_CAP>(sh_val, sh_id, sh_cnt);
          if (tid == 0) {
            sh_cnt = k;
            sh_thresh = sh_val[k - 1];
            sh_thresh_id = sh_id[k - 1];
          }
          __syncthreads();
        }
      }
    }
  }

  if (sh_cnt > 0) {
    bitonic_sort_desc<TOPK_SORT_CAP>(sh_val, sh_id, sh_cnt);
  }
  const int valid = sh_cnt < k ? sh_cnt : k;
  for (int i = tid; i < k; i += TOPK_THREADS) {
    if (i < valid && sh_id[i] != 0xffffffffu) {
      dst[i] = make_uint2(__float_as_uint(sh_val[i]), sh_id[i]);
    } else {
      dst[i] = make_uint2(__float_as_uint(-FLT_MAX), 0xffffffffu);
    }
  }
}

struct TopkPeerBases {
  char *base[TOPK_AR_MAX_RANKS];
};

__device__ __forceinline__ uint4 *topk_ar_slot(char *base, int epoch, int src, int pack,
                                               int world) {
  return reinterpret_cast<uint4 *>(
      base + TOPK_AR_HEADER_BYTES +
      (static_cast<size_t>(epoch * world + src) * TOPK_AR_MAX_PACKS + pack) * sizeof(uint4));
}

__device__ __forceinline__ uint32_t topk_ar_escape_f32(uint32_t w) {
  return w == TOPK_AR_SENTINEL_WORD ? TOPK_AR_F32_ESCAPE : w;
}

__device__ __forceinline__ uint32_t topk_ar_escape_id(uint32_t id) {
  return id == TOPK_AR_SENTINEL_WORD ? 0xffffffffu : id;
}

__device__ __forceinline__ bool topk_ar_has_sentinel(const uint4 &v) {
  return v.x == TOPK_AR_SENTINEL_WORD || v.y == TOPK_AR_SENTINEL_WORD ||
         v.z == TOPK_AR_SENTINEL_WORD || v.w == TOPK_AR_SENTINEL_WORD;
}

__device__ __forceinline__ void topk_ar_store_volatile(uint4 *p, const uint4 &v) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 topk_ar_load_volatile(const uint4 *p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

// Single-launch 16-split local merge + compact 4KB/rank NVLink2 P2P exchange + global top-k merge.
__global__ void __launch_bounds__(TOPK_THREADS)
    sharded_topk_p2p_merge_kernel(const uint2 *__restrict__ part_in,
                                  float *__restrict__ out_packed,
                                  int rows,
                                  int k,
                                  TopkPeerBases peers,
                                  char *self_base,
                                  int rank,
                                  int world) {
  __shared__ float sh_val[TOPK_MERGE_CAP];
  __shared__ uint32_t sh_id[TOPK_MERGE_CAP];

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= rows) {
    return;
  }

  const int total_local = TOPK_RADIX_SPLITS * k;
  const uint2 *row_src = part_in + static_cast<size_t>(row) * total_local;
  for (int i = tid; i < total_local; i += TOPK_THREADS) {
    const uint2 p = row_src[i];
    sh_val[i] = __uint_as_float(p.x);
    sh_id[i] = p.y;
  }
  __syncthreads();
  bitonic_sort_desc<TOPK_MERGE_CAP>(sh_val, sh_id, total_local);

  const int n_packs = (k + 1) >> 1;
  const int stripe = TOPK_AR_BASE_STRIPE + row;
  unsigned int *epochs = reinterpret_cast<unsigned int *>(self_base);
  const uint32_t epoch = ld_volatile_u32(epochs + stripe) & 1u;
  const int pack = stripe * TOPK_AR_PUSH_THREADS + tid;

  uint4 got_all[TOPK_AR_MAX_RANKS];
  if (tid < n_packs) {
    const int i0 = 2 * tid;
    const int i1 = i0 + 1;
    const uint32_t v0_u = topk_ar_escape_f32(__float_as_uint(sh_val[i0]));
    const uint32_t id0 = topk_ar_escape_id(sh_id[i0]);
    const uint32_t v1_u =
        (i1 < k) ? topk_ar_escape_f32(__float_as_uint(sh_val[i1])) : __float_as_uint(-FLT_MAX);
    const uint32_t id1 = (i1 < k) ? topk_ar_escape_id(sh_id[i1]) : 0xffffffffu;
    const uint4 own_v = make_uint4(v0_u, id0, v1_u, id1);
#pragma unroll
    for (int dst = 0; dst < TOPK_AR_MAX_RANKS; ++dst) {
      if (dst < world && dst != rank) {
        topk_ar_store_volatile(topk_ar_slot(peers.base[dst], epoch, rank, pack, world), own_v);
      }
    }
    got_all[rank] = own_v;
    unsigned int pending = ((1u << world) - 1u) & ~(1u << rank);
    const uint4 sentinel = make_uint4(TOPK_AR_SENTINEL_WORD, TOPK_AR_SENTINEL_WORD,
                                      TOPK_AR_SENTINEL_WORD, TOPK_AR_SENTINEL_WORD);
    while (pending != 0u) {
      unsigned int mask = pending;
      while (mask != 0u) {
        const int src = __ffs(static_cast<int>(mask)) - 1;
        mask &= mask - 1u;
        uint4 *s = topk_ar_slot(self_base, epoch, src, pack, world);
        const uint4 g = topk_ar_load_volatile(s);
        if (!topk_ar_has_sentinel(g)) {
          topk_ar_store_volatile(s, sentinel);
          got_all[src] = g;
          pending &= ~(1u << src);
        }
      }
    }
  }
  __syncthreads();

  if (tid < n_packs) {
    const int i0 = 2 * tid;
    const int i1 = i0 + 1;
    for (int src = 0; src < world; ++src) {
      const uint4 g = got_all[src];
      sh_val[src * k + i0] = __uint_as_float(g.x);
      sh_id[src * k + i0] = g.y;
      if (i1 < k) {
        sh_val[src * k + i1] = __uint_as_float(g.z);
        sh_id[src * k + i1] = g.w;
      }
    }
  }
  if (tid == 0) {
    st_volatile_u32(epochs + stripe, epoch ^ 1u);
  }
  __syncthreads();

  bitonic_sort_desc<TOPK_SORT_CAP>(sh_val, sh_id, world * k);

  float *row_dst = out_packed + static_cast<size_t>(row) * (2 * k);
  for (int i = tid; i < k; i += TOPK_THREADS) {
    row_dst[i] = sh_val[i];
    row_dst[k + i] = static_cast<float>(sh_id[i] == 0xffffffffu ? 0u : sh_id[i]);
  }
}

__global__ void __launch_bounds__(TOPK_THREADS)
    merge_radix_topk_kernel(const uint2 *__restrict__ part_in,
                            float *__restrict__ dst_out,
                            int rows,
                            int k,
                            int dst_world,
                            int dst_rank) {
  __shared__ float sh_val[TOPK_MERGE_CAP];
  __shared__ uint32_t sh_id[TOPK_MERGE_CAP];

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= rows) {
    return;
  }
  const int total = TOPK_RADIX_SPLITS * k;
  const uint2 *row_src = part_in + static_cast<size_t>(row) * total;
  for (int i = tid; i < total; i += TOPK_THREADS) {
    const uint2 p = row_src[i];
    sh_val[i] = __uint_as_float(p.x);
    sh_id[i] = p.y;
  }
  __syncthreads();
  bitonic_sort_desc<TOPK_MERGE_CAP>(sh_val, sh_id, total);

  // Zero non-owned rank slices inline so callers skip a separate cudaMemsetAsync before sum_all_reduce.
  float *row_dst = dst_out + static_cast<size_t>(row) * dst_world * (2 * k);
  const int stride = 2 * k;
  const int total_out = dst_world * stride;
  for (int i = tid; i < total_out; i += TOPK_THREADS) {
    const int r = i / stride;
    const int j = i - r * stride;
    if (r == dst_rank) {
      row_dst[i] = (j < k) ? sh_val[j]
                           : static_cast<float>(sh_id[j - k] == 0xffffffffu ? 0u : sh_id[j - k]);
    } else {
      row_dst[i] = 0.0f;
    }
  }
}

__global__ void __launch_bounds__(TOPK_THREADS)
    merge_packed_topk_kernel(const float *__restrict__ src_groups,
                             float *__restrict__ dst_out,
                             int rows,
                             int n_groups,
                             int k,
                             int dst_world,
                             int dst_rank) {
  __shared__ float sh_val[TOPK_SORT_CAP];
  __shared__ uint32_t sh_id[TOPK_SORT_CAP];

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= rows) {
    return;
  }
  const int total = n_groups * k;
  const float *row_src = src_groups + static_cast<size_t>(row) * n_groups * (2 * k);
  for (int i = tid; i < total; i += TOPK_THREADS) {
    const int g = i / k;
    const int j = i - g * k;
    const float v = row_src[g * (2 * k) + j];
    const float id_f = row_src[g * (2 * k) + k + j];
    sh_val[i] = v;
    sh_id[i] = (id_f >= 0.0f && isfinite(id_f)) ? static_cast<uint32_t>(id_f) : 0xffffffffu;
  }
  __syncthreads();
  bitonic_sort_desc<TOPK_SORT_CAP>(sh_val, sh_id, total);

  // Zero non-owned rank slices inline so callers skip a separate cudaMemsetAsync before sum_all_reduce.
  float *row_dst = dst_out + static_cast<size_t>(row) * dst_world * (2 * k);
  const int stride = 2 * k;
  const int total_out = dst_world * stride;
  for (int i = tid; i < total_out; i += TOPK_THREADS) {
    const int r = i / stride;
    const int j = i - r * stride;
    if (r == dst_rank) {
      row_dst[i] = (j < k) ? sh_val[j]
                           : static_cast<float>(sh_id[j - k] == 0xffffffffu ? 0u : sh_id[j - k]);
    } else {
      row_dst[i] = 0.0f;
    }
  }
}

template <typename T>
__global__ void __launch_bounds__(TOPK_THREADS)
    local_vocab_argmax_split_kernel(const T *__restrict__ logits,
                                    float *__restrict__ part_out,
                                    int rows,
                                    int local_vocab,
                                    uint32_t vocab_offset) {
  __shared__ float sh_val[TOPK_THREADS];
  __shared__ uint32_t sh_id[TOPK_THREADS];

  const int split = blockIdx.x;
  const int row = blockIdx.y;
  const int tid = threadIdx.x;
  if (row >= rows) {
    return;
  }
  const int chunk = (local_vocab + ARGMAX_SPLITS - 1) / ARGMAX_SPLITS;
  const int col_begin = split * chunk;
  const int col_end = (col_begin + chunk < local_vocab) ? (col_begin + chunk) : local_vocab;

  float best_v = -FLT_MAX;
  uint32_t best_id = vocab_offset;
  const auto consider = [&](float raw, int col) {
    const float v = sanitize_logit(raw);
    const uint32_t gid = vocab_offset + static_cast<uint32_t>(col);
    if (v > best_v || (v == best_v && gid < best_id)) {
      best_v = v;
      best_id = gid;
    }
  };
  const T *row_ptr = logits + static_cast<size_t>(row) * local_vocab;
  const bool aligned_u4 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;
  if constexpr (sizeof(T) == 2) {
    const int vec_begin = (col_begin + 7) & ~7;
    const int vec_end = col_end & ~7;
    if (aligned_u4 && vec_begin < vec_end) {
      if (col_begin + tid < vec_begin) {
        consider(to_f32(row_ptr[col_begin + tid]), col_begin + tid);
      }
      for (int col8 = vec_begin + tid * 8; col8 < vec_end; col8 += TOPK_THREADS * 8) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(row_ptr + col8));
        const T *el = reinterpret_cast<const T *>(&raw);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          consider(to_f32(el[e]), col8 + e);
        }
      }
      if (vec_end + tid < col_end) {
        consider(to_f32(row_ptr[vec_end + tid]), vec_end + tid);
      }
    } else {
      for (int col = col_begin + tid; col < col_end; col += TOPK_THREADS) {
        consider(to_f32(row_ptr[col]), col);
      }
    }
  } else {
    const int vec_begin = (col_begin + 3) & ~3;
    const int vec_end = col_end & ~3;
    if (aligned_u4 && vec_begin < vec_end) {
      if (col_begin + tid < vec_begin) {
        consider(to_f32(row_ptr[col_begin + tid]), col_begin + tid);
      }
      for (int col4 = vec_begin + tid * 4; col4 < vec_end; col4 += TOPK_THREADS * 4) {
        const float4 raw = __ldg(reinterpret_cast<const float4 *>(row_ptr + col4));
        consider(raw.x, col4 + 0);
        consider(raw.y, col4 + 1);
        consider(raw.z, col4 + 2);
        consider(raw.w, col4 + 3);
      }
      if (vec_end + tid < col_end) {
        consider(to_f32(row_ptr[vec_end + tid]), vec_end + tid);
      }
    } else {
      for (int col = col_begin + tid; col < col_end; col += TOPK_THREADS) {
        consider(to_f32(row_ptr[col]), col);
      }
    }
  }
  sh_val[tid] = best_v;
  sh_id[tid] = best_id;
  __syncthreads();

  for (int stride = TOPK_THREADS >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float ov = sh_val[tid + stride];
      const uint32_t oid = sh_id[tid + stride];
      if (ov > sh_val[tid] || (ov == sh_val[tid] && oid < sh_id[tid])) {
        sh_val[tid] = ov;
        sh_id[tid] = oid;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    float *dst = part_out + (static_cast<size_t>(row) * ARGMAX_SPLITS + split) * 2;
    dst[0] = sh_val[0];
    dst[1] = static_cast<float>(sh_id[0]);
  }
}

__global__ void reduce_argmax_splits_kernel(const float *__restrict__ part_in,
                                            float *__restrict__ rank_out,
                                            uint32_t *__restrict__ final_ids,
                                            int rows,
                                            int n_groups,
                                            int dst_world,
                                            int dst_rank) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= rows || tid >= 32) {
    return;
  }
  float best_v = -FLT_MAX;
  uint32_t best_id = 0xffffffffu;
  const float *src = part_in + static_cast<size_t>(row) * n_groups * 2;
  for (int g = tid; g < n_groups; g += 32) {
    const float v = src[g * 2];
    const uint32_t id = static_cast<uint32_t>(src[g * 2 + 1]);
    if (v > best_v || (v == best_v && id < best_id)) {
      best_v = v;
      best_id = id;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
    const uint32_t oid = __shfl_down_sync(0xffffffffu, best_id, off);
    if (ov > best_v || (ov == best_v && oid < best_id)) {
      best_v = ov;
      best_id = oid;
    }
  }
  if (final_ids != nullptr) {
    if (tid == 0) {
      final_ids[row] = best_id;
    }
  } else {
    best_v = __shfl_sync(0xffffffffu, best_v, 0);
    best_id = __shfl_sync(0xffffffffu, best_id, 0);
    float *row_dst = rank_out + static_cast<size_t>(row) * dst_world * 2;
    for (int i = tid; i < dst_world * 2; i += 32) {
      const int r = i >> 1;
      if (r == dst_rank) {
        row_dst[i] = (i & 1) == 0 ? best_v : static_cast<float>(best_id);
      } else {
        row_dst[i] = 0.0f;
      }
    }
  }
}

// Matches builtin_mtp::sample_ranked_sparse_row in double precision for exact stochastic MTP acceptance.
__global__ void sample_mtp_ranked_step_kernel(const float *__restrict__ ranked_packed,
                                              const float *__restrict__ row_params,
                                              const float *__restrict__ step_uniforms,
                                              uint32_t *__restrict__ out_next_tokens,
                                              uint32_t *__restrict__ out_all_drafts,
                                              uint32_t *__restrict__ out_cand_ids,
                                              float *__restrict__ out_cand_probs,
                                              int batch_size,
                                              int width,
                                              int n_predict,
                                              int step) {
  const int b = blockIdx.x;
  const int lane = threadIdx.x;
  if (b >= batch_size || lane >= 32) {
    return;
  }
  __shared__ uint32_t sh_ids[TOPK_MAX_K];
  __shared__ float sh_vals[TOPK_MAX_K];
  __shared__ float sh_probs[TOPK_MAX_K];
  __shared__ double sh_weights[TOPK_MAX_K];

  const float *row_in = ranked_packed + static_cast<size_t>(b) * (2 * width);
  for (int i = lane; i < width; i += 32) {
    sh_vals[i] = row_in[i];
    const float raw_id = row_in[width + i];
    sh_ids[i] = (raw_id >= 0.0f && isfinite(raw_id)) ? static_cast<uint32_t>(raw_id) : 0u;
    sh_probs[i] = 0.0f;
  }
  __syncwarp();

  if (lane == 0) {
    const float *rp = row_params + static_cast<size_t>(b) * 4;
    int active_k = static_cast<int>(rp[0]);
    if (active_k > width) {
      active_k = width;
    }
    const double inv_t = static_cast<double>(rp[1]);
    const float top_p = rp[2];
    const float min_p = rp[3];
    const float uniform = step_uniforms[b];

    uint32_t chosen = sh_ids[0];
    if (active_k <= 1 || !(inv_t > 0.0) || !isfinite(inv_t) || !isfinite(sh_vals[0])) {
      sh_probs[0] = 1.0f;
    } else {
      const double max_s = static_cast<double>(sh_vals[0]) * inv_t;
      double sum = 0.0;
      for (int r = 0; r < active_k; ++r) {
        double w = 0.0;
        if (isfinite(sh_vals[r])) {
          const double cand = exp(static_cast<double>(sh_vals[r]) * inv_t - max_s);
          if (cand > 0.0 && isfinite(cand)) {
            w = cand;
            sum += cand;
          }
        }
        sh_weights[r] = w;
      }
      if (!(sum > 0.0) || !isfinite(sum)) {
        sh_probs[0] = 1.0f;
      } else {
        if (top_p > 0.0f && top_p < 1.0f) {
          const double cutoff = static_cast<double>(top_p) * sum;
          double cum = 0.0;
          for (int r = 0; r < active_k; ++r) {
            if (r > 0 && cum >= cutoff) {
              sh_weights[r] = 0.0;
            } else {
              cum += sh_weights[r];
            }
          }
        }
        if (min_p > 0.0f && min_p < 1.0f) {
          const double floor_w = sh_weights[0] * static_cast<double>(min_p);
          for (int r = 1; r < active_k; ++r) {
            if (sh_weights[r] <= floor_w) {
              sh_weights[r] = 0.0;
            }
          }
        }
        double kept_sum = 0.0;
        for (int r = 0; r < active_k; ++r) {
          kept_sum += sh_weights[r];
        }
        if (!(kept_sum > 0.0) || !isfinite(kept_sum)) {
          sh_probs[0] = 1.0f;
        } else {
          float f32_sum = 0.0f;
          for (int r = 0; r < active_k; ++r) {
            if (sh_weights[r] > 0.0) {
              const float p = static_cast<float>(sh_weights[r] / kept_sum);
              if (p > 0.0f && isfinite(p)) {
                sh_probs[r] = p;
                f32_sum += p;
              }
            }
          }
          if (!(f32_sum > 0.0f) || !isfinite(f32_sum)) {
            for (int r = 0; r < active_k; ++r) {
              sh_probs[r] = 0.0f;
            }
            sh_probs[0] = 1.0f;
          } else {
            float total_f32 = 0.0f;
            for (int r = 0; r < active_k; ++r) {
              sh_probs[r] /= f32_sum;
              total_f32 += sh_probs[r];
            }
            const float u_clamped = fminf(fmaxf(uniform, 0.0f), MAX_SAMPLE_UNIFORM);
            const float target = u_clamped * total_f32;
            float cum_p = 0.0f;
            int chosen_slot = 0;
            for (int r = 0; r < active_k; ++r) {
              const float p = sh_probs[r];
              if (p <= 0.0f) {
                continue;
              }
              chosen_slot = r;
              cum_p += p;
              if (cum_p > target) {
                break;
              }
            }
            chosen = sh_ids[chosen_slot];
          }
        }
      }
    }
    out_next_tokens[b] = chosen;
    out_all_drafts[static_cast<size_t>(b) * n_predict + step] = chosen;
  }
  __syncwarp();

  const size_t cand_base = (static_cast<size_t>(b) * n_predict + step) * width;
  for (int i = lane; i < width; i += 32) {
    out_cand_ids[cand_base + i] = sh_ids[i];
    out_cand_probs[cand_base + i] = sh_probs[i];
  }
}

}  // namespace

extern "C" int32_t mistralrs_v100_ple_gather_q4(const long long *rows, int n_lookups,
                                                const unsigned long long *shard_ptrs,
                                                const long long *shard_starts, int n_shards,
                                                int head_dim, int codebook, float *out,
                                                int64_t stream) {
  if (head_dim % Q4_BLOCK != 0 || head_dim / Q4_BLOCK > Q4_MAX_ROW_BLOCKS ||
      (codebook != CODEBOOK_IQ4_NL && codebook != CODEBOOK_Q4_0)) {
    return cudaErrorInvalidValue;
  }
  if (n_lookups == 0) {
    return cudaSuccess;
  }
  ple_gather_q4_kernel<<<(n_lookups + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, WARPS_PER_BLOCK * 32, 0,
                         (cudaStream_t)stream>>>(rows, n_lookups, shard_ptrs, shard_starts, n_shards,
                                                 head_dim, codebook, out);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_ple_gather_fp8(
    const long long *rows, int n_lookups, const unsigned long long *shard_ptrs,
    const long long *shard_starts, int n_shards, int head_dim, float scale,
    void *out, int64_t stream) {
  if (n_lookups == 0) {
    return cudaSuccess;
  }
  const int lookups_per_block = WARPS_PER_BLOCK * LOOKUPS_PER_WARP;
  const int grid = (n_lookups + lookups_per_block - 1) / lookups_per_block;
  if (head_dim == FP8_HEAD_DIM_128 && (reinterpret_cast<uintptr_t>(out) & 15u) == 0) {
    ple_gather_fp8_128_kernel<<<grid, WARPS_PER_BLOCK * 32, 0, (cudaStream_t)stream>>>(
        rows, n_lookups, shard_ptrs, shard_starts, n_shards, scale, static_cast<__half *>(out));
  } else {
    ple_gather_fp8_kernel<<<grid, WARPS_PER_BLOCK * 32, 0, (cudaStream_t)stream>>>(
        rows, n_lookups, shard_ptrs, shard_starts, n_shards, head_dim, scale,
        static_cast<__half *>(out));
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_ple_overlay(const long long *rows, int n_lookups,
                                              const long long *overlay_rows, const float *values,
                                              int n_overlay, int head_dim, int dtype,
                                              const void *gathered, void *out, int64_t stream) {
  if (n_lookups == 0) {
    return cudaSuccess;
  }
  const int blocks = (n_lookups + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
  const int threads = WARPS_PER_BLOCK * 32;
  switch (dtype) {
    case DTYPE_F16:
      ple_overlay_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
          rows, n_lookups, overlay_rows, values, n_overlay, head_dim,
          static_cast<const __half *>(gathered), static_cast<__half *>(out));
      break;
    case DTYPE_BF16:
      ple_overlay_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
          rows, n_lookups, overlay_rows, values, n_overlay, head_dim,
          static_cast<const __nv_bfloat16 *>(gathered), static_cast<__nv_bfloat16 *>(out));
      break;
    case DTYPE_F32:
      ple_overlay_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
          rows, n_lookups, overlay_rows, values, n_overlay, head_dim,
          static_cast<const float *>(gathered), static_cast<float *>(out));
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_ple_hash_ring(
    const uint32_t *tokens, const int *tok_seq, const int *tok_local, const int *seq_start,
    const int *seq_len, int n_tokens, int n_seqs, int q_len, float *hist_meta,
    const uint32_t *slots, int context_len, int is_verify, const void *params,
    long long *rows_out, int64_t stream) {
  if (n_tokens <= 0) {
    return cudaSuccess;
  }
  const PleTokensLayout l{tok_seq, tok_local, seq_start, seq_len, n_tokens, n_seqs, q_len};
  const PleHashParams p = *static_cast<const PleHashParams *>(params);
  const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
  (void)context_len;
  ple_hash_ring_kernel<<<(n_tokens + 255) / 256, 256, 0, custream>>>(
      tokens, l, hist_meta, slots, p, rows_out);
  if (n_seqs > 0) {
    ple_hist_ring_stage_kernel<<<(n_seqs + 127) / 128, 128, 0, custream>>>(
        tokens, l, hist_meta, slots, is_verify);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_ple_gate_stats(
    const void *key_local, const void *hidden_states, const void *value_local,
    const float *w_key_local, const float *w_query_local, float *stats_out,
    int n_tokens, int hc, int hidden_total, int hidden_local, int col_offset,
    int dtype, int64_t stream) {
  if (n_tokens <= 0) {
    return cudaSuccess;
  }
  if (hc <= 0 || hc > PLE_MAX_HC) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
  switch (dtype) {
    case DTYPE_F16:
      ple_gate_stats_kernel<<<n_tokens, PLE_GATE_THREADS, 0, custream>>>(
          static_cast<const __half *>(key_local), static_cast<const __half *>(hidden_states),
          static_cast<const __half *>(value_local), w_key_local, w_query_local, stats_out, hc,
          hidden_total, hidden_local, col_offset);
      break;
    case DTYPE_BF16:
      ple_gate_stats_kernel<<<n_tokens, PLE_GATE_THREADS, 0, custream>>>(
          static_cast<const __nv_bfloat16 *>(key_local),
          static_cast<const __nv_bfloat16 *>(hidden_states),
          static_cast<const __nv_bfloat16 *>(value_local), w_key_local, w_query_local, stats_out,
          hc, hidden_total, hidden_local, col_offset);
      break;
    case DTYPE_F32:
      ple_gate_stats_kernel<<<n_tokens, PLE_GATE_THREADS, 0, custream>>>(
          static_cast<const float *>(key_local), static_cast<const float *>(hidden_states),
          static_cast<const float *>(value_local), w_key_local, w_query_local, stats_out, hc,
          hidden_total, hidden_local, col_offset);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_ple_fused_gate_conv_ring(
    const float *stats, const void *value_local, const void *residual,
    const float *w_conv_local, const void *conv_weight_local, void *conv_ring,
    float *hist_meta, const uint32_t *slots, void *out_buf, int n_seqs, int q_len,
    int hc, int hidden_total, int hidden_local, int kernel_size, int dilation,
    float eps, int add_residual_inline, int advance_head, int dtype, int64_t stream) {
  if (n_seqs <= 0 || q_len <= 0) {
    return cudaSuccess;
  }
  if (q_len > 16) {
    return cudaErrorInvalidValue;
  }
  const int local_channels = hc * hidden_local;
  const dim3 grid(n_seqs, (local_channels + PLE_FUSED_CH_TILE - 1) / PLE_FUSED_CH_TILE);
  const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
  switch (dtype) {
    case DTYPE_F16:
      ple_fused_gate_conv_ring_kernel<<<grid, PLE_FUSED_CH_TILE, 0, custream>>>(
          stats, static_cast<const __half *>(value_local), static_cast<const __half *>(residual),
          w_conv_local, static_cast<const __half *>(conv_weight_local),
          static_cast<__half *>(conv_ring), hist_meta, slots, static_cast<__half *>(out_buf),
          n_seqs, q_len, hc, hidden_total, hidden_local, kernel_size, dilation, eps,
          add_residual_inline);
      break;
    case DTYPE_BF16:
      ple_fused_gate_conv_ring_kernel<<<grid, PLE_FUSED_CH_TILE, 0, custream>>>(
          stats, static_cast<const __nv_bfloat16 *>(value_local),
          static_cast<const __nv_bfloat16 *>(residual), w_conv_local,
          static_cast<const __nv_bfloat16 *>(conv_weight_local),
          static_cast<__nv_bfloat16 *>(conv_ring), hist_meta, slots,
          static_cast<__nv_bfloat16 *>(out_buf), n_seqs, q_len, hc, hidden_total, hidden_local,
          kernel_size, dilation, eps, add_residual_inline);
      break;
    case DTYPE_F32:
      ple_fused_gate_conv_ring_kernel<<<grid, PLE_FUSED_CH_TILE, 0, custream>>>(
          stats, static_cast<const float *>(value_local), static_cast<const float *>(residual),
          w_conv_local, static_cast<const float *>(conv_weight_local),
          static_cast<float *>(conv_ring), hist_meta, slots, static_cast<float *>(out_buf),
          n_seqs, q_len, hc, hidden_total, hidden_local, kernel_size, dilation, eps,
          add_residual_inline);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  if (advance_head != 0) {
    const PleTokensLayout l{nullptr, nullptr, nullptr, nullptr, n_seqs * q_len, n_seqs, q_len};
    ple_ring_advance_from_layout_kernel<<<(n_seqs + 127) / 128, 128, 0, custream>>>(
        hist_meta, slots, l);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_ple_prefill_gate_conv_ring(
    const float *stats, const void *value_local, const void *residual,
    const float *w_conv_local, const void *conv_weight_local, void *gated_scratch,
    void *normed_scratch, void *conv_ring, float *hist_meta, const uint32_t *slots,
    void *out_buf, const int *tok_seq, const int *tok_local, const int *seq_start,
    const int *seq_len, int n_tokens, int n_seqs, int q_len, int hc, int hidden_total,
    int hidden_local, int kernel_size, int dilation, int state_len, float eps,
    int add_residual_inline, int dtype, int64_t stream) {
  if (n_tokens <= 0) {
    return cudaSuccess;
  }
  const PleTokensLayout l{tok_seq, tok_local, seq_start, seq_len, n_tokens, n_seqs, q_len};
  const int local_channels = hc * hidden_local;
  const size_t total = static_cast<size_t>(n_tokens) * local_channels;
  const int conv_blocks = static_cast<int>((total + 255) / 256);
  const int upd_blocks = static_cast<int>((static_cast<size_t>(n_seqs) * local_channels + 255) / 256);
  const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
  switch (dtype) {
    case DTYPE_F16:
      ple_gate_local_kernel<<<n_tokens, 256, 0, custream>>>(
          stats, static_cast<const __half *>(value_local), w_conv_local,
          static_cast<__half *>(gated_scratch), static_cast<__half *>(normed_scratch), hc,
          hidden_total, hidden_local, eps);
      ple_conv_prefill_ring_kernel<<<conv_blocks, 256, 0, custream>>>(
          static_cast<const __half *>(normed_scratch), static_cast<const __half *>(gated_scratch),
          static_cast<const __half *>(residual), static_cast<const __half *>(conv_weight_local),
          static_cast<const __half *>(conv_ring), hist_meta, slots, static_cast<__half *>(out_buf),
          l, local_channels, kernel_size, dilation, state_len, add_residual_inline);
      if (n_seqs > 0) {
        ple_conv_ring_prefill_update_kernel<<<upd_blocks, 256, 0, custream>>>(
            static_cast<const __half *>(normed_scratch), static_cast<__half *>(conv_ring),
            hist_meta, slots, l, local_channels);
      }
      break;
    case DTYPE_BF16:
      ple_gate_local_kernel<<<n_tokens, 256, 0, custream>>>(
          stats, static_cast<const __nv_bfloat16 *>(value_local), w_conv_local,
          static_cast<__nv_bfloat16 *>(gated_scratch),
          static_cast<__nv_bfloat16 *>(normed_scratch), hc, hidden_total, hidden_local, eps);
      ple_conv_prefill_ring_kernel<<<conv_blocks, 256, 0, custream>>>(
          static_cast<const __nv_bfloat16 *>(normed_scratch),
          static_cast<const __nv_bfloat16 *>(gated_scratch),
          static_cast<const __nv_bfloat16 *>(residual),
          static_cast<const __nv_bfloat16 *>(conv_weight_local),
          static_cast<const __nv_bfloat16 *>(conv_ring), hist_meta, slots,
          static_cast<__nv_bfloat16 *>(out_buf), l, local_channels, kernel_size, dilation,
          state_len, add_residual_inline);
      if (n_seqs > 0) {
        ple_conv_ring_prefill_update_kernel<<<upd_blocks, 256, 0, custream>>>(
            static_cast<const __nv_bfloat16 *>(normed_scratch),
            static_cast<__nv_bfloat16 *>(conv_ring), hist_meta, slots, l, local_channels);
      }
      break;
    case DTYPE_F32:
      ple_gate_local_kernel<<<n_tokens, 256, 0, custream>>>(
          stats, static_cast<const float *>(value_local), w_conv_local,
          static_cast<float *>(gated_scratch), static_cast<float *>(normed_scratch), hc,
          hidden_total, hidden_local, eps);
      ple_conv_prefill_ring_kernel<<<conv_blocks, 256, 0, custream>>>(
          static_cast<const float *>(normed_scratch), static_cast<const float *>(gated_scratch),
          static_cast<const float *>(residual), static_cast<const float *>(conv_weight_local),
          static_cast<const float *>(conv_ring), hist_meta, slots, static_cast<float *>(out_buf),
          l, local_channels, kernel_size, dilation, state_len, add_residual_inline);
      if (n_seqs > 0) {
        ple_conv_ring_prefill_update_kernel<<<upd_blocks, 256, 0, custream>>>(
            static_cast<const float *>(normed_scratch), static_cast<float *>(conv_ring), hist_meta,
            slots, l, local_channels);
      }
      break;
    default:
      return cudaErrorInvalidValue;
  }
  if (n_seqs > 0) {
    ple_ring_advance_from_layout_kernel<<<(n_seqs + 127) / 128, 128, 0, custream>>>(
        hist_meta, slots, l);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_ple_scatter_add_residual(
    const void *residual, const void *gathered_deltas, void *out, int n_tokens,
    int world_size, int hc, int hidden_local, int dtype, int64_t stream) {
  if (n_tokens <= 0) {
    return cudaSuccess;
  }
  const size_t total = static_cast<size_t>(n_tokens) * hc * world_size * hidden_local;
  const int blocks = static_cast<int>((total + 255) / 256);
  const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
  switch (dtype) {
    case DTYPE_F16:
      ple_scatter_add_residual_kernel<<<blocks, 256, 0, custream>>>(
          static_cast<const __half *>(residual), static_cast<const __half *>(gathered_deltas),
          static_cast<__half *>(out), n_tokens, world_size, hc, hidden_local);
      break;
    case DTYPE_BF16:
      ple_scatter_add_residual_kernel<<<blocks, 256, 0, custream>>>(
          static_cast<const __nv_bfloat16 *>(residual),
          static_cast<const __nv_bfloat16 *>(gathered_deltas),
          static_cast<__nv_bfloat16 *>(out), n_tokens, world_size, hc, hidden_local);
      break;
    case DTYPE_F32:
      ple_scatter_add_residual_kernel<<<blocks, 256, 0, custream>>>(
          static_cast<const float *>(residual), static_cast<const float *>(gathered_deltas),
          static_cast<float *>(out), n_tokens, world_size, hc, hidden_local);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_gdn_fast_ring_step(
    const void *mixed_qkv, const void *conv_weight, void *conv_ring, void *convolved_out,
    float *o_tmp, const void *b_gate, const void *a_gate, const float *a_log,
    const float *dt_bias, const void *z_gate, const void *norm_weight, float *rec_ring,
    const uint32_t *ring_cursor, const int32_t *slot_indices, void *out, int batch_size,
    int rows, int conv_dim, int conv_width, int num_k_heads, int num_v_heads,
    int ring_lanes, int tiled_v_heads, int sigmoid_gate, int fp16_ring, float rms_eps,
    int64_t qkv_stride_b, int64_t qkv_stride_s, int64_t b_stride_b, int64_t b_stride_s,
    int64_t a_stride_b, int64_t a_stride_s, int64_t z_stride_b, int64_t z_stride_s,
    int dtype, int64_t stream) {
  if (batch_size <= 0 || rows <= 0) {
    return cudaSuccess;
  }
  if (rows > GDN_MAX_ROWS || conv_width > GDN_MAX_CONV_WIDTH || ring_lanes <= 0) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
  const dim3 conv_grid((conv_dim + GDN_CONV_THREADS - 1) / GDN_CONV_THREADS, batch_size);
  const dim3 rec_grid(num_v_heads, batch_size, GDN_V_SPLITS);
  const dim3 norm_grid(num_v_heads, batch_size * rows);
  switch (dtype) {
    case DTYPE_F16:
      gdn_fast_ring_conv_kernel<<<conv_grid, GDN_CONV_THREADS, 0, custream>>>(
          static_cast<const __half *>(mixed_qkv), static_cast<const __half *>(conv_weight),
          static_cast<__half *>(conv_ring), ring_cursor, slot_indices,
          static_cast<__half *>(convolved_out), batch_size, rows, conv_dim, conv_width, ring_lanes,
          qkv_stride_b, qkv_stride_s);
      if (fp16_ring != 0) {
        gdn_fast_ring_recurrence_vsplit_kernel<__half, true>
            <<<rec_grid, GDN_VSPLIT_THREADS, 0, custream>>>(
                static_cast<const __half *>(convolved_out), static_cast<const __half *>(b_gate),
                static_cast<const __half *>(a_gate), a_log, dt_bias, rec_ring, ring_cursor,
                slot_indices, o_tmp, batch_size, rows, num_k_heads, num_v_heads, ring_lanes,
                tiled_v_heads, b_stride_b, b_stride_s, a_stride_b, a_stride_s);
      } else {
        gdn_fast_ring_recurrence_vsplit_kernel<__half, false>
            <<<rec_grid, GDN_VSPLIT_THREADS, 0, custream>>>(
                static_cast<const __half *>(convolved_out), static_cast<const __half *>(b_gate),
                static_cast<const __half *>(a_gate), a_log, dt_bias, rec_ring, ring_cursor,
                slot_indices, o_tmp, batch_size, rows, num_k_heads, num_v_heads, ring_lanes,
                tiled_v_heads, b_stride_b, b_stride_s, a_stride_b, a_stride_s);
      }
      gdn_fast_ring_norm_gate_kernel<<<norm_grid, GDN_DIM, 0, custream>>>(
          o_tmp, static_cast<const __half *>(z_gate), static_cast<const __half *>(norm_weight),
          slot_indices, static_cast<__half *>(out), batch_size, rows, num_v_heads, sigmoid_gate,
          rms_eps, z_stride_b, z_stride_s);
      break;
    case DTYPE_BF16:
      gdn_fast_ring_conv_kernel<<<conv_grid, GDN_CONV_THREADS, 0, custream>>>(
          static_cast<const __nv_bfloat16 *>(mixed_qkv),
          static_cast<const __nv_bfloat16 *>(conv_weight),
          static_cast<__nv_bfloat16 *>(conv_ring), ring_cursor, slot_indices,
          static_cast<__nv_bfloat16 *>(convolved_out), batch_size, rows, conv_dim, conv_width,
          ring_lanes, qkv_stride_b, qkv_stride_s);
      if (fp16_ring != 0) {
        gdn_fast_ring_recurrence_vsplit_kernel<__nv_bfloat16, true>
            <<<rec_grid, GDN_VSPLIT_THREADS, 0, custream>>>(
                static_cast<const __nv_bfloat16 *>(convolved_out),
                static_cast<const __nv_bfloat16 *>(b_gate),
                static_cast<const __nv_bfloat16 *>(a_gate), a_log, dt_bias, rec_ring, ring_cursor,
                slot_indices, o_tmp, batch_size, rows, num_k_heads, num_v_heads, ring_lanes,
                tiled_v_heads, b_stride_b, b_stride_s, a_stride_b, a_stride_s);
      } else {
        gdn_fast_ring_recurrence_vsplit_kernel<__nv_bfloat16, false>
            <<<rec_grid, GDN_VSPLIT_THREADS, 0, custream>>>(
                static_cast<const __nv_bfloat16 *>(convolved_out),
                static_cast<const __nv_bfloat16 *>(b_gate),
                static_cast<const __nv_bfloat16 *>(a_gate), a_log, dt_bias, rec_ring, ring_cursor,
                slot_indices, o_tmp, batch_size, rows, num_k_heads, num_v_heads, ring_lanes,
                tiled_v_heads, b_stride_b, b_stride_s, a_stride_b, a_stride_s);
      }
      gdn_fast_ring_norm_gate_kernel<<<norm_grid, GDN_DIM, 0, custream>>>(
          o_tmp, static_cast<const __nv_bfloat16 *>(z_gate),
          static_cast<const __nv_bfloat16 *>(norm_weight), slot_indices,
          static_cast<__nv_bfloat16 *>(out), batch_size, rows, num_v_heads, sigmoid_gate, rms_eps,
          z_stride_b, z_stride_s);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

template <typename T, bool FP16_RING, bool ZERO_SNAP>
static cudaError_t dispatch_gdn_fused(
    const T *mixed_qkv, const T *conv_weight, T *conv_ring, const T *b_gate, const T *a_gate,
    const float *a_log, const float *dt_bias, const T *z_gate, const T *norm_weight,
    float *rec_ring, const uint32_t *ring_cursor, const int32_t *slot_indices, T *out,
    T *saved_k, T *saved_v, float *saved_gb, float *l2_sum_sq, uint32_t *l2_arrived,
    uint32_t *l2_epoch, int batch_size, int rows, int conv_dim, int conv_width, int num_k_heads,
    int num_v_heads, int ring_lanes, int stash_max_rows, int tiled_v_heads, int sigmoid_gate,
    float rms_eps, int64_t qkv_stride_b, int64_t qkv_stride_s, int64_t b_stride_b,
    int64_t b_stride_s, int64_t a_stride_b, int64_t a_stride_s, int64_t z_stride_b,
    int64_t z_stride_s, cudaStream_t custream) {
  if (num_v_heads >= GDN_FUSED_V4_MIN_HEADS) {
    const dim3 grid(GDN_FUSED_V_SPLITS_4, num_v_heads, batch_size);
    gdn_conv_rec_norm_gate_fused_kernel<T, FP16_RING, GDN_FUSED_V_SPLITS_4, ZERO_SNAP,
                                        GDN_FUSED_V4_MIN_BLOCKS>
        <<<grid, GDN_VSPLIT_THREADS, 0, custream>>>(
            mixed_qkv, conv_weight, conv_ring, b_gate, a_gate, a_log, dt_bias, z_gate, norm_weight,
            rec_ring, ring_cursor, slot_indices, out, saved_k, saved_v, saved_gb, l2_sum_sq,
            l2_arrived, l2_epoch, batch_size, rows, conv_dim, conv_width, num_k_heads, num_v_heads,
            ring_lanes, stash_max_rows, tiled_v_heads, sigmoid_gate, rms_eps, qkv_stride_b,
            qkv_stride_s, b_stride_b, b_stride_s, a_stride_b, a_stride_s, z_stride_b, z_stride_s);
  } else {
    const dim3 grid(GDN_FUSED_V_SPLITS_8, num_v_heads, batch_size);
    gdn_conv_rec_norm_gate_fused_kernel<T, FP16_RING, GDN_FUSED_V_SPLITS_8, ZERO_SNAP,
                                        GDN_FUSED_V8_MIN_BLOCKS>
        <<<grid, GDN_VSPLIT_THREADS, 0, custream>>>(
            mixed_qkv, conv_weight, conv_ring, b_gate, a_gate, a_log, dt_bias, z_gate, norm_weight,
            rec_ring, ring_cursor, slot_indices, out, saved_k, saved_v, saved_gb, l2_sum_sq,
            l2_arrived, l2_epoch, batch_size, rows, conv_dim, conv_width, num_k_heads, num_v_heads,
            ring_lanes, stash_max_rows, tiled_v_heads, sigmoid_gate, rms_eps, qkv_stride_b,
            qkv_stride_s, b_stride_b, b_stride_s, a_stride_b, a_stride_s, z_stride_b, z_stride_s);
  }
  return cudaGetLastError();
}

template <typename T>
static cudaError_t dispatch_gdn_fused_typed(
    const T *mixed_qkv, const T *conv_weight, T *conv_ring, const T *b_gate, const T *a_gate,
    const float *a_log, const float *dt_bias, const T *z_gate, const T *norm_weight,
    float *rec_ring, const uint32_t *ring_cursor, const int32_t *slot_indices, T *out,
    T *saved_k, T *saved_v, float *saved_gb, float *l2_sum_sq, uint32_t *l2_arrived,
    uint32_t *l2_epoch, int batch_size, int rows, int conv_dim, int conv_width, int num_k_heads,
    int num_v_heads, int ring_lanes, int stash_max_rows, int tiled_v_heads, int sigmoid_gate,
    int fp16_ring, int zero_snap, float rms_eps, int64_t qkv_stride_b, int64_t qkv_stride_s,
    int64_t b_stride_b, int64_t b_stride_s, int64_t a_stride_b, int64_t a_stride_s,
    int64_t z_stride_b, int64_t z_stride_s, cudaStream_t custream) {
  if (fp16_ring != 0) {
    if (zero_snap != 0) {
      return dispatch_gdn_fused<T, true, true>(
          mixed_qkv, conv_weight, conv_ring, b_gate, a_gate, a_log, dt_bias, z_gate, norm_weight,
          rec_ring, ring_cursor, slot_indices, out, saved_k, saved_v, saved_gb, l2_sum_sq,
          l2_arrived, l2_epoch, batch_size, rows, conv_dim, conv_width, num_k_heads, num_v_heads,
          ring_lanes, stash_max_rows, tiled_v_heads, sigmoid_gate, rms_eps, qkv_stride_b,
          qkv_stride_s, b_stride_b, b_stride_s, a_stride_b, a_stride_s, z_stride_b, z_stride_s,
          custream);
    }
    return dispatch_gdn_fused<T, true, false>(
        mixed_qkv, conv_weight, conv_ring, b_gate, a_gate, a_log, dt_bias, z_gate, norm_weight,
        rec_ring, ring_cursor, slot_indices, out, saved_k, saved_v, saved_gb, l2_sum_sq,
        l2_arrived, l2_epoch, batch_size, rows, conv_dim, conv_width, num_k_heads, num_v_heads,
        ring_lanes, stash_max_rows, tiled_v_heads, sigmoid_gate, rms_eps, qkv_stride_b,
        qkv_stride_s, b_stride_b, b_stride_s, a_stride_b, a_stride_s, z_stride_b, z_stride_s,
        custream);
  }
  if (zero_snap != 0) {
    return dispatch_gdn_fused<T, false, true>(
        mixed_qkv, conv_weight, conv_ring, b_gate, a_gate, a_log, dt_bias, z_gate, norm_weight,
        rec_ring, ring_cursor, slot_indices, out, saved_k, saved_v, saved_gb, l2_sum_sq,
        l2_arrived, l2_epoch, batch_size, rows, conv_dim, conv_width, num_k_heads, num_v_heads,
        ring_lanes, stash_max_rows, tiled_v_heads, sigmoid_gate, rms_eps, qkv_stride_b,
        qkv_stride_s, b_stride_b, b_stride_s, a_stride_b, a_stride_s, z_stride_b, z_stride_s,
        custream);
  }
  return dispatch_gdn_fused<T, false, false>(
      mixed_qkv, conv_weight, conv_ring, b_gate, a_gate, a_log, dt_bias, z_gate, norm_weight,
      rec_ring, ring_cursor, slot_indices, out, saved_k, saved_v, saved_gb, l2_sum_sq, l2_arrived,
      l2_epoch, batch_size, rows, conv_dim, conv_width, num_k_heads, num_v_heads, ring_lanes,
      stash_max_rows, tiled_v_heads, sigmoid_gate, rms_eps, qkv_stride_b, qkv_stride_s, b_stride_b,
      b_stride_s, a_stride_b, a_stride_s, z_stride_b, z_stride_s, custream);
}

extern "C" int32_t mistralrs_v100_gdn_fast_ring_step_fused(
    const void *mixed_qkv, const void *conv_weight, void *conv_ring, const void *b_gate,
    const void *a_gate, const float *a_log, const float *dt_bias, const void *z_gate,
    const void *norm_weight, float *rec_ring, const uint32_t *ring_cursor,
    const int32_t *slot_indices, void *out, void *saved_k, void *saved_v, float *saved_gb,
    float *l2_sum_sq, uint32_t *l2_arrived, uint32_t *l2_epoch, int batch_size, int rows,
    int conv_dim, int conv_width, int num_k_heads, int num_v_heads, int ring_lanes,
    int stash_max_rows, int tiled_v_heads, int sigmoid_gate, int fp16_ring, int zero_snap,
    float rms_eps, int64_t qkv_stride_b, int64_t qkv_stride_s, int64_t b_stride_b,
    int64_t b_stride_s, int64_t a_stride_b, int64_t a_stride_s, int64_t z_stride_b,
    int64_t z_stride_s, int dtype, int64_t stream) {
  if (batch_size <= 0 || rows <= 0) {
    return cudaSuccess;
  }
  if (rows > GDN_MAX_ROWS || conv_width <= 0 || conv_width > GDN_MAX_CONV_WIDTH ||
      ring_lanes <= rows || num_k_heads <= 0 || num_v_heads <= 0 ||
      batch_size * num_v_heads > GDN_L2_SYNC_MAX_HEADS || l2_sum_sq == nullptr ||
      l2_arrived == nullptr || l2_epoch == nullptr) {
    return cudaErrorInvalidValue;
  }
  const int use_zero_snap = (zero_snap != 0 && rows > 1 && saved_k != nullptr &&
                             saved_v != nullptr && saved_gb != nullptr && stash_max_rows >= rows)
                                ? 1
                                : 0;
  const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
  switch (dtype) {
    case DTYPE_F16:
      return dispatch_gdn_fused_typed<__half>(
          static_cast<const __half *>(mixed_qkv), static_cast<const __half *>(conv_weight),
          static_cast<__half *>(conv_ring), static_cast<const __half *>(b_gate),
          static_cast<const __half *>(a_gate), a_log, dt_bias, static_cast<const __half *>(z_gate),
          static_cast<const __half *>(norm_weight), rec_ring, ring_cursor, slot_indices,
          static_cast<__half *>(out), static_cast<__half *>(saved_k),
          static_cast<__half *>(saved_v), saved_gb, l2_sum_sq, l2_arrived, l2_epoch, batch_size,
          rows, conv_dim, conv_width, num_k_heads, num_v_heads, ring_lanes, stash_max_rows,
          tiled_v_heads, sigmoid_gate, fp16_ring, use_zero_snap, rms_eps, qkv_stride_b,
          qkv_stride_s, b_stride_b, b_stride_s, a_stride_b, a_stride_s, z_stride_b, z_stride_s,
          custream);
    case DTYPE_BF16:
      return dispatch_gdn_fused_typed<__nv_bfloat16>(
          static_cast<const __nv_bfloat16 *>(mixed_qkv),
          static_cast<const __nv_bfloat16 *>(conv_weight),
          static_cast<__nv_bfloat16 *>(conv_ring), static_cast<const __nv_bfloat16 *>(b_gate),
          static_cast<const __nv_bfloat16 *>(a_gate), a_log, dt_bias,
          static_cast<const __nv_bfloat16 *>(z_gate),
          static_cast<const __nv_bfloat16 *>(norm_weight), rec_ring, ring_cursor, slot_indices,
          static_cast<__nv_bfloat16 *>(out), static_cast<__nv_bfloat16 *>(saved_k),
          static_cast<__nv_bfloat16 *>(saved_v), saved_gb, l2_sum_sq, l2_arrived, l2_epoch,
          batch_size, rows, conv_dim, conv_width, num_k_heads, num_v_heads, ring_lanes,
          stash_max_rows, tiled_v_heads, sigmoid_gate, fp16_ring, use_zero_snap, rms_eps,
          qkv_stride_b, qkv_stride_s, b_stride_b, b_stride_s, a_stride_b, a_stride_s, z_stride_b,
          z_stride_s, custream);
    default:
      return cudaErrorInvalidValue;
  }
}

extern "C" int32_t mistralrs_v100_gdn_fast_ring_replay_batch_inline(
    const void *layers_desc, int num_layers, int max_v_heads, const uint32_t *ring_cursor,
    int ring_lanes, const uint32_t *host_slots, const uint32_t *host_keep_rows, int n_rows,
    uint32_t written_rows, int fp16_ring, int dtype, int64_t stream) {
  if (num_layers <= 0 || n_rows <= 0) {
    return cudaSuccess;
  }
  if (layers_desc == nullptr || ring_cursor == nullptr || host_slots == nullptr ||
      host_keep_rows == nullptr || n_rows > SPEC_CURSORS_INLINE_MAX || max_v_heads <= 0 ||
      ring_lanes <= 0) {
    return cudaErrorInvalidValue;
  }
  SpecCursorsInline args{};
  uint32_t *dst_slots = reinterpret_cast<uint32_t *>(args.slots);
  uint32_t *dst_keep = reinterpret_cast<uint32_t *>(args.keep_rows);
  for (int i = 0; i < n_rows; ++i) {
    dst_slots[i] = host_slots[i];
    dst_keep[i] = host_keep_rows[i];
  }
  const dim3 grid(max_v_heads, GDN_V_SPLITS, n_rows * num_layers);
  const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
  const auto *desc = static_cast<const GdnReplayLayerDesc *>(layers_desc);
  switch (dtype) {
    case DTYPE_F16:
      if (fp16_ring != 0) {
        gdn_fast_ring_replay_batch_inline_kernel<__half, true>
            <<<grid, GDN_VSPLIT_THREADS, 0, custream>>>(
                desc, num_layers, ring_cursor, ring_lanes, args, n_rows, written_rows);
      } else {
        gdn_fast_ring_replay_batch_inline_kernel<__half, false>
            <<<grid, GDN_VSPLIT_THREADS, 0, custream>>>(
                desc, num_layers, ring_cursor, ring_lanes, args, n_rows, written_rows);
      }
      break;
    case DTYPE_BF16:
      if (fp16_ring != 0) {
        gdn_fast_ring_replay_batch_inline_kernel<__nv_bfloat16, true>
            <<<grid, GDN_VSPLIT_THREADS, 0, custream>>>(
                desc, num_layers, ring_cursor, ring_lanes, args, n_rows, written_rows);
      } else {
        gdn_fast_ring_replay_batch_inline_kernel<__nv_bfloat16, false>
            <<<grid, GDN_VSPLIT_THREADS, 0, custream>>>(
                desc, num_layers, ring_cursor, ring_lanes, args, n_rows, written_rows);
      }
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_gdn_fast_ring_replay_batch_device(
    const void *layers_desc, int num_layers, int max_v_heads, const uint32_t *ring_cursor,
    int ring_lanes, const uint32_t *slots, const uint32_t *keep_rows, int n_rows,
    uint32_t written_rows, int fp16_ring, int dtype, int64_t stream) {
  if (num_layers <= 0 || n_rows <= 0) {
    return cudaSuccess;
  }
  if (layers_desc == nullptr || ring_cursor == nullptr || slots == nullptr ||
      keep_rows == nullptr || max_v_heads <= 0 || ring_lanes <= 0) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid(max_v_heads, GDN_V_SPLITS, n_rows * num_layers);
  const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
  const auto *desc = static_cast<const GdnReplayLayerDesc *>(layers_desc);
  switch (dtype) {
    case DTYPE_F16:
      if (fp16_ring != 0) {
        gdn_fast_ring_replay_batch_device_kernel<__half, true>
            <<<grid, GDN_VSPLIT_THREADS, 0, custream>>>(
                desc, num_layers, ring_cursor, ring_lanes, slots, keep_rows, n_rows, written_rows);
      } else {
        gdn_fast_ring_replay_batch_device_kernel<__half, false>
            <<<grid, GDN_VSPLIT_THREADS, 0, custream>>>(
                desc, num_layers, ring_cursor, ring_lanes, slots, keep_rows, n_rows, written_rows);
      }
      break;
    case DTYPE_BF16:
      if (fp16_ring != 0) {
        gdn_fast_ring_replay_batch_device_kernel<__nv_bfloat16, true>
            <<<grid, GDN_VSPLIT_THREADS, 0, custream>>>(
                desc, num_layers, ring_cursor, ring_lanes, slots, keep_rows, n_rows, written_rows);
      } else {
        gdn_fast_ring_replay_batch_device_kernel<__nv_bfloat16, false>
            <<<grid, GDN_VSPLIT_THREADS, 0, custream>>>(
                desc, num_layers, ring_cursor, ring_lanes, slots, keep_rows, n_rows, written_rows);
      }
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_gdn_fast_ring_sync(
    void *pool_conv, void *conv_ring, float *pool_rec, float *rec_ring,
    const uint32_t *ring_cursor, const uint32_t *slots, int n_slots, int conv_elems,
    size_t rec_elems, int ring_lanes, int to_pool, int fp16_ring, int conv_dtype, int64_t stream) {
  if (n_slots <= 0) {
    return cudaSuccess;
  }
  const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
  const dim3 conv_grid((conv_elems + 255) / 256, n_slots);
  switch (conv_dtype) {
    case DTYPE_F16:
      gdn_fast_ring_sync_conv_kernel<<<conv_grid, 256, 0, custream>>>(
          static_cast<__half *>(pool_conv), static_cast<__half *>(conv_ring), ring_cursor, slots,
          n_slots, conv_elems, ring_lanes, to_pool);
      break;
    case DTYPE_BF16:
      gdn_fast_ring_sync_conv_kernel<<<conv_grid, 256, 0, custream>>>(
          static_cast<__nv_bfloat16 *>(pool_conv), static_cast<__nv_bfloat16 *>(conv_ring),
          ring_cursor, slots, n_slots, conv_elems, ring_lanes, to_pool);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  if ((rec_elems & static_cast<size_t>(GDN_DIM * GDN_DIM - 1)) == 0u) {
    const size_t rec_pairs = rec_elems >> 1;
    const dim3 rec_grid(static_cast<unsigned int>((rec_pairs + 255) / 256), n_slots);
    if (fp16_ring != 0) {
      gdn_fast_ring_sync_rec_tiled_kernel<true><<<rec_grid, 256, 0, custream>>>(
          pool_rec, rec_ring, ring_cursor, slots, n_slots, rec_elems, ring_lanes, to_pool);
    } else {
      gdn_fast_ring_sync_rec_tiled_kernel<false><<<rec_grid, 256, 0, custream>>>(
          pool_rec, rec_ring, ring_cursor, slots, n_slots, rec_elems, ring_lanes, to_pool);
    }
  } else {
    const dim3 rec_grid(static_cast<unsigned int>((rec_elems + 255) / 256), n_slots);
    gdn_fast_ring_sync_rec_kernel<<<rec_grid, 256, 0, custream>>>(
        pool_rec, rec_ring, ring_cursor, slots, n_slots, rec_elems, ring_lanes, to_pool);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_spec_cursors_advance(
    const uint32_t *slots, const uint32_t *keep_rows, int n_rows, uint32_t uniform_keep,
    uint32_t *gdn_cursor, int gdn_lanes, float *ple_hist_meta,
    uint32_t *qsa_commit_state, int64_t stream) {
  if (n_rows <= 0) {
    return cudaSuccess;
  }
  spec_cursors_advance_kernel<<<(n_rows + 63) / 64, 64, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      slots, keep_rows, n_rows, uniform_keep, gdn_cursor, gdn_lanes, ple_hist_meta,
      qsa_commit_state);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_spec_cursors_advance_inline(
    const uint32_t *host_slots, const uint32_t *host_keep_rows, int n_rows,
    uint32_t uniform_keep, uint32_t *gdn_cursor, int gdn_lanes, float *ple_hist_meta,
    uint32_t *qsa_commit_state, int64_t stream) {
  if (n_rows <= 0) {
    return cudaSuccess;
  }
  if (host_slots == nullptr || n_rows > SPEC_CURSORS_INLINE_MAX) {
    return cudaErrorInvalidValue;
  }
  SpecCursorsInline args{};
  const int has_keep = host_keep_rows != nullptr ? 1 : 0;
  uint32_t *dst_slots = reinterpret_cast<uint32_t *>(args.slots);
  uint32_t *dst_keep = reinterpret_cast<uint32_t *>(args.keep_rows);
  for (int i = 0; i < n_rows; ++i) {
    dst_slots[i] = host_slots[i];
    if (has_keep != 0) {
      dst_keep[i] = host_keep_rows[i];
    }
  }
  spec_cursors_advance_inline_kernel<<<1, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      args, n_rows, has_keep, uniform_keep, gdn_cursor, gdn_lanes, ple_hist_meta,
      qsa_commit_state);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_qwen3_vl_mrope_sincos(
    const void *pos_ids, const float *inv_freq, void *cos_out, void *sin_out, int n_tokens,
    int half_dim, int sec_h, int sec_w, float attn_factor, int pos_dtype, int out_dtype,
    int64_t stream) {
  if (n_tokens <= 0 || half_dim <= 0 || pos_dtype < POS_DTYPE_F32 || pos_dtype > POS_DTYPE_U32) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
  const size_t total = static_cast<size_t>(n_tokens) * half_dim;
  const unsigned int grid =
      static_cast<unsigned int>((total + MROPE_SINCOS_THREADS - 1) / MROPE_SINCOS_THREADS);
  switch (out_dtype) {
    case DTYPE_F16:
      qwen3_vl_mrope_sincos_kernel<<<grid, MROPE_SINCOS_THREADS, 0, custream>>>(
          pos_ids, inv_freq, static_cast<__half *>(cos_out), static_cast<__half *>(sin_out),
          n_tokens, half_dim, sec_h, sec_w, attn_factor, pos_dtype);
      break;
    case DTYPE_BF16:
      qwen3_vl_mrope_sincos_kernel<<<grid, MROPE_SINCOS_THREADS, 0, custream>>>(
          pos_ids, inv_freq, static_cast<__nv_bfloat16 *>(cos_out),
          static_cast<__nv_bfloat16 *>(sin_out), n_tokens, half_dim, sec_h, sec_w, attn_factor,
          pos_dtype);
      break;
    case DTYPE_F32:
      qwen3_vl_mrope_sincos_kernel<<<grid, MROPE_SINCOS_THREADS, 0, custream>>>(
          pos_ids, inv_freq, static_cast<float *>(cos_out), static_cast<float *>(sin_out),
          n_tokens, half_dim, sec_h, sec_w, attn_factor, pos_dtype);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

static cudaError_t launch_radix_topk_splits(const void *logits, uint2 *part_scratch, int rows,
                                            int local_vocab, int k, uint32_t vocab_offset,
                                            int dtype, cudaStream_t custream) {
  const dim3 split_grid(TOPK_RADIX_SPLITS, rows);
  switch (dtype) {
    case DTYPE_F16:
      local_vocab_radix_topk_kernel<<<split_grid, TOPK_THREADS, 0, custream>>>(
          static_cast<const __half *>(logits), part_scratch, rows, local_vocab, k, vocab_offset);
      break;
    case DTYPE_BF16:
      local_vocab_radix_topk_kernel<<<split_grid, TOPK_THREADS, 0, custream>>>(
          static_cast<const __nv_bfloat16 *>(logits), part_scratch, rows, local_vocab, k,
          vocab_offset);
      break;
    case DTYPE_F32:
      local_vocab_radix_topk_kernel<<<split_grid, TOPK_THREADS, 0, custream>>>(
          static_cast<const float *>(logits), part_scratch, rows, local_vocab, k, vocab_offset);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_local_vocab_topk(
    const void *logits, float *part_scratch, float *dst_out, int rows, int local_vocab,
    int k, uint32_t vocab_offset, int dst_world, int dst_rank, int dtype, int64_t stream) {
  if (rows <= 0) {
    return cudaSuccess;
  }
  if (k <= 0 || k > TOPK_MAX_K || local_vocab <= 0) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
  uint2 *part_u2 = reinterpret_cast<uint2 *>(part_scratch);
  const cudaError_t err =
      launch_radix_topk_splits(logits, part_u2, rows, local_vocab, k, vocab_offset, dtype, custream);
  if (err != cudaSuccess) {
    return err;
  }
  merge_radix_topk_kernel<<<rows, TOPK_THREADS, 0, custream>>>(
      part_u2, dst_out, rows, k, dst_world, dst_rank);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_sharded_vocab_topk_p2p(
    const void *logits, float *part_scratch, float *out_packed, int rows, int local_vocab,
    int k, uint32_t vocab_offset, const uint64_t *bases, int rank, int world, int dtype,
    int64_t stream) {
  if (rows <= 0) {
    return cudaSuccess;
  }
  if (k <= 0 || k > TOPK_MAX_K || local_vocab <= 0 || rows > TOPK_AR_MAX_ROWS ||
      world < 2 || world > TOPK_AR_MAX_RANKS || rank < 0 || rank >= world ||
      bases == nullptr) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
  uint2 *part_u2 = reinterpret_cast<uint2 *>(part_scratch);
  const cudaError_t err =
      launch_radix_topk_splits(logits, part_u2, rows, local_vocab, k, vocab_offset, dtype, custream);
  if (err != cudaSuccess) {
    return err;
  }
  TopkPeerBases peers = {};
  for (int r = 0; r < world; ++r) {
    peers.base[r] = reinterpret_cast<char *>(bases[r]);
  }
  sharded_topk_p2p_merge_kernel<<<rows, TOPK_THREADS, 0, custream>>>(
      part_u2, out_packed, rows, k, peers, peers.base[rank], rank, world);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_merge_sharded_topk(
    const float *gathered_in, float *out_packed, int rows, int world_size, int k,
    int64_t stream) {
  if (rows <= 0) {
    return cudaSuccess;
  }
  if (k <= 0 || k > TOPK_MAX_K || world_size * k > TOPK_SORT_CAP) {
    return cudaErrorInvalidValue;
  }
  merge_packed_topk_kernel<<<rows, TOPK_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      gathered_in, out_packed, rows, world_size, k, 1, 0);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_local_vocab_argmax(
    const void *logits, float *part_scratch, float *rank_out, uint32_t *final_ids,
    int rows, int local_vocab, uint32_t vocab_offset, int dst_world, int dst_rank,
    int dtype, int64_t stream) {
  if (rows <= 0) {
    return cudaSuccess;
  }
  if (local_vocab <= 0) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
  const dim3 split_grid(ARGMAX_SPLITS, rows);
  switch (dtype) {
    case DTYPE_F16:
      local_vocab_argmax_split_kernel<<<split_grid, TOPK_THREADS, 0, custream>>>(
          static_cast<const __half *>(logits), part_scratch, rows, local_vocab, vocab_offset);
      break;
    case DTYPE_BF16:
      local_vocab_argmax_split_kernel<<<split_grid, TOPK_THREADS, 0, custream>>>(
          static_cast<const __nv_bfloat16 *>(logits), part_scratch, rows, local_vocab,
          vocab_offset);
      break;
    case DTYPE_F32:
      local_vocab_argmax_split_kernel<<<split_grid, TOPK_THREADS, 0, custream>>>(
          static_cast<const float *>(logits), part_scratch, rows, local_vocab, vocab_offset);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  reduce_argmax_splits_kernel<<<rows, 32, 0, custream>>>(
      part_scratch, rank_out, final_ids, rows, ARGMAX_SPLITS, dst_world, dst_rank);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_merge_sharded_argmax(
    const float *gathered_in, uint32_t *final_ids, int rows, int world_size, int64_t stream) {
  if (rows <= 0) {
    return cudaSuccess;
  }
  reduce_argmax_splits_kernel<<<rows, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      gathered_in, nullptr, final_ids, rows, world_size, 1, 0);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_sample_mtp_ranked_step(
    const float *ranked_packed, const float *row_params, const float *step_uniforms,
    uint32_t *out_next_tokens, uint32_t *out_all_drafts, uint32_t *out_cand_ids,
    float *out_cand_probs, int batch_size, int width, int n_predict, int step,
    int64_t stream) {
  if (batch_size <= 0) {
    return cudaSuccess;
  }
  if (width <= 0 || width > TOPK_MAX_K || step < 0 || step >= n_predict) {
    return cudaErrorInvalidValue;
  }
  sample_mtp_ranked_step_kernel<<<batch_size, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      ranked_packed, row_params, step_uniforms, out_next_tokens, out_all_drafts, out_cand_ids,
      out_cand_probs, batch_size, width, n_predict, step);
  return cudaGetLastError();
}
