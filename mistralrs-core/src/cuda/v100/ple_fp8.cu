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
constexpr int GDN_THREADS = 256;
constexpr int GDN_V_SPLITS = 4;
constexpr int GDN_V_TILE = GDN_DIM / GDN_V_SPLITS;
constexpr int GDN_VSPLIT_THREADS = 4 * GDN_V_TILE;
constexpr int GDN_VSPLIT_MIN_BLOCKS = 6;
constexpr int GDN_MAX_ROWS = 6;
constexpr int GDN_MAX_CONV_WIDTH = 4;
constexpr int GDN_QUARTER_K = GDN_DIM / 4;
constexpr int PLE_FUSED_MAX_QLEN = 16;
constexpr float GDN_L2_EPS = 1.0e-6f;
constexpr float GDN_INV_SQRT_K = 0.08838834764831845f;
constexpr float GDN_INV_V = 1.0f / 128.0f;
constexpr float GDN_SOFTPLUS_MAX = 20.0f;

constexpr int TOPK_THREADS = 256;
constexpr int TOPK_SORT_CAP = 512;
constexpr int TOPK_FLUSH_WATERMARK = 256;
constexpr int TOPK_MAX_K = 64;
constexpr int TOPK_SPLITS = 4;
constexpr int ARGMAX_SPLITS = 16;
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

__device__ __forceinline__ void store_ring_streaming(float *ptr, float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
  __stcs(ptr, val);
#else
  *ptr = val;
#endif
}

// Split each (hv, b) across 4 V-tiles of 32 cols so S reads/writes coalesce into single 128B lines across 1 wave of SMs.
template <typename T>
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
  const int key_dim = num_k_heads * GDN_DIM;
  const int value_dim = num_v_heads * GDN_DIM;
  const int conv_dim = 2 * key_dim + value_dim;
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
  __shared__ float sh_part_m[4][GDN_V_TILE];
  __shared__ float sh_part_o[4][GDN_V_TILE];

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
      sh_part_m[0][t * 4 + warp] = qs;
      sh_part_m[1][t * 4 + warp] = ks;
    }
    sh_q[t][tid] = qr;
    sh_k[t][tid] = kr;
  }
  __syncthreads();

  for (int t = 0; t < rows; ++t) {
    const float q_sum =
        sh_part_m[0][t * 4 + 0] + sh_part_m[0][t * 4 + 1] + sh_part_m[0][t * 4 + 2] + sh_part_m[0][t * 4 + 3];
    const float k_sum =
        sh_part_m[1][t * 4 + 0] + sh_part_m[1][t * 4 + 1] + sh_part_m[1][t * 4 + 2] + sh_part_m[1][t * 4 + 3];
    sh_q[t][tid] *= rsqrtf(q_sum + GDN_L2_EPS) * GDN_INV_SQRT_K;
    sh_k[t][tid] *= rsqrtf(k_sum + GDN_L2_EPS);
  }
  __syncthreads();

  const int kh = tid >> 5;
  const int vl = tid & (GDN_V_TILE - 1);
  const int v = v_blk * GDN_V_TILE + vl;
  const int k_base = kh * GDN_QUARTER_K;
  const int r0 = static_cast<int>(ring_cursor[slot] % static_cast<uint32_t>(ring_lanes));
  const size_t head_elems = static_cast<size_t>(GDN_DIM) * GDN_DIM;
  const size_t lane_elems = static_cast<size_t>(num_v_heads) * head_elems;
  const size_t slot_elems = static_cast<size_t>(ring_lanes) * lane_elems;
  float *slot_hv = rec_ring + static_cast<size_t>(slot) * slot_elems +
                   static_cast<size_t>(hv) * head_elems +
                   static_cast<size_t>(k_base) * GDN_DIM + v;
  const float *src_head = slot_hv + static_cast<size_t>(r0) * lane_elems;

  float s_reg[GDN_QUARTER_K];
#pragma unroll
  for (int c = 0; c < GDN_QUARTER_K; ++c) {
    s_reg[c] = __ldg(src_head + c * GDN_DIM);
  }

  const T *v_in_ptr =
      convolved_qkv + static_cast<size_t>(b) * rows * conv_dim + 2 * key_dim + hv * GDN_DIM + v;
  int dst_lane = ring_lanes > 1 ? ((r0 + 1) % ring_lanes) : 0;

  for (int t = 0; t < rows; ++t) {
    const float decay = sh_decay[t];
    float m_part = 0.0f;
#pragma unroll
    for (int c = 0; c < GDN_QUARTER_K; ++c) {
      const float sd = s_reg[c] * decay;
      s_reg[c] = sd;
      m_part = fmaf(sd, sh_k[t][k_base + c], m_part);
    }
    sh_part_m[kh][vl] = m_part;
    __syncthreads();

    const float m_v = sh_part_m[0][vl] + sh_part_m[1][vl] + sh_part_m[2][vl] + sh_part_m[3][vl];
    const float v_raw = to_f32(*v_in_ptr);
    v_in_ptr += conv_dim;
    const float u_v = sh_beta[t] * (v_raw - m_v);

    float *dst_head = slot_hv + static_cast<size_t>(dst_lane) * lane_elems;
    if (ring_lanes > 1) {
      dst_lane = (dst_lane + 1 < ring_lanes) ? (dst_lane + 1) : 0;
    }

    float o_part = 0.0f;
#pragma unroll
    for (int c = 0; c < GDN_QUARTER_K; ++c) {
      const float s_next = fmaf(sh_k[t][k_base + c], u_v, s_reg[c]);
      s_reg[c] = s_next;
      o_part = fmaf(s_next, sh_q[t][k_base + c], o_part);
      if (!dup) {
        store_ring_streaming(dst_head + c * GDN_DIM, s_next);
      }
    }
    sh_part_o[kh][vl] = o_part;
    __syncthreads();

    if (kh == 0) {
      o_tmp[(static_cast<size_t>(b) * rows + t) * value_dim + hv * GDN_DIM + v] =
          sh_part_o[0][vl] + sh_part_o[1][vl] + sh_part_o[2][vl] + sh_part_o[3][vl];
    }
  }
}

template <typename T>
__global__ void __launch_bounds__(GDN_DIM)
    gdn_fast_ring_norm_gate_kernel(const float *__restrict__ o_tmp,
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
  const int b = bt / rows;
  const int t = bt - b * rows;
  const int v = threadIdx.x;
  if (hv >= num_v_heads || b >= batch_size || t >= rows || v >= GDN_DIM) {
    return;
  }
  const int value_dim = num_v_heads * GDN_DIM;
  const size_t out_idx = static_cast<size_t>(bt) * value_dim + hv * GDN_DIM + v;
  if (slot_indices[b] < 0) {
    out[out_idx] = from_f32<T>(0.0f);
    return;
  }
  __shared__ float sh_sq[4];
  const float o_v = __ldg(o_tmp + out_idx);
  const float sq = warp_sum(o_v * o_v);
  const int lane = v & 31;
  const int warp = v >> 5;
  if (lane == 0) {
    sh_sq[warp] = sq;
  }
  __syncthreads();
  const float rms_sum = sh_sq[0] + sh_sq[1] + sh_sq[2] + sh_sq[3];
  const float inv_rms = rsqrtf(rms_sum * GDN_INV_V + rms_eps);
  const float nw_v = ldg_to_f32(norm_weight + v);
  const float z_val = ldg_to_f32(
      z_gate + static_cast<size_t>(b) * z_stride_b + static_cast<size_t>(t) * z_stride_s +
      hv * GDN_DIM + v);
  const float g_act = sigmoid_gate != 0 ? fast_sigmoid(z_val) : fast_silu(z_val);
  out[out_idx] = from_f32<T>(o_v * inv_rms * nw_v * g_act);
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

__device__ __forceinline__ void bitonic_sort_512_desc(float *sh_val, uint32_t *sh_id, int count) {
  const int tid = threadIdx.x;
  for (int i = count + tid; i < TOPK_SORT_CAP; i += TOPK_THREADS) {
    sh_val[i] = -FLT_MAX;
    sh_id[i] = 0xffffffffu;
  }
  __syncthreads();
  for (int size = 2; size <= TOPK_SORT_CAP; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int pos = 2 * tid - (tid & (stride - 1));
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
      __syncthreads();
    }
  }
}

template <typename T>
__global__ void __launch_bounds__(TOPK_THREADS)
    local_vocab_topk_split_kernel(const T *__restrict__ logits,
                                  float *__restrict__ part_out,
                                  int rows,
                                  int local_vocab,
                                  int k,
                                  uint32_t vocab_offset) {
  __shared__ float sh_val[TOPK_SORT_CAP];
  __shared__ uint32_t sh_id[TOPK_SORT_CAP];
  __shared__ int sh_cnt;
  __shared__ float sh_thresh;
  __shared__ uint32_t sh_thresh_id;

  const int split = blockIdx.x;
  const int row = blockIdx.y;
  const int tid = threadIdx.x;
  if (row >= rows) {
    return;
  }
  const int chunk = (local_vocab + TOPK_SPLITS - 1) / TOPK_SPLITS;
  const int col_begin = split * chunk;
  const int col_end = (col_begin + chunk < local_vocab) ? (col_begin + chunk) : local_vocab;

  if (tid == 0) {
    sh_cnt = 0;
    sh_thresh = -FLT_MAX;
    sh_thresh_id = 0xffffffffu;
  }
  __syncthreads();

  const T *row_ptr = logits + static_cast<size_t>(row) * local_vocab;
  for (int base = col_begin; base < col_end; base += TOPK_THREADS) {
    const int col = base + tid;
    float v = -FLT_MAX;
    uint32_t gid = 0xffffffffu;
    bool hit = false;
    if (col < col_end) {
      const float raw = to_f32(row_ptr[col]);
      v = isfinite(raw) ? raw : (raw > 0.0f ? FLT_MAX : -FLT_MAX);
      gid = vocab_offset + static_cast<uint32_t>(col);
      hit = (v > sh_thresh) || (v == sh_thresh && gid < sh_thresh_id);
    }
    if (__syncthreads_or(hit) == 0) {
      continue;
    }
    if (hit) {
      const int idx = atomicAdd(&sh_cnt, 1);
      sh_val[idx] = v;
      sh_id[idx] = gid;
    }
    __syncthreads();
    if (sh_cnt > TOPK_FLUSH_WATERMARK) {
      bitonic_sort_512_desc(sh_val, sh_id, sh_cnt);
      if (tid == 0) {
        sh_cnt = k;
        sh_thresh = sh_val[k - 1];
        sh_thresh_id = sh_id[k - 1];
      }
      __syncthreads();
    }
  }

  if (sh_cnt > 0) {
    bitonic_sort_512_desc(sh_val, sh_id, sh_cnt);
  }
  const int valid = sh_cnt < k ? sh_cnt : k;
  float *dst = part_out + (static_cast<size_t>(row) * TOPK_SPLITS + split) * (2 * k);
  for (int i = tid; i < k; i += TOPK_THREADS) {
    if (i < valid && sh_id[i] != 0xffffffffu) {
      dst[i] = sh_val[i];
      dst[k + i] = static_cast<float>(sh_id[i]);
    } else {
      dst[i] = -FLT_MAX;
      dst[k + i] = static_cast<float>(vocab_offset);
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
  bitonic_sort_512_desc(sh_val, sh_id, total);

  float *dst = dst_out + (static_cast<size_t>(row) * dst_world + dst_rank) * (2 * k);
  for (int i = tid; i < k; i += TOPK_THREADS) {
    dst[i] = sh_val[i];
    dst[k + i] = static_cast<float>(sh_id[i] == 0xffffffffu ? 0u : sh_id[i]);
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
  const T *row_ptr = logits + static_cast<size_t>(row) * local_vocab;
  for (int col = col_begin + tid; col < col_end; col += TOPK_THREADS) {
    const float raw = to_f32(row_ptr[col]);
    const float v = isfinite(raw) ? raw : (raw > 0.0f ? FLT_MAX : -FLT_MAX);
    const uint32_t gid = vocab_offset + static_cast<uint32_t>(col);
    if (v > best_v || (v == best_v && gid < best_id)) {
      best_v = v;
      best_id = gid;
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
  uint32_t best_id = 0u;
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
  if (tid == 0) {
    if (final_ids != nullptr) {
      final_ids[row] = best_id;
    } else {
      float *dst = rank_out + (static_cast<size_t>(row) * dst_world + dst_rank) * 2;
      dst[0] = best_v;
      dst[1] = static_cast<float>(best_id);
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
  ple_gather_fp8_kernel<<<(n_lookups + lookups_per_block - 1) / lookups_per_block,
                          WARPS_PER_BLOCK * 32, 0, (cudaStream_t)stream>>>(
      rows, n_lookups, shard_ptrs, shard_starts, n_shards, head_dim, scale,
      static_cast<__half *>(out));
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
    int ring_lanes, int tiled_v_heads, int sigmoid_gate, float rms_eps,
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
  const dim3 conv_grid((conv_dim + GDN_THREADS - 1) / GDN_THREADS, batch_size);
  const dim3 rec_grid(num_v_heads, batch_size, GDN_V_SPLITS);
  const dim3 norm_grid(num_v_heads, batch_size * rows);
  switch (dtype) {
    case DTYPE_F16:
      gdn_fast_ring_conv_kernel<<<conv_grid, GDN_THREADS, 0, custream>>>(
          static_cast<const __half *>(mixed_qkv), static_cast<const __half *>(conv_weight),
          static_cast<__half *>(conv_ring), ring_cursor, slot_indices,
          static_cast<__half *>(convolved_out), batch_size, rows, conv_dim, conv_width, ring_lanes,
          qkv_stride_b, qkv_stride_s);
      gdn_fast_ring_recurrence_vsplit_kernel<<<rec_grid, GDN_VSPLIT_THREADS, 0, custream>>>(
          static_cast<const __half *>(convolved_out), static_cast<const __half *>(b_gate),
          static_cast<const __half *>(a_gate), a_log, dt_bias, rec_ring, ring_cursor, slot_indices,
          o_tmp, batch_size, rows, num_k_heads, num_v_heads, ring_lanes, tiled_v_heads,
          b_stride_b, b_stride_s, a_stride_b, a_stride_s);
      gdn_fast_ring_norm_gate_kernel<<<norm_grid, GDN_DIM, 0, custream>>>(
          o_tmp, static_cast<const __half *>(z_gate), static_cast<const __half *>(norm_weight),
          slot_indices, static_cast<__half *>(out), batch_size, rows, num_v_heads, sigmoid_gate,
          rms_eps, z_stride_b, z_stride_s);
      break;
    case DTYPE_BF16:
      gdn_fast_ring_conv_kernel<<<conv_grid, GDN_THREADS, 0, custream>>>(
          static_cast<const __nv_bfloat16 *>(mixed_qkv),
          static_cast<const __nv_bfloat16 *>(conv_weight),
          static_cast<__nv_bfloat16 *>(conv_ring), ring_cursor, slot_indices,
          static_cast<__nv_bfloat16 *>(convolved_out), batch_size, rows, conv_dim, conv_width,
          ring_lanes, qkv_stride_b, qkv_stride_s);
      gdn_fast_ring_recurrence_vsplit_kernel<<<rec_grid, GDN_VSPLIT_THREADS, 0, custream>>>(
          static_cast<const __nv_bfloat16 *>(convolved_out),
          static_cast<const __nv_bfloat16 *>(b_gate), static_cast<const __nv_bfloat16 *>(a_gate),
          a_log, dt_bias, rec_ring, ring_cursor, slot_indices, o_tmp, batch_size, rows,
          num_k_heads, num_v_heads, ring_lanes, tiled_v_heads, b_stride_b, b_stride_s, a_stride_b,
          a_stride_s);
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

extern "C" int32_t mistralrs_v100_gdn_fast_ring_sync(
    void *pool_conv, void *conv_ring, float *pool_rec, float *rec_ring,
    const uint32_t *ring_cursor, const uint32_t *slots, int n_slots, int conv_elems,
    size_t rec_elems, int ring_lanes, int to_pool, int conv_dtype, int64_t stream) {
  if (n_slots <= 0) {
    return cudaSuccess;
  }
  const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
  const dim3 conv_grid((conv_elems + 255) / 256, n_slots);
  const dim3 rec_grid(static_cast<unsigned int>((rec_elems + 255) / 256), n_slots);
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
  gdn_fast_ring_sync_rec_kernel<<<rec_grid, 256, 0, custream>>>(
      pool_rec, rec_ring, ring_cursor, slots, n_slots, rec_elems, ring_lanes, to_pool);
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
  const dim3 split_grid(TOPK_SPLITS, rows);
  switch (dtype) {
    case DTYPE_F16:
      local_vocab_topk_split_kernel<<<split_grid, TOPK_THREADS, 0, custream>>>(
          static_cast<const __half *>(logits), part_scratch, rows, local_vocab, k, vocab_offset);
      break;
    case DTYPE_BF16:
      local_vocab_topk_split_kernel<<<split_grid, TOPK_THREADS, 0, custream>>>(
          static_cast<const __nv_bfloat16 *>(logits), part_scratch, rows, local_vocab, k,
          vocab_offset);
      break;
    case DTYPE_F32:
      local_vocab_topk_split_kernel<<<split_grid, TOPK_THREADS, 0, custream>>>(
          static_cast<const float *>(logits), part_scratch, rows, local_vocab, k, vocab_offset);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  merge_packed_topk_kernel<<<rows, TOPK_THREADS, 0, custream>>>(
      part_scratch, dst_out, rows, TOPK_SPLITS, k, dst_world, dst_rank);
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
