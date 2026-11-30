// Qwen4-Exp (Qwen3.8-Flash-Next) kernels: hyper-connections, hashed n-gram PLE
// and QSA sparse attention.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdint.h>

#define Q4_PAD_SLOT 0xffffffffu
#define Q4_MAX_PLE_NGRAM 8
#define Q4_MAX_PLE_HEADS 64
#define Q4_MAX_CONV_STATE 16
#define Q4_QSA_MAX_INDEX_HEADS 8
#define Q4_QSA_HEAD_DIM 128
#define Q4_QSA_TAIL_RATIO 4
#define Q4_QSA_TAIL_TOKENS (Q4_QSA_TAIL_RATIO - 1)
#define Q4_ATTN_HEAD_DIM 256
#define Q4_ATTN_WARPS 4
#define Q4_ATTN_MAX_HEADS_PER_WARP 4
#define Q4_ATTN_ITEMS 4

constexpr int Q4_SELECT_COUNT_BITS = 16;
constexpr unsigned int Q4_SELECT_COUNT_MASK = (1u << Q4_SELECT_COUNT_BITS) - 1u;

template <typename T> __device__ __forceinline__ float q4_f(T v) {
  return (float)v;
}
template <typename T> __device__ __forceinline__ T q4_t(float v);
template <> __device__ __forceinline__ float q4_t<float>(float v) { return v; }
template <> __device__ __forceinline__ __half q4_t<__half>(float v) {
  return __float2half_rn(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 q4_t<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

__device__ __forceinline__ float q4_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float q4_silu(float x) { return x * q4_sigmoid(x); }

__device__ __forceinline__ float q4_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffff, v, o);
  }
  return v;
}

// All threads must call; blockDim.x must be a multiple of 32 and <= 1024.
__device__ __forceinline__ float q4_block_sum(float v, float *smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  v = q4_warp_sum(v);
  __syncthreads();
  if (lane == 0) {
    smem[warp] = v;
  }
  __syncthreads();
  v = threadIdx.x < warps ? smem[threadIdx.x] : 0.0f;
  if (warp == 0) {
    v = q4_warp_sum(v);
    if (lane == 0) {
      smem[0] = v;
    }
  }
  __syncthreads();
  return smem[0];
}

template <typename T> struct Q4Vec8 {
  T v[8];
};

template <typename T>
__device__ __forceinline__ void q4_load8(const T *__restrict__ p, float *out) {
  const Q4Vec8<T> vec = *reinterpret_cast<const Q4Vec8<T> *>(p);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    out[i] = q4_f(vec.v[i]);
  }
}

// Flattened token -> logical sequence mapping. A null tok_seq is the
// rectangular layout: every sequence has q_len consecutive new tokens (decode
// is q_len 1). tok_seq < 0 marks padding.
struct Q4Tokens {
  const int *tok_seq;
  const int *tok_local;
  const int *seq_start;
  const int *seq_len;
  int n_tokens;
  int n_seqs;
  int q_len;
};

__device__ __forceinline__ int q4_seq_of(const Q4Tokens &l, int t) {
  return l.tok_seq ? l.tok_seq[t] : t / l.q_len;
}
__device__ __forceinline__ int q4_local_of(const Q4Tokens &l, int t) {
  return l.tok_seq ? l.tok_local[t] : t % l.q_len;
}
__device__ __forceinline__ int q4_start_of(const Q4Tokens &l, int seq) {
  return l.seq_start ? l.seq_start[seq] : seq * l.q_len;
}
__device__ __forceinline__ int q4_len_of(const Q4Tokens &l, int seq) {
  return l.seq_len ? l.seq_len[seq] : l.q_len;
}

template <typename T>
__global__ void
q4_hc_norm_kernel(const T *__restrict__ x, const float *__restrict__ weight,
                  T *__restrict__ out, int hc, int hidden, float eps) {
  __shared__ float smem[32];
  const size_t row = blockIdx.x;
  const int stream = row % hc;
  const T *xr = x + row * hidden;
  const float *wr = weight + (size_t)stream * hidden;
  T *orow = out + row * hidden;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = q4_f(xr[i]);
    ss = fmaf(v, v, ss);
  }
  ss = q4_block_sum(ss, smem);
  const float inv = rsqrtf(ss / (float)hidden + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    orow[i] = q4_t<T>(q4_f(xr[i]) * inv * wr[i]);
  }
}

template <typename T>
__global__ void
q4_mtp_add_hc_norm_kernel(const T *__restrict__ hidden_in,
                          const T *__restrict__ embeds,
                          const float *__restrict__ weight,
                          T *__restrict__ res_out, T *__restrict__ xn_out,
                          int hc, int hidden, float eps) {
  __shared__ float smem[32];
  const size_t row = blockIdx.x;
  const size_t tok = row / hc;
  const int stream = row % hc;
  const T *hr = hidden_in + row * hidden;
  const T *er = embeds + tok * hidden;
  const float *wr = weight + (size_t)stream * hidden;
  T *rrow = res_out + row * hidden;
  T *xrow = xn_out + row * hidden;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const T r = q4_t<T>(q4_f(hr[i]) + q4_f(er[i]));
    rrow[i] = r;
    const float v = q4_f(r);
    ss = fmaf(v, v, ss);
  }
  ss = q4_block_sum(ss, smem);
  const float inv = rsqrtf(ss / (float)hidden + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    xrow[i] = q4_t<T>(q4_f(rrow[i]) * inv * wr[i]);
  }
}

template <typename T>
__global__ void
q4_hc_mix_kernel(const T *__restrict__ xn, const T *__restrict__ gate,
                 T *__restrict__ out, size_t total, int hc, int hidden) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const size_t t = idx / hidden;
  const int i = idx - t * hidden;
  float acc = 0.0f;
  for (int c = 0; c < hc; ++c) {
    const size_t o = (t * hc + c) * hidden + i;
    acc = fmaf(q4_f(xn[o]), q4_sigmoid(q4_f(gate[o])), acc);
  }
  out[idx] = q4_t<T>(acc / (float)hc);
}

// res_out[t, c] = res[t, c] + block_out[t] * 2 * sigmoid(inject[t, c] / hc);
// when next_weight is set, xn_out is the grouped RMSNorm of res_out for the
// next mixer.
template <typename T>
__global__ void
q4_hc_combine_kernel(const T *__restrict__ res, const T *__restrict__ block_out,
                     const T *__restrict__ inject, T *__restrict__ res_out,
                     const float *__restrict__ next_weight,
                     T *__restrict__ xn_out, int hc, int hidden, float eps) {
  __shared__ float smem[32];
  const size_t row = blockIdx.x;
  const size_t t = row / hc;
  const int stream = row - t * hc;
  const float w = 2.0f * q4_sigmoid(q4_f(inject[row]) / (float)hc);
  const T *rr = res + row * hidden;
  const T *br = block_out + t * hidden;
  T *orow = res_out + row * hidden;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const T v = q4_t<T>(fmaf(q4_f(br[i]), w, q4_f(rr[i])));
    orow[i] = v;
    const float vf = q4_f(v);
    ss = fmaf(vf, vf, ss);
  }
  if (next_weight == nullptr) {
    return;
  }
  ss = q4_block_sum(ss, smem);
  const float inv = rsqrtf(ss / (float)hidden + eps);
  const float *wr = next_weight + (size_t)stream * hidden;
  T *xr = xn_out + row * hidden;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    xr[i] = q4_t<T>(q4_f(orow[i]) * inv * wr[i]);
  }
}

struct Q4PleHashParams {
  unsigned long long multipliers[Q4_MAX_PLE_NGRAM];
  unsigned long long vocab_sizes[Q4_MAX_PLE_HEADS];
  unsigned long long offsets[Q4_MAX_PLE_HEADS];
  int ngram_size;
  int heads_per_ngram;
  int num_heads;
  unsigned int eos;
};

// hist_pool rows hold the last `hist_len` token ids of each sequence, oldest
// first, stored as id + 1 so a zeroed slot reads as "no token" (EOS).
__global__ void q4_ple_hash_kernel(const unsigned int *__restrict__ tokens,
                                   Q4Tokens l,
                                   const float *__restrict__ hist_pool,
                                   const unsigned int *__restrict__ slots,
                                   int hist_len, Q4PleHashParams p,
                                   long long *__restrict__ rows_out) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= l.n_tokens) {
    return;
  }
  long long *out = rows_out + (size_t)t * p.num_heads;
  const int seq = q4_seq_of(l, t);
  if (seq < 0) {
    for (int h = 0; h < p.num_heads; ++h) {
      out[h] = (long long)p.offsets[h];
    }
    return;
  }
  const int local = q4_local_of(l, t);
  const unsigned int slot = slots[seq];
  unsigned long long ctx[Q4_MAX_PLE_NGRAM];
  ctx[0] = tokens[t];
  bool cut = false;
  for (int s = 1; s < p.ngram_size; ++s) {
    const int j = local - s;
    bool none = false;
    unsigned int tok = p.eos;
    if (j >= 0) {
      tok = tokens[t - s];
    } else {
      const int h = hist_len + j;
      if (h < 0 || slot == Q4_PAD_SLOT) {
        none = true;
      } else {
        const float stored = hist_pool[(size_t)slot * hist_len + h];
        if (stored <= 0.0f) {
          none = true;
        } else {
          tok = (unsigned int)stored - 1u;
        }
      }
    }
    cut = cut || none || tok == p.eos;
    ctx[s] = cut ? p.eos : tok;
  }
  for (int n = 2; n <= p.ngram_size; ++n) {
    unsigned long long mixed = ctx[0] * p.multipliers[0];
    for (int j = 1; j < n; ++j) {
      mixed ^= ctx[j] * p.multipliers[j];
    }
    const int base = (n - 2) * p.heads_per_ngram;
    for (int g = 0; g < p.heads_per_ngram; ++g) {
      const int h = base + g;
      out[h] = (long long)(mixed % p.vocab_sizes[h] + p.offsets[h]);
    }
  }
}

// New history = last hist_len tokens of (history ++ this chunk), per sequence.
__global__ void
q4_ple_hist_update_kernel(const unsigned int *__restrict__ tokens, Q4Tokens l,
                          float *__restrict__ hist_pool,
                          const unsigned int *__restrict__ slots,
                          int hist_len) {
  const int seq = blockIdx.x * blockDim.x + threadIdx.x;
  if (seq >= l.n_seqs) {
    return;
  }
  const unsigned int slot = slots[seq];
  if (slot == Q4_PAD_SLOT) {
    return;
  }
  const int start = q4_start_of(l, seq);
  const int len = q4_len_of(l, seq);
  float *h = hist_pool + (size_t)slot * hist_len;
  float next[Q4_MAX_PLE_NGRAM];
  for (int i = 0; i < hist_len; ++i) {
    const int e = len + i;
    next[i] = e < hist_len ? h[e] : (float)tokens[start + e - hist_len] + 1.0f;
  }
  for (int i = 0; i < hist_len; ++i) {
    h[i] = next[i];
  }
}

// One warp per (token, head): copy a 16-bit row of the n-gram table. The shards
// may be host memory the GPU reads through ATS/HMM.
__global__ void
q4_ple_gather_kernel(const long long *__restrict__ rows, int n_lookups,
                     const unsigned long long *__restrict__ shard_ptrs,
                     const long long *__restrict__ shard_starts, int n_shards,
                     int head_dim, unsigned short *__restrict__ out) {
  const int lookup = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (lookup >= n_lookups) {
    return;
  }
  const long long r = rows[lookup];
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
  const unsigned short *src =
      reinterpret_cast<const unsigned short *>(shard_ptrs[lo]) +
      (size_t)(r - shard_starts[lo]) * head_dim;
  unsigned short *dst = out + (size_t)lookup * head_dim;
  for (int i = lane; i < head_dim; i += 32) {
    dst[i] = src[i];
  }
}

// Gather from the device-resident quantized table. Q8/Q4: per row, symmetric
// int8 or offset-8 nibbles with one f16 scale per Q4_PLE_GROUP values in
// `scales`. IQ4_NL: ggml block_iq4_nl rows (f16 scale + 16 nibble bytes per
// Q4_PLE_GROUP values, low nibbles first) straight from a GGUF; `scales` unused.
#define Q4_PLE_GROUP 32
#define Q4_PLE_FMT_Q8 0
#define Q4_PLE_FMT_Q4 1
#define Q4_PLE_FMT_IQ4_NL 2
#define Q4_IQ4_NL_BLOCK_BYTES 18
__constant__ signed char q4_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__global__ void
q4_ple_gather_quant_kernel(const long long *__restrict__ rows, int n_lookups,
                           const unsigned char *__restrict__ data,
                           const __half *__restrict__ scales, int head_dim,
                           int format, __nv_bfloat16 *__restrict__ out) {
  const int lookup = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (lookup >= n_lookups) {
    return;
  }
  const size_t r = (size_t)rows[lookup];
  const int groups = head_dim / Q4_PLE_GROUP;
  __nv_bfloat16 *dst = out + (size_t)lookup * head_dim;
  if (format == Q4_PLE_FMT_IQ4_NL) {
    const unsigned char *src =
        data + r * (size_t)groups * Q4_IQ4_NL_BLOCK_BYTES;
    for (int i = lane; i < head_dim; i += 32) {
      const unsigned char *blk =
          src + (size_t)(i / Q4_PLE_GROUP) * Q4_IQ4_NL_BLOCK_BYTES;
      const int j = i % Q4_PLE_GROUP;
      const unsigned char byte = blk[2 + (j & 15)];
      const int idx = j < 16 ? (byte & 15) : (byte >> 4);
      const float d = __half2float(*reinterpret_cast<const __half *>(blk));
      dst[i] = __float2bfloat16_rn(d * (float)q4_kvalues_iq4nl[idx]);
    }
    return;
  }
  const int bits = format == Q4_PLE_FMT_Q8 ? 8 : 4;
  const size_t row_bytes = (size_t)head_dim * bits / 8;
  const unsigned char *src = data + r * row_bytes;
  const __half *sc = scales + r * groups;
  for (int i = lane; i < head_dim; i += 32) {
    int q;
    if (bits == 8) {
      q = (int)(signed char)src[i];
    } else {
      const unsigned char byte = src[i >> 1];
      q = (int)((i & 1) ? (byte >> 4) : (byte & 15)) - 8;
    }
    dst[i] = __float2bfloat16_rn((float)q * __half2float(sc[i / Q4_PLE_GROUP]));
  }
}

// Per token: gate each hyper-connection stream by the normalized key/query dot
// product, scale the shared value, and RMS-normalize the gated value for the
// conv. One block per token.
template <typename T>
__global__ void
q4_ple_gate_kernel(const T *__restrict__ key,
                   const T *__restrict__ hidden_states,
                   const T *__restrict__ value, const float *__restrict__ w_key,
                   const float *__restrict__ w_query,
                   const float *__restrict__ w_conv, T *__restrict__ gated_out,
                   T *__restrict__ normed_out, int hc, int hidden, float eps) {
  __shared__ float smem[32];
  __shared__ float stats[3 * 8 + 1];
  const size_t t = blockIdx.x;
  const T *kr = key + t * hc * hidden;
  const T *hr = hidden_states + t * hc * hidden;
  const T *vr = value + t * hidden;
  float vv = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = q4_f(vr[i]);
    vv = fmaf(v, v, vv);
  }
  vv = q4_block_sum(vv, smem);
  if (threadIdx.x == 0) {
    stats[3 * 8] = vv;
  }
  for (int c = 0; c < hc; ++c) {
    float kk = 0.0f, qq = 0.0f, kq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
      const size_t o = (size_t)c * hidden + i;
      const float k = q4_f(kr[o]);
      const float q = q4_f(hr[o]);
      kk = fmaf(k, k, kk);
      qq = fmaf(q, q, qq);
      kq = fmaf(k * w_key[o], q * w_query[o], kq);
    }
    kk = q4_block_sum(kk, smem);
    qq = q4_block_sum(qq, smem);
    kq = q4_block_sum(kq, smem);
    if (threadIdx.x == 0) {
      stats[3 * c] = kk;
      stats[3 * c + 1] = qq;
      stats[3 * c + 2] = kq;
    }
  }
  __syncthreads();
  const float mean_vv = stats[3 * 8] / (float)hidden;
  for (int c = 0; c < hc; ++c) {
    const float inv_k = rsqrtf(stats[3 * c] / (float)hidden + eps);
    const float inv_q = rsqrtf(stats[3 * c + 1] / (float)hidden + eps);
    const float g = stats[3 * c + 2] * inv_k * inv_q * rsqrtf((float)hidden);
    const float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
    const float sig = q4_sigmoid(g > 0.0f ? mag : (g < 0.0f ? -mag : 0.0f));
    const float inv_g = rsqrtf(sig * sig * mean_vv + eps);
    T *gr = gated_out + (t * hc + c) * hidden;
    T *nr = normed_out + (t * hc + c) * hidden;
    const float *wc = w_conv + (size_t)c * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
      const float gv = sig * q4_f(vr[i]);
      gr[i] = q4_t<T>(gv);
      nr[i] = q4_t<T>(gv * inv_g * wc[i]);
    }
  }
}

// out = residual + gated + silu(dilated causal depthwise conv(normed)); history
// before the chunk comes from the pooled conv state `[slot, channels,
// state_len]` (oldest first).
template <typename T>
__global__ void
q4_ple_conv_kernel(const T *__restrict__ normed, const T *__restrict__ gated,
                   const T *__restrict__ residual, const T *__restrict__ weight,
                   const T *__restrict__ state_pool,
                   const unsigned int *__restrict__ slots, T *__restrict__ out,
                   Q4Tokens l, int channels, int kernel_size, int dilation,
                   int state_len) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)l.n_tokens * channels) {
    return;
  }
  const int t = idx / channels;
  const int c = idx - (size_t)t * channels;
  const int seq = q4_seq_of(l, t);
  if (seq < 0) {
    out[idx] = residual[idx];
    return;
  }
  const int local = q4_local_of(l, t);
  const unsigned int slot = slots[seq];
  float acc = 0.0f;
  for (int k = 0; k < kernel_size; ++k) {
    const int j = local - (kernel_size - 1 - k) * dilation;
    float x = 0.0f;
    if (j >= 0) {
      x = q4_f(normed[(size_t)(t - (local - j)) * channels + c]);
    } else if (slot != Q4_PAD_SLOT && state_len + j >= 0) {
      x = q4_f(state_pool[((size_t)slot * channels + c) * state_len +
                          state_len + j]);
    }
    acc = fmaf(q4_f(weight[(size_t)c * kernel_size + k]), x, acc);
  }
  out[idx] = q4_t<T>(q4_f(residual[idx]) + q4_f(gated[idx]) + q4_silu(acc));
}

template <typename T>
__global__ void
q4_ple_conv_state_update_kernel(const T *__restrict__ normed,
                                T *__restrict__ state_pool,
                                const unsigned int *__restrict__ slots,
                                Q4Tokens l, int channels, int state_len) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)l.n_seqs * channels) {
    return;
  }
  const int seq = idx / channels;
  const int c = idx - (size_t)seq * channels;
  const unsigned int slot = slots[seq];
  if (slot == Q4_PAD_SLOT) {
    return;
  }
  const int start = q4_start_of(l, seq);
  const int len = q4_len_of(l, seq);
  T *s = state_pool + ((size_t)slot * channels + c) * state_len;
  float next[Q4_MAX_CONV_STATE];
  for (int i = 0; i < state_len; ++i) {
    const int e = len + i;
    next[i] =
        e < state_len
            ? q4_f(s[e])
            : q4_f(normed[(size_t)(start + e - state_len) * channels + c]);
  }
  for (int i = 0; i < state_len; ++i) {
    s[i] = q4_t<T>(next[i]);
  }
}

// Compact rows stripe a group's starting cos/sin across its aux row tails; raw keys stay per token.

struct Q4Paged {
  const int *block_tables;
  const unsigned int *kv_lens;
  int max_blocks_per_seq;
  int block_size;
};

struct Q4RawTail {
  const void *raw_key;
  const void *cos;
  const void *sin;
  void *tail_raw;
  void *tail_rope;
  const unsigned int *slots;
  void *block_keys;
  const float *norm_weight;
  // Padding rows of a graph batch carry a negative slot mapping and must not touch their tail or the block keys.
  const long long *slot_mapping;
};

__device__ __forceinline__ long long q4_slot(const Q4Paged &pg, int seq,
                                             int pos) {
  const int blk = pg.block_tables[(size_t)seq * pg.max_blocks_per_seq +
                                  pos / pg.block_size];
  return (long long)blk * pg.block_size + pos % pg.block_size;
}

// Absolute kv position of flattened token t, or -1 for padding.
__device__ __forceinline__ int q4_pos_of(const Q4Tokens &l, const Q4Paged &pg,
                                         int t, int &seq) {
  seq = q4_seq_of(l, t);
  if (seq < 0) {
    return -1;
  }
  return (int)pg.kv_lens[seq] - q4_len_of(l, seq) + q4_local_of(l, t);
}

template <typename T, bool CompactRope>
__global__ void q4_qsa_aux_write_kernel(
    const T *__restrict__ raw_key, const T *__restrict__ cos,
    const T *__restrict__ sin, const long long *__restrict__ slot_mapping,
    T *__restrict__ aux, int n_tokens, int key_dim, int half_rot, int aux_dim) {
  const int t = blockIdx.x;
  if (t >= n_tokens) {
    return;
  }
  const long long slot = slot_mapping[t];
  if (slot < 0) {
    return;
  }
  T *dst = aux + slot * aux_dim;
  for (int i = threadIdx.x; i < key_dim; i += blockDim.x) {
    dst[i] = raw_key[(size_t)t * key_dim + i];
  }
  if constexpr (!CompactRope) {
    for (int i = threadIdx.x; i < half_rot; i += blockDim.x) {
      dst[key_dim + i] = cos[(size_t)t * half_rot + i];
      dst[key_dim + half_rot + i] = sin[(size_t)t * half_rot + i];
    }
    return;
  }
  if (half_rot == 0) {
    return;
  }
  const int rope_stride = aux_dim - key_dim;
  const int rope_ratio = 2 * half_rot / rope_stride;
  if (slot % rope_ratio != 0) {
    return;
  }
  for (int i = threadIdx.x; i < half_rot; i += blockDim.x) {
    aux[(slot + i / rope_stride) * aux_dim + key_dim + i % rope_stride] =
        cos[(size_t)t * half_rot + i];
    const int j = half_rot + i;
    aux[(slot + j / rope_stride) * aux_dim + key_dim + j % rope_stride] =
        sin[(size_t)t * half_rot + i];
  }
}

template <typename T>
__device__ __forceinline__ float q4_qsa_rope_value(const T *aux, long long slot,
                                                  int dim, int aux_dim) {
  const int stride = aux_dim - Q4_QSA_HEAD_DIM;
  return q4_f(aux[(slot + dim / stride) * aux_dim + Q4_QSA_HEAD_DIM +
                  dim % stride]);
}

// One warp per token; the token that completes a block writes the block key.
// key_dim must be 128.
template <typename T, bool CompactRope>
__global__ void
q4_qsa_finalize_kernel(const T *__restrict__ aux, T *__restrict__ block_keys,
                       Q4Tokens l, Q4Paged pg,
                       const float *__restrict__ norm_weight, int ratio,
                       int half_rot, int aux_dim, float eps) {
  const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (t >= l.n_tokens) {
    return;
  }
  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  if (pos < 0 || (pos + 1) % ratio != 0) {
    return;
  }
  const int start = pos + 1 - ratio;
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int m = 0; m < ratio; ++m) {
    const T *src = aux + q4_slot(pg, seq, start + m) * aux_dim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] += q4_f(src[lane * 4 + i]);
    }
  }
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    // HF pools in f32 and rounds to the checkpoint dtype before the norm
    v[i] = q4_f(q4_t<T>(v[i] / (float)ratio));
    ss = fmaf(v[i], v[i], ss);
  }
  ss = q4_warp_sum(ss);
  const float inv = rsqrtf(ss / (float)Q4_QSA_HEAD_DIM + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = q4_f(q4_t<T>(v[i] * inv * norm_weight[lane * 4 + i]));
  }
  const long long start_slot = q4_slot(pg, seq, start);
  const T *cs = aux + start_slot * aux_dim + Q4_QSA_HEAD_DIM;
  const T *sn = cs + half_rot;
  // Keep raw keys intact when speculative rollback reopens a completed block.
  T *dst = block_keys + start_slot / ratio * Q4_QSA_HEAD_DIM;
  float out[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[i] = v[i];
  }
  // rotate_half partner is half_rot dims away
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane * 4 + i;
    const float partner = __shfl_sync(
        0xffffffff, v[i],
        d < half_rot ? lane + half_rot / 4 : (lane - half_rot / 4) & 31);
    if constexpr (CompactRope) {
      if (d < half_rot) {
        out[i] = v[i] * q4_qsa_rope_value(aux, start_slot, d, aux_dim) -
                 partner * q4_qsa_rope_value(aux, start_slot, half_rot + d, aux_dim);
      } else if (d < 2 * half_rot) {
        out[i] = v[i] * q4_qsa_rope_value(aux, start_slot, d - half_rot, aux_dim) +
                 partner * q4_qsa_rope_value(aux, start_slot, d, aux_dim);
      }
    } else {
      if (d < half_rot) {
        out[i] = v[i] * q4_f(cs[d]) - partner * q4_f(sn[d]);
      } else if (d < 2 * half_rot) {
        out[i] = v[i] * q4_f(cs[d - half_rot]) + partner * q4_f(sn[d - half_rot]);
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst[lane * 4 + i] = q4_t<T>(out[i]);
  }
}

template <typename T>
__global__ void q4_qsa_tail_finalize_kernel(Q4RawTail args, Q4Tokens l,
                                           Q4Paged pg, int half_rot, float eps) {
  const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (t >= l.n_tokens) {
    return;
  }
  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  if (pos < 0 || (pos + 1) % Q4_QSA_TAIL_RATIO != 0) {
    return;
  }
  if (args.slot_mapping != nullptr && args.slot_mapping[t] < 0) {
    return;
  }
  const int start = pos + 1 - Q4_QSA_TAIL_RATIO;
  const int base = pg.kv_lens[seq] - q4_len_of(l, seq);
  const int first = q4_start_of(l, seq);
  const unsigned int slot = args.slots[seq];
  const T *tail = (const T *)args.tail_raw +
                  (size_t)slot * Q4_QSA_TAIL_TOKENS * Q4_QSA_HEAD_DIM;
  const T *raw = (const T *)args.raw_key;
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int m = 0; m < Q4_QSA_TAIL_RATIO; ++m) {
    const int p = start + m;
    const T *src = p < base ? tail + (p % Q4_QSA_TAIL_RATIO) * Q4_QSA_HEAD_DIM
                            : raw + (size_t)(first + p - base) * Q4_QSA_HEAD_DIM;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] += q4_f(src[lane * 4 + i]);
    }
  }
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = q4_f(q4_t<T>(v[i] / (float)Q4_QSA_TAIL_RATIO));
    ss = fmaf(v[i], v[i], ss);
  }
  ss = q4_warp_sum(ss);
  const float inv = rsqrtf(ss / (float)Q4_QSA_HEAD_DIM + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = q4_f(q4_t<T>(v[i] * inv * args.norm_weight[lane * 4 + i]));
  }
  const T *cs = start < base
                    ? (const T *)args.tail_rope + (size_t)slot * 2 * half_rot
                    : (const T *)args.cos + (size_t)(first + start - base) * half_rot;
  const T *sn = start < base
                    ? cs + half_rot
                    : (const T *)args.sin + (size_t)(first + start - base) * half_rot;
  T *dst = (T *)args.block_keys +
           q4_slot(pg, seq, start) / Q4_QSA_TAIL_RATIO * Q4_QSA_HEAD_DIM;
  float out[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[i] = v[i];
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane * 4 + i;
    const float partner = __shfl_sync(
        0xffffffff, v[i],
        d < half_rot ? lane + half_rot / 4 : (lane - half_rot / 4) & 31);
    if (d < half_rot) {
      out[i] = v[i] * q4_f(cs[d]) - partner * q4_f(sn[d]);
    } else if (d < 2 * half_rot) {
      out[i] = v[i] * q4_f(cs[d - half_rot]) + partner * q4_f(sn[d - half_rot]);
    }
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst[lane * 4 + i] = q4_t<T>(out[i]);
  }
}

template <typename T>
__global__ void q4_qsa_tail_update_kernel(Q4RawTail args, Q4Tokens l,
                                         Q4Paged pg, int half_rot) {
  const int seq = blockIdx.x;
  const int end = pg.kv_lens[seq];
  const int len = q4_len_of(l, seq);
  const int base = end - len;
  const int tail_len = end % Q4_QSA_TAIL_RATIO;
  const int start = end - tail_len;
  const int first = q4_start_of(l, seq);
  if (len > 0 && args.slot_mapping != nullptr && args.slot_mapping[first] < 0) {
    return;
  }
  const unsigned int slot = args.slots[seq];
  T *tail = (T *)args.tail_raw +
            (size_t)slot * Q4_QSA_TAIL_TOKENS * Q4_QSA_HEAD_DIM;
  const T *raw = (const T *)args.raw_key;
  for (int i = threadIdx.x; i < tail_len * Q4_QSA_HEAD_DIM; i += blockDim.x) {
    const int pos = start + i / Q4_QSA_HEAD_DIM;
    if (pos >= base) {
      tail[i] = raw[(size_t)(first + pos - base) * Q4_QSA_HEAD_DIM +
                    i % Q4_QSA_HEAD_DIM];
    }
  }
  if (base == 0) {
    for (int i = tail_len * Q4_QSA_HEAD_DIM + threadIdx.x;
         i < Q4_QSA_TAIL_TOKENS * Q4_QSA_HEAD_DIM; i += blockDim.x) {
      tail[i] = q4_t<T>(0.0f);
    }
    if (tail_len == 0) {
      T *rope = (T *)args.tail_rope + (size_t)slot * 2 * half_rot;
      for (int i = threadIdx.x; i < 2 * half_rot; i += blockDim.x) {
        rope[i] = q4_t<T>(0.0f);
      }
    }
  }
  if (tail_len != 0 && start >= base) {
    T *rope = (T *)args.tail_rope + (size_t)slot * 2 * half_rot;
    const T *cs = (const T *)args.cos + (size_t)(first + start - base) * half_rot;
    const T *sn = (const T *)args.sin + (size_t)(first + start - base) * half_rot;
    for (int i = threadIdx.x; i < half_rot; i += blockDim.x) {
      rope[i] = cs[i];
      rope[half_rot + i] = sn[i];
    }
  }
}

// scores[t, j] = sum_h relu(q[t, h] . block_key[j]) / sqrt(d) for rows with
// more complete blocks than the budget selects; other rows are skipped. A CTA
// stages the keys of Q4_QSA_SCORE_TILE blocks through shared memory with
// coalesced 16-byte loads, then every thread sums its own block's row in
// order, so the scores do not depend on the tile size.
#define Q4_QSA_SCORE_TILE 128
#define Q4_QSA_KEY_ROW_VECS (Q4_QSA_HEAD_DIM * 2 / 16)
// One pad vector per row keeps the 16-byte shared loads conflict free.
#define Q4_QSA_KEY_ROW_STRIDE (Q4_QSA_KEY_ROW_VECS + 1)

template <typename T>
__global__ void __launch_bounds__(Q4_QSA_SCORE_TILE)
q4_qsa_score_kernel(const T *__restrict__ q, const T *__restrict__ block_keys,
                    Q4Tokens l, Q4Paged pg, float *__restrict__ scores,
                    int score_stride, int n_heads, int ratio, int topk,
                    int key_dim) {
  static_assert(sizeof(T) == 2, "block keys are 2-byte elements");
  __shared__ __align__(16) float qs[Q4_QSA_MAX_INDEX_HEADS * Q4_QSA_HEAD_DIM];
  __shared__ __align__(16)
      uint4 tile[Q4_QSA_SCORE_TILE * Q4_QSA_KEY_ROW_STRIDE];
  __shared__ long long row_key[Q4_QSA_SCORE_TILE];
  const int t = blockIdx.y;
  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  const int nb = pos < 0 ? 0 : (pos + 1) / ratio;
  if (nb <= topk || (int)(blockIdx.x * Q4_QSA_SCORE_TILE) >= nb) {
    return;
  }
  for (int i = threadIdx.x; i < n_heads * Q4_QSA_HEAD_DIM; i += blockDim.x) {
    qs[i] = q4_f(q[(size_t)t * n_heads * Q4_QSA_HEAD_DIM + i]);
  }
  const int j0 = blockIdx.x * Q4_QSA_SCORE_TILE;
  const int rows = min(Q4_QSA_SCORE_TILE, nb - j0);
  if (threadIdx.x < rows) {
    row_key[threadIdx.x] =
        q4_slot(pg, seq, (j0 + threadIdx.x) * ratio) / ratio * key_dim;
  }
  __syncthreads();
  uint4 staged[Q4_QSA_KEY_ROW_VECS];
#pragma unroll
  for (int m = 0; m < Q4_QSA_KEY_ROW_VECS; ++m) {
    const int v = threadIdx.x + m * Q4_QSA_SCORE_TILE;
    const int b = v / Q4_QSA_KEY_ROW_VECS;
    if (b < rows) {
      staged[m] = reinterpret_cast<const uint4 *>(
          block_keys + row_key[b])[v % Q4_QSA_KEY_ROW_VECS];
    }
  }
#pragma unroll
  for (int m = 0; m < Q4_QSA_KEY_ROW_VECS; ++m) {
    const int v = threadIdx.x + m * Q4_QSA_SCORE_TILE;
    const int b = v / Q4_QSA_KEY_ROW_VECS;
    if (b < rows) {
      tile[b * Q4_QSA_KEY_ROW_STRIDE + v % Q4_QSA_KEY_ROW_VECS] = staged[m];
    }
  }
  __syncthreads();
  const int j = j0 + threadIdx.x;
  if (j >= nb) {
    return;
  }
  const uint4 *row = tile + threadIdx.x * Q4_QSA_KEY_ROW_STRIDE;
  float dots[Q4_QSA_MAX_INDEX_HEADS];
#pragma unroll
  for (int h = 0; h < Q4_QSA_MAX_INDEX_HEADS; ++h) {
    dots[h] = 0.0f;
  }
  for (int c = 0; c < Q4_QSA_KEY_ROW_VECS; ++c) {
    const uint4 raw = row[c];
    float k[8];
    q4_load8(reinterpret_cast<const T *>(&raw), k);
#pragma unroll
    for (int h = 0; h < Q4_QSA_MAX_INDEX_HEADS; ++h) {
      if (h < n_heads) {
        const float4 *qh = reinterpret_cast<const float4 *>(
            qs + h * Q4_QSA_HEAD_DIM + c * 8);
        const float4 a = qh[0];
        const float4 b = qh[1];
        dots[h] = fmaf(a.x, k[0], dots[h]);
        dots[h] = fmaf(a.y, k[1], dots[h]);
        dots[h] = fmaf(a.z, k[2], dots[h]);
        dots[h] = fmaf(a.w, k[3], dots[h]);
        dots[h] = fmaf(b.x, k[4], dots[h]);
        dots[h] = fmaf(b.y, k[5], dots[h]);
        dots[h] = fmaf(b.z, k[6], dots[h]);
        dots[h] = fmaf(b.w, k[7], dots[h]);
      }
    }
  }
  float total = 0.0f;
#pragma unroll
  for (int h = 0; h < Q4_QSA_MAX_INDEX_HEADS; ++h) {
    if (h < n_heads) {
      total += fmaxf(dots[h], 0.0f);
    }
  }
  scores[(size_t)t * score_stride + j] = total * rsqrtf((float)Q4_QSA_HEAD_DIM);
}

// Lanes per block in the streaming score kernel, each running a share of the
// index heads, so a warp scores 32 / Q4_QSA_HEAD_LANES blocks at a time.
#define Q4_QSA_HEAD_LANES 2
#define Q4_QSA_WARP_BLOCKS (32 / Q4_QSA_HEAD_LANES)
#define Q4_QSA_LANE_HEADS (Q4_QSA_MAX_INDEX_HEADS / Q4_QSA_HEAD_LANES)
#define Q4_QSA_SCORE_THREADS 128
#define Q4_QSA_SCORE_WARPS (Q4_QSA_SCORE_THREADS / 32)
// Score CTAs per call for a few rows: four resident per SM on 80 SMs.
#define Q4_QSA_SCORE_CTAS 320
// Most warp tiles one warp streams, so many-row (prompt) grids keep a
// fine-grained tail.
#define Q4_QSA_SCORE_MAX_TILES 32
// Query rows in shared memory, padded so the head lanes of a block read
// distinct banks.
#define Q4_QSA_Q_STRIDE (Q4_QSA_HEAD_DIM + 4)
#define Q4_QSA_WARP_ROWS (Q4_QSA_WARP_BLOCKS * Q4_QSA_KEY_ROW_STRIDE)
#define Q4_QSA_WARP_LOADS (Q4_QSA_WARP_BLOCKS * Q4_QSA_KEY_ROW_VECS / 32)

// q4_qsa_score_kernel with every warp streaming tiles of Q4_QSA_WARP_BLOCKS
// blocks of its row on its own: the keys of its next tile load into
// registers while the dot products of the current one run, page-table
// entries are read a tile ahead, and only the query load waits for the whole
// CTA. Each head keeps its per-key order on one lane and the lanes of a block
// add the heads in order, so the scores are the same. Also zeroes n_selected
// of the rows it scores, where q4_qsa_topk_parts_kernel counts the finished
// parts of a row.
template <typename T>
__global__ void __launch_bounds__(Q4_QSA_SCORE_THREADS)
q4_qsa_score_stream_kernel(const T *__restrict__ q,
                           const T *__restrict__ block_keys, Q4Tokens l,
                           Q4Paged pg, float *__restrict__ scores,
                           int score_stride, int n_heads, int ratio, int topk,
                           int key_dim, int *__restrict__ n_selected) {
  static_assert(sizeof(T) == 2, "block keys are 2-byte elements");
  __shared__ __align__(16) float qs[Q4_QSA_MAX_INDEX_HEADS * Q4_QSA_Q_STRIDE];
  __shared__ __align__(16)
      uint4 key_rows[Q4_QSA_SCORE_WARPS * Q4_QSA_WARP_ROWS];
  const int t = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  // The query and the first page entry do not depend on the row length.
  constexpr int Q_LOADS =
      Q4_QSA_MAX_INDEX_HEADS * Q4_QSA_HEAD_DIM / Q4_QSA_SCORE_THREADS;
  T qv[Q_LOADS];
#pragma unroll
  for (int i = 0; i < Q_LOADS; ++i) {
    const int e = threadIdx.x + i * Q4_QSA_SCORE_THREADS;
    if (seq >= 0 && e < n_heads * Q4_QSA_HEAD_DIM) {
      qv[i] = q[(size_t)t * n_heads * Q4_QSA_HEAD_DIM + e];
    }
  }
  const int wstep = gridDim.x * Q4_QSA_SCORE_WARPS;
  int wt = blockIdx.x + gridDim.x * warp;
  // Lane b looks up block b of a tile; the lanes past the tile repeat them.
  const int lookup = lane % Q4_QSA_WARP_BLOCKS;
  auto page_of = [&](int tile) {
    const int page =
        (tile * Q4_QSA_WARP_BLOCKS + lookup) * ratio / pg.block_size;
    return seq >= 0 && page < pg.max_blocks_per_seq
               ? pg.block_tables[(size_t)seq * pg.max_blocks_per_seq + page]
               : 0;
  };
  int blk = page_of(wt);
  const int nb = pos < 0 ? 0 : (pos + 1) / ratio;
  const int wtiles = (nb + Q4_QSA_WARP_BLOCKS - 1) / Q4_QSA_WARP_BLOCKS;
  if (nb <= topk || (int)blockIdx.x >= wtiles) {
    return;
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    n_selected[t] = 0;
  }
#pragma unroll
  for (int i = 0; i < Q_LOADS; ++i) {
    const int e = threadIdx.x + i * Q4_QSA_SCORE_THREADS;
    if (e < n_heads * Q4_QSA_HEAD_DIM) {
      qs[e / Q4_QSA_HEAD_DIM * Q4_QSA_Q_STRIDE + e % Q4_QSA_HEAD_DIM] =
          q4_f(qv[i]);
    }
  }
  __syncthreads();
  if (wt >= wtiles) {
    return;
  }
  uint4 *rows = key_rows + warp * Q4_QSA_WARP_ROWS;
  auto key_at = [&](int tile, int page_blk) -> long long {
    const int p = (tile * Q4_QSA_WARP_BLOCKS + lookup) * ratio;
    return ((long long)page_blk * pg.block_size + p % pg.block_size) / ratio *
           key_dim;
  };
  uint4 staged[Q4_QSA_WARP_LOADS];
  auto load_tile = [&](int tile, long long off) {
#pragma unroll
    for (int m = 0; m < Q4_QSA_WARP_LOADS; ++m) {
      const int b = 2 * m + (lane >> 4);
      const long long src = __shfl_sync(0xffffffffu, off, b);
      if (tile * Q4_QSA_WARP_BLOCKS + b < nb) {
        staged[m] = reinterpret_cast<const uint4 *>(block_keys + src)[lane & 15];
      }
    }
  };
  load_tile(wt, key_at(wt, blk));
  blk = wt + wstep < wtiles ? page_of(wt + wstep) : 0;
  const int mine = lane / Q4_QSA_HEAD_LANES;
  const int head0 = lane % Q4_QSA_HEAD_LANES;
  const int first_lane = lane - head0;
  for (;;) {
    const int next = wt + wstep;
    const long long next_off = next < wtiles ? key_at(next, blk) : 0;
    blk = next + wstep < wtiles ? page_of(next + wstep) : 0;
#pragma unroll
    for (int m = 0; m < Q4_QSA_WARP_LOADS; ++m) {
      const int b = 2 * m + (lane >> 4);
      if (wt * Q4_QSA_WARP_BLOCKS + b < nb) {
        rows[b * Q4_QSA_KEY_ROW_STRIDE + (lane & 15)] = staged[m];
      }
    }
    __syncwarp();
    if (next < wtiles) {
      load_tile(next, next_off);
    }
    const int j = wt * Q4_QSA_WARP_BLOCKS + mine;
    float dots[Q4_QSA_LANE_HEADS];
#pragma unroll
    for (int i = 0; i < Q4_QSA_LANE_HEADS; ++i) {
      dots[i] = 0.0f;
    }
    if (j < nb) {
      const uint4 *row = rows + mine * Q4_QSA_KEY_ROW_STRIDE;
      for (int c = 0; c < Q4_QSA_KEY_ROW_VECS; ++c) {
        const uint4 raw = row[c];
        float k[8];
        q4_load8(reinterpret_cast<const T *>(&raw), k);
#pragma unroll
        for (int i = 0; i < Q4_QSA_LANE_HEADS; ++i) {
          const int h = head0 + i * Q4_QSA_HEAD_LANES;
          if (h < n_heads) {
            const float4 *qh = reinterpret_cast<const float4 *>(
                qs + h * Q4_QSA_Q_STRIDE + c * 8);
            const float4 a = qh[0];
            const float4 b = qh[1];
            dots[i] = fmaf(a.x, k[0], dots[i]);
            dots[i] = fmaf(a.y, k[1], dots[i]);
            dots[i] = fmaf(a.z, k[2], dots[i]);
            dots[i] = fmaf(a.w, k[3], dots[i]);
            dots[i] = fmaf(b.x, k[4], dots[i]);
            dots[i] = fmaf(b.y, k[5], dots[i]);
            dots[i] = fmaf(b.z, k[6], dots[i]);
            dots[i] = fmaf(b.w, k[7], dots[i]);
          }
        }
      }
    }
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < Q4_QSA_MAX_INDEX_HEADS; ++h) {
      const float dot = __shfl_sync(0xffffffffu, dots[h / Q4_QSA_HEAD_LANES],
                                    first_lane + h % Q4_QSA_HEAD_LANES);
      if (h < n_heads) {
        total += fmaxf(dot, 0.0f);
      }
    }
    if (head0 == 0 && j < nb) {
      scores[(size_t)t * score_stride + j] =
          total * rsqrtf((float)Q4_QSA_HEAD_DIM);
    }
    if (next >= wtiles) {
      return;
    }
    __syncwarp();
    wt = next;
  }
}

__device__ __forceinline__ unsigned int q4_ordered(float v) {
  if (v != v) {
    return 0u;
  }
  const unsigned int bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Integer prefix sums keep output slots and threshold ties independent of warp arrival order.
__device__ __forceinline__ void q4_select_offsets(bool gt, bool eq, unsigned int *warp_tot,
                                                   unsigned int &above, unsigned int &equal,
                                                   unsigned int &gt_slot, unsigned int &eq_slot) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x / 32;
  const unsigned int bgt = __ballot_sync(0xffffffffu, gt);
  const unsigned int beq = __ballot_sync(0xffffffffu, eq);
  if (lane == 0) {
    warp_tot[warp] = (__popc(bgt) << Q4_SELECT_COUNT_BITS) | __popc(beq);
  }
  __syncthreads();
  if (warp == 0) {
    unsigned int count = lane < warps ? warp_tot[lane] : 0u;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const unsigned int before = __shfl_up_sync(0xffffffffu, count, offset);
      if (lane >= offset) {
        count += before;
      }
    }
    if (lane < warps) {
      warp_tot[lane] = count;
    }
  }
  __syncthreads();
  const unsigned int before = warp == 0 ? 0u : warp_tot[warp - 1];
  const unsigned int total = warp_tot[warps - 1];
  const unsigned int below = (1u << lane) - 1u;
  gt_slot = above + (before >> Q4_SELECT_COUNT_BITS) + __popc(bgt & below);
  eq_slot = equal + (before & Q4_SELECT_COUNT_MASK) + __popc(beq & below);
  above += total >> Q4_SELECT_COUNT_BITS;
  equal += total & Q4_SELECT_COUNT_MASK;
  __syncthreads();
}

__device__ void q4_emit_selection(const float *row, int nb, int topk, int *out,
                                   unsigned int threshold, unsigned int want_eq,
                                   unsigned int *warp_tot) {
  const unsigned int n_gt = topk - want_eq;
  unsigned int above = 0u, equal = 0u;
  for (int base = 0; base < nb; base += blockDim.x) {
    const int j = base + threadIdx.x;
    const unsigned int key = j < nb ? q4_ordered(row[j]) : 0u;
    const bool gt = j < nb && key > threshold;
    const bool eq = j < nb && key == threshold;
    unsigned int gt_slot, eq_slot;
    q4_select_offsets(gt, eq, warp_tot, above, equal, gt_slot, eq_slot);
    if (gt) {
      out[gt_slot] = j;
    }
    if (eq && eq_slot < want_eq) {
      out[n_gt + eq_slot] = j;
    }
  }
}

// Radix select over the order-preserving float bits: writes the indices of the
// topk largest of the first nb scores to out, with lower indices winning ties.
__device__ void q4_topk_radix_select(const float *row, int nb, int topk,
                                     int *out, unsigned int *hist,
                                     unsigned int *s_prefix,
                                     unsigned int *s_mask,
                                     unsigned int *s_remaining,
                                     unsigned int *warp_tot) {
  if (threadIdx.x == 0) {
    *s_prefix = 0u;
    *s_mask = 0u;
    *s_remaining = topk;
  }
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
      hist[i] = 0u;
    }
    __syncthreads();
    const unsigned int prefix = *s_prefix;
    const unsigned int mask = *s_mask;
    for (int j = threadIdx.x; j < nb; j += blockDim.x) {
      const unsigned int key = q4_ordered(row[j]);
      if ((key & mask) == prefix) {
        atomicAdd(&hist[(key >> shift) & 255u], 1u);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned int remaining = *s_remaining;
      unsigned int above = 0u;
      int digit = 255;
      for (; digit > 0; --digit) {
        if (above + hist[digit] >= remaining) {
          break;
        }
        above += hist[digit];
      }
      *s_remaining = remaining - above;
      *s_prefix = prefix | ((unsigned int)digit << shift);
      *s_mask = mask | (255u << shift);
    }
    __syncthreads();
  }
  q4_emit_selection(row, nb, topk, out, *s_prefix, *s_remaining, warp_tot);
}

// Per query row: the indices of the topk largest scores among the first nb
// complete blocks (all of them when nb <= topk).
__global__ void q4_qsa_topk_kernel(const float *__restrict__ scores,
                                   int score_stride, Q4Tokens l, Q4Paged pg,
                                   int ratio, int topk,
                                   int *__restrict__ selected,
                                   int *__restrict__ n_selected) {
  __shared__ unsigned int hist[256];
  __shared__ unsigned int s_prefix, s_mask, s_remaining;
  __shared__ unsigned int warp_tot[32];
  const int t = blockIdx.x;
  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  const int nb = pos < 0 ? 0 : (pos + 1) / ratio;
  int *out = selected + (size_t)t * topk;
  if (nb <= topk) {
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
      out[i] = i;
    }
    if (threadIdx.x == 0) {
      n_selected[t] = nb;
    }
    return;
  }
  const float *row = scores + (size_t)t * score_stride;
  q4_topk_radix_select(row, nb, topk, out, hist, &s_prefix, &s_mask,
                       &s_remaining, warp_tot);
  if (threadIdx.x == 0) {
    n_selected[t] = topk;
  }
}

#define Q4_QSA_TOPK_THREADS 1024
#define Q4_QSA_TOPK_DIGITS 256
// Counters are [digit][lane] so the lanes of a warp never contend on one.
#define Q4_QSA_TOPK_COUNT_STRIDE 33
#define Q4_QSA_TOPK_POOL_WORDS (Q4_QSA_TOPK_DIGITS * Q4_QSA_TOPK_COUNT_STRIDE)
// Members of the threshold prefix kept in shared memory (key and index words).
#define Q4_QSA_TOPK_MEMBERS 4096
#define Q4_QSA_TOPK_LOADS 4
static_assert(2 * Q4_QSA_TOPK_MEMBERS <= Q4_QSA_TOPK_POOL_WORDS,
              "members reuse the counter storage");

// Visits (index, score) of every block of the row with Q4_QSA_TOPK_LOADS
// float4 loads per thread in flight: one CTA per row has no other warps to
// hide the latency of a one-load-at-a-time loop. score_stride % 4 == 0.
template <typename F>
__device__ __forceinline__ void q4_scan_scores(const float *row, int nb,
                                               F &&visit) {
  const int nb4 = (nb + 3) / 4;
  for (int base = 0; base < nb4;
       base += Q4_QSA_TOPK_THREADS * Q4_QSA_TOPK_LOADS) {
    float4 vals[Q4_QSA_TOPK_LOADS];
#pragma unroll
    for (int u = 0; u < Q4_QSA_TOPK_LOADS; ++u) {
      const int i4 = base + u * Q4_QSA_TOPK_THREADS + threadIdx.x;
      vals[u] = i4 < nb4 ? reinterpret_cast<const float4 *>(row)[i4]
                         : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int u = 0; u < Q4_QSA_TOPK_LOADS; ++u) {
      const int j = (base + u * Q4_QSA_TOPK_THREADS + threadIdx.x) * 4;
      visit(j, vals[u].x);
      visit(j + 1, vals[u].y);
      visit(j + 2, vals[u].z);
      visit(j + 3, vals[u].w);
    }
  }
}

// The largest digit d with at least `remaining` entries in digits >= d, and
// the entries above it. The first 256 threads scan the counts from the top;
// every thread must call.
__device__ void q4_find_digit(const unsigned int *hist, unsigned int remaining,
                              unsigned int *warp_tot, unsigned int *s_digit,
                              unsigned int *s_above) {
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  unsigned int c = 0, incl = 0;
  if (t < Q4_QSA_TOPK_DIGITS) {
    c = hist[Q4_QSA_TOPK_DIGITS - 1 - t];
    incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const unsigned int up = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) {
        incl += up;
      }
    }
    if (lane == 31) {
      warp_tot[warp] = incl;
    }
  }
  __syncthreads();
  if (t < Q4_QSA_TOPK_DIGITS) {
    unsigned int before = 0;
    for (int w = 0; w < warp; ++w) {
      before += warp_tot[w];
    }
    const unsigned int total = before + incl;
    if (total >= remaining && total - c < remaining) {
      *s_digit = Q4_QSA_TOPK_DIGITS - 1 - t;
      *s_above = total - c;
    }
  }
  __syncthreads();
}

// Counts the digit (key >> shift) & 255 of every key whose bits above
// shift + 8 equal prefix into hist[0..255]; shift 24 takes every key.
__device__ void q4_count_digits(const float *row, int nb, unsigned int *pool,
                                unsigned int *hist, int shift,
                                unsigned int prefix) {
  const int lane = threadIdx.x & 31;
  for (int i = threadIdx.x; i < Q4_QSA_TOPK_POOL_WORDS; i += blockDim.x) {
    pool[i] = 0u;
  }
  __syncthreads();
  q4_scan_scores(row, nb, [&](int j, float score) {
    if (j < nb) {
      const unsigned int key = q4_ordered(score);
      if (shift == 24 || (key >> (shift + 8)) == prefix) {
        const unsigned int digit = (key >> shift) & 255u;
        atomicAdd(&pool[digit * Q4_QSA_TOPK_COUNT_STRIDE + lane], 1u);
      }
    }
  });
  __syncthreads();
  if (threadIdx.x < Q4_QSA_TOPK_DIGITS) {
    unsigned int sum = 0;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
      sum += pool[threadIdx.x * Q4_QSA_TOPK_COUNT_STRIDE + l];
    }
    hist[threadIdx.x] = sum;
  }
  __syncthreads();
}

struct Q4TopkShared {
  unsigned int pool[Q4_QSA_TOPK_POOL_WORDS];
  unsigned int hist[Q4_QSA_TOPK_DIGITS];
  unsigned int warp_tot[Q4_QSA_TOPK_THREADS / 32];
  unsigned int digit, above, members, prefix, mask, remaining;
};

// q4_qsa_topk_kernel's selection of one row of more than topk blocks with two
// 8-bit digit histograms narrowing the row to one 16-bit prefix, a scan that
// gathers its members, and a radix select over the members in shared memory.
// A prefix with more members than fit falls back to the full-row radix select.
__device__ __forceinline__ void q4_topk_prefix_row(const float *row, int nb,
                                                   int topk, int *out,
                                                   int *n_sel,
                                                   Q4TopkShared &sh) {
  unsigned int *pool = sh.pool;
  unsigned int *hist = sh.hist;
  unsigned int *warp_tot = sh.warp_tot;
  unsigned int &s_digit = sh.digit, &s_above = sh.above,
               &s_members = sh.members, &s_prefix = sh.prefix,
               &s_mask = sh.mask, &s_remaining = sh.remaining;
  const int lane = threadIdx.x & 31;
  q4_count_digits(row, nb, pool, hist, 24, 0u);
  q4_find_digit(hist, topk, warp_tot, &s_digit, &s_above);
  const unsigned int d1 = s_digit;
  const unsigned int above1 = s_above;
  q4_count_digits(row, nb, pool, hist, 16, d1);
  q4_find_digit(hist, topk - above1, warp_tot, &s_digit, &s_above);
  const unsigned int prefix16 = (d1 << 8) | s_digit;
  const unsigned int need = topk - above1 - s_above;
  if (threadIdx.x == 0) {
    s_members = 0u;
  }
  __syncthreads();
  unsigned int *member_key = pool;
  q4_scan_scores(row, nb, [&](int j, float score) {
    const bool valid = j < nb;
    const unsigned int key = valid ? q4_ordered(score) : 0u;
    const unsigned int top16 = key >> 16;
    const bool member = valid && top16 == prefix16;
    const unsigned int ballot = __ballot_sync(0xffffffffu, member);
    unsigned int first = 0;
    if (ballot != 0u) {
      if (lane == __ffs(ballot) - 1) {
        first = atomicAdd(&s_members, __popc(ballot));
      }
      first = __shfl_sync(0xffffffffu, first, __ffs(ballot) - 1);
    }
    if (member) {
      const unsigned int slot = first + __popc(ballot & ((1u << lane) - 1u));
      if (slot < Q4_QSA_TOPK_MEMBERS) {
        member_key[slot] = key;
      }
    }
  });
  __syncthreads();
  const unsigned int members = s_members;
  if (members > Q4_QSA_TOPK_MEMBERS) {
    q4_topk_radix_select(row, nb, topk, out, hist, &s_prefix, &s_mask,
                         &s_remaining, warp_tot);
    __syncthreads();
    if (threadIdx.x == 0) {
      *n_sel = topk;
    }
    return;
  }
  if (threadIdx.x == 0) {
    s_prefix = prefix16 << 16;
    s_mask = 0xffff0000u;
    s_remaining = need;
  }
  __syncthreads();
  for (int shift = 8; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < Q4_QSA_TOPK_DIGITS; i += blockDim.x) {
      hist[i] = 0u;
    }
    __syncthreads();
    const unsigned int prefix = s_prefix;
    const unsigned int mask = s_mask;
    for (unsigned int i = threadIdx.x; i < members; i += blockDim.x) {
      const unsigned int key = member_key[i];
      if ((key & mask) == prefix) {
        atomicAdd(&hist[(key >> shift) & 255u], 1u);
      }
    }
    __syncthreads();
    q4_find_digit(hist, s_remaining, warp_tot, &s_digit, &s_above);
    if (threadIdx.x == 0) {
      s_remaining -= s_above;
      s_prefix = prefix | (s_digit << shift);
      s_mask = mask | (255u << shift);
    }
    __syncthreads();
  }
  q4_emit_selection(row, nb, topk, out, s_prefix, s_remaining, warp_tot);
  __syncthreads();
  if (threadIdx.x == 0) {
    *n_sel = topk;
  }
}

// Per query row, q4_topk_prefix_row. score_stride must be a multiple of 4.
__global__ void __launch_bounds__(Q4_QSA_TOPK_THREADS)
q4_qsa_topk_prefix_kernel(const float *__restrict__ scores, int score_stride,
                        Q4Tokens l, Q4Paged pg, int ratio, int topk,
                        int *__restrict__ selected,
                        int *__restrict__ n_selected) {
  __shared__ Q4TopkShared sh;
  const int t = blockIdx.x;
  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  const int nb = pos < 0 ? 0 : (pos + 1) / ratio;
  int *out = selected + (size_t)t * topk;
  if (nb <= topk) {
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
      out[i] = i;
    }
    if (threadIdx.x == 0) {
      n_selected[t] = nb;
    }
    return;
  }
  q4_topk_prefix_row(scores + (size_t)t * score_stride, nb, topk, out,
                     n_selected + t, sh);
}

// Scores per top-k part: longer rows split into parts whose local top-k the
// last part of the row to finish merges.
#define Q4_QSA_PART_BLOCKS 8192
// Keys a thread holds in registers at most, for a part or the merge.
#define Q4_QSA_SEL_KEYS (Q4_QSA_PART_BLOCKS / Q4_QSA_TOPK_THREADS)
// Candidates the merging part holds.
#define Q4_QSA_MERGE_KEYS Q4_QSA_PART_BLOCKS
// Rows of at most Q4_QSA_PART_BLOCKS blocks select in one CTA.
#define Q4_QSA_SELECT_SMALL true
// Longer rows select in parts; off, both fall back to q4_topk_prefix_row.
#define Q4_QSA_SELECT_LONG true
// Up to here one CTA scanning the row (q4_topk_prefix_row) beats two parts.
#define Q4_QSA_LONG_BLOCKS (2 * Q4_QSA_PART_BLOCKS)
// Digit counter columns: lane l counts in column l % Q4_QSA_SEL_COLS.
#define Q4_QSA_SEL_COLS 8
#define Q4_QSA_SEL_STRIDE (Q4_QSA_SEL_COLS + 1)
// Digit bins per lane of the search, padded so its loads hit distinct banks.
#define Q4_QSA_SEL_BINS 8
#define Q4_QSA_SEL_BIN_STRIDE (Q4_QSA_SEL_BINS + 1)

struct Q4SelectShared {
  unsigned int pool[Q4_QSA_TOPK_DIGITS * Q4_QSA_SEL_STRIDE];
  unsigned int hist[32 * Q4_QSA_SEL_BIN_STRIDE];
  unsigned int warp_and[Q4_QSA_TOPK_THREADS / 32];
  unsigned int warp_or[Q4_QSA_TOPK_THREADS / 32];
  unsigned int digit, above;
  int last;
};

// Selects the topk largest of n keys (topk < n <= K * blockDim.x), K per
// thread in registers: load(p) gives key p, emit(slot, p, key) receives each
// of slots 0..topk-1 once, all keys above the threshold and the first equal
// to it as needed. Radix passes of up to 8 bits start below the leading bits
// every key shares. The pool must start zeroed and is left zeroed. Every
// thread calls.
template <int K, typename Load, typename Emit>
__device__ __forceinline__ void q4_reg_select(int n, unsigned int topk,
                                              Q4SelectShared &s, Load &&load,
                                              Emit &&emit) {
  const int lane = threadIdx.x & 31;
  const int col = threadIdx.x % Q4_QSA_SEL_COLS;
  unsigned int key[K];
  unsigned int valid = 0u, all_and = 0xffffffffu, all_or = 0u;
#pragma unroll
  for (int u = 0; u < K; ++u) {
    const int p = threadIdx.x + u * Q4_QSA_TOPK_THREADS;
    key[u] = 0u;
    if (p < n) {
      key[u] = load(p);
      valid |= 1u << u;
      all_and &= key[u];
      all_or |= key[u];
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    all_and &= __shfl_xor_sync(0xffffffffu, all_and, o);
    all_or |= __shfl_xor_sync(0xffffffffu, all_or, o);
  }
  if (lane == 0) {
    s.warp_and[threadIdx.x >> 5] = all_and;
    s.warp_or[threadIdx.x >> 5] = all_or;
  }
  __syncthreads();
  all_and = s.warp_and[lane];
  all_or = s.warp_or[lane];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    all_and &= __shfl_xor_sync(0xffffffffu, all_and, o);
    all_or |= __shfl_xor_sync(0xffffffffu, all_or, o);
  }
  int hi = 32 - __clz(all_and ^ all_or);
  unsigned int mask = hi == 32 ? 0u : 0xffffffffu << hi;
  unsigned int prefix = all_and & mask;
  unsigned int remaining = topk;
  while (hi > 0) {
    const int shift = max(hi - 8, 0);
    const unsigned int digits = (1u << (hi - shift)) - 1u;
#pragma unroll
    for (int u = 0; u < K; ++u) {
      if (((valid >> u) & 1u) && (key[u] & mask) == prefix) {
        atomicAdd(&s.pool[((key[u] >> shift) & digits) * Q4_QSA_SEL_STRIDE +
                          col],
                  1u);
      }
    }
    __syncthreads();
    if (threadIdx.x < Q4_QSA_TOPK_DIGITS) {
      unsigned int *cols = s.pool + threadIdx.x * Q4_QSA_SEL_STRIDE;
      unsigned int sum = 0u;
#pragma unroll
      for (int c = 0; c < Q4_QSA_SEL_COLS; ++c) {
        sum += cols[c];
        cols[c] = 0u;
      }
      s.hist[threadIdx.x / Q4_QSA_SEL_BINS * Q4_QSA_SEL_BIN_STRIDE +
             threadIdx.x % Q4_QSA_SEL_BINS] = sum;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
      unsigned int c[Q4_QSA_SEL_BINS];
      unsigned int lane_sum = 0u;
#pragma unroll
      for (int j = 0; j < Q4_QSA_SEL_BINS; ++j) {
        c[j] = s.hist[lane * Q4_QSA_SEL_BIN_STRIDE + j];
        lane_sum += c[j];
      }
      unsigned int incl = lane_sum;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const unsigned int down = __shfl_down_sync(0xffffffffu, incl, o);
        if (lane + o < 32) {
          incl += down;
        }
      }
      unsigned int acc = incl - lane_sum;
      if (acc < remaining && incl >= remaining) {
#pragma unroll
        for (int j = Q4_QSA_SEL_BINS - 1; j >= 0; --j) {
          if (acc < remaining && acc + c[j] >= remaining) {
            s.digit = lane * Q4_QSA_SEL_BINS + j;
            s.above = acc;
          }
          acc += c[j];
        }
      }
    }
    __syncthreads();
    remaining -= s.above;
    prefix |= s.digit << shift;
    mask |= digits << shift;
    hi = shift;
  }
  const unsigned int n_gt = topk - remaining;
  unsigned int above = 0u, equal = 0u;
#pragma unroll
  for (int u = 0; u < K; ++u) {
    const bool on = (valid >> u) & 1u;
    const bool gt = on && key[u] > prefix;
    const bool eq = on && key[u] == prefix;
    unsigned int gt_slot, eq_slot;
    q4_select_offsets(gt, eq, s.warp_and, above, equal, gt_slot, eq_slot);
    const int p = threadIdx.x + u * Q4_QSA_TOPK_THREADS;
    if (gt) {
      emit(gt_slot, p, key[u]);
    }
    if (eq && eq_slot < remaining) {
      emit(n_gt + eq_slot, p, key[u]);
    }
  }
}

// q4_reg_select with the fewest keys per thread that hold n.
template <typename Load, typename Emit>
__device__ __forceinline__ void q4_select(int n, unsigned int topk,
                                          Q4SelectShared &s, Load &&load,
                                          Emit &&emit) {
  if (n <= Q4_QSA_TOPK_THREADS) {
    q4_reg_select<1>(n, topk, s, load, emit);
  } else if (n <= 2 * Q4_QSA_TOPK_THREADS) {
    q4_reg_select<2>(n, topk, s, load, emit);
  } else if (n <= 4 * Q4_QSA_TOPK_THREADS) {
    q4_reg_select<4>(n, topk, s, load, emit);
  } else {
    q4_reg_select<Q4_QSA_SEL_KEYS>(n, topk, s, load, emit);
  }
}

// Per query row, the same selection as q4_qsa_topk_prefix_kernel with the
// scores in registers. A row of at most Q4_QSA_PART_BLOCKS blocks is one part;
// a row of more than Q4_QSA_LONG_BLOCKS splits into parts (grid x) that each
// pick their local topk, write the candidates (key, index) over the start of
// their own already-read scores and count themselves in n_selected, which the
// score kernel zeroed; the last part of the row to finish selects among all
// candidates. Rows in between run q4_topk_prefix_row. The min block count
// keeps ptxas from squeezing to 32 registers and spilling.
template <bool Small, bool Long>
__global__ void __launch_bounds__(Q4_QSA_TOPK_THREADS, 1)
q4_qsa_topk_parts_kernel(float *__restrict__ scores, int score_stride,
                         Q4Tokens l, Q4Paged pg, int ratio, int topk,
                         int *__restrict__ selected,
                         int *__restrict__ n_selected) {
  __shared__ union {
    Q4TopkShared prefix;
    Q4SelectShared sel;
  } sh;
  const int t = blockIdx.y;
  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  const int nb = pos < 0 ? 0 : (pos + 1) / ratio;
  int *out = selected + (size_t)t * topk;
  float *row = scores + (size_t)t * score_stride;
  const bool small = nb <= Q4_QSA_PART_BLOCKS;
  if (nb <= topk || (small ? !Small : (!Long || nb <= Q4_QSA_LONG_BLOCKS))) {
    if (blockIdx.x != 0) {
      return;
    }
    if (nb <= topk) {
      for (int i = threadIdx.x; i < nb; i += blockDim.x) {
        out[i] = i;
      }
      if (threadIdx.x == 0) {
        n_selected[t] = nb;
      }
      return;
    }
    q4_topk_prefix_row(row, nb, topk, out, n_selected + t, sh.prefix);
    return;
  }
  Q4SelectShared &s = sh.sel;
  const int parts =
      small ? 1 : (nb + Q4_QSA_PART_BLOCKS - 1) / Q4_QSA_PART_BLOCKS;
  const int part = blockIdx.x;
  if (part >= parts) {
    return;
  }
  const int span = ((nb + parts - 1) / parts + 3) & ~3;
  const int begin = part * span;
  const int n = min(span, nb - begin);
  for (int i = threadIdx.x; i < Q4_QSA_TOPK_DIGITS * Q4_QSA_SEL_STRIDE;
       i += blockDim.x) {
    s.pool[i] = 0u;
  }
  const float *mine = row + begin;
  auto load = [&](int p) { return q4_ordered(mine[p]); };
  if (parts == 1) {
    q4_select(n, topk, s, load,
              [&](unsigned int slot, int p, unsigned int) { out[slot] = p; });
    if (threadIdx.x == 0) {
      n_selected[t] = topk;
    }
    return;
  }
  unsigned int *cand = reinterpret_cast<unsigned int *>(row + begin);
  q4_select(n, topk, s, load, [&](unsigned int slot, int p, unsigned int key) {
    cand[slot] = key;
    cand[topk + slot] = begin + p;
  });
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    s.last = atomicAdd(&n_selected[t], 1) == parts - 1;
    __threadfence();
  }
  __syncthreads();
  if (!s.last) {
    return;
  }
  auto cand_at = [&](int c) {
    const int from = c / topk;
    return reinterpret_cast<const unsigned int *>(row + from * span) +
           (c - from * topk);
  };
  unsigned int *pick = s.pool;
  q4_select(parts * topk, topk, s, [&](int c) { return __ldcg(cand_at(c)); },
            [&](unsigned int slot, int c, unsigned int) { pick[slot] = c; });
  __syncthreads();
  for (int slot = threadIdx.x; slot < topk; slot += blockDim.x) {
    out[slot] = (int)__ldcg(cand_at(pick[slot]) + topk);
  }
  if (threadIdx.x == 0) {
    n_selected[t] = topk;
  }
}

// Sparse GQA attention of each query over its selected blocks plus the
// incomplete tail. Grid: (tokens, kv_heads, splits); each split covers a
// contiguous chunk of the token's item list and writes partial (max, sum, acc)
// when splits > 1. Head dim is fixed at 256: each lane owns 8 dims.
// flashinfer_layout: K and V are [blocks, kv_heads, block_size, 256]; otherwise
// K is [blocks, kv_heads, 256/8, block_size, 8] and V is [blocks, kv_heads,
// 256, block_size].
template <typename T>
__global__ void __launch_bounds__(Q4_ATTN_WARPS * 32) q4_qsa_attention_kernel(
    const T *__restrict__ q, const T *__restrict__ k_cache,
    const T *__restrict__ v_cache, Q4Tokens l, Q4Paged pg,
    const int *__restrict__ selected, const int *__restrict__ n_selected,
    int topk, int ratio, int n_q_heads, int n_kv_heads, int items_per_split,
    int interleaved, float scale, int flashinfer_layout, T *__restrict__ out,
    float *__restrict__ part_acc, float *__restrict__ part_ml) {
  const int t = blockIdx.x;
  const int g = blockIdx.y;
  const int split = blockIdx.z;
  const int splits = gridDim.z;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = n_q_heads / n_kv_heads;

  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  int n_block_items = 0;
  int n_items = 0;
  int tail_start = 0;
  if (pos >= 0) {
    const int nb = (pos + 1) / ratio;
    n_block_items = n_selected[t] * ratio;
    tail_start = nb * ratio;
    n_items = n_block_items + (pos + 1 - tail_start);
  }
  // Interleaved splits take items split, split + splits, ...: a short context still spreads over every CTA.
  const int begin = interleaved ? split : split * items_per_split;
  const int end = interleaved ? n_items : min(n_items, begin + items_per_split);
  const int stride = interleaved ? splits : 1;

  float qv[Q4_ATTN_MAX_HEADS_PER_WARP][8];
  float acc[Q4_ATTN_MAX_HEADS_PER_WARP][8];
  float m[Q4_ATTN_MAX_HEADS_PER_WARP];
  float s[Q4_ATTN_MAX_HEADS_PER_WARP];
  int n_heads_here = 0;
#pragma unroll
  for (int hh = 0; hh < Q4_ATTN_MAX_HEADS_PER_WARP; ++hh) {
    const int h = warp + hh * Q4_ATTN_WARPS;
    m[hh] = -FLT_MAX;
    s[hh] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[hh][i] = 0.0f;
      qv[hh][i] = 0.0f;
    }
    if (h < group) {
      n_heads_here = hh + 1;
      const int qh = g * group + h;
      q4_load8(q + ((size_t)t * n_q_heads + qh) * Q4_ATTN_HEAD_DIM + lane * 8,
               qv[hh]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        qv[hh][i] *= scale;
      }
    }
  }

  const size_t head_stride_fi = (size_t)pg.block_size * Q4_ATTN_HEAD_DIM;
  for (int it0 = begin; it0 < end; it0 += Q4_ATTN_ITEMS * stride) {
    // Resolve and load a batch of items up front so the dependent loads overlap
    const T *kp[Q4_ATTN_ITEMS];
    const T *vp[Q4_ATTN_ITEMS];
    bool live[Q4_ATTN_ITEMS];
#pragma unroll
    for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
      live[j] = it0 + j * stride < end;
      const int it = live[j] ? it0 + j * stride : it0;
      int p;
      if (it < n_block_items) {
        p = selected[(size_t)t * topk + it / ratio] * ratio + it % ratio;
      } else {
        p = tail_start + (it - n_block_items);
      }
      const int blk = pg.block_tables[(size_t)seq * pg.max_blocks_per_seq +
                                      p / pg.block_size];
      const int off = p % pg.block_size;
      const size_t head_base = (size_t)blk * n_kv_heads + g;
      if (flashinfer_layout) {
        const size_t base = head_base * head_stride_fi +
                            (size_t)off * Q4_ATTN_HEAD_DIM + lane * 8;
        kp[j] = k_cache + base;
        vp[j] = v_cache + base;
      } else {
        kp[j] =
            k_cache +
            (head_base * (Q4_ATTN_HEAD_DIM / 8) + lane) * pg.block_size * 8 +
            (size_t)off * 8;
        vp[j] = v_cache +
                (head_base * Q4_ATTN_HEAD_DIM + lane * 8) * pg.block_size + off;
      }
    }
    float kf[Q4_ATTN_ITEMS][8];
    float vf[Q4_ATTN_ITEMS][8];
#pragma unroll
    for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
      q4_load8(kp[j], kf[j]);
      if (flashinfer_layout) {
        q4_load8(vp[j], vf[j]);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          vf[j][i] = q4_f(vp[j][(size_t)i * pg.block_size]);
        }
      }
    }
#pragma unroll
    for (int hh = 0; hh < Q4_ATTN_MAX_HEADS_PER_WARP; ++hh) {
      if (hh < n_heads_here) {
        float dot[Q4_ATTN_ITEMS];
#pragma unroll
        for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
          dot[j] = 0.0f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            dot[j] = fmaf(qv[hh][i], kf[j][i], dot[j]);
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
          for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
            dot[j] += __shfl_xor_sync(0xffffffff, dot[j], o);
          }
        }
        float m_new = m[hh];
#pragma unroll
        for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
          if (live[j]) {
            m_new = fmaxf(m_new, dot[j]);
          }
        }
        const float corr = __expf(m[hh] - m_new);
        float psum = 0.0f;
        float pj[Q4_ATTN_ITEMS];
#pragma unroll
        for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
          pj[j] = live[j] ? __expf(dot[j] - m_new) : 0.0f;
          psum += pj[j];
        }
        s[hh] = s[hh] * corr + psum;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float a = acc[hh][i] * corr;
#pragma unroll
          for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
            a = fmaf(pj[j], vf[j][i], a);
          }
          acc[hh][i] = a;
        }
        m[hh] = m_new;
      }
    }
  }

#pragma unroll
  for (int hh = 0; hh < Q4_ATTN_MAX_HEADS_PER_WARP; ++hh) {
    if (hh >= n_heads_here) {
      continue;
    }
    const int qh = g * (n_q_heads / n_kv_heads) + warp + hh * Q4_ATTN_WARPS;
    if (splits == 1) {
      const float inv = s[hh] > 0.0f ? 1.0f / s[hh] : 0.0f;
      T *o = out + ((size_t)t * n_q_heads + qh) * Q4_ATTN_HEAD_DIM + lane * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        o[i] = q4_t<T>(acc[hh][i] * inv);
      }
    } else {
      const size_t row = ((size_t)t * n_q_heads + qh) * splits + split;
      float *a = part_acc + row * Q4_ATTN_HEAD_DIM + lane * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        a[i] = acc[hh][i];
      }
      if (lane == 0) {
        part_ml[row * 2] = m[hh];
        part_ml[row * 2 + 1] = s[hh];
      }
    }
  }
}

template <typename T>
__global__ void
q4_qsa_attention_reduce_kernel(const float *__restrict__ part_acc,
                               const float *__restrict__ part_ml, int splits,
                               T *__restrict__ out) {
  const size_t row = blockIdx.x;
  const int d = threadIdx.x;
  float m = -FLT_MAX;
  for (int sp = 0; sp < splits; ++sp) {
    const float ms = part_ml[(row * splits + sp) * 2];
    if (part_ml[(row * splits + sp) * 2 + 1] > 0.0f) {
      m = fmaxf(m, ms);
    }
  }
  float total = 0.0f;
  float acc = 0.0f;
  for (int sp = 0; sp < splits; ++sp) {
    const float ss = part_ml[(row * splits + sp) * 2 + 1];
    if (ss <= 0.0f) {
      continue;
    }
    const float w = __expf(part_ml[(row * splits + sp) * 2] - m);
    total = fmaf(ss, w, total);
    acc = fmaf(part_acc[(row * splits + sp) * Q4_ATTN_HEAD_DIM + d], w, acc);
  }
  out[row * Q4_ATTN_HEAD_DIM + d] = q4_t<T>(total > 0.0f ? acc / total : 0.0f);
}

// Launcher dtype codes: 0 = f16, 1 = bf16, 2 = f32.

#define Q4_DISPATCH(dtype, ...)                                                \
  do {                                                                         \
    if ((dtype) == 0) {                                                        \
      using scalar_t = __half;                                                 \
      __VA_ARGS__;                                                             \
    } else if ((dtype) == 1) {                                                 \
      using scalar_t = __nv_bfloat16;                                          \
      __VA_ARGS__;                                                             \
    } else {                                                                   \
      using scalar_t = float;                                                  \
      __VA_ARGS__;                                                             \
    }                                                                          \
  } while (0)

#define Q4_DISPATCH_HALF(dtype, ...)                                           \
  do {                                                                         \
    if ((dtype) == 0) {                                                        \
      using scalar_t = __half;                                                 \
      __VA_ARGS__;                                                             \
    } else {                                                                   \
      using scalar_t = __nv_bfloat16;                                          \
      __VA_ARGS__;                                                             \
    }                                                                          \
  } while (0)

static inline int q4_row_threads(int hidden) {
  int threads = 32;
  while (threads < 512 && threads * 4 < hidden) {
    threads <<= 1;
  }
  return threads;
}

extern "C" void qwen4_hc_norm(const void *x, const float *weight, void *out,
                              int rows, int hc, int hidden, float eps,
                              int dtype, int64_t stream) {
  if (rows == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  Q4_DISPATCH(dtype, q4_hc_norm_kernel<scalar_t>
              <<<rows, q4_row_threads(hidden), 0, s>>>((const scalar_t *)x,
                                                       weight, (scalar_t *)out,
                                                       hc, hidden, eps));
}

extern "C" void qwen4_mtp_add_hc_norm(const void *hidden_in, const void *embeds,
                                      const float *weight, void *res_out,
                                      void *xn_out, int rows, int hc,
                                      int hidden, float eps, int dtype,
                                      int64_t stream) {
  if (rows == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  Q4_DISPATCH(dtype, q4_mtp_add_hc_norm_kernel<scalar_t>
              <<<rows, q4_row_threads(hidden), 0, s>>>(
                  (const scalar_t *)hidden_in, (const scalar_t *)embeds, weight,
                  (scalar_t *)res_out, (scalar_t *)xn_out, hc, hidden, eps));
}

extern "C" void qwen4_hc_mix(const void *xn, const void *gate, void *out,
                             int tokens, int hc, int hidden, int dtype,
                             int64_t stream) {
  const size_t total = (size_t)tokens * hidden;
  if (total == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int threads = 256;
  const unsigned int blocks = (total + threads - 1) / threads;
  Q4_DISPATCH(dtype, q4_hc_mix_kernel<scalar_t><<<blocks, threads, 0, s>>>(
                         (const scalar_t *)xn, (const scalar_t *)gate,
                         (scalar_t *)out, total, hc, hidden));
}

extern "C" void qwen4_hc_combine(const void *res, const void *block_out,
                                 const void *inject, void *res_out,
                                 const float *next_weight, void *xn_out,
                                 int rows, int hc, int hidden, float eps,
                                 int dtype, int64_t stream) {
  if (rows == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  Q4_DISPATCH(dtype, q4_hc_combine_kernel<scalar_t>
              <<<rows, q4_row_threads(hidden), 0, s>>>(
                  (const scalar_t *)res, (const scalar_t *)block_out,
                  (const scalar_t *)inject, (scalar_t *)res_out, next_weight,
                  (scalar_t *)xn_out, hc, hidden, eps));
}

extern "C" void qwen4_ple_hash(const unsigned int *tokens, Q4Tokens layout,
                               const float *hist_pool,
                               const unsigned int *slots, int hist_len,
                               const Q4PleHashParams *params,
                               long long *rows_out, int64_t stream) {
  if (layout.n_tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int threads = 128;
  q4_ple_hash_kernel<<<(layout.n_tokens + threads - 1) / threads, threads, 0,
                       s>>>(tokens, layout, hist_pool, slots, hist_len, *params,
                            rows_out);
}

extern "C" void qwen4_ple_hist_update(const unsigned int *tokens,
                                      Q4Tokens layout, float *hist_pool,
                                      const unsigned int *slots, int hist_len,
                                      int64_t stream) {
  if (layout.n_seqs == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  q4_ple_hist_update_kernel<<<(layout.n_seqs + 63) / 64, 64, 0, s>>>(
      tokens, layout, hist_pool, slots, hist_len);
}

extern "C" void qwen4_ple_gather(const long long *rows, int n_lookups,
                                 const unsigned long long *shard_ptrs,
                                 const long long *shard_starts, int n_shards,
                                 int head_dim, void *out, int64_t stream) {
  if (n_lookups == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int warps = 8;
  q4_ple_gather_kernel<<<(n_lookups + warps - 1) / warps, warps * 32, 0, s>>>(
      rows, n_lookups, shard_ptrs, shard_starts, n_shards, head_dim,
      (unsigned short *)out);
}

extern "C" void qwen4_ple_gather_quant(const long long *rows, int n_lookups,
                                       const unsigned char *data,
                                       const void *scales, int head_dim,
                                       int format, void *out, int64_t stream) {
  if (n_lookups == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int warps = 8;
  q4_ple_gather_quant_kernel<<<(n_lookups + warps - 1) / warps, warps * 32, 0,
                               s>>>(rows, n_lookups, data,
                                    (const __half *)scales, head_dim, format,
                                    (__nv_bfloat16 *)out);
}

extern "C" void qwen4_ple_gate(const void *key, const void *hidden_states,
                               const void *value, const float *w_key,
                               const float *w_query, const float *w_conv,
                               void *gated_out, void *normed_out, int tokens,
                               int hc, int hidden, float eps, int dtype,
                               int64_t stream) {
  if (tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  Q4_DISPATCH(dtype, q4_ple_gate_kernel<scalar_t><<<tokens, 512, 0, s>>>(
                         (const scalar_t *)key, (const scalar_t *)hidden_states,
                         (const scalar_t *)value, w_key, w_query, w_conv,
                         (scalar_t *)gated_out, (scalar_t *)normed_out, hc,
                         hidden, eps));
}

extern "C" void qwen4_ple_conv(const void *normed, const void *gated,
                               const void *residual, const void *weight,
                               void *state_pool, const unsigned int *slots,
                               void *out, Q4Tokens layout, int channels,
                               int kernel_size, int dilation, int state_len,
                               int dtype, int64_t stream) {
  if (layout.n_tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int threads = 256;
  const size_t total = (size_t)layout.n_tokens * channels;
  const unsigned int blocks = (total + threads - 1) / threads;
  const size_t state_total = (size_t)layout.n_seqs * channels;
  const unsigned int state_blocks = (state_total + threads - 1) / threads;
  Q4_DISPATCH(dtype, {
    q4_ple_conv_kernel<scalar_t><<<blocks, threads, 0, s>>>(
        (const scalar_t *)normed, (const scalar_t *)gated,
        (const scalar_t *)residual, (const scalar_t *)weight,
        (const scalar_t *)state_pool, slots, (scalar_t *)out, layout, channels,
        kernel_size, dilation, state_len);
    q4_ple_conv_state_update_kernel<scalar_t><<<state_blocks, threads, 0, s>>>(
        (const scalar_t *)normed, (scalar_t *)state_pool, slots, layout,
        channels, state_len);
  });
}

extern "C" void qwen4_qsa_aux_write(const void *raw_key, const void *cos,
                                    const void *sin,
                                    const long long *slot_mapping, void *aux,
                                    int n_tokens, int key_dim, int half_rot,
                                    int aux_dim, int dtype, int64_t stream) {
  if (n_tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  if (aux_dim == key_dim + 2 * half_rot) {
    Q4_DISPATCH_HALF(dtype,
                     q4_qsa_aux_write_kernel<scalar_t, false><<<n_tokens, 128, 0, s>>>(
                         (const scalar_t *)raw_key, (const scalar_t *)cos,
                         (const scalar_t *)sin, slot_mapping, (scalar_t *)aux,
                         n_tokens, key_dim, half_rot, aux_dim));
  } else {
    Q4_DISPATCH_HALF(dtype,
                     q4_qsa_aux_write_kernel<scalar_t, true><<<n_tokens, 128, 0, s>>>(
                         (const scalar_t *)raw_key, (const scalar_t *)cos,
                         (const scalar_t *)sin, slot_mapping, (scalar_t *)aux,
                         n_tokens, key_dim, half_rot, aux_dim));
  }
}

extern "C" void qwen4_qsa_finalize(const void *aux, void *block_keys,
                                   Q4Tokens layout, Q4Paged paged,
                                   const float *norm_weight, int ratio,
                                   int half_rot, int aux_dim, float eps,
                                   int dtype, int64_t stream) {
  if (layout.n_tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int warps = 8;
  if (aux_dim == Q4_QSA_HEAD_DIM + 2 * half_rot) {
    Q4_DISPATCH_HALF(
        dtype, q4_qsa_finalize_kernel<scalar_t, false>
        <<<(layout.n_tokens + warps - 1) / warps, warps * 32, 0, s>>>(
            (const scalar_t *)aux, (scalar_t *)block_keys, layout, paged,
            norm_weight, ratio, half_rot, aux_dim, eps));
  } else {
    Q4_DISPATCH_HALF(
        dtype, q4_qsa_finalize_kernel<scalar_t, true>
        <<<(layout.n_tokens + warps - 1) / warps, warps * 32, 0, s>>>(
            (const scalar_t *)aux, (scalar_t *)block_keys, layout, paged,
            norm_weight, ratio, half_rot, aux_dim, eps));
  }
}

extern "C" void qwen4_qsa_raw_tail(Q4RawTail args, Q4Tokens layout, Q4Paged paged,
                                   int half_rot, float eps, int dtype,
                                   int64_t stream) {
  if (layout.n_tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int warps = 8;
  Q4_DISPATCH_HALF(dtype, {
    q4_qsa_tail_finalize_kernel<scalar_t>
        <<<(layout.n_tokens + warps - 1) / warps, warps * 32, 0, s>>>(
            args, layout, paged, half_rot, eps);
    q4_qsa_tail_update_kernel<scalar_t><<<layout.n_seqs, 128, 0, s>>>(
        args, layout, paged, half_rot);
  });
}

// Rows of a vocab-sharded embedding table: a token owned by another rank leaves a zero row for the all-reduce to fill.
__global__ void q4_embed_shard_kernel(const unsigned int *ids, const uint4 *weight,
                                      uint4 *out, int tokens, int vecs,
                                      long long start, long long rows) {
  const int t = blockIdx.x;
  if (t >= tokens) {
    return;
  }
  const long long local = (long long)ids[t] - start;
  const bool owned = local >= 0 && local < rows;
  const uint4 *src = weight + (owned ? local : 0) * vecs;
  uint4 *dst = out + (size_t)t * vecs;
  for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
    dst[i] = owned ? src[i] : make_uint4(0, 0, 0, 0);
  }
}

extern "C" void qwen4_embed_shard(const unsigned int *ids, const void *weight,
                                  void *out, int tokens, int hidden_vecs,
                                  long long start, long long rows,
                                  int64_t stream) {
  if (tokens == 0) {
    return;
  }
  q4_embed_shard_kernel<<<tokens, 256, 0, (cudaStream_t)stream>>>(
      ids, (const uint4 *)weight, (uint4 *)out, tokens, hidden_vecs, start, rows);
}

// Parts of a row q4_qsa_topk_parts_kernel can merge, or 0 when it cannot take
// this stride and topk: every part must hold its 2 * topk candidate words.
static int q4_qsa_select_parts(int score_stride, int topk) {
  if (!(Q4_QSA_SELECT_SMALL || Q4_QSA_SELECT_LONG) || score_stride <= topk ||
      score_stride % 4 != 0) {
    return 0;
  }
  const int parts =
      (score_stride + Q4_QSA_PART_BLOCKS - 1) / Q4_QSA_PART_BLOCKS;
  const int shortest_part = Q4_QSA_PART_BLOCKS / 2 - 4 * parts;
  if (Q4_QSA_SELECT_LONG &&
      (parts * topk > Q4_QSA_MERGE_KEYS || shortest_part < 2 * topk)) {
    return 0;
  }
  return Q4_QSA_SELECT_LONG ? parts : 1;
}

static void q4_qsa_score_stream(const void *q, const void *block_keys,
                                Q4Tokens layout, Q4Paged paged, float *scores,
                                int score_stride, int n_heads, int ratio,
                                int topk, int key_dim, int *n_selected,
                                int dtype, cudaStream_t s) {
  constexpr int CTA_BLOCKS = Q4_QSA_SCORE_WARPS * Q4_QSA_WARP_BLOCKS;
  const int useful = (score_stride + CTA_BLOCKS - 1) / CTA_BLOCKS;
  const int per_row =
      min(useful, max((Q4_QSA_SCORE_CTAS + layout.n_tokens - 1) /
                          layout.n_tokens,
                      (useful + Q4_QSA_SCORE_MAX_TILES - 1) /
                          Q4_QSA_SCORE_MAX_TILES));
  const dim3 grid(per_row, layout.n_tokens);
  Q4_DISPATCH_HALF(
      dtype, q4_qsa_score_stream_kernel<scalar_t>
                 <<<grid, Q4_QSA_SCORE_THREADS, 0, s>>>(
                     (const scalar_t *)q, (const scalar_t *)block_keys, layout,
                     paged, scores, score_stride, n_heads, ratio, topk,
                     key_dim, n_selected));
}

extern "C" void qwen4_qsa_select(const void *q, const void *block_keys,
                                 Q4Tokens layout, Q4Paged paged, float *scores,
                                 int score_stride, int n_heads, int ratio,
                                 int topk, int key_dim, int *selected,
                                 int *n_selected, int dtype, int64_t stream) {
  if (layout.n_tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int parts = q4_qsa_select_parts(score_stride, topk);
  if (parts > 0) {
    q4_qsa_score_stream(q, block_keys, layout, paged, scores, score_stride,
                        n_heads, ratio, topk, key_dim, n_selected, dtype, s);
    q4_qsa_topk_parts_kernel<Q4_QSA_SELECT_SMALL, Q4_QSA_SELECT_LONG>
        <<<dim3(parts, layout.n_tokens), Q4_QSA_TOPK_THREADS, 0, s>>>(
            scores, score_stride, layout, paged, ratio, topk, selected,
            n_selected);
    return;
  }
  if (score_stride > topk) {
    const dim3 grid((score_stride + Q4_QSA_SCORE_TILE - 1) / Q4_QSA_SCORE_TILE,
                    layout.n_tokens);
    Q4_DISPATCH_HALF(
        dtype, q4_qsa_score_kernel<scalar_t><<<grid, Q4_QSA_SCORE_TILE, 0, s>>>(
                   (const scalar_t *)q, (const scalar_t *)block_keys, layout,
                   paged, scores, score_stride, n_heads, ratio, topk, key_dim));
  }
  if (score_stride % 4 == 0) {
    q4_qsa_topk_prefix_kernel<<<layout.n_tokens, Q4_QSA_TOPK_THREADS, 0, s>>>(
        scores, score_stride, layout, paged, ratio, topk, selected, n_selected);
  } else {
    q4_qsa_topk_kernel<<<layout.n_tokens, 1024, 0, s>>>(
        scores, score_stride, layout, paged, ratio, topk, selected, n_selected);
  }
}

// Top-k over scores produced elsewhere (the cuTile scoring kernel).
extern "C" void qwen4_qsa_topk(const float *scores, int score_stride,
                               Q4Tokens layout, Q4Paged paged, int ratio,
                               int topk, int *selected, int *n_selected,
                               int64_t stream) {
  if (layout.n_tokens == 0) {
    return;
  }
  q4_qsa_topk_kernel<<<layout.n_tokens, 1024, 0, (cudaStream_t)stream>>>(
      scores, score_stride, layout, paged, ratio, topk, selected, n_selected);
}

extern "C" void qwen4_qsa_attention(
    const void *q, const void *k_cache, const void *v_cache, Q4Tokens layout,
    Q4Paged paged, const int *selected, const int *n_selected, int topk,
    int ratio, int n_q_heads, int n_kv_heads, int splits, int items_per_split,
    int interleaved, float scale, int flashinfer_layout, void *out,
    float *part_acc, float *part_ml, int dtype, int64_t stream) {
  if (layout.n_tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const dim3 grid(layout.n_tokens, n_kv_heads, splits);
  Q4_DISPATCH_HALF(dtype, {
    q4_qsa_attention_kernel<scalar_t><<<grid, Q4_ATTN_WARPS * 32, 0, s>>>(
        (const scalar_t *)q, (const scalar_t *)k_cache,
        (const scalar_t *)v_cache, layout, paged, selected, n_selected, topk,
        ratio, n_q_heads, n_kv_heads, items_per_split, interleaved, scale,
        flashinfer_layout, (scalar_t *)out, part_acc, part_ml);
    if (splits > 1) {
      q4_qsa_attention_reduce_kernel<scalar_t>
          <<<layout.n_tokens * n_q_heads, Q4_ATTN_HEAD_DIM, 0, s>>>(
              part_acc, part_ml, splits, (scalar_t *)out);
    }
  });
}
