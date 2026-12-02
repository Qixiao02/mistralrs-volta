// QSA sparse attention on SM70 for decode and per-query prompt rows: a warp takes one selected 4-key block at a time
// and all q heads of its CTA share those K/V reads; split ranges merge in a fixed order, so results are reproducible.

#include <algorithm>
#include <cfloat>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "int8_kv_reader.cuh"

// Same layouts as Q4Tokens and Q4Paged in qwen4_exp.cu; both arrive by value from Rust.
struct V100QsaTokens {
  const int *tok_seq;
  const int *tok_local;
  const int *seq_start;
  const int *seq_len;
  int n_tokens;
  int n_seqs;
  int q_len;
};

struct V100QsaPaged {
  const int *block_tables;
  const unsigned int *kv_lens;
  int max_blocks_per_seq;
  int block_size;
};

namespace {

constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int HEAD_DIM = 256;
constexpr int LANE_DIMS = HEAD_DIM / WARP;
// Keys per selected block (the indexer's compress ratio); the block size keeps a block's keys on one page.
constexpr int KEYS = 4;
// Paged keys are [blocks, kv_heads, 256 / 8, block_size, 8]: 16-byte runs of dims per key.
constexpr int K_SPLIT = 8;
constexpr int WARPS = 4;
constexpr int THREADS = WARPS * WARP;
// Heads per CTA; a bigger KV group splits into slices that each reread the K/V.
constexpr int MAX_HPW = 6;
// Selected blocks resolved to pages per pass through shared memory.
constexpr int SLOT_CAP = 1024;
// Two resident CTAs on each of a V100's 80 SMs.
constexpr int TARGET_CTAS = 160;
constexpr int MAX_SPLITS = 256;
constexpr int REDUCE_DIMS = 32;
constexpr int REDUCE_LANES = 8;
constexpr int REDUCE_THREADS = REDUCE_DIMS * REDUCE_LANES;

static_assert(HEAD_DIM / K_SPLIT == WARP && LANE_DIMS == K_SPLIT,
              "each lane owns one 16-byte key run");
static_assert(HEAD_DIM % REDUCE_DIMS == 0, "reduce tiles cover the head");

struct AttnParams {
  const void *q;
  const void *k_cache;
  const void *v_cache;
  V100QsaTokens tokens;
  V100QsaPaged paged;
  const int *selected;
  const int *n_selected;
  void *out;
  float *part_acc;
  float *part_ml;
  int topk;
  int n_q_heads;
  int n_kv_heads;
  int group;
  int slices;
  float scale;
};

template <typename T> struct Pages {
  const T *k;
  const T *v;
  size_t block_size;
};

template <int HPW> union AttnSmem {
  struct {
    int head[SLOT_CAP];
    int off_live[SLOT_CAP];
  } slots;
  struct {
    float acc[WARPS][HPW][HEAD_DIM];
    float m[WARPS][HPW];
    float s[WARPS][HPW];
  } merge;
};

// w[j]: dims 8 * lane .. 8 * lane + 7 of key j, in both cache layouts.
struct KRegs {
  uint4 w[KEYS];
};

template <bool FI> struct VRegs;

// [blocks, kv_heads, 256, block_size]: w[x] holds keys 0..3 of dim 32 * x + lane, the earlier key in the low half.
template <> struct VRegs<false> {
  uint2 w[LANE_DIMS];
};

// [blocks, kv_heads, block_size, 256]: w[j] holds dims 8 * lane .. 8 * lane + 7 of key j.
template <> struct VRegs<true> {
  uint4 w[KEYS];
};

template <bool FI> __device__ __forceinline__ int acc_dim(int x, int lane) {
  return FI ? lane * LANE_DIMS + x : x * WARP + lane;
}

template <typename T> __device__ __forceinline__ float2 to_float2(uint32_t w);

template <> __device__ __forceinline__ float2 to_float2<__half>(uint32_t w) {
  return make_float2(
      __half2float(__ushort_as_half((unsigned short)(w & 0xffffu))),
      __half2float(__ushort_as_half((unsigned short)(w >> 16))));
}

template <>
__device__ __forceinline__ float2 to_float2<__nv_bfloat16>(uint32_t w) {
  return make_float2(__uint_as_float(w << 16),
                     __uint_as_float(w & 0xffff0000u));
}

template <typename T>
__device__ __forceinline__ void to_float8(const uint4 &w, float *f) {
  const float2 a = to_float2<T>(w.x);
  const float2 b = to_float2<T>(w.y);
  const float2 c = to_float2<T>(w.z);
  const float2 d = to_float2<T>(w.w);
  f[0] = a.x;
  f[1] = a.y;
  f[2] = b.x;
  f[3] = b.y;
  f[4] = c.x;
  f[5] = c.y;
  f[6] = d.x;
  f[7] = d.y;
}

template <typename T> __device__ __forceinline__ T from_float(float v);

template <> __device__ __forceinline__ __half from_float<__half>(float v) {
  return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

// Absolute kv position of flattened token t, or -1 for padding.
__device__ __forceinline__ int token_pos(const V100QsaTokens &l,
                                         const V100QsaPaged &pg, int t,
                                         int &seq) {
  seq = l.tok_seq ? l.tok_seq[t] : t / l.q_len;
  if (seq < 0) {
    return -1;
  }
  const int len = l.seq_len ? l.seq_len[seq] : l.q_len;
  const int local = l.tok_seq ? l.tok_local[t] : t % l.q_len;
  return (int)pg.kv_lens[seq] - len + local;
}

template <bool FI, bool PACKED_INT8 = false, typename T>
__device__ __forceinline__ void load_k(const Pages<T> &pg, size_t head, int off,
                                       int lane, KRegs &k) {
  if constexpr (PACKED_INT8) {
#pragma unroll
    for (int j = 0; j < KEYS; ++j) {
      k.w[j] = mistralrs_qsa_i8g64::load_vec(
          mistralrs_qsa_i8g64::row(pg.k, head, off + j), lane * LANE_DIMS);
    }
    return;
  }
  const T *base =
      FI ? pg.k + (head * pg.block_size + off) * HEAD_DIM + lane * LANE_DIMS
         : pg.k + ((head * (HEAD_DIM / K_SPLIT) + lane) * pg.block_size + off) *
                      K_SPLIT;
  const size_t step = FI ? HEAD_DIM : K_SPLIT;
#pragma unroll
  for (int j = 0; j < KEYS; ++j) {
    k.w[j] = __ldg(reinterpret_cast<const uint4 *>(base + j * step));
  }
}

template <bool PACKED_INT8 = false, typename T>
__device__ __forceinline__ void load_v(const Pages<T> &pg, size_t head, int off,
                                       int lane, VRegs<false> &v) {
  const T *base = pg.v + (head * HEAD_DIM + lane) * pg.block_size + off;
#pragma unroll
  for (int x = 0; x < LANE_DIMS; ++x) {
    v.w[x] = __ldg(
        reinterpret_cast<const uint2 *>(base + x * WARP * pg.block_size));
  }
}

template <bool PACKED_INT8 = false, typename T>
__device__ __forceinline__ void load_v(const Pages<T> &pg, size_t head, int off,
                                       int lane, VRegs<true> &v) {
  if constexpr (PACKED_INT8) {
#pragma unroll
    for (int j = 0; j < KEYS; ++j) {
      v.w[j] = mistralrs_qsa_i8g64::load_vec(
          mistralrs_qsa_i8g64::row(pg.v, head, off + j), lane * LANE_DIMS);
    }
    return;
  }
  const T *base =
      pg.v + (head * pg.block_size + off) * HEAD_DIM + lane * LANE_DIMS;
#pragma unroll
  for (int j = 0; j < KEYS; ++j) {
    v.w[j] = __ldg(reinterpret_cast<const uint4 *>(base + j * HEAD_DIM));
  }
}

// Slots past a tail block's live keys may hold anything, NaN included; 0 * NaN would poison the sums.
__device__ __forceinline__ void mask_dead_keys(VRegs<false> &v, int live) {
  const uint32_t lo = live > 1 ? 0xffffffffu : 0x0000ffffu;
  const uint32_t hi = live > 3 ? 0xffffffffu : live > 2 ? 0x0000ffffu : 0u;
#pragma unroll
  for (int x = 0; x < LANE_DIMS; ++x) {
    v.w[x].x &= lo;
    v.w[x].y &= hi;
  }
}

__device__ __forceinline__ void mask_dead_keys(VRegs<true> &v, int live) {
#pragma unroll
  for (int j = 0; j < KEYS; ++j) {
    if (j >= live) {
      v.w[j] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

template <typename T, int HPW>
__device__ __forceinline__ void accumulate_v(const VRegs<false> &v,
                                             float (&pw)[KEYS][HPW],
                                             float (&acc)[HPW][LANE_DIMS]) {
#pragma unroll
  for (int x = 0; x < LANE_DIMS; ++x) {
    const float2 a = to_float2<T>(v.w[x].x);
    const float2 b = to_float2<T>(v.w[x].y);
    const float vk[KEYS] = {a.x, a.y, b.x, b.y};
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
      float r = acc[h][x];
#pragma unroll
      for (int j = 0; j < KEYS; ++j) {
        r = fmaf(pw[j][h], vk[j], r);
      }
      acc[h][x] = r;
    }
  }
}

template <typename T, int HPW>
__device__ __forceinline__ void accumulate_v(const VRegs<true> &v,
                                             float (&pw)[KEYS][HPW],
                                             float (&acc)[HPW][LANE_DIMS]) {
#pragma unroll
  for (int j = 0; j < KEYS; ++j) {
    float vf[LANE_DIMS];
    to_float8<T>(v.w[j], vf);
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
#pragma unroll
      for (int x = 0; x < LANE_DIMS; ++x) {
        acc[h][x] = fmaf(pw[j][h], vf[x], acc[h][x]);
      }
    }
  }
}

template <typename T, int HPW, bool FI>
__device__ __forceinline__ void attend(const KRegs &k, VRegs<FI> &v, int live,
                                       float (&qv)[HPW][LANE_DIMS],
                                       float (&acc)[HPW][LANE_DIMS],
                                       float (&m)[HPW], float (&s)[HPW]) {
  float dot[KEYS][HPW];
#pragma unroll
  for (int j = 0; j < KEYS; ++j) {
    float kf[LANE_DIMS];
    to_float8<T>(k.w[j], kf);
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
      float d = 0.0f;
#pragma unroll
      for (int x = 0; x < LANE_DIMS; ++x) {
        d = fmaf(qv[h][x], kf[x], d);
      }
      dot[j][h] = d;
    }
  }
#pragma unroll
  for (int o = WARP / 2; o > 0; o >>= 1) {
#pragma unroll
    for (int j = 0; j < KEYS; ++j) {
#pragma unroll
      for (int h = 0; h < HPW; ++h) {
        dot[j][h] += __shfl_xor_sync(FULL_MASK, dot[j][h], o);
      }
    }
  }
  // Butterfly sums are bitwise equal in every lane, so the softmax state and this branch stay warp-uniform.
  float mx[HPW];
  bool grow = false;
#pragma unroll
  for (int h = 0; h < HPW; ++h) {
    float top = m[h];
#pragma unroll
    for (int j = 0; j < KEYS; ++j) {
      if (j < live) {
        top = fmaxf(top, dot[j][h]);
      }
    }
    mx[h] = top;
    grow = grow || top > m[h];
  }
  if (grow) {
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
      const float c = mx[h] > m[h] ? __expf(m[h] - mx[h]) : 1.0f;
      s[h] *= c;
#pragma unroll
      for (int x = 0; x < LANE_DIMS; ++x) {
        acc[h][x] *= c;
      }
      m[h] = mx[h];
    }
  }
  float pw[KEYS][HPW];
#pragma unroll
  for (int h = 0; h < HPW; ++h) {
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < KEYS; ++j) {
      pw[j][h] = j < live ? __expf(dot[j][h] - m[h]) : 0.0f;
      sum += pw[j][h];
    }
    s[h] += sum;
  }
  if (live < KEYS) {
    mask_dead_keys(v, live);
  }
  accumulate_v<T, HPW>(v, pw, acc);
}

// Grid (tokens, kv_heads * slices, splits): split z takes a contiguous run of the query's blocks, tail block last.
template <typename T, int HPW, bool FI, bool PACKED_INT8 = false>
__global__ void __launch_bounds__(THREADS) qsa_attn_kernel(const AttnParams p) {
  static_assert(!PACKED_INT8 || FI, "I8G64 vectors use contiguous head dimensions");
  __shared__ AttnSmem<HPW> sm;
  const Pages<T> pages{static_cast<const T *>(p.k_cache),
                       static_cast<const T *>(p.v_cache),
                       (size_t)p.paged.block_size};
  T *out = static_cast<T *>(p.out);
  const int t = blockIdx.x;
  const int g = blockIdx.y / p.slices;
  const int h0 = (blockIdx.y % p.slices) * HPW;
  const int n_heads = min(HPW, p.group - h0);
  const int split = blockIdx.z;
  const int splits = gridDim.z;
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const size_t row0 = (size_t)t * p.n_q_heads + g * p.group + h0;

  // Loaded before the position resolves so the two reads overlap; padding rows ignore it.
  const int n_sel_any = p.n_selected[t];
  int seq;
  const int pos = token_pos(p.tokens, p.paged, t, seq);
  int n_sel = 0;
  int tail_start = 0;
  int n_groups = 0;
  if (pos >= 0) {
    n_sel = n_sel_any;
    tail_start = (pos + 1) / KEYS * KEYS;
    n_groups = n_sel + (pos + 1 > tail_start ? 1 : 0);
  }
  const int g_begin = (int)((long long)n_groups * split / splits);
  const int g_end = (int)((long long)n_groups * (split + 1) / splits);

  if (g_begin >= g_end) {
    for (int h = 0; h < n_heads; ++h) {
      const size_t row = row0 + h;
      if (splits == 1) {
        for (int d = threadIdx.x; d < HEAD_DIM; d += THREADS) {
          out[row * HEAD_DIM + d] = from_float<T>(0.0f);
        }
      } else if (threadIdx.x == 0) {
        p.part_ml[(row * splits + split) * 2] = -FLT_MAX;
        p.part_ml[(row * splits + split) * 2 + 1] = 0.0f;
      }
    }
    return;
  }

  // Padded heads of the last slice keep q = 0 and are never written.
  float qv[HPW][LANE_DIMS];
  const T *q = static_cast<const T *>(p.q);
#pragma unroll
  for (int h = 0; h < HPW; ++h) {
    if (h < n_heads) {
      const uint4 raw = *reinterpret_cast<const uint4 *>(
          q + (row0 + h) * HEAD_DIM + lane * LANE_DIMS);
      to_float8<T>(raw, qv[h]);
    } else {
#pragma unroll
      for (int x = 0; x < LANE_DIMS; ++x) {
        qv[h][x] = 0.0f;
      }
    }
#pragma unroll
    for (int x = 0; x < LANE_DIMS; ++x) {
      qv[h][x] *= p.scale;
    }
  }

  float acc[HPW][LANE_DIMS];
  float m[HPW];
  float s[HPW];
#pragma unroll
  for (int h = 0; h < HPW; ++h) {
    m[h] = -FLT_MAX;
    s[h] = 0.0f;
#pragma unroll
    for (int x = 0; x < LANE_DIMS; ++x) {
      acc[h][x] = 0.0f;
    }
  }

  for (int c_begin = g_begin; c_begin < g_end; c_begin += SLOT_CAP) {
    const int n_chunk = min(SLOT_CAP, g_end - c_begin);
#pragma unroll 4
    for (int i = threadIdx.x; i < n_chunk; i += THREADS) {
      const int gi = c_begin + i;
      const bool full = gi < n_sel;
      const int first =
          full ? __ldg(p.selected + (size_t)t * p.topk + gi) * KEYS : tail_start;
      const int live = full ? KEYS : pos + 1 - tail_start;
      const int blk = __ldg(p.paged.block_tables +
                            (size_t)seq * p.paged.max_blocks_per_seq +
                            first / p.paged.block_size);
      sm.slots.head[i] = blk * p.n_kv_heads + g;
      // first is a multiple of KEYS, so the low bits are free for live - 1
      sm.slots.off_live[i] = first % p.paged.block_size + live - 1;
    }
    __syncthreads();
    if (warp < n_chunk) {
      int head = sm.slots.head[warp];
      int ol = sm.slots.off_live[warp];
      KRegs kc;
      load_k<FI, PACKED_INT8>(pages, (size_t)head, ol & ~(KEYS - 1), lane, kc);
      for (int i = warp; i < n_chunk; i += WARPS) {
        VRegs<FI> vc;
        load_v<PACKED_INT8>(pages, (size_t)head, ol & ~(KEYS - 1), lane, vc);
        const int live = (ol & (KEYS - 1)) + 1;
        KRegs kn = kc;
        if (i + WARPS < n_chunk) {
          head = sm.slots.head[i + WARPS];
          ol = sm.slots.off_live[i + WARPS];
          load_k<FI, PACKED_INT8>(pages, (size_t)head, ol & ~(KEYS - 1), lane, kn);
        }
        attend<T, HPW, FI>(kc, vc, live, qv, acc, m, s);
        kc = kn;
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int h = 0; h < HPW; ++h) {
#pragma unroll
    for (int x = 0; x < LANE_DIMS; ++x) {
      sm.merge.acc[warp][h][acc_dim<FI>(x, lane)] = acc[h][x];
    }
    if (lane == 0) {
      sm.merge.m[warp][h] = m[h];
      sm.merge.s[warp][h] = s[h];
    }
  }
  __syncthreads();
  for (int h = 0; h < n_heads; ++h) {
    float top = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      if (sm.merge.s[w][h] > 0.0f) {
        top = fmaxf(top, sm.merge.m[w][h]);
      }
    }
    float wt[WARPS];
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      wt[w] = sm.merge.s[w][h] > 0.0f ? __expf(sm.merge.m[w][h] - top) : 0.0f;
      total = fmaf(sm.merge.s[w][h], wt[w], total);
    }
    const size_t row = row0 + h;
    for (int d = threadIdx.x; d < HEAD_DIM; d += THREADS) {
      float a = 0.0f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        a = fmaf(sm.merge.acc[w][h][d], wt[w], a);
      }
      if (splits == 1) {
        out[row * HEAD_DIM + d] = from_float<T>(total > 0.0f ? a / total : 0.0f);
      } else {
        p.part_acc[(row * splits + split) * HEAD_DIM + d] = a;
      }
    }
    if (splits > 1 && threadIdx.x == 0) {
      p.part_ml[(row * splits + split) * 2] = top;
      p.part_ml[(row * splits + split) * 2 + 1] = total;
    }
  }
}

// Grid (tokens * q_heads, 256 / REDUCE_DIMS): lane k sums splits k, k + REDUCE_LANES, ..., then lanes add in order.
template <typename T>
__global__ void __launch_bounds__(REDUCE_THREADS)
    qsa_attn_reduce_kernel(const float *__restrict__ part_acc,
                           const float *__restrict__ part_ml, int splits,
                           T *__restrict__ out) {
  __shared__ float weight[MAX_SPLITS];
  __shared__ float mass[MAX_SPLITS];
  __shared__ float lanes[REDUCE_LANES][REDUCE_DIMS];
  const size_t row = blockIdx.x;
  const int dl = threadIdx.x % REDUCE_DIMS;
  const int k = threadIdx.x / REDUCE_DIMS;
  const int d = blockIdx.y * REDUCE_DIMS + dl;
  const float *ml = part_ml + row * splits * 2;
  for (int sp = threadIdx.x; sp < splits; sp += REDUCE_THREADS) {
    weight[sp] = ml[2 * sp];
    mass[sp] = ml[2 * sp + 1];
  }
  __syncthreads();
  float top = -FLT_MAX;
  for (int sp = 0; sp < splits; ++sp) {
    if (mass[sp] > 0.0f) {
      top = fmaxf(top, weight[sp]);
    }
  }
  __syncthreads();
  for (int sp = threadIdx.x; sp < splits; sp += REDUCE_THREADS) {
    weight[sp] = mass[sp] > 0.0f ? __expf(weight[sp] - top) : 0.0f;
  }
  __syncthreads();
  float a = 0.0f;
  for (int sp = k; sp < splits; sp += REDUCE_LANES) {
    const float w = weight[sp];
    if (w > 0.0f) { // empty splits never wrote their acc
      a = fmaf(part_acc[(row * splits + sp) * HEAD_DIM + d], w, a);
    }
  }
  lanes[k][dl] = a;
  __syncthreads();
  if (k == 0) {
    float total = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
      total = fmaf(mass[sp], weight[sp], total);
    }
    float sum = 0.0f;
#pragma unroll
    for (int kk = 0; kk < REDUCE_LANES; ++kk) {
      sum += lanes[kk][dl];
    }
    out[row * HEAD_DIM + d] = from_float<T>(total > 0.0f ? sum / total : 0.0f);
  }
}

int heads_per_cta(int group) {
  const int slices = (group + MAX_HPW - 1) / MAX_HPW;
  const int per = (group + slices - 1) / slices;
  return per <= 1 ? 1 : per <= 2 ? 2 : per <= 3 ? 3 : per <= 4 ? 4 : MAX_HPW;
}

int cta_slices(int group) {
  const int hpw = heads_per_cta(group);
  return (group + hpw - 1) / hpw;
}

template <typename T, bool FI, bool PACKED_INT8 = false>
void launch_attn(const AttnParams &p, int hpw, dim3 grid, cudaStream_t s) {
  switch (hpw) {
  case 1:
    qsa_attn_kernel<T, 1, FI, PACKED_INT8><<<grid, THREADS, 0, s>>>(p);
    break;
  case 2:
    qsa_attn_kernel<T, 2, FI, PACKED_INT8><<<grid, THREADS, 0, s>>>(p);
    break;
  case 3:
    qsa_attn_kernel<T, 3, FI, PACKED_INT8><<<grid, THREADS, 0, s>>>(p);
    break;
  case 4:
    qsa_attn_kernel<T, 4, FI, PACKED_INT8><<<grid, THREADS, 0, s>>>(p);
    break;
  default:
    qsa_attn_kernel<T, MAX_HPW, FI, PACKED_INT8><<<grid, THREADS, 0, s>>>(p);
    break;
  }
}

template <typename T>
void launch(const AttnParams &p, bool fi, int splits, cudaStream_t s) {
  const dim3 grid(p.tokens.n_tokens, p.n_kv_heads * p.slices, splits);
  const int hpw = heads_per_cta(p.group);
  if (fi) {
    launch_attn<T, true>(p, hpw, grid, s);
  } else {
    launch_attn<T, false>(p, hpw, grid, s);
  }
  if (splits > 1) {
    const dim3 reduce_grid(p.tokens.n_tokens * p.n_q_heads,
                           HEAD_DIM / REDUCE_DIMS);
    qsa_attn_reduce_kernel<T><<<reduce_grid, REDUCE_THREADS, 0, s>>>(
        p.part_acc, p.part_ml, splits, static_cast<T *>(p.out));
  }
}

} // namespace

extern "C" bool mistralrs_v100_qsa_decode_attn_supported(int32_t ratio,
                                                         int32_t block_size,
                                                         int32_t n_q_heads,
                                                         int32_t n_kv_heads) {
  return ratio == KEYS && block_size >= KEYS && block_size % KEYS == 0 &&
         n_kv_heads >= 1 && n_q_heads >= n_kv_heads &&
         n_q_heads % n_kv_heads == 0;
}

// Splits per (token, kv head, slice): enough CTAs for one full wave, from shapes alone so decode graphs replay it.
extern "C" int32_t mistralrs_v100_qsa_decode_attn_splits(int32_t n_tokens,
                                                        int32_t n_q_heads,
                                                        int32_t n_kv_heads,
                                                        int32_t topk) {
  if (n_tokens < 1 || n_kv_heads < 1 || n_q_heads < n_kv_heads) {
    return 1;
  }
  const long long ctas =
      (long long)n_tokens * n_kv_heads * cta_slices(n_q_heads / n_kv_heads);
  const long long want = ctas >= TARGET_CTAS ? 1 : TARGET_CTAS / ctas;
  return (int32_t)std::min<long long>(want, std::min(MAX_SPLITS, topk + 1));
}

// q [tokens, q_heads, 256]; selected [tokens, topk], first n_selected[t] valid; part_* [tokens * q_heads * splits, 256 | 2].
extern "C" int32_t mistralrs_v100_qsa_decode_attn(
    const void *q, const void *k_cache, const void *v_cache,
    V100QsaTokens layout, V100QsaPaged paged, const int32_t *selected,
    const int32_t *n_selected, int32_t topk, int32_t n_q_heads,
    int32_t n_kv_heads, int32_t splits, float scale, int32_t flashinfer_layout,
    void *out, float *part_acc, float *part_ml, int32_t dtype, int64_t stream) {
  if (n_kv_heads < 1 || n_q_heads < n_kv_heads ||
      n_q_heads % n_kv_heads != 0 || splits < 1 || splits > MAX_SPLITS ||
      (splits > 1 && (part_acc == nullptr || part_ml == nullptr))) {
    return cudaErrorInvalidValue;
  }
  if (layout.n_tokens == 0) {
    return cudaSuccess;
  }
  AttnParams p;
  p.q = q;
  p.k_cache = k_cache;
  p.v_cache = v_cache;
  p.tokens = layout;
  p.paged = paged;
  p.selected = selected;
  p.n_selected = n_selected;
  p.out = out;
  p.part_acc = part_acc;
  p.part_ml = part_ml;
  p.topk = topk;
  p.n_q_heads = n_q_heads;
  p.n_kv_heads = n_kv_heads;
  p.group = n_q_heads / n_kv_heads;
  p.slices = cta_slices(p.group);
  p.scale = scale;
  const cudaStream_t s = (cudaStream_t)stream;
  if (dtype == 0) {
    launch<__half>(p, flashinfer_layout != 0, splits, s);
  } else {
    launch<__nv_bfloat16>(p, flashinfer_layout != 0, splits, s);
  }
  return cudaGetLastError();
}

struct MistralrsQsaInt8DecodeParams {
  const void *q;
  const void *k_cache;
  const void *v_cache;
  V100QsaTokens layout;
  V100QsaPaged paged;
  const int32_t *selected;
  const int32_t *n_selected;
  int32_t topk;
  int32_t n_q_heads;
  int32_t n_kv_heads;
  int32_t splits;
  float scale;
  void *out;
  float *part_acc;
  float *part_ml;
};
constexpr size_t INT8_DECODE_PARAMS_BYTES = 160;
static_assert(sizeof(MistralrsQsaInt8DecodeParams) == INT8_DECODE_PARAMS_BYTES, "sparse I8G64 launch ABI");

extern "C" int32_t mistralrs_v100_qsa_decode_attn_int8(
    const MistralrsQsaInt8DecodeParams *ctx, int64_t stream) {
  if (ctx->paged.block_size != mistralrs_qsa_i8g64::BLOCK_SIZE ||
      ctx->n_kv_heads < 1 || ctx->n_q_heads % ctx->n_kv_heads != 0 ||
      ctx->splits < 1 || ctx->splits > MAX_SPLITS ||
      (ctx->splits > 1 && (ctx->part_acc == nullptr || ctx->part_ml == nullptr))) {
    return cudaErrorInvalidValue;
  }
  const int group = ctx->n_q_heads / ctx->n_kv_heads;
  const AttnParams p = {ctx->q, ctx->k_cache, ctx->v_cache, ctx->layout, ctx->paged,
                         ctx->selected, ctx->n_selected, ctx->out, ctx->part_acc, ctx->part_ml,
                         ctx->topk, ctx->n_q_heads, ctx->n_kv_heads, group, cta_slices(group), ctx->scale};
  const dim3 grid(p.tokens.n_tokens, p.n_kv_heads * p.slices, ctx->splits);
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  launch_attn<__half, true, true>(p, heads_per_cta(group), grid, s);
  if (ctx->splits > 1) {
    const dim3 reduce_grid(p.tokens.n_tokens * p.n_q_heads, HEAD_DIM / REDUCE_DIMS);
    qsa_attn_reduce_kernel<__half><<<reduce_grid, REDUCE_THREADS, 0, s>>>(
        p.part_acc, p.part_ml, ctx->splits, static_cast<__half *>(p.out));
  }
  return cudaGetLastError();
}

struct MistralrsQsaStagedAttnParams {
  const void *q;
  const void *k_pools;
  const void *v_pools;
  const int32_t *pool_slots;
  const int32_t *n_pools;
  const int32_t *tail_live;
  void *out;
  float *part_acc;
  float *part_ml;
  int32_t n_tokens;
  int32_t slot_stride;
  int32_t n_q_heads;
  int32_t n_kv_heads;
  int32_t splits;
  int32_t packed_int8;
  float scale;
  int32_t pad;
};
constexpr size_t STAGED_ATTN_PARAMS_BYTES = 104;
static_assert(sizeof(MistralrsQsaStagedAttnParams) == STAGED_ATTN_PARAMS_BYTES, "staged QSA launch ABI");

namespace staged_attn {

template <bool PACKED_INT8>
__device__ __forceinline__ void load_k_pool(const void *k_pools, size_t pool_head, int live, int lane, KRegs &k) {
#pragma unroll
  for (int j = 0; j < KEYS; ++j) {
    if (j < live) {
      if constexpr (PACKED_INT8) {
        const uint8_t *row =
            static_cast<const uint8_t *>(k_pools) + (pool_head * KEYS + j) * mistralrs_qsa_i8g64::ROW_BYTES;
        k.w[j] = mistralrs_qsa_i8g64::load_vec(row, lane * LANE_DIMS);
      } else {
        const __half *row =
            static_cast<const __half *>(k_pools) + (pool_head * KEYS + j) * HEAD_DIM + lane * LANE_DIMS;
        k.w[j] = __ldg(reinterpret_cast<const uint4 *>(row));
      }
    } else {
      k.w[j] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

template <bool PACKED_INT8>
__device__ __forceinline__ void load_v_pool(const void *v_pools, size_t pool_head, int live, int lane, VRegs<true> &v) {
#pragma unroll
  for (int j = 0; j < KEYS; ++j) {
    if (j < live) {
      if constexpr (PACKED_INT8) {
        const uint8_t *row =
            static_cast<const uint8_t *>(v_pools) + (pool_head * KEYS + j) * mistralrs_qsa_i8g64::ROW_BYTES;
        v.w[j] = mistralrs_qsa_i8g64::load_vec(row, lane * LANE_DIMS);
      } else {
        const __half *row =
            static_cast<const __half *>(v_pools) + (pool_head * KEYS + j) * HEAD_DIM + lane * LANE_DIMS;
        v.w[j] = __ldg(reinterpret_cast<const uint4 *>(row));
      }
    } else {
      v.w[j] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

// Grid (n_tokens, n_kv_heads * slices, splits): attends over compact 4-key staged/LRU pools for B=1..=16 & MTP.
template <int HPW, bool PACKED_INT8>
__global__ void __launch_bounds__(THREADS)
    qsa_attn_staged_kernel(const MistralrsQsaStagedAttnParams p, int group, int slices) {
  __shared__ AttnSmem<HPW> sm;
  __half *out = static_cast<__half *>(p.out);
  const int t = blockIdx.x;
  const int g = blockIdx.y / slices;
  const int h0 = (blockIdx.y % slices) * HPW;
  const int n_heads = min(HPW, group - h0);
  const int split = blockIdx.z;
  const int splits = gridDim.z;
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const size_t row0 = static_cast<size_t>(t) * p.n_q_heads + g * group + h0;

  const int n_full = max(0, p.n_pools[t]);
  const int t_live = (p.tail_live != nullptr) ? min(max(p.tail_live[t], 0), KEYS - 1) : 0;
  const int n_groups = min(n_full + (t_live > 0 ? 1 : 0), p.slot_stride);
  const int g_begin = static_cast<int>(static_cast<long long>(n_groups) * split / splits);
  const int g_end = static_cast<int>(static_cast<long long>(n_groups) * (split + 1) / splits);

  if (g_begin >= g_end) {
    for (int h = 0; h < n_heads; ++h) {
      const size_t row = row0 + h;
      if (splits == 1) {
        for (int d = threadIdx.x; d < HEAD_DIM; d += THREADS) {
          out[row * HEAD_DIM + d] = __float2half_rn(0.0f);
        }
      } else if (threadIdx.x == 0) {
        p.part_ml[(row * splits + split) * 2] = -FLT_MAX;
        p.part_ml[(row * splits + split) * 2 + 1] = 0.0f;
      }
    }
    return;
  }

  float qv[HPW][LANE_DIMS];
  const __half *q = static_cast<const __half *>(p.q);
#pragma unroll
  for (int h = 0; h < HPW; ++h) {
    if (h < n_heads) {
      const uint4 raw = *reinterpret_cast<const uint4 *>(q + (row0 + h) * HEAD_DIM + lane * LANE_DIMS);
      to_float8<__half>(raw, qv[h]);
    } else {
#pragma unroll
      for (int x = 0; x < LANE_DIMS; ++x) {
        qv[h][x] = 0.0f;
      }
    }
#pragma unroll
    for (int x = 0; x < LANE_DIMS; ++x) {
      qv[h][x] *= p.scale;
    }
  }

  float acc[HPW][LANE_DIMS];
  float m[HPW];
  float s[HPW];
#pragma unroll
  for (int h = 0; h < HPW; ++h) {
    m[h] = -FLT_MAX;
    s[h] = 0.0f;
#pragma unroll
    for (int x = 0; x < LANE_DIMS; ++x) {
      acc[h][x] = 0.0f;
    }
  }

  for (int c_begin = g_begin; c_begin < g_end; c_begin += SLOT_CAP) {
    const int n_chunk = min(SLOT_CAP, g_end - c_begin);
#pragma unroll 4
    for (int i = threadIdx.x; i < n_chunk; i += THREADS) {
      const int gi = c_begin + i;
      const bool full = gi < n_full;
      const int live = full ? KEYS : t_live;
      const int slot = (p.pool_slots != nullptr) ? __ldg(p.pool_slots + static_cast<size_t>(t) * p.slot_stride + gi)
                                                 : (t * p.slot_stride + gi);
      sm.slots.head[i] = (slot >= 0) ? (slot * p.n_kv_heads + g) : -1;
      sm.slots.off_live[i] = (slot >= 0) ? live : 0;
    }
    __syncthreads();
    if (warp < n_chunk) {
      int head = sm.slots.head[warp];
      int live = sm.slots.off_live[warp];
      KRegs kc;
      if (head >= 0 && live > 0) {
        load_k_pool<PACKED_INT8>(p.k_pools, static_cast<size_t>(head), live, lane, kc);
      }
      for (int i = warp; i < n_chunk; i += WARPS) {
        VRegs<true> vc;
        if (head >= 0 && live > 0) {
          load_v_pool<PACKED_INT8>(p.v_pools, static_cast<size_t>(head), live, lane, vc);
        }
        const int cur_head = head;
        const int cur_live = live;
        KRegs kn = kc;
        if (i + WARPS < n_chunk) {
          head = sm.slots.head[i + WARPS];
          live = sm.slots.off_live[i + WARPS];
          if (head >= 0 && live > 0) {
            load_k_pool<PACKED_INT8>(p.k_pools, static_cast<size_t>(head), live, lane, kn);
          }
        }
        if (cur_head >= 0 && cur_live > 0) {
          attend<__half, HPW, true>(kc, vc, cur_live, qv, acc, m, s);
        }
        kc = kn;
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int h = 0; h < HPW; ++h) {
#pragma unroll
    for (int x = 0; x < LANE_DIMS; ++x) {
      sm.merge.acc[warp][h][acc_dim<true>(x, lane)] = acc[h][x];
    }
    if (lane == 0) {
      sm.merge.m[warp][h] = m[h];
      sm.merge.s[warp][h] = s[h];
    }
  }
  __syncthreads();
  for (int h = 0; h < n_heads; ++h) {
    float top = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      if (sm.merge.s[w][h] > 0.0f) {
        top = fmaxf(top, sm.merge.m[w][h]);
      }
    }
    float wt[WARPS];
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      wt[w] = sm.merge.s[w][h] > 0.0f ? __expf(sm.merge.m[w][h] - top) : 0.0f;
      total = fmaf(sm.merge.s[w][h], wt[w], total);
    }
    const size_t row = row0 + h;
    for (int d = threadIdx.x; d < HEAD_DIM; d += THREADS) {
      float a = 0.0f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        a = fmaf(sm.merge.acc[w][h][d], wt[w], a);
      }
      if (splits == 1) {
        out[row * HEAD_DIM + d] = __float2half_rn(total > 0.0f ? a / total : 0.0f);
      } else {
        p.part_acc[(row * splits + split) * HEAD_DIM + d] = a;
      }
    }
    if (splits > 1 && threadIdx.x == 0) {
      p.part_ml[(row * splits + split) * 2] = top;
      p.part_ml[(row * splits + split) * 2 + 1] = total;
    }
  }
}

template <bool PACKED_INT8>
void launch_staged(const MistralrsQsaStagedAttnParams &p, int group, int slices, int hpw, dim3 grid, cudaStream_t s) {
  switch (hpw) {
  case 1:
    qsa_attn_staged_kernel<1, PACKED_INT8><<<grid, THREADS, 0, s>>>(p, group, slices);
    break;
  case 2:
    qsa_attn_staged_kernel<2, PACKED_INT8><<<grid, THREADS, 0, s>>>(p, group, slices);
    break;
  case 3:
    qsa_attn_staged_kernel<3, PACKED_INT8><<<grid, THREADS, 0, s>>>(p, group, slices);
    break;
  case 4:
    qsa_attn_staged_kernel<4, PACKED_INT8><<<grid, THREADS, 0, s>>>(p, group, slices);
    break;
  default:
    qsa_attn_staged_kernel<MAX_HPW, PACKED_INT8><<<grid, THREADS, 0, s>>>(p, group, slices);
    break;
  }
}

}  // namespace staged_attn

extern "C" int32_t mistralrs_v100_qsa_decode_attn_staged(const MistralrsQsaStagedAttnParams *ctx, int64_t stream) {
  if (ctx == nullptr || ctx->n_tokens < 0 || ctx->slot_stride < 1 || ctx->n_kv_heads < 1 ||
      ctx->n_q_heads < ctx->n_kv_heads || ctx->n_q_heads % ctx->n_kv_heads != 0 || ctx->splits < 1 ||
      ctx->splits > MAX_SPLITS || (ctx->splits > 1 && (ctx->part_acc == nullptr || ctx->part_ml == nullptr))) {
    return cudaErrorInvalidValue;
  }
  if (ctx->n_tokens == 0) {
    return cudaSuccess;
  }
  const int group = ctx->n_q_heads / ctx->n_kv_heads;
  const int slices = cta_slices(group);
  const int hpw = heads_per_cta(group);
  const dim3 grid(ctx->n_tokens, ctx->n_kv_heads * slices, ctx->splits);
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (ctx->packed_int8 != 0) {
    staged_attn::launch_staged<true>(*ctx, group, slices, hpw, grid, s);
  } else {
    staged_attn::launch_staged<false>(*ctx, group, slices, hpw, grid, s);
  }
  if (ctx->splits > 1) {
    const dim3 reduce_grid(static_cast<unsigned int>(ctx->n_tokens * ctx->n_q_heads), HEAD_DIM / REDUCE_DIMS);
    qsa_attn_reduce_kernel<__half><<<reduce_grid, REDUCE_THREADS, 0, s>>>(
        ctx->part_acc, ctx->part_ml, ctx->splits, static_cast<__half *>(ctx->out));
  }
  return cudaGetLastError();
}

struct MistralrsQsaRawTailSpecParams {
  const void *raw_key;
  const void *cos;
  const void *sin;
  void *tail_raw;
  void *tail_rope;
  void *verify_raw;
  void *verify_rope;
  uint32_t *verify_meta;
  const uint32_t *commit_state;
  const uint32_t *slots;
  const int64_t *slot_mapping;
  void *block_keys;
  const float *norm_weight;
  V100QsaTokens layout;
  V100QsaPaged paged;
  int32_t half_rot;
  int32_t max_verify_tokens;
  int32_t is_verify;
  int32_t dtype;
  float eps;
};

namespace raw_tail_spec {

constexpr unsigned int TAIL_PAD_SLOT = 0xffffffffu;
constexpr int INDEX_HEAD_DIM = 128;
constexpr int TAIL_RATIO = 4;
constexpr int TAIL_TOKENS = TAIL_RATIO - 1;
constexpr int META_STRIDE = 3;
constexpr int FINALIZE_THREADS = 256;
constexpr int UPDATE_THREADS = 128;
constexpr int BLOCK_KEY_I8_ROW_BYTES = 136;
constexpr int BLOCK_KEY_I8_SCALE_OFFSET = INDEX_HEAD_DIM;
constexpr float BLOCK_KEY_I8_QMAX = 127.0f;
constexpr float BLOCK_KEY_I8_INV_QMAX = 1.0f / 127.0f;
constexpr float BLOCK_KEY_I8_F16_MAX = 65504.0f;

template <typename T>
__device__ __forceinline__ float rt_to_f32(T v);

template <>
__device__ __forceinline__ float rt_to_f32<__half>(__half v) {
  return __half2float(v);
}

template <>
__device__ __forceinline__ float rt_to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T rt_from_f32(float v);

template <>
__device__ __forceinline__ __half rt_from_f32<__half>(float v) {
  return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 rt_from_f32<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

__device__ __forceinline__ int rt_start_of(const V100QsaTokens &l, int seq) {
  return l.seq_start ? l.seq_start[seq] : seq * l.q_len;
}

__device__ __forceinline__ int rt_len_of(const V100QsaTokens &l, int seq) {
  return l.seq_len ? l.seq_len[seq] : l.q_len;
}

__device__ __forceinline__ long long rt_paged_slot(const V100QsaPaged &pg, int seq, int pos) {
  const int page =
      pg.block_tables[static_cast<size_t>(seq) * pg.max_blocks_per_seq + pos / pg.block_size];
  return static_cast<long long>(page) * pg.block_size + pos % pg.block_size;
}

__device__ __forceinline__ bool rt_dup_slot(const uint32_t *slots, int seq, uint32_t slot) {
  for (int p = 0; p < seq; ++p) {
    if (slots[p] == slot) {
      return true;
    }
  }
  return false;
}

// Applies any committed speculative prefix into tail_raw/tail_rope before computing block keys.
template <typename T>
__global__ void qsa_tail_apply_pending_kernel(MistralrsQsaRawTailSpecParams p) {
  const int seq = blockIdx.x;
  if (seq >= p.layout.n_seqs) {
    return;
  }
  const uint32_t slot = p.slots[seq];
  if (slot == TAIL_PAD_SLOT || rt_dup_slot(p.slots, seq, slot)) {
    return;
  }
  const int len = rt_len_of(p.layout, seq);
  const int first = rt_start_of(p.layout, seq);
  if (len <= 0 || (p.slot_mapping != nullptr && p.slot_mapping[first] < 0)) {
    return;
  }
  if (p.commit_state == nullptr || p.verify_meta == nullptr) {
    return;
  }
  const int end = static_cast<int>(p.paged.kv_lens[seq]);
  const int base = end - len;
  uint32_t *meta = p.verify_meta + static_cast<size_t>(slot) * META_STRIDE;
  const uint32_t c_epoch = p.commit_state[static_cast<size_t>(slot) * 2 + 0];
  const uint32_t c_keep = p.commit_state[static_cast<size_t>(slot) * 2 + 1];
  const uint32_t a_epoch = meta[2];

  if (p.is_verify == 0 && base == 0) {
    if (threadIdx.x == 0) {
      meta[2] = c_epoch;
    }
    return;
  }
  if (c_epoch == a_epoch) {
    return;
  }

  const int v_base = static_cast<int>(meta[0]);
  const int v_len = static_cast<int>(meta[1]);
  const int keep = static_cast<int>(c_keep);
  if (keep > 0 && keep <= v_len && p.verify_raw != nullptr && p.verify_rope != nullptr) {
    const int v_end = v_base + keep;
    const int tail_len = v_end % TAIL_RATIO;
    const int start = v_end - tail_len;
    const int rope_stride = 2 * p.half_rot;
    T *tail = static_cast<T *>(p.tail_raw) +
              static_cast<size_t>(slot) * TAIL_TOKENS * INDEX_HEAD_DIM;
    const T *v_raw = static_cast<const T *>(p.verify_raw) +
                     static_cast<size_t>(slot) * p.max_verify_tokens * INDEX_HEAD_DIM;
    for (int i = threadIdx.x; i < tail_len * INDEX_HEAD_DIM; i += blockDim.x) {
      const int pos = start + i / INDEX_HEAD_DIM;
      if (pos >= v_base) {
        tail[i] =
            v_raw[static_cast<size_t>(pos - v_base) * INDEX_HEAD_DIM + i % INDEX_HEAD_DIM];
      }
    }
    if (tail_len != 0 && start >= v_base) {
      T *rope = static_cast<T *>(p.tail_rope) + static_cast<size_t>(slot) * rope_stride;
      const T *v_rope = static_cast<const T *>(p.verify_rope) +
                        static_cast<size_t>(slot) * p.max_verify_tokens * rope_stride +
                        static_cast<size_t>(start - v_base) * rope_stride;
      for (int i = threadIdx.x; i < rope_stride; i += blockDim.x) {
        rope[i] = v_rope[i];
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    meta[2] = c_epoch;
  }
}

template <typename T, bool WRITE_I8 = false>
__global__ void qsa_tail_finalize_spec_kernel(MistralrsQsaRawTailSpecParams p) {
  const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (t >= p.layout.n_tokens) {
    return;
  }
  int seq = p.layout.tok_seq ? p.layout.tok_seq[t] : t / p.layout.q_len;
  if (seq < 0) {
    return;
  }
  const int len = rt_len_of(p.layout, seq);
  const int local = p.layout.tok_seq ? p.layout.tok_local[t] : t % p.layout.q_len;
  const int pos = static_cast<int>(p.paged.kv_lens[seq]) - len + local;
  if (pos < 0 || (pos + 1) % TAIL_RATIO != 0) {
    return;
  }
  if (p.slot_mapping != nullptr && p.slot_mapping[t] < 0) {
    return;
  }
  const uint32_t slot = p.slots[seq];
  if (slot == TAIL_PAD_SLOT) {
    return;
  }
  const int start = pos + 1 - TAIL_RATIO;
  const int base = static_cast<int>(p.paged.kv_lens[seq]) - len;
  const int first = rt_start_of(p.layout, seq);
  const T *tail = static_cast<const T *>(p.tail_raw) +
                  static_cast<size_t>(slot) * TAIL_TOKENS * INDEX_HEAD_DIM;
  const T *raw = static_cast<const T *>(p.raw_key);
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int m = 0; m < TAIL_RATIO; ++m) {
    const int pos_m = start + m;
    const T *src = pos_m < base
                       ? tail + (pos_m % TAIL_RATIO) * INDEX_HEAD_DIM
                       : raw + static_cast<size_t>(first + pos_m - base) * INDEX_HEAD_DIM;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] += rt_to_f32(src[lane * 4 + i]);
    }
  }
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = rt_to_f32(rt_from_f32<T>(v[i] * (1.0f / static_cast<float>(TAIL_RATIO))));
    ss = fmaf(v[i], v[i], ss);
  }
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_xor_sync(FULL_MASK, ss, off);
  }
  const float inv = rsqrtf(ss * (1.0f / static_cast<float>(INDEX_HEAD_DIM)) + p.eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = rt_to_f32(rt_from_f32<T>(v[i] * inv * p.norm_weight[lane * 4 + i]));
  }
  const int half_rot = p.half_rot;
  const T *cs = start < base
                    ? static_cast<const T *>(p.tail_rope) + static_cast<size_t>(slot) * 2 * half_rot
                    : static_cast<const T *>(p.cos) +
                          static_cast<size_t>(first + start - base) * half_rot;
  const T *sn = start < base
                    ? cs + half_rot
                    : static_cast<const T *>(p.sin) +
                          static_cast<size_t>(first + start - base) * half_rot;
  const long long blk_row = rt_paged_slot(p.paged, seq, start) / TAIL_RATIO;
  float out[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[i] = v[i];
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane * 4 + i;
    const float partner = __shfl_sync(
        FULL_MASK, v[i], d < half_rot ? lane + half_rot / 4 : (lane - half_rot / 4) & 31);
    if (d < half_rot) {
      out[i] = v[i] * rt_to_f32(cs[d]) - partner * rt_to_f32(sn[d]);
    } else if (d < 2 * half_rot) {
      out[i] = v[i] * rt_to_f32(cs[d - half_rot]) + partner * rt_to_f32(sn[d - half_rot]);
    }
  }
  __syncwarp();
  if constexpr (WRITE_I8) {
    float f[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      f[i] = rt_to_f32(rt_from_f32<T>(out[i]));
      amax = fmaxf(amax, fabsf(f[i]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, off));
    }
    const float raw_scale = fminf(amax * BLOCK_KEY_I8_INV_QMAX, BLOCK_KEY_I8_F16_MAX);
    const __half scale_h = __float2half_rn(raw_scale);
    const float scale_f = __half2float(scale_h);
    const float inv_scale = scale_f > 0.0f ? (1.0f / scale_f) : 0.0f;
    uint32_t packed = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float qf = fminf(BLOCK_KEY_I8_QMAX, fmaxf(-BLOCK_KEY_I8_QMAX, rintf(f[i] * inv_scale)));
      const int qi = static_cast<int>(qf);
      packed |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * i);
    }
    uint8_t *dst_u8 = static_cast<uint8_t *>(p.block_keys) + blk_row * BLOCK_KEY_I8_ROW_BYTES;
    reinterpret_cast<uint32_t *>(dst_u8)[lane] = packed;
    if (lane == 0) {
      *reinterpret_cast<__half *>(dst_u8 + BLOCK_KEY_I8_SCALE_OFFSET) = scale_h;
      *reinterpret_cast<uint16_t *>(dst_u8 + BLOCK_KEY_I8_SCALE_OFFSET + 2) = 0u;
      *reinterpret_cast<uint32_t *>(dst_u8 + BLOCK_KEY_I8_SCALE_OFFSET + 4) = 0u;
    }
  } else {
    T *dst = static_cast<T *>(p.block_keys) + blk_row * INDEX_HEAD_DIM;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      dst[lane * 4 + i] = rt_from_f32<T>(out[i]);
    }
  }
}

// Verify stages raw keys and cos/sin into verify_* without mutating tail_raw/tail_rope.
template <typename T>
__global__ void qsa_tail_save_or_update_kernel(MistralrsQsaRawTailSpecParams p) {
  const int seq = blockIdx.x;
  if (seq >= p.layout.n_seqs) {
    return;
  }
  const uint32_t slot = p.slots[seq];
  if (slot == TAIL_PAD_SLOT || rt_dup_slot(p.slots, seq, slot)) {
    return;
  }
  const int end = static_cast<int>(p.paged.kv_lens[seq]);
  const int len = rt_len_of(p.layout, seq);
  const int base = end - len;
  const int first = rt_start_of(p.layout, seq);
  if (len <= 0 || (p.slot_mapping != nullptr && p.slot_mapping[first] < 0)) {
    return;
  }

  const T *raw = static_cast<const T *>(p.raw_key);
  const T *cs_in = static_cast<const T *>(p.cos);
  const T *sn_in = static_cast<const T *>(p.sin);
  const int half_rot = p.half_rot;
  const int rope_stride = 2 * half_rot;

  if (p.is_verify != 0) {
    const int save_len = len < p.max_verify_tokens ? len : p.max_verify_tokens;
    T *v_raw = static_cast<T *>(p.verify_raw) +
               static_cast<size_t>(slot) * p.max_verify_tokens * INDEX_HEAD_DIM;
    T *v_rope = static_cast<T *>(p.verify_rope) +
                static_cast<size_t>(slot) * p.max_verify_tokens * rope_stride;
    for (int i = threadIdx.x; i < save_len * INDEX_HEAD_DIM; i += blockDim.x) {
      v_raw[i] = raw[static_cast<size_t>(first) * INDEX_HEAD_DIM + i];
    }
    for (int i = threadIdx.x; i < save_len * rope_stride; i += blockDim.x) {
      const int q = i / rope_stride;
      const int r = i - q * rope_stride;
      v_rope[i] = r < half_rot ? cs_in[static_cast<size_t>(first + q) * half_rot + r]
                               : sn_in[static_cast<size_t>(first + q) * half_rot + (r - half_rot)];
    }
    if (threadIdx.x == 0 && p.verify_meta != nullptr) {
      uint32_t *meta = p.verify_meta + static_cast<size_t>(slot) * META_STRIDE;
      meta[0] = static_cast<uint32_t>(base);
      meta[1] = static_cast<uint32_t>(save_len);
    }
    return;
  }

  const int tail_len = end % TAIL_RATIO;
  const int start = end - tail_len;
  T *tail = static_cast<T *>(p.tail_raw) +
            static_cast<size_t>(slot) * TAIL_TOKENS * INDEX_HEAD_DIM;
  for (int i = threadIdx.x; i < tail_len * INDEX_HEAD_DIM; i += blockDim.x) {
    const int pos = start + i / INDEX_HEAD_DIM;
    if (pos >= base) {
      tail[i] = raw[static_cast<size_t>(first + pos - base) * INDEX_HEAD_DIM + i % INDEX_HEAD_DIM];
    }
  }
  if (base == 0) {
    for (int i = tail_len * INDEX_HEAD_DIM + threadIdx.x; i < TAIL_TOKENS * INDEX_HEAD_DIM;
         i += blockDim.x) {
      tail[i] = rt_from_f32<T>(0.0f);
    }
    if (tail_len == 0) {
      T *rope = static_cast<T *>(p.tail_rope) + static_cast<size_t>(slot) * rope_stride;
      for (int i = threadIdx.x; i < rope_stride; i += blockDim.x) {
        rope[i] = rt_from_f32<T>(0.0f);
      }
    }
  }
  if (tail_len != 0 && start >= base) {
    T *rope = static_cast<T *>(p.tail_rope) + static_cast<size_t>(slot) * rope_stride;
    const T *cs = cs_in + static_cast<size_t>(first + start - base) * half_rot;
    const T *sn = sn_in + static_cast<size_t>(first + start - base) * half_rot;
    for (int i = threadIdx.x; i < half_rot; i += blockDim.x) {
      rope[i] = cs[i];
      rope[half_rot + i] = sn[i];
    }
  }
}

template <typename T, bool WRITE_I8 = false>
void launch_raw_tail_spec(const MistralrsQsaRawTailSpecParams &p, cudaStream_t s) {
  if (p.layout.n_seqs > 0 && p.commit_state != nullptr && p.verify_meta != nullptr) {
    qsa_tail_apply_pending_kernel<T><<<p.layout.n_seqs, UPDATE_THREADS, 0, s>>>(p);
  }
  const int warps = FINALIZE_THREADS / 32;
  const int fin_blocks = (p.layout.n_tokens + warps - 1) / warps;
  if (fin_blocks > 0) {
    qsa_tail_finalize_spec_kernel<T, WRITE_I8><<<fin_blocks, FINALIZE_THREADS, 0, s>>>(p);
  }
  if (p.layout.n_seqs > 0) {
    qsa_tail_save_or_update_kernel<T><<<p.layout.n_seqs, UPDATE_THREADS, 0, s>>>(p);
  }
}

} // namespace raw_tail_spec

extern "C" int32_t mistralrs_v100_qsa_raw_tail_spec(
    const MistralrsQsaRawTailSpecParams *params, int64_t stream) {
  if (params == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (params->layout.n_tokens <= 0) {
    return cudaSuccess;
  }
  if (params->half_rot <= 0 || params->half_rot > 64 || (params->half_rot % 4) != 0) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (params->dtype == 0) {
    raw_tail_spec::launch_raw_tail_spec<__half, false>(*params, s);
  } else if (params->dtype == 1) {
    raw_tail_spec::launch_raw_tail_spec<__nv_bfloat16, false>(*params, s);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_qsa_raw_tail_spec_i8(
    const MistralrsQsaRawTailSpecParams *params, int64_t stream) {
  if (params == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (params->layout.n_tokens <= 0) {
    return cudaSuccess;
  }
  if (params->half_rot <= 0 || params->half_rot > 64 || (params->half_rot % 4) != 0) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (params->dtype == 0) {
    raw_tail_spec::launch_raw_tail_spec<__half, true>(*params, s);
  } else if (params->dtype == 1) {
    raw_tail_spec::launch_raw_tail_spec<__nv_bfloat16, true>(*params, s);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}
