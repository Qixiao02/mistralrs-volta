// Ported from 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM) at 3d56d991, Apache License 2.0; modified.
// See THIRD_PARTY_NOTICES.md.
// QSA sparse attention for SM70 decode and small batches the way 1Cat runs it: a query's key list (its selected 4-key
// blocks, then the visible keys of its open block) splits into 16-key tiles, each split keeps an exp2 online softmax
// whose probabilities meet V in the cache dtype, writes its normalized f32 output with a base-2 LSE, and a second
// kernel merges the splits.

#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Same layouts as Q4Tokens and Q4Paged in qwen4_exp.cu; both arrive by value from Rust.
struct SplitkTokens {
  const int *tok_seq;
  const int *tok_local;
  const int *seq_start;
  const int *seq_len;
  int n_tokens;
  int n_seqs;
  int q_len;
};

struct SplitkPaged {
  const int *block_tables;
  const unsigned int *kv_lens;
  int max_blocks_per_seq;
  int block_size;
};

// part_out [splits, tokens, q_heads, 256] and part_lse [splits, tokens, q_heads] are unused when splits is 1.
struct SplitkArgs {
  const void *q;
  const void *k_cache;
  const void *v_cache;
  SplitkTokens tokens;
  SplitkPaged paged;
  const int *selected;
  const int *n_selected;
  void *out;
  float *part_out;
  float *part_lse;
  int topk;
  int ratio;
  int n_q_heads;
  int n_kv_heads;
  int cache_blocks;
  int splits;
  int warps;
  float scale;
  int flashinfer_layout;
  int dtype;
};

namespace {

constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int HEAD_DIM = 256;
constexpr int LANE_DIMS = HEAD_DIM / WARP;
// Paged keys are [blocks, kv_heads, 256 / 8, block_size, 8]: a 16-byte run of dims per key.
constexpr int K_SPLIT = 8;
// Keys per selected block (the compress ratio); a block's keys share one page.
constexpr int KEYS = 4;
// 1Cat's SM70 tile: 16 key columns, four blocks.
constexpr int BLOCK_N = 16;
constexpr int TILE_GROUPS = BLOCK_N / KEYS;
// q heads per kv head; Qwen3.8-Flash-Next keeps 24:4 at every TP size.
constexpr int HEADS = 6;
// 1Cat's masked score and initial running max, and its normalizer floor.
constexpr float MASKED = -1.0e20f;
constexpr float MIN_NORMALIZER = 1.0e-20f;
constexpr float LOG2E = 1.4426950408889634f;
// The largest split count 1Cat's launch profile picks.
constexpr int MAX_SPLITS = 64;
constexpr int MERGE_THREADS = 64;
constexpr int MERGE_DIMS = HEAD_DIM / MERGE_THREADS;
// Tiles whose blocks resolve to pages per pass through shared memory.
constexpr int CHUNK_TILES = 64;
constexpr int CHUNK_GROUPS = CHUNK_TILES * TILE_GROUPS;
// A warp scores one block at a time: 4 keys x 6 heads reduce-scatter over the lanes to 3 values per lane, lane bits
// 4..3 picking the key, bit 2 the head triple and bits 1..0 holding copies.
constexpr int SCORES = KEYS * HEADS;
constexpr int OWN = 3;
constexpr int KEY_SHIFT = 3;
constexpr int HEAD_SHIFT = 2;
constexpr int COPY_MASK = 3;

static_assert(LANE_DIMS == K_SPLIT, "each lane owns one 16-byte run of key dims");
static_assert(MERGE_DIMS == 4, "a merge thread reads one float4 per split");
static_assert(KEYS << KEY_SHIFT == WARP && 2 << HEAD_SHIFT == 1 << KEY_SHIFT && COPY_MASK + 1 == 1 << HEAD_SHIFT &&
                  HEADS == 2 * OWN,
              "reduce_scatter<KEYS * HEADS> leaves each lane one key and one head triple");

struct SlotSmem {
  int head[CHUNK_GROUPS];
  int off_live[CHUNK_GROUPS];
};

template <int WARPS> struct PartialSmem {
  union {
    struct {
      SlotSmem slots;
      // Per-warp tile maxima, double buffered by tile parity so one barrier per tile suffices.
      float max[2][WARPS][HEADS];
      float p[WARPS][TILE_GROUPS / WARPS * KEYS][HEADS];
    } tile;
    struct {
      float acc[WARPS][HEADS][HEAD_DIM];
      float l[WARPS][HEADS];
    } merge;
  } u;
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

template <typename T> __device__ __forceinline__ float2 to_float2(uint32_t w);

template <> __device__ __forceinline__ float2 to_float2<__half>(uint32_t w) {
  return make_float2(__half2float(__ushort_as_half((unsigned short)(w & 0xffffu))),
                     __half2float(__ushort_as_half((unsigned short)(w >> 16))));
}

template <> __device__ __forceinline__ float2 to_float2<__nv_bfloat16>(uint32_t w) {
  return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}

template <typename T> __device__ __forceinline__ void to_float8(const uint4 &w, float *f) {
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

template <> __device__ __forceinline__ __half from_float<__half>(float v) { return __float2half_rn(v); }

template <> __device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

// The value tl.dot(p.to(v.dtype), v) multiplies.
template <typename T> __device__ __forceinline__ float round_to(float v);

template <> __device__ __forceinline__ float round_to<__half>(float v) { return __half2float(__float2half_rn(v)); }

template <> __device__ __forceinline__ float round_to<__nv_bfloat16>(float v) {
  return __uint_as_float((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v)) << 16);
}

template <bool FI> __device__ __forceinline__ int acc_dim(int x, int lane) {
  return FI ? lane * LANE_DIMS + x : x * WARP + lane;
}

// v[i] for a compile-time-unrolled i; avoids a runtime index into a register array.
template <int N> __device__ __forceinline__ float pick(const float (&v)[N], int i) {
  float r = v[0];
#pragma unroll
  for (int j = 1; j < N; ++j) {
    r = i == j ? v[j] : r;
  }
  return r;
}

// Sums v[0..N) over the lanes. Each halving step keeps the half picked by the lane's bit at offset O and adds the
// partner's copy of it; once N is odd the remaining offsets sum all of v. Lane l ends with its share in v[0..).
template <int N, int O> __device__ __forceinline__ void reduce_scatter(float *v, int lane) {
  if constexpr (O > 0) {
    if constexpr (N % 2 == 0) {
      const bool upper = (lane & O) != 0;
#pragma unroll
      for (int i = 0; i < N / 2; ++i) {
        const float send = upper ? v[i] : v[i + N / 2];
        const float keep = upper ? v[i + N / 2] : v[i];
        v[i] = keep + __shfl_xor_sync(FULL_MASK, send, O);
      }
      reduce_scatter<N / 2, O / 2>(v, lane);
    } else {
#pragma unroll
      for (int i = 0; i < N; ++i) {
        v[i] += __shfl_xor_sync(FULL_MASK, v[i], O);
      }
      reduce_scatter<N, O / 2>(v, lane);
    }
  }
}

// Absolute kv position of flattened token t, or -1 for padding.
__device__ __forceinline__ int token_pos(const SplitkTokens &l, const SplitkPaged &pg, int t, int &seq) {
  seq = l.tok_seq ? l.tok_seq[t] : t / l.q_len;
  if (seq < 0) {
    return -1;
  }
  const int len = l.seq_len ? l.seq_len[seq] : l.q_len;
  const int local = l.tok_seq ? l.tok_local[t] : t % l.q_len;
  return (int)pg.kv_lens[seq] - len + local;
}

// Group gi of token t's key list: selected block gi, the open block's visible keys right after the selection, or
// nothing. Writes the page's kv-head row (-1 when nothing loads) and (offset << 3) | live keys.
__device__ __forceinline__ void resolve_group(const SplitkArgs &a, int t, int seq, int g, int gi, int n_sel,
                                              int tail_start, int tail, int &head, int &off_live) {
  int first = 0;
  int live = 0;
  if (gi < n_sel) {
    first = __ldg(a.selected + (size_t)t * a.topk + gi) * KEYS;
    live = KEYS;
  } else if (gi == n_sel && tail > 0) {
    first = tail_start;
    live = tail;
  }
  head = -1;
  off_live = 0;
  if (live == 0 || first < 0) {
    return;
  }
  const int logical_page = first / a.paged.block_size;
  if (logical_page >= a.paged.max_blocks_per_seq) {
    return;
  }
  const int page = __ldg(a.paged.block_tables + (size_t)seq * a.paged.max_blocks_per_seq + logical_page);
  if (page < 0 || page >= a.cache_blocks) {
    return;
  }
  head = page * a.n_kv_heads + g;
  off_live = ((first % a.paged.block_size) << 3) | live;
}

// Keys at or past `live` stay zero, as 1Cat's masked loads leave them.
template <bool FI, typename T>
__device__ __forceinline__ void load_k(const T *k, size_t bs, int head, int off, int live, int lane,
                                       uint4 (&kr)[KEYS]) {
#pragma unroll
  for (int u = 0; u < KEYS; ++u) {
    kr[u] = make_uint4(0u, 0u, 0u, 0u);
  }
  if (live == 0) {
    return;
  }
  const T *base = FI ? k + ((size_t)head * bs + off) * HEAD_DIM + lane * LANE_DIMS
                     : k + (((size_t)head * (HEAD_DIM / K_SPLIT) + lane) * bs + off) * K_SPLIT;
  const size_t step = FI ? HEAD_DIM : K_SPLIT;
#pragma unroll
  for (int u = 0; u < KEYS; ++u) {
    if (u < live) {
      kr[u] = __ldg(reinterpret_cast<const uint4 *>(base + u * step));
    }
  }
}

template <typename T>
__device__ __forceinline__ void load_v(const T *v, size_t bs, int head, int off, int live, int lane, VRegs<false> &vr) {
#pragma unroll
  for (int x = 0; x < LANE_DIMS; ++x) {
    vr.w[x] = make_uint2(0u, 0u);
  }
  if (live == 0) {
    return;
  }
  const T *base = v + ((size_t)head * HEAD_DIM + lane) * bs + off;
#pragma unroll
  for (int x = 0; x < LANE_DIMS; ++x) {
    vr.w[x] = __ldg(reinterpret_cast<const uint2 *>(base + (size_t)x * WARP * bs));
  }
  // An open block's slots past the query may hold anything, NaN included, and 0 * NaN would reach the sums.
  if (live < KEYS) {
    const uint32_t lo = live > 1 ? 0xffffffffu : 0x0000ffffu;
    const uint32_t hi = live > 3 ? 0xffffffffu : live > 2 ? 0x0000ffffu : 0u;
#pragma unroll
    for (int x = 0; x < LANE_DIMS; ++x) {
      vr.w[x].x &= lo;
      vr.w[x].y &= hi;
    }
  }
}

template <typename T>
__device__ __forceinline__ void load_v(const T *v, size_t bs, int head, int off, int live, int lane, VRegs<true> &vr) {
#pragma unroll
  for (int u = 0; u < KEYS; ++u) {
    vr.w[u] = make_uint4(0u, 0u, 0u, 0u);
  }
  if (live == 0) {
    return;
  }
  const T *base = v + ((size_t)head * bs + off) * HEAD_DIM + lane * LANE_DIMS;
#pragma unroll
  for (int u = 0; u < KEYS; ++u) {
    if (u < live) {
      vr.w[u] = __ldg(reinterpret_cast<const uint4 *>(base + u * HEAD_DIM));
    }
  }
}

// The keys of the warp's blocks starting at shared slot `slot`.
template <bool FI, typename T, int GROUPS>
__device__ __forceinline__ void load_tile_k(const SlotSmem &slots, int slot, const T *k, size_t bs, int lane,
                                            uint4 (&kr)[GROUPS][KEYS]) {
#pragma unroll
  for (int j = 0; j < GROUPS; ++j) {
    const int ol = slots.off_live[slot + j];
    load_k<FI>(k, bs, slots.head[slot + j], ol >> 3, ol & 7, lane, kr[j]);
  }
}

template <typename T, bool FI, int GROUPS>
__device__ __forceinline__ void load_tile_v(const SlotSmem &slots, int slot, const T *v, size_t bs, int lane,
                                            VRegs<FI> (&vr)[GROUPS]) {
#pragma unroll
  for (int j = 0; j < GROUPS; ++j) {
    const int ol = slots.off_live[slot + j];
    load_v(v, bs, slots.head[slot + j], ol >> 3, ol & 7, lane, vr[j]);
  }
}

template <typename T>
__device__ __forceinline__ void accumulate_v(const VRegs<false> &v, const float (&p)[KEYS][HEADS],
                                             float (&acc)[HEADS][LANE_DIMS]) {
#pragma unroll
  for (int x = 0; x < LANE_DIMS; ++x) {
    const float2 a = to_float2<T>(v.w[x].x);
    const float2 b = to_float2<T>(v.w[x].y);
    const float vk[KEYS] = {a.x, a.y, b.x, b.y};
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
      float r = acc[h][x];
#pragma unroll
      for (int u = 0; u < KEYS; ++u) {
        r = fmaf(p[u][h], vk[u], r);
      }
      acc[h][x] = r;
    }
  }
}

template <typename T>
__device__ __forceinline__ void accumulate_v(const VRegs<true> &v, const float (&p)[KEYS][HEADS],
                                             float (&acc)[HEADS][LANE_DIMS]) {
#pragma unroll
  for (int u = 0; u < KEYS; ++u) {
    float vf[LANE_DIMS];
    to_float8<T>(v.w[u], vf);
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
#pragma unroll
      for (int x = 0; x < LANE_DIMS; ++x) {
        acc[h][x] = fmaf(p[u][h], vf[x], acc[h][x]);
      }
    }
  }
}

// _qsa_sparse_paged_gqa_splitk_kernel. Grid (tokens, kv_heads, splits); split z takes tiles
// [z * tiles / splits, (z + 1) * tiles / splits) of the token's key columns, skipping tiles past its last live key.
template <typename T, int WARPS, bool FI>
__global__ void __launch_bounds__(WARPS *WARP) qsa_splitk_partial_kernel(const SplitkArgs a) {
  constexpr int THREADS = WARPS * WARP;
  constexpr int GROUPS = TILE_GROUPS / WARPS;
  __shared__ PartialSmem<WARPS> sm;
  const T *kc = static_cast<const T *>(a.k_cache);
  const T *vc = static_cast<const T *>(a.v_cache);
  const size_t bs = (size_t)a.paged.block_size;
  const int t = blockIdx.x;
  const int g = blockIdx.y;
  const int split = blockIdx.z;
  const int splits = gridDim.z;
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const size_t row0 = (size_t)t * a.n_q_heads + (size_t)g * HEADS;

  int seq;
  const int pos = token_pos(a.tokens, a.paged, t, seq);
  int n_sel = 0;
  int tail_start = 0;
  int tail = 0;
  if (pos >= 0) {
    n_sel = a.n_selected[t];
    tail_start = (pos + 1) / KEYS * KEYS;
    tail = pos + 1 - tail_start;
  }
  const int live_cols = n_sel * KEYS + tail;
  const int tiles = (a.topk * KEYS + KEYS - 1 + BLOCK_N - 1) / BLOCK_N;
  const int tile_begin = split * tiles / splits;
  const int tile_end = min((split + 1) * tiles / splits, (live_cols + BLOCK_N - 1) / BLOCK_N);

  // The lane's scores after the reduce-scatter: key column `col` of each block, heads `hs * 3 + k`.
  const int col = lane >> KEY_SHIFT;
  const int hs = (lane >> HEAD_SHIFT) & 1;
  const bool writer = (lane & COPY_MASK) == 0;
  const bool max_writer = (lane & ~(1 << HEAD_SHIFT)) == 0;

  float q[HEADS][LANE_DIMS];
  float acc[HEADS][LANE_DIMS];
  float m[HEADS];
  float l_own[OWN];
#pragma unroll
  for (int h = 0; h < HEADS; ++h) {
    m[h] = MASKED;
#pragma unroll
    for (int x = 0; x < LANE_DIMS; ++x) {
      acc[h][x] = 0.0f;
      q[h][x] = 0.0f;
    }
  }
#pragma unroll
  for (int k = 0; k < OWN; ++k) {
    l_own[k] = 0.0f;
  }
  if (tile_begin < tile_end) {
    const T *qp = static_cast<const T *>(a.q);
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
      to_float8<T>(__ldg(reinterpret_cast<const uint4 *>(qp + (row0 + h) * HEAD_DIM + lane * LANE_DIMS)), q[h]);
    }
  }
  const float scale_log2 = a.scale * LOG2E;

  for (int c0 = tile_begin; c0 < tile_end; c0 += CHUNK_TILES) {
    const int c1 = min(tile_end, c0 + CHUNK_TILES);
    const int n_groups = (c1 - c0) * TILE_GROUPS;
    __syncthreads();
    for (int i = threadIdx.x; i < n_groups; i += THREADS) {
      resolve_group(a, t, seq, g, c0 * TILE_GROUPS + i, n_sel, tail_start, tail, sm.u.tile.slots.head[i],
                    sm.u.tile.slots.off_live[i]);
    }
    __syncthreads();
    // Like Triton's two stages: a tile's keys load once the previous tile has its scores, its values once the
    // previous tile has finished PV.
    uint4 kr[GROUPS][KEYS];
    VRegs<FI> vr[GROUPS];
    load_tile_k<FI>(sm.u.tile.slots, warp * GROUPS, kc, bs, lane, kr);
    load_tile_v(sm.u.tile.slots, warp * GROUPS, vc, bs, lane, vr);
    for (int tile = c0; tile < c1; ++tile) {
      const int parity = tile & 1;
      const int slot = (tile - c0) * TILE_GROUPS + warp * GROUPS;
      const bool more = tile + 1 < c1;
      bool valid[GROUPS];
#pragma unroll
      for (int j = 0; j < GROUPS; ++j) {
        valid[j] = col < (sm.u.tile.slots.off_live[slot + j] & 7);
      }

      // scores = tl.dot(query, keys) * qk_scale_log2, masked to -1e20
      float s[GROUPS][OWN];
#pragma unroll
      for (int j = 0; j < GROUPS; ++j) {
        float part[SCORES];
#pragma unroll
        for (int u = 0; u < KEYS; ++u) {
          float kf[LANE_DIMS];
          to_float8<T>(kr[j][u], kf);
#pragma unroll
          for (int h = 0; h < HEADS; ++h) {
            float d = 0.0f;
#pragma unroll
            for (int x = 0; x < LANE_DIMS; ++x) {
              d = fmaf(q[h][x], kf[x], d);
            }
            part[u * HEADS + h] = d;
          }
        }
        reduce_scatter<SCORES, WARP / 2>(part, lane);
#pragma unroll
        for (int k = 0; k < OWN; ++k) {
          s[j][k] = valid[j] ? part[k] * scale_log2 : MASKED;
        }
      }
      if (more) {
        load_tile_k<FI>(sm.u.tile.slots, slot + TILE_GROUPS, kc, bs, lane, kr);
      }

      float mx[OWN];
#pragma unroll
      for (int k = 0; k < OWN; ++k) {
        mx[k] = s[0][k];
#pragma unroll
        for (int j = 1; j < GROUPS; ++j) {
          mx[k] = fmaxf(mx[k], s[j][k]);
        }
        mx[k] = fmaxf(mx[k], __shfl_xor_sync(FULL_MASK, mx[k], 1 << KEY_SHIFT));
        mx[k] = fmaxf(mx[k], __shfl_xor_sync(FULL_MASK, mx[k], 2 << KEY_SHIFT));
      }
      if (max_writer) {
#pragma unroll
        for (int k = 0; k < OWN; ++k) {
          sm.u.tile.max[parity][warp][hs * OWN + k] = mx[k];
        }
      }
      __syncthreads();

      float m_new[HEADS];
      float alpha[HEADS];
#pragma unroll
      for (int h = 0; h < HEADS; ++h) {
        float top = sm.u.tile.max[parity][0][h];
#pragma unroll
        for (int w = 1; w < WARPS; ++w) {
          top = fmaxf(top, sm.u.tile.max[parity][w][h]);
        }
        m_new[h] = fmaxf(m[h], top);
        alpha[h] = exp2f(m[h] - m_new[h]);
        m[h] = m_new[h];
      }

      // The normalizer sums the f32 probabilities, PV takes them rounded to the cache dtype.
      float psum[OWN];
#pragma unroll
      for (int k = 0; k < OWN; ++k) {
        psum[k] = 0.0f;
        const float top = pick(m_new, hs * OWN + k);
#pragma unroll
        for (int j = 0; j < GROUPS; ++j) {
          const float p = valid[j] ? exp2f(s[j][k] - top) : 0.0f;
          psum[k] += p;
          if (writer) {
            sm.u.tile.p[warp][j * KEYS + col][hs * OWN + k] = round_to<T>(p);
          }
        }
        psum[k] += __shfl_xor_sync(FULL_MASK, psum[k], 1 << KEY_SHIFT);
        psum[k] += __shfl_xor_sync(FULL_MASK, psum[k], 2 << KEY_SHIFT);
        l_own[k] = l_own[k] * pick(alpha, hs * OWN + k) + psum[k];
      }
      __syncwarp();

#pragma unroll
      for (int h = 0; h < HEADS; ++h) {
#pragma unroll
        for (int x = 0; x < LANE_DIMS; ++x) {
          acc[h][x] *= alpha[h];
        }
      }
#pragma unroll
      for (int j = 0; j < GROUPS; ++j) {
        float p[KEYS][HEADS];
#pragma unroll
        for (int u = 0; u < KEYS; ++u) {
#pragma unroll
          for (int h = 0; h < HEADS; ++h) {
            p[u][h] = sm.u.tile.p[warp][j * KEYS + u][h];
          }
        }
        accumulate_v<T>(vr[j], p, acc);
      }
      if (more) {
        load_tile_v(sm.u.tile.slots, slot + TILE_GROUPS, vc, bs, lane, vr);
      }
    }
  }

  __syncthreads();
#pragma unroll
  for (int h = 0; h < HEADS; ++h) {
#pragma unroll
    for (int x = 0; x < LANE_DIMS; ++x) {
      sm.u.merge.acc[warp][h][acc_dim<FI>(x, lane)] = acc[h][x];
    }
  }
  if (max_writer) {
#pragma unroll
    for (int k = 0; k < OWN; ++k) {
      sm.u.merge.l[warp][hs * OWN + k] = l_own[k];
    }
  }
  __syncthreads();
  T *out = static_cast<T *>(a.out);
  for (int i = threadIdx.x; i < HEADS * HEAD_DIM; i += THREADS) {
    const int h = i / HEAD_DIM;
    const int d = i % HEAD_DIM;
    float sum = 0.0f;
    float l = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      sum += sm.u.merge.acc[w][h][d];
      l += sm.u.merge.l[w][h];
    }
    const bool has_values = l > 0.0f;
    const float o = has_values ? sum / fmaxf(l, MIN_NORMALIZER) : 0.0f;
    const size_t row = row0 + h;
    if (splits == 1) {
      out[row * HEAD_DIM + d] = from_float<T>(o);
    } else {
      const size_t part = ((size_t)split * a.tokens.n_tokens + t) * a.n_q_heads + g * HEADS + h;
      a.part_out[part * HEAD_DIM + d] = o;
      if (d == 0) {
        a.part_lse[part] = has_values ? m[h] + log2f(fmaxf(l, MIN_NORMALIZER)) : -INFINITY;
      }
    }
  }
}

// _qsa_merge_splitk_kernel. Grid (tokens, q_heads); thread i merges dims 4 i .. 4 i + 3 over the splits in order.
template <typename T>
__global__ void __launch_bounds__(MERGE_THREADS)
    qsa_splitk_merge_kernel(const float *__restrict__ part_out, const float *__restrict__ part_lse, int tokens,
                            int n_q_heads, int splits, T *__restrict__ out) {
  __shared__ float lse[MAX_SPLITS];
  __shared__ float weight[MAX_SPLITS];
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  for (int s = threadIdx.x; s < splits; s += MERGE_THREADS) {
    lse[s] = part_lse[((size_t)s * tokens + t) * n_q_heads + h];
  }
  __syncthreads();
  float top = -INFINITY;
  for (int s = 0; s < splits; ++s) {
    top = fmaxf(top, lse[s]);
  }
  const bool has_values = top > -INFINITY;
  for (int s = threadIdx.x; s < splits; s += MERGE_THREADS) {
    weight[s] = has_values ? exp2f(lse[s] - top) : 0.0f;
  }
  __syncthreads();
  float denominator = 0.0f;
  float acc[MERGE_DIMS] = {};
  for (int s = 0; s < splits; ++s) {
    const float w = weight[s];
    denominator += w;
    const float4 v = __ldg(reinterpret_cast<const float4 *>(part_out + (((size_t)s * tokens + t) * n_q_heads + h) *
                                                                           HEAD_DIM +
                                                            threadIdx.x * MERGE_DIMS));
    acc[0] = fmaf(v.x, w, acc[0]);
    acc[1] = fmaf(v.y, w, acc[1]);
    acc[2] = fmaf(v.z, w, acc[2]);
    acc[3] = fmaf(v.w, w, acc[3]);
  }
  T *o = out + ((size_t)t * n_q_heads + h) * HEAD_DIM + threadIdx.x * MERGE_DIMS;
#pragma unroll
  for (int i = 0; i < MERGE_DIMS; ++i) {
    o[i] = from_float<T>(denominator > 0.0f ? acc[i] / denominator : 0.0f);
  }
}

template <typename T, int WARPS> void launch_partial(const SplitkArgs &a, dim3 grid, cudaStream_t s) {
  if (a.flashinfer_layout) {
    qsa_splitk_partial_kernel<T, WARPS, true><<<grid, WARPS * WARP, 0, s>>>(a);
  } else {
    qsa_splitk_partial_kernel<T, WARPS, false><<<grid, WARPS * WARP, 0, s>>>(a);
  }
}

template <typename T> void launch(const SplitkArgs &a, cudaStream_t s) {
  const dim3 grid(a.tokens.n_tokens, a.n_kv_heads, a.splits);
  if (a.warps == 2) {
    launch_partial<T, 2>(a, grid, s);
  } else {
    launch_partial<T, 4>(a, grid, s);
  }
  if (a.splits > 1) {
    const dim3 merge_grid(a.tokens.n_tokens, a.n_q_heads);
    qsa_splitk_merge_kernel<T><<<merge_grid, MERGE_THREADS, 0, s>>>(a.part_out, a.part_lse, a.tokens.n_tokens,
                                                                     a.n_q_heads, a.splits, static_cast<T *>(a.out));
  }
}

} // namespace

extern "C" int32_t mistralrs_v100_qsa_splitk_heads() { return HEADS; }

// q, out [tokens, q_heads, 256]; selected [tokens, topk], the first n_selected[t] valid; splits and warps come from
// the caller's launch profile.
extern "C" int32_t mistralrs_v100_qsa_splitk_attention(SplitkArgs a, int64_t stream) {
  if (a.n_kv_heads < 1 || a.n_q_heads != a.n_kv_heads * HEADS || a.ratio != KEYS || a.paged.block_size < KEYS ||
      a.paged.block_size % KEYS != 0 || a.splits < 1 || a.splits > MAX_SPLITS || (a.warps != 2 && a.warps != 4) ||
      (a.splits > 1 && (a.part_out == nullptr || a.part_lse == nullptr))) {
    return cudaErrorInvalidValue;
  }
  if (a.tokens.n_tokens == 0) {
    return cudaSuccess;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  if (a.dtype == 0) {
    launch<__half>(a, s);
  } else {
    launch<__nv_bfloat16>(a, s);
  }
  return cudaGetLastError();
}
