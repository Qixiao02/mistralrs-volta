// Portions adapted from 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM), Apache License 2.0; modified.
// See THIRD_PARTY_NOTICES.md.
// SM70 Hyper-Connections mixer (M = 1..64 in one pass, < 14 KB smem) and fused NVLink P2P AllReduce + Combine + Norm.

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int SMALL_MAX_TOKENS = 8;
constexpr int MAX_TOKENS = 64;
constexpr int MAX_STREAMS = 4;
constexpr int HALVES_PER_VEC = 8;
constexpr int DOWN_THREADS = 256;
constexpr int DOWN_VECS = 5;
constexpr int DOWN_PRELOAD_TOKENS = 3;
constexpr int DOWN_PRELOAD_MIN_BLOCKS = 2;
constexpr int UP_GROUPS = 4;
constexpr int UP_THREADS = MAX_STREAMS * UP_GROUPS * WARP;
constexpr int UP_ROWS = 2;
constexpr int UP_J = UP_GROUPS * UP_ROWS;
constexpr int UP_VECS = 3;
constexpr int MAX_RANK = WARP * UP_VECS / UP_ROWS * HALVES_PER_VEC;
constexpr int UP_ACC_TOKENS = 4;
constexpr int MAX_GATHER_RANKS = 8;
constexpr int POLL_BATCH = 4;
constexpr int UP_MIN_BLOCKS_PER_SM = 2;
constexpr int PACKET_TAG_SHIFT = 16;
constexpr unsigned int PACKET_FIELD_MASK = 0xffffu;
constexpr unsigned int PACKET_TAG_MOD_MASK = 0x7fffu;
constexpr int GLOBAL_DOWN_GENERATION = 0;
constexpr int GLOBAL_DOWN_DONE = 1;
constexpr int GLOBALS_USED = 2;
constexpr int DOWN_SPLIT_MIN_TOKENS = 2;
constexpr int SPLIT_ROWS = 9;
constexpr int SPLIT_THREADS = SPLIT_ROWS * WARP;
constexpr int SPLIT_SLICES = DOWN_THREADS / WARP;
constexpr int GLOBAL_SPLIT_ARRIVALS = GLOBALS_USED;
constexpr int GLOBAL_GATHER_CLAIMED = 61;
constexpr int GLOBAL_GATHER_ARRIVED = 62;
constexpr int GLOBAL_GATHER_READY = 63;
constexpr int AR_SMALL_WORLD = 4;
constexpr int AR_MIN_BLOCKS_SMALL_WORLD = 2;

// Tensor-core batch down projection constants for M = 9..64 (< 11 KB smem).
constexpr int TC_DOWN_WARPS = 4;
constexpr int TC_DOWN_THREADS = TC_DOWN_WARPS * WARP;
constexpr int TC_DOWN_MIN_BLOCKS = 4;
constexpr int TC_DOWN_ROWS = 8;
constexpr int TC_DOWN_SEGMENT = 64;
constexpr int TC_DOWN_HALF_SEG = 32;
constexpr int TC_DOWN_VECS_SEG = TC_DOWN_SEGMENT / HALVES_PER_VEC;
constexpr int TC_DOWN_VECS_HALF = TC_DOWN_HALF_SEG / HALVES_PER_VEC;
constexpr int TC_DOWN_PITCH = TC_DOWN_SEGMENT + HALVES_PER_VEC;
constexpr int TC_DOWN_STAGE_HALVES = (TC_DOWN_ROWS + MAX_TOKENS) * TC_DOWN_PITCH;
constexpr int TC_DOWN_LOADS_X = MAX_TOKENS * TC_DOWN_VECS_SEG / TC_DOWN_THREADS;
constexpr int TC_DOWN_SPLIT_SLICES = 7;
constexpr int TC_HALF_TOKENS = 32;

// Tensor-core batch down projection constants for M <= 40 (256 threads, K split across 8 warps).
constexpr int BATCH40_COLS = 40;
constexpr int TC_DOWN40_WARPS = 8;
constexpr int TC_DOWN40_THREADS = TC_DOWN40_WARPS * WARP;
constexpr int TC_DOWN40_MIN_BLOCKS = 2;
constexpr int TC_DOWN40_SEGMENT = 256;
constexpr int TC_DOWN40_HALF_SEG = 32;
constexpr int TC_DOWN40_VECS_SEG = TC_DOWN40_SEGMENT / HALVES_PER_VEC;
constexpr int TC_DOWN40_VECS_HALF = TC_DOWN40_HALF_SEG / HALVES_PER_VEC;
constexpr int TC_DOWN40_PITCH = TC_DOWN40_SEGMENT + HALVES_PER_VEC;
constexpr int TC_DOWN40_X_LOADS = (BATCH40_COLS * TC_DOWN40_VECS_SEG) / TC_DOWN40_THREADS;
constexpr int TC_DOWN40_W_LOADS = (TC_DOWN_ROWS * TC_DOWN40_VECS_SEG) / TC_DOWN40_THREADS;
constexpr int TC_DOWN40_TAIL_VECS = 1;
constexpr int TC_DOWN40_STAGE_HALVES = (TC_DOWN_ROWS + BATCH40_COLS) * TC_DOWN40_PITCH;

// Tensor-core batch up projection and stream mix constants for M = 9..64.
constexpr int TC_UP_WARPS = 8;
constexpr int TC_UP_THREADS = TC_UP_WARPS * WARP;
constexpr int TC_UP_MIN_BLOCKS = 2;
constexpr int TC_UP_ROWS = MAX_STREAMS * UP_J;
constexpr int TC_UP_K = 64;
constexpr int TC_UP_HALF_K = 32;
constexpr int TC_UP_VECS_K = TC_UP_K / HALVES_PER_VEC;
constexpr int TC_UP_VECS_HALF = TC_UP_HALF_K / HALVES_PER_VEC;
constexpr int TC_UP_PITCH = TC_UP_K + HALVES_PER_VEC;
constexpr int TC_UP_LOADS_LO = MAX_TOKENS * TC_UP_VECS_K / TC_UP_THREADS;
constexpr int TC_UP_EPILOGUE_ITERS = MAX_TOKENS * UP_J / TC_UP_THREADS;
constexpr int GATHER_LO_CTAS = 16;
constexpr int U32_PER_VEC = sizeof(uint4) / sizeof(unsigned int);

constexpr int COMBINE_MAX_THREADS = 1024;
constexpr int HALVES_PER_U2 = 4;
constexpr int PF_UP_WARPS = 8;
constexpr int PF_UP_THREADS = PF_UP_WARPS * WARP;
constexpr int PF_UP_MIN_BLOCKS = 2;
constexpr int PF_UP_T = 32;
constexpr int PF_UP_HALF_T = 16;
constexpr int PF_UP_ROW_BLOCKS = PF_UP_T / UP_J;
constexpr int PF_UP_PASS_ROW_BLOCKS = PF_UP_HALF_T / UP_J;
constexpr int PF_UP_J = 64;
constexpr int PF_UP_K = 32;
constexpr int PF_UP_VECS_K = PF_UP_K / HALVES_PER_VEC;
constexpr int PF_UP_U2_PER_K = PF_UP_K / HALVES_PER_U2;
constexpr int PF_UP_U2_PER_J = PF_UP_J / HALVES_PER_U2;
constexpr int PF_UP_W_LOADS = (MAX_STREAMS * PF_UP_J * PF_UP_U2_PER_K) / PF_UP_THREADS;
constexpr int PF_UP_PITCH = PF_UP_K + HALVES_PER_VEC;
constexpr int PF_UP_W_ROWS = MAX_STREAMS * PF_UP_J;
constexpr int PF_UP_SIG_LD = PF_UP_J + 4;
constexpr int PF_UP_STAGE_BYTES = (PF_UP_W_ROWS + PF_UP_T) * PF_UP_PITCH * static_cast<int>(sizeof(__half));
constexpr int PF_UP_SIG_BYTES = MAX_STREAMS * PF_UP_HALF_T * PF_UP_SIG_LD * static_cast<int>(sizeof(float));
constexpr int PF_UP_SMEM_BYTES = PF_UP_STAGE_BYTES >= PF_UP_SIG_BYTES ? PF_UP_STAGE_BYTES : PF_UP_SIG_BYTES;

// Push-allreduce slot layout constants matching v100_push_allreduce.cu.
constexpr int AR_PUSH_THREADS = 128;
constexpr int AR_MAX_CTAS = 2048;
constexpr int AR_MAX_PACKS = AR_MAX_CTAS * AR_PUSH_THREADS;
constexpr size_t AR_HEADER_BYTES = AR_MAX_CTAS * sizeof(unsigned int);
constexpr unsigned short AR_SENTINEL_HALF = 0x7f7f;
constexpr unsigned int AR_SENTINEL_WORD = 0x7f7f7f7fu;
constexpr unsigned short AR_CANONICAL_NAN = 0x7e00;
constexpr int AR_MAX_HIDDEN = 4096;
constexpr int AR_STRIPES_PER_TOKEN = (AR_MAX_HIDDEN / HALVES_PER_VEC) / AR_PUSH_THREADS;
constexpr int AR_BASE_STRIPE = AR_MAX_CTAS - MAX_TOKENS * AR_STRIPES_PER_TOKEN;
constexpr int PLE_AR_MAX_STRIPES = 768;
constexpr int PLE_AR_BASE_STRIPE = AR_BASE_STRIPE - PLE_AR_MAX_STRIPES;
constexpr int PLE_AR_MAX_PACKS = PLE_AR_MAX_STRIPES * AR_PUSH_THREADS;

static_assert(2 * MAX_TOKENS * TC_DOWN_ROWS * sizeof(float) <= TC_DOWN_STAGE_HALVES * sizeof(__half),
              "TC down partial sums fit inside stage shared memory");
static_assert(TC_DOWN40_WARPS * BATCH40_COLS * TC_DOWN_ROWS * sizeof(float) <=
                  TC_DOWN40_STAGE_HALVES * sizeof(__half),
              "TC down40 partial sums fit inside stage shared memory");
static_assert(MAX_TOKENS * TC_DOWN_ROWS <= TC_DOWN_STAGE_HALVES,
              "TC down push staging fits inside stage shared memory");
static_assert(BATCH40_COLS * TC_DOWN_ROWS <= TC_DOWN40_STAGE_HALVES,
              "TC down40 push staging fits inside stage shared memory");
static_assert(TC_DOWN_ROWS * TC_DOWN40_VECS_SEG == TC_DOWN40_W_LOADS * TC_DOWN40_THREADS,
              "TC down40 stages integer uint4 weight vectors per thread");
static_assert(BATCH40_COLS * TC_DOWN40_VECS_SEG == TC_DOWN40_X_LOADS * TC_DOWN40_THREADS,
              "TC down40 stages integer uint4 x vectors per thread");
static_assert(TC_DOWN40_PITCH % HALVES_PER_VEC == 0,
              "TC down40 pitch preserves 16-byte row alignment");
static_assert(TC_UP_ROWS * TC_UP_VECS_K == TC_UP_THREADS,
              "TC up stages one uint4 weight vector per thread");
static_assert(MAX_TOKENS * TC_UP_VECS_K == TC_UP_LOADS_LO * TC_UP_THREADS,
              "TC up stages integer uint4 lo vectors per thread");
static_assert(UP_J == HALVES_PER_VEC,
              "TC up CTA tile width matches one uint4");
static_assert(PLE_AR_BASE_STRIPE >= 0,
              "PLE P2P stripes fit below HC combine stripes");

__device__ __forceinline__ float sigmoidf(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = WARP / 2; o > 0; o >>= 1) {
    v += __shfl_xor_sync(FULL_MASK, v, o);
  }
  return v;
}

__device__ __forceinline__ float dot8(const uint4 &a, const uint4 &b) {
  const __half2 *ha = reinterpret_cast<const __half2 *>(&a);
  const __half2 *hb = reinterpret_cast<const __half2 *>(&b);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < HALVES_PER_VEC / 2; ++i) {
    const float2 fa = __half22float2(ha[i]);
    const float2 fb = __half22float2(hb[i]);
    acc = fmaf(fa.x, fb.x, acc);
    acc = fmaf(fa.y, fb.y, acc);
  }
  return acc;
}

__device__ __forceinline__ void mma_m8n8k4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  __trap();
#endif
}

__device__ __forceinline__ int tc_slot_of(int lane) { return (lane & 3) + 4 * (lane >> 4); }
__device__ __forceinline__ int tc_acc_row(int lane, int i) { return (lane & 1) + (i & 2) + 4 * (lane >> 4); }
__device__ __forceinline__ int tc_acc_col(int lane, int i) { return ((lane >> 1) & 1) * 2 + (i & 1) + ((i >> 2) & 1) * 4; }

// Bank-staggered low-rank vector slot in shared memory.
__device__ __forceinline__ int lo_slot(int rank, int t, int e) {
  return t * rank + (((e >> 2) & 1) * (rank >> 3) + (e >> 3)) * 4 + (e & 3);
}

__device__ __forceinline__ float dot8_split(const uint4 &a, const float *lo_row, int chunk, int rank) {
  const __half2 *ha = reinterpret_cast<const __half2 *>(&a);
  const float4 b0 = *reinterpret_cast<const float4 *>(lo_row + chunk * 4);
  const float4 b1 = *reinterpret_cast<const float4 *>(lo_row + ((rank >> 3) + chunk) * 4);
  const float2 a0 = __half22float2(ha[0]);
  const float2 a1 = __half22float2(ha[1]);
  const float2 a2 = __half22float2(ha[2]);
  const float2 a3 = __half22float2(ha[3]);
  return a0.x * b0.x + a0.y * b0.y + a1.x * b0.z + a1.y * b0.w + a2.x * b1.x +
         a2.y * b1.y + a3.x * b1.z + a3.y * b1.w;
}

struct GatherPeers {
  unsigned long long packets[MAX_GATHER_RANKS];
  unsigned long long wide[MAX_GATHER_RANKS];
  unsigned long long counters;
  unsigned long long globals;
  int rank;
  int world;
  int slot_elems;
  int wide_elems;
  int max_ctas;
  int max_globals;
};

struct PeerBases {
  char *base[MAX_GATHER_RANKS];
};

__device__ __forceinline__ unsigned int *packet(const GatherPeers &p, int owner, int slot, int src,
                                                int e) {
  return reinterpret_cast<unsigned int *>(p.packets[owner]) +
         ((size_t)slot * p.world + src) * p.slot_elems + e;
}

__device__ __forceinline__ uint2 *wide_packet(const GatherPeers &p, int owner, int slot, int src,
                                              int e) {
  return reinterpret_cast<uint2 *>(p.wide[owner]) +
         ((size_t)slot * p.world + src) * p.wide_elems + e;
}

__host__ __device__ constexpr int wide_tc_base_u2(int wide_elems) {
  return (wide_elems / 2) & ~1;
}

__host__ __device__ constexpr int wide_tc_packs(int wide_elems) {
  return (wide_elems - wide_tc_base_u2(wide_elems)) / 2;
}

__device__ __forceinline__ uint4 *wide_tc_packet_v4(const GatherPeers &p, int owner, int slot, int src,
                                                    int pack_idx) {
  return reinterpret_cast<uint4 *>(wide_packet(p, owner, slot, src, wide_tc_base_u2(p.wide_elems))) +
         pack_idx;
}

__device__ __forceinline__ unsigned int ar_escape_half_pair(unsigned int w) {
  if ((w & 0xffffu) == AR_SENTINEL_HALF) {
    w = (w & 0xffff0000u) | AR_CANONICAL_NAN;
  }
  if ((w >> 16) == AR_SENTINEL_HALF) {
    w = (w & 0xffffu) | (static_cast<unsigned int>(AR_CANONICAL_NAN) << 16);
  }
  return w;
}

__device__ __forceinline__ bool ar_pending_half_pair(unsigned int w) {
  return (w & 0xffffu) == AR_SENTINEL_HALF || (w >> 16) == AR_SENTINEL_HALF;
}

__device__ __forceinline__ bool ar_has_sentinel_half(const uint4 &v) {
  return ar_pending_half_pair(v.x) || ar_pending_half_pair(v.y) || ar_pending_half_pair(v.z) ||
         ar_pending_half_pair(v.w);
}

__device__ __forceinline__ void ar_store_volatile(uint4 *p, const uint4 &v) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 ar_load_volatile(const uint4 *p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

// XOR-0x7f7f guarantees non-zero half lanes so 0x0000 acts as empty slot sentinel across mixed M regimes.
__device__ __forceinline__ uint4 hc_pack_nonzero(uint4 v) {
  v.x = ar_escape_half_pair(v.x) ^ AR_SENTINEL_WORD;
  v.y = ar_escape_half_pair(v.y) ^ AR_SENTINEL_WORD;
  v.z = ar_escape_half_pair(v.z) ^ AR_SENTINEL_WORD;
  v.w = ar_escape_half_pair(v.w) ^ AR_SENTINEL_WORD;
  return v;
}

__device__ __forceinline__ bool hc_zero_half_pair(unsigned int w) {
  return (w & 0xffffu) == 0u || (w >> 16) == 0u;
}

__device__ __forceinline__ bool hc_has_zero_half(const uint4 &v) {
  return hc_zero_half_pair(v.x) || hc_zero_half_pair(v.y) || hc_zero_half_pair(v.z) ||
         hc_zero_half_pair(v.w);
}

__device__ __forceinline__ uint4 *sh_packet_v4(const GatherPeers &p, int owner, int slot, int src,
                                               int pack_idx) {
  return reinterpret_cast<uint4 *>(p.packets[owner]) +
         ((size_t)slot * p.world + src) * (p.slot_elems / U32_PER_VEC) + pack_idx;
}

__device__ __forceinline__ unsigned int *globals(const GatherPeers &p) {
  return reinterpret_cast<unsigned int *>(p.globals);
}

__device__ __forceinline__ uint2 load_wide(const GatherPeers &p, int src, int e,
                                           unsigned int generation) {
  const uint2 *q = wide_packet(p, p.rank, generation & 1, src, e);
  uint2 got;
  asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];"
               : "=r"(got.x), "=r"(got.y)
               : "l"(q)
               : "memory");
  return got;
}

__device__ __forceinline__ float await_wide(const GatherPeers &p, int src, int e,
                                            unsigned int generation) {
  uint2 got;
  do {
    got = load_wide(p, src, e, generation);
  } while (got.x != generation);
  return __uint_as_float(got.y);
}

constexpr int down_min_blocks(int tokens) {
  return tokens > 1 && tokens <= DOWN_PRELOAD_TOKENS ? DOWN_PRELOAD_MIN_BLOCKS : 0;
}

__host__ __device__ constexpr int rows_per_rank(int n_rows, int world) {
  return (n_rows + world - 1) / world;
}

__device__ __forceinline__ int rows_here(int n_rows, const GatherPeers &p) {
  const int per_rank = rows_per_rank(n_rows, p.world);
  return max(0, min(per_rank, n_rows - p.rank * per_rank));
}

template <int TOKENS, bool PUSH>
__global__ void __launch_bounds__(DOWN_THREADS, down_min_blocks(TOKENS))
    hc_down_inject_kernel(const __half *__restrict__ xn,
                          const __half *__restrict__ w_down,
                          const __half *__restrict__ w_inject,
                          float *__restrict__ lo, __half *__restrict__ inject,
                          int k, int rank, int hc, int n_rows, GatherPeers peers) {
  __shared__ float partial[DOWN_THREADS / WARP][TOKENS];
  const int rows_local = PUSH ? rows_per_rank(n_rows, peers.world) : n_rows;
  const int row = (PUSH ? peers.rank * rows_local : 0) + blockIdx.x;
  if (row >= n_rows) {
    return;
  }
  unsigned int generation = 0;
  if constexpr (PUSH) {
    generation = globals(peers)[GLOBAL_DOWN_GENERATION] + 1;
  }
  const __half *base = row < rank ? w_down + (size_t)row * k
                                  : w_inject + (size_t)(row - rank) * k;
  const uint4 *w = reinterpret_cast<const uint4 *>(base);
  const uint4 *x = reinterpret_cast<const uint4 *>(xn);
  const int k_vecs = k / HALVES_PER_VEC;

  constexpr int PRELOAD = TOKENS <= DOWN_PRELOAD_TOKENS ? TOKENS : 1;
  float acc[TOKENS] = {};
  for (int start = 0; start < k_vecs; start += DOWN_THREADS * DOWN_VECS) {
    uint4 wv[DOWN_VECS], xv[PRELOAD][DOWN_VECS];
#pragma unroll
    for (int v = 0; v < DOWN_VECS; ++v) {
      const int c = start + threadIdx.x + v * DOWN_THREADS;
      if (c < k_vecs) {
        wv[v] = __ldg(w + c);
#pragma unroll
        for (int t = 0; t < PRELOAD; ++t) {
          xv[t][v] = __ldg(x + (size_t)t * k_vecs + c);
        }
      }
    }
#pragma unroll
    for (int v = 0; v < DOWN_VECS; ++v) {
      const int c = start + threadIdx.x + v * DOWN_THREADS;
      if (c < k_vecs) {
#pragma unroll
        for (int t = 0; t < PRELOAD; ++t) {
          acc[t] += dot8(wv[v], xv[t][v]);
        }
#pragma unroll
        for (int t = PRELOAD; t < TOKENS; ++t) {
          acc[t] += dot8(wv[v], __ldg(x + (size_t)t * k_vecs + c));
        }
      }
    }
  }

  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
#pragma unroll
  for (int t = 0; t < TOKENS; ++t) {
    const float v = warp_sum(acc[t]);
    if (lane == 0) {
      partial[warp][t] = v;
    }
  }
  __syncthreads();
  const int t = threadIdx.x;
  if (t >= TOKENS) {
    return;
  }
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < DOWN_THREADS / WARP; ++i) {
    sum += partial[i][t];
  }
  float value = sum;
  if (row < rank) {
    const float scaled = sum / (float)hc;
    value = scaled * sigmoidf(scaled);
    lo[(size_t)t * rank + row] = value;
  } else {
    inject[(size_t)t * hc + row - rank] = __float2half_rn(sum);
  }
  if constexpr (PUSH) {
    const int e = blockIdx.x * TOKENS + t;
    const unsigned int bits = __float_as_uint(value);
    for (int dst = 0; dst < peers.world; ++dst) {
      if (dst != peers.rank) {
        asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};" ::"l"(
                         wide_packet(peers, dst, generation & 1, peers.rank, e)),
                     "r"(generation), "r"(bits)
                     : "memory");
      }
    }
  }
}

template <int TOKENS>
__global__ void __launch_bounds__(SPLIT_THREADS)
    hc_down_split_kernel(const __half *__restrict__ xn, const __half *__restrict__ w_down,
                         const __half *__restrict__ w_inject, float *__restrict__ lo,
                         __half *__restrict__ inject, int k, int rank, int hc, int n_rows,
                         GatherPeers peers) {
  __shared__ uint4 x_sh[TOKENS][DOWN_VECS][WARP];
  __shared__ unsigned int arrived;
  const int rows_local = rows_per_rank(n_rows, peers.world);
  const int rows_mine = rows_here(n_rows, peers);
  const int group = blockIdx.x / SPLIT_SLICES;
  const int slice = blockIdx.x % SPLIT_SLICES;
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int local_row = group * SPLIT_ROWS + warp;
  const bool has_row = local_row < rows_mine;
  const unsigned int generation = globals(peers)[GLOBAL_DOWN_GENERATION] + 1;
  const int k_vecs = k / HALVES_PER_VEC;
  const int tid = slice * WARP + lane;
  const int load_row = peers.rank * rows_local + min(local_row, rows_mine - 1);
  const uint4 *w = reinterpret_cast<const uint4 *>(
      load_row < rank ? w_down + (size_t)load_row * k : w_inject + (size_t)(load_row - rank) * k);
  uint4 wv[DOWN_VECS];
#pragma unroll
  for (int v = 0; v < DOWN_VECS; ++v) {
    const int c = tid + v * DOWN_THREADS;
    if (c < k_vecs) {
      wv[v] = __ldg(w + c);
    }
  }
  const uint4 *x = reinterpret_cast<const uint4 *>(xn);
  constexpr int X_VECS = TOKENS * DOWN_VECS * WARP;
  constexpr int X_STEPS = (X_VECS + SPLIT_THREADS - 1) / SPLIT_THREADS;
  uint4 xs[X_STEPS];
#pragma unroll
  for (int j = 0; j < X_STEPS; ++j) {
    const int i = threadIdx.x + j * SPLIT_THREADS;
    const int t = i / (DOWN_VECS * WARP);
    const int c = slice * WARP + i % WARP + (i / WARP) % DOWN_VECS * DOWN_THREADS;
    if (i < X_VECS && c < k_vecs) {
      xs[j] = __ldg(x + (size_t)t * k_vecs + c);
    }
  }
#pragma unroll
  for (int j = 0; j < X_STEPS; ++j) {
    const int i = threadIdx.x + j * SPLIT_THREADS;
    const int c = slice * WARP + i % WARP + (i / WARP) % DOWN_VECS * DOWN_THREADS;
    if (i < X_VECS && c < k_vecs) {
      x_sh[i / (DOWN_VECS * WARP)][(i / WARP) % DOWN_VECS][i % WARP] = xs[j];
    }
  }
  __syncthreads();
  float acc[TOKENS] = {};
#pragma unroll
  for (int v = 0; v < DOWN_VECS; ++v) {
    if (tid + v * DOWN_THREADS < k_vecs) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        acc[t] += dot8(wv[v], x_sh[t][v][lane]);
      }
    }
  }
  float *sums = reinterpret_cast<float *>(wide_packet(peers, peers.rank, 0, peers.rank, 0));
#pragma unroll
  for (int t = 0; t < TOKENS; ++t) {
    const float s = warp_sum(acc[t]);
    if (lane == 0 && has_row) {
      sums[(local_row * SPLIT_SLICES + slice) * TOKENS + t] = s;
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    arrived = atomicAdd(globals(peers) + GLOBAL_SPLIT_ARRIVALS + group, 1u);
  }
  __syncthreads();
  if (arrived % SPLIT_SLICES != SPLIT_SLICES - 1) {
    return;
  }
  if (threadIdx.x == 0) {
    globals(peers)[GLOBAL_SPLIT_ARRIVALS + group] = 0u;
  }
  __threadfence();
  const int r = threadIdx.x / TOKENS;
  const int t = threadIdx.x % TOKENS;
  const int lr = group * SPLIT_ROWS + r;
  if (r >= SPLIT_ROWS || lr >= rows_mine) {
    return;
  }
  float sum = 0.0f;
#pragma unroll
  for (int s = 0; s < SPLIT_SLICES; ++s) {
    sum += __ldcg(sums + (lr * SPLIT_SLICES + s) * TOKENS + t);
  }
  const int row = peers.rank * rows_local + lr;
  float value = sum;
  if (row < rank) {
    const float scaled = sum / (float)hc;
    value = scaled * sigmoidf(scaled);
    lo[(size_t)t * rank + row] = value;
  } else {
    inject[(size_t)t * hc + row - rank] = __float2half_rn(sum);
  }
  const int e = lr * TOKENS + t;
  const unsigned int bits = __float_as_uint(value);
  for (int dst = 0; dst < peers.world; ++dst) {
    if (dst != peers.rank) {
      asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};" ::"l"(
                       wide_packet(peers, dst, generation & 1, peers.rank, e)),
                   "r"(generation), "r"(bits)
                   : "memory");
    }
  }
}

template <int TOKENS, bool PUSH>
__global__ void __launch_bounds__(UP_THREADS, UP_MIN_BLOCKS_PER_SM)
    hc_up_mix_kernel(const __half *__restrict__ xn, const float *__restrict__ lo,
                     __half *__restrict__ inject, const __half *__restrict__ w_up,
                     __half *__restrict__ out, int hidden, int rank, int hc, int n_rows,
                     int cta_stride, GatherPeers peers) {
  extern __shared__ __align__(16) float lo_sh[];
  __shared__ float gate[MAX_STREAMS][UP_J][TOKENS];
  const int warp = threadIdx.x / WARP;
  const int s = warp / UP_GROUPS;
  const int g = warp % UP_GROUPS;
  const int lane = threadIdx.x % WARP;
  const int local = PUSH ? hidden / peers.world : hidden;
  const int j0 = (PUSH ? peers.rank * local : 0) + blockIdx.x * UP_J;
  const int jw = j0 + g * UP_ROWS;
  unsigned int generation = 0;
  unsigned int down_generation = 0;
  if constexpr (PUSH) {
    generation = reinterpret_cast<const unsigned int *>(peers.counters)[blockIdx.x] + 1;
    down_generation = globals(peers)[GLOBAL_DOWN_GENERATION] + 1;
  }
  const int rows = min(UP_J, hidden - j0);
  const int warp_rows = max(0, min(UP_ROWS, hidden - jw));
  const int rank_vecs = rank / HALVES_PER_VEC;
  const int n_vecs = s < hc ? warp_rows * rank_vecs : 0;
  const uint4 *w = reinterpret_cast<const uint4 *>(
      w_up + ((size_t)s * hidden + jw) * rank);

  uint4 wv[UP_VECS];
#pragma unroll
  for (int v = 0; v < UP_VECS; ++v) {
    const int i = lane + v * WARP;
    if (i < n_vecs) {
      wv[v] = __ldg(w + i);
    }
  }
  if constexpr (PUSH) {
    const int rows_local = rows_per_rank(n_rows, peers.world);
    const int lo_count = TOKENS * rank;
    const unsigned int rows_local_magic = 0xffffffffu / (unsigned int)rows_local + 1u;
    for (int base = threadIdx.x; base < lo_count; base += POLL_BATCH * UP_THREADS) {
      uint2 got[POLL_BATCH];
      int owner[POLL_BATCH];
      int packet_of[POLL_BATCH];
#pragma unroll
      for (int b = 0; b < POLL_BATCH; ++b) {
        const int i = base + b * UP_THREADS;
        owner[b] = peers.rank;
        if (i < lo_count) {
          const int row = i / TOKENS;
          const int t = i % TOKENS;
          owner[b] = (int)__umulhi((unsigned int)row, rows_local_magic);
          if (owner[b] == peers.rank) {
            lo_sh[lo_slot(rank, t, row)] = lo[(size_t)t * rank + row];
          } else {
            packet_of[b] = (row - owner[b] * rows_local) * TOKENS + t;
            got[b] = load_wide(peers, owner[b], packet_of[b], down_generation);
          }
        }
      }
      for (;;) {
        bool pending = false;
#pragma unroll
        for (int b = 0; b < POLL_BATCH; ++b) {
          pending |= owner[b] != peers.rank && got[b].x != down_generation;
        }
        if (!pending) {
          break;
        }
#pragma unroll
        for (int b = 0; b < POLL_BATCH; ++b) {
          if (owner[b] != peers.rank && got[b].x != down_generation) {
            got[b] = load_wide(peers, owner[b], packet_of[b], down_generation);
          }
        }
      }
#pragma unroll
      for (int b = 0; b < POLL_BATCH; ++b) {
        const int i = base + b * UP_THREADS;
        if (i < lo_count && owner[b] != peers.rank) {
          lo_sh[lo_slot(rank, i % TOKENS, i / TOKENS)] = __uint_as_float(got[b].y);
        }
      }
    }
    if (blockIdx.x == 0) {
      for (int i = threadIdx.x; i < TOKENS * (n_rows - rank); i += UP_THREADS) {
        const int t = i / (n_rows - rank);
        const int row = rank + i % (n_rows - rank);
        const int owner = row / rows_local;
        if (owner != peers.rank) {
          inject[(size_t)t * hc + row - rank] = __float2half_rn(
              await_wide(peers, owner, (row % rows_local) * TOKENS + t, down_generation));
        }
      }
    }
  } else {
    for (int i = threadIdx.x; i < TOKENS * rank; i += UP_THREADS) {
      lo_sh[lo_slot(rank, i / rank, i % rank)] = lo[i];
    }
  }
  __syncthreads();
  unsigned int blocks_before = 0;
  if constexpr (PUSH) {
    if (threadIdx.x == 0) {
      blocks_before = atomicAdd(globals(peers) + GLOBAL_DOWN_DONE, 1u);
    }
  }

#pragma unroll
  for (int t0 = 0; t0 < TOKENS; t0 += UP_ACC_TOKENS) {
    float acc[UP_ROWS][UP_ACC_TOKENS] = {};
#pragma unroll
    for (int v = 0; v < UP_VECS; ++v) {
      const int i = lane + v * WARP;
      if (i < n_vecs) {
        const int r = i / rank_vecs;
        const int c = i - r * rank_vecs;
#pragma unroll
        for (int tc = 0; tc < UP_ACC_TOKENS; ++tc) {
          if (t0 + tc < TOKENS) {
            const float d = dot8_split(wv[v], lo_sh + (t0 + tc) * rank, c, rank);
#pragma unroll
            for (int q = 0; q < UP_ROWS; ++q) {
              acc[q][tc] += q == r ? d : 0.0f;
            }
          }
        }
      }
    }
#pragma unroll
    for (int q = 0; q < UP_ROWS; ++q) {
#pragma unroll
      for (int tc = 0; tc < UP_ACC_TOKENS; ++tc) {
        if (t0 + tc < TOKENS) {
          const float gsum = warp_sum(acc[q][tc]);
          if (lane == 0) {
            gate[s][g * UP_ROWS + q][t0 + tc] = gsum;
          }
        }
      }
    }
  }
  __syncthreads();
  if constexpr (PUSH) {
    if (threadIdx.x == 0 && blocks_before == gridDim.x - 1) {
      unsigned int *gl = globals(peers);
      gl[GLOBAL_DOWN_DONE] = 0;
      gl[GLOBAL_DOWN_GENERATION] = down_generation;
    }
  }
  const int q = threadIdx.x % UP_J;
  const int t = threadIdx.x / UP_J;
  if (q >= rows || t >= TOKENS) {
    return;
  }
  const int j = j0 + q;
  float mixed = 0.0f;
  for (int c = 0; c < hc; ++c) {
    mixed = fmaf(__half2float(xn[((size_t)t * hc + c) * hidden + j]),
                 sigmoidf(gate[c][q][t]), mixed);
  }
  const __half value = __float2half_rn(mixed / (float)hc);
  out[(size_t)t * hidden + j] = value;
  if constexpr (PUSH) {
    const int jl = j - peers.rank * local;
    const int e = blockIdx.x * cta_stride + threadIdx.x;
    const int slot = generation & 1;
    const unsigned int tag = (generation & PACKET_TAG_MOD_MASK) + 1u;
    const unsigned int sent = (tag << PACKET_TAG_SHIFT) | __half_as_ushort(value);
    static_assert(UP_J % 2 == 0, "packets go out in pairs");
    const int live_threads = UP_J * TOKENS - (threadIdx.x & ~(WARP - 1));
    const unsigned int live = live_threads >= WARP ? 0xffffffffu : (1u << live_threads) - 1u;
    const unsigned int next = __shfl_down_sync(live, sent, 1);
    if ((q & 1) == 0) {
      for (int dst = 0; dst < peers.world; ++dst) {
        if (dst != peers.rank) {
          asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};" ::"l"(
                           packet(peers, dst, slot, peers.rank, e)),
                       "r"(sent), "r"(next)
                       : "memory");
        }
      }
    }
    for (int src = 0; src < peers.world; ++src) {
      if (src == peers.rank) {
        continue;
      }
      unsigned int *p = packet(peers, peers.rank, slot, src, e);
      unsigned int got;
      do {
        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(got) : "l"(p) : "memory");
      } while ((got >> PACKET_TAG_SHIFT) != tag);
      asm volatile("st.volatile.global.u32 [%0], 0;" ::"l"(p) : "memory");
      out[(size_t)t * hidden + src * local + jl] =
          __ushort_as_half((unsigned short)(got & PACKET_FIELD_MASK));
    }
    if (threadIdx.x == 0) {
      reinterpret_cast<unsigned int *>(peers.counters)[blockIdx.x] = generation;
    }
  }
}

// Tensor-core batch down + inject projection for M = 9..64 (or world=2 M=8), < 11 KB smem.
template <bool PUSH>
__global__ void __launch_bounds__(TC_DOWN_THREADS, TC_DOWN_MIN_BLOCKS)
    hc_down_tc_kernel(const __half *__restrict__ xn, const __half *__restrict__ w_down,
                      const __half *__restrict__ w_inject, float *__restrict__ lo,
                      float *__restrict__ split_sums, __half *__restrict__ inject,
                      int sub_tokens, int t_off, int k, int rank, int hc, int n_rows,
                      GatherPeers peers) {
  __shared__ __align__(16) __half stage[TC_DOWN_STAGE_HALVES];
  __shared__ unsigned int arrived;
  __half *w_sh = stage;
  __half *x_sh = stage + TC_DOWN_ROWS * TC_DOWN_PITCH;

  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int k_half = warp & 1;
  const int t_blk = warp >> 1;
  const int quad_pair = (lane >> 2) & 3;
  const int slot = tc_slot_of(lane);

  const int rows_local = PUSH ? rows_per_rank(n_rows, peers.world) : n_rows;
  const int rows_mine = PUSH ? rows_here(n_rows, peers) : n_rows;
  const int group = PUSH ? (blockIdx.x / TC_DOWN_SPLIT_SLICES) : blockIdx.x;
  const int slice = PUSH ? (blockIdx.x % TC_DOWN_SPLIT_SLICES) : 0;
  const int lr0 = group * TC_DOWN_ROWS;
  if (rows_mine <= 0 || lr0 >= rows_mine) {
    return;
  }
  unsigned int generation = 0;
  if constexpr (PUSH) {
    generation = globals(peers)[GLOBAL_DOWN_GENERATION] + 1;
  }

  const int total_segs = (k + TC_DOWN_SEGMENT - 1) / TC_DOWN_SEGMENT;
  const int seg_per = PUSH ? ((total_segs + TC_DOWN_SPLIT_SLICES - 1) / TC_DOWN_SPLIT_SLICES) : total_segs;
  const int seg0 = slice * seg_per;
  const int seg1 = min(total_segs, seg0 + seg_per);

  const int w_r = tid / TC_DOWN_VECS_SEG;
  const int w_vec = tid % TC_DOWN_VECS_SEG;
  const int load_lr = min(lr0 + min(w_r, TC_DOWN_ROWS - 1), rows_mine - 1);
  const int global_w_row = (PUSH ? peers.rank * rows_local : 0) + load_lr;
  const __half *w_row_ptr = global_w_row < rank ? (w_down + (size_t)global_w_row * k)
                                                : (w_inject + (size_t)(global_w_row - rank) * k);
  const __half *xn_sub = xn + (size_t)t_off * k;

  float acc[8] = {};
  uint4 wv = make_uint4(0, 0, 0, 0);
  uint4 xv[TC_DOWN_LOADS_X];
  const auto load = [&](int seg) {
    const int col = seg * TC_DOWN_SEGMENT + w_vec * HALVES_PER_VEC;
    if (w_r < TC_DOWN_ROWS && col < k) {
      wv = __ldg(reinterpret_cast<const uint4 *>(w_row_ptr + col));
    } else {
      wv = make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int m = 0; m < TC_DOWN_LOADS_X; ++m) {
      const int xi = tid + m * TC_DOWN_THREADS;
      const int tok = min(xi / TC_DOWN_VECS_SEG, sub_tokens - 1);
      const int x_vec = xi % TC_DOWN_VECS_SEG;
      const int x_col = seg * TC_DOWN_SEGMENT + x_vec * HALVES_PER_VEC;
      xv[m] = x_col < k ? __ldg(reinterpret_cast<const uint4 *>(xn_sub + (size_t)tok * k + x_col))
                        : make_uint4(0, 0, 0, 0);
    }
  };
  const auto store = [&]() {
    if (w_r < TC_DOWN_ROWS) {
      *reinterpret_cast<uint4 *>(w_sh + w_r * TC_DOWN_PITCH + w_vec * HALVES_PER_VEC) = wv;
    }
#pragma unroll
    for (int m = 0; m < TC_DOWN_LOADS_X; ++m) {
      const int xi = tid + m * TC_DOWN_THREADS;
      const int tok = xi / TC_DOWN_VECS_SEG;
      const int x_vec = xi % TC_DOWN_VECS_SEG;
      *reinterpret_cast<uint4 *>(x_sh + tok * TC_DOWN_PITCH + x_vec * HALVES_PER_VEC) = xv[m];
    }
  };

  if (seg0 < seg1) {
    load(seg0);
    store();
  }
  __syncthreads();
  const __half *a_row = w_sh + slot * TC_DOWN_PITCH + k_half * TC_DOWN_HALF_SEG;
  const __half *b_row = x_sh + (t_blk * TC_HALF_TOKENS + quad_pair * TC_DOWN_ROWS + slot) * TC_DOWN_PITCH +
                        k_half * TC_DOWN_HALF_SEG;
  for (int seg = seg0; seg < seg1; ++seg) {
    if (seg + 1 < seg1) {
      load(seg + 1);
    }
#pragma unroll
    for (int c = 0; c < TC_DOWN_VECS_HALF; ++c) {
      const uint4 a = *reinterpret_cast<const uint4 *>(a_row + c * HALVES_PER_VEC);
      const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * HALVES_PER_VEC);
      mma_m8n8k4(acc, a.x, a.y, b.x, b.y);
      mma_m8n8k4(acc, a.z, a.w, b.z, b.w);
    }
    if (seg + 1 < seg1) {
      __syncthreads();
      store();
      __syncthreads();
    }
  }
  __syncthreads();
  float *partial = reinterpret_cast<float *>(stage);
#pragma unroll
  for (int i = 0; i < TC_DOWN_ROWS; ++i) {
    const int r = tc_acc_row(lane, i);
    const int t = t_blk * TC_HALF_TOKENS + quad_pair * TC_DOWN_ROWS + tc_acc_col(lane, i);
    partial[(k_half * MAX_TOKENS + t) * TC_DOWN_ROWS + r] = acc[i];
  }
  __syncthreads();

  if constexpr (!PUSH) {
    for (int idx = tid; idx < sub_tokens * TC_DOWN_ROWS; idx += TC_DOWN_THREADS) {
      const int r = idx % TC_DOWN_ROWS;
      const int t = idx / TC_DOWN_ROWS;
      const int row = lr0 + r;
      if (row >= n_rows) {
        continue;
      }
      const float sum = partial[t * TC_DOWN_ROWS + r] + partial[(MAX_TOKENS + t) * TC_DOWN_ROWS + r];
      if (row < rank) {
        const float scaled = sum / (float)hc;
        lo[(size_t)t * rank + row] = scaled * sigmoidf(scaled);
      } else {
        inject[(size_t)(t_off + t) * hc + row - rank] = __float2half_rn(sum);
      }
    }
  } else {
    for (int idx = tid; idx < sub_tokens * TC_DOWN_ROWS; idx += TC_DOWN_THREADS) {
      const int r = idx % TC_DOWN_ROWS;
      const int t = idx / TC_DOWN_ROWS;
      const int lr = lr0 + r;
      if (lr < rows_mine) {
        const float sum = partial[t * TC_DOWN_ROWS + r] + partial[(MAX_TOKENS + t) * TC_DOWN_ROWS + r];
        split_sums[((size_t)lr * TC_DOWN_SPLIT_SLICES + slice) * sub_tokens + t] = sum;
      }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      arrived = atomicAdd(globals(peers) + GLOBAL_SPLIT_ARRIVALS + group, 1u);
    }
    __syncthreads();
    if (arrived % TC_DOWN_SPLIT_SLICES != TC_DOWN_SPLIT_SLICES - 1) {
      return;
    }
    if (tid == 0) {
      globals(peers)[GLOBAL_SPLIT_ARRIVALS + group] = 0u;
    }
    __threadfence();
    __half *sh_push = stage;
    for (int idx = tid; idx < sub_tokens * TC_DOWN_ROWS; idx += TC_DOWN_THREADS) {
      const int r = idx % TC_DOWN_ROWS;
      const int t = idx / TC_DOWN_ROWS;
      const int lr = lr0 + r;
      __half pushed = __float2half_rn(0.0f);
      if (lr < rows_mine) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < TC_DOWN_SPLIT_SLICES; ++s) {
          sum += __ldcg(split_sums + ((size_t)lr * TC_DOWN_SPLIT_SLICES + s) * sub_tokens + t);
        }
        const int row = peers.rank * rows_local + lr;
        float value = sum;
        if (row < rank) {
          const float scaled = sum / (float)hc;
          value = scaled * sigmoidf(scaled);
          lo[(size_t)t * rank + row] = value;
        } else {
          inject[(size_t)(t_off + t) * hc + row - rank] = __float2half_rn(sum);
        }
        pushed = __float2half_rn(value);
      }
      sh_push[idx] = pushed;
    }
    __syncthreads();
    for (int t = tid; t < sub_tokens; t += TC_DOWN_THREADS) {
      const uint4 own = *reinterpret_cast<const uint4 *>(sh_push + t * TC_DOWN_ROWS);
      const uint4 wire = hc_pack_nonzero(own);
      const int pack_idx = group * sub_tokens + t;
      for (int dst = 0; dst < peers.world; ++dst) {
        if (dst != peers.rank) {
          ar_store_volatile(wide_tc_packet_v4(peers, dst, generation & 1u, peers.rank, pack_idx), wire);
        }
      }
    }
  }
}

// Tensor-core batch down + inject projection for M <= 40 using 8 K-split warps.
template <bool PUSH>
__global__ void __launch_bounds__(TC_DOWN40_THREADS, TC_DOWN40_MIN_BLOCKS)
    hc_down_tc_40_kernel(const __half *__restrict__ xn, const __half *__restrict__ w_down,
                         const __half *__restrict__ w_inject, float *__restrict__ lo,
                         float *__restrict__ split_sums, __half *__restrict__ inject,
                         int sub_tokens, int t_off, int k, int rank, int hc, int n_rows,
                         GatherPeers peers) {
  __shared__ __align__(16) __half stage[TC_DOWN40_STAGE_HALVES];
  __shared__ unsigned int arrived;
  __half *w_sh = stage;
  __half *x_sh = stage + TC_DOWN_ROWS * TC_DOWN40_PITCH;

  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int k_split = warp;
  const int quad_pair = (lane >> 2) & 3;
  const int slot = tc_slot_of(lane);

  const int rows_local = PUSH ? rows_per_rank(n_rows, peers.world) : n_rows;
  const int rows_mine = PUSH ? rows_here(n_rows, peers) : n_rows;
  const int group = PUSH ? (blockIdx.x / TC_DOWN_SPLIT_SLICES) : blockIdx.x;
  const int slice = PUSH ? (blockIdx.x % TC_DOWN_SPLIT_SLICES) : 0;
  const int lr0 = group * TC_DOWN_ROWS;
  if (rows_mine <= 0 || lr0 >= rows_mine) {
    return;
  }
  unsigned int generation = 0;
  if constexpr (PUSH) {
    generation = globals(peers)[GLOBAL_DOWN_GENERATION] + 1;
  }

  const int total_segs = (k + TC_DOWN40_SEGMENT - 1) / TC_DOWN40_SEGMENT;
  const int seg_per = PUSH ? ((total_segs + TC_DOWN_SPLIT_SLICES - 1) / TC_DOWN_SPLIT_SLICES) : total_segs;
  const int seg0 = slice * seg_per;
  const int seg1 = min(total_segs, seg0 + seg_per);

  const int w_r = tid / TC_DOWN40_VECS_SEG;
  const int w_vec = tid % TC_DOWN40_VECS_SEG;
  const int load_lr = min(lr0 + w_r, rows_mine - 1);
  const int global_w_row = (PUSH ? peers.rank * rows_local : 0) + load_lr;
  const __half *w_row_ptr = global_w_row < rank ? (w_down + (size_t)global_w_row * k)
                                                : (w_inject + (size_t)(global_w_row - rank) * k);
  const __half *xn_sub = xn + (size_t)t_off * k;

  float acc[TC_DOWN_ROWS] = {};
  float acc_tail[TC_DOWN_ROWS] = {};
  uint4 wv = make_uint4(0, 0, 0, 0);
  uint4 xv[TC_DOWN40_X_LOADS];
  const auto load = [&](int seg) {
    const int col = seg * TC_DOWN40_SEGMENT + w_vec * HALVES_PER_VEC;
    wv = col < k ? __ldg(reinterpret_cast<const uint4 *>(w_row_ptr + col))
                 : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int m = 0; m < TC_DOWN40_X_LOADS; ++m) {
      const int xi = tid + m * TC_DOWN40_THREADS;
      const int tok = xi / TC_DOWN40_VECS_SEG;
      const int x_vec = xi % TC_DOWN40_VECS_SEG;
      const int x_col = seg * TC_DOWN40_SEGMENT + x_vec * HALVES_PER_VEC;
      xv[m] = (tok < sub_tokens && x_col < k)
                  ? __ldg(reinterpret_cast<const uint4 *>(xn_sub + (size_t)tok * k + x_col))
                  : make_uint4(0, 0, 0, 0);
    }
  };
  const auto store = [&]() {
    *reinterpret_cast<uint4 *>(w_sh + w_r * TC_DOWN40_PITCH + w_vec * HALVES_PER_VEC) = wv;
#pragma unroll
    for (int m = 0; m < TC_DOWN40_X_LOADS; ++m) {
      const int xi = tid + m * TC_DOWN40_THREADS;
      const int tok = xi / TC_DOWN40_VECS_SEG;
      const int x_vec = xi % TC_DOWN40_VECS_SEG;
      *reinterpret_cast<uint4 *>(x_sh + tok * TC_DOWN40_PITCH + x_vec * HALVES_PER_VEC) = xv[m];
    }
  };

  if (seg0 < seg1) {
    load(seg0);
    store();
  }
  __syncthreads();

  const bool has_tail = sub_tokens > TC_HALF_TOKENS;
  const __half *a_row = w_sh + slot * TC_DOWN40_PITCH + k_split * TC_DOWN40_HALF_SEG;
  const __half *b_row =
      x_sh + (quad_pair * TC_DOWN_ROWS + slot) * TC_DOWN40_PITCH + k_split * TC_DOWN40_HALF_SEG;
  const int tail_k_off = quad_pair * TC_DOWN40_TAIL_VECS * HALVES_PER_VEC;
  const __half *a_tail = a_row + tail_k_off;
  const __half *b_tail =
      x_sh + (TC_HALF_TOKENS + slot) * TC_DOWN40_PITCH + k_split * TC_DOWN40_HALF_SEG + tail_k_off;

  for (int seg = seg0; seg < seg1; ++seg) {
    if (seg + 1 < seg1) {
      load(seg + 1);
    }
#pragma unroll
    for (int c = 0; c < TC_DOWN40_VECS_HALF; ++c) {
      const uint4 a = *reinterpret_cast<const uint4 *>(a_row + c * HALVES_PER_VEC);
      const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * HALVES_PER_VEC);
      mma_m8n8k4(acc, a.x, a.y, b.x, b.y);
      mma_m8n8k4(acc, a.z, a.w, b.z, b.w);
    }
    if (has_tail) {
      const uint4 at = *reinterpret_cast<const uint4 *>(a_tail);
      const uint4 bt = *reinterpret_cast<const uint4 *>(b_tail);
      mma_m8n8k4(acc_tail, at.x, at.y, bt.x, bt.y);
      mma_m8n8k4(acc_tail, at.z, at.w, bt.z, bt.w);
    }
    if (seg + 1 < seg1) {
      __syncthreads();
      store();
      __syncthreads();
    }
  }
  if (has_tail) {
#pragma unroll
    for (int i = 0; i < TC_DOWN_ROWS; ++i) {
      acc_tail[i] += __shfl_xor_sync(FULL_MASK, acc_tail[i], 4);
      acc_tail[i] += __shfl_xor_sync(FULL_MASK, acc_tail[i], 8);
    }
  }
  __syncthreads();
  float *partial = reinterpret_cast<float *>(stage);
#pragma unroll
  for (int i = 0; i < TC_DOWN_ROWS; ++i) {
    const int r = tc_acc_row(lane, i);
    const int col = tc_acc_col(lane, i);
    partial[(k_split * BATCH40_COLS + quad_pair * TC_DOWN_ROWS + col) * TC_DOWN_ROWS + r] = acc[i];
    if (has_tail && quad_pair == 0) {
      partial[(k_split * BATCH40_COLS + TC_HALF_TOKENS + col) * TC_DOWN_ROWS + r] = acc_tail[i];
    }
  }
  __syncthreads();

  if constexpr (!PUSH) {
    for (int idx = tid; idx < sub_tokens * TC_DOWN_ROWS; idx += TC_DOWN40_THREADS) {
      const int r = idx % TC_DOWN_ROWS;
      const int t = idx / TC_DOWN_ROWS;
      const int row = lr0 + r;
      if (row >= n_rows) {
        continue;
      }
      float sum = 0.0f;
#pragma unroll
      for (int ks = 0; ks < TC_DOWN40_WARPS; ++ks) {
        sum += partial[(ks * BATCH40_COLS + t) * TC_DOWN_ROWS + r];
      }
      if (row < rank) {
        const float scaled = sum / (float)hc;
        lo[(size_t)t * rank + row] = scaled * sigmoidf(scaled);
      } else {
        inject[(size_t)(t_off + t) * hc + row - rank] = __float2half_rn(sum);
      }
    }
  } else {
    for (int idx = tid; idx < sub_tokens * TC_DOWN_ROWS; idx += TC_DOWN40_THREADS) {
      const int r = idx % TC_DOWN_ROWS;
      const int t = idx / TC_DOWN_ROWS;
      const int lr = lr0 + r;
      if (lr < rows_mine) {
        float sum = 0.0f;
#pragma unroll
        for (int ks = 0; ks < TC_DOWN40_WARPS; ++ks) {
          sum += partial[(ks * BATCH40_COLS + t) * TC_DOWN_ROWS + r];
        }
        split_sums[((size_t)lr * TC_DOWN_SPLIT_SLICES + slice) * sub_tokens + t] = sum;
      }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      arrived = atomicAdd(globals(peers) + GLOBAL_SPLIT_ARRIVALS + group, 1u);
    }
    __syncthreads();
    if (arrived % TC_DOWN_SPLIT_SLICES != TC_DOWN_SPLIT_SLICES - 1) {
      return;
    }
    if (tid == 0) {
      globals(peers)[GLOBAL_SPLIT_ARRIVALS + group] = 0u;
    }
    __threadfence();
    __half *sh_push = stage;
    for (int idx = tid; idx < sub_tokens * TC_DOWN_ROWS; idx += TC_DOWN40_THREADS) {
      const int r = idx % TC_DOWN_ROWS;
      const int t = idx / TC_DOWN_ROWS;
      const int lr = lr0 + r;
      __half pushed = __float2half_rn(0.0f);
      if (lr < rows_mine) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < TC_DOWN_SPLIT_SLICES; ++s) {
          sum += __ldcg(split_sums + ((size_t)lr * TC_DOWN_SPLIT_SLICES + s) * sub_tokens + t);
        }
        const int row = peers.rank * rows_local + lr;
        float value = sum;
        if (row < rank) {
          const float scaled = sum / (float)hc;
          value = scaled * sigmoidf(scaled);
          lo[(size_t)t * rank + row] = value;
        } else {
          inject[(size_t)(t_off + t) * hc + row - rank] = __float2half_rn(sum);
        }
        pushed = __float2half_rn(value);
      }
      sh_push[idx] = pushed;
    }
    __syncthreads();
    for (int t = tid; t < sub_tokens; t += TC_DOWN40_THREADS) {
      const uint4 own = *reinterpret_cast<const uint4 *>(sh_push + t * TC_DOWN_ROWS);
      const uint4 wire = hc_pack_nonzero(own);
      const int pack_idx = group * sub_tokens + t;
      for (int dst = 0; dst < peers.world; ++dst) {
        if (dst != peers.rank) {
          ar_store_volatile(wide_tc_packet_v4(peers, dst, generation & 1u, peers.rank, pack_idx), wire);
        }
      }
    }
  }
}

// Gather local and NVLink-pushed down/inject rows once per GPU into L2-hot padded f16 [sub_tokens, rank_padded].
__global__ void __launch_bounds__(TC_UP_THREADS)
    hc_gather_lo_f16_kernel(const float *__restrict__ lo, __half *__restrict__ lo_f16,
                            __half *__restrict__ inject, int sub_tokens, int t_off, int rank,
                            int rank_padded, int hc, int n_rows, GatherPeers peers) {
  const int tid = threadIdx.x;
  const int global_tid = blockIdx.x * TC_UP_THREADS + tid;
  const int total_threads = gridDim.x * TC_UP_THREADS;
  const int rows_local = rows_per_rank(n_rows, peers.world);
  const int rows_mine = rows_here(n_rows, peers);
  const int tc_groups = (rows_local + TC_DOWN_ROWS - 1) / TC_DOWN_ROWS;
  const unsigned int down_gen = globals(peers)[GLOBAL_DOWN_GENERATION] + 1u;
  const int slot = (int)(down_gen & 1u);

  if (rank < rank_padded) {
    const int pad_vecs = (rank_padded - rank) / HALVES_PER_VEC;
    for (int idx = global_tid; idx < sub_tokens * pad_vecs; idx += total_threads) {
      const int t = idx / pad_vecs;
      const int pv = idx % pad_vecs;
      *reinterpret_cast<uint4 *>(lo_f16 + (size_t)t * rank_padded + rank + pv * HALVES_PER_VEC) =
          make_uint4(0, 0, 0, 0);
    }
  }

  const int own_lo_start = peers.rank * rows_local;
  const int own_lo_end = min(rank, own_lo_start + rows_mine);
  const int own_lo_rows = max(0, own_lo_end - own_lo_start);
  if (own_lo_rows > 0) {
    for (int idx = global_tid; idx < sub_tokens * own_lo_rows; idx += total_threads) {
      const int t = idx / own_lo_rows;
      const int row = own_lo_start + (idx - t * own_lo_rows);
      lo_f16[(size_t)t * rank_padded + row] = __float2half_rn(lo[(size_t)t * rank + row]);
    }
  }

  const int peer_groups = tc_groups * sub_tokens;
  const int total_pkts = (peers.world - 1) * peer_groups;
  for (int base = global_tid; base < total_pkts; base += POLL_BATCH * total_threads) {
    uint4 *pkt_ptr[POLL_BATCH];
    uint4 got[POLL_BATCH];
    int pkt_base_row[POLL_BATCH];
    int pkt_max_r[POLL_BATCH];
    int pkt_t[POLL_BATCH];
    bool done[POLL_BATCH];
#pragma unroll
    for (int b = 0; b < POLL_BATCH; ++b) {
      const int idx = base + b * total_threads;
      done[b] = true;
      pkt_max_r[b] = 0;
      if (idx < total_pkts) {
        const int peer_ord = idx / peer_groups;
        const int rem = idx - peer_ord * peer_groups;
        const int group = rem / sub_tokens;
        const int t = rem - group * sub_tokens;
        const int src = peer_ord + (peer_ord >= peers.rank ? 1 : 0);
        const int src_rows = max(0, min(rows_local, n_rows - src * rows_local));
        if (group * TC_DOWN_ROWS < src_rows) {
          pkt_base_row[b] = src * rows_local + group * TC_DOWN_ROWS;
          pkt_max_r[b] = min(TC_DOWN_ROWS, src_rows - group * TC_DOWN_ROWS);
          pkt_t[b] = t;
          pkt_ptr[b] = wide_tc_packet_v4(peers, peers.rank, slot, src, group * sub_tokens + t);
          const uint4 g = ar_load_volatile(pkt_ptr[b]);
          if (!hc_has_zero_half(g)) {
            ar_store_volatile(pkt_ptr[b], make_uint4(0u, 0u, 0u, 0u));
            got[b] = g;
          } else {
            done[b] = false;
          }
        }
      }
    }
    for (;;) {
      bool pending = false;
#pragma unroll
      for (int b = 0; b < POLL_BATCH; ++b) {
        if (!done[b]) {
          const uint4 g = ar_load_volatile(pkt_ptr[b]);
          if (!hc_has_zero_half(g)) {
            ar_store_volatile(pkt_ptr[b], make_uint4(0u, 0u, 0u, 0u));
            got[b] = g;
            done[b] = true;
          } else {
            pending = true;
          }
        }
      }
      if (!pending) {
        break;
      }
    }
#pragma unroll
    for (int b = 0; b < POLL_BATCH; ++b) {
      if (pkt_max_r[b] > 0) {
        got[b].x ^= AR_SENTINEL_WORD;
        got[b].y ^= AR_SENTINEL_WORD;
        got[b].z ^= AR_SENTINEL_WORD;
        got[b].w ^= AR_SENTINEL_WORD;
        const __half *gh = reinterpret_cast<const __half *>(&got[b]);
        const int base_row = pkt_base_row[b];
        const int max_r = pkt_max_r[b];
        const int t = pkt_t[b];
        for (int r = 0; r < max_r; ++r) {
          const int global_row = base_row + r;
          if (global_row < rank) {
            lo_f16[(size_t)t * rank_padded + global_row] = gh[r];
          } else {
            inject[(size_t)(t_off + t) * hc + global_row - rank] = gh[r];
          }
        }
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    const unsigned int before = atomicAdd(globals(peers) + GLOBAL_DOWN_DONE, 1u);
    if (before == gridDim.x - 1) {
      unsigned int *gl = globals(peers);
      gl[GLOBAL_DOWN_DONE] = 0;
      gl[GLOBAL_DOWN_GENERATION] = down_gen;
    }
  }
}

__host__ __device__ constexpr int tc_up_t_cap(int sub_tokens) {
  return (sub_tokens + UP_J - 1) & ~(UP_J - 1);
}

// Single-pass SM70 tensor-core up projection + stream mix + 1-shot uint4 NVLink gather for M = 9..64.
template <bool PUSH, bool FUSED_GATHER = false>
__global__ void __launch_bounds__(TC_UP_THREADS, TC_UP_MIN_BLOCKS)
    hc_up_tc_kernel(const __half *__restrict__ xn, const float *__restrict__ lo,
                    __half *__restrict__ lo_f16, __half *__restrict__ inject,
                    const __half *__restrict__ w_up, __half *__restrict__ out,
                    int sub_tokens, int t_off, int hidden, int rank, int hc, int n_rows,
                    GatherPeers peers) {
  extern __shared__ __align__(16) unsigned char tc_up_smem[];
  __shared__ unsigned int sm_generation;
  __shared__ unsigned int sm_down_gen;
  __shared__ unsigned int sm_gather_id;

  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int t_cap = tc_up_t_cap(sub_tokens);
  const int rank_padded = (rank + TC_UP_K - 1) & ~(TC_UP_K - 1);

  __half *w_sh = reinterpret_cast<__half *>(tc_up_smem);
  __half *lo_sh = w_sh + TC_UP_ROWS * TC_UP_PITCH;

  const int local = PUSH ? hidden / peers.world : hidden;
  const int j0 = (PUSH ? peers.rank * local : 0) + blockIdx.x * UP_J;
  const int total_segs = rank_padded / TC_UP_K;
  const int w_r = tid / TC_UP_VECS_K;
  const int w_vec = tid % TC_UP_VECS_K;
  const int s_r = w_r / UP_J;
  const int q_r = w_r % UP_J;
  const bool valid_w_row = (s_r < hc) && (j0 + q_r < hidden);
  const __half *w_row_ptr =
      valid_w_row ? (w_up + ((size_t)s_r * hidden + j0 + q_r) * rank) : nullptr;

  uint4 wv = make_uint4(0, 0, 0, 0);
  uint4 lov[TC_UP_LOADS_LO];
  const auto load_w = [&](int seg) {
    const int col = seg * TC_UP_K + w_vec * HALVES_PER_VEC;
    if (valid_w_row && col < rank) {
      wv = __ldg(reinterpret_cast<const uint4 *>(w_row_ptr + col));
    } else {
      wv = make_uint4(0, 0, 0, 0);
    }
  };
  const auto store_w = [&]() {
    *reinterpret_cast<uint4 *>(w_sh + w_r * TC_UP_PITCH + w_vec * HALVES_PER_VEC) = wv;
  };
  const auto load_lo = [&](int seg) {
#pragma unroll
    for (int m = 0; m < TC_UP_LOADS_LO; ++m) {
      const int xi = tid + m * TC_UP_THREADS;
      const int tok = xi / TC_UP_VECS_K;
      const int x_vec = xi % TC_UP_VECS_K;
      const int x_col = seg * TC_UP_K + x_vec * HALVES_PER_VEC;
      if (tok < sub_tokens && x_col < rank) {
        if constexpr (PUSH && FUSED_GATHER) {
          // Fused producer CTAs write lo_f16 in this kernel; bypass SM70 non-coherent L1 via __ldcg.
          lov[m] = __ldcg(reinterpret_cast<const uint4 *>(lo_f16 + (size_t)tok * rank_padded + x_col));
        } else if constexpr (PUSH) {
          lov[m] = __ldg(reinterpret_cast<const uint4 *>(lo_f16 + (size_t)tok * rank_padded + x_col));
        } else {
          const float4 *lp = reinterpret_cast<const float4 *>(lo + (size_t)tok * rank + x_col);
          const float4 f0 = __ldg(lp);
          const float4 f1 = __ldg(lp + 1);
          __half2 *hp = reinterpret_cast<__half2 *>(&lov[m]);
          hp[0] = __floats2half2_rn(f0.x, f0.y);
          hp[1] = __floats2half2_rn(f0.z, f0.w);
          hp[2] = __floats2half2_rn(f1.x, f1.y);
          hp[3] = __floats2half2_rn(f1.z, f1.w);
        }
      } else {
        lov[m] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  const auto store_lo = [&]() {
#pragma unroll
    for (int m = 0; m < TC_UP_LOADS_LO; ++m) {
      const int xi = tid + m * TC_UP_THREADS;
      const int tok = xi / TC_UP_VECS_K;
      if (tok < t_cap) {
        const int x_vec = xi % TC_UP_VECS_K;
        *reinterpret_cast<uint4 *>(lo_sh + tok * TC_UP_PITCH + x_vec * HALVES_PER_VEC) = lov[m];
      }
    }
  };
  const auto load_seg = [&](int seg) {
    load_w(seg);
    load_lo(seg);
  };
  const auto store_seg = [&]() {
    store_w();
    store_lo();
  };

  if constexpr (PUSH && FUSED_GATHER) {
    if (tid == 0) {
      unsigned int *gl = globals(peers);
      sm_generation = reinterpret_cast<const unsigned int *>(peers.counters)[blockIdx.x] + 1u;
      sm_down_gen = gl[GLOBAL_DOWN_GENERATION] + 1u;
      sm_gather_id = atomicAdd(gl + GLOBAL_GATHER_CLAIMED, 1u);
    }
    __syncthreads();

    const int n_gather = min((int)gridDim.x, GATHER_LO_CTAS);
    if ((int)sm_gather_id < n_gather) {
      const int gather_gid = (int)sm_gather_id * TC_UP_THREADS + tid;
      const int gather_threads = n_gather * TC_UP_THREADS;
      const int rows_local = rows_per_rank(n_rows, peers.world);
      const int rows_mine = rows_here(n_rows, peers);
      const int tc_groups = (rows_local + TC_DOWN_ROWS - 1) / TC_DOWN_ROWS;
      const unsigned int down_gen = sm_down_gen;
      const int slot = (int)(down_gen & 1u);

      if (rank < rank_padded) {
        const int pad_vecs = (rank_padded - rank) / HALVES_PER_VEC;
        for (int idx = gather_gid; idx < sub_tokens * pad_vecs; idx += gather_threads) {
          const int t = idx / pad_vecs;
          const int pv = idx % pad_vecs;
          *reinterpret_cast<uint4 *>(lo_f16 + (size_t)t * rank_padded + rank + pv * HALVES_PER_VEC) =
              make_uint4(0, 0, 0, 0);
        }
      }

      const int own_lo_start = peers.rank * rows_local;
      const int own_lo_end = min(rank, own_lo_start + rows_mine);
      const int own_lo_rows = max(0, own_lo_end - own_lo_start);
      if (own_lo_rows > 0) {
        for (int idx = gather_gid; idx < sub_tokens * own_lo_rows; idx += gather_threads) {
          const int t = idx / own_lo_rows;
          const int row = own_lo_start + (idx - t * own_lo_rows);
          lo_f16[(size_t)t * rank_padded + row] = __float2half_rn(__ldg(lo + (size_t)t * rank + row));
        }
      }

      const int peer_groups = tc_groups * sub_tokens;
      const int total_pkts = (peers.world - 1) * peer_groups;
      for (int idx = gather_gid; idx < total_pkts; idx += gather_threads) {
        const int peer_ord = idx / peer_groups;
        const int rem = idx - peer_ord * peer_groups;
        const int group = rem / sub_tokens;
        const int t = rem - group * sub_tokens;
        const int src = peer_ord + (peer_ord >= peers.rank ? 1 : 0);
        const int src_rows = max(0, min(rows_local, n_rows - src * rows_local));
        if (group * TC_DOWN_ROWS < src_rows) {
          uint4 *pkt = wide_tc_packet_v4(peers, peers.rank, slot, src, group * sub_tokens + t);
          uint4 g;
          do {
            g = ar_load_volatile(pkt);
          } while (hc_has_zero_half(g));
          ar_store_volatile(pkt, make_uint4(0u, 0u, 0u, 0u));
          g.x ^= AR_SENTINEL_WORD;
          g.y ^= AR_SENTINEL_WORD;
          g.z ^= AR_SENTINEL_WORD;
          g.w ^= AR_SENTINEL_WORD;
          const int base_row = src * rows_local + group * TC_DOWN_ROWS;
          const int max_r = min(TC_DOWN_ROWS, src_rows - group * TC_DOWN_ROWS);
          const auto store_h = [&](int r, unsigned short bits) {
            if (r < max_r) {
              const int global_row = base_row + r;
              const __half val = __ushort_as_half(bits);
              if (global_row < rank) {
                lo_f16[(size_t)t * rank_padded + global_row] = val;
              } else {
                inject[(size_t)(t_off + t) * hc + global_row - rank] = val;
              }
            }
          };
          store_h(0, (unsigned short)(g.x & 0xffffu));
          store_h(1, (unsigned short)(g.x >> 16));
          store_h(2, (unsigned short)(g.y & 0xffffu));
          store_h(3, (unsigned short)(g.y >> 16));
          store_h(4, (unsigned short)(g.z & 0xffffu));
          store_h(5, (unsigned short)(g.z >> 16));
          store_h(6, (unsigned short)(g.w & 0xffffu));
          store_h(7, (unsigned short)(g.w >> 16));
        }
      }

      __threadfence();
      __syncthreads();
      if (tid == 0) {
        unsigned int *gl = globals(peers);
        const unsigned int arr = atomicAdd(gl + GLOBAL_GATHER_ARRIVED, 1u);
        if ((int)arr == n_gather - 1) {
          gl[GLOBAL_GATHER_ARRIVED] = 0u;
          __threadfence();
          asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(gl + GLOBAL_GATHER_READY),
                       "r"(down_gen)
                       : "memory");
        }
      }
    } else if (total_segs > 0) {
      // Consumer CTAs overlap seg 0 w_up loads with producer NVLink gather.
      load_w(0);
      store_w();
    }

    if (tid == 0) {
      const unsigned int down_gen = sm_down_gen;
      const unsigned int *ready_ptr = globals(peers) + GLOBAL_GATHER_READY;
      unsigned int ready;
      do {
        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(ready) : "l"(ready_ptr) : "memory");
      } while (ready != down_gen);
    }
    __syncthreads();
  } else if constexpr (PUSH) {
    if (tid == 0) {
      sm_generation = reinterpret_cast<const unsigned int *>(peers.counters)[blockIdx.x] + 1u;
    }
  }

  if (total_segs > 0) {
    if constexpr (PUSH && FUSED_GATHER) {
      const int n_gather = min((int)gridDim.x, GATHER_LO_CTAS);
      if ((int)sm_gather_id < n_gather) {
        load_seg(0);
        store_seg();
      } else {
        load_lo(0);
        store_lo();
      }
    } else {
      load_seg(0);
      store_seg();
    }
  }
  __syncthreads();

  const int s = warp >> 1;
  const int k_half = warp & 1;
  const int quad_pair = (lane >> 2) & 3;
  const int slot = tc_slot_of(lane);
  const bool has_hi = sub_tokens > TC_HALF_TOKENS;

  const __half *a_base = w_sh + (s * UP_J + slot) * TC_UP_PITCH + k_half * TC_UP_HALF_K;
  const int r0 = min(quad_pair * UP_J + slot, t_cap - 1);
  const int r1 = min(TC_HALF_TOKENS + quad_pair * UP_J + slot, t_cap - 1);
  const __half *b0_base = lo_sh + r0 * TC_UP_PITCH + k_half * TC_UP_HALF_K;
  const __half *b1_base = lo_sh + r1 * TC_UP_PITCH + k_half * TC_UP_HALF_K;

  float acc0[8] = {};
  float acc1[8] = {};
  for (int seg = 0; seg < total_segs; ++seg) {
    if (seg + 1 < total_segs) {
      load_seg(seg + 1);
    }
#pragma unroll
    for (int c = 0; c < TC_UP_VECS_HALF; ++c) {
      const uint4 a = *reinterpret_cast<const uint4 *>(a_base + c * HALVES_PER_VEC);
      const uint4 b0 = *reinterpret_cast<const uint4 *>(b0_base + c * HALVES_PER_VEC);
      mma_m8n8k4(acc0, a.x, a.y, b0.x, b0.y);
      mma_m8n8k4(acc0, a.z, a.w, b0.z, b0.w);
      if (has_hi) {
        const uint4 b1 = *reinterpret_cast<const uint4 *>(b1_base + c * HALVES_PER_VEC);
        mma_m8n8k4(acc1, a.x, a.y, b1.x, b1.y);
        mma_m8n8k4(acc1, a.z, a.w, b1.z, b1.w);
      }
    }
    if (seg + 1 < total_segs) {
      __syncthreads();
      store_seg();
      __syncthreads();
    }
  }
  __syncthreads();

  float *gate_part = reinterpret_cast<float *>(tc_up_smem);
#pragma unroll
  for (int i = 0; i < UP_J; ++i) {
    const int q = tc_acc_row(lane, i);
    const int t0 = quad_pair * UP_J + tc_acc_col(lane, i);
    if (t0 < t_cap) {
      gate_part[((k_half * MAX_STREAMS + s) * t_cap + t0) * UP_J + q] = acc0[i];
    }
    if (has_hi && TC_HALF_TOKENS + t0 < t_cap) {
      gate_part[((k_half * MAX_STREAMS + s) * t_cap + TC_HALF_TOKENS + t0) * UP_J + q] = acc1[i];
    }
  }
  __syncthreads();

  const int rows = min(UP_J, hidden - j0);
  __half vals[TC_UP_EPILOGUE_ITERS] = {};

#pragma unroll
  for (int iter = 0; iter < TC_UP_EPILOGUE_ITERS; ++iter) {
    if (iter * TC_UP_THREADS < sub_tokens * UP_J) {
      const int idx = iter * TC_UP_THREADS + tid;
      const int t = idx / UP_J;
      const int q = idx % UP_J;
      __half value = __float2half(0.0f);
      if (t < sub_tokens && q < rows) {
        const int j = j0 + q;
        const int t_abs = t_off + t;
        float mixed = 0.0f;
        for (int c = 0; c < hc; ++c) {
          const float g = gate_part[((0 * MAX_STREAMS + c) * t_cap + t) * UP_J + q] +
                          gate_part[((1 * MAX_STREAMS + c) * t_cap + t) * UP_J + q];
          mixed = fmaf(__half2float(__ldg(&xn[((size_t)t_abs * hc + c) * hidden + j])),
                       sigmoidf(g), mixed);
        }
        value = __float2half_rn(mixed / (float)hc);
        if constexpr (!PUSH) {
          out[(size_t)t_abs * hidden + j] = value;
        }
      }
      vals[iter] = value;
    }
  }

  if constexpr (PUSH) {
    __syncthreads();
    __half *sh_out = reinterpret_cast<__half *>(tc_up_smem);
#pragma unroll
    for (int iter = 0; iter < TC_UP_EPILOGUE_ITERS; ++iter) {
      if (iter * TC_UP_THREADS < sub_tokens * UP_J) {
        const int idx = iter * TC_UP_THREADS + tid;
        if (idx < sub_tokens * UP_J) {
          sh_out[idx] = vals[iter];
        }
      }
    }
    __syncthreads();
    const unsigned int generation = sm_generation;
    const int slot_idx = (int)(generation & 1u);
    if (tid < sub_tokens) {
      const int t = tid;
      const int t_abs = t_off + t;
      const uint4 own = *reinterpret_cast<const uint4 *>(sh_out + t * UP_J);
      *reinterpret_cast<uint4 *>(out + (size_t)t_abs * hidden + j0) = own;
      const uint4 wire = hc_pack_nonzero(own);
      const int pack_idx = blockIdx.x * sub_tokens + t;
      for (int dst = 0; dst < peers.world; ++dst) {
        if (dst != peers.rank) {
          ar_store_volatile(sh_packet_v4(peers, dst, slot_idx, peers.rank, pack_idx), wire);
        }
      }
      unsigned int pending = ((1u << peers.world) - 1u) & ~(1u << peers.rank);
      while (pending != 0u) {
        unsigned int mask = pending;
        while (mask != 0u) {
          const int src = __ffs((int)mask) - 1;
          mask &= mask - 1u;
          uint4 *p = sh_packet_v4(peers, peers.rank, slot_idx, src, pack_idx);
          uint4 got = ar_load_volatile(p);
          if (!hc_has_zero_half(got)) {
            ar_store_volatile(p, make_uint4(0u, 0u, 0u, 0u));
            got.x ^= AR_SENTINEL_WORD;
            got.y ^= AR_SENTINEL_WORD;
            got.z ^= AR_SENTINEL_WORD;
            got.w ^= AR_SENTINEL_WORD;
            *reinterpret_cast<uint4 *>(out + (size_t)t_abs * hidden + src * local + blockIdx.x * UP_J) =
                got;
            pending &= ~(1u << src);
          }
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      reinterpret_cast<unsigned int *>(peers.counters)[blockIdx.x] = generation;
      if constexpr (FUSED_GATHER) {
        unsigned int *gl = globals(peers);
        if (atomicAdd(gl + GLOBAL_DOWN_DONE, 1u) == gridDim.x - 1) {
          gl[GLOBAL_DOWN_DONE] = 0u;
          gl[GLOBAL_GATHER_CLAIMED] = 0u;
          gl[GLOBAL_DOWN_GENERATION] = sm_down_gen;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(COMBINE_MAX_THREADS)
    hc_combine_kernel(const __half *__restrict__ res, const __half *__restrict__ block_out,
                      const __half *__restrict__ inject, __half *__restrict__ res_out,
                      const float *__restrict__ next_weight, __half *__restrict__ xn_out,
                      int hc, int hidden, float eps) {
  __shared__ float partial[COMBINE_MAX_THREADS / WARP];
  const size_t row = blockIdx.x;
  const size_t t = row / hc;
  const int stream = (int)(row - t * hc);
  const int i = threadIdx.x * HALVES_PER_VEC;
  float4 w0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 w1 = w0;
  if (next_weight != nullptr) {
    const float4 *wp = reinterpret_cast<const float4 *>(next_weight + (size_t)stream * hidden + i);
    w0 = wp[0];
    w1 = wp[1];
  }
  const uint4 rv = *reinterpret_cast<const uint4 *>(res + row * hidden + i);
  const uint4 bv = *reinterpret_cast<const uint4 *>(block_out + t * hidden + i);
  const float w = 2.0f * sigmoidf(__half2float(inject[row]) / (float)hc);
  const __half2 *rh = reinterpret_cast<const __half2 *>(&rv);
  const __half2 *bh = reinterpret_cast<const __half2 *>(&bv);
  uint4 ov;
  __half2 *oh = reinterpret_cast<__half2 *>(&ov);
  float vals[HALVES_PER_VEC];
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < HALVES_PER_VEC / 2; ++j) {
    const float2 r = __half22float2(rh[j]);
    const float2 b = __half22float2(bh[j]);
    oh[j] = __floats2half2_rn(fmaf(b.x, w, r.x), fmaf(b.y, w, r.y));
    const float2 v = __half22float2(oh[j]);
    vals[2 * j] = v.x;
    vals[2 * j + 1] = v.y;
    ss = fmaf(v.x, v.x, ss);
    ss = fmaf(v.y, v.y, ss);
  }
  *reinterpret_cast<uint4 *>(res_out + row * hidden + i) = ov;
  if (next_weight == nullptr) {
    return;
  }
  ss = warp_sum(ss);
  if (threadIdx.x % WARP == 0) {
    partial[threadIdx.x / WARP] = ss;
  }
  __syncthreads();
  float total = 0.0f;
  for (int k = 0; k < (int)blockDim.x / WARP; ++k) {
    total += partial[k];
  }
  const float inv = rsqrtf(total / (float)hidden + eps);
  const float wn[HALVES_PER_VEC] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  uint4 xv;
  __half2 *xh = reinterpret_cast<__half2 *>(&xv);
#pragma unroll
  for (int j = 0; j < HALVES_PER_VEC / 2; ++j) {
    xh[j] = __floats2half2_rn(vals[2 * j] * inv * wn[2 * j], vals[2 * j + 1] * inv * wn[2 * j + 1]);
  }
  *reinterpret_cast<uint4 *>(xn_out + row * hidden + i) = xv;
}

__device__ __forceinline__ uint4 *ar_slot(char *base, int epoch, int src, int pack, int world) {
  return reinterpret_cast<uint4 *>(
      base + AR_HEADER_BYTES + (((size_t)epoch * world + src) * AR_MAX_PACKS + pack) * sizeof(uint4));
}

// Fused NVLink P2P FP32 AllReduce of partial_out + 4-stream HC combine + next grouped RMSNorm.
template <int MAX_W, int MIN_BLOCKS>
__global__ void __launch_bounds__(AR_MAX_HIDDEN / HALVES_PER_VEC, MIN_BLOCKS)
    hc_allreduce_combine_kernel(const __half *__restrict__ res, const __half *__restrict__ partial_out,
                                const __half *__restrict__ inject, __half *__restrict__ res_out,
                                const float *__restrict__ next_weight, __half *__restrict__ xn_out,
                                int hc, int hidden, float eps, PeerBases peers, char *self_base,
                                int rank, int world) {
  __shared__ float partial_ss[MAX_STREAMS][(AR_MAX_HIDDEN / HALVES_PER_VEC) / WARP];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int col = tid * HALVES_PER_VEC;

  uint4 v = __ldg(reinterpret_cast<const uint4 *>(partial_out + (size_t)t * hidden + col));
  v.x = ar_escape_half_pair(v.x);
  v.y = ar_escape_half_pair(v.y);
  v.z = ar_escape_half_pair(v.z);
  v.w = ar_escape_half_pair(v.w);

  const int stripe = AR_BASE_STRIPE + t * AR_STRIPES_PER_TOKEN + (tid / AR_PUSH_THREADS);
  const int pack = stripe * AR_PUSH_THREADS + (tid % AR_PUSH_THREADS);
  unsigned int *epochs = reinterpret_cast<unsigned int *>(self_base);
  const int epoch = *reinterpret_cast<volatile unsigned int *>(epochs + stripe);

#pragma unroll
  for (int dst = 0; dst < MAX_W; ++dst) {
    if (dst < world && dst != rank) {
      ar_store_volatile(ar_slot(peers.base[dst], epoch, rank, pack, world), v);
    }
  }

  uint4 rv_all[MAX_STREAMS];
  float w_all[MAX_STREAMS];
#pragma unroll
  for (int s = 0; s < MAX_STREAMS; ++s) {
    if (s < hc) {
      const size_t row = (size_t)t * hc + s;
      rv_all[s] = __ldg(reinterpret_cast<const uint4 *>(res + row * hidden + col));
      w_all[s] = 2.0f * sigmoidf(__half2float(__ldg(inject + row)) / (float)hc);
    }
  }

  uint4 got_all[MAX_W];
  got_all[rank] = v;
  unsigned int pending = ((1u << world) - 1u) & ~(1u << rank);
  const uint4 sentinel = make_uint4(AR_SENTINEL_WORD, AR_SENTINEL_WORD, AR_SENTINEL_WORD, AR_SENTINEL_WORD);
  while (pending != 0u) {
    unsigned int mask = pending;
    while (mask != 0u) {
      const int src = __ffs((int)mask) - 1;
      mask &= mask - 1u;
      uint4 *s = ar_slot(self_base, epoch, src, pack, world);
      const uint4 g = ar_load_volatile(s);
      if (!ar_has_sentinel_half(g)) {
        ar_store_volatile(s, sentinel);
        got_all[src] = g;
        pending &= ~(1u << src);
      }
    }
  }
  float acc[HALVES_PER_VEC] = {};
#pragma unroll
  for (int src = 0; src < MAX_W; ++src) {
    if (src < world) {
      const uint4 got = got_all[src];
      const __half2 *gh = reinterpret_cast<const __half2 *>(&got);
#pragma unroll
      for (int j = 0; j < HALVES_PER_VEC / 2; ++j) {
        const float2 gf = __half22float2(gh[j]);
        acc[2 * j] += gf.x;
        acc[2 * j + 1] += gf.y;
      }
    }
  }

  float b[HALVES_PER_VEC];
#pragma unroll
  for (int j = 0; j < HALVES_PER_VEC; ++j) {
    b[j] = __half2float(__float2half_rn(acc[j]));
  }

  uint4 ov_all[MAX_STREAMS];
#pragma unroll
  for (int s = 0; s < MAX_STREAMS; ++s) {
    if (s < hc) {
      const size_t row = (size_t)t * hc + s;
      const uint4 rv = rv_all[s];
      const float w = w_all[s];
      const __half2 *rh = reinterpret_cast<const __half2 *>(&rv);
      uint4 ov;
      __half2 *oh = reinterpret_cast<__half2 *>(&ov);
      float sq = 0.0f;
#pragma unroll
      for (int j = 0; j < HALVES_PER_VEC / 2; ++j) {
        const float2 r = __half22float2(rh[j]);
        oh[j] = __floats2half2_rn(fmaf(b[2 * j], w, r.x), fmaf(b[2 * j + 1], w, r.y));
        const float2 fv = __half22float2(oh[j]);
        sq = fmaf(fv.x, fv.x, sq);
        sq = fmaf(fv.y, fv.y, sq);
      }
      *reinterpret_cast<uint4 *>(res_out + row * hidden + col) = ov;
      ov_all[s] = ov;
      const float wsum = warp_sum(sq);
      if ((tid % WARP) == 0) {
        partial_ss[s][tid / WARP] = wsum;
      }
    }
  }
  __syncthreads();
  if ((tid % AR_PUSH_THREADS) == 0) {
    epochs[stripe] = epoch ^ 1;
  }
  if (next_weight == nullptr) {
    return;
  }
  const int n_warps = blockDim.x / WARP;
#pragma unroll
  for (int s = 0; s < MAX_STREAMS; ++s) {
    if (s < hc) {
      float total = 0.0f;
      for (int w_idx = 0; w_idx < n_warps; ++w_idx) {
        total += partial_ss[s][w_idx];
      }
      const float inv = rsqrtf(total / (float)hidden + eps);
      const float4 *wp = reinterpret_cast<const float4 *>(next_weight + (size_t)s * hidden + col);
      const float4 w0 = __ldg(wp);
      const float4 w1 = __ldg(wp + 1);
      const float wn[HALVES_PER_VEC] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
      const uint4 ovi = ov_all[s];
      const __half2 *oh = reinterpret_cast<const __half2 *>(&ovi);
      uint4 xv;
      __half2 *xh = reinterpret_cast<__half2 *>(&xv);
#pragma unroll
      for (int j = 0; j < HALVES_PER_VEC / 2; ++j) {
        const float2 fv = __half22float2(oh[j]);
        xh[j] = __floats2half2_rn(fv.x * inv * wn[2 * j], fv.y * inv * wn[2 * j + 1]);
      }
      const size_t row = (size_t)t * hc + s;
      *reinterpret_cast<uint4 *>(xn_out + row * hidden + col) = xv;
    }
  }
}

__device__ __forceinline__ uint4 add_half8(const uint4 &a, const uint4 &b) {
  const __half2 *ha = reinterpret_cast<const __half2 *>(&a);
  const __half2 *hb = reinterpret_cast<const __half2 *>(&b);
  uint4 out;
  __half2 *ho = reinterpret_cast<__half2 *>(&out);
#pragma unroll
  for (int i = 0; i < HALVES_PER_VEC / 2; ++i) {
    const float2 fa = __half22float2(ha[i]);
    const float2 fb = __half22float2(hb[i]);
    ho[i] = __floats2half2_rn(fa.x + fb.x, fa.y + fb.y);
  }
  return out;
}

// Fused NVLink P2P AllGather of PLE local deltas + scatter-add with residual.
__global__ void __launch_bounds__(AR_PUSH_THREADS)
    ple_push_gather_add_kernel(const uint4 *__restrict__ residual,
                               const uint4 *__restrict__ local_out, uint4 *__restrict__ out,
                               int n_packs, int vecs_per_stream, PeerBases peers,
                               char *self_base, int rank, int world) {
  const int stripe = PLE_AR_BASE_STRIPE + blockIdx.x;
  unsigned int *epochs = reinterpret_cast<unsigned int *>(self_base);
  const int epoch = *reinterpret_cast<volatile unsigned int *>(epochs + stripe);
  const int local_pack = blockIdx.x * AR_PUSH_THREADS + threadIdx.x;
  const int ar_pack = stripe * AR_PUSH_THREADS + threadIdx.x;

  if (local_pack < n_packs) {
    const uint4 own_raw = __ldg(local_out + local_pack);
    uint4 sent = own_raw;
    sent.x = ar_escape_half_pair(sent.x);
    sent.y = ar_escape_half_pair(sent.y);
    sent.z = ar_escape_half_pair(sent.z);
    sent.w = ar_escape_half_pair(sent.w);
#pragma unroll
    for (int dst = 0; dst < MAX_GATHER_RANKS; ++dst) {
      if (dst < world && dst != rank) {
        ar_store_volatile(ar_slot(peers.base[dst], epoch, rank, ar_pack, world), sent);
      }
    }

    const int tc = local_pack / vecs_per_stream;
    const int d_vec = local_pack - tc * vecs_per_stream;
    const size_t tc_base = (size_t)tc * world * vecs_per_stream + d_vec;
    {
      const size_t own_idx = tc_base + (size_t)rank * vecs_per_stream;
      out[own_idx] = add_half8(__ldg(residual + own_idx), own_raw);
    }

    const uint4 sentinel =
        make_uint4(AR_SENTINEL_WORD, AR_SENTINEL_WORD, AR_SENTINEL_WORD, AR_SENTINEL_WORD);
#pragma unroll
    for (int src = 0; src < MAX_GATHER_RANKS; ++src) {
      if (src < world && src != rank) {
        uint4 *s = ar_slot(self_base, epoch, src, ar_pack, world);
        uint4 got;
        do {
          got = ar_load_volatile(s);
        } while (ar_has_sentinel_half(got));
        ar_store_volatile(s, sentinel);
        const size_t peer_idx = tc_base + (size_t)src * vecs_per_stream;
        out[peer_idx] = add_half8(__ldg(residual + peer_idx), got);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    epochs[stripe] = epoch ^ 1;
  }
}

int up_cta_stride(int local, int slot_elems) {
  return min(UP_J * SMALL_MAX_TOKENS, (slot_elems / (local / UP_J)) & ~1);
}

int tc_up_max_tokens() {
  return MAX_TOKENS;
}

size_t tc_up_smem_bytes(int sub_tokens) {
  const int t_cap = tc_up_t_cap(sub_tokens);
  const size_t stage_bytes = (size_t)(TC_UP_ROWS + t_cap) * TC_UP_PITCH * sizeof(__half);
  const size_t gate_bytes = (size_t)2 * MAX_STREAMS * UP_J * t_cap * sizeof(float);
  const size_t out_bytes = (size_t)sub_tokens * UP_J * sizeof(__half);
  const size_t epilogue_bytes = gate_bytes > out_bytes ? gate_bytes : out_bytes;
  return stage_bytes > epilogue_bytes ? stage_bytes : epilogue_bytes;
}

bool push_fits(int tokens, int hidden, int n_rows, const GatherPeers &p) {
  if (tokens < 1 || tokens > MAX_TOKENS || p.world < 1 || p.world > MAX_GATHER_RANKS ||
      hidden % p.world != 0 || p.max_globals < GLOBALS_USED) {
    return false;
  }
  const int rows_local = rows_per_rank(n_rows, p.world);
  if (n_rows - (p.world - 1) * rows_local < 2 || rows_local > p.wide_elems) {
    return false;
  }
  const int local = hidden / p.world;
  if (local % UP_J != 0 || local / UP_J > p.max_ctas) {
    return false;
  }
  if (tokens <= SMALL_MAX_TOKENS && tokens * local <= p.slot_elems && tokens * rows_local <= p.wide_elems) {
    return true;
  }
  const int tc_groups = (rows_local + TC_DOWN_ROWS - 1) / TC_DOWN_ROWS;
  const int slot_packs = p.slot_elems / U32_PER_VEC;
  return p.slot_elems % U32_PER_VEC == 0 && p.wide_elems % 2 == 0 && local / UP_J <= slot_packs &&
         tc_groups <= wide_tc_packs(p.wide_elems) &&
         GLOBAL_SPLIT_ARRIVALS + tc_groups <= p.max_globals;
}

int split_groups(int n_rows, const GatherPeers &p) {
  return (rows_per_rank(n_rows, p.world) + SPLIT_ROWS - 1) / SPLIT_ROWS;
}

bool split_fits(int tokens, int k, int n_rows, const GatherPeers &p) {
  return k / HALVES_PER_VEC <= DOWN_THREADS * DOWN_VECS &&
         (size_t)rows_per_rank(n_rows, p.world) * SPLIT_SLICES * tokens * sizeof(float) <=
             (size_t)p.wide_elems * sizeof(uint2) &&
         GLOBAL_SPLIT_ARRIVALS + split_groups(n_rows, p) <= p.max_globals;
}

template <int TOKENS>
cudaError_t launch_small(const void *xn, const void *w_down, const void *w_inject,
                         const void *w_up, float *lo, void *inject, void *out,
                         int hidden, int rank, int hc, const GatherPeers *peers, cudaStream_t s) {
  const int n_rows = rank + (w_inject != nullptr ? hc : 0);
  const size_t smem = TOKENS * rank * sizeof(float);
  if (peers != nullptr) {
    bool split = false;
    if constexpr (TOKENS >= DOWN_SPLIT_MIN_TOKENS) {
      split = split_fits(TOKENS, hc * hidden, n_rows, *peers);
      if (split) {
        hc_down_split_kernel<TOKENS><<<split_groups(n_rows, *peers) * SPLIT_SLICES, SPLIT_THREADS, 0, s>>>(
            static_cast<const __half *>(xn), static_cast<const __half *>(w_down),
            static_cast<const __half *>(w_inject), lo, static_cast<__half *>(inject),
            hc * hidden, rank, hc, n_rows, *peers);
      }
    }
    if (!split) {
      hc_down_inject_kernel<TOKENS, true><<<rows_per_rank(n_rows, peers->world), DOWN_THREADS, 0, s>>>(
          static_cast<const __half *>(xn), static_cast<const __half *>(w_down),
          static_cast<const __half *>(w_inject), lo, static_cast<__half *>(inject),
          hc * hidden, rank, hc, n_rows, *peers);
    }
    const int local = hidden / peers->world;
    const int cta_stride = up_cta_stride(local, peers->slot_elems);
    hc_up_mix_kernel<TOKENS, true><<<local / UP_J, UP_THREADS, smem, s>>>(
        static_cast<const __half *>(xn), lo, static_cast<__half *>(inject),
        static_cast<const __half *>(w_up), static_cast<__half *>(out), hidden, rank, hc, n_rows,
        cta_stride, *peers);
  } else {
    hc_down_inject_kernel<TOKENS, false><<<n_rows, DOWN_THREADS, 0, s>>>(
        static_cast<const __half *>(xn), static_cast<const __half *>(w_down),
        static_cast<const __half *>(w_inject), lo, static_cast<__half *>(inject),
        hc * hidden, rank, hc, n_rows, GatherPeers{});
    hc_up_mix_kernel<TOKENS, false><<<(hidden + UP_J - 1) / UP_J, UP_THREADS, smem, s>>>(
        static_cast<const __half *>(xn), lo, static_cast<__half *>(inject),
        static_cast<const __half *>(w_up), static_cast<__half *>(out), hidden, rank, hc, n_rows,
        0, GatherPeers{});
  }
  return cudaGetLastError();
}

cudaError_t launch_batch(const void *xn, const void *w_down, const void *w_inject,
                         const void *w_up, float *lo, void *inject, void *out,
                         int tokens, int hidden, int rank, int hc, const GatherPeers *peers,
                         cudaStream_t s) {
  const int n_rows = rank + (w_inject != nullptr ? hc : 0);
  const int k = hc * hidden;
  if (peers == nullptr) {
    const int down_grid = (n_rows + TC_DOWN_ROWS - 1) / TC_DOWN_ROWS;
    const int up_grid = (hidden + UP_J - 1) / UP_J;
    const int max_sub = tc_up_max_tokens();
    for (int t_off = 0; t_off < tokens; t_off += max_sub) {
      const int sub = min(max_sub, tokens - t_off);
      if (sub <= BATCH40_COLS) {
        hc_down_tc_40_kernel<false><<<down_grid, TC_DOWN40_THREADS, 0, s>>>(
            static_cast<const __half *>(xn), static_cast<const __half *>(w_down),
            static_cast<const __half *>(w_inject), lo, nullptr, static_cast<__half *>(inject),
            sub, t_off, k, rank, hc, n_rows, GatherPeers{});
      } else {
        hc_down_tc_kernel<false><<<down_grid, TC_DOWN_THREADS, 0, s>>>(
            static_cast<const __half *>(xn), static_cast<const __half *>(w_down),
            static_cast<const __half *>(w_inject), lo, nullptr, static_cast<__half *>(inject),
            sub, t_off, k, rank, hc, n_rows, GatherPeers{});
      }
      const size_t smem = tc_up_smem_bytes(sub);
      hc_up_tc_kernel<false, false><<<up_grid, TC_UP_THREADS, smem, s>>>(
          static_cast<const __half *>(xn), lo, nullptr, nullptr,
          static_cast<const __half *>(w_up), static_cast<__half *>(out), sub, t_off, hidden,
          rank, hc, 0, GatherPeers{});
    }
    return cudaGetLastError();
  }

  const int rows_local = rows_per_rank(n_rows, peers->world);
  const int tc_groups = (rows_local + TC_DOWN_ROWS - 1) / TC_DOWN_ROWS;
  const int local = hidden / peers->world;
  const int slot_packs = peers->slot_elems / U32_PER_VEC;
  const int max_sub = min(tc_up_max_tokens(),
                          min(wide_tc_packs(peers->wide_elems) / tc_groups, slot_packs / (local / UP_J)));
  if (max_sub <= 0) {
    return cudaErrorInvalidValue;
  }
  const bool fused_gather = GLOBAL_SPLIT_ARRIVALS + tc_groups <= GLOBAL_GATHER_CLAIMED &&
                            GLOBAL_GATHER_READY < peers->max_globals;
  float *split_sums = lo + (size_t)tokens * rank;
  __half *lo_f16 = reinterpret_cast<__half *>(split_sums);
  const int rank_padded = (rank + TC_UP_K - 1) & ~(TC_UP_K - 1);
  for (int t_off = 0; t_off < tokens; t_off += max_sub) {
    const int sub = min(max_sub, tokens - t_off);
    if (sub <= BATCH40_COLS) {
      hc_down_tc_40_kernel<true><<<tc_groups * TC_DOWN_SPLIT_SLICES, TC_DOWN40_THREADS, 0, s>>>(
          static_cast<const __half *>(xn), static_cast<const __half *>(w_down),
          static_cast<const __half *>(w_inject), lo, split_sums, static_cast<__half *>(inject),
          sub, t_off, k, rank, hc, n_rows, *peers);
    } else {
      hc_down_tc_kernel<true><<<tc_groups * TC_DOWN_SPLIT_SLICES, TC_DOWN_THREADS, 0, s>>>(
          static_cast<const __half *>(xn), static_cast<const __half *>(w_down),
          static_cast<const __half *>(w_inject), lo, split_sums, static_cast<__half *>(inject),
          sub, t_off, k, rank, hc, n_rows, *peers);
    }
    const size_t smem = tc_up_smem_bytes(sub);
    if (fused_gather) {
      hc_up_tc_kernel<true, true><<<local / UP_J, TC_UP_THREADS, smem, s>>>(
          static_cast<const __half *>(xn), lo, lo_f16, static_cast<__half *>(inject),
          static_cast<const __half *>(w_up), static_cast<__half *>(out), sub, t_off, hidden,
          rank, hc, n_rows, *peers);
    } else {
      hc_gather_lo_f16_kernel<<<GATHER_LO_CTAS, TC_UP_THREADS, 0, s>>>(
          lo, lo_f16, static_cast<__half *>(inject), sub, t_off, rank, rank_padded, hc, n_rows,
          *peers);
      hc_up_tc_kernel<true, false><<<local / UP_J, TC_UP_THREADS, smem, s>>>(
          static_cast<const __half *>(xn), nullptr, lo_f16, nullptr,
          static_cast<const __half *>(w_up), static_cast<__half *>(out), sub, t_off, hidden,
          rank, hc, n_rows, *peers);
    }
  }
  return cudaGetLastError();
}

// Coalesced 32x64 SM70 tensor-core prefill up projection + SiLU(lo/hc) + stream mix without HBM gate buffer.
__global__ void __launch_bounds__(PF_UP_THREADS, PF_UP_MIN_BLOCKS)
    hc_up_tc_prefill_kernel(const __half *__restrict__ xn,
                            const __half *__restrict__ lo_inject,
                            const __half *__restrict__ w_up,
                            __half *__restrict__ out, int tokens, int tile_base,
                            int hidden, int rank, int hc, int lo_stride) {
  __shared__ __align__(16) unsigned char pf_smem[PF_UP_SMEM_BYTES];

  const int t_off = (tile_base + static_cast<int>(blockIdx.y)) * PF_UP_T;
  const int sub_tokens = min(PF_UP_T, tokens - t_off);
  if (sub_tokens <= 0) {
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int j0 = static_cast<int>(blockIdx.x) * PF_UP_J;
  const int total_segs = (rank + PF_UP_K - 1) / PF_UP_K;
  const float inv_hc = 1.0f / static_cast<float>(hc);

  __half *w_sh = reinterpret_cast<__half *>(pf_smem);
  __half *lo_sh = w_sh + PF_UP_W_ROWS * PF_UP_PITCH;

  const auto silu_div_h = [&](__half h) -> __half {
    const float d = __half2float(__float2half_rn(__half2float(h) * inv_hc));
    return __float2half_rn(d * sigmoidf(d));
  };

  const int s = warp >> 1;
  const int j_half = (warp & 1) * WARP;
  const int quad_pair = (lane >> 2) & 3;
  const int slot = tc_slot_of(lane);
  const __half *b_base = w_sh + (s * PF_UP_J + j_half + quad_pair * UP_J + slot) * PF_UP_PITCH;

  float acc[PF_UP_ROW_BLOCKS][UP_J] = {};
  for (int seg = 0; seg < total_segs; ++seg) {
    if (seg > 0) {
      __syncthreads();
    }
    const int lo_tok = tid / PF_UP_U2_PER_K;
    const int lo_u2 = tid % PF_UP_U2_PER_K;
    const int lo_col = seg * PF_UP_K + lo_u2 * HALVES_PER_U2;
    uint2 lo_v = make_uint2(0u, 0u);
    if (lo_tok < sub_tokens && lo_col < rank) {
      const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(
          lo_inject + static_cast<size_t>(t_off + lo_tok) * lo_stride + lo_col));
      const __half *rh = reinterpret_cast<const __half *>(&raw);
      __half *dh = reinterpret_cast<__half *>(&lo_v);
#pragma unroll
      for (int k = 0; k < HALVES_PER_U2; ++k) {
        dh[k] = silu_div_h(rh[k]);
      }
    }
    *reinterpret_cast<uint2 *>(lo_sh + lo_tok * PF_UP_PITCH + lo_u2 * HALVES_PER_U2) = lo_v;

#pragma unroll 2
    for (int m = 0; m < PF_UP_W_LOADS; ++m) {
      const int wi = m * PF_UP_THREADS + tid;
      const int w_row = wi / PF_UP_U2_PER_K;
      const int w_u2 = wi % PF_UP_U2_PER_K;
      const int w_col = seg * PF_UP_K + w_u2 * HALVES_PER_U2;
      const int s_r = w_row / PF_UP_J;
      const int q_r = w_row % PF_UP_J;
      uint2 w_v = make_uint2(0u, 0u);
      if (s_r < hc && j0 + q_r < hidden && w_col < rank) {
        w_v = __ldg(reinterpret_cast<const uint2 *>(
            w_up + (static_cast<size_t>(s_r) * hidden + j0 + q_r) * rank + w_col));
      }
      *reinterpret_cast<uint2 *>(w_sh + w_row * PF_UP_PITCH + w_u2 * HALVES_PER_U2) = w_v;
    }
    __syncthreads();

    if (s < hc) {
#pragma unroll
      for (int c = 0; c < PF_UP_VECS_K; ++c) {
        const uint4 b = *reinterpret_cast<const uint4 *>(b_base + c * HALVES_PER_VEC);
#pragma unroll
        for (int rb = 0; rb < PF_UP_ROW_BLOCKS; ++rb) {
          const uint4 a = *reinterpret_cast<const uint4 *>(
              lo_sh + (rb * UP_J + slot) * PF_UP_PITCH + c * HALVES_PER_VEC);
          mma_m8n8k4(acc[rb], a.x, a.y, b.x, b.y);
          mma_m8n8k4(acc[rb], a.z, a.w, b.z, b.w);
        }
      }
    }
  }

  float *sh_sig = reinterpret_cast<float *>(pf_smem);

#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const int t_base = pass * PF_UP_HALF_T;
    __syncthreads();
    if (s < hc && t_base < sub_tokens) {
#pragma unroll
      for (int rb = 0; rb < PF_UP_PASS_ROW_BLOCKS; ++rb) {
#pragma unroll
        for (int i = 0; i < UP_J; ++i) {
          const int tok_local = rb * UP_J + tc_acc_row(lane, i);
          const int col_local = j_half + quad_pair * UP_J + tc_acc_col(lane, i);
          const float g = (pass == 0) ? acc[rb][i] : acc[PF_UP_PASS_ROW_BLOCKS + rb][i];
          sh_sig[(s * PF_UP_HALF_T + tok_local) * PF_UP_SIG_LD + col_local] = sigmoidf(g);
        }
      }
    }
    __syncthreads();

    const int out_tok_in_pass = tid / PF_UP_U2_PER_J;
    const int out_col4 = (tid % PF_UP_U2_PER_J) * HALVES_PER_U2;
    const int tok_rel = t_base + out_tok_in_pass;
    if (tok_rel < sub_tokens && j0 + out_col4 < hidden) {
      const size_t t_abs = static_cast<size_t>(t_off + tok_rel);
      float m0 = 0.0f;
      float m1 = 0.0f;
      float m2 = 0.0f;
      float m3 = 0.0f;
#pragma unroll
      for (int c = 0; c < MAX_STREAMS; ++c) {
        if (c < hc) {
          const uint2 xraw = __ldg(reinterpret_cast<const uint2 *>(
              xn + (t_abs * hc + c) * hidden + j0 + out_col4));
          const __half2 *xh = reinterpret_cast<const __half2 *>(&xraw);
          const float2 x01 = __half22float2(xh[0]);
          const float2 x23 = __half22float2(xh[1]);
          const float *sp = sh_sig + (c * PF_UP_HALF_T + out_tok_in_pass) * PF_UP_SIG_LD + out_col4;
          m0 = fmaf(x01.x, sp[0], m0);
          m1 = fmaf(x01.y, sp[1], m1);
          m2 = fmaf(x23.x, sp[2], m2);
          m3 = fmaf(x23.y, sp[3], m3);
        }
      }
      uint2 out_v;
      __half2 *oh = reinterpret_cast<__half2 *>(&out_v);
      oh[0] = __floats2half2_rn(m0 * inv_hc, m1 * inv_hc);
      oh[1] = __floats2half2_rn(m2 * inv_hc, m3 * inv_hc);
      *reinterpret_cast<uint2 *>(out + t_abs * hidden + j0 + out_col4) = out_v;
    }
  }
}

}  // namespace

extern "C" bool mistralrs_v100_hc_up_prefill_supported(int tokens, int hidden,
                                                       int rank, int hc,
                                                       int lo_stride) {
  return tokens >= 1 && hc >= 1 && hc <= MAX_STREAMS && hidden > 0 &&
         hidden % HALVES_PER_VEC == 0 && rank > 0 &&
         rank % HALVES_PER_U2 == 0 && rank <= MAX_RANK &&
         lo_stride >= rank && lo_stride % HALVES_PER_U2 == 0;
}

extern "C" int32_t mistralrs_v100_hc_up_prefill(const void *xn,
                                                const void *lo_inject,
                                                const void *w_up, void *out,
                                                int tokens, int hidden,
                                                int rank, int hc, int lo_stride,
                                                int64_t stream) {
  if (!mistralrs_v100_hc_up_prefill_supported(tokens, hidden, rank, hc,
                                              lo_stride)) {
    return cudaErrorInvalidValue;
  }
  constexpr int kMaxGridY = 65535;
  const int up_grid_x = (hidden + PF_UP_J - 1) / PF_UP_J;
  const int total_tiles = (tokens + PF_UP_T - 1) / PF_UP_T;
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  for (int tile0 = 0; tile0 < total_tiles; tile0 += kMaxGridY) {
    const int chunk = min(kMaxGridY, total_tiles - tile0);
    hc_up_tc_prefill_kernel<<<dim3(up_grid_x, chunk), PF_UP_THREADS, 0, s>>>(
        static_cast<const __half *>(xn), static_cast<const __half *>(lo_inject),
        static_cast<const __half *>(w_up), static_cast<__half *>(out), tokens,
        tile0, hidden, rank, hc, lo_stride);
  }
  return cudaGetLastError();
}

extern "C" bool mistralrs_v100_hc_mix_supported(int tokens, int hidden,
                                                int rank, int hc) {
  return tokens >= 1 && tokens <= MAX_TOKENS && hc >= 1 && hc <= MAX_STREAMS &&
         (hc * hidden) % HALVES_PER_VEC == 0 && rank % HALVES_PER_VEC == 0 &&
         rank <= MAX_RANK;
}

extern "C" int64_t mistralrs_v100_hc_mix_scratch_floats(int tokens, int rank, int hc, int world) {
  if (world <= 1) {
    return (int64_t)tokens * rank;
  }
  const int rows_local = rows_per_rank(rank + hc, world);
  const int rank_padded = (rank + TC_UP_K - 1) & ~(TC_UP_K - 1);
  const int64_t split_floats = (int64_t)rows_local * TC_DOWN_SPLIT_SLICES * tokens;
  const int64_t lo_f16_floats = ((int64_t)tokens * rank_padded + 1) / 2;
  return (int64_t)tokens * rank + (split_floats > lo_f16_floats ? split_floats : lo_f16_floats);
}

extern "C" bool mistralrs_v100_hc_combine_supported(int hidden) {
  return hidden % (WARP * HALVES_PER_VEC) == 0 &&
         hidden / HALVES_PER_VEC <= COMBINE_MAX_THREADS;
}

extern "C" bool mistralrs_v100_hc_allreduce_combine_supported(int tokens, int hc, int hidden, int world) {
  return tokens >= 1 && tokens <= MAX_TOKENS && hc >= 1 && hc <= MAX_STREAMS &&
         hidden > 0 && hidden <= AR_MAX_HIDDEN && hidden % (WARP * HALVES_PER_VEC) == 0 &&
         world >= 2 && world <= MAX_GATHER_RANKS;
}

extern "C" bool mistralrs_v100_ple_push_gather_add_supported(int n_tokens, int hc,
                                                             int hidden_local, int world) {
  if (n_tokens < 1 || hc < 1 || hidden_local <= 0 || hidden_local % HALVES_PER_VEC != 0 ||
      world < 2 || world > MAX_GATHER_RANKS) {
    return false;
  }
  const size_t n_packs = (size_t)n_tokens * hc * (hidden_local / HALVES_PER_VEC);
  return n_packs > 0 && n_packs <= PLE_AR_MAX_PACKS;
}

extern "C" int32_t mistralrs_v100_hc_combine(const void *res, const void *block_out,
                                             const void *inject, void *res_out,
                                             const float *next_weight, void *xn_out,
                                             int rows, int hc, int hidden, float eps,
                                             int64_t stream) {
  if (!mistralrs_v100_hc_combine_supported(hidden)) {
    return cudaErrorInvalidValue;
  }
  hc_combine_kernel<<<rows, hidden / HALVES_PER_VEC, 0, (cudaStream_t)stream>>>(
      static_cast<const __half *>(res), static_cast<const __half *>(block_out),
      static_cast<const __half *>(inject), static_cast<__half *>(res_out), next_weight,
      static_cast<__half *>(xn_out), hc, hidden, eps);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_hc_allreduce_combine(
    const void *res, const void *partial_out, const void *inject, void *res_out,
    const float *next_weight, void *xn_out, int tokens, int hc, int hidden, float eps,
    const uint64_t *bases, int rank, int world, int64_t stream) {
  if (!mistralrs_v100_hc_allreduce_combine_supported(tokens, hc, hidden, world)) {
    return cudaErrorInvalidValue;
  }
  PeerBases peers = {};
  for (int r = 0; r < world; ++r) {
    peers.base[r] = reinterpret_cast<char *>(bases[r]);
  }
  if (world <= AR_SMALL_WORLD) {
    hc_allreduce_combine_kernel<AR_SMALL_WORLD, AR_MIN_BLOCKS_SMALL_WORLD>
        <<<tokens, hidden / HALVES_PER_VEC, 0, (cudaStream_t)stream>>>(
            static_cast<const __half *>(res), static_cast<const __half *>(partial_out),
            static_cast<const __half *>(inject), static_cast<__half *>(res_out), next_weight,
            static_cast<__half *>(xn_out), hc, hidden, eps, peers, peers.base[rank], rank, world);
  } else {
    hc_allreduce_combine_kernel<MAX_GATHER_RANKS, 0>
        <<<tokens, hidden / HALVES_PER_VEC, 0, (cudaStream_t)stream>>>(
            static_cast<const __half *>(res), static_cast<const __half *>(partial_out),
            static_cast<const __half *>(inject), static_cast<__half *>(res_out), next_weight,
            static_cast<__half *>(xn_out), hc, hidden, eps, peers, peers.base[rank], rank, world);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_ple_push_gather_add(const void *residual,
                                                      const void *local_out, void *out,
                                                      int n_tokens, int hc, int hidden_local,
                                                      const uint64_t *bases, int rank,
                                                      int world, int64_t stream) {
  if (!mistralrs_v100_ple_push_gather_add_supported(n_tokens, hc, hidden_local, world)) {
    return cudaErrorInvalidValue;
  }
  PeerBases peers = {};
  for (int r = 0; r < world; ++r) {
    peers.base[r] = reinterpret_cast<char *>(bases[r]);
  }
  const int vecs_per_stream = hidden_local / HALVES_PER_VEC;
  const int n_packs = n_tokens * hc * vecs_per_stream;
  const int grid = (n_packs + AR_PUSH_THREADS - 1) / AR_PUSH_THREADS;
  ple_push_gather_add_kernel<<<grid, AR_PUSH_THREADS, 0, (cudaStream_t)stream>>>(
      static_cast<const uint4 *>(residual), static_cast<const uint4 *>(local_out),
      static_cast<uint4 *>(out), n_packs, vecs_per_stream, peers, peers.base[rank], rank, world);
  return cudaGetLastError();
}

extern "C" bool mistralrs_v100_hc_mix_push_supported(int tokens, int hidden, int n_rows,
                                                     const GatherPeers *peers) {
  return push_fits(tokens, hidden, n_rows, *peers);
}

extern "C" int32_t mistralrs_v100_hc_mix(const void *xn, const void *w_down,
                                         const void *w_inject, const void *w_up,
                                         float *lo, void *inject, void *out,
                                         int tokens, int hidden, int rank,
                                         int hc, const GatherPeers *peers,
                                         int64_t stream) {
  if (!mistralrs_v100_hc_mix_supported(tokens, hidden, rank, hc)) {
    return cudaErrorInvalidValue;
  }
  const int n_rows = rank + (w_inject != nullptr ? hc : 0);
  if (peers != nullptr && !push_fits(tokens, hidden, n_rows, *peers)) {
    return cudaErrorInvalidValue;
  }
  const bool use_small = tokens <= SMALL_MAX_TOKENS &&
                         (peers == nullptr ||
                          (tokens * (hidden / peers->world) <= peers->slot_elems &&
                           tokens * rows_per_rank(n_rows, peers->world) <= peers->wide_elems));
  if (use_small) {
    switch (tokens) {
#define V100_HC_TOKENS(T)                                                     \
  case T:                                                                     \
    return launch_small<T>(xn, w_down, w_inject, w_up, lo, inject, out,       \
                           hidden, rank, hc, peers, (cudaStream_t)stream);
      V100_HC_TOKENS(1)
      V100_HC_TOKENS(2)
      V100_HC_TOKENS(3)
      V100_HC_TOKENS(4)
      V100_HC_TOKENS(5)
      V100_HC_TOKENS(6)
      V100_HC_TOKENS(7)
      V100_HC_TOKENS(8)
#undef V100_HC_TOKENS
      default:
        break;
    }
  }
  return launch_batch(xn, w_down, w_inject, w_up, lo, inject, out, tokens, hidden, rank, hc, peers,
                      (cudaStream_t)stream);
}
