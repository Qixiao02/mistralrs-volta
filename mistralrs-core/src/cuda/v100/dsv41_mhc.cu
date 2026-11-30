// DeepSeek-V4.1 on SM70: the fused mHC boundary (residual update, mixes, hc_pre and RMSNorm in one launch), the
// sqrt(softplus) top-6 router and the Engram hash and gate.
//
// The file is built both with the core crate's --use_fast_math and without it, so every operation whose rounding
// matters is spelled with an explicit IEEE intrinsic and exp is a local routine; results are identical in both builds.

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../../v100/dsv41_mhc.h"

namespace {

constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int WARP = 32;
constexpr int BLOCK_THREADS = 256;
constexpr int BLOCK_WARPS = BLOCK_THREADS / WARP;

constexpr int HC_STREAMS = 4;
constexpr int STATE_FLOATS = 24;
constexpr int POST_OFFSET = 4;
constexpr int COMB_OFFSET = 8;
constexpr int COMB_DIM = 4;
// Hidden slice of one block, as 16 float4 slots per stream.
constexpr int SPLIT_D = 64;
constexpr int SLOT_VEC = 4;
constexpr int SLOTS_PER_STREAM = SPLIT_D / SLOT_VEC;
constexpr int SLOTS = HC_STREAMS * SLOTS_PER_STREAM;
constexpr int ROWS_PER_WARP = STATE_FLOATS / BLOCK_WARPS;
constexpr int TILE_TOKENS = 8;
// Per (token, split) partial row: 24 dot products, then the two sums of squares.
constexpr int PARTIAL_STRIDE = 32;
constexpr int PARTIAL_SUMSQ_H = STATE_FLOATS;
constexpr int PARTIAL_SUMSQ_X = STATE_FLOATS + 1;
// The splits are summed as REDUCE_GROUPS groups of consecutive splits (each in order), then as a fixed tree of groups.
constexpr int REDUCE_GROUPS = 8;
constexpr int MAX_SPLITS = 80;
constexpr int MAX_GROUP_LEN = (MAX_SPLITS + REDUCE_GROUPS - 1) / REDUCE_GROUPS;
constexpr int MAX_HIDDEN = SPLIT_D * MAX_SPLITS;
constexpr int MIN_BLOCKS_PER_SM = 2;
// Per tile: one 64-bit arrival counter that only counts up.
constexpr int COUNTER_WORDS = 2;
constexpr unsigned int BARRIER_POLL_NS = 20;
// Optional per-block timeline: cycles since entry at each point, TRACE_POINTS words per block.
constexpr int TRACE_POINTS = 12;
constexpr int TRACE_SPLIT = 0;
constexpr int TRACE_TILE = 1;
constexpr int TRACE_DOT = 2;
constexpr int TRACE_ARRIVED = 3;
constexpr int TRACE_REDUCED = 4;
constexpr int TRACE_DONE = 5;
constexpr int TRACE_RSTD = 6;
constexpr int TRACE_ISSUED = 7;
constexpr int TRACE_LOADED = 8;
constexpr int TRACE_SUMMED = 9;
constexpr int TRACE_POLLED = 10;
constexpr int TAIL_AUTO = 0;
constexpr int TAIL_LAST_BLOCK = 1;
constexpr int TAIL_BARRIER = 2;

constexpr int MODE_FULL = 0;
constexpr int MODE_MIX_ONLY = 1;
constexpr int MODE_FINAL = 2;
constexpr int OUT_F16 = 0;
constexpr int OUT_F32 = 1;
constexpr int PRE_STATE = 0;
constexpr int PRE_IDENTITY = 1;
constexpr int PRE_ACTIVATED = 2;

static_assert(MODE_FULL == DSV41_HC_FULL && MODE_MIX_ONLY == DSV41_HC_MIX_ONLY && MODE_FINAL == DSV41_HC_FINAL);
static_assert(OUT_F16 == DSV41_OUT_F16 && OUT_F32 == DSV41_OUT_F32);
static_assert(PRE_STATE == DSV41_PRE_STATE && PRE_IDENTITY == DSV41_PRE_IDENTITY && PRE_ACTIVATED == DSV41_PRE_ACTIVATED);
static_assert(TAIL_AUTO == DSV41_TAIL_AUTO && TAIL_LAST_BLOCK == DSV41_TAIL_LAST_BLOCK &&
              TAIL_BARRIER == DSV41_TAIL_BARRIER);

constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2_HI = 0.693145751953125f;
constexpr float LN2_LO = 1.428606765330187e-06f;
constexpr float EXP_MIN_ARG = -87.0f;
constexpr float EXP_MAX_ARG = 88.0f;
constexpr int F32_MANTISSA_BITS = 23;
constexpr float SOFTPLUS_LINEAR_ABOVE = 20.0f;

__device__ __forceinline__ float fmul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float fadd(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float ffma(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ float fdiv(float a, float b) { return __fdiv_rn(a, b); }
__device__ __forceinline__ float rsqrt_ieee(float v) { return __fdiv_rn(1.0f, __fsqrt_rn(v)); }

__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// exp with the argument reduced by the exact multiples of ln2 first, so the error is about 2 ulp over the whole range.
__device__ __forceinline__ float exp_f32(float x) {
  x = fminf(fmaxf(x, EXP_MIN_ARG), EXP_MAX_ARG);
  const float n = rintf(fmul(x, LOG2E));
  float f = ffma(n, -LN2_HI, x);
  f = ffma(n, -LN2_LO, f);
  const float p = ex2_approx(fmul(f, LOG2E));
  return __int_as_float(__float_as_int(p) + (int)n * (1 << F32_MANTISSA_BITS));
}

__device__ __forceinline__ float sigmoid_f32(float z) {
  return fdiv(1.0f, fadd(1.0f, exp_f32(-z)));
}

// softplus as torch computes it: linear above the threshold.
__device__ __forceinline__ float softplus_f32(float l) {
  return l > SOFTPLUS_LINEAR_ABOVE ? l : log1pf(exp_f32(l));
}

__device__ __forceinline__ float shfl_xor(float v, int mask) {
  return __shfl_xor_sync(FULL_MASK, v, mask);
}

__device__ __forceinline__ unsigned long long load_volatile(const unsigned long long *p) {
  return *reinterpret_cast<const volatile unsigned long long *>(p);
}

// One token's 24 logits to pre | post | comb in one thread. The 4x4 Sinkhorn matrix stays in registers, so a row or
// column normalization is a short add tree and one reciprocal instead of shuffles and divisions.
__device__ __forceinline__ void split_token(const float (&z)[STATE_FLOATS], float *coef, float hc_eps, int iters) {
  float c[COMB_DIM][COMB_DIM];
#pragma unroll
  for (int j = 0; j < COMB_DIM; ++j) {
    coef[j] = fadd(sigmoid_f32(z[j]), hc_eps);
    coef[POST_OFFSET + j] = fmul(2.0f, sigmoid_f32(z[POST_OFFSET + j]));
    const float *row = z + COMB_OFFSET + COMB_DIM * j;
    const float m = fmaxf(fmaxf(row[0], row[1]), fmaxf(row[2], row[3]));
    float e[COMB_DIM];
#pragma unroll
    for (int k = 0; k < COMB_DIM; ++k) {
      e[k] = exp_f32(row[k] - m);
    }
    const float r = rcp_approx(fadd(fadd(e[0], e[1]), fadd(e[2], e[3])));
#pragma unroll
    for (int k = 0; k < COMB_DIM; ++k) {
      c[j][k] = fadd(fmul(e[k], r), hc_eps);
    }
  }
  const auto col_normalize = [&]() {
#pragma unroll
    for (int k = 0; k < COMB_DIM; ++k) {
      const float r = rcp_approx(fadd(fadd(fadd(c[0][k], c[1][k]), fadd(c[2][k], c[3][k])), hc_eps));
#pragma unroll
      for (int j = 0; j < COMB_DIM; ++j) {
        c[j][k] = fmul(c[j][k], r);
      }
    }
  };
  col_normalize();
#pragma unroll 2
  for (int it = 1; it < iters; ++it) {
#pragma unroll
    for (int j = 0; j < COMB_DIM; ++j) {
      const float r = rcp_approx(fadd(fadd(fadd(c[j][0], c[j][1]), fadd(c[j][2], c[j][3])), hc_eps));
#pragma unroll
      for (int k = 0; k < COMB_DIM; ++k) {
        c[j][k] = fmul(c[j][k], r);
      }
    }
    col_normalize();
  }
#pragma unroll
  for (int j = 0; j < COMB_DIM; ++j) {
#pragma unroll
    for (int k = 0; k < COMB_DIM; ++k) {
      coef[COMB_OFFSET + COMB_DIM * j + k] = c[j][k];
    }
  }
}

__device__ __forceinline__ void load_logits(const float *row, float (&z)[STATE_FLOATS]) {
#pragma unroll
  for (int i = 0; i < STATE_FLOATS / 4; ++i) {
    const float4 v = reinterpret_cast<const float4 *>(row)[i];
    z[4 * i] = v.x;
    z[4 * i + 1] = v.y;
    z[4 * i + 2] = v.z;
    z[4 * i + 3] = v.w;
  }
}

__device__ __forceinline__ float4 load_out4(const float *p) {
  return *reinterpret_cast<const float4 *>(p);
}

__device__ __forceinline__ float4 load_out4(const __half *p) {
  const uint2 raw = *reinterpret_cast<const uint2 *>(p);
  const float2 lo = __half22float2(*reinterpret_cast<const __half2 *>(&raw.x));
  const float2 hi = __half22float2(*reinterpret_cast<const __half2 *>(&raw.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

// Halves a lane-distributed vector: N values in, N/2 out. A lane keeps one half and trades the other with its xor N/2
// partner, so both partners add the same pairs (addition commutes bit for bit).
template <int N>
__device__ __forceinline__ void halve(const float (&in)[N], float (&out)[N / 2], int lane) {
  constexpr int MASK = N / 2;
  const bool hi = (lane & MASK) != 0;
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    const float keep = hi ? in[i + N / 2] : in[i];
    const float send = hi ? in[i] : in[i + N / 2];
    out[i] = fadd(keep, shfl_xor(send, MASK));
  }
}

// Sum over the 32 lanes with the xor tree 16, 8, 4, 2, 1, scattered: lane l ends with element l of the summed vector.
__device__ __forceinline__ float reduce_scatter32(const float (&v)[WARP], int lane) {
  float a[16], b[8], c[4], d[2], e[1];
  halve<32>(v, a, lane);
  halve<16>(a, b, lane);
  halve<8>(b, c, lane);
  halve<4>(c, d, lane);
  halve<2>(d, e, lane);
  return e[0];
}

__device__ __forceinline__ float warp_sum_xor(float v, int first_mask) {
#pragma unroll
  for (int mask = first_mask; mask > 0; mask >>= 1) {
    v = fadd(v, shfl_xor(v, mask));
  }
  return v;
}

// The tree over the REDUCE_GROUPS group sums.
__device__ __forceinline__ float group_tree(const float (&v)[REDUCE_GROUPS]) {
  return fadd(fadd(fadd(v[0], v[1]), fadd(v[2], v[3])), fadd(fadd(v[4], v[5]), fadd(v[6], v[7])));
}

struct BoundaryArgs {
  const float *h_prev;
  float *h_new;
  const void *out;
  float *state;
  void *x;
  const float *hc_fn;
  const float *hc_scale;
  const float *hc_base;
  const float *norm_weight;
  float *partials;
  unsigned int *counters;
  float *x_raw;
  int tokens;
  int hidden;
  int pre_source;
  int sinkhorn_iters;
  float norm_eps;
  float hc_eps;
  unsigned int *trace;
};

// Block = (64-wide hidden slice, tile of TT tokens): phase A forms h', phase B takes the split-K dots, then the blocks
// of the tile reduce them in a fixed order, so a token's bits do not depend on its batch. With BARRIER every block
// waits for the whole tile and normalizes its own slice of x; without it the last block to finish does all of x.
template <int TT, int MODE, typename OutT, bool BARRIER>
__global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS_PER_SM) hc_boundary_kernel(const BoundaryArgs a) {
  constexpr bool UPDATE = MODE != MODE_MIX_ONLY;
  constexpr bool MIX = MODE != MODE_FINAL;
  constexpr int GROUPS = BLOCK_THREADS / SLOTS;
  constexpr int A_TOKENS = (TT + GROUPS - 1) / GROUPS;
  // Tokens whose partial rows the completing block loads together; more would spill at 128 registers.
  constexpr int TAIL_TOKENS = TT < 4 ? TT : 4;
  const long long entry = clock64();
  const int hidden = a.hidden;
  const int splits = hidden / SPLIT_D;
  const int tile = blockIdx.x / splits;
  const int split = blockIdx.x - tile * splits;
  const int d0 = split * SPLIT_D;
  const int t0 = tile * TT;
  const int n_tok = min(TT, a.tokens - t0);
  const int tid = threadIdx.x;
  const int lane = tid & (WARP - 1);
  const int warp = tid / WARP;
  const int group_len = (splits + REDUCE_GROUPS - 1) / REDUCE_GROUPS;
  const size_t stream_stride = hidden;
  const size_t token_stride = (size_t)HC_STREAMS * hidden;
  auto stamp = [&](int point) {
    if (a.trace != nullptr && tid == 0) {
      a.trace[blockIdx.x * TRACE_POINTS + point] = (unsigned int)(clock64() - entry);
    }
  };

  __shared__ __align__(16) float tile_h[TT][HC_STREAMS][SPLIT_D];
  __shared__ float coef[TT][STATE_FLOATS];
  __shared__ float rstd_s[TT];
  __shared__ float red[TT][REDUCE_GROUPS][PARTIAL_STRIDE];
  __shared__ int last_s;
  __shared__ float4 xs[BARRIER ? TT : 1][SLOTS_PER_STREAM];
  unsigned long long *const arrivals = reinterpret_cast<unsigned long long *>(a.counters) + tile;

  const int kp = lane / SLOTS_PER_STREAM;
  const int d4 = lane % SLOTS_PER_STREAM;
  float4 fnv[MIX ? ROWS_PER_WARP : 1][2];
  if constexpr (MIX) {
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int row = warp * ROWS_PER_WARP + r;
        fnv[r][j] = __ldg(reinterpret_cast<const float4 *>(a.hc_fn + (size_t)row * HC_STREAMS * hidden +
                                                           (2 * kp + j) * stream_stride + d0) +
                          d4);
      }
    }
  }

  const int slot = tid % SLOTS;
  const int group = tid / SLOTS;
  const int sk = slot / SLOTS_PER_STREAM;
  const int sd4 = slot % SLOTS_PER_STREAM;
  float4 prev[A_TOKENS][UPDATE ? HC_STREAMS : 1];
  float4 outv[A_TOKENS];
#pragma unroll
  for (int i = 0; i < A_TOKENS; ++i) {
    const int t = group + GROUPS * i;
    if (t < n_tok) {
      const float *base = a.h_prev + (size_t)(t0 + t) * token_stride + d0 + SLOT_VEC * sd4;
      if constexpr (UPDATE) {
#pragma unroll
        for (int j = 0; j < HC_STREAMS; ++j) {
          prev[i][j] = *reinterpret_cast<const float4 *>(base + j * stream_stride);
        }
        outv[i] = load_out4(static_cast<const OutT *>(a.out) + (size_t)(t0 + t) * hidden + d0 + SLOT_VEC * sd4);
      } else {
        prev[i][0] = *reinterpret_cast<const float4 *>(base + sk * stream_stride);
      }
    }
  }

  stamp(TRACE_ISSUED);
  if (warp == 0 && lane < n_tok) {
    const float *z_row = a.state + (size_t)(t0 + lane) * STATE_FLOATS;
    if constexpr (UPDATE) {
      float z[STATE_FLOATS];
      load_logits(z_row, z);
      split_token(z, coef[lane], a.hc_eps, a.sinkhorn_iters);
    } else if (a.pre_source == PRE_IDENTITY) {
      coef[lane][0] = 1.0f;
      coef[lane][1] = 0.0f;
      coef[lane][2] = 0.0f;
      coef[lane][3] = 0.0f;
    } else if (a.pre_source == PRE_ACTIVATED) {
      const float4 v = *reinterpret_cast<const float4 *>(static_cast<const float *>(a.out) + (size_t)(t0 + lane) * HC_STREAMS);
      coef[lane][0] = v.x;
      coef[lane][1] = v.y;
      coef[lane][2] = v.z;
      coef[lane][3] = v.w;
    } else {
      const float4 v = *reinterpret_cast<const float4 *>(z_row);
      coef[lane][0] = fadd(sigmoid_f32(v.x), a.hc_eps);
      coef[lane][1] = fadd(sigmoid_f32(v.y), a.hc_eps);
      coef[lane][2] = fadd(sigmoid_f32(v.z), a.hc_eps);
      coef[lane][3] = fadd(sigmoid_f32(v.w), a.hc_eps);
    }
  }
  __syncthreads();
  stamp(TRACE_SPLIT);

#pragma unroll
  for (int i = 0; i < A_TOKENS; ++i) {
    const int t = group + GROUPS * i;
    if (t < n_tok) {
      float4 y;
      if constexpr (UPDATE) {
        const float *cb = coef[t];
        const float post = cb[POST_OFFSET + sk];
        const float c0 = cb[COMB_OFFSET + sk];
        const float c1 = cb[COMB_OFFSET + COMB_DIM + sk];
        const float c2 = cb[COMB_OFFSET + 2 * COMB_DIM + sk];
        const float c3 = cb[COMB_OFFSET + 3 * COMB_DIM + sk];
        y.x = fmul(c0, prev[i][0].x);
        y.y = fmul(c0, prev[i][0].y);
        y.z = fmul(c0, prev[i][0].z);
        y.w = fmul(c0, prev[i][0].w);
        y.x = ffma(c1, prev[i][1].x, y.x);
        y.y = ffma(c1, prev[i][1].y, y.y);
        y.z = ffma(c1, prev[i][1].z, y.z);
        y.w = ffma(c1, prev[i][1].w, y.w);
        y.x = ffma(c2, prev[i][2].x, y.x);
        y.y = ffma(c2, prev[i][2].y, y.y);
        y.z = ffma(c2, prev[i][2].z, y.z);
        y.w = ffma(c2, prev[i][2].w, y.w);
        y.x = ffma(c3, prev[i][3].x, y.x);
        y.y = ffma(c3, prev[i][3].y, y.y);
        y.z = ffma(c3, prev[i][3].z, y.z);
        y.w = ffma(c3, prev[i][3].w, y.w);
        y.x = ffma(post, outv[i].x, y.x);
        y.y = ffma(post, outv[i].y, y.y);
        y.z = ffma(post, outv[i].z, y.z);
        y.w = ffma(post, outv[i].w, y.w);
      } else {
        y = prev[i][0];
      }
      *reinterpret_cast<float4 *>(&tile_h[t][sk][SLOT_VEC * sd4]) = y;
    }
  }
  __syncthreads();
  stamp(TRACE_TILE);

  if constexpr (UPDATE) {
    for (int i = tid; i < n_tok * SLOTS; i += BLOCK_THREADS) {
      const int t = i / SLOTS;
      const int s = i % SLOTS;
      const int k = s / SLOTS_PER_STREAM;
      const int q = s % SLOTS_PER_STREAM;
      *reinterpret_cast<float4 *>(a.h_new + (size_t)(t0 + t) * token_stride + k * stream_stride + d0 +
                                  SLOT_VEC * q) =
          *reinterpret_cast<const float4 *>(&tile_h[t][k][SLOT_VEC * q]);
    }
  }

  float *const part_base = a.partials + ((size_t)t0 * splits + split) * PARTIAL_STRIDE;
  if constexpr (MIX) {
    float v[WARP];
#pragma unroll
    for (int i = 0; i < WARP; ++i) {
      v[i] = 0.0f;
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
      if (t < n_tok) {
        const float4 h0 = *reinterpret_cast<const float4 *>(&tile_h[t][2 * kp][SLOT_VEC * d4]);
        const float4 h1 = *reinterpret_cast<const float4 *>(&tile_h[t][2 * kp + 1][SLOT_VEC * d4]);
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
          float p = fmul(fnv[r][0].x, h0.x);
          p = ffma(fnv[r][0].y, h0.y, p);
          p = ffma(fnv[r][0].z, h0.z, p);
          p = ffma(fnv[r][0].w, h0.w, p);
          p = ffma(fnv[r][1].x, h1.x, p);
          p = ffma(fnv[r][1].y, h1.y, p);
          p = ffma(fnv[r][1].z, h1.z, p);
          p = ffma(fnv[r][1].w, h1.w, p);
          v[t * ROWS_PER_WARP + r] = p;
        }
      }
    }
    const float sum = reduce_scatter32(v, lane);
    const int t = lane / ROWS_PER_WARP;
    if (t < n_tok) {
      part_base[(size_t)t * splits * PARTIAL_STRIDE + warp * ROWS_PER_WARP + lane % ROWS_PER_WARP] = sum;
    }
  }

  if (warp < n_tok) {
    const int t = warp;
    const int half_id = lane / SLOTS_PER_STREAM;
    const float4 h0 = *reinterpret_cast<const float4 *>(&tile_h[t][2 * half_id][SLOT_VEC * d4]);
    const float4 h1 = *reinterpret_cast<const float4 *>(&tile_h[t][2 * half_id + 1][SLOT_VEC * d4]);
    const float p0 = coef[t][2 * half_id];
    const float p1 = coef[t][2 * half_id + 1];
    float4 pair;
    pair.x = ffma(p1, h1.x, fmul(p0, h0.x));
    pair.y = ffma(p1, h1.y, fmul(p0, h0.y));
    pair.z = ffma(p1, h1.z, fmul(p0, h0.z));
    pair.w = ffma(p1, h1.w, fmul(p0, h0.w));
    float4 x;
    x.x = fadd(pair.x, shfl_xor(pair.x, SLOTS_PER_STREAM));
    x.y = fadd(pair.y, shfl_xor(pair.y, SLOTS_PER_STREAM));
    x.z = fadd(pair.z, shfl_xor(pair.z, SLOTS_PER_STREAM));
    x.w = fadd(pair.w, shfl_xor(pair.w, SLOTS_PER_STREAM));
    if (half_id == 0) {
      if constexpr (BARRIER) {
        xs[t][d4] = x;
      } else {
        *reinterpret_cast<float4 *>(a.x_raw + (size_t)(t0 + t) * hidden + d0 + SLOT_VEC * d4) = x;
      }
    }
    float sx = ffma(x.w, x.w, ffma(x.z, x.z, ffma(x.y, x.y, fmul(x.x, x.x))));
    sx = warp_sum_xor(sx, SLOTS_PER_STREAM / 2);
    float *const row = part_base + (size_t)t * splits * PARTIAL_STRIDE;
    if (lane == 0) {
      row[PARTIAL_SUMSQ_X] = sx;
    }
    if constexpr (MIX) {
      float sh = fmul(h0.x, h0.x);
      sh = ffma(h0.y, h0.y, sh);
      sh = ffma(h0.z, h0.z, sh);
      sh = ffma(h0.w, h0.w, sh);
      sh = ffma(h1.x, h1.x, sh);
      sh = ffma(h1.y, h1.y, sh);
      sh = ffma(h1.z, h1.z, sh);
      sh = ffma(h1.w, h1.w, sh);
      sh = warp_sum_xor(sh, WARP / 2);
      if (lane == 0) {
        row[PARTIAL_SUMSQ_H] = sh;
      }
    }
  }

  stamp(TRACE_DOT);
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const unsigned long long ticket = atomicAdd(arrivals, 1ull);
    const unsigned long long n = splits;
    last_s = ticket % n == n - 1;
    if constexpr (BARRIER) {
      const unsigned long long target = ticket - ticket % n + n;
      stamp(TRACE_POLLED);
      while (load_volatile(arrivals) < target) {
        __nanosleep(BARRIER_POLL_NS);
      }
    }
    if (BARRIER || last_s) {
      __threadfence();
    }
  }
  __syncthreads();
  stamp(TRACE_ARRIVED);
  if constexpr (!BARRIER) {
    if (!last_s) {
      stamp(TRACE_DONE);
      return;
    }
  }

  if constexpr (BARRIER) {
    if (warp < n_tok && lane < REDUCE_GROUPS) {
      const float *col = a.partials + ((size_t)(t0 + warp) * splits) * PARTIAL_STRIDE + PARTIAL_SUMSQ_X;
      float p[MAX_GROUP_LEN];
#pragma unroll
      for (int k = 0; k < MAX_GROUP_LEN; ++k) {
        const int s = lane * group_len + k;
        p[k] = k < group_len && s < splits ? __ldcg(col + (size_t)s * PARTIAL_STRIDE) : 0.0f;
      }
      float acc = 0.0f;
#pragma unroll
      for (int k = 0; k < MAX_GROUP_LEN; ++k) {
        acc = k < group_len && lane * group_len + k < splits ? fadd(acc, p[k]) : acc;
      }
      stamp(TRACE_LOADED);
      acc = fadd(acc, __shfl_xor_sync(0xffu, acc, 1));
      acc = fadd(acc, __shfl_xor_sync(0xffu, acc, 2));
      acc = fadd(acc, __shfl_xor_sync(0xffu, acc, 4));
      stamp(TRACE_SUMMED);
      if (lane == 0) {
        rstd_s[warp] = rsqrt_ieee(fadd(fdiv(acc, (float)hidden), a.norm_eps));
      }
    }
    __syncthreads();
    stamp(TRACE_RSTD);
    for (int i = tid; i < n_tok * SLOTS_PER_STREAM; i += BLOCK_THREADS) {
      const int t = i / SLOTS_PER_STREAM;
      const int q = i % SLOTS_PER_STREAM;
      const float4 v = xs[t][q];
      const float4 w = __ldg(reinterpret_cast<const float4 *>(a.norm_weight) + d0 / SLOT_VEC + q);
      const float r = rstd_s[t];
      const __half2 lo = __floats2half2_rn(fmul(fmul(v.x, r), w.x), fmul(fmul(v.y, r), w.y));
      const __half2 hi = __floats2half2_rn(fmul(fmul(v.z, r), w.z), fmul(fmul(v.w, r), w.w));
      uint2 packed;
      packed.x = *reinterpret_cast<const unsigned int *>(&lo);
      packed.y = *reinterpret_cast<const unsigned int *>(&hi);
      reinterpret_cast<uint2 *>(static_cast<__half *>(a.x) + (size_t)(t0 + t) * hidden + d0)[q] = packed;
    }
    if (!last_s) {
      stamp(TRACE_DONE);
      return;
    }
  }

  // The block that completes the tile reduces every column: warp g sums group g of the splits, lane = column.
#pragma unroll 1
  for (int tb = 0; tb < TT; tb += TAIL_TOKENS) {
    float p[TAIL_TOKENS][MAX_GROUP_LEN];
#pragma unroll
    for (int ti = 0; ti < TAIL_TOKENS; ++ti) {
#pragma unroll
      for (int k = 0; k < MAX_GROUP_LEN; ++k) {
        const int s = warp * group_len + k;
        p[ti][k] = tb + ti < n_tok && k < group_len && s < splits
                       ? __ldcg(a.partials + ((size_t)(t0 + tb + ti) * splits + s) * PARTIAL_STRIDE + lane)
                       : 0.0f;
      }
    }
#pragma unroll
    for (int ti = 0; ti < TAIL_TOKENS; ++ti) {
      float acc = 0.0f;
#pragma unroll
      for (int k = 0; k < MAX_GROUP_LEN; ++k) {
        acc = k < group_len && warp * group_len + k < splits ? fadd(acc, p[ti][k]) : acc;
      }
      if (tb + ti < TT) {
        red[tb + ti][warp][lane] = acc;
      }
    }
  }
  __syncthreads();
  if (warp < n_tok) {
    const int t = warp;
    float v[REDUCE_GROUPS];
#pragma unroll
    for (int g = 0; g < REDUCE_GROUPS; ++g) {
      v[g] = red[t][g][lane];
    }
    const float total = group_tree(v);
    stamp(TRACE_REDUCED);
    if constexpr (MIX) {
      const float sh = __shfl_sync(FULL_MASK, total, PARTIAL_SUMSQ_H);
      const float rs = rsqrt_ieee(fadd(fdiv(sh, (float)(HC_STREAMS * hidden)), a.norm_eps));
      if (lane < STATE_FLOATS) {
        const float scale = a.hc_scale[lane < POST_OFFSET ? 0 : (lane < COMB_OFFSET ? 1 : 2)];
        a.state[(size_t)(t0 + t) * STATE_FLOATS + lane] = ffma(fmul(total, rs), scale, a.hc_base[lane]);
      }
    }
    if constexpr (!BARRIER) {
      const float sx = __shfl_sync(FULL_MASK, total, PARTIAL_SUMSQ_X);
      if (lane == 0) {
        rstd_s[t] = rsqrt_ieee(fadd(fdiv(sx, (float)hidden), a.norm_eps));
      }
    }
  }

  if constexpr (!BARRIER) {
    __syncthreads();
    const int vec_per_token = hidden / SLOT_VEC;
    for (int q = tid; q < vec_per_token; q += BLOCK_THREADS) {
      const float4 w = __ldg(reinterpret_cast<const float4 *>(a.norm_weight) + q);
      float4 v[TT];
#pragma unroll
      for (int t = 0; t < TT; ++t) {
        if (t < n_tok) {
          v[t] = __ldcg(reinterpret_cast<const float4 *>(a.x_raw + (size_t)(t0 + t) * hidden) + q);
        }
      }
#pragma unroll
      for (int t = 0; t < TT; ++t) {
        if (t < n_tok) {
          const float r = rstd_s[t];
          const __half2 lo = __floats2half2_rn(fmul(fmul(v[t].x, r), w.x), fmul(fmul(v[t].y, r), w.y));
          const __half2 hi = __floats2half2_rn(fmul(fmul(v[t].z, r), w.z), fmul(fmul(v[t].w, r), w.w));
          uint2 packed;
          packed.x = *reinterpret_cast<const unsigned int *>(&lo);
          packed.y = *reinterpret_cast<const unsigned int *>(&hi);
          reinterpret_cast<uint2 *>(static_cast<__half *>(a.x) + (size_t)(t0 + t) * hidden)[q] = packed;
        }
      }
    }
  }
  stamp(TRACE_DONE);
}

// h' = post*out + comb^T h for one token per grid row, the coefficients split from the token's mix state.
template <typename OutT>
__global__ void __launch_bounds__(BLOCK_THREADS) hc_update_kernel(const float *h_prev, float *h_new,
                                                                  const OutT *out, const float *state, int hidden,
                                                                  float hc_eps, int iters) {
  const int t = blockIdx.y;
  const int q = blockIdx.x * BLOCK_THREADS + threadIdx.x;
  const bool active = q < hidden / SLOT_VEC;
  const size_t token_stride = (size_t)HC_STREAMS * hidden;
  float4 prev[HC_STREAMS];
  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
  if (active) {
#pragma unroll
    for (int j = 0; j < HC_STREAMS; ++j) {
      prev[j] = *reinterpret_cast<const float4 *>(h_prev + (size_t)t * token_stride + (size_t)j * hidden +
                                                  SLOT_VEC * q);
    }
    o = load_out4(out + (size_t)t * hidden + SLOT_VEC * q);
  }
  __shared__ float coef[STATE_FLOATS];
  if (threadIdx.x == 0) {
    float z[STATE_FLOATS];
    load_logits(state + (size_t)t * STATE_FLOATS, z);
    split_token(z, coef, hc_eps, iters);
  }
  __syncthreads();
  if (!active) {
    return;
  }
#pragma unroll
  for (int k = 0; k < HC_STREAMS; ++k) {
    const float post = coef[POST_OFFSET + k];
    float4 y;
    y.x = fmul(coef[COMB_OFFSET + k], prev[0].x);
    y.y = fmul(coef[COMB_OFFSET + k], prev[0].y);
    y.z = fmul(coef[COMB_OFFSET + k], prev[0].z);
    y.w = fmul(coef[COMB_OFFSET + k], prev[0].w);
#pragma unroll
    for (int j = 1; j < HC_STREAMS; ++j) {
      const float c = coef[COMB_OFFSET + j * COMB_DIM + k];
      y.x = ffma(c, prev[j].x, y.x);
      y.y = ffma(c, prev[j].y, y.y);
      y.z = ffma(c, prev[j].z, y.z);
      y.w = ffma(c, prev[j].w, y.w);
    }
    y.x = ffma(post, o.x, y.x);
    y.y = ffma(post, o.y, y.y);
    y.z = ffma(post, o.z, y.z);
    y.w = ffma(post, o.w, y.w);
    *reinterpret_cast<float4 *>(h_new + (size_t)t * token_stride + (size_t)k * hidden + SLOT_VEC * q) = y;
  }
}

__global__ void __launch_bounds__(WARP) hc_state_split_kernel(const float *state, float *coef, int tokens,
                                                              float hc_eps, int iters) {
  const int t = blockIdx.x * WARP + threadIdx.x;
  if (t >= tokens) {
    return;
  }
  float z[STATE_FLOATS];
  load_logits(state + (size_t)t * STATE_FLOATS, z);
  split_token(z, coef + (size_t)t * STATE_FLOATS, hc_eps, iters);
}

constexpr int ROUTE_EXPERTS = 384;
constexpr int ROUTE_TOPK = 6;
constexpr int ROUTE_PER_LANE = ROUTE_EXPERTS / WARP;
constexpr int ROUTE_NO_EXPERT = 0x7fffffff;

__device__ __forceinline__ float route_score(float logit) {
  return __fsqrt_rn(softplus_f32(logit));
}

__global__ void route_selection_scores_kernel(const float *logits, const float *bias, float *scores) {
  const size_t row = (size_t)blockIdx.x * ROUTE_EXPERTS;
  for (int e = threadIdx.x; e < ROUTE_EXPERTS; e += BLOCK_THREADS) {
    scores[row + e] = fadd(route_score(logits[row + e]), bias[e]);
  }
}

// One block per token. All threads score the experts, then warp 0 runs six argmax rounds over the biased scores (lane l
// holds experts l, l+32, ...), ties to the smaller expert; the weights are the unbiased scores of the picks.
__global__ void __launch_bounds__(BLOCK_THREADS)
    route_top6_kernel(const float *logits, const float *bias, const float *bias_vl, const uint8_t *image_mask,
                      uint32_t *ids, float *weights, float route_scale, float weight_eps) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float score_s[ROUTE_EXPERTS];
  __shared__ float sel_s[ROUTE_EXPERTS];
  const float *selection_bias = (bias_vl != nullptr && image_mask[t] != 0) ? bias_vl : bias;
  const float *row = logits + (size_t)t * ROUTE_EXPERTS;
  for (int e = tid; e < ROUTE_EXPERTS; e += BLOCK_THREADS) {
    const float s = route_score(row[e]);
    score_s[e] = s;
    sel_s[e] = fadd(s, selection_bias[e]);
  }
  __syncthreads();
  if (tid >= WARP) {
    return;
  }
  const int lane = tid;
  float sel[ROUTE_PER_LANE];
#pragma unroll
  for (int i = 0; i < ROUTE_PER_LANE; ++i) {
    sel[i] = sel_s[lane + WARP * i];
  }
  unsigned int taken = 0;
  int pick[ROUTE_TOPK];
#pragma unroll
  for (int r = 0; r < ROUTE_TOPK; ++r) {
    float best = -INFINITY;
    int best_e = ROUTE_NO_EXPERT;
#pragma unroll
    for (int i = 0; i < ROUTE_PER_LANE; ++i) {
      if (!((taken >> i) & 1u) && sel[i] > best) {
        best = sel[i];
        best_e = lane + WARP * i;
      }
    }
#pragma unroll
    for (int mask = WARP / 2; mask > 0; mask >>= 1) {
      const float other = shfl_xor(best, mask);
      const int other_e = __shfl_xor_sync(FULL_MASK, best_e, mask);
      if (other > best || (other == best && other_e < best_e)) {
        best = other;
        best_e = other_e;
      }
    }
    pick[r] = best_e;
    if ((best_e & (WARP - 1)) == lane) {
      taken |= 1u << (best_e / WARP);
    }
  }
  int mine = pick[0];
#pragma unroll
  for (int r = 1; r < ROUTE_TOPK; ++r) {
    mine = lane == r ? pick[r] : mine;
  }
  const float score = lane < ROUTE_TOPK ? score_s[mine] : 0.0f;
  float sum = __shfl_sync(FULL_MASK, score, 0);
#pragma unroll
  for (int r = 1; r < ROUTE_TOPK; ++r) {
    sum = fadd(sum, __shfl_sync(FULL_MASK, score, r));
  }
  if (lane < ROUTE_TOPK) {
    ids[(size_t)t * ROUTE_TOPK + lane] = (uint32_t)mine;
    weights[(size_t)t * ROUTE_TOPK + lane] = fmul(fdiv(score, fadd(sum, weight_eps)), route_scale);
  }
}

constexpr int ENGRAM_COLS = 24;
constexpr int ENGRAM_NGRAM = 4;
constexpr int ENGRAM_HEADS = 8;
constexpr int ENGRAM_KV_PARTS = HC_STREAMS + 1;
constexpr float ENGRAM_GATE_FLOOR = 1e-6f;

// One warp per (token, layer), lane per table row: lookback i = 0..3 supplies id_{t-i}; a missing token blocks itself
// and every older one, which then read as the pad id.
__global__ void __launch_bounds__(BLOCK_THREADS)
    engram_hash_kernel(const uint32_t *ids4, const uint32_t *token_map, int vocab, const int64_t *primes,
                       const int64_t *offsets, const int64_t *multipliers, int layers, uint32_t pad_token_id,
                       int tokens, int64_t *rows) {
  const int lane = threadIdx.x & (WARP - 1);
  const int pair = blockIdx.x * BLOCK_WARPS + threadIdx.x / WARP;
  if (pair >= tokens * layers || lane >= ENGRAM_COLS) {
    return;
  }
  const int t = pair / layers;
  const int layer = pair - t * layers;
  const uint32_t pad = token_map[pad_token_id];
  unsigned long long prod[ENGRAM_NGRAM];
  bool blocked = false;
#pragma unroll
  for (int s = 0; s < ENGRAM_NGRAM; ++s) {
    const uint32_t id = ids4[(size_t)t * ENGRAM_NGRAM + s];
    blocked = blocked || id >= (uint32_t)vocab;
    const uint32_t c = blocked ? pad : token_map[id];
    prod[s] = (unsigned long long)((long long)c * multipliers[layer * ENGRAM_NGRAM + s]);
  }
  const int lookbacks = lane / ENGRAM_HEADS + 1;
  unsigned long long rolling = prod[0];
#pragma unroll
  for (int s = 1; s < ENGRAM_NGRAM; ++s) {
    if (s <= lookbacks) {
      rolling ^= prod[s];
    }
  }
  const int col = layer * ENGRAM_COLS + lane;
  rows[((size_t)t * layers + layer) * ENGRAM_COLS + lane] =
      (long long)(rolling % (unsigned long long)primes[col]) + offsets[col];
}

constexpr int ENGRAM_HISTORY = ENGRAM_NGRAM - 1;

// ids4 rows of one sequence's chunk: row t holds tokens t, t-1, t-2, t-3, reaching into `carry` (the three tokens
// before the chunk, newest first) at the start.
__global__ void __launch_bounds__(BLOCK_THREADS)
    engram_ids4_chunk_kernel(const uint32_t *tokens, const uint32_t *carry, int n, uint32_t *ids4) {
  const int i = blockIdx.x * BLOCK_THREADS + threadIdx.x;
  if (i >= n * ENGRAM_NGRAM) {
    return;
  }
  const int t = i / ENGRAM_NGRAM;
  const int back = i % ENGRAM_NGRAM;
  ids4[i] = t - back >= 0 ? tokens[t - back] : carry[back - t - 1];
}

// One new token per sequence: ids4 = [cur, hist], and hist becomes [cur, hist0, hist1].
__global__ void __launch_bounds__(BLOCK_THREADS)
    engram_ids4_step_kernel(const uint32_t *cur, uint32_t *hist, int n, uint32_t *ids4) {
  const int t = blockIdx.x * BLOCK_THREADS + threadIdx.x;
  if (t >= n) {
    return;
  }
  const uint32_t c = cur[t];
  const uint32_t h0 = hist[t * ENGRAM_HISTORY];
  const uint32_t h1 = hist[t * ENGRAM_HISTORY + 1];
  const uint32_t h2 = hist[t * ENGRAM_HISTORY + 2];
  ids4[t * ENGRAM_NGRAM] = c;
  ids4[t * ENGRAM_NGRAM + 1] = h0;
  ids4[t * ENGRAM_NGRAM + 2] = h1;
  ids4[t * ENGRAM_NGRAM + 3] = h2;
  hist[t * ENGRAM_HISTORY] = c;
  hist[t * ENGRAM_HISTORY + 1] = h0;
  hist[t * ENGRAM_HISTORY + 2] = h1;
}

__device__ __forceinline__ float4 load_kv4(const float *p) {
  return *reinterpret_cast<const float4 *>(p);
}

__device__ __forceinline__ float4 load_kv4(const __half *p) {
  return load_out4(p);
}

// One block per (token, stream): the gate is the signed-sqrt sigmoid of the normalized dot of the stream with its key,
// and the shared value is added to the stream scaled by it.
template <typename KvT>
__global__ void __launch_bounds__(BLOCK_THREADS)
    engram_gate_kernel(float *h, const KvT *kv, const float *weight, const uint8_t *token_mask, int hidden, float eps,
                       float inv_sqrt_dim) {
  const int t = blockIdx.x / HC_STREAMS;
  const int k = blockIdx.x - t * HC_STREAMS;
  if (token_mask != nullptr && token_mask[t] == 0) {
    return;
  }
  const int tid = threadIdx.x;
  float4 *hrow = reinterpret_cast<float4 *>(h + ((size_t)t * HC_STREAMS + k) * hidden);
  const KvT *kv_row = kv + (size_t)t * ENGRAM_KV_PARTS * hidden;
  const KvT *key = kv_row + (size_t)k * hidden;
  const KvT *value = kv_row + (size_t)HC_STREAMS * hidden;
  const float4 *w = reinterpret_cast<const float4 *>(weight + (size_t)k * hidden);
  const int vecs = hidden / SLOT_VEC;
  float sh = 0.0f, sk = 0.0f, sd = 0.0f;
  for (int q = tid; q < vecs; q += BLOCK_THREADS) {
    const float4 hv = hrow[q];
    const float4 kv4 = load_kv4(key + SLOT_VEC * q);
    const float4 wv = __ldg(w + q);
    sh = ffma(hv.x, hv.x, sh);
    sh = ffma(hv.y, hv.y, sh);
    sh = ffma(hv.z, hv.z, sh);
    sh = ffma(hv.w, hv.w, sh);
    sk = ffma(kv4.x, kv4.x, sk);
    sk = ffma(kv4.y, kv4.y, sk);
    sk = ffma(kv4.z, kv4.z, sk);
    sk = ffma(kv4.w, kv4.w, sk);
    sd = fadd(sd, fmul(fmul(hv.x, wv.x), kv4.x));
    sd = fadd(sd, fmul(fmul(hv.y, wv.y), kv4.y));
    sd = fadd(sd, fmul(fmul(hv.z, wv.z), kv4.z));
    sd = fadd(sd, fmul(fmul(hv.w, wv.w), kv4.w));
  }
  __shared__ float red[3][BLOCK_WARPS];
  __shared__ float gate_s;
  sh = warp_sum_xor(sh, WARP / 2);
  sk = warp_sum_xor(sk, WARP / 2);
  sd = warp_sum_xor(sd, WARP / 2);
  if ((tid & (WARP - 1)) == 0) {
    red[0][tid / WARP] = sh;
    red[1][tid / WARP] = sk;
    red[2][tid / WARP] = sd;
  }
  __syncthreads();
  if (tid == 0) {
    float th = 0.0f, tk = 0.0f, td = 0.0f;
    for (int i = 0; i < BLOCK_WARPS; ++i) {
      th = fadd(th, red[0][i]);
      tk = fadd(tk, red[1][i]);
      td = fadd(td, red[2][i]);
    }
    const float rstd =
        fmul(rsqrt_ieee(fadd(fdiv(th, (float)hidden), eps)), rsqrt_ieee(fadd(fdiv(tk, (float)hidden), eps)));
    const float dot = fmul(fmul(td, rstd), inv_sqrt_dim);
    const float mag = __fsqrt_rn(fmaxf(fabsf(dot), ENGRAM_GATE_FLOOR));
    gate_s = sigmoid_f32(copysignf(mag, dot));
  }
  __syncthreads();
  const float gate = gate_s;
  for (int q = tid; q < vecs; q += BLOCK_THREADS) {
    const float4 hv = hrow[q];
    const float4 val = load_kv4(value + SLOT_VEC * q);
    float4 y;
    y.x = fadd(hv.x, fmul(gate, val.x));
    y.y = fadd(hv.y, fmul(gate, val.y));
    y.z = fadd(hv.z, fmul(gate, val.z));
    y.w = fadd(hv.w, fmul(gate, val.w));
    hrow[q] = y;
  }
}

bool hidden_ok(int hidden) {
  return hidden >= SPLIT_D && hidden <= MAX_HIDDEN && hidden % SPLIT_D == 0;
}

int tile_tokens(int tokens) {
  return tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : TILE_TOKENS;
}

template <int TT, int MODE, typename OutT, bool BARRIER>
cudaError_t launch_boundary_tile(const BoundaryArgs &a, cudaStream_t stream) {
  const int splits = a.hidden / SPLIT_D;
  const int tiles = (a.tokens + TT - 1) / TT;
  hc_boundary_kernel<TT, MODE, OutT, BARRIER><<<tiles * splits, BLOCK_THREADS, 0, stream>>>(a);
  return cudaGetLastError();
}

template <int TT, int MODE, typename OutT>
cudaError_t launch_boundary_tail(const BoundaryArgs &a, bool barrier, cudaStream_t stream) {
  return barrier ? launch_boundary_tile<TT, MODE, OutT, true>(a, stream)
                 : launch_boundary_tile<TT, MODE, OutT, false>(a, stream);
}

template <int MODE, typename OutT>
cudaError_t launch_boundary_mode(const BoundaryArgs &a, bool barrier, cudaStream_t stream) {
  switch (tile_tokens(a.tokens)) {
  case 1:
    return launch_boundary_tail<1, MODE, OutT>(a, barrier, stream);
  case 2:
    return launch_boundary_tail<2, MODE, OutT>(a, barrier, stream);
  case 4:
    return launch_boundary_tail<4, MODE, OutT>(a, barrier, stream);
  default:
    return launch_boundary_tail<TILE_TOKENS, MODE, OutT>(a, barrier, stream);
  }
}

template <typename OutT>
cudaError_t launch_boundary(const BoundaryArgs &a, int mode, bool barrier, cudaStream_t stream) {
  switch (mode) {
  case MODE_FULL:
    return launch_boundary_mode<MODE_FULL, OutT>(a, barrier, stream);
  case MODE_MIX_ONLY:
    return launch_boundary_mode<MODE_MIX_ONLY, OutT>(a, barrier, stream);
  default:
    return launch_boundary_mode<MODE_FINAL, OutT>(a, barrier, stream);
  }
}

// The barrier tail needs every block of the launch resident at once: one tile and no more blocks than the SMs hold.
bool barrier_feasible(int tokens, int hidden) {
  int device = 0;
  int sms = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
    return false;
  }
  return tokens <= TILE_TOKENS && hidden / SPLIT_D <= sms * MIN_BLOCKS_PER_SM;
}

}  // namespace

extern "C" int32_t mistralrs_v100_dsv41_hc_supported(int32_t tokens, int32_t hidden) {
  return tokens >= 1 && hidden_ok(hidden);
}

extern "C" void mistralrs_v100_dsv41_hc_workspace(int32_t tokens, int32_t hidden, size_t *partials_floats,
                                                  size_t *counters, size_t *x_raw_floats) {
  const size_t tiles = ((size_t)tokens + TILE_TOKENS - 1) / TILE_TOKENS;
  *partials_floats = tiles * TILE_TOKENS * (size_t)(hidden / SPLIT_D) * PARTIAL_STRIDE;
  *counters = tiles * COUNTER_WORDS;
  *x_raw_floats = (size_t)tokens * hidden;
}

extern "C" int32_t mistralrs_v100_dsv41_hc_boundary(const DsV41HcBoundaryParams *p, int64_t stream) {
  const bool update = p->mode != MODE_MIX_ONLY;
  const bool mix = p->mode != MODE_FINAL;
  const bool valid = p->tokens >= 1 && hidden_ok(p->hidden) && p->mode >= MODE_FULL && p->mode <= MODE_FINAL &&
                     (p->out_dtype == OUT_F16 || p->out_dtype == OUT_F32) && p->sinkhorn_iters >= 1 &&
                     p->x != nullptr && p->partials != nullptr && p->counters != nullptr && p->x_raw != nullptr &&
                     p->norm_weight != nullptr && p->h_prev != nullptr &&
                     (!update || (p->h_new != nullptr && p->out != nullptr)) &&
                     (!mix || (p->hc_fn != nullptr && p->hc_scale != nullptr && p->hc_base != nullptr)) &&
                     (p->pre_source == PRE_STATE || p->pre_source == PRE_IDENTITY || p->pre_source == PRE_ACTIVATED) &&
                     (p->pre_source == PRE_STATE || p->mode == MODE_MIX_ONLY) &&
                     (p->pre_source != PRE_ACTIVATED || p->out != nullptr) &&
                     (p->pre_source == PRE_IDENTITY || p->state != nullptr);
  if (!valid || p->tail_policy < TAIL_AUTO || p->tail_policy > TAIL_BARRIER) {
    return cudaErrorInvalidValue;
  }
  const bool feasible = barrier_feasible(p->tokens, p->hidden);
  if (p->tail_policy == TAIL_BARRIER && !feasible) {
    return cudaErrorInvalidValue;
  }
  const bool barrier = p->tail_policy != TAIL_LAST_BLOCK && feasible;
  const BoundaryArgs a = {p->h_prev,      p->h_new,       p->out,        p->state,
                          p->x,           p->hc_fn,       p->hc_scale,   p->hc_base,
                          p->norm_weight, p->partials,    p->counters,   p->x_raw,
                          p->tokens,      p->hidden,      p->pre_source, p->sinkhorn_iters,
                          p->norm_eps,    p->hc_eps,      p->trace};
  const cudaStream_t s = (cudaStream_t)stream;
  return p->out_dtype == OUT_F16 ? launch_boundary<__half>(a, p->mode, barrier, s)
                                 : launch_boundary<float>(a, p->mode, barrier, s);
}

extern "C" int32_t mistralrs_v100_dsv41_hc_update(const float *h_prev, float *h_new, const void *out,
                                                  int32_t out_dtype, const float *state, int32_t tokens,
                                                  int32_t hidden, float hc_eps, int32_t sinkhorn_iters,
                                                  int64_t stream) {
  if (tokens < 1 || !hidden_ok(hidden) || sinkhorn_iters < 1 || (out_dtype != OUT_F16 && out_dtype != OUT_F32)) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid((hidden / SLOT_VEC + BLOCK_THREADS - 1) / BLOCK_THREADS, tokens);
  const cudaStream_t s = (cudaStream_t)stream;
  if (out_dtype == OUT_F16) {
    hc_update_kernel<__half><<<grid, BLOCK_THREADS, 0, s>>>(h_prev, h_new, static_cast<const __half *>(out), state,
                                                            hidden, hc_eps, sinkhorn_iters);
  } else {
    hc_update_kernel<float><<<grid, BLOCK_THREADS, 0, s>>>(h_prev, h_new, static_cast<const float *>(out), state,
                                                           hidden, hc_eps, sinkhorn_iters);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_hc_state_split(const float *state, float *coef, int32_t tokens, float hc_eps,
                                                       int32_t sinkhorn_iters, int64_t stream) {
  if (tokens < 1 || sinkhorn_iters < 1) {
    return cudaErrorInvalidValue;
  }
  hc_state_split_kernel<<<(tokens + WARP - 1) / WARP, WARP, 0, (cudaStream_t)stream>>>(state, coef, tokens, hc_eps,
                                                                                      sinkhorn_iters);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_route_selection_scores(const float *logits, const float *bias,
                                                               float *scores, int32_t tokens, int64_t stream) {
  if (tokens < 1) {
    return cudaErrorInvalidValue;
  }
  route_selection_scores_kernel<<<tokens, BLOCK_THREADS, 0, (cudaStream_t)stream>>>(logits, bias, scores);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_route_top6(const float *logits, const float *bias, const float *bias_vl,
                                                   const uint8_t *image_mask, uint32_t *ids, float *weights,
                                                   int32_t tokens, float route_scale, float weight_eps,
                                                   int64_t stream) {
  if (tokens < 1 || (bias_vl != nullptr && image_mask == nullptr)) {
    return cudaErrorInvalidValue;
  }
  route_top6_kernel<<<tokens, BLOCK_THREADS, 0, (cudaStream_t)stream>>>(logits, bias, bias_vl, image_mask, ids,
                                                                        weights, route_scale, weight_eps);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_engram_hash(const uint32_t *ids4, const uint32_t *token_map, int32_t vocab,
                                                    const int64_t *primes, const int64_t *offsets,
                                                    const int64_t *multipliers, int32_t layers,
                                                    uint32_t pad_token_id, int32_t tokens, int64_t *rows,
                                                    int64_t stream) {
  if (tokens < 1 || layers < 1 || vocab < 1 || pad_token_id >= (uint32_t)vocab) {
    return cudaErrorInvalidValue;
  }
  const int pairs = tokens * layers;
  engram_hash_kernel<<<(pairs + BLOCK_WARPS - 1) / BLOCK_WARPS, BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
      ids4, token_map, vocab, primes, offsets, multipliers, layers, pad_token_id, tokens, rows);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_engram_ids4_chunk(const uint32_t *tokens, const uint32_t *carry,
                                                          int32_t tokens_n, uint32_t *ids4, int64_t stream) {
  if (tokens_n < 1) {
    return cudaErrorInvalidValue;
  }
  const int items = tokens_n * ENGRAM_NGRAM;
  engram_ids4_chunk_kernel<<<(items + BLOCK_THREADS - 1) / BLOCK_THREADS, BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
      tokens, carry, tokens_n, ids4);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_engram_ids4_step(const uint32_t *cur, uint32_t *hist, int32_t sequences,
                                                         uint32_t *ids4, int64_t stream) {
  if (sequences < 1) {
    return cudaErrorInvalidValue;
  }
  engram_ids4_step_kernel<<<(sequences + BLOCK_THREADS - 1) / BLOCK_THREADS, BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
      cur, hist, sequences, ids4);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_engram_gate(float *h, const void *kv, int32_t kv_dtype, const float *weight,
                                                    const uint8_t *token_mask, int32_t tokens, int32_t hidden,
                                                    float eps, int64_t stream) {
  if (tokens < 1 || hidden < SLOT_VEC || hidden % SLOT_VEC != 0 || (kv_dtype != OUT_F16 && kv_dtype != OUT_F32)) {
    return cudaErrorInvalidValue;
  }
  const float inv_sqrt_dim = (float)(1.0 / sqrt((double)hidden));
  const cudaStream_t s = (cudaStream_t)stream;
  if (kv_dtype == OUT_F16) {
    engram_gate_kernel<__half><<<tokens * HC_STREAMS, BLOCK_THREADS, 0, s>>>(
        h, static_cast<const __half *>(kv), weight, token_mask, hidden, eps, inv_sqrt_dim);
  } else {
    engram_gate_kernel<float><<<tokens * HC_STREAMS, BLOCK_THREADS, 0, s>>>(
        h, static_cast<const float *>(kv), weight, token_mask, hidden, eps, inv_sqrt_dim);
  }
  return cudaGetLastError();
}

namespace {

constexpr int BAND_THREADS = 256;
constexpr int BAND_VEC_HALVES = 8;
constexpr int ISLAND_CLIQUE = 4;
constexpr int ISLAND_REDUCE_SPLIT_D = BLOCK_THREADS;

__global__ void __launch_bounds__(BAND_THREADS) split_2band_f32_to_f16_kernel(Dsv41Split2BandArgs a) {
  const int half_cols = a.hidden / 2;
  const int vecs_per_band = half_cols / BAND_VEC_HALVES;
  const int total = a.rows * vecs_per_band;
  const int idx = static_cast<int>(blockIdx.x) * BAND_THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total) {
    return;
  }
  const int row = idx / vecs_per_band;
  const int vec = idx - row * vecs_per_band;
  const int col = vec * BAND_VEC_HALVES;
  uint4 *b0 = reinterpret_cast<uint4 *>(static_cast<__half *>(a.band0) + static_cast<size_t>(row) * half_cols) + vec;
  uint4 *b1 = reinterpret_cast<uint4 *>(static_cast<__half *>(a.band1) + static_cast<size_t>(row) * half_cols) + vec;
  if (a.src == nullptr || a.scale == 0.0f) {
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    *b0 = zero;
    *b1 = zero;
    return;
  }
  const float *rptr = a.src + static_cast<size_t>(row) * a.hidden;
  const float4 s0a = reinterpret_cast<const float4 *>(rptr + col)[0];
  const float4 s0b = reinterpret_cast<const float4 *>(rptr + col)[1];
  const float4 s1a = reinterpret_cast<const float4 *>(rptr + half_cols + col)[0];
  const float4 s1b = reinterpret_cast<const float4 *>(rptr + half_cols + col)[1];
  const float sc = a.scale;
  auto pack4 = [&](const float4 &lo, const float4 &hi) {
    const __half2 p0 = __floats2half2_rn(fmul(lo.x, sc), fmul(lo.y, sc));
    const __half2 p1 = __floats2half2_rn(fmul(lo.z, sc), fmul(lo.w, sc));
    const __half2 p2 = __floats2half2_rn(fmul(hi.x, sc), fmul(hi.y, sc));
    const __half2 p3 = __floats2half2_rn(fmul(hi.z, sc), fmul(hi.w, sc));
    return make_uint4(*reinterpret_cast<const unsigned int *>(&p0), *reinterpret_cast<const unsigned int *>(&p1),
                      *reinterpret_cast<const unsigned int *>(&p2), *reinterpret_cast<const unsigned int *>(&p3));
  };
  *b0 = pack4(s0a, s0b);
  *b1 = pack4(s1a, s1b);
}

__global__ void __launch_bounds__(BAND_THREADS) stitch_2band_f16_to_f32_kernel(Dsv41Stitch2BandArgs a) {
  const int half_cols = a.hidden / 2;
  const int vecs_per_band = half_cols / BAND_VEC_HALVES;
  const int total = a.rows * vecs_per_band;
  const int idx = static_cast<int>(blockIdx.x) * BAND_THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total) {
    return;
  }
  const int row = idx / vecs_per_band;
  const int vec = idx - row * vecs_per_band;
  const int col = vec * BAND_VEC_HALVES;
  const uint4 v0 =
      reinterpret_cast<const uint4 *>(static_cast<const __half *>(a.band0) + static_cast<size_t>(row) * half_cols)[vec];
  const uint4 v1 =
      reinterpret_cast<const uint4 *>(static_cast<const __half *>(a.band1) + static_cast<size_t>(row) * half_cols)[vec];
  float *dptr = a.dst + static_cast<size_t>(row) * a.hidden;
  auto unpack_store = [](const uint4 &v, float *dst) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&v.w));
    reinterpret_cast<float4 *>(dst)[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
    reinterpret_cast<float4 *>(dst)[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
  };
  unpack_store(v0, dptr + col);
  unpack_store(v1, dptr + half_cols + col);
}

__device__ __forceinline__ void st_vol_u2(uint2 *ptr, uint2 v) {
  asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};" ::"l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ uint2 ld_vol_u2(const uint2 *ptr) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr) : "memory");
  return v;
}

// Intra-island 4-GPU NVLink2 push-reduce directly into x_raw, immediately followed by hc_boundary.
__global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS_PER_SM)
    island_nv2_reduce_f32_kernel(const float *__restrict__ local_in, float *__restrict__ reduced_out,
                                 DsV41IslandGatherPeers peers, int tokens, int hidden) {
  static_assert(ISLAND_REDUCE_SPLIT_D <= BLOCK_THREADS, "island reduce split exceeds block threads");
  const int splits = hidden / ISLAND_REDUCE_SPLIT_D;
  const int split = blockIdx.x % splits;
  const int t = blockIdx.x / splits;
  if (t >= tokens) {
    return;
  }
  const int tid = threadIdx.x;
  const int d0 = split * ISLAND_REDUCE_SPLIT_D;
  __shared__ uint32_t s_gen;
  if (tid == 0) {
    uint32_t *ctrs = reinterpret_cast<uint32_t *>(peers.counters);
    uint32_t next = ctrs[blockIdx.x] + 1u;
    // Skip 0 on u32 wraparound so untouched zero-initialized wide slots cannot satisfy got.x == gen, keeping parity.
    if (next == 0u) {
      next = 2u;
    }
    ctrs[blockIdx.x] = next;
    s_gen = next;
  }
  __syncthreads();
  const uint32_t gen = s_gen;
  const int slot = static_cast<int>(gen & 1u);
  const int rank = peers.rank;
  const int world = peers.world;
  if (tid < ISLAND_REDUCE_SPLIT_D) {
    const int elem = t * hidden + d0 + tid;
    const float mine = local_in[elem];
    const uint2 pkt = make_uint2(gen, __float_as_uint(mine));
#pragma unroll
    for (int p = 0; p < ISLAND_CLIQUE; ++p) {
      if (p != rank) {
        uint2 *dst = reinterpret_cast<uint2 *>(peers.wide[p]) +
                     (static_cast<size_t>(slot) * world + rank) * peers.wide_elems + elem;
        st_vol_u2(dst, pkt);
      }
    }
    float vals[ISLAND_CLIQUE];
    vals[rank] = mine;
#pragma unroll
    for (int p = 0; p < ISLAND_CLIQUE; ++p) {
      if (p != rank) {
        const uint2 *src = reinterpret_cast<const uint2 *>(peers.wide[rank]) +
                           (static_cast<size_t>(slot) * world + p) * peers.wide_elems + elem;
        uint2 got;
        do {
          got = ld_vol_u2(src);
        } while (got.x != gen);
        vals[p] = __uint_as_float(got.y);
      }
    }
    reduced_out[elem] = fadd(fadd(vals[0], vals[1]), fadd(vals[2], vals[3]));
  }
}

}  // namespace

extern "C" int32_t mistralrs_v100_dsv41_split_2band_f32_to_f16(const Dsv41Split2BandArgs *a, int64_t stream) {
  if (a == nullptr || a->rows < 0 || a->hidden <= 0 || (a->hidden % (2 * BAND_VEC_HALVES)) != 0 ||
      a->band0 == nullptr || a->band1 == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (a->rows == 0) {
    return cudaSuccess;
  }
  const int total = a->rows * ((a->hidden / 2) / BAND_VEC_HALVES);
  const int blocks = (total + BAND_THREADS - 1) / BAND_THREADS;
  split_2band_f32_to_f16_kernel<<<blocks, BAND_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_stitch_2band_f16_to_f32(const Dsv41Stitch2BandArgs *a, int64_t stream) {
  if (a == nullptr || a->rows < 0 || a->hidden <= 0 || (a->hidden % (2 * BAND_VEC_HALVES)) != 0 ||
      a->band0 == nullptr || a->band1 == nullptr || a->dst == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (a->rows == 0) {
    return cudaSuccess;
  }
  const int total = a->rows * ((a->hidden / 2) / BAND_VEC_HALVES);
  const int blocks = (total + BAND_THREADS - 1) / BAND_THREADS;
  stitch_2band_f16_to_f32_kernel<<<blocks, BAND_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_hc_boundary_island_gather(const DsV41HcBoundaryParams *p,
                                                                  const DsV41IslandGatherPeers *peers, int64_t stream) {
  if (p == nullptr || peers == nullptr || peers->world != ISLAND_CLIQUE || peers->rank < 0 ||
      peers->rank >= ISLAND_CLIQUE || p->out_dtype != OUT_F32 || p->mode == MODE_MIX_ONLY ||
      p->tokens < 1 || !hidden_ok(p->hidden) || (p->hidden % ISLAND_REDUCE_SPLIT_D) != 0 ||
      p->x_raw == nullptr || p->out == nullptr ||
      p->tail_policy == TAIL_LAST_BLOCK || !barrier_feasible(p->tokens, p->hidden)) {
    return cudaErrorInvalidValue;
  }
  const int splits = p->hidden / ISLAND_REDUCE_SPLIT_D;
  const int blocks = p->tokens * splits;
  if (p->tokens * p->hidden > peers->wide_elems || blocks > peers->max_ctas) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  island_nv2_reduce_f32_kernel<<<blocks, BLOCK_THREADS, 0, s>>>(
      static_cast<const float *>(p->out), p->x_raw, *peers, p->tokens, p->hidden);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return err;
  }
  DsV41HcBoundaryParams next = *p;
  next.out = p->x_raw;
  return mistralrs_v100_dsv41_hc_boundary(&next, stream);
}
