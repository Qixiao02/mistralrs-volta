#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>


namespace {

constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int WARP = 32;
constexpr int BLOCK_THREADS = 256;
constexpr int BLOCK_WARPS = BLOCK_THREADS / WARP;
constexpr int BARRIER_BLOCKS_PER_SM = 2;
constexpr int STREAM_BLOCKS_PER_SM = 2;
constexpr int COMBINE_THREADS = 128;

constexpr int HC_STREAMS = 4;
constexpr int MAX_HC_STREAMS = 8;
constexpr int STATE_FLOATS = 24;
constexpr int POST_OFFSET = 4;
constexpr int COMB_OFFSET = 8;
constexpr int COMB_DIM = 4;
constexpr int STATE_VEC4 = STATE_FLOATS / 4;
constexpr float POST_MULT = 2.0f;

constexpr int SPLIT_D = 64;
constexpr int VEC = 4;
constexpr int SLOTS = SPLIT_D / VEC;
constexpr int ROWS_PER_WARP = STATE_FLOATS / BLOCK_WARPS;
constexpr int DOT_GROUP = 8;
constexpr int GRAM = 10;
constexpr int GRAM_LANES = 16;
constexpr int PART_GRAM = STATE_FLOATS;
constexpr int PCOLS = STATE_FLOATS + GRAM;
constexpr int PCOLS_HI = PCOLS - WARP;
constexpr int PSTRIDE = 36;
constexpr int REDUCE_GROUPS = BLOCK_WARPS;
constexpr int MAX_SPLITS = 64;
constexpr int MAX_GROUP_LEN = MAX_SPLITS / REDUCE_GROUPS;
constexpr int TAIL_TOKENS = 2;
constexpr int SINGLE_MAX_ROWS = 8;
constexpr int ROW_KERNEL_MAX_ROWS = 64;
constexpr int BARRIER_MAX_TT = 8;
constexpr int PHASE_TT = 8;
constexpr int PHASE_TT_LARGE = 16;
constexpr int FINISH_TT = 4;
constexpr int TILES_PER_BLOCK = 8;
constexpr int TILES_PER_BLOCK_LARGE = 4;
constexpr int PHASE_MIN_BLOCKS = 640;
constexpr int ROW_KERNEL_HIDDEN = 4096;
constexpr int ROW_THREADS = 512;
constexpr int ROW_WARPS = ROW_THREADS / WARP;
constexpr int ROW_VECS_PER_THREAD = ROW_KERNEL_HIDDEN / (ROW_THREADS * VEC);
constexpr int ROW_FN_TILE = 4;
constexpr int X_THREADS = BLOCK_THREADS - WARP;
constexpr int X_UNROLL = 5;
constexpr int SINKHORN_WARP = 1;
constexpr int NAMED_BARRIER_X = 1;
constexpr int X_BARRIER_THREADS = BLOCK_THREADS - WARP;
constexpr int SLICE_FIRST_TID = 2 * WARP;
constexpr unsigned int BARRIER_POLL_NS = 16;
constexpr float FP16_MAX = 65504.0f;

constexpr int IO_F16 = 0;
constexpr int IO_BF16 = 1;
constexpr int IO_F32 = 2;
constexpr int IO_F32_F16 = 3;
constexpr int PLAN_AUTO = 0;
constexpr int PLAN_SINGLE = 1;
constexpr int PLAN_TWO = 2;

constexpr int MHC_AR_NONE = 0;
constexpr int MHC_AR_CLIQUE = 1;
constexpr int MHC_AR_ISLAND = 2;
constexpr int MHC_AR_ISLAND_ZC = 3;
constexpr int MHC_AR_ISLAND_ZC_I8 = 4;
constexpr int MHC_I8_GROUPS = 8;
constexpr int MHC_I8_IN_PACKS = 2 * MHC_I8_GROUPS;
constexpr int MHC_I8_OUT_PACKS = MHC_I8_GROUPS + 1;
constexpr int MHC_AR_RING_SLOTS = 4;
constexpr uint32_t MHC_AR_RING_MASK = MHC_AR_RING_SLOTS - 1;
constexpr int MHC_AR_MAX_CTAS = 64;
constexpr int MHC_AR_MAX_PACKS_PER_CTA = ROW_KERNEL_HIDDEN / 8;
constexpr int MHC_AR_SPLIT_PACKS_PER_ROW = SPLIT_D / 8;
constexpr int MHC_AR_MAX_SPLIT_PACKS = BARRIER_MAX_TT * MHC_AR_SPLIT_PACKS_PER_ROW;
constexpr int MHC_AR_MAX_CLIQUE = 4;
constexpr int MHC_AR_NUM_ISLANDS = 2;
constexpr int MHC_ZC_1CTA_THREADS = 512;
constexpr int MHC_ZC_1CTA_MAX_ITERS = 4;
constexpr int MHC_ZC_1CTA_MAX_SB_ITERS = 2;
constexpr int MHC_ZC_8CTA_BLOCKS = 8;
constexpr int MHC_ZC_8CTA_THREADS = 256;
constexpr int MHC_ZC_8CTA_MAX_ITERS = 4;
constexpr int MHC_ZC_SLOT_PACKS =
    MHC_AR_MAX_CTAS * ((MHC_AR_MAX_PACKS_PER_CTA * 2) / MHC_AR_MAX_CLIQUE);
constexpr size_t MHC_ZC_SLOT_BYTES = static_cast<size_t>(MHC_ZC_SLOT_PACKS) * sizeof(uint2);
static_assert(MHC_ZC_SLOT_PACKS == 16384, "zc proxy slot holds 64 CTAs x 256 half4 vectors");
static_assert(MHC_AR_MAX_CLIQUE * MHC_ZC_8CTA_BLOCKS <= MHC_ZC_8CTA_THREADS,
              "1-warp NVLink barrier requires K*8 <= threads");
static_assert(MHC_AR_MAX_CTAS > 1 + 2 * MHC_AR_RING_SLOTS + MHC_AR_RING_SLOTS * MHC_ZC_8CTA_BLOCKS,
              "peer header pad stays positive");

constexpr int ROUTE_TOPK = 8;
constexpr int ROUTE_MAX_EXPERTS = 384;
constexpr int ROUTE_SLOTS_PER_LANE = ROUTE_MAX_EXPERTS / WARP;
constexpr int ROUTE_SUM_LANES = 8;
constexpr float ROUTE_NORM_EPS = 1e-20f;
constexpr unsigned int KEY_SIGN = 0x80000000u;
constexpr unsigned int KEY_LOW = 0xffffffffu;
constexpr int KEY_SHIFT = 32;

constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2_HI = 0.693145751953125f;
constexpr float LN2_LO = 1.428606765330187e-06f;
constexpr float EXP_MIN_ARG = -87.0f;
constexpr float EXP_MAX_ARG = 88.0f;
constexpr int F32_MANTISSA_BITS = 23;

constexpr unsigned int BF16_EXP_MASK = 0x7f800000u;
constexpr unsigned int BF16_ABS_MASK = 0x7fffffffu;
constexpr unsigned int BF16_ROUND_BIAS = 0x00007fffu;
constexpr unsigned int BF16_QNAN_BIT = 0x00400000u;
constexpr unsigned int BF16_HI_MASK = 0xffff0000u;
constexpr unsigned int BF16_LO_MASK = 0x0000ffffu;
constexpr int BF16_SHIFT = 16;

static_assert(SPLIT_D == 2 * WARP, "the Gram pass gives each lane two hidden positions");
static_assert(2 * SLOTS == WARP, "a dot lane owns one vec4 slot of a stream pair");
static_assert(STATE_FLOATS % BLOCK_WARPS == 0, "each warp owns the same number of fn rows");
static_assert(DOT_GROUP * ROWS_PER_WARP <= WARP, "one reduce-scatter covers a dot group");
static_assert(PCOLS > WARP && PCOLS - WARP <= WARP, "the tail reduces the columns in one wide and one narrow pass");
static_assert(REDUCE_GROUPS == 8, "the group tree in finish_tile adds eight group sums");
static_assert(BARRIER_MAX_TT * SLOTS <= BLOCK_THREADS - SLICE_FIRST_TID, "one pass writes a block's x slice");
static_assert(ROW_THREADS * VEC * ROW_VECS_PER_THREAD == ROW_KERNEL_HIDDEN,
              "each thread in hc_row_kernel owns two vec4 columns");
static_assert(STATE_FLOATS % ROW_FN_TILE == 0, "fn rows tile evenly in hc_row_kernel");
static_assert(STATE_FLOATS + 1 <= WARP, "one warp sums the 24 fn dot products and stream norm");

// Raw 16-bit BF16 representation so SM70 builds work when NO_BF16_KERNEL is defined.
struct Bf16Bits {
  uint16_t bits;
};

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

__device__ __forceinline__ float exp_f32(float x) {
  x = fminf(fmaxf(x, EXP_MIN_ARG), EXP_MAX_ARG);
  const float n = rintf(fmul(x, LOG2E));
  float f = ffma(n, -LN2_HI, x);
  f = ffma(n, -LN2_LO, f);
  const float p = ex2_approx(fmul(f, LOG2E));
  return __int_as_float(__float_as_int(p) + static_cast<int>(n) * (1 << F32_MANTISSA_BITS));
}

__device__ __forceinline__ float sigmoid_f32(float z) { return fdiv(1.0f, fadd(1.0f, exp_f32(-z))); }

__device__ __forceinline__ float shfl_xor(float v, int mask) { return __shfl_xor_sync(FULL_MASK, v, mask); }

__device__ __forceinline__ float bf16_lo(unsigned int u) { return __uint_as_float(u << BF16_SHIFT); }
__device__ __forceinline__ float bf16_hi(unsigned int u) { return __uint_as_float(u & BF16_HI_MASK); }

__device__ __forceinline__ unsigned int bf16_round(float v) {
  unsigned int u = __float_as_uint(v);
  if ((u & BF16_ABS_MASK) <= BF16_EXP_MASK) {
    u += BF16_ROUND_BIAS + ((u >> BF16_SHIFT) & 1u);
  } else {
    u |= BF16_QNAN_BIT;
  }
  return u >> BF16_SHIFT;
}

__device__ __forceinline__ float saturate_f16(float v) {
  return fabsf(v) > FP16_MAX ? copysignf(FP16_MAX, v) : v;
}

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_f32(Bf16Bits v) { return bf16_lo(static_cast<unsigned int>(v.bits)); }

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
__device__ __forceinline__ Bf16Bits from_f32<Bf16Bits>(float v) {
  return Bf16Bits{static_cast<uint16_t>(bf16_round(v))};
}

// Four consecutive elements of one dtype: raw registers so loads stay in flight until the values are needed.
template <typename T>
struct Io;

template <typename T>
struct IsHalf {
  static constexpr bool value = false;
};

template <>
struct IsHalf<__half> {
  static constexpr bool value = true;
};

template <>
struct Io<float> {
  using Raw = float4;
  static __device__ __forceinline__ Raw load(const float *p) { return *reinterpret_cast<const float4 *>(p); }
  static __device__ __forceinline__ Raw load_cg(const float *p) { return __ldcg(reinterpret_cast<const float4 *>(p)); }
  static __device__ __forceinline__ float4 widen(Raw r) { return r; }
  static __device__ __forceinline__ Raw narrow(float4 v) { return v; }
  static __device__ __forceinline__ Raw narrow_stream(float4 v) { return v; }
  static __device__ __forceinline__ void store(float *p, Raw r) { *reinterpret_cast<float4 *>(p) = r; }
};

template <>
struct Io<__half> {
  using Raw = uint2;
  static __device__ __forceinline__ Raw load(const __half *p) { return *reinterpret_cast<const uint2 *>(p); }
  static __device__ __forceinline__ Raw load_cg(const __half *p) { return __ldcg(reinterpret_cast<const uint2 *>(p)); }
  static __device__ __forceinline__ float4 widen(Raw r) {
    const float2 lo = __half22float2(*reinterpret_cast<const __half2 *>(&r.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2 *>(&r.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
  }
  static __device__ __forceinline__ Raw narrow(float4 v) {
    const __half2 lo = __floats2half2_rn(v.x, v.y);
    const __half2 hi = __floats2half2_rn(v.z, v.w);
    Raw r;
    r.x = *reinterpret_cast<const unsigned int *>(&lo);
    r.y = *reinterpret_cast<const unsigned int *>(&hi);
    return r;
  }
  // The FP16 residual store saturates like the reference instead of overflowing to inf.
  static __device__ __forceinline__ Raw narrow_stream(float4 v) {
    return narrow(make_float4(saturate_f16(v.x), saturate_f16(v.y), saturate_f16(v.z), saturate_f16(v.w)));
  }
  static __device__ __forceinline__ void store(__half *p, Raw r) { *reinterpret_cast<uint2 *>(p) = r; }
};

template <>
struct Io<Bf16Bits> {
  using Raw = uint2;
  static __device__ __forceinline__ Raw load(const Bf16Bits *p) { return *reinterpret_cast<const uint2 *>(p); }
  static __device__ __forceinline__ Raw load_cg(const Bf16Bits *p) {
    return __ldcg(reinterpret_cast<const uint2 *>(p));
  }
  static __device__ __forceinline__ float4 widen(Raw r) {
    return make_float4(bf16_lo(r.x), bf16_hi(r.x), bf16_lo(r.y), bf16_hi(r.y));
  }
  static __device__ __forceinline__ Raw narrow(float4 v) {
    Raw r;
    r.x = (bf16_round(v.x) & BF16_LO_MASK) | (bf16_round(v.y) << BF16_SHIFT);
    r.y = (bf16_round(v.z) & BF16_LO_MASK) | (bf16_round(v.w) << BF16_SHIFT);
    return r;
  }
  static __device__ __forceinline__ Raw narrow_stream(float4 v) { return narrow(v); }
  static __device__ __forceinline__ void store(Bf16Bits *p, Raw r) { *reinterpret_cast<uint2 *>(p) = r; }
};

__host__ __device__ constexpr int pow2_at_least(int n) { return n <= 1 ? 1 : 2 * pow2_at_least((n + 1) / 2); }

__host__ __device__ constexpr int gram_index(int a, int b) { return a * HC_STREAMS - a * (a - 1) / 2 + (b - a); }

// N lane-distributed values in, N/2 out: a lane keeps one half and trades the other with its xor N/2 partner, so both
// partners add the same pairs (addition commutes bit for bit).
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

template <int N>
struct Scatter {
  static __device__ __forceinline__ float run(const float (&v)[N], int lane) {
    float h[N / 2];
    halve<N>(v, h, lane);
    return Scatter<N / 2>::run(h, lane);
  }
};

template <>
struct Scatter<1> {
  static __device__ __forceinline__ float run(const float (&v)[1], int) { return v[0]; }
};

// Sum of an N-vector over the warp; lane l ends with element l % N. The xor tree always runs mask 16 down to 1, so a
// value's bits do not depend on N (the tile size) and every plan and batch size gives the same partials.
template <int N>
__device__ __forceinline__ float reduce_scatter(float (&v)[N], int lane) {
#pragma unroll
  for (int mask = WARP / 2; mask >= N; mask >>= 1) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      v[i] = fadd(v[i], shfl_xor(v[i], mask));
    }
  }
  return Scatter<N>::run(v, lane);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int mask = WARP / 2; mask > 0; mask >>= 1) {
    v = fadd(v, shfl_xor(v, mask));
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
  for (int w = 0; w < BLOCK_WARPS; ++w) {
    total = fadd(total, s_warp[w]);
  }
  return total;
}

__device__ __forceinline__ int scale_part(int o) { return o < POST_OFFSET ? 0 : (o < COMB_OFFSET ? 1 : 2); }

// One token's 24 logits to pre | post | comb; the 4x4 Sinkhorn matrix stays in registers.
__device__ __forceinline__ void split_state(const float (&z)[STATE_FLOATS], float (&coef)[STATE_FLOATS], float hc_eps,
                                            int iters) {
  float c[COMB_DIM][COMB_DIM];
#pragma unroll
  for (int j = 0; j < COMB_DIM; ++j) {
    coef[j] = fadd(sigmoid_f32(z[j]), hc_eps);
    coef[POST_OFFSET + j] = fmul(POST_MULT, sigmoid_f32(z[POST_OFFSET + j]));
    const int r0 = COMB_OFFSET + COMB_DIM * j;
    const float m = fmaxf(fmaxf(z[r0], z[r0 + 1]), fmaxf(z[r0 + 2], z[r0 + 3]));
    float e[COMB_DIM];
#pragma unroll
    for (int k = 0; k < COMB_DIM; ++k) {
      e[k] = exp_f32(z[r0 + k] - m);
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
#pragma unroll 1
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

__device__ __forceinline__ float combine1(const float *cf, int s, float h0, float h1, float h2, float h3, float u) {
  float y = fmul(cf[COMB_OFFSET + s], h0);
  y = ffma(cf[COMB_OFFSET + COMB_DIM + s], h1, y);
  y = ffma(cf[COMB_OFFSET + 2 * COMB_DIM + s], h2, y);
  y = ffma(cf[COMB_OFFSET + 3 * COMB_DIM + s], h3, y);
  return ffma(cf[POST_OFFSET + s], u, y);
}

// h'_s = sum_i comb[i][s] h_i + post_s u for one vec4 position; the fused and unfused paths share it bit for bit.
__device__ __forceinline__ void combine4(const float *cf, const float4 (&h)[HC_STREAMS], float4 u,
                                         float4 (&y)[HC_STREAMS]) {
#pragma unroll
  for (int s = 0; s < HC_STREAMS; ++s) {
    y[s].x = combine1(cf, s, h[0].x, h[1].x, h[2].x, h[3].x, u.x);
    y[s].y = combine1(cf, s, h[0].y, h[1].y, h[2].y, h[3].y, u.y);
    y[s].z = combine1(cf, s, h[0].z, h[1].z, h[2].z, h[3].z, u.z);
    y[s].w = combine1(cf, s, h[0].w, h[1].w, h[2].w, h[3].w, u.w);
  }
}

__device__ __forceinline__ float dot8(const float4 (&w)[2], float4 a, float4 b) {
  float p = fmul(w[0].x, a.x);
  p = ffma(w[0].y, a.y, p);
  p = ffma(w[0].z, a.z, p);
  p = ffma(w[0].w, a.w, p);
  p = ffma(w[1].x, b.x, p);
  p = ffma(w[1].y, b.y, p);
  p = ffma(w[1].z, b.z, p);
  return ffma(w[1].w, b.w, p);
}

__device__ __forceinline__ float dot4(float4 a, float4 b, float acc) {
  acc = ffma(a.x, b.x, acc);
  acc = ffma(a.y, b.y, acc);
  acc = ffma(a.z, b.z, acc);
  return ffma(a.w, b.w, acc);
}

__device__ __forceinline__ float collapse1(const float (&p)[HC_STREAMS], float h0, float h1, float h2, float h3) {
  return ffma(p[3], h3, ffma(p[2], h2, ffma(p[1], h1, fmul(p[0], h0))));
}

__device__ __forceinline__ float4 collapse4(const float (&p)[HC_STREAMS], float4 h0, float4 h1, float4 h2, float4 h3) {
  return make_float4(collapse1(p, h0.x, h1.x, h2.x, h3.x), collapse1(p, h0.y, h1.y, h2.y, h3.y),
                     collapse1(p, h0.z, h1.z, h2.z, h3.z), collapse1(p, h0.w, h1.w, h2.w, h3.w));
}

// |sum_s p_s h_s|^2 over the row from the reduced Gram matrix of the streams.
__device__ __forceinline__ float gram_norm(const float (&p)[HC_STREAMS], const float *g) {
  float d = fmul(fmul(p[0], p[0]), g[gram_index(0, 0)]);
  d = ffma(fmul(p[1], p[1]), g[gram_index(1, 1)], d);
  d = ffma(fmul(p[2], p[2]), g[gram_index(2, 2)], d);
  d = ffma(fmul(p[3], p[3]), g[gram_index(3, 3)], d);
  float o = fmul(fmul(p[0], p[1]), g[gram_index(0, 1)]);
  o = ffma(fmul(p[0], p[2]), g[gram_index(0, 2)], o);
  o = ffma(fmul(p[0], p[3]), g[gram_index(0, 3)], o);
  o = ffma(fmul(p[1], p[2]), g[gram_index(1, 2)], o);
  o = ffma(fmul(p[1], p[3]), g[gram_index(1, 3)], o);
  o = ffma(fmul(p[2], p[3]), g[gram_index(2, 3)], o);
  return fmaxf(ffma(2.0f, o, d), 0.0f);
}

struct alignas(16) MhcPeerBuffer {
  uint32_t local_cta_seq[MHC_AR_MAX_CTAS];
  uint32_t scatter_tag[MHC_AR_RING_SLOTS][MHC_AR_MAX_CTAS];
  uint32_t gather_tag[MHC_AR_RING_SLOTS][MHC_AR_MAX_CTAS];
  uint32_t zc_global_seq;
  uint32_t zc_cta_done[MHC_AR_RING_SLOTS];
  uint32_t zc_rx_ready[MHC_AR_RING_SLOTS];
  uint32_t zc_stage_tag[MHC_AR_RING_SLOTS][MHC_ZC_8CTA_BLOCKS];
  uint32_t pad[MHC_AR_MAX_CTAS - 1 - 2 * MHC_AR_RING_SLOTS - MHC_AR_RING_SLOTS * MHC_ZC_8CTA_BLOCKS];
  uint4 scatter_data[MHC_AR_RING_SLOTS][MHC_AR_MAX_CTAS][MHC_AR_MAX_PACKS_PER_CTA];
  uint4 gather_data[MHC_AR_RING_SLOTS][MHC_AR_MAX_CTAS][MHC_AR_MAX_PACKS_PER_CTA / 2];
  uint4 zc_reduced_out[MHC_AR_MAX_CTAS * MHC_AR_MAX_PACKS_PER_CTA];
};

struct alignas(16) MhcHostBridge {
  uint32_t tag[MHC_AR_RING_SLOTS][MHC_AR_NUM_ISLANDS][MHC_AR_MAX_CLIQUE][MHC_AR_MAX_CTAS];
  uint4 data[MHC_AR_RING_SLOTS][MHC_AR_NUM_ISLANDS][MHC_AR_MAX_CTAS][MHC_AR_MAX_PACKS_PER_CTA * 2];
};

struct alignas(64) MhcZcProxyBridge {
  uint32_t tx_seq[MHC_AR_RING_SLOTS];
  uint32_t tx_bytes[MHC_AR_RING_SLOTS];
  uint32_t rx_seq[MHC_AR_RING_SLOTS];
  uint32_t pad0[MHC_AR_RING_SLOTS];
  uint2 tx_data[MHC_AR_RING_SLOTS][MHC_ZC_SLOT_PACKS];
  uint2 rx_data[MHC_AR_RING_SLOTS][MHC_ZC_SLOT_PACKS];
};

struct MhcArDesc {
  void *peers[MHC_AR_MAX_CLIQUE];
  void *own;
  void *bridge;
  int32_t mode;
  int32_t clique_size;
  int32_t island;
  int32_t lane_id;
};

// Mirrored by HcFfiArgs in v100/glm5_next_mhc.rs.
struct HcArgs {
  const void *h_prev;
  void *h_new;
  const void *sub_out;
  const float *prev_state;
  const float *hc_fn;
  const __half *hc_fn_f16;
  const float *hc_scale;
  const float *hc_base;
  const float *norm_w;
  float *state;
  void *x;
  float *partials;
  unsigned long long *counters;
  int32_t rows;
  int32_t hidden;
  int32_t sinkhorn_iters;
  int32_t io;
  float rms_eps;
  float hc_eps;
  float norm_eps;
  int32_t plan;
  MhcArDesc ar;
};

__device__ __forceinline__ void mhc_st_vol_u4(uint4 *p, const uint4 &v) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 mhc_ld_vol_u4(const uint4 *p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void mhc_st_vol_u2(uint2 *p, const uint2 &v) {
  asm volatile("st.volatile.global.v2.b32 [%0], {%1, %2};" ::"l"(p), "r"(v.x),
               "r"(v.y)
               : "memory");
}

__device__ __forceinline__ uint2 mhc_ld_vol_u2(const uint2 *p) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.b32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void mhc_st_vol_u32(uint32_t *p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t mhc_ld_vol_u32(const uint32_t *p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void mhc_st_wt_u4(uint4 *p, const uint4 &v) {
  asm volatile("st.global.wt.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x),
               "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 mhc_ld_cv_u4(const uint4 *p) {
  uint4 v;
  asm volatile("ld.global.cv.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void mhc_st_wt_u32(uint32_t *p, uint32_t v) {
  asm volatile("st.global.wt.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t mhc_ld_cv_u32(const uint32_t *p) {
  uint32_t v;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void mhc_spin_pause() {
#if __CUDA_ARCH__ >= 700
  __nanosleep(BARRIER_POLL_NS);
#endif
}

__device__ __forceinline__ const MhcPeerBuffer *mhc_select_peer(const MhcArDesc &ar, int idx) {
  void *p = idx < 2 ? (idx == 0 ? ar.peers[0] : ar.peers[1])
                    : (idx == 2 ? ar.peers[2] : ar.peers[3]);
  return static_cast<const MhcPeerBuffer *>(p);
}

__device__ __forceinline__ float4 mhc_h4_to_f4(const uint2 &u) {
  const __half2 *h = reinterpret_cast<const __half2 *>(&u);
  const float2 f0 = __half22float2(h[0]);
  const float2 f1 = __half22float2(h[1]);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ uint2 mhc_f4_to_h4(const float4 &f) {
  uint2 res;
  __half2 *h = reinterpret_cast<__half2 *>(&res);
  h[0] = __floats2half2_rn(f.x, f.y);
  h[1] = __floats2half2_rn(f.z, f.w);
  return res;
}

__device__ __forceinline__ uint4 mhc_f4_to_u4(const float4 &f) {
  return make_uint4(__float_as_uint(f.x), __float_as_uint(f.y),
                    __float_as_uint(f.z), __float_as_uint(f.w));
}

__device__ __forceinline__ float4 mhc_u4_to_f4(const uint4 &u) {
  return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                     __uint_as_float(u.z), __uint_as_float(u.w));
}

__device__ __forceinline__ float4 mhc_add_f4(const float4 &a, const float4 &b) {
  return make_float4(fadd(a.x, b.x), fadd(a.y, b.y), fadd(a.z, b.z), fadd(a.w, b.w));
}

__device__ __forceinline__ float mhc_max_abs_f4(float cur, const float4 &v) {
  cur = fmaxf(cur, fabsf(v.x));
  cur = fmaxf(cur, fabsf(v.y));
  cur = fmaxf(cur, fabsf(v.z));
  return fmaxf(cur, fabsf(v.w));
}

__device__ __forceinline__ uint32_t mhc_quant_f4_i8(const float4 &v, float inv_scale) {
  const int q0 = max(-127, min(127, __float2int_rn(v.x * inv_scale)));
  const int q1 = max(-127, min(127, __float2int_rn(v.y * inv_scale)));
  const int q2 = max(-127, min(127, __float2int_rn(v.z * inv_scale)));
  const int q3 = max(-127, min(127, __float2int_rn(v.w * inv_scale)));
  return (static_cast<uint32_t>(q0 & 0xff)) |
         (static_cast<uint32_t>(q1 & 0xff) << 8) |
         (static_cast<uint32_t>(q2 & 0xff) << 16) |
         (static_cast<uint32_t>(q3 & 0xff) << 24);
}

__device__ __forceinline__ float4 mhc_dequant_i8_f4(uint32_t packed, float scale) {
  const signed char q0 = static_cast<signed char>(packed & 0xffu);
  const signed char q1 = static_cast<signed char>((packed >> 8) & 0xffu);
  const signed char q2 = static_cast<signed char>((packed >> 16) & 0xffu);
  const signed char q3 = static_cast<signed char>((packed >> 24) & 0xffu);
  return make_float4(static_cast<float>(q0) * scale, static_cast<float>(q1) * scale,
                     static_cast<float>(q2) * scale, static_cast<float>(q3) * scale);
}

// Co-resident <= 64-CTA F16 all-reduce specialized per AR_MODE to keep SM70 ptxas barrier CFG linear.
template <int AR_MODE>
__device__ __forceinline__ uint4 mhc_ar_reduce_f16_pack(const MhcArDesc &ar, int cta, int tid,
                                                        int n_packs, uint4 my_pack,
                                                        uint32_t &s_seq) {
  MhcPeerBuffer *own = static_cast<MhcPeerBuffer *>(ar.own);
  if (tid == 0) {
    // Grid-wide sequence prevents CTA desync across mixed row-count CUDA graphs.
    if constexpr (AR_MODE == MHC_AR_ISLAND_ZC || AR_MODE == MHC_AR_ISLAND_ZC_I8) {
      const uint32_t next = mhc_ld_vol_u32(&own->zc_global_seq) + 1u;
      s_seq = next == 0u ? static_cast<uint32_t>(MHC_AR_RING_SLOTS) : next;
    } else {
      const uint32_t next = own->local_cta_seq[cta] + 1u;
      const uint32_t seq_val = next == 0u ? static_cast<uint32_t>(MHC_AR_RING_SLOTS) : next;
      own->local_cta_seq[cta] = seq_val;
      s_seq = seq_val;
    }
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const int slot = static_cast<int>(seq & MHC_AR_RING_MASK);
  const int k = ar.clique_size;

  if (tid < n_packs) {
    mhc_st_vol_u4(&own->scatter_data[slot][cta][tid], my_pack);
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    mhc_st_vol_u32(&own->scatter_tag[slot][cta], seq);
  }
  if (tid < k) {
    const MhcPeerBuffer *peer = mhc_select_peer(ar, tid);
    while (mhc_ld_vol_u32(&peer->scatter_tag[slot][cta]) != seq) {
      mhc_spin_pause();
    }
    __threadfence_system();
  }
  __syncthreads();

  if constexpr (AR_MODE == MHC_AR_CLIQUE) {
    if (tid >= n_packs) {
      return make_uint4(0u, 0u, 0u, 0u);
    }
    float4 sum_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int p = 0; p < k; ++p) {
      const uint4 raw = mhc_ld_vol_u4(&mhc_select_peer(ar, p)->scatter_data[slot][cta][tid]);
      sum_lo = mhc_add_f4(sum_lo, mhc_h4_to_f4(make_uint2(raw.x, raw.y)));
      sum_hi = mhc_add_f4(sum_hi, mhc_h4_to_f4(make_uint2(raw.z, raw.w)));
    }
    const uint2 h_lo = mhc_f4_to_h4(sum_lo);
    const uint2 h_hi = mhc_f4_to_h4(sum_hi);
    return make_uint4(h_lo.x, h_lo.y, h_hi.x, h_hi.y);
  } else {
    const int stripe_packs = n_packs / k;
    const int stripe_vecs = stripe_packs * 2;
    if constexpr (AR_MODE == MHC_AR_ISLAND_ZC_I8) {
      const int n_sbs = (stripe_packs + MHC_I8_IN_PACKS - 1) / MHC_I8_IN_PACKS;
      const int sb = tid >> 3;
      const int g = tid & (MHC_I8_GROUPS - 1);
      const int warp_base = tid & ~(MHC_I8_GROUPS - 1);
      const int p0 = sb * MHC_I8_IN_PACKS + g * 2;
      const int p1 = p0 + 1;
      float4 sum0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      MhcZcProxyBridge *zc = static_cast<MhcZcProxyBridge *>(ar.bridge);
      uint4 *zc_tx4 = reinterpret_cast<uint4 *>(zc->tx_data[slot]);
      const uint4 *zc_rx4 = reinterpret_cast<const uint4 *>(zc->rx_data[slot]);
      uint32_t s_bits = 0u;
      if (sb < n_sbs) {
        if (p0 < stripe_packs) {
          const int pack_idx = ar.lane_id * stripe_packs + p0;
          for (int p = 0; p < k; ++p) {
            const int src_p = (ar.lane_id + p) % k;
            const uint4 raw = mhc_ld_vol_u4(&mhc_select_peer(ar, src_p)->scatter_data[slot][cta][pack_idx]);
            sum0_lo = mhc_add_f4(sum0_lo, mhc_h4_to_f4(make_uint2(raw.x, raw.y)));
            sum0_hi = mhc_add_f4(sum0_hi, mhc_h4_to_f4(make_uint2(raw.z, raw.w)));
          }
        }
        if (p1 < stripe_packs) {
          const int pack_idx = ar.lane_id * stripe_packs + p1;
          for (int p = 0; p < k; ++p) {
            const int src_p = (ar.lane_id + p) % k;
            const uint4 raw = mhc_ld_vol_u4(&mhc_select_peer(ar, src_p)->scatter_data[slot][cta][pack_idx]);
            sum1_lo = mhc_add_f4(sum1_lo, mhc_h4_to_f4(make_uint2(raw.x, raw.y)));
            sum1_hi = mhc_add_f4(sum1_hi, mhc_h4_to_f4(make_uint2(raw.z, raw.w)));
          }
        }
        float max_abs = mhc_max_abs_f4(0.0f, sum0_lo);
        max_abs = mhc_max_abs_f4(max_abs, sum0_hi);
        max_abs = mhc_max_abs_f4(max_abs, sum1_lo);
        max_abs = mhc_max_abs_f4(max_abs, sum1_hi);
        const __half scale_h = __float2half(max_abs * (1.0f / 127.0f));
        const float scale_f = __half2float(scale_h);
        const float inv_scale = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;
        const int q_base = (cta * n_sbs + sb) * MHC_I8_OUT_PACKS;
        mhc_st_wt_u4(zc_tx4 + q_base + g,
                     make_uint4(mhc_quant_f4_i8(sum0_lo, inv_scale), mhc_quant_f4_i8(sum0_hi, inv_scale),
                                mhc_quant_f4_i8(sum1_lo, inv_scale), mhc_quant_f4_i8(sum1_hi, inv_scale)));
        s_bits = static_cast<uint32_t>(__half_as_ushort(scale_h));
      }
      uint32_t packed_scales[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t lo = __shfl_sync(FULL_MASK, s_bits, warp_base + w * 2);
        const uint32_t hi = __shfl_sync(FULL_MASK, s_bits, warp_base + w * 2 + 1);
        packed_scales[w] = lo | (hi << 16);
      }
      if (sb < n_sbs && g == 0) {
        const int q_base = (cta * n_sbs + sb) * MHC_I8_OUT_PACKS;
        mhc_st_wt_u4(zc_tx4 + q_base + MHC_I8_GROUPS,
                     make_uint4(packed_scales[0], packed_scales[1], packed_scales[2], packed_scales[3]));
      }
      __syncthreads();
      if (tid == 0) {
        const uint32_t tx_bytes =
            static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(n_sbs * MHC_I8_OUT_PACKS) *
            static_cast<uint32_t>(sizeof(uint4));
        if (gridDim.x == 1u) {
          mhc_st_vol_u32(&own->zc_global_seq, seq);
          mhc_st_wt_u32(&zc->tx_bytes[slot], tx_bytes);
          __threadfence_system();
          mhc_st_wt_u32(&zc->tx_seq[slot], seq);
          while (mhc_ld_cv_u32(&zc->rx_seq[slot]) != seq) {
            mhc_spin_pause();
          }
          __threadfence_system();
        } else {
          __threadfence_system();
          const uint32_t done = atomicAdd(&own->zc_cta_done[slot], 1u) + 1u;
          if (done == gridDim.x) {
            mhc_st_vol_u32(&own->zc_cta_done[slot], 0u);
            mhc_st_vol_u32(&own->zc_global_seq, seq);
            mhc_st_wt_u32(&zc->tx_bytes[slot], tx_bytes);
            __threadfence_system();
            mhc_st_wt_u32(&zc->tx_seq[slot], seq);
            while (mhc_ld_cv_u32(&zc->rx_seq[slot]) != seq) {
              mhc_spin_pause();
            }
            __threadfence_system();
            mhc_st_vol_u32(&own->zc_rx_ready[slot], seq);
          } else {
            while (mhc_ld_vol_u32(&own->zc_rx_ready[slot]) != seq) {
              mhc_spin_pause();
            }
            __threadfence_system();
          }
        }
      }
      __syncthreads();
      const uint4 scales_u4 = (sb < n_sbs && g == 0)
                                  ? mhc_ld_cv_u4(zc_rx4 + (cta * n_sbs + sb) * MHC_I8_OUT_PACKS + MHC_I8_GROUPS)
                                  : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t sx = __shfl_sync(FULL_MASK, scales_u4.x, warp_base);
      const uint32_t sy = __shfl_sync(FULL_MASK, scales_u4.y, warp_base);
      const uint32_t sz = __shfl_sync(FULL_MASK, scales_u4.z, warp_base);
      const uint32_t sw = __shfl_sync(FULL_MASK, scales_u4.w, warp_base);
      if (sb < n_sbs) {
        const int q_base = (cta * n_sbs + sb) * MHC_I8_OUT_PACKS;
        const uint32_t sword = (g < 4) ? ((g < 2) ? sx : sy) : ((g < 6) ? sz : sw);
        const unsigned short s_h16 =
            static_cast<unsigned short>((g & 1) ? (sword >> 16) : (sword & 0xffffu));
        const float scale = __half2float(__ushort_as_half(s_h16));
        const uint4 rem_q = mhc_ld_cv_u4(zc_rx4 + q_base + g);
        if (p0 < stripe_packs) {
          const float4 rem_lo = mhc_dequant_i8_f4(rem_q.x, scale);
          const float4 rem_hi = mhc_dequant_i8_f4(rem_q.y, scale);
          const float4 tot_lo = (ar.island == 0) ? mhc_add_f4(sum0_lo, rem_lo) : mhc_add_f4(rem_lo, sum0_lo);
          const float4 tot_hi = (ar.island == 0) ? mhc_add_f4(sum0_hi, rem_hi) : mhc_add_f4(rem_hi, sum0_hi);
          const uint2 h0 = mhc_f4_to_h4(tot_lo);
          const uint2 h1 = mhc_f4_to_h4(tot_hi);
          mhc_st_vol_u4(&own->gather_data[slot][cta][p0], make_uint4(h0.x, h0.y, h1.x, h1.y));
        }
        if (p1 < stripe_packs) {
          const float4 rem_lo = mhc_dequant_i8_f4(rem_q.z, scale);
          const float4 rem_hi = mhc_dequant_i8_f4(rem_q.w, scale);
          const float4 tot_lo = (ar.island == 0) ? mhc_add_f4(sum1_lo, rem_lo) : mhc_add_f4(rem_lo, sum1_lo);
          const float4 tot_hi = (ar.island == 0) ? mhc_add_f4(sum1_hi, rem_hi) : mhc_add_f4(rem_hi, sum1_hi);
          const uint2 h0 = mhc_f4_to_h4(tot_lo);
          const uint2 h1 = mhc_f4_to_h4(tot_hi);
          mhc_st_vol_u4(&own->gather_data[slot][cta][p1], make_uint4(h0.x, h0.y, h1.x, h1.y));
        }
      }
    } else if constexpr (AR_MODE == MHC_AR_ISLAND_ZC) {
      float4 local_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 local_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      MhcZcProxyBridge *zc = static_cast<MhcZcProxyBridge *>(ar.bridge);
      uint4 *zc_tx4 = reinterpret_cast<uint4 *>(zc->tx_data[slot]);
      const uint4 *zc_rx4 = reinterpret_cast<const uint4 *>(zc->rx_data[slot]);
      const int tx_pack_off = cta * stripe_packs + tid;
      if (tid < stripe_packs) {
        const int pack_idx = ar.lane_id * stripe_packs + tid;
        for (int p = 0; p < k; ++p) {
          const int src_p = (ar.lane_id + p) % k;
          const uint4 raw = mhc_ld_vol_u4(&mhc_select_peer(ar, src_p)->scatter_data[slot][cta][pack_idx]);
          local_lo = mhc_add_f4(local_lo, mhc_h4_to_f4(make_uint2(raw.x, raw.y)));
          local_hi = mhc_add_f4(local_hi, mhc_h4_to_f4(make_uint2(raw.z, raw.w)));
        }
        const uint2 h0 = mhc_f4_to_h4(local_lo);
        const uint2 h1 = mhc_f4_to_h4(local_hi);
        mhc_st_wt_u4(zc_tx4 + tx_pack_off, make_uint4(h0.x, h0.y, h1.x, h1.y));
      }
      __syncthreads();
      if (tid == 0) {
        if (gridDim.x == 1u) {
          mhc_st_vol_u32(&own->zc_global_seq, seq);
          mhc_st_wt_u32(&zc->tx_bytes[slot],
                        static_cast<uint32_t>(stripe_packs) * static_cast<uint32_t>(sizeof(uint4)));
          __threadfence_system();
          mhc_st_wt_u32(&zc->tx_seq[slot], seq);
          while (mhc_ld_cv_u32(&zc->rx_seq[slot]) != seq) {
            mhc_spin_pause();
          }
          __threadfence_system();
        } else {
          __threadfence_system();
          const uint32_t done = atomicAdd(&own->zc_cta_done[slot], 1u) + 1u;
          if (done == gridDim.x) {
            mhc_st_vol_u32(&own->zc_cta_done[slot], 0u);
            mhc_st_vol_u32(&own->zc_global_seq, seq);
            mhc_st_wt_u32(&zc->tx_bytes[slot],
                          static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(stripe_packs) *
                              static_cast<uint32_t>(sizeof(uint4)));
            __threadfence_system();
            mhc_st_wt_u32(&zc->tx_seq[slot], seq);
            while (mhc_ld_cv_u32(&zc->rx_seq[slot]) != seq) {
              mhc_spin_pause();
            }
            __threadfence_system();
            mhc_st_vol_u32(&own->zc_rx_ready[slot], seq);
          } else {
            while (mhc_ld_vol_u32(&own->zc_rx_ready[slot]) != seq) {
              mhc_spin_pause();
            }
            __threadfence_system();
          }
        }
      }
      __syncthreads();
      if (tid < stripe_packs) {
        const uint4 rem = mhc_ld_cv_u4(zc_rx4 + tx_pack_off);
        const float4 rem_lo = mhc_h4_to_f4(make_uint2(rem.x, rem.y));
        const float4 rem_hi = mhc_h4_to_f4(make_uint2(rem.z, rem.w));
        const float4 tot_lo =
            (ar.island == 0) ? mhc_add_f4(local_lo, rem_lo) : mhc_add_f4(rem_lo, local_lo);
        const float4 tot_hi =
            (ar.island == 0) ? mhc_add_f4(local_hi, rem_hi) : mhc_add_f4(rem_hi, local_hi);
        const uint2 h0 = mhc_f4_to_h4(tot_lo);
        const uint2 h1 = mhc_f4_to_h4(tot_hi);
        mhc_st_vol_u4(&own->gather_data[slot][cta][tid], make_uint4(h0.x, h0.y, h1.x, h1.y));
      }
    } else {
      float4 local_sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (tid < stripe_vecs) {
        const int vec_idx = ar.lane_id * stripe_vecs + tid;
        for (int p = 0; p < k; ++p) {
          const uint2 raw = mhc_ld_vol_u2(
              reinterpret_cast<const uint2 *>(mhc_select_peer(ar, p)->scatter_data[slot][cta]) + vec_idx);
          local_sum = mhc_add_f4(local_sum, mhc_h4_to_f4(raw));
        }
      }
      MhcHostBridge *bridge = static_cast<MhcHostBridge *>(ar.bridge);
      if (tid < stripe_vecs) {
        const int vec_idx = ar.lane_id * stripe_vecs + tid;
        mhc_st_wt_u4(&bridge->data[slot][ar.island][cta][vec_idx], mhc_f4_to_u4(local_sum));
      }
      __syncthreads();
      if (tid == 0) {
        __threadfence_system();
        mhc_st_wt_u32(&bridge->tag[slot][ar.island][ar.lane_id][cta], seq);
        __threadfence_system();
        const int rem_island = 1 - ar.island;
        while (mhc_ld_cv_u32(&bridge->tag[slot][rem_island][ar.lane_id][cta]) != seq) {
          mhc_spin_pause();
        }
        __threadfence_system();
      }
      __syncthreads();
      if (tid < stripe_vecs) {
        const int vec_idx = ar.lane_id * stripe_vecs + tid;
        const float4 rem_sum =
            mhc_u4_to_f4(mhc_ld_cv_u4(&bridge->data[slot][1 - ar.island][cta][vec_idx]));
        const float4 total =
            (ar.island == 0) ? mhc_add_f4(local_sum, rem_sum) : mhc_add_f4(rem_sum, local_sum);
        mhc_st_vol_u2(reinterpret_cast<uint2 *>(own->gather_data[slot][cta]) + tid,
                      mhc_f4_to_h4(total));
      }
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence_system();
      mhc_st_vol_u32(&own->gather_tag[slot][cta], seq);
    }
    if (tid < k) {
      const MhcPeerBuffer *peer = mhc_select_peer(ar, tid);
      while (mhc_ld_vol_u32(&peer->gather_tag[slot][cta]) != seq) {
        mhc_spin_pause();
      }
      __threadfence_system();
    }
    __syncthreads();

    if (tid >= n_packs) {
      return make_uint4(0u, 0u, 0u, 0u);
    }
    const int src_lane = tid / stripe_packs;
    const int src_idx = tid % stripe_packs;
    return mhc_ld_vol_u4(&mhc_select_peer(ar, src_lane)->gather_data[slot][cta][src_idx]);
  }
}

// Reduces all `total_packs` (up to 512 = 64 rows x 8 packs) for CTA `cta` in one cross-island round-trip.
template <int AR_MODE>
__device__ __forceinline__ int mhc_ar_reduce_f16_wide(const MhcArDesc &ar, int cta, int tid,
                                                      const __half *sub, int rows, int hidden,
                                                      int d0, uint32_t &s_seq, int &out_stripe_packs) {
  MhcPeerBuffer *own = static_cast<MhcPeerBuffer *>(ar.own);
  if (tid == 0) {
    if constexpr (AR_MODE == MHC_AR_ISLAND_ZC || AR_MODE == MHC_AR_ISLAND_ZC_I8) {
      const uint32_t next = mhc_ld_vol_u32(&own->zc_global_seq) + 1u;
      s_seq = next == 0u ? static_cast<uint32_t>(MHC_AR_RING_SLOTS) : next;
    } else {
      const uint32_t next = own->local_cta_seq[cta] + 1u;
      const uint32_t seq_val = next == 0u ? static_cast<uint32_t>(MHC_AR_RING_SLOTS) : next;
      own->local_cta_seq[cta] = seq_val;
      s_seq = seq_val;
    }
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const int slot = static_cast<int>(seq & MHC_AR_RING_MASK);
  const int k = ar.clique_size;
  const int total_packs = rows * MHC_AR_SPLIT_PACKS_PER_ROW;

  for (int p = tid; p < total_packs; p += BLOCK_THREADS) {
    const int rt = p / MHC_AR_SPLIT_PACKS_PER_ROW;
    const int pk = p % MHC_AR_SPLIT_PACKS_PER_ROW;
    const uint4 val = *reinterpret_cast<const uint4 *>(
        sub + static_cast<size_t>(rt) * hidden + d0 + 8 * pk);
    mhc_st_vol_u4(&own->scatter_data[slot][cta][p], val);
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    mhc_st_vol_u32(&own->scatter_tag[slot][cta], seq);
  }
  if (tid < k) {
    const MhcPeerBuffer *peer = mhc_select_peer(ar, tid);
    while (mhc_ld_vol_u32(&peer->scatter_tag[slot][cta]) != seq) {
      mhc_spin_pause();
    }
    __threadfence_system();
  }
  __syncthreads();

  const int stripe_packs = total_packs / k;
  out_stripe_packs = stripe_packs;
  if constexpr (AR_MODE == MHC_AR_CLIQUE) {
    return slot;
  } else {
    const int stripe_vecs = stripe_packs * 2;
    if constexpr (AR_MODE == MHC_AR_ISLAND_ZC_I8) {
      // BLOCK_THREADS=256 covers up to 32 superblocks (512 stripe_packs = 256 rows at k=4) in one pass.
      const int n_sbs = (stripe_packs + MHC_I8_IN_PACKS - 1) / MHC_I8_IN_PACKS;
      const int sb = tid >> 3;
      const int g = tid & (MHC_I8_GROUPS - 1);
      const int warp_base = tid & ~(MHC_I8_GROUPS - 1);
      const int p0 = sb * MHC_I8_IN_PACKS + g * 2;
      const int p1 = p0 + 1;
      float4 sum0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sum1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      MhcZcProxyBridge *zc = static_cast<MhcZcProxyBridge *>(ar.bridge);
      uint4 *zc_tx4 = reinterpret_cast<uint4 *>(zc->tx_data[slot]);
      const uint4 *zc_rx4 = reinterpret_cast<const uint4 *>(zc->rx_data[slot]);
      uint32_t s_bits = 0u;
      if (sb < n_sbs) {
        if (p0 < stripe_packs) {
          const int pack_idx = ar.lane_id * stripe_packs + p0;
          for (int p = 0; p < k; ++p) {
            const int src_p = (ar.lane_id + p) % k;
            const uint4 raw = mhc_ld_vol_u4(&mhc_select_peer(ar, src_p)->scatter_data[slot][cta][pack_idx]);
            sum0_lo = mhc_add_f4(sum0_lo, mhc_h4_to_f4(make_uint2(raw.x, raw.y)));
            sum0_hi = mhc_add_f4(sum0_hi, mhc_h4_to_f4(make_uint2(raw.z, raw.w)));
          }
        }
        if (p1 < stripe_packs) {
          const int pack_idx = ar.lane_id * stripe_packs + p1;
          for (int p = 0; p < k; ++p) {
            const int src_p = (ar.lane_id + p) % k;
            const uint4 raw = mhc_ld_vol_u4(&mhc_select_peer(ar, src_p)->scatter_data[slot][cta][pack_idx]);
            sum1_lo = mhc_add_f4(sum1_lo, mhc_h4_to_f4(make_uint2(raw.x, raw.y)));
            sum1_hi = mhc_add_f4(sum1_hi, mhc_h4_to_f4(make_uint2(raw.z, raw.w)));
          }
        }
        float max_abs = mhc_max_abs_f4(0.0f, sum0_lo);
        max_abs = mhc_max_abs_f4(max_abs, sum0_hi);
        max_abs = mhc_max_abs_f4(max_abs, sum1_lo);
        max_abs = mhc_max_abs_f4(max_abs, sum1_hi);
        const __half scale_h = __float2half(max_abs * (1.0f / 127.0f));
        const float scale_f = __half2float(scale_h);
        const float inv_scale = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;
        const int q_base = (cta * n_sbs + sb) * MHC_I8_OUT_PACKS;
        mhc_st_wt_u4(zc_tx4 + q_base + g,
                     make_uint4(mhc_quant_f4_i8(sum0_lo, inv_scale), mhc_quant_f4_i8(sum0_hi, inv_scale),
                                mhc_quant_f4_i8(sum1_lo, inv_scale), mhc_quant_f4_i8(sum1_hi, inv_scale)));
        s_bits = static_cast<uint32_t>(__half_as_ushort(scale_h));
      }
      uint32_t packed_scales[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t lo = __shfl_sync(FULL_MASK, s_bits, warp_base + w * 2);
        const uint32_t hi = __shfl_sync(FULL_MASK, s_bits, warp_base + w * 2 + 1);
        packed_scales[w] = lo | (hi << 16);
      }
      if (sb < n_sbs && g == 0) {
        const int q_base = (cta * n_sbs + sb) * MHC_I8_OUT_PACKS;
        mhc_st_wt_u4(zc_tx4 + q_base + MHC_I8_GROUPS,
                     make_uint4(packed_scales[0], packed_scales[1], packed_scales[2], packed_scales[3]));
      }
      __syncthreads();
      if (tid == 0) {
        __threadfence_system();
        const uint32_t done = atomicAdd(&own->zc_cta_done[slot], 1u) + 1u;
        if (done == gridDim.x) {
          mhc_st_vol_u32(&own->zc_cta_done[slot], 0u);
          mhc_st_vol_u32(&own->zc_global_seq, seq);
          mhc_st_wt_u32(&zc->tx_bytes[slot],
                        static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(n_sbs * MHC_I8_OUT_PACKS) *
                            static_cast<uint32_t>(sizeof(uint4)));
          __threadfence_system();
          mhc_st_wt_u32(&zc->tx_seq[slot], seq);
          while (mhc_ld_cv_u32(&zc->rx_seq[slot]) != seq) {
            mhc_spin_pause();
          }
          __threadfence_system();
          mhc_st_vol_u32(&own->zc_rx_ready[slot], seq);
        } else {
          while (mhc_ld_vol_u32(&own->zc_rx_ready[slot]) != seq) {
            mhc_spin_pause();
          }
          __threadfence_system();
        }
      }
      __syncthreads();
      const uint4 scales_u4 = (sb < n_sbs && g == 0)
                                  ? mhc_ld_cv_u4(zc_rx4 + (cta * n_sbs + sb) * MHC_I8_OUT_PACKS + MHC_I8_GROUPS)
                                  : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t sx = __shfl_sync(FULL_MASK, scales_u4.x, warp_base);
      const uint32_t sy = __shfl_sync(FULL_MASK, scales_u4.y, warp_base);
      const uint32_t sz = __shfl_sync(FULL_MASK, scales_u4.z, warp_base);
      const uint32_t sw = __shfl_sync(FULL_MASK, scales_u4.w, warp_base);
      if (sb < n_sbs) {
        const int q_base = (cta * n_sbs + sb) * MHC_I8_OUT_PACKS;
        const uint32_t sword = (g < 4) ? ((g < 2) ? sx : sy) : ((g < 6) ? sz : sw);
        const unsigned short s_h16 =
            static_cast<unsigned short>((g & 1) ? (sword >> 16) : (sword & 0xffffu));
        const float scale = __half2float(__ushort_as_half(s_h16));
        const uint4 rem_q = mhc_ld_cv_u4(zc_rx4 + q_base + g);
        if (p0 < stripe_packs) {
          const float4 rem_lo = mhc_dequant_i8_f4(rem_q.x, scale);
          const float4 rem_hi = mhc_dequant_i8_f4(rem_q.y, scale);
          const float4 tot_lo = (ar.island == 0) ? mhc_add_f4(sum0_lo, rem_lo) : mhc_add_f4(rem_lo, sum0_lo);
          const float4 tot_hi = (ar.island == 0) ? mhc_add_f4(sum0_hi, rem_hi) : mhc_add_f4(rem_hi, sum0_hi);
          const uint2 h0 = mhc_f4_to_h4(tot_lo);
          const uint2 h1 = mhc_f4_to_h4(tot_hi);
          mhc_st_vol_u4(&own->gather_data[slot][cta][p0], make_uint4(h0.x, h0.y, h1.x, h1.y));
        }
        if (p1 < stripe_packs) {
          const float4 rem_lo = mhc_dequant_i8_f4(rem_q.z, scale);
          const float4 rem_hi = mhc_dequant_i8_f4(rem_q.w, scale);
          const float4 tot_lo = (ar.island == 0) ? mhc_add_f4(sum1_lo, rem_lo) : mhc_add_f4(rem_lo, sum1_lo);
          const float4 tot_hi = (ar.island == 0) ? mhc_add_f4(sum1_hi, rem_hi) : mhc_add_f4(rem_hi, sum1_hi);
          const uint2 h0 = mhc_f4_to_h4(tot_lo);
          const uint2 h1 = mhc_f4_to_h4(tot_hi);
          mhc_st_vol_u4(&own->gather_data[slot][cta][p1], make_uint4(h0.x, h0.y, h1.x, h1.y));
        }
      }
    } else if constexpr (AR_MODE == MHC_AR_ISLAND_ZC) {
      float4 local_lo[2];
      float4 local_hi[2];
      MhcZcProxyBridge *zc = static_cast<MhcZcProxyBridge *>(ar.bridge);
      uint4 *zc_tx4 = reinterpret_cast<uint4 *>(zc->tx_data[slot]);
      const uint4 *zc_rx4 = reinterpret_cast<const uint4 *>(zc->rx_data[slot]);
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int sidx = tid + it * BLOCK_THREADS;
        local_lo[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        local_hi[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (sidx < stripe_packs) {
          const int pack_idx = ar.lane_id * stripe_packs + sidx;
          for (int p = 0; p < k; ++p) {
            const int src_p = (ar.lane_id + p) % k;
            const uint4 raw = mhc_ld_vol_u4(&mhc_select_peer(ar, src_p)->scatter_data[slot][cta][pack_idx]);
            local_lo[it] = mhc_add_f4(local_lo[it], mhc_h4_to_f4(make_uint2(raw.x, raw.y)));
            local_hi[it] = mhc_add_f4(local_hi[it], mhc_h4_to_f4(make_uint2(raw.z, raw.w)));
          }
          const uint2 h0 = mhc_f4_to_h4(local_lo[it]);
          const uint2 h1 = mhc_f4_to_h4(local_hi[it]);
          mhc_st_wt_u4(zc_tx4 + cta * stripe_packs + sidx, make_uint4(h0.x, h0.y, h1.x, h1.y));
        }
      }
      __syncthreads();
      if (tid == 0) {
        __threadfence_system();
        const uint32_t done = atomicAdd(&own->zc_cta_done[slot], 1u) + 1u;
        if (done == gridDim.x) {
          mhc_st_vol_u32(&own->zc_cta_done[slot], 0u);
          mhc_st_vol_u32(&own->zc_global_seq, seq);
          mhc_st_wt_u32(&zc->tx_bytes[slot],
                        static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(stripe_packs) *
                            static_cast<uint32_t>(sizeof(uint4)));
          __threadfence_system();
          mhc_st_wt_u32(&zc->tx_seq[slot], seq);
          while (mhc_ld_cv_u32(&zc->rx_seq[slot]) != seq) {
            mhc_spin_pause();
          }
          __threadfence_system();
          mhc_st_vol_u32(&own->zc_rx_ready[slot], seq);
        } else {
          while (mhc_ld_vol_u32(&own->zc_rx_ready[slot]) != seq) {
            mhc_spin_pause();
          }
          __threadfence_system();
        }
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int sidx = tid + it * BLOCK_THREADS;
        if (sidx < stripe_packs) {
          const uint4 rem = mhc_ld_cv_u4(zc_rx4 + cta * stripe_packs + sidx);
          const float4 rem_lo = mhc_h4_to_f4(make_uint2(rem.x, rem.y));
          const float4 rem_hi = mhc_h4_to_f4(make_uint2(rem.z, rem.w));
          const float4 tot_lo =
              (ar.island == 0) ? mhc_add_f4(local_lo[it], rem_lo) : mhc_add_f4(rem_lo, local_lo[it]);
          const float4 tot_hi =
              (ar.island == 0) ? mhc_add_f4(local_hi[it], rem_hi) : mhc_add_f4(rem_hi, local_hi[it]);
          const uint2 h0 = mhc_f4_to_h4(tot_lo);
          const uint2 h1 = mhc_f4_to_h4(tot_hi);
          mhc_st_vol_u4(&own->gather_data[slot][cta][sidx], make_uint4(h0.x, h0.y, h1.x, h1.y));
        }
      }
    } else {
      float4 local_sum[4];
      MhcHostBridge *bridge = static_cast<MhcHostBridge *>(ar.bridge);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int sidx = tid + it * BLOCK_THREADS;
        local_sum[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (sidx < stripe_vecs) {
          const int vec_idx = ar.lane_id * stripe_vecs + sidx;
          for (int p = 0; p < k; ++p) {
            const uint2 raw = mhc_ld_vol_u2(
                reinterpret_cast<const uint2 *>(mhc_select_peer(ar, p)->scatter_data[slot][cta]) + vec_idx);
            local_sum[it] = mhc_add_f4(local_sum[it], mhc_h4_to_f4(raw));
          }
          mhc_st_wt_u4(&bridge->data[slot][ar.island][cta][vec_idx], mhc_f4_to_u4(local_sum[it]));
        }
      }
      __syncthreads();
      if (tid == 0) {
        __threadfence_system();
        mhc_st_wt_u32(&bridge->tag[slot][ar.island][ar.lane_id][cta], seq);
        __threadfence_system();
        const int rem_island = 1 - ar.island;
        while (mhc_ld_cv_u32(&bridge->tag[slot][rem_island][ar.lane_id][cta]) != seq) {
          mhc_spin_pause();
        }
        __threadfence_system();
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int sidx = tid + it * BLOCK_THREADS;
        if (sidx < stripe_vecs) {
          const int vec_idx = ar.lane_id * stripe_vecs + sidx;
          const float4 rem_sum =
              mhc_u4_to_f4(mhc_ld_cv_u4(&bridge->data[slot][1 - ar.island][cta][vec_idx]));
          const float4 total =
              (ar.island == 0) ? mhc_add_f4(local_sum[it], rem_sum) : mhc_add_f4(rem_sum, local_sum[it]);
          mhc_st_vol_u2(reinterpret_cast<uint2 *>(own->gather_data[slot][cta]) + sidx,
                        mhc_f4_to_h4(total));
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence_system();
      mhc_st_vol_u32(&own->gather_tag[slot][cta], seq);
    }
    if (tid < k) {
      const MhcPeerBuffer *peer = mhc_select_peer(ar, tid);
      while (mhc_ld_vol_u32(&peer->gather_tag[slot][cta]) != seq) {
        mhc_spin_pause();
      }
      __threadfence_system();
    }
    __syncthreads();
    return slot;
  }
}

// The barrier kernel keeps a row's splits of one column together so its reduce reads them as two vec4 loads; the
// walking kernel keeps a split's columns together so its finish kernel reads a column per lane.
__device__ __forceinline__ size_t part_index(int row, int col, int splits, int split) {
  return (static_cast<size_t>(row) * PCOLS + col) * splits + split;
}

__device__ __forceinline__ size_t part_index_rows(int row, int col, int splits, int split) {
  return (static_cast<size_t>(row) * splits + split) * PSTRIDE + col;
}

template <int TT>
struct FinishSmem {
  float grp[TT][REDUCE_GROUPS][PCOLS];
  float tot[TT][PCOLS];
  float pre[TT][HC_STREAMS];
  float rstd[TT];
  float base[STATE_FLOATS];
  float scale[3];
};

__device__ __forceinline__ float group_sum(const float *col, int s0, int glen, int splits) {
  float p[MAX_GROUP_LEN];
#pragma unroll
  for (int k = 0; k < MAX_GROUP_LEN; ++k) {
    p[k] = k < glen && s0 + k < splits ? __ldcg(col + static_cast<size_t>(k) * PSTRIDE) : 0.0f;
  }
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < MAX_GROUP_LEN; ++k) {
    acc = k < glen && s0 + k < splits ? fadd(acc, p[k]) : acc;
  }
  return acc;
}

__device__ __forceinline__ void write_state(const HcArgs &a, int row, const float (&z)[STATE_FLOATS], bool with_pre);

template <int TT>
__device__ __forceinline__ void row_logits(const HcArgs &a, FinishSmem<TT> &f, int row, float (&z)[STATE_FLOATS]) {
  const int hidden = a.hidden;
  const float *tot = f.tot[row];
  const float *gm = tot + PART_GRAM;
  const float sh = fadd(fadd(gm[gram_index(0, 0)], gm[gram_index(1, 1)]), fadd(gm[gram_index(2, 2)], gm[gram_index(3, 3)]));
  const float inv_rms = rsqrt_ieee(fadd(fdiv(sh, static_cast<float>(HC_STREAMS * hidden)), a.rms_eps));
#pragma unroll
  for (int o = 0; o < STATE_FLOATS; ++o) {
    z[o] = ffma(fmul(tot[o], inv_rms), f.scale[scale_part(o)], f.base[o]);
  }
  float p[HC_STREAMS];
#pragma unroll
  for (int j = 0; j < HC_STREAMS; ++j) {
    p[j] = fadd(sigmoid_f32(z[j]), a.hc_eps);
    f.pre[row][j] = p[j];
  }
  f.rstd[row] = rsqrt_ieee(fadd(fdiv(gram_norm(p, gm), static_cast<float>(hidden)), a.norm_eps));
}

template <int TT>
__device__ __forceinline__ float row_inv_rms(const HcArgs &a, const FinishSmem<TT> &f, int row) {
  const float *gm = f.tot[row] + PART_GRAM;
  const float sh = fadd(fadd(gm[gram_index(0, 0)], gm[gram_index(1, 1)]), fadd(gm[gram_index(2, 2)], gm[gram_index(3, 3)]));
  return rsqrt_ieee(fadd(fdiv(sh, static_cast<float>(HC_STREAMS * a.hidden)), a.rms_eps));
}

// pre and rstd of one row, which is all the x path needs; write_comb does the Sinkhorn half of the state.
template <int TT>
__device__ __forceinline__ void row_pre(const HcArgs &a, FinishSmem<TT> &f, int row) {
  const float *tot = f.tot[row];
  const float inv_rms = row_inv_rms<TT>(a, f, row);
  float p[HC_STREAMS];
#pragma unroll
  for (int j = 0; j < HC_STREAMS; ++j) {
    p[j] = fadd(sigmoid_f32(ffma(fmul(tot[j], inv_rms), f.scale[0], f.base[j])), a.hc_eps);
    f.pre[row][j] = p[j];
  }
  f.rstd[row] = rsqrt_ieee(fadd(fdiv(gram_norm(p, tot + PART_GRAM), static_cast<float>(a.hidden)), a.norm_eps));
}

template <int TT>
__device__ __forceinline__ void write_comb(const HcArgs &a, const FinishSmem<TT> &f, int row, int out_row) {
  const float *tot = f.tot[row];
  const float inv_rms = row_inv_rms<TT>(a, f, row);
  float z[STATE_FLOATS];
#pragma unroll
  for (int o = 0; o < STATE_FLOATS; ++o) {
    z[o] = ffma(fmul(tot[o], inv_rms), f.scale[scale_part(o)], f.base[o]);
  }
  write_state(a, out_row, z, false);
}

// One load burst of the partials, the group sums and their tree through shuffles; leaves the column totals in smem.
template <int TT>
__device__ __forceinline__ void reduce_partials(const HcArgs &a, int t0, int n_tok, FinishSmem<TT> &f) {
  constexpr int ROUNDS = (TT * PCOLS * REDUCE_GROUPS + BLOCK_THREADS - 1) / BLOCK_THREADS;
  const int tid = threadIdx.x;
  const int splits = a.hidden / SPLIT_D;
  const int glen = (splits + REDUCE_GROUPS - 1) / REDUCE_GROUPS;
  const int items = n_tok * PCOLS * REDUCE_GROUPS;
  const int g = tid % REDUCE_GROUPS;
  // Stream one round at a time so TT=8 stays spill-free in single-launch mode.
#pragma unroll 1
  for (int r = 0; r < ROUNDS; ++r) {
    float p[MAX_GROUP_LEN];
    const int i = tid + r * BLOCK_THREADS;
    const int tc = i / REDUCE_GROUPS;
    const int t = tc / PCOLS;
    const int c = tc - t * PCOLS;
    const float *col = a.partials + part_index(t0 + t, c, splits, g * glen);
    if (splits == MAX_SPLITS) {
      const float4 lo = i < items ? __ldcg(reinterpret_cast<const float4 *>(col)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 hi =
          i < items ? __ldcg(reinterpret_cast<const float4 *>(col) + 1) : make_float4(0.f, 0.f, 0.f, 0.f);
      p[0] = lo.x;
      p[1] = lo.y;
      p[2] = lo.z;
      p[3] = lo.w;
      p[4] = hi.x;
      p[5] = hi.y;
      p[6] = hi.z;
      p[7] = hi.w;
    } else {
#pragma unroll
      for (int k = 0; k < MAX_GROUP_LEN; ++k) {
        p[k] = i < items && k < glen && g * glen + k < splits ? __ldcg(col + k) : 0.0f;
      }
    }
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_GROUP_LEN; ++k) {
      acc = k < glen && g * glen + k < splits ? fadd(acc, p[k]) : acc;
    }
    acc = fadd(acc, shfl_xor(acc, 1));
    acc = fadd(acc, shfl_xor(acc, 2));
    acc = fadd(acc, shfl_xor(acc, 4));
    if (g == 0 && i < items) {
      f.tot[t][c] = acc;
    }
  }
  __syncthreads();
}

// Rows t0..t0+n_tok of the split-K partials to their logits z (warp 0, lane = row), pre and rstd (smem). The order
// is fixed, so a row's bits do not depend on the batch, the plan or which block reduces it. Ends with a barrier.
template <int TT>
__device__ __forceinline__ void reduce_tile(const HcArgs &a, int t0, int n_tok, FinishSmem<TT> &f,
                                            float (&z)[STATE_FLOATS]) {
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int hidden = a.hidden;
  const int splits = hidden / SPLIT_D;
  const int glen = (splits + REDUCE_GROUPS - 1) / REDUCE_GROUPS;
  const int s0 = warp * glen;
  if (tid < STATE_FLOATS) {
    f.base[tid] = __ldg(a.hc_base + tid);
  } else if (tid < STATE_FLOATS + 3) {
    f.scale[tid - STATE_FLOATS] = __ldg(a.hc_scale + tid - STATE_FLOATS);
  }

#pragma unroll 1
  for (int tb = 0; tb < n_tok; tb += TAIL_TOKENS) {
    float lo[TAIL_TOKENS];
    float hi[TAIL_TOKENS];
#pragma unroll
    for (int ti = 0; ti < TAIL_TOKENS; ++ti) {
      lo[ti] = 0.0f;
      hi[ti] = 0.0f;
      if (tb + ti < n_tok) {
        const float *col = a.partials + part_index_rows(t0 + tb + ti, 0, splits, s0);
        lo[ti] = group_sum(col + lane, s0, glen, splits);
        if (lane < PCOLS_HI) {
          hi[ti] = group_sum(col + WARP + lane, s0, glen, splits);
        }
      }
    }
#pragma unroll
    for (int ti = 0; ti < TAIL_TOKENS; ++ti) {
      if (tb + ti < n_tok) {
        f.grp[tb + ti][warp][lane] = lo[ti];
        if (lane < PCOLS_HI) {
          f.grp[tb + ti][warp][WARP + lane] = hi[ti];
        }
      }
    }
  }
  __syncthreads();
  for (int i = tid; i < n_tok * PCOLS; i += BLOCK_THREADS) {
    const int t = i / PCOLS;
    const int c = i - t * PCOLS;
    float g[REDUCE_GROUPS];
#pragma unroll
    for (int k = 0; k < REDUCE_GROUPS; ++k) {
      g[k] = f.grp[t][k][c];
    }
    f.tot[t][c] = fadd(fadd(fadd(g[0], g[1]), fadd(g[2], g[3])), fadd(fadd(g[4], g[5]), fadd(g[6], g[7])));
  }
  __syncthreads();

  if (warp == 0 && lane < n_tok) {
    row_logits(a, f, lane, z);
  }
  __syncthreads();
}

// post | comb of one row from its logits; pre is already in place unless `with_pre`.
__device__ __forceinline__ void write_state(const HcArgs &a, int row, const float (&z)[STATE_FLOATS], bool with_pre) {
  float cf[STATE_FLOATS];
  split_state(z, cf, a.hc_eps, a.sinkhorn_iters);
  float4 *st = reinterpret_cast<float4 *>(a.state + static_cast<size_t>(row) * STATE_FLOATS);
#pragma unroll
  for (int i = with_pre ? 0 : POST_OFFSET / 4; i < STATE_VEC4; ++i) {
    st[i] = make_float4(cf[4 * i], cf[4 * i + 1], cf[4 * i + 2], cf[4 * i + 3]);
  }
}

__device__ __forceinline__ float4 entry4(const float (&p)[HC_STREAMS], float r, float4 h0, float4 h1, float4 h2,
                                         float4 h3, float4 w) {
  float4 o;
  o.x = fmul(fmul(collapse1(p, h0.x, h1.x, h2.x, h3.x), r), w.x);
  o.y = fmul(fmul(collapse1(p, h0.y, h1.y, h2.y, h3.y), r), w.y);
  o.z = fmul(fmul(collapse1(p, h0.z, h1.z, h2.z, h3.z), r), w.z);
  o.w = fmul(fmul(collapse1(p, h0.w, h1.w, h2.w, h3.w), r), w.w);
  return o;
}

// x of whole rows from the streams in global memory; run by warps 1-7 while warp 0 does Sinkhorn.
template <typename S, typename A, int TT>
__device__ __forceinline__ void write_x_rows(const HcArgs &a, int t0, int n_tok, const FinishSmem<TT> &f) {
  using SI = Io<S>;
  using AI = Io<A>;
  const int hidden = a.hidden;
  const size_t row_elems = static_cast<size_t>(HC_STREAMS) * hidden;
  const S *h_cur = static_cast<const S *>(a.h_new != nullptr ? a.h_new : a.h_prev);
  A *xo = static_cast<A *>(a.x);
  const int vpt = hidden / VEC;
  const int total = n_tok * vpt;
#pragma unroll 1
  for (int i0 = static_cast<int>(threadIdx.x) - WARP; i0 < total; i0 += X_THREADS * X_UNROLL) {
    typename SI::Raw hv[X_UNROLL][HC_STREAMS];
    float4 w[X_UNROLL];
#pragma unroll
    for (int u = 0; u < X_UNROLL; ++u) {
      const int i = i0 + u * X_THREADS;
      if (i < total) {
        const int t = i / vpt;
        const int q = i - t * vpt;
        const S *src = h_cur + static_cast<size_t>(t0 + t) * row_elems + VEC * q;
#pragma unroll
        for (int s = 0; s < HC_STREAMS; ++s) {
          hv[u][s] = SI::load_cg(src + static_cast<size_t>(s) * hidden);
        }
        w[u] = __ldg(reinterpret_cast<const float4 *>(a.norm_w) + q);
      }
    }
#pragma unroll
    for (int u = 0; u < X_UNROLL; ++u) {
      const int i = i0 + u * X_THREADS;
      if (i < total) {
        const int t = i / vpt;
        const int q = i - t * vpt;
        const float p[HC_STREAMS] = {f.pre[t][0], f.pre[t][1], f.pre[t][2], f.pre[t][3]};
        const float4 o = entry4(p, f.rstd[t], SI::widen(hv[u][0]), SI::widen(hv[u][1]), SI::widen(hv[u][2]),
                                SI::widen(hv[u][3]), w[u]);
        AI::store(xo + static_cast<size_t>(t0 + t) * hidden + VEC * q, AI::narrow(o));
      }
    }
  }
}

// x of this block's 64-column slice from the streams it still holds in shared memory.
template <typename A, int TT>
__device__ __forceinline__ void write_x_slice(const HcArgs &a, int t0, int n_tok, int d0,
                                              const float (&tile_h)[TT][HC_STREAMS][SPLIT_D],
                                              const FinishSmem<TT> &f) {
  const int i = static_cast<int>(threadIdx.x) - SLICE_FIRST_TID;
  if (i < 0 || i >= n_tok * SLOTS) {
    return;
  }
  const int t = i / SLOTS;
  const int q = i % SLOTS;
  const float p[HC_STREAMS] = {f.pre[t][0], f.pre[t][1], f.pre[t][2], f.pre[t][3]};
  const float4 w = __ldg(reinterpret_cast<const float4 *>(a.norm_w + d0) + q);
  const float4 o = entry4(p, f.rstd[t], *reinterpret_cast<const float4 *>(&tile_h[t][0][VEC * q]),
                          *reinterpret_cast<const float4 *>(&tile_h[t][1][VEC * q]),
                          *reinterpret_cast<const float4 *>(&tile_h[t][2][VEC * q]),
                          *reinterpret_cast<const float4 *>(&tile_h[t][3][VEC * q]), w);
  Io<A>::store(static_cast<A *>(a.x) + static_cast<size_t>(t0 + t) * a.hidden + d0 + VEC * q, Io<A>::narrow(o));
}

__device__ __forceinline__ unsigned long long load_volatile(const unsigned long long *p) {
  return *reinterpret_cast<const volatile unsigned long long *>(p);
}

// Block = (64-wide hidden slice, tile of TT rows): optional residual update h' = comb^T h + post * out, then the
// split-K dots of h' with fn and the 4x4 Gram matrix of its streams. With BARRIER the blocks of a tile arrive at a
// counter, every block then reduces the partials itself and writes x for its own slice from shared memory while the
// last arrival's second warp runs the Sinkhorn (the tile's blocks must be resident together, which holds for a tile
// of 64 blocks). Without BARRIER each block walks a few tiles with its fn slice in registers and hc_finish_kernel
// runs next.
template <typename S, typename A, bool UPDATE, int TT, bool BARRIER, int AR_MODE = MHC_AR_NONE>
__global__ void __launch_bounds__(BLOCK_THREADS, BARRIER ? BARRIER_BLOCKS_PER_SM : STREAM_BLOCKS_PER_SM)
    hc_split_kernel(const HcArgs a) {
  using SI = Io<S>;
  using AI = Io<A>;
  constexpr bool FUSED_AR = UPDATE && IsHalf<A>::value && (AR_MODE != MHC_AR_NONE);
  constexpr int ITEMS = TT * SLOTS;
  constexpr int ITEM_ITERS = (ITEMS + BLOCK_THREADS - 1) / BLOCK_THREADS;
  constexpr int COEF_ITERS = UPDATE ? (TT * STATE_FLOATS + BLOCK_THREADS - 1) / BLOCK_THREADS : 1;
  constexpr int GT = TT < DOT_GROUP ? TT : DOT_GROUP;
  constexpr int DN = pow2_at_least(GT * ROWS_PER_WARP);

  const int hidden = a.hidden;
  const int splits = hidden / SPLIT_D;
  const int split = blockIdx.x;
  const int d0 = split * SPLIT_D;
  const int n_tiles = (a.rows + TT - 1) / TT;
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const size_t row_elems = static_cast<size_t>(HC_STREAMS) * hidden;
  const S *h_prev = static_cast<const S *>(a.h_prev);
  S *h_new = static_cast<S *>(a.h_new);
  const A *sub = static_cast<const A *>(a.sub_out);

  __shared__ __align__(16) float tile_h[TT][HC_STREAMS][SPLIT_D];
  __shared__ float coef[UPDATE ? TT : 1][STATE_FLOATS];
  __shared__ int last_s;
  __shared__ FinishSmem<BARRIER ? TT : 1> fin;
  __shared__ uint32_t s_ar_seq;
  __shared__ uint4 s_ar_packs[FUSED_AR ? (TT * MHC_AR_SPLIT_PACKS_PER_ROW) : 1];

  const int kp = lane / SLOTS;
  const int d4 = lane % SLOTS;
  float4 fnv[ROWS_PER_WARP][2];
  if (a.hc_fn_f16 != nullptr) {
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const __half *src = a.hc_fn_f16 + static_cast<size_t>(warp * ROWS_PER_WARP + r) * row_elems +
                            static_cast<size_t>(2 * kp + j) * hidden + d0;
        fnv[r][j] = mhc_h4_to_f4(__ldg(reinterpret_cast<const uint2 *>(src) + d4));
      }
    }
  } else {
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float *src = a.hc_fn + static_cast<size_t>(warp * ROWS_PER_WARP + r) * row_elems +
                           static_cast<size_t>(2 * kp + j) * hidden + d0;
        fnv[r][j] = __ldg(reinterpret_cast<const float4 *>(src) + d4);
      }
    }
  }

  // base and scale ride along with the fn loads so the post-barrier path never waits on them
  float aux = 0.0f;
  if constexpr (BARRIER) {
    if (tid < STATE_FLOATS) {
      aux = __ldg(a.hc_base + tid);
    } else if (tid < STATE_FLOATS + 3) {
      aux = __ldg(a.hc_scale + tid - STATE_FLOATS);
    }
  }
  typename SI::Raw hp[ITEM_ITERS][HC_STREAMS];
  typename AI::Raw uo[ITEM_ITERS];
  float cr[COEF_ITERS];

  const auto fetch = [&](int tile) {
    const int t0 = tile * TT;
    const int n_tok = min(TT, a.rows - t0);
#pragma unroll
    for (int it = 0; it < ITEM_ITERS; ++it) {
      const int i = tid + it * BLOCK_THREADS;
      const int t = i / SLOTS;
      const int q = i % SLOTS;
      if (i < ITEMS && t < n_tok) {
        const S *src = h_prev + static_cast<size_t>(t0 + t) * row_elems + d0 + VEC * q;
#pragma unroll
        for (int s = 0; s < HC_STREAMS; ++s) {
          hp[it][s] = SI::load(src + static_cast<size_t>(s) * hidden);
        }
        if constexpr (UPDATE && !FUSED_AR) {
          uo[it] = AI::load(sub + static_cast<size_t>(t0 + t) * hidden + d0 + VEC * q);
        }
      }
    }
    if constexpr (UPDATE) {
#pragma unroll
      for (int ci = 0; ci < COEF_ITERS; ++ci) {
        const int i = tid + ci * BLOCK_THREADS;
        if (i < n_tok * STATE_FLOATS) {
          cr[ci] = a.prev_state[static_cast<size_t>(t0) * STATE_FLOATS + i];
        }
      }
    }
  };

  int ar_wide_slot = 0;
  int ar_wide_stripe_packs = 0;
  if constexpr (FUSED_AR) {
    if (n_tiles > 1) {
      ar_wide_slot = mhc_ar_reduce_f16_wide<AR_MODE>(
          a.ar, split, tid, sub, a.rows, hidden, d0, s_ar_seq, ar_wide_stripe_packs);
    }
  }

  int tile = blockIdx.y;
  if (tile < n_tiles) {
    fetch(tile);
  }
#pragma unroll 1
  for (; tile < n_tiles; tile += gridDim.y) {
    const int t0 = tile * TT;
    const int n_tok = min(TT, a.rows - t0);
    if constexpr (FUSED_AR) {
      const int n_packs = n_tok * MHC_AR_SPLIT_PACKS_PER_ROW;
      if (n_tiles == 1) {
        uint4 my_pack = make_uint4(0u, 0u, 0u, 0u);
        if (tid < n_packs) {
          const int rt = tid / MHC_AR_SPLIT_PACKS_PER_ROW;
          const int pk = tid % MHC_AR_SPLIT_PACKS_PER_ROW;
          my_pack = *reinterpret_cast<const uint4 *>(
              sub + static_cast<size_t>(t0 + rt) * hidden + d0 + 8 * pk);
        }
        const uint4 red =
            mhc_ar_reduce_f16_pack<AR_MODE>(a.ar, split, tid, n_packs, my_pack, s_ar_seq);
        if (tid < n_packs) {
          s_ar_packs[tid] = red;
        }
      } else if (tid < n_packs) {
        const int global_pack = t0 * MHC_AR_SPLIT_PACKS_PER_ROW + tid;
        if constexpr (AR_MODE == MHC_AR_CLIQUE) {
          float4 sum_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          float4 sum_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          for (int p = 0; p < a.ar.clique_size; ++p) {
            const uint4 raw = mhc_ld_vol_u4(
                &mhc_select_peer(a.ar, p)->scatter_data[ar_wide_slot][split][global_pack]);
            sum_lo = mhc_add_f4(sum_lo, mhc_h4_to_f4(make_uint2(raw.x, raw.y)));
            sum_hi = mhc_add_f4(sum_hi, mhc_h4_to_f4(make_uint2(raw.z, raw.w)));
          }
          const uint2 h_lo = mhc_f4_to_h4(sum_lo);
          const uint2 h_hi = mhc_f4_to_h4(sum_hi);
          s_ar_packs[tid] = make_uint4(h_lo.x, h_lo.y, h_hi.x, h_hi.y);
        } else {
          const int src_lane = global_pack / ar_wide_stripe_packs;
          const int src_idx = global_pack % ar_wide_stripe_packs;
          s_ar_packs[tid] = mhc_ld_vol_u4(
              &mhc_select_peer(a.ar, src_lane)->gather_data[ar_wide_slot][split][src_idx]);
        }
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < ITEM_ITERS; ++it) {
        const int i = tid + it * BLOCK_THREADS;
        const int t = i / SLOTS;
        const int q = i % SLOTS;
        if (i < ITEMS && t < n_tok) {
          uo[it] = reinterpret_cast<const uint2 *>(s_ar_packs)[t * SLOTS + q];
        }
      }
    }
    if constexpr (UPDATE) {
#pragma unroll
      for (int ci = 0; ci < COEF_ITERS; ++ci) {
        const int i = tid + ci * BLOCK_THREADS;
        if (i < n_tok * STATE_FLOATS) {
          coef[i / STATE_FLOATS][i % STATE_FLOATS] = cr[ci];
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int it = 0; it < ITEM_ITERS; ++it) {
      const int i = tid + it * BLOCK_THREADS;
      const int t = i / SLOTS;
      const int q = i % SLOTS;
      if (i < ITEMS && t < n_tok) {
        float4 hv[HC_STREAMS];
#pragma unroll
        for (int s = 0; s < HC_STREAMS; ++s) {
          hv[s] = SI::widen(hp[it][s]);
        }
        if constexpr (UPDATE) {
          float4 y[HC_STREAMS];
          combine4(coef[t], hv, AI::widen(uo[it]), y);
          S *dst = h_new + static_cast<size_t>(t0 + t) * row_elems + d0 + VEC * q;
#pragma unroll
          for (int s = 0; s < HC_STREAMS; ++s) {
            const typename SI::Raw r = SI::narrow_stream(y[s]);
            SI::store(dst + static_cast<size_t>(s) * hidden, r);
            hv[s] = SI::widen(r);
          }
        }
#pragma unroll
        for (int s = 0; s < HC_STREAMS; ++s) {
          *reinterpret_cast<float4 *>(&tile_h[t][s][VEC * q]) = hv[s];
        }
      }
    }
    __syncthreads();
    if constexpr (!BARRIER) {
      if (tile + static_cast<int>(gridDim.y) < n_tiles) {
        fetch(tile + gridDim.y);
      }
    }

    float *const part = a.partials;
#pragma unroll
    for (int g0 = 0; g0 < TT; g0 += DOT_GROUP) {
      float v[DN];
#pragma unroll
      for (int i = 0; i < DN; ++i) {
        v[i] = 0.0f;
      }
#pragma unroll
      for (int tt = 0; tt < GT; ++tt) {
        if (g0 + tt < n_tok) {
          const float4 h0 = *reinterpret_cast<const float4 *>(&tile_h[g0 + tt][2 * kp][VEC * d4]);
          const float4 h1 = *reinterpret_cast<const float4 *>(&tile_h[g0 + tt][2 * kp + 1][VEC * d4]);
#pragma unroll
          for (int r = 0; r < ROWS_PER_WARP; ++r) {
            v[tt * ROWS_PER_WARP + r] = dot8(fnv[r], h0, h1);
          }
        }
      }
      const float sum = reduce_scatter<DN>(v, lane);
      const int tt = lane / ROWS_PER_WARP;
      if (lane < GT * ROWS_PER_WARP && g0 + tt < n_tok) {
        const int col = warp * ROWS_PER_WARP + lane % ROWS_PER_WARP;
        part[BARRIER ? part_index(t0 + g0 + tt, col, splits, split) : part_index_rows(t0 + g0 + tt, col, splits, split)] = sum;
      }
    }

    for (int t = warp; t < n_tok; t += BLOCK_WARPS) {
      float2 hs[HC_STREAMS];
#pragma unroll
      for (int s = 0; s < HC_STREAMS; ++s) {
        hs[s] = *reinterpret_cast<const float2 *>(&tile_h[t][s][2 * lane]);
      }
      float g[GRAM_LANES];
#pragma unroll
      for (int k = GRAM; k < GRAM_LANES; ++k) {
        g[k] = 0.0f;
      }
#pragma unroll
      for (int x = 0; x < HC_STREAMS; ++x) {
#pragma unroll
        for (int y = x; y < HC_STREAMS; ++y) {
          g[gram_index(x, y)] = ffma(hs[x].y, hs[y].y, fmul(hs[x].x, hs[y].x));
        }
      }
      const float sum = reduce_scatter<GRAM_LANES>(g, lane);
      if (lane < GRAM) {
        part[BARRIER ? part_index(t0 + t, PART_GRAM + lane, splits, split)
                     : part_index_rows(t0 + t, PART_GRAM + lane, splits, split)] = sum;
      }
    }

    if constexpr (BARRIER) {
      unsigned long long *const ctr = a.counters + tile;
      const unsigned long long n = static_cast<unsigned long long>(splits);
      if (tid < STATE_FLOATS) {
        fin.base[tid] = aux;
      } else if (tid < STATE_FLOATS + 3) {
        fin.scale[tid - STATE_FLOATS] = aux;
      }
      __syncthreads();
      if (tid == 0) {
        // one fence after the block barrier covers the whole block's partials, as in cooperative-groups grid sync
        __threadfence();
        const unsigned long long ticket = atomicAdd(ctr, 1ull);
        last_s = ticket % n == n - 1ull;
        if (!last_s) {
          const unsigned long long target = ticket - ticket % n + n;
          while (load_volatile(ctr) < target) {
            __nanosleep(BARRIER_POLL_NS);
          }
          __threadfence();
        }
      }
      __syncthreads();
      reduce_partials<TT>(a, t0, n_tok, fin);
      if (warp == SINKHORN_WARP) {
        if (last_s && lane < n_tok) {
          write_comb<TT>(a, fin, lane, t0 + lane);
        }
      } else {
        if (warp == 0 && lane < n_tok) {
          row_pre<TT>(a, fin, lane);
        }
        // warp 1 is busy with the Sinkhorn, so the x writers meet warp 0 on a barrier of their own
        asm volatile("bar.sync %0, %1;" ::"r"(NAMED_BARRIER_X), "r"(X_BARRIER_THREADS) : "memory");
        if (a.x != nullptr) {
          write_x_slice<A, TT>(a, t0, n_tok, d0, tile_h, fin);
        }
        if (last_s && warp == 0 && lane < n_tok) {
          *reinterpret_cast<float4 *>(a.state + static_cast<size_t>(t0 + lane) * STATE_FLOATS) =
              make_float4(fin.pre[lane][0], fin.pre[lane][1], fin.pre[lane][2], fin.pre[lane][3]);
        }
      }
      if (tile + static_cast<int>(gridDim.y) < n_tiles) {
        // Ensure warp 1 finishes Sinkhorn on `fin` before the next tile reuses shared memory.
        __syncthreads();
        fetch(tile + static_cast<int>(gridDim.y));
      } else {
        break;
      }
    }
  }
}

template <typename S, typename A, int FTT = FINISH_TT>
__global__ void __launch_bounds__(BLOCK_THREADS) hc_finish_kernel(const HcArgs a) {
  __shared__ FinishSmem<FTT> fin;
  const int t0 = blockIdx.x * FTT;
  const int n_tok = min(FTT, a.rows - t0);
  float z[STATE_FLOATS];
  reduce_tile<FTT>(a, t0, n_tok, fin, z);
  if (threadIdx.x < WARP) {
    if (static_cast<int>(threadIdx.x) < n_tok) {
      write_state(a, t0 + threadIdx.x, z, true);
    }
  } else if (a.x != nullptr) {
    write_x_rows<S, A, FTT>(a, t0, n_tok, fin);
  }
}

struct RowSmem {
  float warp_sum[ROW_WARPS][STATE_FLOATS + 1];
  float state_buf[STATE_FLOATS];
  float pre[HC_STREAMS];
  float scale[3];
  float rstd;
};

// One CTA per row for M > SINGLE_MAX_ROWS at hidden = 4096: streams stay in registers across combine, state and entry.
template <typename S, typename A, bool UPDATE, int AR_MODE = MHC_AR_NONE>
__global__ void __launch_bounds__(ROW_THREADS) hc_row_kernel(const HcArgs a) {
  using SI = Io<S>;
  using AI = Io<A>;
  __shared__ RowSmem sm;
  __shared__ uint32_t s_ar_seq;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const size_t row_base = static_cast<size_t>(row) * HC_STREAMS * ROW_KERNEL_HIDDEN;
  const S *h_in = static_cast<const S *>(a.h_prev) + row_base;

  typename SI::Raw hp[HC_STREAMS][ROW_VECS_PER_THREAD];
  typename AI::Raw sub_raw[ROW_VECS_PER_THREAD];
#pragma unroll
  for (int v = 0; v < ROW_VECS_PER_THREAD; ++v) {
    const int c = v * (ROW_THREADS * VEC) + tid * VEC;
#pragma unroll
    for (int s = 0; s < HC_STREAMS; ++s) {
      hp[s][v] = SI::load(h_in + static_cast<size_t>(s) * ROW_KERNEL_HIDDEN + c);
    }
    if constexpr (UPDATE) {
      sub_raw[v] = AI::load(static_cast<const A *>(a.sub_out) + static_cast<size_t>(row) * ROW_KERNEL_HIDDEN + c);
    }
  }
  if constexpr (UPDATE && IsHalf<A>::value && AR_MODE != MHC_AR_NONE) {
    const uint4 my_pack =
        make_uint4(sub_raw[0].x, sub_raw[0].y, sub_raw[1].x, sub_raw[1].y);
    const uint4 red = mhc_ar_reduce_f16_pack<AR_MODE>(a.ar, row, tid, MHC_AR_MAX_PACKS_PER_CTA,
                                                      my_pack, s_ar_seq);
    sub_raw[0] = make_uint2(red.x, red.y);
    sub_raw[1] = make_uint2(red.z, red.w);
  }
  if constexpr (UPDATE) {
    if (tid < STATE_FLOATS) {
      sm.state_buf[tid] = a.prev_state[static_cast<size_t>(row) * STATE_FLOATS + tid];
    }
  }
  if (tid < 3) {
    sm.scale[tid] = __ldg(a.hc_scale + tid);
  }
  __syncthreads();

  float4 hv[HC_STREAMS][ROW_VECS_PER_THREAD];
#pragma unroll
  for (int v = 0; v < ROW_VECS_PER_THREAD; ++v) {
    float4 h_col[HC_STREAMS];
#pragma unroll
    for (int s = 0; s < HC_STREAMS; ++s) {
      h_col[s] = SI::widen(hp[s][v]);
    }
    if constexpr (UPDATE) {
      const int c = v * (ROW_THREADS * VEC) + tid * VEC;
      S *h_out = static_cast<S *>(a.h_new) + row_base;
      float4 y[HC_STREAMS];
      combine4(sm.state_buf, h_col, AI::widen(sub_raw[v]), y);
#pragma unroll
      for (int s = 0; s < HC_STREAMS; ++s) {
        const typename SI::Raw r = SI::narrow_stream(y[s]);
        SI::store(h_out + static_cast<size_t>(s) * ROW_KERNEL_HIDDEN + c, r);
        hv[s][v] = SI::widen(r);
      }
    } else {
#pragma unroll
      for (int s = 0; s < HC_STREAMS; ++s) {
        hv[s][v] = h_col[s];
      }
    }
  }

  float sq = 0.0f;
#pragma unroll
  for (int s = 0; s < HC_STREAMS; ++s) {
#pragma unroll
    for (int v = 0; v < ROW_VECS_PER_THREAD; ++v) {
      sq = dot4(hv[s][v], hv[s][v], sq);
    }
  }
  sq = warp_sum(sq);
  if (lane == 0) {
    sm.warp_sum[warp][STATE_FLOATS] = sq;
  }

  for (int o0 = 0; o0 < STATE_FLOATS; o0 += ROW_FN_TILE) {
    float d[ROW_FN_TILE];
#pragma unroll
    for (int k = 0; k < ROW_FN_TILE; ++k) {
      d[k] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < HC_STREAMS; ++s) {
#pragma unroll
      for (int v = 0; v < ROW_VECS_PER_THREAD; ++v) {
        const size_t fn_col = static_cast<size_t>(s) * ROW_KERNEL_HIDDEN + v * (ROW_THREADS * VEC) + tid * VEC;
        const float4 x = hv[s][v];
#pragma unroll
        for (int k = 0; k < ROW_FN_TILE; ++k) {
          const size_t fn_off = static_cast<size_t>(o0 + k) * (HC_STREAMS * ROW_KERNEL_HIDDEN) + fn_col;
          const float4 w = (a.hc_fn_f16 != nullptr)
                               ? mhc_h4_to_f4(__ldg(reinterpret_cast<const uint2 *>(a.hc_fn_f16 + fn_off)))
                               : __ldg(reinterpret_cast<const float4 *>(a.hc_fn + fn_off));
          d[k] = dot4(w, x, d[k]);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < ROW_FN_TILE; ++k) {
      const float ws = warp_sum(d[k]);
      if (lane == 0) {
        sm.warp_sum[warp][o0 + k] = ws;
      }
    }
  }
  __syncthreads();

  if (warp == 0) {
    float sum = 0.0f;
    if (lane <= STATE_FLOATS) {
#pragma unroll
      for (int w = 0; w < ROW_WARPS; ++w) {
        sum = fadd(sum, sm.warp_sum[w][lane]);
      }
    }
    const float total_sq = __shfl_sync(FULL_MASK, sum, STATE_FLOATS);
    const float inv_rms =
        rsqrt_ieee(fadd(fdiv(total_sq, static_cast<float>(HC_STREAMS * ROW_KERNEL_HIDDEN)), a.rms_eps));
    if (lane < STATE_FLOATS) {
      const float z_lane = ffma(fmul(sum, inv_rms), sm.scale[scale_part(lane)], __ldg(a.hc_base + lane));
      sm.state_buf[lane] = z_lane;
      if (lane < HC_STREAMS) {
        sm.pre[lane] = fadd(sigmoid_f32(z_lane), a.hc_eps);
      }
    }
    __syncwarp(FULL_MASK);
    if (lane == 0) {
      float z[STATE_FLOATS];
#pragma unroll
      for (int o = 0; o < STATE_FLOATS; ++o) {
        z[o] = sm.state_buf[o];
      }
      write_state(a, row, z, true);
    }
  }
  if (a.x == nullptr) {
    return;
  }
  __syncthreads();

  const float p[HC_STREAMS] = {sm.pre[0], sm.pre[1], sm.pre[2], sm.pre[3]};
  float4 cx[ROW_VECS_PER_THREAD];
  float local_sq = 0.0f;
#pragma unroll
  for (int v = 0; v < ROW_VECS_PER_THREAD; ++v) {
    cx[v] = collapse4(p, hv[0][v], hv[1][v], hv[2][v], hv[3][v]);
    local_sq = dot4(cx[v], cx[v], local_sq);
  }
  local_sq = warp_sum(local_sq);
  if (lane == 0) {
    sm.warp_sum[warp][0] = local_sq;
  }
  __syncthreads();

  if (tid == 0) {
    float total_x_sq = 0.0f;
#pragma unroll
    for (int w = 0; w < ROW_WARPS; ++w) {
      total_x_sq = fadd(total_x_sq, sm.warp_sum[w][0]);
    }
    sm.rstd = rsqrt_ieee(fadd(fdiv(total_x_sq, static_cast<float>(ROW_KERNEL_HIDDEN)), a.norm_eps));
  }
  __syncthreads();

  const float rstd = sm.rstd;
  A *x_row = static_cast<A *>(a.x) + static_cast<size_t>(row) * ROW_KERNEL_HIDDEN;
#pragma unroll
  for (int v = 0; v < ROW_VECS_PER_THREAD; ++v) {
    const int c = v * (ROW_THREADS * VEC) + tid * VEC;
    const float4 nw = __ldg(reinterpret_cast<const float4 *>(a.norm_w + c));
    float4 o;
    o.x = fmul(fmul(cx[v].x, rstd), nw.x);
    o.y = fmul(fmul(cx[v].y, rstd), nw.y);
    o.z = fmul(fmul(cx[v].z, rstd), nw.z);
    o.w = fmul(fmul(cx[v].w, rstd), nw.w);
    AI::store(x_row + c, AI::narrow(o));
  }
}

template <typename S, typename A>
__global__ void __launch_bounds__(COMBINE_THREADS)
    hc_combine_kernel(const S *h, const A *sub, const float *state, S *h_out, int32_t hidden) {
  using SI = Io<S>;
  using AI = Io<A>;
  __shared__ float cf[STATE_FLOATS];
  const int row = blockIdx.y;
  const int q = blockIdx.x * COMBINE_THREADS + threadIdx.x;
  const bool active = q < hidden / VEC;
  const size_t base = static_cast<size_t>(row) * HC_STREAMS * hidden + VEC * q;
  typename SI::Raw hp[HC_STREAMS];
  typename AI::Raw u;
  if (active) {
#pragma unroll
    for (int s = 0; s < HC_STREAMS; ++s) {
      hp[s] = SI::load(h + base + static_cast<size_t>(s) * hidden);
    }
    u = AI::load(sub + static_cast<size_t>(row) * hidden + VEC * q);
  }
  if (threadIdx.x < STATE_FLOATS) {
    cf[threadIdx.x] = state[static_cast<size_t>(row) * STATE_FLOATS + threadIdx.x];
  }
  __syncthreads();
  if (!active) {
    return;
  }
  float4 hv[HC_STREAMS];
  float4 y[HC_STREAMS];
#pragma unroll
  for (int s = 0; s < HC_STREAMS; ++s) {
    hv[s] = SI::widen(hp[s]);
  }
  combine4(cf, hv, AI::widen(u), y);
#pragma unroll
  for (int s = 0; s < HC_STREAMS; ++s) {
    SI::store(h_out + base + static_cast<size_t>(s) * hidden, SI::narrow_stream(y[s]));
  }
}

template <typename T>
__global__ void __launch_bounds__(BLOCK_THREADS)
    hc_entry_kernel(const T *__restrict__ h, const float *__restrict__ state, const float *__restrict__ norm_w,
                    T *__restrict__ x_out, int32_t hidden, float norm_eps) {
  __shared__ float s_warp[BLOCK_WARPS];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float *st = state + static_cast<size_t>(row) * STATE_FLOATS;
  const float p[HC_STREAMS] = {st[0], st[1], st[2], st[3]};
  const T *h_row = h + static_cast<size_t>(row) * HC_STREAMS * hidden;
  T *x_row = x_out + static_cast<size_t>(row) * hidden;

  float local_sq = 0.0f;
  for (int c = tid; c < hidden; c += BLOCK_THREADS) {
    const float xv = collapse1(p, to_f32(h_row[c]), to_f32(h_row[hidden + c]), to_f32(h_row[2 * hidden + c]),
                               to_f32(h_row[3 * hidden + c]));
    local_sq = ffma(xv, xv, local_sq);
  }
  const float total_sq = block_sum(local_sq, s_warp);
  const float inv_rms = rsqrt_ieee(fadd(fdiv(total_sq, static_cast<float>(hidden)), norm_eps));
  for (int c = tid; c < hidden; c += BLOCK_THREADS) {
    const float xv = collapse1(p, to_f32(h_row[c]), to_f32(h_row[hidden + c]), to_f32(h_row[2 * hidden + c]),
                               to_f32(h_row[3 * hidden + c]));
    x_row[c] = from_f32<T>(fmul(fmul(xv, inv_rms), norm_w[c]));
  }
}

template <typename T>
__global__ void __launch_bounds__(BLOCK_THREADS)
    hc_mean_norm_kernel(const T *__restrict__ h, const float *__restrict__ norm_w, T *__restrict__ out, int32_t n,
                        int32_t hidden, float norm_eps) {
  __shared__ float s_warp[BLOCK_WARPS];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const T *h_row = h + static_cast<size_t>(row) * n * hidden;
  T *out_row = out + static_cast<size_t>(row) * hidden;
  const float inv_n = fdiv(1.0f, static_cast<float>(n));
  const auto mean_at = [&](int c) {
    float sum_s = 0.0f;
    for (int s = 0; s < n; ++s) {
      sum_s = fadd(sum_s, to_f32(h_row[s * hidden + c]));
    }
    return fmul(sum_s, inv_n);
  };

  if (norm_w == nullptr) {
    for (int c = tid; c < hidden; c += BLOCK_THREADS) {
      out_row[c] = from_f32<T>(mean_at(c));
    }
    return;
  }
  float local_sq = 0.0f;
  for (int c = tid; c < hidden; c += BLOCK_THREADS) {
    const float m = mean_at(c);
    local_sq = ffma(m, m, local_sq);
  }
  const float total_sq = block_sum(local_sq, s_warp);
  const float inv_rms = rsqrt_ieee(fadd(fdiv(total_sq, static_cast<float>(hidden)), norm_eps));
  for (int c = tid; c < hidden; c += BLOCK_THREADS) {
    out_row[c] = from_f32<T>(fmul(fmul(mean_at(c), inv_rms), norm_w[c]));
  }
}

// Larger key wins: the selection score as an order-preserving integer, ties to the lower expert index.
__device__ __forceinline__ unsigned long long route_key(float sel, int e) {
  unsigned int u = __float_as_uint(sel);
  u = (u & KEY_SIGN) != 0u ? ~u : (u | KEY_SIGN);
  return (static_cast<unsigned long long>(u) << KEY_SHIFT) |
         static_cast<unsigned long long>(KEY_LOW - static_cast<unsigned int>(e));
}

__device__ __forceinline__ int route_expert(unsigned long long key) {
  return static_cast<int>(KEY_LOW - static_cast<unsigned int>(key & KEY_LOW));
}

__device__ __forceinline__ unsigned long long umax64(unsigned long long a, unsigned long long b) { return a > b ? a : b; }

// One warp per row: sigmoid scores, top-8 by score + bias, weights = renormalized scores * route_scale.
template <typename T>
__global__ void __launch_bounds__(BLOCK_THREADS)
    glm5_route_top8_kernel(const T *__restrict__ logits, const float *__restrict__ bias, float *__restrict__ top_weights,
                           uint32_t *__restrict__ top_indices, int32_t rows, int32_t n_experts, float route_scale) {
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int row = blockIdx.x * BLOCK_WARPS + warp;
  if (row >= rows) {
    return;
  }
  const T *row_logits = logits + static_cast<size_t>(row) * n_experts;
  unsigned long long key[ROUTE_SLOTS_PER_LANE];
  unsigned long long best = 0ull;
#pragma unroll
  for (int i = 0; i < ROUTE_SLOTS_PER_LANE; ++i) {
    const int e = lane + WARP * i;
    key[i] = e < n_experts ? route_key(fadd(sigmoid_f32(to_f32(row_logits[e])), bias[e]), e) : 0ull;
    best = umax64(best, key[i]);
  }

  int mine = 0;
#pragma unroll
  for (int k = 0; k < ROUTE_TOPK; ++k) {
    unsigned long long w = best;
#pragma unroll
    for (int mask = WARP / 2; mask > 0; mask >>= 1) {
      w = umax64(w, __shfl_xor_sync(FULL_MASK, w, mask));
    }
    const int e = route_expert(w);
    if (lane == k) {
      mine = e;
    }
    if (e % WARP == lane) {
      const int slot = e / WARP;
      best = 0ull;
#pragma unroll
      for (int i = 0; i < ROUTE_SLOTS_PER_LANE; ++i) {
        key[i] = i == slot ? 0ull : key[i];
        best = umax64(best, key[i]);
      }
    }
  }

  const float s = lane < ROUTE_TOPK ? sigmoid_f32(to_f32(row_logits[mine])) : 0.0f;
  float sum = s;
#pragma unroll
  for (int mask = ROUTE_SUM_LANES / 2; mask > 0; mask >>= 1) {
    sum = fadd(sum, shfl_xor(sum, mask));
  }
  if (lane < ROUTE_TOPK) {
    const float scale = fdiv(route_scale, fadd(sum, ROUTE_NORM_EPS));
    top_weights[static_cast<size_t>(row) * ROUTE_TOPK + lane] = fmul(s, scale);
    top_indices[static_cast<size_t>(row) * ROUTE_TOPK + lane] = static_cast<uint32_t>(mine);
  }
}

template <typename S, typename A, bool UPDATE, int AR_MODE>
int32_t launch_single_mode(const HcArgs &a, cudaStream_t stream) {
  const int splits = a.hidden / SPLIT_D;
  const int tt = a.rows <= 1 ? 1 : (a.rows <= 2 ? 2 : (a.rows <= 4 ? 4 : 8));
  // Keep 64 co-resident CTAs across R=1..64 so hc_fn is read once and fused AR uses one round-trip.
  const dim3 grid(splits, 1);
  switch (tt) {
    case 1:
      hc_split_kernel<S, A, UPDATE, 1, true, AR_MODE><<<grid, BLOCK_THREADS, 0, stream>>>(a);
      break;
    case 2:
      hc_split_kernel<S, A, UPDATE, 2, true, AR_MODE><<<grid, BLOCK_THREADS, 0, stream>>>(a);
      break;
    case 4:
      hc_split_kernel<S, A, UPDATE, 4, true, AR_MODE><<<grid, BLOCK_THREADS, 0, stream>>>(a);
      break;
    default:
      hc_split_kernel<S, A, UPDATE, 8, true, AR_MODE><<<grid, BLOCK_THREADS, 0, stream>>>(a);
      break;
  }
  return cudaGetLastError();
}

template <typename S>
__device__ __forceinline__ void mhc_combine_pack(const S *h, S *h_out, const float *cf, int row,
                                                 int pack_col, uint4 red) {
  using SI = Io<S>;
  using AI = Io<__half>;
  const size_t row_base = static_cast<size_t>(row) * HC_STREAMS * ROW_KERNEL_HIDDEN;
  const uint2 sub_raw[2] = {make_uint2(red.x, red.y), make_uint2(red.z, red.w)};
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int c = pack_col * 8 + half * VEC;
    float4 hv[HC_STREAMS];
#pragma unroll
    for (int s = 0; s < HC_STREAMS; ++s) {
      hv[s] = SI::widen(SI::load(h + row_base + static_cast<size_t>(s) * ROW_KERNEL_HIDDEN + c));
    }
    float4 y[HC_STREAMS];
    combine4(cf, hv, AI::widen(sub_raw[half]), y);
#pragma unroll
    for (int s = 0; s < HC_STREAMS; ++s) {
      SI::store(h_out + row_base + static_cast<size_t>(s) * ROW_KERNEL_HIDDEN + c,
                SI::narrow_stream(y[s]));
    }
  }
}

// 1-CTA ZC proxy all-reduce for M<=8 (coalesced PCIe WC burst, 0 atomics, optional fused combine4).
template <bool USE_I8, bool FUSE_COMBINE, typename S>
__global__ void __launch_bounds__(MHC_ZC_1CTA_THREADS)
    mhc_ar_zc_1cta_kernel(const __half *__restrict__ sub, const S *__restrict__ h,
                          const float *__restrict__ state, S *__restrict__ h_out, int32_t rows,
                          MhcArDesc ar) {
  const int tid = static_cast<int>(threadIdx.x);
  const int k = ar.clique_size;
  const int total_packs = rows * MHC_AR_MAX_PACKS_PER_CTA;
  const int stripe_packs = total_packs / k;
  const int base_pack = ar.lane_id * stripe_packs;
  MhcPeerBuffer *own = static_cast<MhcPeerBuffer *>(ar.own);
  MhcZcProxyBridge *zc = static_cast<MhcZcProxyBridge *>(ar.bridge);

  __shared__ uint32_t s_seq;
  __shared__ float s_coef[FUSE_COMBINE ? (SINGLE_MAX_ROWS * STATE_FLOATS) : 1];
  if (tid == 0) {
    const uint32_t next = mhc_ld_vol_u32(&own->zc_global_seq) + 1u;
    const uint32_t seq_val = next == 0u ? static_cast<uint32_t>(MHC_AR_RING_SLOTS) : next;
    mhc_st_vol_u32(&own->zc_global_seq, seq_val);
    s_seq = seq_val;
  }
  if constexpr (FUSE_COMBINE) {
    if (tid < rows * STATE_FLOATS) {
      s_coef[tid] = state[tid];
    }
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const int slot = static_cast<int>(seq & MHC_AR_RING_MASK);

  const uint4 *sub4 = reinterpret_cast<const uint4 *>(sub);
  uint4 *own_scat = &own->scatter_data[slot][0][0];
  for (int i = tid; i < total_packs; i += MHC_ZC_1CTA_THREADS) {
    mhc_st_vol_u4(own_scat + i, sub4[i]);
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    mhc_st_vol_u32(&own->scatter_tag[slot][0], seq);
  }
  if (tid < k) {
    const MhcPeerBuffer *peer = mhc_select_peer(ar, tid);
    while (mhc_ld_vol_u32(&peer->scatter_tag[slot][0]) != seq) {
      mhc_spin_pause();
    }
    __threadfence_system();
  }
  __syncthreads();

  uint4 *own_gath = &own->gather_data[slot][0][0];
  uint4 *zc_tx4 = reinterpret_cast<uint4 *>(zc->tx_data[slot]);
  const uint4 *zc_rx4 = reinterpret_cast<const uint4 *>(zc->rx_data[slot]);

  if constexpr (USE_I8) {
    const int n_sbs = (stripe_packs + MHC_I8_IN_PACKS - 1) / MHC_I8_IN_PACKS;
    const int sbs_per_iter = MHC_ZC_1CTA_THREADS / MHC_I8_GROUPS;
    const int sb_iters = (n_sbs + sbs_per_iter - 1) / sbs_per_iter;
    const int g = tid & (MHC_I8_GROUPS - 1);
    const int warp_base = (tid & 31) & ~(MHC_I8_GROUPS - 1);
    uint4 loc0[MHC_ZC_1CTA_MAX_SB_ITERS];
    uint4 loc1[MHC_ZC_1CTA_MAX_SB_ITERS];

    for (int it = 0; it < sb_iters; ++it) {
      const int sb = it * sbs_per_iter + (tid >> 3);
      uint32_t s_bits = 0u;
      if (sb < n_sbs) {
        const int p0 = sb * MHC_I8_IN_PACKS + g;
        const int p1 = p0 + MHC_I8_GROUPS;
        float4 sum0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 sum0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 sum1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 sum1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (p0 < stripe_packs) {
          const int gp0 = base_pack + p0;
          for (int p = 0; p < k; ++p) {
            const int sp = (ar.lane_id + p) % k;
            const uint4 raw = mhc_ld_vol_u4(&mhc_select_peer(ar, sp)->scatter_data[slot][0][0] + gp0);
            sum0_lo = mhc_add_f4(sum0_lo, mhc_h4_to_f4(make_uint2(raw.x, raw.y)));
            sum0_hi = mhc_add_f4(sum0_hi, mhc_h4_to_f4(make_uint2(raw.z, raw.w)));
          }
        }
        if (p1 < stripe_packs) {
          const int gp1 = base_pack + p1;
          for (int p = 0; p < k; ++p) {
            const int sp = (ar.lane_id + p) % k;
            const uint4 raw = mhc_ld_vol_u4(&mhc_select_peer(ar, sp)->scatter_data[slot][0][0] + gp1);
            sum1_lo = mhc_add_f4(sum1_lo, mhc_h4_to_f4(make_uint2(raw.x, raw.y)));
            sum1_hi = mhc_add_f4(sum1_hi, mhc_h4_to_f4(make_uint2(raw.z, raw.w)));
          }
        }
        const uint2 a0 = mhc_f4_to_h4(sum0_lo);
        const uint2 a1 = mhc_f4_to_h4(sum0_hi);
        const uint2 b0 = mhc_f4_to_h4(sum1_lo);
        const uint2 b1 = mhc_f4_to_h4(sum1_hi);
        loc0[it] = make_uint4(a0.x, a0.y, a1.x, a1.y);
        loc1[it] = make_uint4(b0.x, b0.y, b1.x, b1.y);

        float max_abs = mhc_max_abs_f4(0.0f, sum0_lo);
        max_abs = mhc_max_abs_f4(max_abs, sum0_hi);
        max_abs = mhc_max_abs_f4(max_abs, sum1_lo);
        max_abs = mhc_max_abs_f4(max_abs, sum1_hi);
        const __half scale_h = __float2half(max_abs * (1.0f / 127.0f));
        const float scale_f = __half2float(scale_h);
        const float inv_scale = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;
        mhc_st_wt_u4(zc_tx4 + sb * MHC_I8_GROUPS + g,
                     make_uint4(mhc_quant_f4_i8(sum0_lo, inv_scale), mhc_quant_f4_i8(sum0_hi, inv_scale),
                                mhc_quant_f4_i8(sum1_lo, inv_scale), mhc_quant_f4_i8(sum1_hi, inv_scale)));
        s_bits = static_cast<uint32_t>(__half_as_ushort(scale_h));
      }
      uint32_t packed_scales[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t lo = __shfl_sync(FULL_MASK, s_bits, warp_base + w * 2);
        const uint32_t hi = __shfl_sync(FULL_MASK, s_bits, warp_base + w * 2 + 1);
        packed_scales[w] = lo | (hi << 16);
      }
      if (sb < n_sbs && g == 0) {
        mhc_st_wt_u4(zc_tx4 + n_sbs * MHC_I8_GROUPS + sb,
                     make_uint4(packed_scales[0], packed_scales[1], packed_scales[2], packed_scales[3]));
      }
    }
    __syncthreads();
    if (tid == 0) {
      mhc_st_wt_u32(&zc->tx_bytes[slot],
                    static_cast<uint32_t>(n_sbs * MHC_I8_OUT_PACKS) * static_cast<uint32_t>(sizeof(uint4)));
      __threadfence_system();
      mhc_st_wt_u32(&zc->tx_seq[slot], seq);
      while (mhc_ld_cv_u32(&zc->rx_seq[slot]) != seq) {
        mhc_spin_pause();
      }
      __threadfence_system();
    }
    __syncthreads();
    for (int it = 0; it < sb_iters; ++it) {
      const int sb = it * sbs_per_iter + (tid >> 3);
      const uint4 scales_u4 = (sb < n_sbs && g == 0) ? mhc_ld_cv_u4(zc_rx4 + n_sbs * MHC_I8_GROUPS + sb)
                                                     : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t sx = __shfl_sync(FULL_MASK, scales_u4.x, warp_base);
      const uint32_t sy = __shfl_sync(FULL_MASK, scales_u4.y, warp_base);
      const uint32_t sz = __shfl_sync(FULL_MASK, scales_u4.z, warp_base);
      const uint32_t sw = __shfl_sync(FULL_MASK, scales_u4.w, warp_base);
      if (sb < n_sbs) {
        const uint32_t sword = (g < 4) ? ((g < 2) ? sx : sy) : ((g < 6) ? sz : sw);
        const unsigned short s_h16 =
            static_cast<unsigned short>((g & 1) ? (sword >> 16) : (sword & 0xffffu));
        const float scale = __half2float(__ushort_as_half(s_h16));
        const uint4 rem_q = mhc_ld_cv_u4(zc_rx4 + sb * MHC_I8_GROUPS + g);
        const int p0 = sb * MHC_I8_IN_PACKS + g;
        const int p1 = p0 + MHC_I8_GROUPS;
        if (p0 < stripe_packs) {
          const uint4 loc = loc0[it];
          const float4 loc_lo = mhc_h4_to_f4(make_uint2(loc.x, loc.y));
          const float4 loc_hi = mhc_h4_to_f4(make_uint2(loc.z, loc.w));
          const float4 rem_lo = mhc_dequant_i8_f4(rem_q.x, scale);
          const float4 rem_hi = mhc_dequant_i8_f4(rem_q.y, scale);
          const float4 tot_lo = (ar.island == 0) ? mhc_add_f4(loc_lo, rem_lo) : mhc_add_f4(rem_lo, loc_lo);
          const float4 tot_hi = (ar.island == 0) ? mhc_add_f4(loc_hi, rem_hi) : mhc_add_f4(rem_hi, loc_hi);
          const uint2 h0 = mhc_f4_to_h4(tot_lo);
          const uint2 h1 = mhc_f4_to_h4(tot_hi);
          mhc_st_vol_u4(own_gath + p0, make_uint4(h0.x, h0.y, h1.x, h1.y));
        }
        if (p1 < stripe_packs) {
          const uint4 loc = loc1[it];
          const float4 loc_lo = mhc_h4_to_f4(make_uint2(loc.x, loc.y));
          const float4 loc_hi = mhc_h4_to_f4(make_uint2(loc.z, loc.w));
          const float4 rem_lo = mhc_dequant_i8_f4(rem_q.z, scale);
          const float4 rem_hi = mhc_dequant_i8_f4(rem_q.w, scale);
          const float4 tot_lo = (ar.island == 0) ? mhc_add_f4(loc_lo, rem_lo) : mhc_add_f4(rem_lo, loc_lo);
          const float4 tot_hi = (ar.island == 0) ? mhc_add_f4(loc_hi, rem_hi) : mhc_add_f4(rem_hi, loc_hi);
          const uint2 h0 = mhc_f4_to_h4(tot_lo);
          const uint2 h1 = mhc_f4_to_h4(tot_hi);
          mhc_st_vol_u4(own_gath + p1, make_uint4(h0.x, h0.y, h1.x, h1.y));
        }
      }
    }
  } else {
    uint4 loc_pack[MHC_ZC_1CTA_MAX_ITERS];
    int it = 0;
    for (int idx = tid; idx < stripe_packs; idx += MHC_ZC_1CTA_THREADS, ++it) {
      const int gp = base_pack + idx;
      float4 s_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 s_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int p = 0; p < k; ++p) {
        const int sp = (ar.lane_id + p) % k;
        const uint4 raw = mhc_ld_vol_u4(&mhc_select_peer(ar, sp)->scatter_data[slot][0][0] + gp);
        s_lo = mhc_add_f4(s_lo, mhc_h4_to_f4(make_uint2(raw.x, raw.y)));
        s_hi = mhc_add_f4(s_hi, mhc_h4_to_f4(make_uint2(raw.z, raw.w)));
      }
      const uint2 h0 = mhc_f4_to_h4(s_lo);
      const uint2 h1 = mhc_f4_to_h4(s_hi);
      const uint4 lp = make_uint4(h0.x, h0.y, h1.x, h1.y);
      loc_pack[it] = lp;
      mhc_st_wt_u4(zc_tx4 + idx, lp);
    }
    __syncthreads();
    if (tid == 0) {
      mhc_st_wt_u32(&zc->tx_bytes[slot],
                    static_cast<uint32_t>(stripe_packs) * static_cast<uint32_t>(sizeof(uint4)));
      __threadfence_system();
      mhc_st_wt_u32(&zc->tx_seq[slot], seq);
      while (mhc_ld_cv_u32(&zc->rx_seq[slot]) != seq) {
        mhc_spin_pause();
      }
      __threadfence_system();
    }
    __syncthreads();
    it = 0;
    for (int idx = tid; idx < stripe_packs; idx += MHC_ZC_1CTA_THREADS, ++it) {
      const uint4 loc = loc_pack[it];
      const uint4 rem = mhc_ld_cv_u4(zc_rx4 + idx);
      const float4 loc_lo = mhc_h4_to_f4(make_uint2(loc.x, loc.y));
      const float4 loc_hi = mhc_h4_to_f4(make_uint2(loc.z, loc.w));
      const float4 rem_lo = mhc_h4_to_f4(make_uint2(rem.x, rem.y));
      const float4 rem_hi = mhc_h4_to_f4(make_uint2(rem.z, rem.w));
      const float4 tot_lo = (ar.island == 0) ? mhc_add_f4(loc_lo, rem_lo) : mhc_add_f4(rem_lo, loc_lo);
      const float4 tot_hi = (ar.island == 0) ? mhc_add_f4(loc_hi, rem_hi) : mhc_add_f4(rem_hi, loc_hi);
      const uint2 h0 = mhc_f4_to_h4(tot_lo);
      const uint2 h1 = mhc_f4_to_h4(tot_hi);
      mhc_st_vol_u4(own_gath + idx, make_uint4(h0.x, h0.y, h1.x, h1.y));
    }
  }

  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    mhc_st_vol_u32(&own->gather_tag[slot][0], seq);
  }
  if (tid < k) {
    const MhcPeerBuffer *peer = mhc_select_peer(ar, tid);
    while (mhc_ld_vol_u32(&peer->gather_tag[slot][0]) != seq) {
      mhc_spin_pause();
    }
    __threadfence_system();
  }
  __syncthreads();

  for (int i = tid; i < total_packs; i += MHC_ZC_1CTA_THREADS) {
    const int src_lane = i / stripe_packs;
    const int src_idx = i % stripe_packs;
    const uint4 red =
        mhc_ld_vol_u4(&mhc_select_peer(ar, src_lane)->gather_data[slot][0][0] + src_idx);
    if constexpr (FUSE_COMBINE) {
      const int row = i / MHC_AR_MAX_PACKS_PER_CTA;
      const int pack_col = i % MHC_AR_MAX_PACKS_PER_CTA;
      mhc_combine_pack<S>(h, h_out, s_coef + row * STATE_FLOATS, row, pack_col, red);
    } else {
      own->zc_reduced_out[i] = red;
    }
  }
}

// 8-CTA ZC proxy all-reduce for M=9..64 (1-warp NVLink barriers, zero atomicAdd, coalesced SoA PCIe WC).
template <bool USE_I8, bool FUSE_COMBINE, typename S>
__global__ void __launch_bounds__(MHC_ZC_8CTA_THREADS)
    mhc_ar_zc_8cta_kernel(const __half *__restrict__ sub, const S *__restrict__ h,
                          const float *__restrict__ state, S *__restrict__ h_out, int32_t rows,
                          MhcArDesc ar) {
  constexpr int G = MHC_ZC_8CTA_BLOCKS;
  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int k = ar.clique_size;
  const int total_packs = rows * MHC_AR_MAX_PACKS_PER_CTA;
  const int stripe_packs = total_packs / k;
  const int base_pack = ar.lane_id * stripe_packs;
  MhcPeerBuffer *own = static_cast<MhcPeerBuffer *>(ar.own);
  MhcZcProxyBridge *zc = static_cast<MhcZcProxyBridge *>(ar.bridge);

  __shared__ uint32_t s_seq;
  __shared__ float s_coef[FUSE_COMBINE ? (ROW_KERNEL_MAX_ROWS * STATE_FLOATS) : 1];
  if (tid == 0) {
    const uint32_t next = mhc_ld_vol_u32(&own->zc_global_seq) + 1u;
    s_seq = next == 0u ? static_cast<uint32_t>(MHC_AR_RING_SLOTS) : next;
  }
  if constexpr (FUSE_COMBINE) {
    for (int ci = tid; ci < rows * STATE_FLOATS; ci += MHC_ZC_8CTA_THREADS) {
      s_coef[ci] = state[ci];
    }
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const int slot = static_cast<int>(seq & MHC_AR_RING_MASK);

  const uint4 *sub4 = reinterpret_cast<const uint4 *>(sub);
  uint4 *own_scat = &own->scatter_data[slot][0][0];
  const int sc_per_cta = (total_packs + G - 1) / G;
  const int sc_start = b * sc_per_cta;
  const int sc_end = min(total_packs, sc_start + sc_per_cta);
  for (int i = sc_start + tid; i < sc_end; i += MHC_ZC_8CTA_THREADS) {
    mhc_st_vol_u4(own_scat + i, sub4[i]);
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    mhc_st_vol_u32(&own->scatter_tag[slot][b], seq);
  }
  if (tid < k * G) {
    const int p = tid / G;
    const int g_idx = tid % G;
    const MhcPeerBuffer *peer = mhc_select_peer(ar, p);
    while (mhc_ld_vol_u32(&peer->scatter_tag[slot][g_idx]) != seq) {
      mhc_spin_pause();
    }
    __threadfence_system();
  }
  __syncthreads();

  uint4 *own_gath = &own->gather_data[slot][0][0];
  uint4 *zc_tx4 = reinterpret_cast<uint4 *>(zc->tx_data[slot]);
  const uint4 *zc_rx4 = reinterpret_cast<const uint4 *>(zc->rx_data[slot]);

  if constexpr (USE_I8) {
    const int n_sbs = (stripe_packs + MHC_I8_IN_PACKS - 1) / MHC_I8_IN_PACKS;
    const uint32_t tx_bytes =
        static_cast<uint32_t>(n_sbs * MHC_I8_OUT_PACKS) * static_cast<uint32_t>(sizeof(uint4));
    const int g = tid & (MHC_I8_GROUPS - 1);
    const int warp_base = (tid & 31) & ~(MHC_I8_GROUPS - 1);
    const int sbs_per_cta = MHC_ZC_8CTA_THREADS / MHC_I8_GROUPS;
    const int sb_stride = G * sbs_per_cta;
    const int sb_iters = (n_sbs + sb_stride - 1) / sb_stride;
    uint4 loc0[MHC_ZC_8CTA_MAX_ITERS];
    uint4 loc1[MHC_ZC_8CTA_MAX_ITERS];

    for (int it = 0; it < sb_iters; ++it) {
      const int sb = b * sbs_per_cta + (tid >> 3) + it * sb_stride;
      uint32_t s_bits = 0u;
      if (sb < n_sbs) {
        const int p0 = sb * MHC_I8_IN_PACKS + g;
        const int p1 = p0 + MHC_I8_GROUPS;
        float4 sum0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 sum0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 sum1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 sum1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (p0 < stripe_packs) {
          const int gp0 = base_pack + p0;
          for (int p = 0; p < k; ++p) {
            const int sp = (ar.lane_id + p) % k;
            const uint4 raw = mhc_ld_vol_u4(&mhc_select_peer(ar, sp)->scatter_data[slot][0][0] + gp0);
            sum0_lo = mhc_add_f4(sum0_lo, mhc_h4_to_f4(make_uint2(raw.x, raw.y)));
            sum0_hi = mhc_add_f4(sum0_hi, mhc_h4_to_f4(make_uint2(raw.z, raw.w)));
          }
        }
        if (p1 < stripe_packs) {
          const int gp1 = base_pack + p1;
          for (int p = 0; p < k; ++p) {
            const int sp = (ar.lane_id + p) % k;
            const uint4 raw = mhc_ld_vol_u4(&mhc_select_peer(ar, sp)->scatter_data[slot][0][0] + gp1);
            sum1_lo = mhc_add_f4(sum1_lo, mhc_h4_to_f4(make_uint2(raw.x, raw.y)));
            sum1_hi = mhc_add_f4(sum1_hi, mhc_h4_to_f4(make_uint2(raw.z, raw.w)));
          }
        }
        const uint2 a0 = mhc_f4_to_h4(sum0_lo);
        const uint2 a1 = mhc_f4_to_h4(sum0_hi);
        const uint2 b0 = mhc_f4_to_h4(sum1_lo);
        const uint2 b1 = mhc_f4_to_h4(sum1_hi);
        loc0[it] = make_uint4(a0.x, a0.y, a1.x, a1.y);
        loc1[it] = make_uint4(b0.x, b0.y, b1.x, b1.y);

        float max_abs = mhc_max_abs_f4(0.0f, sum0_lo);
        max_abs = mhc_max_abs_f4(max_abs, sum0_hi);
        max_abs = mhc_max_abs_f4(max_abs, sum1_lo);
        max_abs = mhc_max_abs_f4(max_abs, sum1_hi);
        const __half scale_h = __float2half(max_abs * (1.0f / 127.0f));
        const float scale_f = __half2float(scale_h);
        const float inv_scale = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;
        mhc_st_wt_u4(zc_tx4 + sb * MHC_I8_GROUPS + g,
                     make_uint4(mhc_quant_f4_i8(sum0_lo, inv_scale), mhc_quant_f4_i8(sum0_hi, inv_scale),
                                mhc_quant_f4_i8(sum1_lo, inv_scale), mhc_quant_f4_i8(sum1_hi, inv_scale)));
        s_bits = static_cast<uint32_t>(__half_as_ushort(scale_h));
      }
      uint32_t packed_scales[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t lo = __shfl_sync(FULL_MASK, s_bits, warp_base + w * 2);
        const uint32_t hi = __shfl_sync(FULL_MASK, s_bits, warp_base + w * 2 + 1);
        packed_scales[w] = lo | (hi << 16);
      }
      if (sb < n_sbs && g == 0) {
        mhc_st_wt_u4(zc_tx4 + n_sbs * MHC_I8_GROUPS + sb,
                     make_uint4(packed_scales[0], packed_scales[1], packed_scales[2], packed_scales[3]));
      }
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence_system();
      mhc_st_vol_u32(&own->zc_stage_tag[slot][b], seq);
    }
    if (b == 0) {
      if (tid < G) {
        while (mhc_ld_vol_u32(&own->zc_stage_tag[slot][tid]) != seq) {
          mhc_spin_pause();
        }
      }
      __syncthreads();
      if (tid == 0) {
        mhc_st_vol_u32(&own->zc_global_seq, seq);
        mhc_st_wt_u32(&zc->tx_bytes[slot], tx_bytes);
        __threadfence_system();
        mhc_st_wt_u32(&zc->tx_seq[slot], seq);
        while (mhc_ld_cv_u32(&zc->rx_seq[slot]) != seq) {
          mhc_spin_pause();
        }
        __threadfence_system();
        mhc_st_vol_u32(&own->zc_rx_ready[slot], seq);
      }
    } else if (tid == 0) {
      while (mhc_ld_vol_u32(&own->zc_rx_ready[slot]) != seq) {
        mhc_spin_pause();
      }
      __threadfence_system();
    }
    __syncthreads();
    for (int it = 0; it < sb_iters; ++it) {
      const int sb = b * sbs_per_cta + (tid >> 3) + it * sb_stride;
      const uint4 scales_u4 = (sb < n_sbs && g == 0) ? mhc_ld_cv_u4(zc_rx4 + n_sbs * MHC_I8_GROUPS + sb)
                                                     : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t sx = __shfl_sync(FULL_MASK, scales_u4.x, warp_base);
      const uint32_t sy = __shfl_sync(FULL_MASK, scales_u4.y, warp_base);
      const uint32_t sz = __shfl_sync(FULL_MASK, scales_u4.z, warp_base);
      const uint32_t sw = __shfl_sync(FULL_MASK, scales_u4.w, warp_base);
      if (sb < n_sbs) {
        const uint32_t sword = (g < 4) ? ((g < 2) ? sx : sy) : ((g < 6) ? sz : sw);
        const unsigned short s_h16 =
            static_cast<unsigned short>((g & 1) ? (sword >> 16) : (sword & 0xffffu));
        const float scale = __half2float(__ushort_as_half(s_h16));
        const uint4 rem_q = mhc_ld_cv_u4(zc_rx4 + sb * MHC_I8_GROUPS + g);
        const int p0 = sb * MHC_I8_IN_PACKS + g;
        const int p1 = p0 + MHC_I8_GROUPS;
        if (p0 < stripe_packs) {
          const uint4 loc = loc0[it];
          const float4 loc_lo = mhc_h4_to_f4(make_uint2(loc.x, loc.y));
          const float4 loc_hi = mhc_h4_to_f4(make_uint2(loc.z, loc.w));
          const float4 rem_lo = mhc_dequant_i8_f4(rem_q.x, scale);
          const float4 rem_hi = mhc_dequant_i8_f4(rem_q.y, scale);
          const float4 tot_lo = (ar.island == 0) ? mhc_add_f4(loc_lo, rem_lo) : mhc_add_f4(rem_lo, loc_lo);
          const float4 tot_hi = (ar.island == 0) ? mhc_add_f4(loc_hi, rem_hi) : mhc_add_f4(rem_hi, loc_hi);
          const uint2 h0 = mhc_f4_to_h4(tot_lo);
          const uint2 h1 = mhc_f4_to_h4(tot_hi);
          mhc_st_vol_u4(own_gath + p0, make_uint4(h0.x, h0.y, h1.x, h1.y));
        }
        if (p1 < stripe_packs) {
          const uint4 loc = loc1[it];
          const float4 loc_lo = mhc_h4_to_f4(make_uint2(loc.x, loc.y));
          const float4 loc_hi = mhc_h4_to_f4(make_uint2(loc.z, loc.w));
          const float4 rem_lo = mhc_dequant_i8_f4(rem_q.z, scale);
          const float4 rem_hi = mhc_dequant_i8_f4(rem_q.w, scale);
          const float4 tot_lo = (ar.island == 0) ? mhc_add_f4(loc_lo, rem_lo) : mhc_add_f4(rem_lo, loc_lo);
          const float4 tot_hi = (ar.island == 0) ? mhc_add_f4(loc_hi, rem_hi) : mhc_add_f4(rem_hi, loc_hi);
          const uint2 h0 = mhc_f4_to_h4(tot_lo);
          const uint2 h1 = mhc_f4_to_h4(tot_hi);
          mhc_st_vol_u4(own_gath + p1, make_uint4(h0.x, h0.y, h1.x, h1.y));
        }
      }
    }
  } else {
    const uint32_t tx_bytes =
        static_cast<uint32_t>(stripe_packs) * static_cast<uint32_t>(sizeof(uint4));
    const int st_per_cta = (stripe_packs + G - 1) / G;
    const int st_start = b * st_per_cta;
    const int st_end = min(stripe_packs, st_start + st_per_cta);
    uint4 loc_pack[MHC_ZC_8CTA_MAX_ITERS];
    int it = 0;
    for (int idx = st_start + tid; idx < st_end; idx += MHC_ZC_8CTA_THREADS, ++it) {
      const int gp = base_pack + idx;
      float4 s_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 s_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int p = 0; p < k; ++p) {
        const int sp = (ar.lane_id + p) % k;
        const uint4 raw = mhc_ld_vol_u4(&mhc_select_peer(ar, sp)->scatter_data[slot][0][0] + gp);
        s_lo = mhc_add_f4(s_lo, mhc_h4_to_f4(make_uint2(raw.x, raw.y)));
        s_hi = mhc_add_f4(s_hi, mhc_h4_to_f4(make_uint2(raw.z, raw.w)));
      }
      const uint2 h0 = mhc_f4_to_h4(s_lo);
      const uint2 h1 = mhc_f4_to_h4(s_hi);
      const uint4 lp = make_uint4(h0.x, h0.y, h1.x, h1.y);
      loc_pack[it] = lp;
      mhc_st_wt_u4(zc_tx4 + idx, lp);
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence_system();
      mhc_st_vol_u32(&own->zc_stage_tag[slot][b], seq);
    }
    if (b == 0) {
      if (tid < G) {
        while (mhc_ld_vol_u32(&own->zc_stage_tag[slot][tid]) != seq) {
          mhc_spin_pause();
        }
      }
      __syncthreads();
      if (tid == 0) {
        mhc_st_vol_u32(&own->zc_global_seq, seq);
        mhc_st_wt_u32(&zc->tx_bytes[slot], tx_bytes);
        __threadfence_system();
        mhc_st_wt_u32(&zc->tx_seq[slot], seq);
        while (mhc_ld_cv_u32(&zc->rx_seq[slot]) != seq) {
          mhc_spin_pause();
        }
        __threadfence_system();
        mhc_st_vol_u32(&own->zc_rx_ready[slot], seq);
      }
    } else if (tid == 0) {
      while (mhc_ld_vol_u32(&own->zc_rx_ready[slot]) != seq) {
        mhc_spin_pause();
      }
      __threadfence_system();
    }
    __syncthreads();
    it = 0;
    for (int idx = st_start + tid; idx < st_end; idx += MHC_ZC_8CTA_THREADS, ++it) {
      const uint4 loc = loc_pack[it];
      const uint4 rem = mhc_ld_cv_u4(zc_rx4 + idx);
      const float4 loc_lo = mhc_h4_to_f4(make_uint2(loc.x, loc.y));
      const float4 loc_hi = mhc_h4_to_f4(make_uint2(loc.z, loc.w));
      const float4 rem_lo = mhc_h4_to_f4(make_uint2(rem.x, rem.y));
      const float4 rem_hi = mhc_h4_to_f4(make_uint2(rem.z, rem.w));
      const float4 tot_lo = (ar.island == 0) ? mhc_add_f4(loc_lo, rem_lo) : mhc_add_f4(rem_lo, loc_lo);
      const float4 tot_hi = (ar.island == 0) ? mhc_add_f4(loc_hi, rem_hi) : mhc_add_f4(rem_hi, loc_hi);
      const uint2 h0 = mhc_f4_to_h4(tot_lo);
      const uint2 h1 = mhc_f4_to_h4(tot_hi);
      mhc_st_vol_u4(own_gath + idx, make_uint4(h0.x, h0.y, h1.x, h1.y));
    }
  }

  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    mhc_st_vol_u32(&own->gather_tag[slot][b], seq);
  }
  if (tid < k * G) {
    const int p = tid / G;
    const int g_idx = tid % G;
    const MhcPeerBuffer *peer = mhc_select_peer(ar, p);
    while (mhc_ld_vol_u32(&peer->gather_tag[slot][g_idx]) != seq) {
      mhc_spin_pause();
    }
    __threadfence_system();
  }
  __syncthreads();

  for (int i = sc_start + tid; i < sc_end; i += MHC_ZC_8CTA_THREADS) {
    const int src_lane = i / stripe_packs;
    const int src_idx = i % stripe_packs;
    const uint4 red =
        mhc_ld_vol_u4(&mhc_select_peer(ar, src_lane)->gather_data[slot][0][0] + src_idx);
    if constexpr (FUSE_COMBINE) {
      const int row = i / MHC_AR_MAX_PACKS_PER_CTA;
      const int pack_col = i % MHC_AR_MAX_PACKS_PER_CTA;
      mhc_combine_pack<S>(h, h_out, s_coef + row * STATE_FLOATS, row, pack_col, red);
    } else {
      own->zc_reduced_out[i] = red;
    }
  }
}

template <typename S, bool FUSE_COMBINE>
int32_t launch_mhc_ar_zc(const void *sub, const void *h, const float *state, void *h_out,
                         int32_t rows, const MhcArDesc &ar, cudaStream_t stream) {
  if (rows < 1 || rows > ROW_KERNEL_MAX_ROWS || (ar.clique_size != 2 && ar.clique_size != 4)) {
    return cudaErrorInvalidValue;
  }
  const bool use_i8 = ar.mode == MHC_AR_ISLAND_ZC_I8;
  const int stripe_packs = (rows * MHC_AR_MAX_PACKS_PER_CTA) / ar.clique_size;
  const size_t tx_bytes =
      use_i8
          ? static_cast<size_t>(((stripe_packs + MHC_I8_IN_PACKS - 1) / MHC_I8_IN_PACKS) *
                                MHC_I8_OUT_PACKS) *
                sizeof(uint4)
          : static_cast<size_t>(stripe_packs) * sizeof(uint4);
  if (tx_bytes > MHC_ZC_SLOT_BYTES) {
    return cudaErrorInvalidValue;
  }
  const __half *sub_h = static_cast<const __half *>(sub);
  const S *h_s = static_cast<const S *>(h);
  S *out_s = static_cast<S *>(h_out);
  if (rows <= SINGLE_MAX_ROWS) {
    if (use_i8) {
      mhc_ar_zc_1cta_kernel<true, FUSE_COMBINE, S><<<1, MHC_ZC_1CTA_THREADS, 0, stream>>>(
          sub_h, h_s, state, out_s, rows, ar);
    } else {
      mhc_ar_zc_1cta_kernel<false, FUSE_COMBINE, S><<<1, MHC_ZC_1CTA_THREADS, 0, stream>>>(
          sub_h, h_s, state, out_s, rows, ar);
    }
  } else {
    if (use_i8) {
      mhc_ar_zc_8cta_kernel<true, FUSE_COMBINE, S>
          <<<MHC_ZC_8CTA_BLOCKS, MHC_ZC_8CTA_THREADS, 0, stream>>>(sub_h, h_s, state, out_s, rows,
                                                                   ar);
    } else {
      mhc_ar_zc_8cta_kernel<false, FUSE_COMBINE, S>
          <<<MHC_ZC_8CTA_BLOCKS, MHC_ZC_8CTA_THREADS, 0, stream>>>(sub_h, h_s, state, out_s, rows,
                                                                   ar);
    }
  }
  return cudaGetLastError();
}

template <typename S, typename A, bool UPDATE>
int32_t launch_single(const HcArgs &a, cudaStream_t stream) {
  if constexpr (UPDATE && IsHalf<A>::value) {
    switch (a.ar.mode) {
      case MHC_AR_CLIQUE:
        return launch_single_mode<S, A, UPDATE, MHC_AR_CLIQUE>(a, stream);
      case MHC_AR_ISLAND:
        return launch_single_mode<S, A, UPDATE, MHC_AR_ISLAND>(a, stream);
      case MHC_AR_ISLAND_ZC:
      case MHC_AR_ISLAND_ZC_I8: {
        const int32_t st = launch_mhc_ar_zc<__half, false>(a.sub_out, nullptr, nullptr, nullptr,
                                                           a.rows, a.ar, stream);
        if (st != cudaSuccess) {
          return st;
        }
        HcArgs a_red = a;
        a_red.sub_out = static_cast<MhcPeerBuffer *>(a.ar.own)->zc_reduced_out;
        a_red.ar.mode = MHC_AR_NONE;
        return launch_single_mode<S, A, UPDATE, MHC_AR_NONE>(a_red, stream);
      }
      default:
        break;
    }
  }
  return launch_single_mode<S, A, UPDATE, MHC_AR_NONE>(a, stream);
}

// Tile rows of the walking phase-A grid: a few tiles per block, but enough blocks to fill the GPU.
dim3 phase_grid(const HcArgs &a, int tt, int tpb = TILES_PER_BLOCK) {
  const int splits = a.hidden / SPLIT_D;
  const int n_tiles = (a.rows + tt - 1) / tt;
  const int ys = min(n_tiles, max((n_tiles + tpb - 1) / tpb,
                                  (PHASE_MIN_BLOCKS + splits - 1) / splits));
  return dim3(splits, ys);
}

template <typename S, typename A, bool UPDATE, int AR_MODE>
int32_t launch_two_mode(const HcArgs &a, cudaStream_t stream) {
  if constexpr (AR_MODE == MHC_AR_NONE) {
    const dim3 grid = phase_grid(a, PHASE_TT_LARGE, TILES_PER_BLOCK_LARGE);
    hc_split_kernel<S, A, UPDATE, PHASE_TT_LARGE, false, MHC_AR_NONE><<<grid, BLOCK_THREADS, 0, stream>>>(a);
  } else {
    const dim3 grid(a.hidden / SPLIT_D, 1);
    hc_split_kernel<S, A, UPDATE, PHASE_TT, false, AR_MODE><<<grid, BLOCK_THREADS, 0, stream>>>(a);
  }
  if (a.rows <= ROW_KERNEL_MAX_ROWS) {
    hc_finish_kernel<S, A, 1><<<a.rows, BLOCK_THREADS, 0, stream>>>(a);
  } else {
    hc_finish_kernel<S, A, FINISH_TT><<<(a.rows + FINISH_TT - 1) / FINISH_TT, BLOCK_THREADS, 0, stream>>>(a);
  }
  return cudaGetLastError();
}

template <typename S, typename A, bool UPDATE>
int32_t launch_two(const HcArgs &a, cudaStream_t stream) {
  if constexpr (UPDATE && IsHalf<A>::value) {
    switch (a.ar.mode) {
      case MHC_AR_CLIQUE:
        return launch_two_mode<S, A, UPDATE, MHC_AR_CLIQUE>(a, stream);
      case MHC_AR_ISLAND:
        return launch_two_mode<S, A, UPDATE, MHC_AR_ISLAND>(a, stream);
      case MHC_AR_ISLAND_ZC:
      case MHC_AR_ISLAND_ZC_I8: {
        const int32_t st = launch_mhc_ar_zc<__half, false>(a.sub_out, nullptr, nullptr, nullptr,
                                                           a.rows, a.ar, stream);
        if (st != cudaSuccess) {
          return st;
        }
        HcArgs a_red = a;
        a_red.sub_out = static_cast<MhcPeerBuffer *>(a.ar.own)->zc_reduced_out;
        a_red.ar.mode = MHC_AR_NONE;
        return launch_two_mode<S, A, UPDATE, MHC_AR_NONE>(a_red, stream);
      }
      default:
        break;
    }
  }
  return launch_two_mode<S, A, UPDATE, MHC_AR_NONE>(a, stream);
}

bool use_row_kernel(const HcArgs &a) {
  (void)a;
  return false;
}

template <typename S, typename A, bool UPDATE>
int32_t launch_row(const HcArgs &a, cudaStream_t stream) {
  if constexpr (UPDATE && IsHalf<A>::value) {
    switch (a.ar.mode) {
      case MHC_AR_CLIQUE:
        hc_row_kernel<S, A, UPDATE, MHC_AR_CLIQUE><<<a.rows, ROW_THREADS, 0, stream>>>(a);
        return cudaGetLastError();
      case MHC_AR_ISLAND:
        hc_row_kernel<S, A, UPDATE, MHC_AR_ISLAND><<<a.rows, ROW_THREADS, 0, stream>>>(a);
        return cudaGetLastError();
      case MHC_AR_ISLAND_ZC:
      case MHC_AR_ISLAND_ZC_I8: {
        const int32_t st = launch_mhc_ar_zc<__half, false>(a.sub_out, nullptr, nullptr, nullptr,
                                                           a.rows, a.ar, stream);
        if (st != cudaSuccess) {
          return st;
        }
        HcArgs a_red = a;
        a_red.sub_out = static_cast<MhcPeerBuffer *>(a.ar.own)->zc_reduced_out;
        a_red.ar.mode = MHC_AR_NONE;
        hc_row_kernel<S, A, UPDATE, MHC_AR_NONE><<<a_red.rows, ROW_THREADS, 0, stream>>>(a_red);
        return cudaGetLastError();
      }
      default:
        break;
    }
  }
  hc_row_kernel<S, A, UPDATE, MHC_AR_NONE><<<a.rows, ROW_THREADS, 0, stream>>>(a);
  return cudaGetLastError();
}

template <typename S, typename A>
int32_t launch_boundary(const HcArgs &a, cudaStream_t stream) {
  constexpr int SINGLE_AUTO_MAX_ROWS = SINGLE_MAX_ROWS;
  const bool update = a.h_new != nullptr;
  if (use_row_kernel(a)) {
    return update ? launch_row<S, A, true>(a, stream) : launch_row<S, A, false>(a, stream);
  }
  // R<=8 stays in single-launch (eliminates 90 hc_finish_kernel launches at B=1 verify M=8).
  const int plan = a.plan == PLAN_AUTO ? (a.rows <= SINGLE_AUTO_MAX_ROWS ? PLAN_SINGLE : PLAN_TWO) : a.plan;
  if (plan == PLAN_SINGLE) {
    return update ? launch_single<S, A, true>(a, stream) : launch_single<S, A, false>(a, stream);
  }
  return update ? launch_two<S, A, true>(a, stream) : launch_two<S, A, false>(a, stream);
}


bool valid_hidden(int32_t hidden) {
  return hidden >= SPLIT_D && hidden % SPLIT_D == 0 && hidden / SPLIT_D <= MAX_SPLITS;
}

template <typename S, int AR_MODE>
__global__ void __launch_bounds__(BLOCK_THREADS)
    hc_combine_ar_split_kernel(const S *h, const __half *sub, const float *state, S *h_out,
                               int32_t rows, MhcArDesc ar) {
  using SI = Io<S>;
  using AI = Io<__half>;
  __shared__ float coef[BARRIER_MAX_TT][STATE_FLOATS];
  __shared__ uint32_t s_ar_seq;
  __shared__ uint4 s_ar_packs[MHC_AR_MAX_SPLIT_PACKS];

  const int split = blockIdx.x;
  const int d0 = split * SPLIT_D;
  const int tid = threadIdx.x;
  const int n_packs = rows * MHC_AR_SPLIT_PACKS_PER_ROW;
  const size_t row_elems = static_cast<size_t>(HC_STREAMS) * ROW_KERNEL_HIDDEN;

  uint4 my_pack = make_uint4(0u, 0u, 0u, 0u);
  if (tid < n_packs) {
    const int rt = tid / MHC_AR_SPLIT_PACKS_PER_ROW;
    const int pk = tid % MHC_AR_SPLIT_PACKS_PER_ROW;
    my_pack = *reinterpret_cast<const uint4 *>(
        sub + static_cast<size_t>(rt) * ROW_KERNEL_HIDDEN + d0 + 8 * pk);
  }
  const uint4 red = mhc_ar_reduce_f16_pack<AR_MODE>(ar, split, tid, n_packs, my_pack, s_ar_seq);
  if (tid < n_packs) {
    s_ar_packs[tid] = red;
  }
  if (tid < rows * STATE_FLOATS) {
    coef[tid / STATE_FLOATS][tid % STATE_FLOATS] = state[tid];
  }
  __syncthreads();

  const int total_items = rows * SLOTS;
  for (int i = tid; i < total_items; i += BLOCK_THREADS) {
    const int rt = i / SLOTS;
    const int q = i % SLOTS;
    const size_t base = static_cast<size_t>(rt) * row_elems + d0 + VEC * q;
    float4 hv[HC_STREAMS];
#pragma unroll
    for (int s = 0; s < HC_STREAMS; ++s) {
      hv[s] = SI::widen(SI::load(h + base + static_cast<size_t>(s) * ROW_KERNEL_HIDDEN));
    }
    const uint2 u_raw = reinterpret_cast<const uint2 *>(s_ar_packs)[rt * SLOTS + q];
    float4 y[HC_STREAMS];
    combine4(coef[rt], hv, AI::widen(u_raw), y);
#pragma unroll
    for (int s = 0; s < HC_STREAMS; ++s) {
      SI::store(h_out + base + static_cast<size_t>(s) * ROW_KERNEL_HIDDEN, SI::narrow_stream(y[s]));
    }
  }
}

template <typename S, int AR_MODE>
__global__ void __launch_bounds__(ROW_THREADS)
    hc_combine_ar_row_kernel(const S *h, const __half *sub, const float *state, S *h_out,
                             MhcArDesc ar) {
  using SI = Io<S>;
  using AI = Io<__half>;
  __shared__ float cf[STATE_FLOATS];
  __shared__ uint32_t s_ar_seq;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t row_base = static_cast<size_t>(row) * HC_STREAMS * ROW_KERNEL_HIDDEN;

  typename SI::Raw hp[HC_STREAMS][ROW_VECS_PER_THREAD];
  uint2 sub_raw[ROW_VECS_PER_THREAD];
#pragma unroll
  for (int v = 0; v < ROW_VECS_PER_THREAD; ++v) {
    const int c = v * (ROW_THREADS * VEC) + tid * VEC;
#pragma unroll
    for (int s = 0; s < HC_STREAMS; ++s) {
      hp[s][v] = SI::load(h + row_base + static_cast<size_t>(s) * ROW_KERNEL_HIDDEN + c);
    }
    sub_raw[v] = AI::load(sub + static_cast<size_t>(row) * ROW_KERNEL_HIDDEN + c);
  }
  const uint4 my_pack = make_uint4(sub_raw[0].x, sub_raw[0].y, sub_raw[1].x, sub_raw[1].y);
  const uint4 red =
      mhc_ar_reduce_f16_pack<AR_MODE>(ar, row, tid, MHC_AR_MAX_PACKS_PER_CTA, my_pack, s_ar_seq);
  sub_raw[0] = make_uint2(red.x, red.y);
  sub_raw[1] = make_uint2(red.z, red.w);
  if (tid < STATE_FLOATS) {
    cf[tid] = state[static_cast<size_t>(row) * STATE_FLOATS + tid];
  }
  __syncthreads();

#pragma unroll
  for (int v = 0; v < ROW_VECS_PER_THREAD; ++v) {
    const int c = v * (ROW_THREADS * VEC) + tid * VEC;
    float4 hv[HC_STREAMS];
#pragma unroll
    for (int s = 0; s < HC_STREAMS; ++s) {
      hv[s] = SI::widen(hp[s][v]);
    }
    float4 y[HC_STREAMS];
    combine4(cf, hv, AI::widen(sub_raw[v]), y);
#pragma unroll
    for (int s = 0; s < HC_STREAMS; ++s) {
      SI::store(h_out + row_base + static_cast<size_t>(s) * ROW_KERNEL_HIDDEN + c,
                SI::narrow_stream(y[s]));
    }
  }
}

template <typename S, int AR_MODE>
int32_t launch_combine_ar_mode(const void *h, const void *sub, const float *state, void *h_out,
                               int32_t rows, const MhcArDesc &ar, cudaStream_t stream) {
  if (rows <= SINGLE_MAX_ROWS && AR_MODE != MHC_AR_ISLAND_ZC && AR_MODE != MHC_AR_ISLAND_ZC_I8) {
    const dim3 grid(ROW_KERNEL_HIDDEN / SPLIT_D, 1);
    hc_combine_ar_split_kernel<S, AR_MODE><<<grid, BLOCK_THREADS, 0, stream>>>(
        static_cast<const S *>(h), static_cast<const __half *>(sub), state,
        static_cast<S *>(h_out), rows, ar);
  } else {
    hc_combine_ar_row_kernel<S, AR_MODE><<<rows, ROW_THREADS, 0, stream>>>(
        static_cast<const S *>(h), static_cast<const __half *>(sub), state,
        static_cast<S *>(h_out), ar);
  }
  return cudaGetLastError();
}

template <typename S>
int32_t launch_combine_ar(const void *h, const void *sub, const float *state, void *h_out,
                          int32_t rows, const MhcArDesc &ar, cudaStream_t stream) {
  switch (ar.mode) {
    case MHC_AR_CLIQUE:
      return launch_combine_ar_mode<S, MHC_AR_CLIQUE>(h, sub, state, h_out, rows, ar, stream);
    case MHC_AR_ISLAND:
      return launch_combine_ar_mode<S, MHC_AR_ISLAND>(h, sub, state, h_out, rows, ar, stream);
    case MHC_AR_ISLAND_ZC:
    case MHC_AR_ISLAND_ZC_I8:
      return launch_mhc_ar_zc<S, true>(sub, h, state, h_out, rows, ar, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

template <typename S, typename A>
int32_t launch_combine(const void *h, const void *sub, const float *state, void *h_out, int32_t rows, int32_t hidden,
                       cudaStream_t stream) {
  const dim3 grid((hidden / VEC + COMBINE_THREADS - 1) / COMBINE_THREADS, rows);
  hc_combine_kernel<S, A><<<grid, COMBINE_THREADS, 0, stream>>>(static_cast<const S *>(h), static_cast<const A *>(sub),
                                                                state, static_cast<S *>(h_out), hidden);
  return cudaGetLastError();
}

template <typename T>
int32_t launch_entry(const void *h, const float *state, const float *norm_w, void *x_out, int32_t rows, int32_t hidden,
                     float norm_eps, cudaStream_t stream) {
  hc_entry_kernel<T><<<rows, BLOCK_THREADS, 0, stream>>>(static_cast<const T *>(h), state, norm_w,
                                                          static_cast<T *>(x_out), hidden, norm_eps);
  return cudaGetLastError();
}

template <typename T>
int32_t launch_mean_norm(const void *h, const float *norm_w, void *out, int32_t rows, int32_t n, int32_t hidden,
                         float norm_eps, cudaStream_t stream) {
  hc_mean_norm_kernel<T><<<rows, BLOCK_THREADS, 0, stream>>>(static_cast<const T *>(h), norm_w, static_cast<T *>(out),
                                                              n, hidden, norm_eps);
  return cudaGetLastError();
}

template <typename T>
int32_t launch_route(const void *logits, const float *bias, float *top_weights, uint32_t *top_indices, int32_t rows,
                     int32_t n_experts, float route_scale, cudaStream_t stream) {
  const int blocks = (rows + BLOCK_WARPS - 1) / BLOCK_WARPS;
  glm5_route_top8_kernel<T><<<blocks, BLOCK_THREADS, 0, stream>>>(static_cast<const T *>(logits), bias, top_weights,
                                                                  top_indices, rows, n_experts, route_scale);
  return cudaGetLastError();
}

}  // namespace

extern "C" int32_t mistralrs_v100_glm5_hc_workspace(int32_t rows, int32_t hidden, size_t *partial_floats,
                                                    size_t *counter_words) {
  if (rows < 1 || !valid_hidden(hidden) || partial_floats == nullptr || counter_words == nullptr) {
    return cudaErrorInvalidValue;
  }
  *partial_floats = static_cast<size_t>(rows) * (hidden / SPLIT_D) * PSTRIDE;
  *counter_words = static_cast<size_t>(rows);
  return cudaSuccess;
}

extern "C" int32_t mistralrs_v100_glm5_hc_boundary(const HcArgs *args, int64_t stream) {
  if (args == nullptr) {
    return cudaErrorInvalidValue;
  }
  const HcArgs &a = *args;
  const bool update = a.h_new != nullptr;
  const bool need_scratch = !use_row_kernel(a);
  const bool ar_active = a.ar.mode != MHC_AR_NONE;
  const bool ar_mode_ok = a.ar.mode == MHC_AR_CLIQUE || a.ar.mode == MHC_AR_ISLAND ||
                          a.ar.mode == MHC_AR_ISLAND_ZC || a.ar.mode == MHC_AR_ISLAND_ZC_I8;
  const bool ar_bridge_ok = (a.ar.mode != MHC_AR_ISLAND && a.ar.mode != MHC_AR_ISLAND_ZC &&
                             a.ar.mode != MHC_AR_ISLAND_ZC_I8) ||
                            a.ar.bridge != nullptr;
  if (a.rows < 1 || !valid_hidden(a.hidden) || a.sinkhorn_iters < 1 || a.plan < PLAN_AUTO || a.plan > PLAN_TWO ||
      a.h_prev == nullptr || (a.hc_fn == nullptr && a.hc_fn_f16 == nullptr) || a.hc_scale == nullptr ||
      a.hc_base == nullptr ||
      a.state == nullptr || (need_scratch && (a.partials == nullptr || a.counters == nullptr)) ||
      (update && (a.sub_out == nullptr || a.prev_state == nullptr)) || (a.x != nullptr && a.norm_w == nullptr) ||
      (ar_active && (!update || a.rows > ROW_KERNEL_MAX_ROWS || a.hidden != ROW_KERNEL_HIDDEN ||
                     (a.plan == PLAN_SINGLE && a.rows > SINGLE_MAX_ROWS) ||
                     (a.io != IO_F16 && a.io != IO_F32_F16) || a.ar.own == nullptr ||
                     !ar_mode_ok || !ar_bridge_ok))) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  switch (a.io) {
    case IO_F16:
      return launch_boundary<__half, __half>(a, st);
    case IO_BF16:
      return launch_boundary<Bf16Bits, Bf16Bits>(a, st);
    case IO_F32:
      return launch_boundary<float, float>(a, st);
    case IO_F32_F16:
      return launch_boundary<float, __half>(a, st);
    default:
      return cudaErrorInvalidValue;
  }
}

extern "C" int32_t mistralrs_v100_glm5_hc_combine(const void *h, const void *sub_out, const float *state, void *h_out,
                                                  int32_t rows, int32_t hidden, int32_t io, int64_t stream) {
  if (rows < 1 || hidden < VEC || hidden % VEC != 0 || h == nullptr || sub_out == nullptr || state == nullptr ||
      h_out == nullptr) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  switch (io) {
    case IO_F16:
      return launch_combine<__half, __half>(h, sub_out, state, h_out, rows, hidden, st);
    case IO_BF16:
      return launch_combine<Bf16Bits, Bf16Bits>(h, sub_out, state, h_out, rows, hidden, st);
    case IO_F32:
      return launch_combine<float, float>(h, sub_out, state, h_out, rows, hidden, st);
    case IO_F32_F16:
      return launch_combine<float, __half>(h, sub_out, state, h_out, rows, hidden, st);
    default:
      return cudaErrorInvalidValue;
  }
}

extern "C" int32_t mistralrs_v100_glm5_hc_combine_ar(const void *h, const void *sub_out, const float *state,
                                                     void *h_out, int32_t rows, int32_t hidden, int32_t io,
                                                     const MhcArDesc *ar, int64_t stream) {
  if (ar == nullptr || ar->mode == MHC_AR_NONE) {
    return mistralrs_v100_glm5_hc_combine(h, sub_out, state, h_out, rows, hidden, io, stream);
  }
  const bool mode_ok = ar->mode == MHC_AR_CLIQUE || ar->mode == MHC_AR_ISLAND ||
                       ar->mode == MHC_AR_ISLAND_ZC || ar->mode == MHC_AR_ISLAND_ZC_I8;
  const bool bridge_ok = (ar->mode != MHC_AR_ISLAND && ar->mode != MHC_AR_ISLAND_ZC &&
                          ar->mode != MHC_AR_ISLAND_ZC_I8) ||
                         ar->bridge != nullptr;
  if (rows < 1 || rows > ROW_KERNEL_MAX_ROWS || hidden != ROW_KERNEL_HIDDEN || h == nullptr ||
      sub_out == nullptr || state == nullptr || h_out == nullptr || ar->own == nullptr ||
      !mode_ok || !bridge_ok) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  switch (io) {
    case IO_F16:
      return launch_combine_ar<__half>(h, sub_out, state, h_out, rows, *ar, st);
    case IO_F32_F16:
      return launch_combine_ar<float>(h, sub_out, state, h_out, rows, *ar, st);
    default:
      return cudaErrorInvalidValue;
  }
}

extern "C" size_t mistralrs_v100_glm5_mhc_ar_bridge_bytes() {
  return sizeof(MhcHostBridge);
}

extern "C" size_t mistralrs_v100_glm5_mhc_ar_zc_bridge_bytes() {
  return sizeof(MhcZcProxyBridge);
}

extern "C" void mistralrs_v100_glm5_mhc_ar_zc_bridge_ptrs(void *host_bridge, uint32_t **tx_seq,
                                                          uint32_t **tx_bytes, uint32_t **rx_seq,
                                                          uint8_t **tx_data, uint8_t **rx_data,
                                                          size_t *slot_stride) {
  MhcZcProxyBridge *zc = static_cast<MhcZcProxyBridge *>(host_bridge);
  *tx_seq = zc->tx_seq;
  *tx_bytes = zc->tx_bytes;
  *rx_seq = zc->rx_seq;
  *tx_data = reinterpret_cast<uint8_t *>(zc->tx_data);
  *rx_data = reinterpret_cast<uint8_t *>(zc->rx_data);
  *slot_stride = MHC_ZC_SLOT_BYTES;
}

extern "C" int32_t mistralrs_v100_glm5_mhc_ar_handle_bytes() {
  return static_cast<int32_t>(sizeof(cudaIpcMemHandle_t));
}

extern "C" int32_t mistralrs_v100_glm5_mhc_ar_can_access_peer(int32_t dev, int32_t peer, int32_t *can) {
  if (can == nullptr) {
    return cudaErrorInvalidValue;
  }
  *can = 0;
  return cudaDeviceCanAccessPeer(can, dev, peer);
}

extern "C" int32_t mistralrs_v100_glm5_mhc_ar_enable_peer(int32_t dev, int32_t peer) {
  cudaError_t err = cudaSetDevice(dev);
  if (err != cudaSuccess) {
    return err;
  }
  err = cudaDeviceEnablePeerAccess(peer, 0);
  if (err == cudaErrorPeerAccessAlreadyEnabled) {
    cudaGetLastError();
    return cudaSuccess;
  }
  return err;
}

extern "C" int32_t mistralrs_v100_glm5_mhc_ar_alloc(void **own_out, void *ipc_handle_out) {
  if (own_out == nullptr) {
    return cudaErrorInvalidValue;
  }
  *own_out = nullptr;
  void *ptr = nullptr;
  cudaError_t err = cudaMalloc(&ptr, sizeof(MhcPeerBuffer));
  if (err != cudaSuccess) {
    return err;
  }
  err = cudaMemset(ptr, 0, sizeof(MhcPeerBuffer));
  if (err != cudaSuccess) {
    cudaFree(ptr);
    return err;
  }
  // Ensure zero-init completes before peers open the IPC handle.
  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    cudaFree(ptr);
    return err;
  }
  if (ipc_handle_out != nullptr) {
    err = cudaIpcGetMemHandle(static_cast<cudaIpcMemHandle_t *>(ipc_handle_out), ptr);
    if (err != cudaSuccess) {
      cudaFree(ptr);
      return err;
    }
  }
  *own_out = ptr;
  return cudaSuccess;
}

extern "C" int32_t mistralrs_v100_glm5_mhc_ar_open(const void *ipc_handle, void **peer_out) {
  if (ipc_handle == nullptr || peer_out == nullptr) {
    return cudaErrorInvalidValue;
  }
  *peer_out = nullptr;
  return cudaIpcOpenMemHandle(peer_out, *static_cast<const cudaIpcMemHandle_t *>(ipc_handle),
                              cudaIpcMemLazyEnablePeerAccess);
}

extern "C" int32_t mistralrs_v100_glm5_mhc_ar_close(void *ptr, int32_t is_own) {
  if (ptr == nullptr) {
    return cudaSuccess;
  }
  return is_own != 0 ? cudaFree(ptr) : cudaIpcCloseMemHandle(ptr);
}

extern "C" int32_t mistralrs_v100_glm5_hc_entry(const void *h, const float *state, const float *norm_w, void *x_out,
                                                int32_t rows, int32_t hidden, float norm_eps, int32_t io,
                                                int64_t stream) {
  if (rows < 1 || hidden < 1) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  switch (io) {
    case IO_F16:
      return launch_entry<__half>(h, state, norm_w, x_out, rows, hidden, norm_eps, st);
    case IO_BF16:
      return launch_entry<Bf16Bits>(h, state, norm_w, x_out, rows, hidden, norm_eps, st);
    case IO_F32:
      return launch_entry<float>(h, state, norm_w, x_out, rows, hidden, norm_eps, st);
    default:
      return cudaErrorInvalidValue;
  }
}

extern "C" int32_t mistralrs_v100_glm5_hc_mean_norm(const void *h, const float *norm_w, void *out, int32_t rows,
                                                    int32_t n, int32_t hidden, float norm_eps, int32_t io,
                                                    int64_t stream) {
  if (rows < 1 || n < 1 || n > MAX_HC_STREAMS || hidden < 1) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  switch (io) {
    case IO_F16:
      return launch_mean_norm<__half>(h, norm_w, out, rows, n, hidden, norm_eps, st);
    case IO_BF16:
      return launch_mean_norm<Bf16Bits>(h, norm_w, out, rows, n, hidden, norm_eps, st);
    case IO_F32:
      return launch_mean_norm<float>(h, norm_w, out, rows, n, hidden, norm_eps, st);
    default:
      return cudaErrorInvalidValue;
  }
}

extern "C" int32_t mistralrs_v100_glm5_route_top8(const void *logits, const float *bias, float *top_weights,
                                                  uint32_t *top_indices, int32_t rows, int32_t n_experts,
                                                  float route_scale, int32_t io, int64_t stream) {
  if (rows < 1 || n_experts < ROUTE_TOPK || n_experts > ROUTE_MAX_EXPERTS) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  switch (io) {
    case IO_F16:
      return launch_route<__half>(logits, bias, top_weights, top_indices, rows, n_experts, route_scale, st);
    case IO_BF16:
      return launch_route<Bf16Bits>(logits, bias, top_weights, top_indices, rows, n_experts, route_scale, st);
    case IO_F32:
      return launch_route<float>(logits, bias, top_weights, top_indices, rows, n_experts, route_scale, st);
    default:
      return cudaErrorInvalidValue;
  }
}
