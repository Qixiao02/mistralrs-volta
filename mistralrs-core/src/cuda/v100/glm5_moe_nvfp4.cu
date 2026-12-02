// Portions adapted from 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM), Apache License 2.0, and through it from
// v100-skinny (https://github.com/dnv2003/v100-skinny), MIT License; modified. See THIRD_PARTY_NOTICES.md.
// GLM-5.3 W4A16 NVFP4 experts on SM70: v100_nvfp4_moe.cu's m1 decode over its lane-major stacks with the clamped
// SwiGLU and an ungated shared expert, plus the elementwise pieces of the grouped prefill path.

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int NVFP4_GROUP = 16;
constexpr int HALVES_PER_VEC = 8;
constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int TILE_ROWS = WARP;
// e4m3 bits shifted into f16 read as the scale times 2^-8; times 2^15 the f16 scale is s * 2^7, finite for every
// e4m3 value, so decoded weights carry w * s * 2^-7 exactly.
constexpr unsigned short F16_2POW15 = 0x7800;
constexpr float DECODED_SCALE = 128.0f;
// Lanes that hold row 0 of their quad pair's 8x8 result.
constexpr int ROW0_LANE_MASK = 17;
constexpr int M1_GROUPS_PER_WARP = 5;
constexpr int M1_MAX_SPLIT = 32;
constexpr int GATE_UP_SM_THREADS = 1024;
constexpr int GATE_UP_PAIR_SLICES = 2;
constexpr int GATE_UP_SHORT_TAIL = 4;
constexpr int V100_SMS = 80;
constexpr int DOWN_KSPLIT = 2;
constexpr int DOWN_GROUPED_TILE_PAIRS = 2;
constexpr int DOWN_GROUPED_WARPS = DOWN_GROUPED_TILE_PAIRS * DOWN_KSPLIT;
constexpr int DOWN_GROUPED_MIN_BLOCKS = 8;
constexpr int GLM5_TOPK = 8;
// Groups a down warp keeps in flight, and the blocks per SM its registers are sized for (hidden / 32 tiles fit).
constexpr int DOWN_UNROLL = 4;
constexpr int DOWN_MIN_BLOCKS = 4;
constexpr int ELEMENTWISE_THREADS = 256;
constexpr int ELEMENTWISE_MAX_BLOCKS = V100_SMS * GATE_UP_SM_THREADS / ELEMENTWISE_THREADS;
constexpr int ROUTE_SUM_THREADS = 256;
constexpr int FRONT_WARPS = 8;
// Warps that split one front item's k range; a block holds FRONT_ITEMS items.
constexpr int FRONT_SPLIT = 4;
constexpr int FRONT_ITEMS = FRONT_WARPS / FRONT_SPLIT;
// Tokens whose dot products one pass over a weight row accumulates.
constexpr int FRONT_TOKENS = 8;
// Blocks per SM the front and down kernels are register-sized for: T=1 fits 4/SM, T=2..8 uses 3/SM for zero spill.
constexpr int FRONT_MIN_BLOCKS = 4;
constexpr int FRONT_MIN_BLOCKS_MULTI = 3;
constexpr int ROUTE_WARPS = 4;
// Experts per lane of the routing warp: up to 384.
constexpr int ROUTE_SLOTS = 12;
constexpr int MAX_ROUTE_EXPERTS = ROUTE_SLOTS * WARP;
constexpr int MAX_DECODE_ROUTES = 512;
constexpr float ROUTE_NORM_EPS = 1e-20f;
// Independent weight loads a lane keeps in flight in the dense row kernels.
constexpr int FRONT_UNROLL = 4;
constexpr int GROUPED_MID_MIN_ROUTES = 48;
constexpr int GROUPED_MID_MAX_SPLIT = 16;
constexpr int GROUPED_SMALL_MIN_ROUTES = 24;
constexpr int GROUPED_WIDE_MIN_ROUTES = 160;
constexpr int GROUPED_WIDE_MAX_SPLIT = 8;
constexpr int GROUPED_SLICE_UNROLL = 2;
constexpr int TC_FRONT_ROWS = 8;
constexpr int TC_FRONT_W_ROWS = 2 * TC_FRONT_ROWS;
constexpr int TC_FRONT_WARP_TOKENS = 16;
constexpr int TC_FRONT_SEG = 32;
constexpr int TC_FRONT_VECS = TC_FRONT_SEG / HALVES_PER_VEC;
constexpr int TC_FRONT_HALF_VECS = TC_FRONT_VECS / 2;
constexpr int TC_FRONT_MIN_BLOCKS = 3;
constexpr int TC_FRONT_TC8_WARPS_K = 8;
constexpr int TC_FRONT_TC8_MIN_BLOCKS = 2;
constexpr int TC_SD_K = 16;
constexpr int W8_GROUP = 64;
constexpr uint32_t W8_SIGN_FLIP = 0x80808080u;
constexpr uint32_t W8_FP16_EXP = 0x64006400u;
constexpr unsigned short W8_FP16_BIAS_HALF = 0x6480u;
constexpr uint32_t W8_PERM_LO = 0x5150u;
constexpr uint32_t W8_PERM_HI = 0x5352u;
constexpr unsigned int FAST_PACK_A_MASK = 0x8e8e8e8eu;
constexpr unsigned int FAST_PACK_B_MAG_MASK = 0x0e0e0e0eu;
constexpr unsigned int FAST_PACK_B_SIGN_MASK = 0x80808080u;
constexpr unsigned int FAST_PACK_PRMT_EVEN = 0x2404u;
constexpr unsigned int FAST_PACK_PRMT_ODD = 0x3414u;
constexpr int FAST_PACK_THREADS = 256;
constexpr size_t FAST_PACK_MAX_BLOCKS = 4096;

__device__ __forceinline__ uint4 dequant_w8_half8(uint32_t lo, uint32_t hi, __half2 sc2) {
  const uint32_t u_lo = lo ^ W8_SIGN_FLIP;
  const uint32_t u_hi = hi ^ W8_SIGN_FLIP;
  const uint32_t raw[4] = {
      __byte_perm(u_lo, W8_FP16_EXP, W8_PERM_LO),
      __byte_perm(u_lo, W8_FP16_EXP, W8_PERM_HI),
      __byte_perm(u_hi, W8_FP16_EXP, W8_PERM_LO),
      __byte_perm(u_hi, W8_FP16_EXP, W8_PERM_HI),
  };
  const __half bh = __ushort_as_half(W8_FP16_BIAS_HALF);
  const __half2 bias2 = __halves2half2(bh, bh);
  uint4 out;
  __half2 *h = reinterpret_cast<__half2 *>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[i] = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&raw[i]), bias2), sc2);
  }
  return out;
}

__device__ __forceinline__ __half2 group_scale(unsigned int code) {
  const unsigned short bits = (unsigned short)(((code & 0x80u) << 8) | ((code & 0x7fu) << 7));
  const __half s = __hmul(__ushort_as_half(bits), __ushort_as_half(F16_2POW15));
  return __halves2half2(s, s);
}

__host__ __device__ __forceinline__ uint32_t nvfp4_pack_byte(uint32_t a, uint32_t b) {
  return ((a & 0x8u) << 4) | ((b & 0x7u) << 4) | ((a & 0x7u) << 1) | ((b >> 3) & 0x1u);
}

__host__ __device__ __forceinline__ void nvfp4_unpack_byte(uint32_t byte, uint32_t &a, uint32_t &b) {
  a = ((byte >> 4) & 0x8u) | ((byte >> 1) & 0x7u);
  b = ((byte & 0x1u) << 3) | ((byte >> 4) & 0x7u);
}

// Load-time bijection of 8 lane-major E2M1 nibbles per u32 into 4 fast-decode bytes (9 INT32 ops/u32 vs 15).
__host__ __device__ __forceinline__ uint32_t nvfp4_fast_pack_u32(uint32_t w) {
  const uint32_t b0 = nvfp4_pack_byte(w & 0xfu, (w >> 8) & 0xfu);
  const uint32_t b1 = nvfp4_pack_byte((w >> 4) & 0xfu, (w >> 12) & 0xfu);
  const uint32_t b2 = nvfp4_pack_byte((w >> 16) & 0xfu, (w >> 24) & 0xfu);
  const uint32_t b3 = nvfp4_pack_byte((w >> 20) & 0xfu, (w >> 28) & 0xfu);
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__host__ __device__ __forceinline__ uint32_t nvfp4_fast_unpack_u32(uint32_t p) {
  uint32_t n0, n1, n2, n3, n4, n5, n6, n7;
  nvfp4_unpack_byte(p & 0xffu, n0, n2);
  nvfp4_unpack_byte((p >> 8) & 0xffu, n1, n3);
  nvfp4_unpack_byte((p >> 16) & 0xffu, n4, n6);
  nvfp4_unpack_byte((p >> 24) & 0xffu, n5, n7);
  return n0 | (n1 << 4) | (n2 << 8) | (n3 << 12) | (n4 << 16) | (n5 << 20) | (n6 << 24) | (n7 << 28);
}

__device__ __forceinline__ unsigned int lop3_or_and(unsigned int a, unsigned int b, unsigned int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  unsigned int out;
  asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
  return out;
#else
  return a | (b & c);
#endif
}

// 8 lane-major e2m1 values as 4 f16 pairs in k order, times `scale`. e2m1 bits at f16 bits 11..9 read as the
// value times 2^-14.
template <bool FAST_PACK = false>
__device__ __forceinline__ void decode8(unsigned int w, __half2 scale, __half2 *out) {
  if constexpr (FAST_PACK) {
    const unsigned int a = w & FAST_PACK_A_MASK;
    const unsigned int v0 = __byte_perm(a, 0u, FAST_PACK_PRMT_EVEN);
    const unsigned int v1 = __byte_perm(a, 0u, FAST_PACK_PRMT_ODD);
    const unsigned int bm = (w >> 3) & FAST_PACK_B_MAG_MASK;
    const unsigned int bs = w << 7;
    const unsigned int b = lop3_or_and(bm, bs, FAST_PACK_B_SIGN_MASK);
    const unsigned int v2 = __byte_perm(b, 0u, FAST_PACK_PRMT_EVEN);
    const unsigned int v3 = __byte_perm(b, 0u, FAST_PACK_PRMT_ODD);
    __half2 h0, h1, h2, h3;
    memcpy(&h0, &v0, sizeof(h0));
    memcpy(&h1, &v1, sizeof(h1));
    memcpy(&h2, &v2, sizeof(h2));
    memcpy(&h3, &v3, sizeof(h3));
    out[0] = __hmul2(h0, scale);
    out[1] = __hmul2(h1, scale);
    out[2] = __hmul2(h2, scale);
    out[3] = __hmul2(h3, scale);
    return;
  }
  constexpr unsigned int SIGN = 0x80008000u;
  constexpr unsigned int EXP_MANT = 0x0e000e00u;
  const unsigned int v[4] = {
      ((w << 12) & SIGN) | ((w << 9) & EXP_MANT),
      ((w << 8) & SIGN) | ((w << 5) & EXP_MANT),
      ((w << 4) & SIGN) | ((w << 1) & EXP_MANT),
      (w & SIGN) | ((w >> 3) & EXP_MANT),
  };
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __half2 raw;
    memcpy(&raw, &v[i], sizeof(raw));
    out[i] = __hmul2(raw, scale);
  }
}

#if __CUDA_ARCH__ == 700
#define GLM5_MMA_M8N8K4(C, A0, A1, B0, B1)                                    \
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "             \
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "              \
               "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                 \
               : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
                 "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                           \
               : "r"(A0), "r"(A1), "r"(B0), "r"(B1))
#else
#define GLM5_MMA_M8N8K4(C, A0, A1, B0, B1)                                    \
  do {                                                                        \
    (void)(C);                                                                \
    (void)(A0);                                                               \
    (void)(A1);                                                               \
    (void)(B0);                                                               \
    (void)(B1);                                                               \
    __trap();                                                                 \
  } while (0)
#endif

// One group: this lane's tile row times the A row; every lane carries the activation row and only row 0 is read.
template <bool FAST_PACK = false>
__device__ __forceinline__ void mma_group(float c[8], const uint2 &w, unsigned int code, const uint4 &a01,
                                          const uint4 &a23) {
  __half2 d[8];
  const __half2 scale = group_scale(code);
  decode8<FAST_PACK>(w.x, scale, d);
  decode8<FAST_PACK>(w.y, scale, d + 4);
  const unsigned int *b = reinterpret_cast<const unsigned int *>(d);
  GLM5_MMA_M8N8K4(c, a01.x, a01.y, b[0], b[1]);
  GLM5_MMA_M8N8K4(c, a01.z, a01.w, b[2], b[3]);
  GLM5_MMA_M8N8K4(c, a23.x, a23.y, b[4], b[5]);
  GLM5_MMA_M8N8K4(c, a23.z, a23.w, b[6], b[7]);
}

__device__ __forceinline__ void load_a(const __half *x, int g, uint4 &a01, uint4 &a23) {
  a01 = *reinterpret_cast<const uint4 *>(x + g * NVFP4_GROUP);
  a23 = *reinterpret_cast<const uint4 *>(x + g * NVFP4_GROUP + HALVES_PER_VEC);
}

// First of the four columns a row-0 lane holds: accumulators 0, 1, 4, 5 are columns base, base + 1, base + 4, base + 5.
__device__ __forceinline__ int row0_base(int lane) { return ((lane >> 2) & 3) * 8 | (((lane >> 1) & 1) << 1); }

__device__ __forceinline__ void store_row0(float *dst, const float c[8], int lane) {
  if ((lane & ROW0_LANE_MASK) == 0) {
    const int base = row0_base(lane);
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
      for (int off = 0; off < 2; ++off) {
        dst[base | off | (pair << 2)] = c[pair * 4 + off];
      }
    }
  }
}

__device__ __forceinline__ int frag_row(int lane) { return (lane & 3) + ((lane & 16) ? 4 : 0); }

__device__ __forceinline__ int frag_local_row(int lane, int i) { return (lane & 1) + 2 * ((i >> 1) & 1); }

__device__ __forceinline__ int frag_col(int lane, int i) {
  return ((lane >> 2) & 3) * 8 + 2 * ((lane >> 1) & 1) + (i & 1) + 4 * (i >> 2);
}

__device__ __forceinline__ void store_half4(float dst[4][TILE_ROWS], const float c[8], int lane, bool upper) {
  if ((lane >= 16) == upper) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      dst[frag_local_row(lane, i)][frag_col(lane, i)] = c[i];
    }
  }
}

struct __align__(16) MoeDecodeTile {
  int32_t expert;
  int32_t count;
  uint16_t routes[GLM5_TOPK];
  uint32_t pad[2];
};
static_assert(sizeof(MoeDecodeTile) == 32, "32B decode tile");

struct Nvfp4Experts {
  const uint8_t *weight;
  const uint8_t *scales;
  const float *global_scales;
};

__device__ __forceinline__ int map_local_expert(int global_e, int expert_base, int expert_stride, int experts) {
  const int rel = global_e - expert_base;
  if (rel < 0) {
    return -1;
  }
  int local_e;
  if (expert_stride <= 1) {
    local_e = rel;
  } else if (expert_stride == 2) {
    if ((rel & 1) != 0) {
      return -1;
    }
    local_e = rel >> 1;
  } else {
    if (rel % expert_stride != 0) {
      return -1;
    }
    local_e = rel / expert_stride;
  }
  return local_e < experts ? local_e : -1;
}

// Offset of `lane`'s group 0 in the tile of rows [row0, row0 + 32): uint2 units for weights, bytes for scales.
__device__ __forceinline__ size_t tile_offset(size_t row0, int groups, int lane) { return row0 * groups + lane; }

template <bool FAST_PACK = false>
__device__ __forceinline__ void m1_groups(float c[8], const Nvfp4Experts &w, size_t off, const __half *x, int g0,
                                          int g1) {
  const uint2 *wp = reinterpret_cast<const uint2 *>(w.weight) + off;
  const uint8_t *sp = w.scales + off;
#pragma unroll DOWN_UNROLL
  for (int g = g0; g < g1; ++g) {
    const uint2 p = __ldcs(wp + g * WARP);
    const unsigned int sc = __ldg(sp + g * WARP);
    uint4 a01, a23;
    load_a(x, g, a01, a23);
    mma_group<FAST_PACK>(c, p, sc, a01, a23);
  }
}

__device__ __forceinline__ float silu_f(float v) { return v / (1.0f + __expf(-v)); }

// GLM's SwiGLU on f16-rounded projections: silu(min(gate, limit)) * clamp(up, -limit, limit), in f32.
__device__ __forceinline__ float clamped_swiglu_f(__half gate, __half up, float limit) {
  float g = __half2float(gate);
  float u = __half2float(up);
  if (isfinite(limit)) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  return silu_f(g) * u;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = WARP / 2; offset > 0; offset /= 2) {
    v += __shfl_xor_sync(FULL_MASK, v, offset);
  }
  return v;
}

__device__ __forceinline__ float dot8_half(const uint4 &a, const uint4 &b) {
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

// Eight bf16 weights (raw bits, k order) against eight f16 activations, in f32.
__device__ __forceinline__ float dot8_bf16_half(const uint4 &w, const uint4 &x) {
  const unsigned int *wb = reinterpret_cast<const unsigned int *>(&w);
  const __half2 *hx = reinterpret_cast<const __half2 *>(&x);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < HALVES_PER_VEC / 2; ++i) {
    const float2 fx = __half22float2(hx[i]);
    acc = fmaf(__uint_as_float(wb[i] << 16), fx.x, acc);
    acc = fmaf(__uint_as_float(wb[i] & 0xffff0000u), fx.y, acc);
  }
  return acc;
}

// One warp, one row: out[t, row] = f16(w[row, :] . a[t, :]) for f16 w [rows, k] and a [tokens, k], FRONT_TOKENS tokens a pass.
__device__ __forceinline__ void dense_row_warp(const __half *w, const __half *a, __half *out, int tokens, int rows, int k,
                                               int row, int lane) {
  const uint4 *wr = reinterpret_cast<const uint4 *>(w + (size_t)row * k);
  for (int t0 = 0; t0 < tokens; t0 += FRONT_TOKENS) {
    const int nt = min(FRONT_TOKENS, tokens - t0);
    float acc[FRONT_TOKENS] = {};
#pragma unroll 2
    for (int v = lane; v < k / HALVES_PER_VEC; v += WARP) {
      const uint4 wv = __ldg(wr + v);
#pragma unroll
      for (int i = 0; i < FRONT_TOKENS; ++i) {
        if (i < nt) {
          acc[i] += dot8_half(wv, __ldg(reinterpret_cast<const uint4 *>(a + (size_t)(t0 + i) * k) + v));
        }
      }
    }
#pragma unroll
    for (int i = 0; i < FRONT_TOKENS; ++i) {
      if (i < nt) {
        const float s = warp_sum(acc[i]);
        if (lane == 0) {
          out[(size_t)(t0 + i) * rows + row] = __float2half_rn(s);
        }
      }
    }
  }
}

// Eight bf16 weights (raw bits, k order) converted in registers to eight f16 values.
__device__ __forceinline__ uint4 bf16x8_to_f16x8(const uint4 &w) {
  const unsigned int *wb = reinterpret_cast<const unsigned int *>(&w);
  uint4 out;
  __half2 *h = reinterpret_cast<__half2 *>(&out);
#pragma unroll
  for (int i = 0; i < HALVES_PER_VEC / 2; ++i) {
    h[i] = __floats2half2_rn(__uint_as_float(wb[i] << 16), __uint_as_float(wb[i] & 0xffff0000u));
  }
  return out;
}

__device__ __forceinline__ int tc_acc_row(int lane, int i) { return (lane & 1) + (i & 2) + 4 * (lane >> 4); }

__device__ __forceinline__ int tc_acc_col(int lane, int i) {
  return 2 * ((lane >> 1) & 1) + (i & 1) + 4 * (i >> 2);
}

// One warp computes 8 output columns [row0, row0 + 8) across up to 16 tokens per pass on mma.m8n8k4.
__device__ __forceinline__ void shared_down_tc_warp(const __half *w, const signed char *w_q, const __half *w_s,
                                                    const __half *a, __half *out, int tokens, int rows, int inner,
                                                    int row0, int lane) {
  const int qp = (lane >> 2) & 3;
  const int qp_m = qp & 1;
  const int qp_k = qp >> 1;
  const int slot = frag_row(lane);
  const int w_row = min(row0 + slot, rows - 1);
  const bool use_w8 = w_q != nullptr;
  const __half *wr = w + (size_t)w_row * inner + qp_k * HALVES_PER_VEC;
  const signed char *wr_q = w_q + (size_t)w_row * inner + qp_k * HALVES_PER_VEC;
  const __half *wr_s = w_s + (size_t)w_row * (inner / W8_GROUP);
  for (int t_base = 0; t_base < tokens; t_base += TC_FRONT_WARP_TOKENS) {
    const int tok_in = t_base + qp_m * TC_FRONT_ROWS + slot;
    const __half *ar = a + (size_t)tok_in * inner + qp_k * HALVES_PER_VEC;
    float acc[8] = {};
    for (int k0 = 0; k0 < inner; k0 += TC_SD_K) {
      uint4 av;
      if (use_w8) {
        const uint2 qv = __ldg(reinterpret_cast<const uint2 *>(wr_q + k0));
        const __half2 sc2 = __half2half2(__ldg(wr_s + (k0 / W8_GROUP)));
        av = dequant_w8_half8(qv.x, qv.y, sc2);
      } else {
        av = __ldg(reinterpret_cast<const uint4 *>(wr + k0));
      }
      const uint4 bv = tok_in < tokens ? __ldg(reinterpret_cast<const uint4 *>(ar + k0)) : make_uint4(0u, 0u, 0u, 0u);
      GLM5_MMA_M8N8K4(acc, av.x, av.y, bv.x, bv.y);
      GLM5_MMA_M8N8K4(acc, av.z, av.w, bv.z, bv.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] += __shfl_xor_sync(FULL_MASK, acc[i], 8);
    }
    if (qp_k == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col = row0 + tc_acc_row(lane, i);
        const int tok = t_base + qp_m * TC_FRONT_ROWS + tc_acc_col(lane, i);
        if (tok < tokens && col < rows) {
          out[(size_t)tok * rows + col] = __float2half_rn(acc[i]);
        }
      }
    }
  }
}

// The shared expert's down projection, run as leading rows (`blockIdx.y < grid_rows`) of the routed gate/up grid.
struct SharedDown {
  const __half *w;
  const signed char *w_q;
  const __half *w_s;
  const __half *a;
  __half *out;
  int grid_rows;
  int tokens;
  int rows;
  int inner;
  int tc;
};

template <bool FAST_PACK = false>
__device__ __forceinline__ void gate_up_group(float cg[8], float cu[8], const uint2 *gw, const uint2 *uw,
                                              const uint8_t *gs, const uint8_t *us, const __half *xr, int g) {
  const uint2 pg = __ldcs(gw + g * WARP);
  const uint2 pu = __ldcs(uw + g * WARP);
  const unsigned int sg = __ldg(gs + g * WARP);
  const unsigned int su = __ldg(us + g * WARP);
  uint4 a01, a23;
  load_a(xr, g, a01, a23);
  mma_group<FAST_PACK>(cg, pg, sg, a01, a23);
  mma_group<FAST_PACK>(cu, pu, su, a01, a23);
}

template <bool UNROLLED, bool FAST_PACK = false>
__device__ __forceinline__ void gate_up_slice(float cg[8], float cu[8], const uint2 *gw, const uint2 *uw,
                                              const uint8_t *gs, const uint8_t *us, const __half *xr, int g0,
                                              int g1) {
  if (UNROLLED && g1 - g0 == M1_GROUPS_PER_WARP) {
#pragma unroll
    for (int i = 0; i < M1_GROUPS_PER_WARP; ++i) {
      gate_up_group<FAST_PACK>(cg, cu, gw, uw, gs, us, xr, g0 + i);
    }
    return;
  }
#pragma unroll M1_GROUPS_PER_WARP
  for (int g = g0; g < g1; ++g) {
    gate_up_group<FAST_PACK>(cg, cu, gw, uw, gs, us, xr, g);
  }
}

template <bool FAST_PACK = false>
__device__ __forceinline__ void grouped_gate_up_slice(float cg[8], float cu[8], const uint2 *gw, const uint2 *uw,
                                                      const uint8_t *gs, const uint8_t *us, const __half *xr, int g0,
                                                      int g1) {
#pragma unroll GROUPED_SLICE_UNROLL
  for (int g = g0; g < g1; ++g) {
    gate_up_group<FAST_PACK>(cg, cu, gw, uw, gs, us, xr, g);
  }
}

constexpr int gate_up_min_blocks(int threads, bool shared) {
  const int base = threads >= GATE_UP_SM_THREADS ? 1 : GATE_UP_SM_THREADS / threads;
  return (shared && base == 4) ? 3 : base;
}

// grid: (inter / 32, [sd.grid_rows +] routes), block: SPLIT / SLICES warps. With SHARED, leading grid rows run the
// shared down projection first so long shared-down warps do not lag behind routed tiles.
template <int SPLIT, int SLICES, bool SHARED, bool FAST_PACK = false>
__global__ void __launch_bounds__(SPLIT / SLICES * WARP, gate_up_min_blocks(SPLIT / SLICES * WARP, SHARED))
    glm5_nvfp4_gate_up_kernel(const __half *__restrict__ x, Nvfp4Experts gate, Nvfp4Experts up,
                              const uint32_t *__restrict__ ids, __half *__restrict__ out, int topk, int n, int k,
                              float limit, int expert_base, int expert_stride, int local_experts, SharedDown sd) {
  constexpr int WARPS = SPLIT / SLICES;
  __shared__ float part[2][SPLIT][TILE_ROWS];
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  if constexpr (SHARED) {
    if ((int)blockIdx.y < sd.grid_rows) {
      const int warp_id = (blockIdx.y * gridDim.x + blockIdx.x) * WARPS + warp;
      if (sd.tc != 0) {
        const int row0 = warp_id * TC_FRONT_ROWS;
        if (row0 < sd.rows) {
          shared_down_tc_warp(sd.w, sd.w_q, sd.w_s, sd.a, sd.out, sd.tokens, sd.rows, sd.inner, row0, lane);
        }
      } else if (warp_id < sd.rows) {
        dense_row_warp(sd.w, sd.a, sd.out, sd.tokens, sd.rows, sd.inner, warp_id, lane);
      }
      return;
    }
  }
  const int route = SHARED ? ((int)blockIdx.y - sd.grid_rows) : (int)blockIdx.y;
  const int local_e = map_local_expert(static_cast<int>(ids[route]), expert_base, expert_stride, local_experts);
  if (local_e < 0) {
    return;
  }
  const size_t row0 = static_cast<size_t>(local_e) * n + blockIdx.x * TILE_ROWS;
  const int groups = k / NVFP4_GROUP;
  const int per = (groups + SPLIT - 1) / SPLIT;
  const size_t off = tile_offset(row0, groups, lane);
  const uint2 *gw = reinterpret_cast<const uint2 *>(gate.weight) + off;
  const uint2 *uw = reinterpret_cast<const uint2 *>(up.weight) + off;
  const uint8_t *gs = gate.scales + off;
  const uint8_t *us = up.scales + off;
  const __half *xr = x + (size_t)(route / topk) * k;
#pragma unroll
  for (int s = 0; s < SLICES; ++s) {
    const int slice = s * WARPS + warp;
    float cg[8] = {};
    float cu[8] = {};
    gate_up_slice<(SLICES > 1), FAST_PACK>(cg, cu, gw, uw, gs, us, xr, slice * per, min(groups, (slice + 1) * per));
    store_row0(part[0][slice], cg, lane);
    store_row0(part[1][slice], cu, lane);
  }
  float gate_scale = 0.0f;
  float up_scale = 0.0f;
  if (warp == 0) {
    gate_scale = gate.global_scales[row0 + lane];
    up_scale = up.global_scales[row0 + lane];
  }
  __syncthreads();
  if (warp == 0) {
    float g = 0.0f;
    float u = 0.0f;
#pragma unroll
    for (int i = 0; i < SPLIT; ++i) {
      g += part[0][i][lane];
      u += part[1][i][lane];
    }
    const __half gh = __float2half_rn(g * DECODED_SCALE * gate_scale);
    const __half uh = __float2half_rn(u * DECODED_SCALE * up_scale);
    out[(size_t)route * n + blockIdx.x * TILE_ROWS + lane] = __float2half_rn(clamped_swiglu_f(gh, uh, limit));
  }
}

template <int SPLIT, bool SHARED, bool FAST_PACK = false>
__global__ void __launch_bounds__(SPLIT *WARP, gate_up_min_blocks(SPLIT *WARP, SHARED))
    glm5_nvfp4_grouped_gate_up_kernel(const __half *__restrict__ x, Nvfp4Experts gate, Nvfp4Experts up,
                                      const MoeDecodeTile *__restrict__ tiles, const int32_t *__restrict__ num_tiles,
                                      __half *__restrict__ out, int topk, int n, int k, float limit, SharedDown sd) {
  __shared__ float part[2][SPLIT][4][TILE_ROWS];
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  if constexpr (SHARED) {
    if ((int)blockIdx.y < sd.grid_rows) {
      const int warp_id = (blockIdx.y * gridDim.x + blockIdx.x) * SPLIT + warp;
      if (sd.tc != 0) {
        const int row0 = warp_id * TC_FRONT_ROWS;
        if (row0 < sd.rows) {
          shared_down_tc_warp(sd.w, sd.w_q, sd.w_s, sd.a, sd.out, sd.tokens, sd.rows, sd.inner, row0, lane);
        }
      } else if (warp_id < sd.rows) {
        dense_row_warp(sd.w, sd.a, sd.out, sd.tokens, sd.rows, sd.inner, warp_id, lane);
      }
      return;
    }
  }
  const int tile_y = SHARED ? ((int)blockIdx.y - sd.grid_rows) : (int)blockIdx.y;
  if (tile_y >= __ldg(num_tiles)) {
    return;
  }
  const MoeDecodeTile *tp = tiles + tile_y;
  const int td_expert = __ldg(&tp->expert);
  const int td_count = __ldg(&tp->count);
  const size_t row0 = (size_t)td_expert * n + blockIdx.x * TILE_ROWS;
  const int groups = k / NVFP4_GROUP;
  const int per = (groups + SPLIT - 1) / SPLIT;
  const size_t off = tile_offset(row0, groups, lane);
  const uint2 *gw = reinterpret_cast<const uint2 *>(gate.weight) + off;
  const uint2 *uw = reinterpret_cast<const uint2 *>(up.weight) + off;
  const uint8_t *gs = gate.scales + off;
  const uint8_t *us = up.scales + off;
  const int r_in = frag_row(lane);
  const int route_in = (int)__ldg(&tp->routes[r_in < td_count ? r_in : 0]);
  const __half *xr = x + (size_t)(route_in / topk) * k;
  float cg[8] = {};
  float cu[8] = {};
  if constexpr (SPLIT <= GROUPED_WIDE_MAX_SPLIT) {
    grouped_gate_up_slice<FAST_PACK>(cg, cu, gw, uw, gs, us, xr, warp * per, min(groups, (warp + 1) * per));
  } else {
    gate_up_slice<false, FAST_PACK>(cg, cu, gw, uw, gs, us, xr, warp * per, min(groups, (warp + 1) * per));
  }
  store_half4(part[0][warp], cg, lane, false);
  store_half4(part[1][warp], cu, lane, false);
  float gate_scale = 0.0f;
  float up_scale = 0.0f;
  if (warp < 4) {
    gate_scale = gate.global_scales[row0 + lane];
    up_scale = up.global_scales[row0 + lane];
  }
  __syncthreads();
  const int n_lo = min(4, td_count);
  for (int r = warp; r < n_lo; r += SPLIT) {
    float g = 0.0f;
    float u = 0.0f;
#pragma unroll
    for (int i = 0; i < SPLIT; ++i) {
      g += part[0][i][r][lane];
      u += part[1][i][r][lane];
    }
    const __half gh = __float2half_rn(g * DECODED_SCALE * gate_scale);
    const __half uh = __float2half_rn(u * DECODED_SCALE * up_scale);
    out[(size_t)__ldg(&tp->routes[r]) * n + blockIdx.x * TILE_ROWS + lane] =
        __float2half_rn(clamped_swiglu_f(gh, uh, limit));
  }
  if (td_count > 4) {
    __syncthreads();
    store_half4(part[0][warp], cg, lane, true);
    store_half4(part[1][warp], cu, lane, true);
    __syncthreads();
    const int n_hi = td_count - 4;
    for (int r = warp; r < n_hi; r += SPLIT) {
      float g = 0.0f;
      float u = 0.0f;
#pragma unroll
      for (int i = 0; i < SPLIT; ++i) {
        g += part[0][i][r][lane];
        u += part[1][i][r][lane];
      }
      const __half gh = __float2half_rn(g * DECODED_SCALE * gate_scale);
      const __half uh = __float2half_rn(u * DECODED_SCALE * up_scale);
      out[(size_t)__ldg(&tp->routes[4 + r]) * n + blockIdx.x * TILE_ROWS + lane] =
          __float2half_rn(clamped_swiglu_f(gh, uh, limit));
    }
  }
}

// Two CTAs per SM hide each other's prologue and epilogue; one per SM wins a partial wave or one wave and a short tail.
inline bool gate_up_pairs(int blocks, int sms) {
  const int slots = GATE_UP_PAIR_SLICES * sms;
  const int tail = blocks % slots;
  const bool short_tail = blocks - tail <= slots && tail != 0 && tail * GATE_UP_SHORT_TAIL <= slots;
  return blocks > sms && !short_tail;
}

__device__ __forceinline__ void take_row0(float row[4], float c[8]) {
  row[0] = c[0];
  row[1] = c[1];
  row[2] = c[4];
  row[3] = c[5];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    c[i] = 0.0f;
  }
}

// grid: (hidden / 32, tokens), block: TOPK warps; warp w owns route slot w over both k halves. Route outputs are
// rounded to f16 like the unfused gather, summed weighted in slot order, then the shared expert output is added.
template <int TOPK, bool FAST_PACK = false>
__global__ void __launch_bounds__(TOPK *WARP, DOWN_MIN_BLOCKS)
    glm5_nvfp4_down_reduce_kernel(const __half *__restrict__ act, Nvfp4Experts down,
                                  const uint32_t *__restrict__ ids, const float *__restrict__ topk_weights,
                                  const __half *__restrict__ shared_out, __half *__restrict__ out, int n, int k,
                                  int expert_base, int expert_stride, int local_experts) {
  __shared__ float part[TOPK][TILE_ROWS];
  const int lane = threadIdx.x % WARP;
  const int slot = threadIdx.x / WARP;
  const int token = blockIdx.y;
  const int route = token * TOPK + slot;
  const int col = blockIdx.x * TILE_ROWS + lane;
  float shared = 0.0f;
  if (slot == 0 && shared_out != nullptr) {
    shared = __half2float(shared_out[(size_t)token * n + col]);
  }
  const int local_e = map_local_expert(static_cast<int>(ids[route]), expert_base, expert_stride, local_experts);
  if (local_e < 0) {
    part[slot][lane] = 0.0f;
  } else {
    const size_t row0 = static_cast<size_t>(local_e) * n + blockIdx.x * TILE_ROWS;
    const int groups = k / NVFP4_GROUP;
    const int per = groups / DOWN_KSPLIT;
    const size_t off = tile_offset(row0, groups, lane);
    const __half *xr = act + (size_t)route * k;
    const bool writer = (lane & ROW0_LANE_MASK) == 0;
    const int base = row0_base(lane);
    float2 scale_lo = make_float2(0.0f, 0.0f);
    float2 scale_hi = make_float2(0.0f, 0.0f);
    float weight = 0.0f;
    if (writer) {
      scale_lo = *reinterpret_cast<const float2 *>(down.global_scales + row0 + base);
      scale_hi = *reinterpret_cast<const float2 *>(down.global_scales + row0 + base + 4);
      weight = topk_weights[route];
    }
    float c[8] = {};
    float lo[4];
    float hi[4];
    m1_groups<FAST_PACK>(c, down, off, xr, 0, per);
    take_row0(lo, c);
    m1_groups<FAST_PACK>(c, down, off, xr, per, groups);
    take_row0(hi, c);
    if (writer) {
      const float scale[4] = {scale_lo.x, scale_lo.y, scale_hi.x, scale_hi.y};
      const int cols[4] = {base, base | 1, base | 4, base | 5};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        part[slot][cols[i]] = weight * __half2float(__float2half_rn((lo[i] + hi[i]) * DECODED_SCALE * scale[i]));
      }
    }
  }
  __syncthreads();
  if (slot != 0) {
    return;
  }
  float total = 0.0f;
#pragma unroll
  for (int i = 0; i < TOPK; ++i) {
    total += part[i][lane];
  }
  if (shared_out != nullptr) {
    total += shared;
  }
  out[(size_t)token * n + col] = __float2half_rn(total);
}

template <bool FAST_PACK = false>
__global__ void __launch_bounds__(DOWN_GROUPED_WARPS *WARP, DOWN_GROUPED_MIN_BLOCKS)
    glm5_nvfp4_grouped_down_kernel(const __half *__restrict__ act, Nvfp4Experts down,
                                   const MoeDecodeTile *__restrict__ tiles, const int32_t *__restrict__ num_tiles,
                                   __half *__restrict__ ys, int n, int k) {
  if ((int)blockIdx.y >= __ldg(num_tiles)) {
    return;
  }
  __shared__ float part[DOWN_GROUPED_TILE_PAIRS][DOWN_KSPLIT][GLM5_TOPK][TILE_ROWS];
  const MoeDecodeTile *tp = tiles + blockIdx.y;
  const int td_expert = __ldg(&tp->expert);
  const int td_count = __ldg(&tp->count);
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int pair = warp / DOWN_KSPLIT;
  const int khalf = warp % DOWN_KSPLIT;
  const int col_tile = blockIdx.x * DOWN_GROUPED_TILE_PAIRS + pair;
  const bool valid_col = col_tile < n / TILE_ROWS;
  const int groups = k / NVFP4_GROUP;
  const int per = groups / DOWN_KSPLIT;
  const int g0 = khalf == 0 ? 0 : per;
  const int g1 = khalf == 0 ? per : groups;
  if (valid_col) {
    const size_t row0 = (size_t)td_expert * n + col_tile * TILE_ROWS;
    const size_t off = tile_offset(row0, groups, lane);
    const int r_in = frag_row(lane);
    const int route_in = (int)__ldg(&tp->routes[r_in < td_count ? r_in : 0]);
    const __half *xr = act + (size_t)route_in * k;
    float c[8] = {};
    m1_groups<FAST_PACK>(c, down, off, xr, g0, g1);
    const int r_hi = (lane & 16) ? 4 : 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      part[pair][khalf][r_hi + frag_local_row(lane, i)][frag_col(lane, i)] = c[i];
    }
  }
  __syncthreads();
  if (valid_col) {
    const size_t row0 = (size_t)td_expert * n + col_tile * TILE_ROWS;
    const float scale = down.global_scales[row0 + lane];
    for (int r = khalf; r < td_count; r += DOWN_KSPLIT) {
      const float sum = part[pair][0][r][lane] + part[pair][1][r][lane];
      ys[(size_t)__ldg(&tp->routes[r]) * n + col_tile * TILE_ROWS + lane] =
          __float2half_rn(sum * DECODED_SCALE * scale);
    }
  }
}

__global__ void __launch_bounds__(ROUTE_SUM_THREADS)
    glm5_decode_route_sum_kernel(const __half2 *__restrict__ ys, const uint32_t *__restrict__ ids,
                                 const float *__restrict__ weights, const __half2 *__restrict__ shared,
                                 __half2 *__restrict__ out, int topk, int cols2, int expert_base, int expert_stride,
                                 int local_experts) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * ROUTE_SUM_THREADS + threadIdx.x;
  if (c >= cols2) {
    return;
  }
  float2 acc = make_float2(0.0f, 0.0f);
  for (int k = 0; k < topk; ++k) {
    const size_t route = (size_t)t * topk + k;
    const int local_e = map_local_expert(static_cast<int>(ids[route]), expert_base, expert_stride, local_experts);
    if (local_e >= 0) {
      const float w = weights[route];
      const float2 v = __half22float2(ys[route * cols2 + c]);
      acc.x = __fadd_rn(acc.x, __fmul_rn(w, v.x));
      acc.y = __fadd_rn(acc.y, __fmul_rn(w, v.y));
    }
  }
  if (shared != nullptr) {
    const float2 s = __half22float2(shared[(size_t)t * cols2 + c]);
    acc.x = __fadd_rn(acc.x, s.x);
    acc.y = __fadd_rn(acc.y, s.y);
  }
  out[(size_t)t * cols2 + c] = __floats2half2_rn(acc.x, acc.y);
}

// grid: ceil(rows / FRONT_WARPS), one warp per row: out[t, r] = f16(w[r, :] . a[t, :]) for f16 w [rows, k] and
// a [tokens, k], FRONT_TOKENS tokens a pass.
__global__ void __launch_bounds__(FRONT_WARPS *WARP)
    glm5_dense_rows_kernel(const __half *__restrict__ w, const __half *__restrict__ a, __half *__restrict__ out,
                           int tokens, int rows, int k) {
  const int row = blockIdx.x * FRONT_WARPS + threadIdx.x / WARP;
  if (row < rows) {
    dense_row_warp(w, a, out, tokens, rows, k, row, threadIdx.x % WARP);
  }
}

__global__ void __launch_bounds__(FRONT_WARPS *WARP)
    glm5_shared_down_tc_kernel(const __half *__restrict__ w, const signed char *__restrict__ w_q,
                               const __half *__restrict__ w_s, const __half *__restrict__ a, __half *__restrict__ out,
                               int tokens, int rows, int k) {
  const int row0 = (blockIdx.x * FRONT_WARPS + threadIdx.x / WARP) * TC_FRONT_ROWS;
  if (row0 < rows) {
    shared_down_tc_warp(w, w_q, w_s, a, out, tokens, rows, k, row0, threadIdx.x % WARP);
  }
}

// A selection score and expert as one key that orders by score, then by the lower expert.
__device__ __forceinline__ unsigned long long route_key(float sel, int e) {
  const unsigned int bits = __float_as_uint(sel);
  const unsigned int ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
  return ((unsigned long long)ordered << 32) | (unsigned int)~e;
}

// One warp, one token: the top GLM5_TOPK of sigmoid(logit) + bias (ties to the lower expert), weighted by the unbiased
// sigmoid, normalized and scaled. Logits come from L2: another block may have just written them.
__device__ __forceinline__ void route_topk_warp(const float *logits_row, const float *__restrict__ bias,
                                                uint32_t *ids_row, float *weights_row, int experts,
                                                float route_scale, int lane) {
  unsigned long long key[ROUTE_SLOTS];
#pragma unroll
  for (int i = 0; i < ROUTE_SLOTS; ++i) {
    const int e = lane + WARP * i;
    key[i] = 0ull;
    if (e < experts) {
      const float sv = 1.0f / (1.0f + __expf(-__ldcg(logits_row + e)));
      key[i] = route_key(sv + bias[e], e);
    }
  }
  float top_s = 0.0f;
  int top_e = 0;
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < GLM5_TOPK; ++k) {
    unsigned long long best = 0ull;
#pragma unroll
    for (int i = 0; i < ROUTE_SLOTS; ++i) {
      best = key[i] > best ? key[i] : best;
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
      const unsigned long long other = __shfl_xor_sync(FULL_MASK, best, offset);
      best = other > best ? other : best;
    }
    const int e = (int)~(unsigned int)best;
    const int slot = e / WARP;
    if (lane == e % WARP) {
#pragma unroll
      for (int i = 0; i < ROUTE_SLOTS; ++i) {
        if (i == slot) {
          key[i] = 0ull;
        }
      }
    }
    float picked = 0.0f;
    if (lane == 0) {
      picked = 1.0f / (1.0f + __expf(-__ldcg(logits_row + e)));
    }
    picked = __shfl_sync(FULL_MASK, picked, 0);
    sum += picked;
    if (lane == k) {
      top_s = picked;
      top_e = e;
    }
  }
  if (lane < GLM5_TOPK) {
    ids_row[lane] = (uint32_t)top_e;
    weights_row[lane] = top_s * (route_scale / (sum + ROUTE_NORM_EPS));
  }
}

__device__ __forceinline__ void route_topk_warp_f16(const __half *__restrict__ logits_row,
                                                    const float *__restrict__ bias, uint32_t *ids_row,
                                                    float *weights_row, int experts, float route_scale, int lane) {
  unsigned long long key[ROUTE_SLOTS];
#pragma unroll
  for (int i = 0; i < ROUTE_SLOTS; ++i) {
    const int e = lane + WARP * i;
    key[i] = 0ull;
    if (e < experts) {
      const float sv = 1.0f / (1.0f + __expf(-__half2float(__ldg(logits_row + e))));
      key[i] = route_key(sv + __ldg(bias + e), e);
    }
  }
  float top_s = 0.0f;
  int top_e = 0;
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < GLM5_TOPK; ++k) {
    unsigned long long best = 0ull;
#pragma unroll
    for (int i = 0; i < ROUTE_SLOTS; ++i) {
      best = key[i] > best ? key[i] : best;
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
      const unsigned long long other = __shfl_xor_sync(FULL_MASK, best, offset);
      best = other > best ? other : best;
    }
    const int e = (int)~(unsigned int)best;
    const int slot = e / WARP;
    if (lane == e % WARP) {
#pragma unroll
      for (int i = 0; i < ROUTE_SLOTS; ++i) {
        if (i == slot) {
          key[i] = 0ull;
        }
      }
    }
    float picked = 0.0f;
    if (lane == 0) {
      picked = 1.0f / (1.0f + __expf(-__half2float(__ldg(logits_row + e))));
    }
    picked = __shfl_sync(FULL_MASK, picked, 0);
    sum += picked;
    if (lane == k) {
      top_s = picked;
      top_e = e;
    }
  }
  if (lane < GLM5_TOPK) {
    ids_row[lane] = (uint32_t)top_e;
    weights_row[lane] = top_s * (route_scale / (sum + ROUTE_NORM_EPS));
  }
}

// One warp per token: top-8 routing over cols [0, experts) and clamped SwiGLU over [experts, experts + 2*shared_inter).
__global__ void __launch_bounds__(ROUTE_WARPS *WARP)
    glm5_fused_route_swiglu_f16_kernel(const __half *__restrict__ fused, const float *__restrict__ bias,
                                       uint32_t *__restrict__ ids, float *__restrict__ weights,
                                       __half *__restrict__ shared_act, int tokens, int experts, int shared_inter,
                                       float route_scale, float swiglu_limit) {
  const int token = blockIdx.x * ROUTE_WARPS + threadIdx.x / WARP;
  if (token >= tokens) {
    return;
  }
  const int lane = threadIdx.x % WARP;
  const size_t stride = static_cast<size_t>(experts + 2 * shared_inter);
  const __half *row = fused + static_cast<size_t>(token) * stride;
  route_topk_warp_f16(row, bias, ids + static_cast<size_t>(token) * GLM5_TOPK,
                      weights + static_cast<size_t>(token) * GLM5_TOPK, experts, route_scale, lane);
  const __half *gate = row + experts;
  const __half *up = gate + shared_inter;
  __half *dst = shared_act + static_cast<size_t>(token) * shared_inter;
  for (int c = lane; c < shared_inter; c += WARP) {
    dst[c] = __float2half_rn(clamped_swiglu_f(__ldg(gate + c), __ldg(up + c), swiglu_limit));
  }
}

__global__ void __launch_bounds__(FAST_PACK_THREADS)
    glm5_nvfp4_fast_pack_inplace_kernel(uint32_t *__restrict__ words, size_t count) {
  const size_t stride = static_cast<size_t>(gridDim.x) * FAST_PACK_THREADS;
  for (size_t i = static_cast<size_t>(blockIdx.x) * FAST_PACK_THREADS + threadIdx.x; i < count; i += stride) {
    words[i] = nvfp4_fast_pack_u32(words[i]);
  }
}

__global__ void __launch_bounds__(FAST_PACK_THREADS)
    glm5_nvfp4_fast_unpack_inplace_kernel(uint32_t *__restrict__ words, size_t count) {
  const size_t stride = static_cast<size_t>(gridDim.x) * FAST_PACK_THREADS;
  for (size_t i = static_cast<size_t>(blockIdx.x) * FAST_PACK_THREADS + threadIdx.x; i < count; i += stride) {
    words[i] = nvfp4_fast_unpack_u32(words[i]);
  }
}

__global__ void __launch_bounds__(FAST_PACK_THREADS)
    glm5_nvfp4_fast_decode_parity_kernel(const uint32_t *__restrict__ words, const uint8_t *__restrict__ scales,
                                         uint32_t *__restrict__ ref_out, uint32_t *__restrict__ fast_out,
                                         size_t count) {
  const size_t stride = static_cast<size_t>(gridDim.x) * FAST_PACK_THREADS;
  for (size_t i = static_cast<size_t>(blockIdx.x) * FAST_PACK_THREADS + threadIdx.x; i < count; i += stride) {
    const uint32_t w = words[i];
    const __half2 sc = group_scale(static_cast<unsigned int>(scales[i]));
    __half2 r[4];
    __half2 f[4];
    decode8<false>(w, sc, r);
    decode8<true>(nvfp4_fast_pack_u32(w), sc, f);
    uint32_t rb[4];
    uint32_t fb[4];
    memcpy(rb, r, sizeof(rb));
    memcpy(fb, f, sizeof(fb));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      ref_out[i * 4 + j] = rb[j];
      fast_out[i * 4 + j] = fb[j];
    }
  }
}

// grid: ceil(tokens / ROUTE_WARPS), one warp per token.
__global__ void __launch_bounds__(ROUTE_WARPS *WARP)
    glm5_route_topk_kernel(const float *__restrict__ logits, const float *__restrict__ bias,
                           uint32_t *__restrict__ ids, float *__restrict__ weights, int tokens, int experts,
                           float route_scale) {
  const int token = blockIdx.x * ROUTE_WARPS + threadIdx.x / WARP;
  if (token < tokens) {
    route_topk_warp(logits + (size_t)token * experts, bias, ids + (size_t)token * GLM5_TOPK,
                    weights + (size_t)token * GLM5_TOPK, experts, route_scale, threadIdx.x % WARP);
  }
}

struct BinSmem {
  uint32_t counts[MAX_ROUTE_EXPERTS];
  uint32_t offsets[MAX_ROUTE_EXPERTS];
  uint16_t ids[MAX_DECODE_ROUTES];
  uint16_t sorted[MAX_DECODE_ROUTES];
  uint16_t active_exp[MAX_ROUTE_EXPERTS];
  uint16_t active_tile[MAX_ROUTE_EXPERTS];
  int32_t num_active;
};

// Parallel O(routes) expert-major route binning into up to 8 routes per mma.m8n8k4 tile in SMEM.
__device__ __forceinline__ void bin_decode_routes(const uint32_t *ids, int routes, int experts, int expert_base,
                                                  int expert_stride, MoeDecodeTile *tiles, int32_t *num_tiles_out,
                                                  BinSmem &s) {
  const int tid = threadIdx.x;
  for (int e = tid; e < experts; e += FRONT_WARPS * WARP) {
    s.counts[e] = 0u;
  }
  for (int r = tid; r < routes; r += FRONT_WARPS * WARP) {
    const int le = map_local_expert(static_cast<int>(ids[r]), expert_base, expert_stride, experts);
    s.ids[r] = le >= 0 ? static_cast<uint16_t>(le) : static_cast<uint16_t>(0xffffu);
  }
  __syncthreads();
  for (int r = tid; r < routes; r += FRONT_WARPS * WARP) {
    const uint16_t le = s.ids[r];
    if (le < static_cast<uint16_t>(experts)) {
      atomicAdd(&s.counts[le], 1u);
    }
  }
  __syncthreads();
  if (tid < WARP) {
    int occ_base = 0;
    int tile_base = 0;
    int row_base = 0;
    for (int base = 0; base < experts; base += WARP) {
      const int e = base + tid;
      const uint32_t cnt = e < experts ? s.counts[e] : 0u;
      const int occ = cnt > 0u ? 1 : 0;
      const int ntiles = static_cast<int>((cnt + GLM5_TOPK - 1u) / GLM5_TOPK);
      int occ_inc = occ;
      int tile_inc = ntiles;
      int row_inc = static_cast<int>(cnt);
#pragma unroll
      for (int offset = 1; offset < WARP; offset *= 2) {
        const int o = __shfl_up_sync(FULL_MASK, occ_inc, offset);
        const int t = __shfl_up_sync(FULL_MASK, tile_inc, offset);
        const int rw = __shfl_up_sync(FULL_MASK, row_inc, offset);
        if (tid >= offset) {
          occ_inc += o;
          tile_inc += t;
          row_inc += rw;
        }
      }
      if (e < experts) {
        s.offsets[e] = static_cast<uint32_t>(row_base + row_inc - static_cast<int>(cnt));
      }
      if (occ) {
        const int idx = occ_base + occ_inc - 1;
        s.active_exp[idx] = static_cast<uint16_t>(e);
        s.active_tile[idx] = static_cast<uint16_t>(tile_base + tile_inc - ntiles);
      }
      occ_base += __shfl_sync(FULL_MASK, occ_inc, WARP - 1);
      tile_base += __shfl_sync(FULL_MASK, tile_inc, WARP - 1);
      row_base += __shfl_sync(FULL_MASK, row_inc, WARP - 1);
    }
    if (tid == 0) {
      s.num_active = occ_base;
      *num_tiles_out = tile_base;
    }
  }
  __syncthreads();
  for (int r = tid; r < routes; r += FRONT_WARPS * WARP) {
    const uint16_t le = s.ids[r];
    if (le < static_cast<uint16_t>(experts)) {
      const uint32_t pos = atomicAdd(&s.offsets[le], 1u);
      s.sorted[pos] = static_cast<uint16_t>(r);
    }
  }
  __syncthreads();
  for (int a = tid; a < s.num_active; a += FRONT_WARPS * WARP) {
    const uint16_t e = s.active_exp[a];
    const int total_cnt = static_cast<int>(s.counts[e]);
    const int start = static_cast<int>(s.offsets[e]) - total_cnt;
    int t_idx = s.active_tile[a];
    for (int off = 0; off < total_cnt; off += GLM5_TOPK) {
      const int cnt = min(GLM5_TOPK, total_cnt - off);
      uint32_t r0 = 0u;
      uint32_t r1 = 0u;
      uint32_t r2 = 0u;
      uint32_t r3 = 0u;
      for (int j = 0; j < cnt; ++j) {
        const uint32_t v = static_cast<uint32_t>(s.sorted[start + off + j]) << ((j & 1) * 16);
        const int p = j >> 1;
        r0 = p == 0 ? (r0 | v) : r0;
        r1 = p == 1 ? (r1 | v) : r1;
        r2 = p == 2 ? (r2 | v) : r2;
        r3 = p == 3 ? (r3 | v) : r3;
      }
      uint4 *dst = reinterpret_cast<uint4 *>(tiles + t_idx);
      dst[0] = make_uint4(static_cast<uint32_t>(e), static_cast<uint32_t>(cnt), r0, r1);
      dst[1] = make_uint4(r2, r3, 0u, 0u);
      ++t_idx;
    }
  }
}

__global__ void __launch_bounds__(FRONT_WARPS *WARP)
    glm5_bin_routes_kernel(const uint32_t *__restrict__ ids, int routes, int experts, int expert_base,
                           int expert_stride, MoeDecodeTile *__restrict__ tiles, int32_t *__restrict__ num_tiles) {
  __shared__ BinSmem s;
  bin_decode_routes(ids, routes, experts, expert_base, expert_stride, tiles, num_tiles, s);
}

// What the router blocks of the front kernel need to pick the routes themselves: the last of them to finish (by `counter`,
// which that block resets for the next launch) runs the top-k over every logit.
struct RouteFold {
  const float *bias;
  uint32_t *ids;
  float *weights;
  unsigned int *counter;
  MoeDecodeTile *tiles;
  int32_t *num_tiles;
  float scale;
  int expert_base;
  int expert_stride;
  int local_experts;
};

union FrontSmem {
  float part[FRONT_WARPS][2][FRONT_TOKENS];
  BinSmem bin;
};

// Specialized single-token front kernel keeps registers <= 48 with zero spills at 4 CTAs/SM.
template <bool FOLD>
__global__ void __launch_bounds__(FRONT_WARPS *WARP, FRONT_MIN_BLOCKS)
    glm5_decode_front_t1_kernel(const __half *__restrict__ x, const uint16_t *__restrict__ router_w,
                                const __half *__restrict__ shared_gate, const __half *__restrict__ shared_up,
                                float *logits, __half *__restrict__ shared_act, int experts, int shared_inter,
                                int hidden, float limit, RouteFold route) {
  __shared__ float part[FRONT_WARPS][2];
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int split = warp % FRONT_SPLIT;
  const int item = blockIdx.x * FRONT_ITEMS + warp / FRONT_SPLIT;
  const bool router = item < experts;
  const bool valid = item < experts + shared_inter;
  const int row = item - experts;
  float a0 = 0.0f;
  float a1 = 0.0f;
  if (valid && router) {
    const uint4 *w = reinterpret_cast<const uint4 *>(router_w + (size_t)item * hidden);
#pragma unroll FRONT_UNROLL
    for (int v = split * WARP + lane; v < hidden / HALVES_PER_VEC; v += FRONT_SPLIT * WARP) {
      a0 += dot8_bf16_half(__ldg(w + v), __ldg(reinterpret_cast<const uint4 *>(x) + v));
    }
  } else if (valid) {
    const uint4 *wg = reinterpret_cast<const uint4 *>(shared_gate + (size_t)row * hidden);
    const uint4 *wu = reinterpret_cast<const uint4 *>(shared_up + (size_t)row * hidden);
#pragma unroll FRONT_UNROLL
    for (int v = split * WARP + lane; v < hidden / HALVES_PER_VEC; v += FRONT_SPLIT * WARP) {
      const uint4 xv = __ldg(reinterpret_cast<const uint4 *>(x) + v);
      a0 += dot8_half(__ldg(wg + v), xv);
      a1 += dot8_half(__ldg(wu + v), xv);
    }
  }
  const float s0 = warp_sum(a0);
  const float s1 = warp_sum(a1);
  if (lane == 0) {
    part[warp][0] = s0;
    part[warp][1] = s1;
  }
  __syncthreads();
  if (valid && split == 0 && lane == 0) {
    float t0 = 0.0f;
    float t1 = 0.0f;
#pragma unroll
    for (int s = 0; s < FRONT_SPLIT; ++s) {
      t0 += part[warp + s][0];
      t1 += part[warp + s][1];
    }
    if (router) {
      logits[item] = t0;
    } else {
      shared_act[row] = __float2half_rn(clamped_swiglu_f(__float2half_rn(t0), __float2half_rn(t1), limit));
    }
  }
  if (!FOLD) {
    return;
  }
  const int route_blocks = (experts + FRONT_ITEMS - 1) / FRONT_ITEMS;
  if ((int)blockIdx.x >= route_blocks) {
    return;
  }
  __shared__ unsigned int last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    last = atomicAdd(route.counter, 1u) == (unsigned int)route_blocks - 1;
  }
  __syncthreads();
  if (!last) {
    return;
  }
  if (threadIdx.x == 0) {
    *route.counter = 0u;
  }
  __threadfence();
  if (warp == 0) {
    route_topk_warp(logits, route.bias, route.ids, route.weights, experts, route.scale, lane);
  }
}

// grid: ceil((experts + shared_inter) / FRONT_ITEMS); FRONT_SPLIT warps split the k range of one item: router logit
// row e (bf16 weights) for items below `experts`, else shared gate/up row pair j (f16) whose clamped SwiGLU it writes.
template <bool FOLD>
__global__ void __launch_bounds__(FRONT_WARPS *WARP, FRONT_MIN_BLOCKS_MULTI)
    glm5_decode_front_kernel(const __half *__restrict__ x, const uint16_t *__restrict__ router_w,
                             const __half *__restrict__ shared_gate, const __half *__restrict__ shared_up,
                             float *logits, __half *__restrict__ shared_act, int tokens, int experts,
                             int shared_inter, int hidden, float limit, RouteFold route) {
  __shared__ FrontSmem sh;
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int split = warp % FRONT_SPLIT;
  const int item = blockIdx.x * FRONT_ITEMS + warp / FRONT_SPLIT;
  const bool router = item < experts;
  const bool valid = item < experts + shared_inter;
  const int row = item - experts;
  for (int t0 = 0; t0 < tokens; t0 += FRONT_TOKENS) {
    const int nt = min(FRONT_TOKENS, tokens - t0);
    float a0[FRONT_TOKENS] = {};
    float a1[FRONT_TOKENS] = {};
    if (valid && router) {
      const uint4 *w = reinterpret_cast<const uint4 *>(router_w + (size_t)item * hidden);
#pragma unroll FRONT_UNROLL
      for (int v = split * WARP + lane; v < hidden / HALVES_PER_VEC; v += FRONT_SPLIT * WARP) {
        const uint4 wv = __ldg(w + v);
#pragma unroll
        for (int i = 0; i < FRONT_TOKENS; ++i) {
          if (i < nt) {
            a0[i] += dot8_bf16_half(wv, __ldg(reinterpret_cast<const uint4 *>(x + (size_t)(t0 + i) * hidden) + v));
          }
        }
      }
    } else if (valid) {
      const uint4 *wg = reinterpret_cast<const uint4 *>(shared_gate + (size_t)row * hidden);
      const uint4 *wu = reinterpret_cast<const uint4 *>(shared_up + (size_t)row * hidden);
#pragma unroll FRONT_UNROLL
      for (int v = split * WARP + lane; v < hidden / HALVES_PER_VEC; v += FRONT_SPLIT * WARP) {
        const uint4 g = __ldg(wg + v);
        const uint4 u = __ldg(wu + v);
#pragma unroll
        for (int i = 0; i < FRONT_TOKENS; ++i) {
          if (i < nt) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4 *>(x + (size_t)(t0 + i) * hidden) + v);
            a0[i] += dot8_half(g, xv);
            a1[i] += dot8_half(u, xv);
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < FRONT_TOKENS; ++i) {
      const float s0 = warp_sum(a0[i]);
      const float s1 = warp_sum(a1[i]);
      if (lane == 0) {
        sh.part[warp][0][i] = s0;
        sh.part[warp][1][i] = s1;
      }
    }
    __syncthreads();
    if (valid && split == 0 && lane < nt) {
      float s0 = 0.0f;
      float s1 = 0.0f;
#pragma unroll
      for (int s = 0; s < FRONT_SPLIT; ++s) {
        s0 += sh.part[warp + s][0][lane];
        s1 += sh.part[warp + s][1][lane];
      }
      if (router) {
        logits[(size_t)(t0 + lane) * experts + item] = s0;
      } else {
        shared_act[(size_t)(t0 + lane) * shared_inter + row] =
            __float2half_rn(clamped_swiglu_f(__float2half_rn(s0), __float2half_rn(s1), limit));
      }
    }
    __syncthreads();
  }
  if (!FOLD) {
    return;
  }
  const int route_blocks = (experts + FRONT_ITEMS - 1) / FRONT_ITEMS;
  if ((int)blockIdx.x >= route_blocks) {
    return;
  }
  __shared__ unsigned int last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    last = atomicAdd(route.counter, 1u) == (unsigned int)route_blocks - 1;
  }
  __syncthreads();
  if (!last) {
    return;
  }
  if (threadIdx.x == 0) {
    *route.counter = 0u;
  }
  __threadfence();
  for (int t = warp; t < tokens; t += FRONT_WARPS) {
    route_topk_warp(logits + (size_t)t * experts, route.bias, route.ids + (size_t)t * GLM5_TOPK,
                    route.weights + (size_t)t * GLM5_TOPK, experts, route.scale, lane);
  }
  if (tokens > 1 && route.tiles != nullptr && route.num_tiles != nullptr) {
    __syncthreads();
    bin_decode_routes(route.ids, tokens * GLM5_TOPK, route.local_experts, route.expert_base, route.expert_stride,
                      route.tiles, route.num_tiles, sh.bin);
  }
}

// XOR column-vector swizzle keeps quad-pair uint4 shared-memory reads conflict-free across all 32 banks.
__device__ __forceinline__ int front_swizzle(int row, int vec) {
  return row * TC_FRONT_SEG + (vec ^ ((row >> 1) & 1) ^ (((row >> 3) & 1) << 1)) * HALVES_PER_VEC;
}

template <int WARPS_K> union FrontTcSmem {
  struct {
    __half w[WARPS_K][TC_FRONT_W_ROWS * TC_FRONT_SEG];
    __half x[FRONT_WARPS][TC_FRONT_WARP_TOKENS * TC_FRONT_SEG];
  } stage;
  float part[WARPS_K][2][(FRONT_WARPS / WARPS_K) * TC_FRONT_WARP_TOKENS][TC_FRONT_ROWS];
  BinSmem bin;
};

// SM70 mma.m8n8k4 front kernel (tokens = 9..64): reads router_w, shared_gate and shared_up once from HBM.
template <bool FOLD, int WARPS_K>
__global__ void __launch_bounds__(FRONT_WARPS *WARP, TC_FRONT_MIN_BLOCKS)
    glm5_decode_front_tc_kernel(const __half *__restrict__ x, const uint16_t *__restrict__ router_w,
                                const __half *__restrict__ shared_gate, const __half *__restrict__ shared_up,
                                float *logits, __half *__restrict__ shared_act, int tokens, int experts,
                                int shared_inter, int hidden, float limit, RouteFold route) {
  constexpr int WARPS_M = FRONT_WARPS / WARPS_K;
  __shared__ __align__(16) FrontTcSmem<WARPS_K> sh;
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int k_warp = warp / WARPS_M;
  const int m_warp = warp % WARPS_M;
  const int coop_tid = m_warp * WARP + lane;
  const int m_base = m_warp * TC_FRONT_WARP_TOKENS;
  const int route_blocks = (experts + TC_FRONT_ROWS - 1) / TC_FRONT_ROWS;
  const bool router = (int)blockIdx.x < route_blocks;
  const int item0 = (int)blockIdx.x * TC_FRONT_ROWS;
  const int row0 = ((int)blockIdx.x - route_blocks) * TC_FRONT_ROWS;

  const int segments = hidden / TC_FRONT_SEG;
  const int max_steps = (segments + WARPS_K - 1) / WARPS_K;
  const int w_row = coop_tid / TC_FRONT_VECS;
  const int w_vec = coop_tid % TC_FRONT_VECS;
  const int w_active_rows = router ? TC_FRONT_ROWS : TC_FRONT_W_ROWS;
  const int x_row0 = lane / TC_FRONT_VECS;
  const int x_row1 = x_row0 + TC_FRONT_ROWS;
  const int x_vec = lane % TC_FRONT_VECS;

  float acc_g[8] = {};
  float acc_u[8] = {};
  uint4 wv = make_uint4(0u, 0u, 0u, 0u);
  uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);

  const auto prefetch = [&](int seg) {
    if (w_row < w_active_rows) {
      if (router) {
        const int e = min(item0 + w_row, experts - 1);
        wv = bf16x8_to_f16x8(
            __ldg(reinterpret_cast<const uint4 *>(router_w + (size_t)e * hidden + seg * TC_FRONT_SEG) + w_vec));
      } else if (w_row < TC_FRONT_ROWS) {
        const int r = min(row0 + w_row, shared_inter - 1);
        wv = __ldg(reinterpret_cast<const uint4 *>(shared_gate + (size_t)r * hidden + seg * TC_FRONT_SEG) + w_vec);
      } else {
        const int r = min(row0 + (w_row - TC_FRONT_ROWS), shared_inter - 1);
        wv = __ldg(reinterpret_cast<const uint4 *>(shared_up + (size_t)r * hidden + seg * TC_FRONT_SEG) + w_vec);
      }
    }
    if (m_base < tokens) {
      const int t0 = m_base + x_row0;
      const int t1 = m_base + x_row1;
      xv0 = t0 < tokens ? __ldg(reinterpret_cast<const uint4 *>(x + (size_t)t0 * hidden + seg * TC_FRONT_SEG) + x_vec)
                        : make_uint4(0u, 0u, 0u, 0u);
      xv1 = t1 < tokens ? __ldg(reinterpret_cast<const uint4 *>(x + (size_t)t1 * hidden + seg * TC_FRONT_SEG) + x_vec)
                        : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  if (k_warp < segments) {
    prefetch(k_warp);
  }
  const int qp = (lane >> 2) & 3;
  const int qp_m = qp & 1;
  const int qp_k = qp >> 1;
  const int slot = frag_row(lane);
  __half *w_sh = sh.stage.w[k_warp];
  __half *x_sh = sh.stage.x[warp];

  for (int s = 0; s < max_steps; ++s) {
    const int seg = k_warp + s * WARPS_K;
    if (s > 0) {
      __syncthreads();
    }
    if (seg < segments) {
      if (w_row < w_active_rows) {
        *reinterpret_cast<uint4 *>(w_sh + front_swizzle(w_row, w_vec)) = wv;
      }
      if (m_base < tokens) {
        *reinterpret_cast<uint4 *>(x_sh + front_swizzle(x_row0, x_vec)) = xv0;
        *reinterpret_cast<uint4 *>(x_sh + front_swizzle(x_row1, x_vec)) = xv1;
      }
    }
    __syncthreads();
    const int next_seg = seg + WARPS_K;
    if (next_seg < segments) {
      prefetch(next_seg);
    }
    if (seg < segments && m_base < tokens) {
#pragma unroll
      for (int c = 0; c < TC_FRONT_HALF_VECS; ++c) {
        const int logical_vec = qp_k * TC_FRONT_HALF_VECS + c;
        const uint4 ag = *reinterpret_cast<const uint4 *>(w_sh + front_swizzle(slot, logical_vec));
        const uint4 bv = *reinterpret_cast<const uint4 *>(x_sh + front_swizzle(qp_m * TC_FRONT_ROWS + slot, logical_vec));
        GLM5_MMA_M8N8K4(acc_g, ag.x, ag.y, bv.x, bv.y);
        GLM5_MMA_M8N8K4(acc_g, ag.z, ag.w, bv.z, bv.w);
        if (!router) {
          const uint4 au = *reinterpret_cast<const uint4 *>(w_sh + front_swizzle(TC_FRONT_ROWS + slot, logical_vec));
          GLM5_MMA_M8N8K4(acc_u, au.x, au.y, bv.x, bv.y);
          GLM5_MMA_M8N8K4(acc_u, au.z, au.w, bv.z, bv.w);
        }
      }
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc_g[i] += __shfl_xor_sync(FULL_MASK, acc_g[i], 8);
    if (!router) {
      acc_u[i] += __shfl_xor_sync(FULL_MASK, acc_u[i], 8);
    }
  }
  __syncthreads();
  if (qp_k == 0 && m_base < tokens) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int t = m_base + qp_m * TC_FRONT_ROWS + tc_acc_col(lane, i);
      const int r = tc_acc_row(lane, i);
      sh.part[k_warp][0][t][r] = acc_g[i];
      if (!router) {
        sh.part[k_warp][1][t][r] = acc_u[i];
      }
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < tokens * TC_FRONT_ROWS; idx += FRONT_WARPS * WARP) {
    const int r = idx % TC_FRONT_ROWS;
    const int t = idx / TC_FRONT_ROWS;
    float s0 = 0.0f;
    float s1 = 0.0f;
#pragma unroll
    for (int ks = 0; ks < WARPS_K; ++ks) {
      s0 += sh.part[ks][0][t][r];
      if (!router) {
        s1 += sh.part[ks][1][t][r];
      }
    }
    if (router) {
      if (item0 + r < experts) {
        logits[(size_t)t * experts + item0 + r] = s0;
      }
    } else if (row0 + r < shared_inter) {
      shared_act[(size_t)t * shared_inter + row0 + r] =
          __float2half_rn(clamped_swiglu_f(__float2half_rn(s0), __float2half_rn(s1), limit));
    }
  }

  if constexpr (!FOLD) {
    return;
  }
  if (!router) {
    return;
  }
  __shared__ unsigned int last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    last = atomicAdd(route.counter, 1u) == (unsigned int)route_blocks - 1u;
  }
  __syncthreads();
  if (!last) {
    return;
  }
  if (threadIdx.x == 0) {
    *route.counter = 0u;
  }
  __threadfence();
  for (int t = warp; t < tokens; t += FRONT_WARPS) {
    route_topk_warp(logits + (size_t)t * experts, route.bias, route.ids + (size_t)t * GLM5_TOPK,
                    route.weights + (size_t)t * GLM5_TOPK, experts, route.scale, lane);
  }
  if (tokens > 1 && route.tiles != nullptr && route.num_tiles != nullptr) {
    __syncthreads();
    bin_decode_routes(route.ids, tokens * GLM5_TOPK, route.local_experts, route.expert_base, route.expert_stride,
                      route.tiles, route.num_tiles, sh.bin);
  }
}

// Zero-block-sync K-loop front kernel (tokens >= 8): gridDim.y tiles 16 tokens per block so 32 tokens saturate 80 SMs.
template <bool FOLD, bool W8_SHARED>
__global__ void __launch_bounds__(FRONT_WARPS *WARP, TC_FRONT_TC8_MIN_BLOCKS)
    glm5_decode_front_tc8_tiled_kernel(const __half *__restrict__ x, const uint16_t *__restrict__ router_w,
                                       const __half *__restrict__ shared_gate, const __half *__restrict__ shared_up,
                                       const signed char *__restrict__ shared_gate_q,
                                       const __half *__restrict__ shared_gate_s,
                                       const signed char *__restrict__ shared_up_q,
                                       const __half *__restrict__ shared_up_s, float *logits,
                                       __half *__restrict__ shared_act, int tokens, int experts, int shared_inter,
                                       int hidden, float limit, RouteFold route) {
  constexpr int WARPS_K = TC_FRONT_TC8_WARPS_K;
  __shared__ __align__(16) FrontTcSmem<WARPS_K> sh;
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int k_warp = warp;
  const int t_tile0 = (int)blockIdx.y * TC_FRONT_WARP_TOKENS;
  const int nt = min(TC_FRONT_WARP_TOKENS, tokens - t_tile0);
  const bool need_hi_m = nt > TC_FRONT_ROWS;
  const int route_blocks = (experts + TC_FRONT_ROWS - 1) / TC_FRONT_ROWS;
  const bool router = (int)blockIdx.x < route_blocks;
  const int item0 = (int)blockIdx.x * TC_FRONT_ROWS;
  const int row0 = ((int)blockIdx.x - route_blocks) * TC_FRONT_ROWS;

  const int segments = hidden / TC_FRONT_SEG;
  const int w8_groups = hidden / W8_GROUP;
  const int max_steps = (segments + WARPS_K - 1) / WARPS_K;
  const int w_row0 = lane / TC_FRONT_VECS;
  const int w_vec = lane % TC_FRONT_VECS;
  const int x_row0 = lane / TC_FRONT_VECS;
  const int x_row1 = x_row0 + TC_FRONT_ROWS;
  const int x_vec = lane % TC_FRONT_VECS;

  float acc_g[8] = {};
  float acc_u[8] = {};
  uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);

  const auto prefetch = [&](int seg) {
    if (router) {
      const int e = min(item0 + w_row0, experts - 1);
      wv0 = bf16x8_to_f16x8(
          __ldg(reinterpret_cast<const uint4 *>(router_w + (size_t)e * hidden + seg * TC_FRONT_SEG) + w_vec));
    } else if constexpr (W8_SHARED) {
      const int r = min(row0 + w_row0, shared_inter - 1);
      const int g_idx = seg >> 1;
      const uint2 qg = __ldg(reinterpret_cast<const uint2 *>(shared_gate_q + (size_t)r * hidden + seg * TC_FRONT_SEG) +
                             w_vec);
      const uint2 qu = __ldg(reinterpret_cast<const uint2 *>(shared_up_q + (size_t)r * hidden + seg * TC_FRONT_SEG) +
                             w_vec);
      const __half2 sg = __half2half2(__ldg(shared_gate_s + (size_t)r * w8_groups + g_idx));
      const __half2 su = __half2half2(__ldg(shared_up_s + (size_t)r * w8_groups + g_idx));
      wv0 = dequant_w8_half8(qg.x, qg.y, sg);
      wv1 = dequant_w8_half8(qu.x, qu.y, su);
    } else {
      const int r = min(row0 + w_row0, shared_inter - 1);
      wv0 = __ldg(reinterpret_cast<const uint4 *>(shared_gate + (size_t)r * hidden + seg * TC_FRONT_SEG) + w_vec);
      wv1 = __ldg(reinterpret_cast<const uint4 *>(shared_up + (size_t)r * hidden + seg * TC_FRONT_SEG) + w_vec);
    }
    const int t0 = t_tile0 + x_row0;
    xv0 = t0 < tokens ? __ldg(reinterpret_cast<const uint4 *>(x + (size_t)t0 * hidden + seg * TC_FRONT_SEG) + x_vec)
                      : make_uint4(0u, 0u, 0u, 0u);
    if (need_hi_m) {
      const int t1 = t_tile0 + x_row1;
      xv1 = t1 < tokens ? __ldg(reinterpret_cast<const uint4 *>(x + (size_t)t1 * hidden + seg * TC_FRONT_SEG) + x_vec)
                        : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  if (k_warp < segments) {
    prefetch(k_warp);
  }
  const int qp = (lane >> 2) & 3;
  const int qp_m = qp & 1;
  const int qp_k = qp >> 1;
  const int slot = frag_row(lane);
  __half *w_sh = sh.stage.w[k_warp];
  __half *x_sh = sh.stage.x[k_warp];

  for (int s = 0; s < max_steps; ++s) {
    const int seg = k_warp + s * WARPS_K;
    if (seg < segments) {
      *reinterpret_cast<uint4 *>(w_sh + front_swizzle(w_row0, w_vec)) = wv0;
      if (!router) {
        *reinterpret_cast<uint4 *>(w_sh + front_swizzle(TC_FRONT_ROWS + w_row0, w_vec)) = wv1;
      }
      *reinterpret_cast<uint4 *>(x_sh + front_swizzle(x_row0, x_vec)) = xv0;
      if (need_hi_m) {
        *reinterpret_cast<uint4 *>(x_sh + front_swizzle(x_row1, x_vec)) = xv1;
      }
    }
    __syncwarp();
    const int next_seg = seg + WARPS_K;
    if (next_seg < segments) {
      prefetch(next_seg);
    }
    if (seg < segments) {
      const int bx_row = (need_hi_m ? qp_m * TC_FRONT_ROWS : 0) + slot;
#pragma unroll
      for (int c = 0; c < TC_FRONT_HALF_VECS; ++c) {
        const int logical_vec = qp_k * TC_FRONT_HALF_VECS + c;
        const uint4 ag = *reinterpret_cast<const uint4 *>(w_sh + front_swizzle(slot, logical_vec));
        const uint4 bv = *reinterpret_cast<const uint4 *>(x_sh + front_swizzle(bx_row, logical_vec));
        GLM5_MMA_M8N8K4(acc_g, ag.x, ag.y, bv.x, bv.y);
        GLM5_MMA_M8N8K4(acc_g, ag.z, ag.w, bv.z, bv.w);
        if (!router) {
          const uint4 au = *reinterpret_cast<const uint4 *>(w_sh + front_swizzle(TC_FRONT_ROWS + slot, logical_vec));
          GLM5_MMA_M8N8K4(acc_u, au.x, au.y, bv.x, bv.y);
          GLM5_MMA_M8N8K4(acc_u, au.z, au.w, bv.z, bv.w);
        }
      }
    }
    __syncwarp();
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc_g[i] += __shfl_xor_sync(FULL_MASK, acc_g[i], 8);
    if (!router) {
      acc_u[i] += __shfl_xor_sync(FULL_MASK, acc_u[i], 8);
    }
  }
  __syncthreads();
  if (qp_k == 0 && (need_hi_m || qp_m == 0)) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lt = qp_m * TC_FRONT_ROWS + tc_acc_col(lane, i);
      const int r = tc_acc_row(lane, i);
      sh.part[k_warp][0][lt][r] = acc_g[i];
      if (!router) {
        sh.part[k_warp][1][lt][r] = acc_u[i];
      }
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < nt * TC_FRONT_ROWS; idx += FRONT_WARPS * WARP) {
    const int r = idx % TC_FRONT_ROWS;
    const int lt = idx / TC_FRONT_ROWS;
    const int t = t_tile0 + lt;
    float s0 = 0.0f;
    float s1 = 0.0f;
#pragma unroll
    for (int ks = 0; ks < WARPS_K; ++ks) {
      s0 += sh.part[ks][0][lt][r];
      if (!router) {
        s1 += sh.part[ks][1][lt][r];
      }
    }
    if (router) {
      if (item0 + r < experts) {
        logits[(size_t)t * experts + item0 + r] = s0;
      }
    } else if (row0 + r < shared_inter) {
      shared_act[(size_t)t * shared_inter + row0 + r] =
          __float2half_rn(clamped_swiglu_f(__float2half_rn(s0), __float2half_rn(s1), limit));
    }
  }

  if constexpr (!FOLD) {
    return;
  }
  if (!router) {
    return;
  }
  __shared__ unsigned int last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned int expected = (unsigned int)(route_blocks * (int)gridDim.y) - 1u;
    last = atomicAdd(route.counter, 1u) == expected;
  }
  __syncthreads();
  if (!last) {
    return;
  }
  if (threadIdx.x == 0) {
    *route.counter = 0u;
  }
  __threadfence();
  for (int t = warp; t < tokens; t += FRONT_WARPS) {
    route_topk_warp(logits + (size_t)t * experts, route.bias, route.ids + (size_t)t * GLM5_TOPK,
                    route.weights + (size_t)t * GLM5_TOPK, experts, route.scale, lane);
  }
  if (tokens > 1 && route.tiles != nullptr && route.num_tiles != nullptr) {
    __syncthreads();
    bin_decode_routes(route.ids, tokens * GLM5_TOPK, route.local_experts, route.expert_base, route.expert_stride,
                      route.tiles, route.num_tiles, sh.bin);
  }
}

inline int m1_split(int groups) {
  int split = 1;
  while (split * 2 <= M1_MAX_SPLIT && split * 2 * M1_GROUPS_PER_WARP <= groups) {
    split *= 2;
  }
  return split;
}

inline int grouped_m1_split(int groups, int routes) {
  const int split = m1_split(groups);
  if (routes >= GROUPED_WIDE_MIN_ROUTES && split > GROUPED_WIDE_MAX_SPLIT) {
    return GROUPED_WIDE_MAX_SPLIT;
  }
  if (routes >= GROUPED_MID_MIN_ROUTES && split > GROUPED_MID_MAX_SPLIT) {
    return GROUPED_MID_MAX_SPLIT;
  }
  if (routes >= GROUPED_SMALL_MIN_ROUTES && split > GROUPED_WIDE_MAX_SPLIT) {
    return GROUPED_WIDE_MAX_SPLIT;
  }
  return split;
}

inline int max_decode_tiles(int routes, int experts) {
  return routes <= experts ? routes : experts + (routes - experts) / GLM5_TOPK;
}

#define GLM5_M1_SPLITS(X) X(1) X(2) X(4) X(8) X(16) X(32)

__global__ void __launch_bounds__(ELEMENTWISE_THREADS)
    glm5_clamped_swiglu_kernel(const __half *__restrict__ gate, const __half *__restrict__ up,
                               __half *__restrict__ out, size_t count, float limit) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
    out[i] = __float2half_rn(clamped_swiglu_f(gate[i], up[i], limit));
  }
}

__global__ void __launch_bounds__(ELEMENTWISE_THREADS)
    glm5_clamped_swiglu_packed_kernel(const __half *__restrict__ gate_up, __half *__restrict__ out,
                                      size_t count, size_t inter, float limit) {
  const size_t stride = inter * 2;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
    const size_t row = i / inter;
    const size_t col = i - row * inter;
    const __half *base = gate_up + row * stride + col;
    out[i] = __float2half_rn(clamped_swiglu_f(base[0], base[inter], limit));
  }
}

// grid: tokens. out[t, :] = sum_k weights[t, k] * ys[t, k, :] in f32, plus shared[t, :] when given; two columns a step.
__global__ void __launch_bounds__(ROUTE_SUM_THREADS)
    glm5_route_sum_kernel(const __half2 *__restrict__ ys, const float *__restrict__ weights,
                          const __half2 *__restrict__ shared, __half2 *__restrict__ out, int topk, int cols2) {
  const int t = blockIdx.x;
  for (int c = threadIdx.x; c < cols2; c += ROUTE_SUM_THREADS) {
    float2 acc = make_float2(0.0f, 0.0f);
    for (int k = 0; k < topk; ++k) {
      const float w = weights[(size_t)t * topk + k];
      const float2 v = __half22float2(ys[((size_t)t * topk + k) * cols2 + c]);
      acc.x = fmaf(w, v.x, acc.x);
      acc.y = fmaf(w, v.y, acc.y);
    }
    if (shared != nullptr) {
      const float2 s = __half22float2(shared[(size_t)t * cols2 + c]);
      acc.x += s.x;
      acc.y += s.y;
    }
    out[(size_t)t * cols2 + c] = __floats2half2_rn(acc.x, acc.y);
  }
}

}  // namespace

// Index 0/1/2 of the expert arrays is gate/up/down.
struct Glm5Nvfp4DecodeArgs {
  const void *x;
  const uint8_t *weight[3];
  const uint8_t *scales[3];
  const float *global_scales[3];
  const uint32_t *ids;
  const float *topk_weights;
  // [tokens, hidden] f16 shared expert output, or null.
  const void *shared_out;
  // Scratch [tokens * topk, inter] f16.
  void *act;
  void *ys;
  void *tiles;
  int32_t *num_tiles;
  void *out;
  int32_t tokens;
  int32_t experts;
  int32_t topk;
  int32_t hidden;
  int32_t inter;
  float swiglu_limit;
  int32_t expert_base;
  int32_t expert_stride;
  int32_t fast_pack;
};

static bool use_grouped_decode(const Glm5Nvfp4DecodeArgs &a) {
  return a.tokens > 1 && a.tokens * a.topk <= MAX_DECODE_ROUTES && a.experts > 0 && a.experts <= MAX_ROUTE_EXPERTS &&
         a.tiles != nullptr && a.num_tiles != nullptr && a.ys != nullptr;
}

template <int SPLIT, int SLICES, bool FAST_PACK>
static cudaError_t launch_gate_up_kernel(dim3 grid, const Glm5Nvfp4DecodeArgs &a, const SharedDown *sd,
                                         cudaStream_t stream) {
  constexpr int WARPS = SPLIT / SLICES;
  const Nvfp4Experts gate = {a.weight[0], a.scales[0], a.global_scales[0]};
  const Nvfp4Experts up = {a.weight[1], a.scales[1], a.global_scales[1]};
  const __half *x = static_cast<const __half *>(a.x);
  __half *act = static_cast<__half *>(a.act);
  if (sd == nullptr) {
    glm5_nvfp4_gate_up_kernel<SPLIT, SLICES, false, FAST_PACK><<<grid, WARPS * WARP, 0, stream>>>(
        x, gate, up, a.ids, act, a.topk, a.inter, a.hidden, a.swiglu_limit, a.expert_base, a.expert_stride, a.experts,
        SharedDown{});
  } else {
    SharedDown sd_local = *sd;
    const int sd_warps = sd_local.tc != 0 ? (sd_local.rows + TC_FRONT_ROWS - 1) / TC_FRONT_ROWS : sd_local.rows;
    const int sd_rows = ((sd_warps + WARPS - 1) / WARPS + grid.x - 1) / grid.x;
    sd_local.grid_rows = sd_rows;
    grid.y += sd_rows;
    glm5_nvfp4_gate_up_kernel<SPLIT, SLICES, true, FAST_PACK><<<grid, WARPS * WARP, 0, stream>>>(
        x, gate, up, a.ids, act, a.topk, a.inter, a.hidden, a.swiglu_limit, a.expert_base, a.expert_stride, a.experts,
        sd_local);
  }
  return cudaGetLastError();
}

template <int SPLIT, bool FAST_PACK>
static cudaError_t launch_grouped_gate_up_kernel(dim3 grid, const Glm5Nvfp4DecodeArgs &a, const SharedDown *sd,
                                                 cudaStream_t stream) {
  const Nvfp4Experts gate = {a.weight[0], a.scales[0], a.global_scales[0]};
  const Nvfp4Experts up = {a.weight[1], a.scales[1], a.global_scales[1]};
  const __half *x = static_cast<const __half *>(a.x);
  const MoeDecodeTile *tiles = static_cast<const MoeDecodeTile *>(a.tiles);
  __half *act = static_cast<__half *>(a.act);
  const int routed_y = max_decode_tiles(a.tokens * a.topk, a.experts);
  grid.y = routed_y;
  if (sd == nullptr) {
    glm5_nvfp4_grouped_gate_up_kernel<SPLIT, false, FAST_PACK><<<grid, SPLIT * WARP, 0, stream>>>(
        x, gate, up, tiles, a.num_tiles, act, a.topk, a.inter, a.hidden, a.swiglu_limit, SharedDown{});
  } else {
    SharedDown sd_local = *sd;
    const int sd_warps = sd_local.tc != 0 ? (sd_local.rows + TC_FRONT_ROWS - 1) / TC_FRONT_ROWS : sd_local.rows;
    const int sd_rows = ((sd_warps + SPLIT - 1) / SPLIT + grid.x - 1) / grid.x;
    sd_local.grid_rows = sd_rows;
    grid.y = routed_y + sd_rows;
    glm5_nvfp4_grouped_gate_up_kernel<SPLIT, true, FAST_PACK><<<grid, SPLIT * WARP, 0, stream>>>(
        x, gate, up, tiles, a.num_tiles, act, a.topk, a.inter, a.hidden, a.swiglu_limit, sd_local);
  }
  return cudaGetLastError();
}

// The routed gate/up, plus the shared down projection as leading grid rows when `sd` is given.
template <bool FAST_PACK>
static cudaError_t launch_gate_up_impl(const Glm5Nvfp4DecodeArgs &a, const SharedDown *sd, cudaStream_t stream) {
  const dim3 grid(a.inter / TILE_ROWS, a.tokens * a.topk);
  if (use_grouped_decode(a)) {
    const int gsplit = grouped_m1_split(a.hidden / NVFP4_GROUP, a.tokens * a.topk);
    switch (gsplit) {
#define GLM5_GROUPED_GATE_UP_CASE(S) \
  case S:                            \
    return launch_grouped_gate_up_kernel<S, FAST_PACK>(grid, a, sd, stream);
      GLM5_M1_SPLITS(GLM5_GROUPED_GATE_UP_CASE)
#undef GLM5_GROUPED_GATE_UP_CASE
      default:
        return cudaErrorInvalidValue;
    }
  }
  const int split = m1_split(a.hidden / NVFP4_GROUP);
  if (split == M1_MAX_SPLIT && gate_up_pairs(grid.x * grid.y, V100_SMS)) {
    return launch_gate_up_kernel<M1_MAX_SPLIT, GATE_UP_PAIR_SLICES, FAST_PACK>(grid, a, sd, stream);
  }
  switch (split) {
#define GLM5_GATE_UP_CASE(S) \
  case S:                    \
    return launch_gate_up_kernel<S, 1, FAST_PACK>(grid, a, sd, stream);
    GLM5_M1_SPLITS(GLM5_GATE_UP_CASE)
#undef GLM5_GATE_UP_CASE
    default:
      return cudaErrorInvalidValue;
  }
}

static cudaError_t launch_gate_up(const Glm5Nvfp4DecodeArgs &a, const SharedDown *sd, cudaStream_t stream) {
  return a.fast_pack != 0 ? launch_gate_up_impl<true>(a, sd, stream) : launch_gate_up_impl<false>(a, sd, stream);
}

extern "C" bool mistralrs_v100_glm5_nvfp4_decode_supported(int32_t topk, int32_t hidden, int32_t inter) {
  return topk == GLM5_TOPK && hidden > 0 && inter > 0 && hidden % TILE_ROWS == 0 && inter % TILE_ROWS == 0;
}

template <bool FAST_PACK>
static cudaError_t launch_down_reduce_impl(const Glm5Nvfp4DecodeArgs &d, cudaStream_t stream) {
  const Nvfp4Experts down = {d.weight[2], d.scales[2], d.global_scales[2]};
  if (use_grouped_decode(d)) {
    const int col_tiles = d.hidden / TILE_ROWS;
    const int routed_y = max_decode_tiles(d.tokens * d.topk, d.experts);
    const dim3 down_grid((col_tiles + DOWN_GROUPED_TILE_PAIRS - 1) / DOWN_GROUPED_TILE_PAIRS, routed_y);
    glm5_nvfp4_grouped_down_kernel<FAST_PACK><<<down_grid, DOWN_GROUPED_WARPS * WARP, 0, stream>>>(
        static_cast<const __half *>(d.act), down, static_cast<const MoeDecodeTile *>(d.tiles), d.num_tiles,
        static_cast<__half *>(d.ys), d.hidden, d.inter);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      return err;
    }
    const int cols2 = d.hidden / 2;
    const dim3 sum_grid((cols2 + ROUTE_SUM_THREADS - 1) / ROUTE_SUM_THREADS, d.tokens);
    glm5_decode_route_sum_kernel<<<sum_grid, ROUTE_SUM_THREADS, 0, stream>>>(
        static_cast<const __half2 *>(d.ys), d.ids, d.topk_weights, static_cast<const __half2 *>(d.shared_out),
        static_cast<__half2 *>(d.out), d.topk, cols2, d.expert_base, d.expert_stride, d.experts);
    return cudaGetLastError();
  }
  glm5_nvfp4_down_reduce_kernel<GLM5_TOPK, FAST_PACK>
      <<<dim3(d.hidden / TILE_ROWS, d.tokens), GLM5_TOPK * WARP, 0, stream>>>(
          static_cast<const __half *>(d.act), down, d.ids, d.topk_weights, static_cast<const __half *>(d.shared_out),
          static_cast<__half *>(d.out), d.hidden, d.inter, d.expert_base, d.expert_stride, d.experts);
  return cudaGetLastError();
}

static cudaError_t launch_down_reduce(const Glm5Nvfp4DecodeArgs &d, cudaStream_t stream) {
  return d.fast_pack != 0 ? launch_down_reduce_impl<true>(d, stream) : launch_down_reduce_impl<false>(d, stream);
}

// Routed experts for a few decode tokens: optional expert route binning, gate/up with clamped SwiGLU into act, then down.
extern "C" int32_t mistralrs_v100_glm5_nvfp4_moe_decode(const Glm5Nvfp4DecodeArgs *args, int64_t stream_raw) {
  const Glm5Nvfp4DecodeArgs &a = *args;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  if (!mistralrs_v100_glm5_nvfp4_decode_supported(a.topk, a.hidden, a.inter)) {
    return cudaErrorInvalidValue;
  }
  if (use_grouped_decode(a)) {
    glm5_bin_routes_kernel<<<1, FRONT_WARPS * WARP, 0, stream>>>(a.ids, a.tokens * a.topk, a.experts, a.expert_base,
                                                                 a.expert_stride, static_cast<MoeDecodeTile *>(a.tiles),
                                                                 a.num_tiles);
  }
  const cudaError_t err = launch_gate_up(a, nullptr, stream);
  if (err != cudaSuccess) {
    return err;
  }
  return launch_down_reduce(a, stream);
}

// One decode MoE block in three launches (four with grouped down + route_sum at M > 1): router logits with shared
// SwiGLU and top-k + route binning in the last router block; routed gate/up + shared down; routed down + route sum.
struct Glm5Nvfp4BlockArgs {
  const void *x;
  // [experts, hidden] bf16 router weights (raw bits) and the [experts] f32 score correction bias.
  const uint16_t *router_w;
  const float *router_bias;
  // [shared_inter, hidden] f16 gate and up, [hidden, shared_inter] f16 down.
  const void *shared_gate;
  const void *shared_up;
  const void *shared_down;
  const signed char *shared_gate_q;
  const __half *shared_gate_s;
  const signed char *shared_up_q;
  const __half *shared_up_s;
  const signed char *shared_down_q;
  const __half *shared_down_s;
  const uint8_t *weight[3];
  const uint8_t *scales[3];
  const float *global_scales[3];
  // Scratch: [tokens, experts] f32, [tokens, shared_inter] f16, [tokens, hidden] f16, [tokens * topk, inter] f16.
  float *logits;
  void *shared_act;
  void *shared_out;
  void *act;
  void *ys;
  void *tiles;
  int32_t *num_tiles;
  uint32_t *ids;
  float *topk_weights;
  // One zeroed u32 a block, reset by the kernel itself; only the fused entry reads it.
  uint32_t *route_counter;
  void *out;
  int32_t tokens;
  int32_t experts;
  int32_t topk;
  int32_t hidden;
  int32_t inter;
  int32_t shared_inter;
  float route_scale;
  float swiglu_limit;
  int32_t expert_base;
  int32_t local_experts;
  int32_t expert_stride;
  int32_t fast_pack;
};

extern "C" bool mistralrs_v100_glm5_nvfp4_block_supported(int32_t experts, int32_t topk, int32_t hidden,
                                                          int32_t inter, int32_t shared_inter) {
  return mistralrs_v100_glm5_nvfp4_decode_supported(topk, hidden, inter) && experts >= GLM5_TOPK &&
         experts <= ROUTE_SLOTS * WARP && hidden % HALVES_PER_VEC == 0 && shared_inter % HALVES_PER_VEC == 0;
}

static Glm5Nvfp4DecodeArgs routed_args(const Glm5Nvfp4BlockArgs &a) {
  Glm5Nvfp4DecodeArgs d = {};
  d.x = a.x;
  for (int i = 0; i < 3; ++i) {
    d.weight[i] = a.weight[i];
    d.scales[i] = a.scales[i];
    d.global_scales[i] = a.global_scales[i];
  }
  d.ids = a.ids;
  d.topk_weights = a.topk_weights;
  d.shared_out = a.shared_out;
  d.act = a.act;
  d.ys = a.ys;
  d.tiles = a.tiles;
  d.num_tiles = a.num_tiles;
  d.out = a.out;
  d.tokens = a.tokens;
  d.experts = a.local_experts > 0 ? a.local_experts : a.experts;
  d.topk = a.topk;
  d.hidden = a.hidden;
  d.inter = a.inter;
  d.swiglu_limit = a.swiglu_limit;
  d.expert_base = a.expert_base;
  d.expert_stride = a.expert_stride;
  d.fast_pack = a.fast_pack;
  return d;
}

template <bool FOLD>
static void launch_decode_front(const Glm5Nvfp4BlockArgs &a, const RouteFold &fold, bool tc_front,
                                cudaStream_t stream) {
  if (tc_front) {
    const int blocks = (a.experts + TC_FRONT_ROWS - 1) / TC_FRONT_ROWS +
                       (a.shared_inter + TC_FRONT_ROWS - 1) / TC_FRONT_ROWS;
    const int t_tiles = (a.tokens + TC_FRONT_WARP_TOKENS - 1) / TC_FRONT_WARP_TOKENS;
    const bool w8_shared = a.shared_gate_q != nullptr && a.shared_gate_s != nullptr && a.shared_up_q != nullptr &&
                           a.shared_up_s != nullptr && a.hidden % W8_GROUP == 0;
    if (w8_shared) {
      glm5_decode_front_tc8_tiled_kernel<FOLD, true><<<dim3(blocks, t_tiles), FRONT_WARPS * WARP, 0, stream>>>(
          static_cast<const __half *>(a.x), a.router_w, static_cast<const __half *>(a.shared_gate),
          static_cast<const __half *>(a.shared_up), a.shared_gate_q, a.shared_gate_s, a.shared_up_q, a.shared_up_s,
          a.logits, static_cast<__half *>(a.shared_act), a.tokens, a.experts, a.shared_inter, a.hidden, a.swiglu_limit,
          fold);
    } else {
      glm5_decode_front_tc8_tiled_kernel<FOLD, false><<<dim3(blocks, t_tiles), FRONT_WARPS * WARP, 0, stream>>>(
          static_cast<const __half *>(a.x), a.router_w, static_cast<const __half *>(a.shared_gate),
          static_cast<const __half *>(a.shared_up), nullptr, nullptr, nullptr, nullptr, a.logits,
          static_cast<__half *>(a.shared_act), a.tokens, a.experts, a.shared_inter, a.hidden, a.swiglu_limit, fold);
    }
    return;
  }
  const int items = a.experts + a.shared_inter;
  const int blocks = (items + FRONT_ITEMS - 1) / FRONT_ITEMS;
  if (a.tokens == 1) {
    glm5_decode_front_t1_kernel<FOLD><<<blocks, FRONT_WARPS * WARP, 0, stream>>>(
        static_cast<const __half *>(a.x), a.router_w, static_cast<const __half *>(a.shared_gate),
        static_cast<const __half *>(a.shared_up), a.logits, static_cast<__half *>(a.shared_act), a.experts,
        a.shared_inter, a.hidden, a.swiglu_limit, fold);
    return;
  }
  glm5_decode_front_kernel<FOLD><<<blocks, FRONT_WARPS * WARP, 0, stream>>>(
      static_cast<const __half *>(a.x), a.router_w, static_cast<const __half *>(a.shared_gate),
      static_cast<const __half *>(a.shared_up), a.logits, static_cast<__half *>(a.shared_act), a.tokens, a.experts,
      a.shared_inter, a.hidden, a.swiglu_limit, fold);
}

extern "C" int32_t mistralrs_v100_glm5_nvfp4_moe_block(const Glm5Nvfp4BlockArgs *args, int64_t stream_raw) {
  const Glm5Nvfp4BlockArgs &a = *args;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  if (!mistralrs_v100_glm5_nvfp4_block_supported(a.experts, a.topk, a.hidden, a.inter, a.shared_inter) ||
      a.tokens < 1 || a.tokens * a.topk > MAX_DECODE_ROUTES) {
    return cudaErrorInvalidValue;
  }
  const bool tc_front = a.tokens >= FRONT_TOKENS && a.hidden % TC_FRONT_SEG == 0 && a.tiles != nullptr;
  const bool tc_sd = a.tokens >= FRONT_TOKENS && a.shared_inter % TC_SD_K == 0 && a.tiles != nullptr;
  const int local_experts = a.local_experts > 0 ? a.local_experts : a.experts;
  const RouteFold fold = {a.router_bias,
                          a.ids,
                          a.topk_weights,
                          a.route_counter,
                          static_cast<MoeDecodeTile *>(a.tiles),
                          a.num_tiles,
                          a.route_scale,
                          a.expert_base,
                          a.expert_stride,
                          local_experts};
  launch_decode_front<true>(a, fold, tc_front, stream);
  const Glm5Nvfp4DecodeArgs d = routed_args(a);
  const bool sd_w8 = a.shared_down_q != nullptr && a.shared_down_s != nullptr && a.shared_inter % W8_GROUP == 0;
  const SharedDown shared_down = {static_cast<const __half *>(a.shared_down),
                                  sd_w8 ? a.shared_down_q : nullptr,
                                  sd_w8 ? a.shared_down_s : nullptr,
                                  static_cast<const __half *>(a.shared_act),
                                  static_cast<__half *>(a.shared_out),
                                  0,
                                  a.tokens,
                                  a.hidden,
                                  a.shared_inter,
                                  tc_sd ? 1 : 0};
  const cudaError_t err = launch_gate_up(d, &shared_down, stream);
  if (err != cudaSuccess) {
    return err;
  }
  return launch_down_reduce(d, stream);
}

extern "C" int32_t mistralrs_v100_glm5_nvfp4_moe_block_chain(const Glm5Nvfp4BlockArgs *args, int64_t stream_raw) {
  const Glm5Nvfp4BlockArgs &a = *args;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  if (!mistralrs_v100_glm5_nvfp4_block_supported(a.experts, a.topk, a.hidden, a.inter, a.shared_inter) ||
      a.tokens < 1 || a.tokens * a.topk > MAX_DECODE_ROUTES) {
    return cudaErrorInvalidValue;
  }
  const bool tc_front = a.tokens >= FRONT_TOKENS && a.hidden % TC_FRONT_SEG == 0 && a.tiles != nullptr;
  const bool tc_sd = a.tokens >= FRONT_TOKENS && a.shared_inter % TC_SD_K == 0 && a.tiles != nullptr;
  launch_decode_front<false>(a, RouteFold{}, tc_front, stream);
  glm5_route_topk_kernel<<<(a.tokens + ROUTE_WARPS - 1) / ROUTE_WARPS, ROUTE_WARPS * WARP, 0, stream>>>(
      a.logits, a.router_bias, a.ids, a.topk_weights, a.tokens, a.experts, a.route_scale);
  const Glm5Nvfp4DecodeArgs d = routed_args(a);
  if (use_grouped_decode(d)) {
    glm5_bin_routes_kernel<<<1, FRONT_WARPS * WARP, 0, stream>>>(a.ids, a.tokens * a.topk, d.experts, d.expert_base,
                                                                 d.expert_stride, static_cast<MoeDecodeTile *>(a.tiles),
                                                                 a.num_tiles);
  }
  const cudaError_t err = launch_gate_up(d, nullptr, stream);
  if (err != cudaSuccess) {
    return err;
  }
  if (tc_sd) {
    const bool sd_w8 = a.shared_down_q != nullptr && a.shared_down_s != nullptr && a.shared_inter % W8_GROUP == 0;
    const int sd_warps = (a.hidden + TC_FRONT_ROWS - 1) / TC_FRONT_ROWS;
    glm5_shared_down_tc_kernel<<<(sd_warps + FRONT_WARPS - 1) / FRONT_WARPS, FRONT_WARPS * WARP, 0, stream>>>(
        static_cast<const __half *>(a.shared_down), sd_w8 ? a.shared_down_q : nullptr,
        sd_w8 ? a.shared_down_s : nullptr, static_cast<const __half *>(a.shared_act),
        static_cast<__half *>(a.shared_out), a.tokens, a.hidden, a.shared_inter);
  } else {
    glm5_dense_rows_kernel<<<(a.hidden + FRONT_WARPS - 1) / FRONT_WARPS, FRONT_WARPS * WARP, 0, stream>>>(
        static_cast<const __half *>(a.shared_down), static_cast<const __half *>(a.shared_act),
        static_cast<__half *>(a.shared_out), a.tokens, a.hidden, a.shared_inter);
  }
  return launch_down_reduce(d, stream);
}

// gate, up, out: `count` contiguous f16.
extern "C" int32_t mistralrs_v100_glm5_clamped_swiglu(const void *gate, const void *up, void *out, int64_t count,
                                                      float limit, int64_t stream_raw) {
  if (count == 0) {
    return cudaSuccess;
  }
  const int64_t needed = (count + ELEMENTWISE_THREADS - 1) / ELEMENTWISE_THREADS;
  const int blocks = (int)(needed < ELEMENTWISE_MAX_BLOCKS ? needed : ELEMENTWISE_MAX_BLOCKS);
  glm5_clamped_swiglu_kernel<<<blocks, ELEMENTWISE_THREADS, 0, reinterpret_cast<cudaStream_t>(stream_raw)>>>(
      static_cast<const __half *>(gate), static_cast<const __half *>(up), static_cast<__half *>(out), (size_t)count,
      limit);
  return cudaGetLastError();
}

// gate_up: [rows, 2 * inter] contiguous f16; out: [rows, inter] contiguous f16.
extern "C" int32_t mistralrs_v100_glm5_clamped_swiglu_packed(const void *gate_up, void *out, int64_t rows,
                                                             int32_t inter, float limit, int64_t stream_raw) {
  if (inter <= 0) {
    return cudaErrorInvalidValue;
  }
  const int64_t count = rows * (int64_t)inter;
  if (count == 0) {
    return cudaSuccess;
  }
  const int64_t needed = (count + ELEMENTWISE_THREADS - 1) / ELEMENTWISE_THREADS;
  const int blocks = (int)(needed < ELEMENTWISE_MAX_BLOCKS ? needed : ELEMENTWISE_MAX_BLOCKS);
  glm5_clamped_swiglu_packed_kernel<<<blocks, ELEMENTWISE_THREADS, 0, reinterpret_cast<cudaStream_t>(stream_raw)>>>(
      static_cast<const __half *>(gate_up), static_cast<__half *>(out), (size_t)count, (size_t)inter, limit);
  return cudaGetLastError();
}

// ys: [tokens, topk, cols] f16 with even cols; weights: [tokens, topk] f16 or f32 -> f32; shared: [tokens, cols] f16 or null.
extern "C" int32_t mistralrs_v100_glm5_route_sum(const void *ys, const float *weights, const void *shared, void *out,
                                                 int32_t tokens, int32_t topk, int32_t cols, int64_t stream_raw) {
  if (cols % 2 != 0) {
    return cudaErrorInvalidValue;
  }
  if (tokens == 0) {
    return cudaSuccess;
  }
  glm5_route_sum_kernel<<<tokens, ROUTE_SUM_THREADS, 0, reinterpret_cast<cudaStream_t>(stream_raw)>>>(
      static_cast<const __half2 *>(ys), weights, static_cast<const __half2 *>(shared), static_cast<__half2 *>(out),
      topk, cols / 2);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_glm5_nvfp4_fast_pack_inplace(uint32_t *words, size_t count, int64_t stream_raw) {
  if (count == 0) {
    return cudaSuccess;
  }
  const size_t needed = (count + FAST_PACK_THREADS - 1) / FAST_PACK_THREADS;
  const unsigned int blocks =
      static_cast<unsigned int>(needed < FAST_PACK_MAX_BLOCKS ? needed : FAST_PACK_MAX_BLOCKS);
  glm5_nvfp4_fast_pack_inplace_kernel<<<blocks, FAST_PACK_THREADS, 0, reinterpret_cast<cudaStream_t>(stream_raw)>>>(
      words, count);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_glm5_nvfp4_fast_unpack_inplace(uint32_t *words, size_t count, int64_t stream_raw) {
  if (count == 0) {
    return cudaSuccess;
  }
  const size_t needed = (count + FAST_PACK_THREADS - 1) / FAST_PACK_THREADS;
  const unsigned int blocks =
      static_cast<unsigned int>(needed < FAST_PACK_MAX_BLOCKS ? needed : FAST_PACK_MAX_BLOCKS);
  glm5_nvfp4_fast_unpack_inplace_kernel<<<blocks, FAST_PACK_THREADS, 0, reinterpret_cast<cudaStream_t>(stream_raw)>>>(
      words, count);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_glm5_nvfp4_fast_decode_parity(const uint32_t *words, const uint8_t *scales,
                                                                uint32_t *ref_out, uint32_t *fast_out, size_t count,
                                                                int64_t stream_raw) {
  if (count == 0) {
    return cudaSuccess;
  }
  const size_t needed = (count + FAST_PACK_THREADS - 1) / FAST_PACK_THREADS;
  const unsigned int blocks =
      static_cast<unsigned int>(needed < FAST_PACK_MAX_BLOCKS ? needed : FAST_PACK_MAX_BLOCKS);
  glm5_nvfp4_fast_decode_parity_kernel<<<blocks, FAST_PACK_THREADS, 0, reinterpret_cast<cudaStream_t>(stream_raw)>>>(
      words, scales, ref_out, fast_out, count);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_glm5_fused_route_swiglu_f16(const void *fused, const float *bias, uint32_t *ids,
                                                              float *weights, void *shared_act, int32_t tokens,
                                                              int32_t experts, int32_t shared_inter, float route_scale,
                                                              float swiglu_limit, int64_t stream_raw) {
  if (experts < GLM5_TOPK || experts > MAX_ROUTE_EXPERTS || shared_inter <= 0) {
    return cudaErrorInvalidValue;
  }
  if (tokens == 0) {
    return cudaSuccess;
  }
  const int blocks = (tokens + ROUTE_WARPS - 1) / ROUTE_WARPS;
  glm5_fused_route_swiglu_f16_kernel<<<blocks, ROUTE_WARPS * WARP, 0, reinterpret_cast<cudaStream_t>(stream_raw)>>>(
      static_cast<const __half *>(fused), bias, ids, weights, static_cast<__half *>(shared_act), tokens, experts,
      shared_inter, route_scale, swiglu_limit);
  return cudaGetLastError();
}
