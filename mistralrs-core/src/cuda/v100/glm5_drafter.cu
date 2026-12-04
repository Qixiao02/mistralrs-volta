// GLM-5.3-Flash DFlash2 drafter kernels on SM70: dynamic two-tap conv, fused conv-add + rmsnorm, windowed block
// attention over a draft KV ring, top-16 of target logits, bilinear selector walk, SM70 mma.m8n8k4 projections, and
// strided QKV/input packers. Lengths and positions are read from device scalars so every launch is graph capturable.
#include <algorithm>
#include <cmath>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

namespace {

constexpr int WARP = 32;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr int HIDDEN = 4096;
constexpr int HIDDEN_2560 = 2560;
constexpr int HIDDEN_2048 = 2048;
constexpr int HEAD_DIM = 128;
constexpr int HALF_DIM = HEAD_DIM / 2;
constexpr int GQA_2 = 2;
constexpr int GQA = 4;
constexpr int GQA_8 = 8;
constexpr int BLOCK = 8;
constexpr int WINDOW = 2048;
constexpr int TAP_COUNT = 5;
constexpr int VEC_HALVES = 8;

constexpr float ROPE_INV_TWO_PI = 0x1.45f306p-3f;
constexpr float ROPE_TWO_PI_HI = 0x1.921fb6p+2f;
constexpr float ROPE_TWO_PI_LO = -0x1.777a5cp-23f;

constexpr int CONV_GROUP = 16;
constexpr int CONV_GROUPS = HIDDEN / CONV_GROUP;
constexpr int CONV_TAPS = 2;
constexpr int COEFF_SIDE = CONV_TAPS * CONV_GROUPS;
constexpr int COEFF_WIDTH = 2 * COEFF_SIDE;
constexpr int CONV_THREADS = 256;
constexpr int CONV_QUADS = HIDDEN / 4;
constexpr int PACK_THREADS = 256;

constexpr int NORM_THREADS = 256;
constexpr int NORM_WARPS = NORM_THREADS / WARP;
constexpr int NORM_THREADS_2560 = 128;
constexpr int NORM_VEC_QUADS = HIDDEN / (NORM_THREADS * 4);

constexpr int QK_THREADS = 128;
constexpr int QK_WARPS = QK_THREADS / WARP;

constexpr int W8_GROUP = 64;
constexpr int W8_QMAX = 127;
constexpr int W4_GROUP = 64;
constexpr int W4_QMIN = -8;
constexpr int W4_QMAX = 7;
constexpr int W4_BIAS = 8;
constexpr int W4_PACKED_PER_GROUP = W4_GROUP / 8;
constexpr uint32_t W4_MASK_LO = 0x000f000fu;
constexpr uint32_t W4_MASK_HI = 0x00f000f0u;
constexpr uint32_t W4_EXP_1024 = 0x64006400u;
constexpr uint32_t W4_BIAS_1032 = 0x64086408u;
constexpr uint32_t W4_INV16_F16 = 0x2c002c00u;
constexpr uint32_t W4_NEG72_F16 = 0xd480d480u;
// Smallest normal f16 so no stored scale underflows to zero or subnormal.
constexpr float W8_MIN_SCALE = 0x1p-14f;
constexpr int QUANT_WARPS = 8;
constexpr int QUANT_THREADS = QUANT_WARPS * WARP;
constexpr int QUANT_PER_LANE = W8_GROUP / WARP;

constexpr int LIN_WARPS = 8;
constexpr int LIN_THREADS = LIN_WARPS * WARP;
constexpr int LIN_M_TILE = 8;
constexpr int LIN_MAX_M = 64;
constexpr int MAX_MULTI_SLOTS = 8;
constexpr int LIN_CTA_N = 16;
constexpr int LIN_W8_N_ALIGN = 32;
constexpr int LIN_K = 16;
constexpr int LIN_STAGE_LD = LIN_K + VEC_HALVES;
constexpr int LIN_UNROLL = 2;
constexpr int LIN_SPLITK_THREADS = 256;

constexpr int GLU_THREADS = 256;
constexpr int GLU_WARPS = GLU_THREADS / WARP;
constexpr int GLU_MAX_INTER = 12288;
constexpr int GLU_MAX_QUADS = GLU_MAX_INTER / (GLU_THREADS * 4);
constexpr float GLU_LIMIT = 32752.0f;

constexpr int TOPK = 16;
constexpr int TK_WARPS = 8;
constexpr int TK_THREADS = TK_WARPS * WARP;
constexpr int TK_PER_LANE = 8;
constexpr int TK_WARP_SPAN = 512;
constexpr int TK_CHUNK = TK_WARPS * TK_WARP_SPAN;
static_assert(TK_WARP_SPAN % (WARP * TK_PER_LANE) == 0, "a warp span is whole lane passes");

constexpr int SEL_STEPS = BLOCK - 1;
constexpr int SEL_RANK = 256;
constexpr int SEL_THREADS = TOPK * TOPK;
constexpr int SEL_LD = SEL_RANK + 1;
constexpr int SEL_ROW_VECS = SEL_RANK / VEC_HALVES;

constexpr int AT_KEYS = 32;
constexpr int AT_GQA_SUB = 2;
constexpr int AT_Q_TILE = BLOCK;
constexpr int AT_ROWS = AT_GQA_SUB * AT_Q_TILE;
constexpr int AT_WARPS = 4;
constexpr int AT_THREADS = AT_WARPS * WARP;
constexpr int AT_Q_LD = HEAD_DIM + 8;
constexpr int AT_K_LD = HEAD_DIM + 8;
constexpr int AT_V_LD = HEAD_DIM;
constexpr int AT_P_LD = AT_KEYS + 8;
constexpr int AT_S_LD = AT_KEYS + 8;
constexpr int AT_Q_BYTES = AT_ROWS * AT_Q_LD * 2;
constexpr int AT_K_BYTES = AT_KEYS * AT_K_LD * 2;
constexpr int AT_V_BYTES = AT_KEYS * AT_V_LD * 2;
constexpr int AT_P_BYTES = AT_ROWS * AT_P_LD * 2;
constexpr int AT_SMEM = AT_Q_BYTES + AT_K_BYTES + AT_V_BYTES + AT_P_BYTES;
constexpr int AT_ROW_VECS = HEAD_DIM / VEC_HALVES;
constexpr int AT_ROWS_PER_WARP = AT_ROWS / AT_WARPS;
constexpr int AT_MERGE_THREADS = HALF_DIM;
static_assert(GQA_2 % AT_GQA_SUB == 0 && GQA % AT_GQA_SUB == 0 && GQA_8 % AT_GQA_SUB == 0,
              "supported GQA ratios must divide AT_GQA_SUB");
static_assert(AT_ROWS == 16, "one 16-row wmma tile of queries per subgroup CTA");
static_assert(AT_SMEM <= 24 * 1024, "22 KB static shared memory fits multiple CTAs per SM");
static_assert(2 * AT_ROWS * AT_S_LD * 4 <= AT_K_BYTES, "two S partial tiles overlay the K tile");
static_assert(AT_Q_BYTES % 32 == 0 && AT_K_BYTES % 32 == 0 && AT_V_BYTES % 32 == 0, "wmma tiles stay 32-byte aligned");

// Precomputed static_cast<float>(1.0 / pow(10000.0, (2.0 * i) / 128.0)) for i in 0..64.
__constant__ float C_INV_FREQ[HALF_DIM] = {
    0x1.000000p+0f,  0x1.bb5faep-1f,  0x1.7ff222p-1f,  0x1.4c7bc0p-1f,
    0x1.1feb34p-1f,  0x1.f2a79ep-2f,  0x1.afd136p-2f,  0x1.75f034p-2f,
    0x1.43d136p-2f,  0x1.186a08p-2f,  0x1.e5a848p-3f,  0x1.a48fdap-3f,
    0x1.6c310ep-3f,  0x1.3b6080p-3f,  0x1.111aeep-3f,  0x1.d8ffaap-4f,
    0x1.99999ap-4f,  0x1.62b2f0p-4f,  0x1.33281cp-4f,  0x1.09fc9ap-4f,
    0x1.ccab86p-5f,  0x1.8eec7ep-5f,  0x1.59742ap-5f,  0x1.2b2690p-5f,
    0x1.030dc4p-5f,  0x1.c0a9a4p-6f,  0x1.8486a0p-6f,  0x1.507316p-6f,
    0x1.235a72p-6f,  0x1.f89a66p-7f,  0x1.b4f7e2p-7f,  0x1.7a6622p-7f,
    0x1.47ae14p-7f,  0x1.1bc25ap-7f,  0x1.eb7360p-8f,  0x1.a99428p-8f,
    0x1.708938p-8f,  0x1.3f2398p-8f,  0x1.145ceep-8f,  0x1.dea41ap-9f,
    0x1.9e7c6ep-9f,  0x1.66ee1ep-9f,  0x1.36d21ap-9f,  0x1.0d28dep-9f,
    0x1.d22a50p-10f, 0x1.93aeb8p-10f, 0x1.5d931cp-10f, 0x1.2eb81cp-10f,
    0x1.0624dep-10f, 0x1.c603c4p-11f, 0x1.892918p-11f, 0x1.547686p-11f,
    0x1.26d42cp-11f, 0x1.fe9f5ap-12f, 0x1.ba2e4cp-12f, 0x1.7ee9aep-12f,
    0x1.4b96bep-12f, 0x1.1f24e4p-12f, 0x1.f15028p-13f, 0x1.aea7cap-13f,
    0x1.74eea6p-13f, 0x1.42f22ep-13f, 0x1.17a8e4p-13f, 0x1.e459c6p-14f,
};

// Precomputed static_cast<float>(1.0 / pow(10000000.0, (2.0 * i) / 128.0)) for i in 0..64.
__constant__ float C_INV_FREQ_1E7[HALF_DIM] = {
    0x1.000000p+0f,  0x1.8e02cap-1f,  0x1.356656p-1f,  0x1.e10878p-2f,
    0x1.75f034p-2f,  0x1.22afc2p-2f,  0x1.c3f06cp-3f,  0x1.5f525ap-3f,
    0x1.111aeep-3f,  0x1.a89ad8p-4f,  0x1.4a12aep-4f,  0x1.009652p-4f,
    0x1.8eec7ep-5f,  0x1.361c02p-5f,  0x1.e222ecp-6f,  0x1.76cbc6p-6f,
    0x1.235a72p-6f,  0x1.c4f9cap-7f,  0x1.6020a4p-7f,  0x1.11bb4ap-7f,
    0x1.a99428p-8f,  0x1.4ad47ep-8f,  0x1.012cfap-8f,  0x1.8fd6bcp-9f,
    0x1.36d21ap-9f,  0x1.e33e06p-10f, 0x1.77a7d8p-10f, 0x1.240586p-10f,
    0x1.c603c4p-11f, 0x1.60ef66p-11f, 0x1.125c04p-11f, 0x1.aa8e0cp-12f,
    0x1.4b96bep-12f, 0x1.01c3fcp-12f, 0x1.90c182p-13f, 0x1.37889ap-13f,
    0x1.e459c6p-14f, 0x1.78846cp-14f, 0x1.24b0fep-14f, 0x1.c70e5ap-15f,
    0x1.61bea2p-15f, 0x1.12fd1ep-15f, 0x1.ab8884p-16f, 0x1.4c5972p-16f,
    0x1.025b58p-16f, 0x1.91acd2p-17f, 0x1.383f88p-17f, 0x1.e5762cp-18f,
    0x1.796182p-18f, 0x1.255cdap-18f, 0x1.c8198cp-19f, 0x1.628e58p-19f,
    0x1.139e96p-19f, 0x1.ac838cp-20f, 0x1.4d1c98p-20f, 0x1.02f30ap-20f,
    0x1.9298acp-21f, 0x1.38f6e0p-21f, 0x1.e69338p-22f, 0x1.7a3f18p-22f,
    0x1.26091cp-22f, 0x1.c9255cp-23f, 0x1.635e88p-23f, 0x1.14406cp-23f,
};

enum DtypeCode : int32_t { DT_F16 = 0, DT_F32 = 1 };
enum ConvMode : int32_t { CONV_OUT_F16 = 0, CONV_OUT_F32 = 1, CONV_ADD = 2 };
enum RopeThetaMode : int32_t { ROPE_THETA_1E4 = 0, ROPE_THETA_1E7 = 1 };

__device__ __forceinline__ float4 load4(const void *base, size_t i, int32_t dt) {
  if (dt == DT_F32) {
    return *reinterpret_cast<const float4 *>(static_cast<const float *>(base) + i);
  }
  const uint2 raw = *reinterpret_cast<const uint2 *>(static_cast<const __half *>(base) + i);
  const float2 lo = __half22float2(*reinterpret_cast<const __half2 *>(&raw.x));
  const float2 hi = __half22float2(*reinterpret_cast<const __half2 *>(&raw.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ float load1(const void *base, size_t i, int32_t dt) {
  return dt == DT_F32 ? static_cast<const float *>(base)[i] : __half2float(static_cast<const __half *>(base)[i]);
}

__device__ __forceinline__ void store4_half(__half *dst, float4 v) {
  uint2 raw;
  *reinterpret_cast<__half2 *>(&raw.x) = __floats2half2_rn(v.x, v.y);
  *reinterpret_cast<__half2 *>(&raw.y) = __floats2half2_rn(v.z, v.w);
  *reinterpret_cast<uint2 *>(dst) = raw;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = WARP / 2; off > 0; off >>= 1) {
    v += __shfl_xor_sync(FULL_MASK, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int off = WARP / 2; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, off));
  }
  return v;
}

__device__ __forceinline__ float warp_min(float v) {
#pragma unroll
  for (int off = WARP / 2; off > 0; off >>= 1) {
    v = fminf(v, __shfl_xor_sync(FULL_MASK, v, off));
  }
  return v;
}

template <int WARPS> __device__ __forceinline__ float block_sum(float v, float *red) {
  v = warp_sum(v);
  if (threadIdx.x % WARP == 0) {
    red[threadIdx.x / WARP] = v;
  }
  __syncthreads();
  float t = 0.0f;
#pragma unroll
  for (int w = 0; w < WARPS; ++w) {
    t += red[w];
  }
  __syncthreads();
  return t;
}

template <int WARPS> __device__ __forceinline__ float block_max(float v, float *red) {
  v = warp_max(v);
  if (threadIdx.x % WARP == 0) {
    red[threadIdx.x / WARP] = v;
  }
  __syncthreads();
  float t = red[0];
#pragma unroll
  for (int w = 1; w < WARPS; ++w) {
    t = fmaxf(t, red[w]);
  }
  __syncthreads();
  return t;
}

struct ConvArgs {
  const void *x;
  const void *coeff;
  const float *base;
  void *out;
  int32_t rows;
  int32_t x_dt;
  int32_t coeff_dt;
  int32_t mode;
  int32_t side;
  float scale;
};

template <int H>
__global__ void __launch_bounds__(CONV_THREADS) dyn_conv_kernel(const ConvArgs a) {
  constexpr int QUADS = H / 4;
  constexpr int GROUPS = H / CONV_GROUP;
  constexpr int SIDE_W = CONV_TAPS * GROUPS;
  constexpr int COEFF_W = 2 * SIDE_W;
  const int idx = blockIdx.x * CONV_THREADS + threadIdx.x;
  if (idx >= a.rows * QUADS) {
    return;
  }
  const int row = idx / QUADS;
  const int ch = (idx % QUADS) * 4;
  const size_t at = (size_t)row * H + ch;
  const size_t cbase = (size_t)row * COEFF_W + a.side * SIDE_W + ch / CONV_GROUP;
  const float c0 = load1(a.coeff, cbase, a.coeff_dt);
  const float4 b0 = *reinterpret_cast<const float4 *>(a.base + (size_t)(a.side * CONV_TAPS) * H + ch);
  const float4 x = load4(a.x, at, a.x_dt);
  float4 o = make_float4((b0.x + c0) * x.x, (b0.y + c0) * x.y, (b0.z + c0) * x.z, (b0.w + c0) * x.w);
  if (row % BLOCK != 0) {
    const float c1 = load1(a.coeff, cbase + GROUPS, a.coeff_dt);
    const float4 b1 = *reinterpret_cast<const float4 *>(a.base + (size_t)(a.side * CONV_TAPS + 1) * H + ch);
    const float4 xp = load4(a.x, at - H, a.x_dt);
    o.x = fmaf(b1.x + c1, xp.x, o.x);
    o.y = fmaf(b1.y + c1, xp.y, o.y);
    o.z = fmaf(b1.z + c1, xp.z, o.z);
    o.w = fmaf(b1.w + c1, xp.w, o.w);
  }
  if (a.mode == CONV_OUT_F16) {
    store4_half(static_cast<__half *>(a.out) + at, o);
  } else if (a.mode == CONV_OUT_F32) {
    *reinterpret_cast<float4 *>(static_cast<float *>(a.out) + at) = o;
  } else {
    float4 *r = reinterpret_cast<float4 *>(static_cast<float *>(a.out) + at);
    float4 v = *r;
    v.x = fmaf(a.scale, o.x, v.x);
    v.y = fmaf(a.scale, o.y, v.y);
    v.z = fmaf(a.scale, o.z, v.z);
    v.w = fmaf(a.scale, o.w, v.w);
    *r = v;
  }
}

struct NormArgs {
  const void *x;
  const float *w;
  __half *out;
  int32_t n;
  int32_t x_dt;
  float eps;
};

__global__ void __launch_bounds__(NORM_THREADS) rms_norm_kernel(const NormArgs a) {
  __shared__ float red[NORM_WARPS];
  const size_t off = (size_t)blockIdx.x * a.n;
  const uintptr_t align_mask =
      (reinterpret_cast<uintptr_t>(a.x) | reinterpret_cast<uintptr_t>(a.w) | reinterpret_cast<uintptr_t>(a.out)) & 15u;
  if (a.n == HIDDEN && align_mask == 0u) {
    float4 rv[NORM_VEC_QUADS];
    float ss = 0.0f;
#pragma unroll
    for (int u = 0; u < NORM_VEC_QUADS; ++u) {
      const int ch = (threadIdx.x + u * NORM_THREADS) * 4;
      const float4 v = load4(a.x, off + ch, a.x_dt);
      rv[u] = v;
      ss = fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, fmaf(v.x, v.x, ss))));
    }
    const float inv = rsqrtf(block_sum<NORM_WARPS>(ss, red) / static_cast<float>(HIDDEN) + a.eps);
#pragma unroll
    for (int u = 0; u < NORM_VEC_QUADS; ++u) {
      const int ch = (threadIdx.x + u * NORM_THREADS) * 4;
      const float4 nw = *reinterpret_cast<const float4 *>(a.w + ch);
      const float4 y =
          make_float4(rv[u].x * inv * nw.x, rv[u].y * inv * nw.y, rv[u].z * inv * nw.z, rv[u].w * inv * nw.w);
      store4_half(a.out + off + ch, y);
    }
    return;
  }
  if (a.n == HIDDEN_2560 && align_mask == 0u) {
    constexpr int QUADS = HIDDEN_2560 / 4;
    float4 rv[3];
    float ss = 0.0f;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int q = threadIdx.x + u * NORM_THREADS;
      if (q < QUADS) {
        const float4 v = load4(a.x, off + q * 4, a.x_dt);
        rv[u] = v;
        ss = fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, fmaf(v.x, v.x, ss))));
      }
    }
    const float inv = rsqrtf(block_sum<NORM_WARPS>(ss, red) / static_cast<float>(HIDDEN_2560) + a.eps);
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int q = threadIdx.x + u * NORM_THREADS;
      if (q < QUADS) {
        const int ch = q * 4;
        const float4 nw = *reinterpret_cast<const float4 *>(a.w + ch);
        const float4 y =
            make_float4(rv[u].x * inv * nw.x, rv[u].y * inv * nw.y, rv[u].z * inv * nw.z, rv[u].w * inv * nw.w);
        store4_half(a.out + off + ch, y);
      }
    }
    return;
  }
  if (a.n == HIDDEN_2048 && align_mask == 0u) {
    constexpr int VEC_QUADS = HIDDEN_2048 / (NORM_THREADS * 4);
    float4 rv[VEC_QUADS];
    float ss = 0.0f;
#pragma unroll
    for (int u = 0; u < VEC_QUADS; ++u) {
      const int ch = (threadIdx.x + u * NORM_THREADS) * 4;
      const float4 v = load4(a.x, off + ch, a.x_dt);
      rv[u] = v;
      ss = fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, fmaf(v.x, v.x, ss))));
    }
    const float inv = rsqrtf(block_sum<NORM_WARPS>(ss, red) / static_cast<float>(HIDDEN_2048) + a.eps);
#pragma unroll
    for (int u = 0; u < VEC_QUADS; ++u) {
      const int ch = (threadIdx.x + u * NORM_THREADS) * 4;
      const float4 nw = *reinterpret_cast<const float4 *>(a.w + ch);
      const float4 y =
          make_float4(rv[u].x * inv * nw.x, rv[u].y * inv * nw.y, rv[u].z * inv * nw.z, rv[u].w * inv * nw.w);
      store4_half(a.out + off + ch, y);
    }
    return;
  }
  float ss = 0.0f;
  for (int i = threadIdx.x; i < a.n; i += NORM_THREADS) {
    const float v = load1(a.x, off + i, a.x_dt);
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(block_sum<NORM_WARPS>(ss, red) / a.n + a.eps);
  for (int i = threadIdx.x; i < a.n; i += NORM_THREADS) {
    a.out[off + i] = __float2half_rn(load1(a.x, off + i, a.x_dt) * inv * a.w[i]);
  }
}

struct ConvAddNormArgs {
  const void *x;
  const void *coeff;
  const float *base;
  const float *norm_w;
  float *residual;
  __half *norm_out;
  int32_t rows;
  int32_t x_dt;
  int32_t coeff_dt;
  float scale;
  float eps;
  int32_t pad;
};

template <int H, int THREADS>
__global__ void __launch_bounds__(THREADS) dyn_conv_add_rms_norm_kernel(const ConvAddNormArgs a) {
  constexpr int WARPS = THREADS / WARP;
  constexpr int VEC_QUADS = H / (THREADS * 4);
  constexpr int GROUPS = H / CONV_GROUP;
  constexpr int SIDE_W = CONV_TAPS * GROUPS;
  constexpr int COEFF_W = 2 * SIDE_W;
  static_assert(H % (THREADS * 4) == 0, "hidden size must divide THREADS * 4");
  __shared__ float red[WARPS];
  const int row = blockIdx.x;
  float4 rv[VEC_QUADS];
  float ss = 0.0f;
#pragma unroll
  for (int u = 0; u < VEC_QUADS; ++u) {
    const int ch = (threadIdx.x + u * THREADS) * 4;
    const size_t at = (size_t)row * H + ch;
    const size_t cbase = (size_t)row * COEFF_W + SIDE_W + ch / CONV_GROUP;
    const float c0 = load1(a.coeff, cbase, a.coeff_dt);
    const float4 b0 = *reinterpret_cast<const float4 *>(a.base + (size_t)CONV_TAPS * H + ch);
    const float4 x = load4(a.x, at, a.x_dt);
    float4 o = make_float4((b0.x + c0) * x.x, (b0.y + c0) * x.y, (b0.z + c0) * x.z, (b0.w + c0) * x.w);
    if (row % BLOCK != 0) {
      const float c1 = load1(a.coeff, cbase + GROUPS, a.coeff_dt);
      const float4 b1 = *reinterpret_cast<const float4 *>(a.base + (size_t)(CONV_TAPS + 1) * H + ch);
      const float4 xp = load4(a.x, at - H, a.x_dt);
      o.x = fmaf(b1.x + c1, xp.x, o.x);
      o.y = fmaf(b1.y + c1, xp.y, o.y);
      o.z = fmaf(b1.z + c1, xp.z, o.z);
      o.w = fmaf(b1.w + c1, xp.w, o.w);
    }
    float4 *rp = reinterpret_cast<float4 *>(a.residual + at);
    float4 v = *rp;
    v.x = fmaf(a.scale, o.x, v.x);
    v.y = fmaf(a.scale, o.y, v.y);
    v.z = fmaf(a.scale, o.z, v.z);
    v.w = fmaf(a.scale, o.w, v.w);
    *rp = v;
    rv[u] = v;
    ss = fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, fmaf(v.x, v.x, ss))));
  }
  const float inv = rsqrtf(block_sum<WARPS>(ss, red) / static_cast<float>(H) + a.eps);
#pragma unroll
  for (int u = 0; u < VEC_QUADS; ++u) {
    const int ch = (threadIdx.x + u * THREADS) * 4;
    const float4 nw = *reinterpret_cast<const float4 *>(a.norm_w + ch);
    const float4 y =
        make_float4(rv[u].x * inv * nw.x, rv[u].y * inv * nw.y, rv[u].z * inv * nw.z, rv[u].w * inv * nw.w);
    store4_half(a.norm_out + (size_t)row * H + ch, y);
  }
}

// One warp per (row, head): lane holds dims lane, lane + 32 (first half) and their neox partners lane + 64, lane + 96.
struct QkArgs {
  const void *x;
  const void *v;
  const float *w;
  const int32_t *pos0;
  __half *out;
  __half *out_v;
  int32_t rows;
  int32_t heads;
  int32_t x_stride;
  int32_t v_stride;
  int32_t x_dt;
  int32_t v_dt;
  int32_t ring_cap;
  float eps;
};

struct QkvSplitArgs {
  const void *qkv;
  const float *q_w;
  const float *k_w;
  const int32_t *pos0;
  __half *q_out;
  __half *k_out;
  __half *v_out;
  int32_t rows;
  int32_t q_heads;
  int32_t kv_heads;
  int32_t dt;
  float eps;
};

// 48-bit FMA reduction into [-pi, pi] lets hardware __sincosf avoid libdevice's 48B stack frame.
__device__ __forceinline__ void rope_pair(float a, float b, float angle, float &oa, float &ob) {
  const float periods = nearbyintf(angle * ROPE_INV_TWO_PI);
  const float reduced = __fmaf_rn(-periods, ROPE_TWO_PI_LO, __fmaf_rn(-periods, ROPE_TWO_PI_HI, angle));
  float s, c;
  __sincosf(reduced, &s, &c);
  oa = a * c - b * s;
  ob = b * c + a * s;
}

template <int ROPE_MODE> __device__ __forceinline__ float rope_inv_freq(int idx) {
  return ROPE_MODE == ROPE_THETA_1E7 ? C_INV_FREQ_1E7[idx] : C_INV_FREQ[idx];
}

template <int ROPE_MODE>
__device__ __forceinline__ void qk_norm_rope_head(const void *src_base, size_t src_off, int32_t dt, const float *w,
                                                  float fpos, float eps, int lane, __half *dst) {
  float x0 = load1(src_base, src_off + lane, dt);
  float x1 = load1(src_base, src_off + lane + WARP, dt);
  float x2 = load1(src_base, src_off + lane + 2 * WARP, dt);
  float x3 = load1(src_base, src_off + lane + 3 * WARP, dt);
  const float ss = warp_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
  const float inv = rsqrtf(ss / HEAD_DIM + eps);
  x0 *= inv * w[lane];
  x1 *= inv * w[lane + WARP];
  x2 *= inv * w[lane + 2 * WARP];
  x3 *= inv * w[lane + 3 * WARP];
  float y0, y2;
  rope_pair(x0, x2, fpos * rope_inv_freq<ROPE_MODE>(lane), y0, y2);
  dst[lane] = __float2half_rn(y0);
  dst[lane + 2 * WARP] = __float2half_rn(y2);
  float y1, y3;
  rope_pair(x1, x3, fpos * rope_inv_freq<ROPE_MODE>(lane + WARP), y1, y3);
  dst[lane + WARP] = __float2half_rn(y1);
  dst[lane + 3 * WARP] = __float2half_rn(y3);
}

template <int ROPE_MODE> __global__ void __launch_bounds__(QK_THREADS) qk_norm_rope_kernel(const QkArgs a) {
  const int item = blockIdx.x * QK_WARPS + threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  if (item >= a.rows * a.heads) {
    return;
  }
  const int row = item / a.heads;
  const int head = item % a.heads;
  const size_t x_src = (size_t)row * a.x_stride + (size_t)head * HEAD_DIM;
  const int pos = *a.pos0 + row;
  const float fpos = static_cast<float>(pos);
  int drow = row;
  if (a.ring_cap > 0) {
    drow = ((pos % a.ring_cap) + a.ring_cap) % a.ring_cap;
  }
  const size_t dst = ((size_t)drow * a.heads + head) * HEAD_DIM;
  qk_norm_rope_head<ROPE_MODE>(a.x, x_src, a.x_dt, a.w, fpos, a.eps, lane, a.out + dst);
  if (a.out_v != nullptr) {
    const size_t v_src = (size_t)row * a.v_stride + (size_t)head * HEAD_DIM;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      a.out_v[dst + lane + j * WARP] = __float2half_rn(load1(a.v, v_src + lane + j * WARP, a.v_dt));
    }
  }
}

template <int ROPE_MODE> __global__ void __launch_bounds__(QK_THREADS) qkv_split_kernel(const QkvSplitArgs a) {
  const int total_heads = a.q_heads + 2 * a.kv_heads;
  const int item = blockIdx.x * QK_WARPS + threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  if (item >= a.rows * total_heads) {
    return;
  }
  const int row = item / total_heads;
  const int h = item % total_heads;
  const size_t src = ((size_t)row * total_heads + h) * HEAD_DIM;
  if (h >= a.q_heads + a.kv_heads) {
    const int vh = h - (a.q_heads + a.kv_heads);
    const size_t dst = ((size_t)row * a.kv_heads + vh) * HEAD_DIM;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      a.v_out[dst + lane + j * WARP] = __float2half_rn(load1(a.qkv, src + lane + j * WARP, a.dt));
    }
    return;
  }
  const float fpos = static_cast<float>(*a.pos0 + row);
  if (h < a.q_heads) {
    const size_t dst = ((size_t)row * a.q_heads + h) * HEAD_DIM;
    qk_norm_rope_head<ROPE_MODE>(a.qkv, src, a.dt, a.q_w, fpos, a.eps, lane, a.q_out + dst);
  } else {
    const int kh = h - a.q_heads;
    const size_t dst = ((size_t)row * a.kv_heads + kh) * HEAD_DIM;
    qk_norm_rope_head<ROPE_MODE>(a.qkv, src, a.dt, a.k_w, fpos, a.eps, lane, a.k_out + dst);
  }
}

struct QuantArgs {
  const __half *w;
  int8_t *q;
  __half *scales;
  int32_t n;
  int32_t k;
};

__global__ void __launch_bounds__(QUANT_THREADS) w8_quantize_kernel(const QuantArgs a) {
  const size_t groups = (size_t)a.n * (a.k / W8_GROUP);
  const size_t group = (size_t)blockIdx.x * QUANT_WARPS + threadIdx.x / WARP;
  if (group >= groups) {
    return;
  }
  const int lane = threadIdx.x % WARP;
  const size_t first = group * W8_GROUP + lane;
  float v[QUANT_PER_LANE];
  float largest = 0.0f;
#pragma unroll
  for (int i = 0; i < QUANT_PER_LANE; ++i) {
    v[i] = __half2float(a.w[first + i * WARP]);
    largest = fmaxf(largest, fabsf(v[i]));
  }
  largest = warp_max(largest);
  const __half scale = __float2half_rn(fmaxf(__fdiv_rn(largest, static_cast<float>(W8_QMAX)), W8_MIN_SCALE));
  const float step = __half2float(scale);
#pragma unroll
  for (int i = 0; i < QUANT_PER_LANE; ++i) {
    a.q[first + i * WARP] = static_cast<int8_t>(max(-W8_QMAX, min(W8_QMAX, __float2int_rn(__fdiv_rn(v[i], step)))));
  }
  if (lane == 0) {
    a.scales[group] = scale;
  }
}

struct QuantW4Args {
  const __half *w;
  uint32_t *q;
  __half *scales;
  int32_t n;
  int32_t k;
};

__global__ void __launch_bounds__(QUANT_THREADS) w4_quantize_kernel(const QuantW4Args a) {
  const size_t groups = (size_t)a.n * (a.k / W4_GROUP);
  const size_t group = (size_t)blockIdx.x * QUANT_WARPS + threadIdx.x / WARP;
  if (group >= groups) {
    return;
  }
  const int lane = threadIdx.x % WARP;
  const __half2 hv = *reinterpret_cast<const __half2 *>(a.w + group * W4_GROUP + lane * 2);
  const float2 fv = __half22float2(hv);
  const float mn = warp_min(fminf(fv.x, fv.y));
  const float mx = warp_max(fmaxf(fv.x, fv.y));
  const float raw_scale =
      fmaxf(fmaxf(__fdiv_rn(-mn, static_cast<float>(-W4_QMIN)), __fdiv_rn(mx, static_cast<float>(W4_QMAX))),
            W8_MIN_SCALE);
  const __half scale = __float2half_rn(raw_scale);
  const float step = __half2float(scale);
  const int q0 = max(W4_QMIN, min(W4_QMAX, __float2int_rn(__fdiv_rn(fv.x, step))));
  const int q1 = max(W4_QMIN, min(W4_QMAX, __float2int_rn(__fdiv_rn(fv.y, step))));
  const uint32_t pair = static_cast<uint32_t>(q0 + W4_BIAS) | (static_cast<uint32_t>(q1 + W4_BIAS) << 16);
  const uint32_t p1 = __shfl_down_sync(FULL_MASK, pair, 1);
  const uint32_t p2 = __shfl_down_sync(FULL_MASK, pair, 2);
  const uint32_t p3 = __shfl_down_sync(FULL_MASK, pair, 3);
  if ((lane & 3) == 0) {
    a.q[group * W4_PACKED_PER_GROUP + (lane >> 2)] = pair | (p1 << 4) | (p2 << 8) | (p3 << 12);
  }
  if (lane == 0) {
    a.scales[group] = scale;
  }
}

// Grid (N / 16, splits): SM70 mma.m8n8k4 Tensor Core GEMM for M in 1..16 with deterministic split-K reduce.
struct LinArgs {
  const void *x;
  const void *w;
  const __half *scales;
  const float *row_scale;
  void *out;
  float *part;
  int32_t m;
  int32_t n;
  int32_t k;
  int32_t steps_per_split;
  int32_t splits;
  int32_t x_dt;
  int32_t out_dt;
  float scale;
};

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

__device__ __forceinline__ int tc_slot(int lane) { return (lane & 3) + 4 * (lane >> 4); }
__device__ __forceinline__ int tc_acc_row(int lane, int i) { return (lane & 1) + (i & 2) + 4 * (lane >> 4); }
__device__ __forceinline__ int tc_acc_col(int lane, int i) {
  return ((lane >> 1) & 1) * 2 + (i & 1) + ((i >> 2) & 1) * 4;
}

template <int MT> union LinTcSmem {
  struct {
    __half w[LIN_WARPS][LIN_CTA_N * LIN_STAGE_LD];
    __half x[LIN_WARPS][MT * LIN_M_TILE * LIN_STAGE_LD];
  } stage;
  float red[LIN_WARPS][MT * LIN_M_TILE * LIN_CTA_N];
};

__device__ __forceinline__ uint2 load_x_vec(const void *x, int32_t x_dt, int32_t m, int32_t k, int row_base, int st,
                                            int lane) {
  const int row = row_base + (lane >> 2);
  if (row >= m) {
    return make_uint2(0u, 0u);
  }
  const size_t off = (size_t)row * k + st * LIN_K + (lane & 3) * 4;
  if (x_dt == DT_F32) {
    const float4 v = *reinterpret_cast<const float4 *>(static_cast<const float *>(x) + off);
    uint2 raw;
    *reinterpret_cast<__half2 *>(&raw.x) = __floats2half2_rn(v.x, v.y);
    *reinterpret_cast<__half2 *>(&raw.y) = __floats2half2_rn(v.z, v.w);
    return raw;
  }
  return *reinterpret_cast<const uint2 *>(static_cast<const __half *>(x) + off);
}

__device__ __forceinline__ uint4 dequant_w8_vec(uint2 qv, __half sc) {
  const __half2 sc2 = __half2half2(sc);
  const int8_t *qb = reinterpret_cast<const int8_t *>(&qv);
  uint4 out;
  __half2 *h = reinterpret_cast<__half2 *>(&out);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    h[j] = __hmul2(__floats2half2_rn(static_cast<float>(qb[2 * j]), static_cast<float>(qb[2 * j + 1])), sc2);
  }
  return out;
}

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}

// Interleaved nibble layout [u0,u2,u4,u6 | u1,u3,u5,u7] unpacks 8 signed [-8,7] weights via 0x6400 f16 bias.
__device__ __forceinline__ uint4 dequant_w4_vec(uint32_t packed, __half sc) {
  const uint32_t b_u = W4_BIAS_1032;
  const uint32_t inv16_u = W4_INV16_F16;
  const uint32_t neg72_u = W4_NEG72_F16;
  const __half2 bias = *reinterpret_cast<const __half2 *>(&b_u);
  const __half2 inv16 = *reinterpret_cast<const __half2 *>(&inv16_u);
  const __half2 neg72 = *reinterpret_cast<const __half2 *>(&neg72_u);
  const __half2 sc2 = __half2half2(sc);

  const uint32_t p0 = lop3_and_or(packed, W4_MASK_LO, W4_EXP_1024);
  const uint32_t p1 = lop3_and_or(packed, W4_MASK_HI, W4_EXP_1024);
  const uint32_t hi = packed >> 8;
  const uint32_t p2 = lop3_and_or(hi, W4_MASK_LO, W4_EXP_1024);
  const uint32_t p3 = lop3_and_or(hi, W4_MASK_HI, W4_EXP_1024);

  uint4 out;
  __half2 *h = reinterpret_cast<__half2 *>(&out);
  h[0] = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p0), bias), sc2);
  h[1] = __hmul2(__hfma2(*reinterpret_cast<const __half2 *>(&p1), inv16, neg72), sc2);
  h[2] = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p2), bias), sc2);
  h[3] = __hmul2(__hfma2(*reinterpret_cast<const __half2 *>(&p3), inv16, neg72), sc2);
  return out;
}

__device__ __forceinline__ uint2 load_x_vec_w4(const void *x, int32_t x_dt, int32_t m, int32_t k, int row_base,
                                               int grp, int pass, int lane) {
  const int row = row_base + (lane >> 2);
  if (row >= m) {
    return make_uint2(0u, 0u);
  }
  const int k_in_grp = ((lane & 2) ? 32 : 0) + pass * 8 + (lane & 1) * 4;
  const size_t off = (size_t)row * k + (size_t)grp * W4_GROUP + k_in_grp;
  if (x_dt == DT_F32) {
    const float4 v = *reinterpret_cast<const float4 *>(static_cast<const float *>(x) + off);
    uint2 raw;
    *reinterpret_cast<__half2 *>(&raw.x) = __floats2half2_rn(v.x, v.y);
    *reinterpret_cast<__half2 *>(&raw.y) = __floats2half2_rn(v.z, v.w);
    return raw;
  }
  return *reinterpret_cast<const uint2 *>(static_cast<const __half *>(x) + off);
}

__device__ __forceinline__ void lin_store(const LinArgs &a, int m, int n, float v) {
  if (m >= a.m) {
    return;
  }
  v *= a.scale;
  if (a.row_scale != nullptr) {
    v *= a.row_scale[m];
  }
  const size_t at = (size_t)m * a.n + n;
  if (a.out_dt == DT_F32) {
    static_cast<float *>(a.out)[at] = v;
  } else {
    static_cast<__half *>(a.out)[at] = __float2half_rn(v);
  }
}

template <bool W8, int MT> __global__ void __launch_bounds__(LIN_THREADS) linear_tc_kernel(const LinArgs a) {
  __shared__ __align__(32) LinTcSmem<MT> smem;
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int n0 = blockIdx.x * LIN_CTA_N;
  const int ks = a.k / LIN_K;
  const int scale_cols = W8 ? (a.k / W8_GROUP) : 0;
  const int first = blockIdx.y * a.steps_per_split;
  const int last = min(ks, first + a.steps_per_split);
  const int w_row = lane >> 1;
  const int w_col = (lane & 1) * VEC_HALVES;
  const int x_row = lane >> 2;
  const int x_col = (lane & 3) * 4;
  const int qp = (lane >> 2) & 3;
  const int n_sub = qp & 1;
  const int k_sub = qp >> 1;
  const int slot = tc_slot(lane);
  __half *ws = smem.stage.w[warp];
  __half *xs = smem.stage.x[warp];

  float acc[MT][8];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[mt][i] = 0.0f;
    }
  }

  if constexpr (MT <= 4) {
    for (int base = first + warp; base < last; base += LIN_WARPS * LIN_UNROLL) {
      uint4 wv[LIN_UNROLL];
      uint2 qv[LIN_UNROLL];
      __half sc[LIN_UNROLL];
      uint2 xv[LIN_UNROLL][MT];
#pragma unroll
      for (int u = 0; u < LIN_UNROLL; ++u) {
        const int st = base + u * LIN_WARPS;
        if (st < last) {
          const size_t w_off = (size_t)(n0 + w_row) * a.k + st * LIN_K + w_col;
          if (W8) {
            qv[u] = *reinterpret_cast<const uint2 *>(static_cast<const int8_t *>(a.w) + w_off);
            sc[u] = a.scales[(size_t)(n0 + w_row) * scale_cols + (st >> 2)];
          } else {
            wv[u] = *reinterpret_cast<const uint4 *>(static_cast<const __half *>(a.w) + w_off);
          }
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            xv[u][mt] = load_x_vec(a.x, a.x_dt, a.m, a.k, mt * LIN_M_TILE, st, lane);
          }
        }
      }
#pragma unroll
      for (int u = 0; u < LIN_UNROLL; ++u) {
        if (base + u * LIN_WARPS < last) {
          const uint4 wd = W8 ? dequant_w8_vec(qv[u], sc[u]) : wv[u];
          *reinterpret_cast<uint4 *>(ws + w_row * LIN_STAGE_LD + w_col) = wd;
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            *reinterpret_cast<uint2 *>(xs + (mt * LIN_M_TILE + x_row) * LIN_STAGE_LD + x_col) = xv[u][mt];
          }
          __syncwarp();
          const uint4 av =
              *reinterpret_cast<const uint4 *>(ws + (n_sub * LIN_M_TILE + slot) * LIN_STAGE_LD + k_sub * VEC_HALVES);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const uint4 bv =
                *reinterpret_cast<const uint4 *>(xs + (mt * LIN_M_TILE + slot) * LIN_STAGE_LD + k_sub * VEC_HALVES);
            mma_m8n8k4(acc[mt], av.x, av.y, bv.x, bv.y);
            mma_m8n8k4(acc[mt], av.z, av.w, bv.z, bv.w);
          }
          __syncwarp();
        }
      }
    }
  } else {
    // Software-pipeline 1 step ahead for MT=5..8 to hide LDG latency without doubling xv registers.
    int st = first + warp;
    if (st < last) {
      uint4 wv = {};
      uint2 qv = {};
      __half sc = __float2half_rn(0.0f);
      uint2 xv[MT];
      {
        const size_t w_off = (size_t)(n0 + w_row) * a.k + st * LIN_K + w_col;
        if (W8) {
          qv = *reinterpret_cast<const uint2 *>(static_cast<const int8_t *>(a.w) + w_off);
          sc = a.scales[(size_t)(n0 + w_row) * scale_cols + (st >> 2)];
        } else {
          wv = *reinterpret_cast<const uint4 *>(static_cast<const __half *>(a.w) + w_off);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          xv[mt] = load_x_vec(a.x, a.x_dt, a.m, a.k, mt * LIN_M_TILE, st, lane);
        }
      }
      for (; st < last; st += LIN_WARPS) {
        const uint4 wd = W8 ? dequant_w8_vec(qv, sc) : wv;
        *reinterpret_cast<uint4 *>(ws + w_row * LIN_STAGE_LD + w_col) = wd;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          *reinterpret_cast<uint2 *>(xs + (mt * LIN_M_TILE + x_row) * LIN_STAGE_LD + x_col) = xv[mt];
        }
        __syncwarp();
        const int next_st = st + LIN_WARPS;
        if (next_st < last) {
          const size_t w_off = (size_t)(n0 + w_row) * a.k + next_st * LIN_K + w_col;
          if (W8) {
            qv = *reinterpret_cast<const uint2 *>(static_cast<const int8_t *>(a.w) + w_off);
            sc = a.scales[(size_t)(n0 + w_row) * scale_cols + (next_st >> 2)];
          } else {
            wv = *reinterpret_cast<const uint4 *>(static_cast<const __half *>(a.w) + w_off);
          }
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            xv[mt] = load_x_vec(a.x, a.x_dt, a.m, a.k, mt * LIN_M_TILE, next_st, lane);
          }
        }
        const uint4 av =
            *reinterpret_cast<const uint4 *>(ws + (n_sub * LIN_M_TILE + slot) * LIN_STAGE_LD + k_sub * VEC_HALVES);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint4 bv =
              *reinterpret_cast<const uint4 *>(xs + (mt * LIN_M_TILE + slot) * LIN_STAGE_LD + k_sub * VEC_HALVES);
          mma_m8n8k4(acc[mt], av.x, av.y, bv.x, bv.y);
          mma_m8n8k4(acc[mt], av.z, av.w, bv.z, bv.w);
        }
        __syncwarp();
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[mt][i] += __shfl_xor_sync(FULL_MASK, acc[mt][i], 8);
      if (k_sub == 0) {
        const int m_idx = mt * LIN_M_TILE + tc_acc_col(lane, i);
        const int n_idx = n_sub * LIN_M_TILE + tc_acc_row(lane, i);
        smem.red[warp][m_idx * LIN_CTA_N + n_idx] = acc[mt][i];
      }
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < MT * LIN_M_TILE * LIN_CTA_N; idx += LIN_THREADS) {
    const int m = idx / LIN_CTA_N;
    const int n = n0 + idx % LIN_CTA_N;
    if (m < a.m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < LIN_WARPS; ++w) {
        sum += smem.red[w][idx];
      }
      if (a.splits == 1) {
        lin_store(a, m, n, sum);
      } else {
        a.part[((size_t)blockIdx.y * a.m + m) * a.n + n] = sum;
      }
    }
  }
}

template <int MT> __global__ void __launch_bounds__(LIN_THREADS) linear_tc_w4_kernel(const LinArgs a) {
  __shared__ __align__(32) LinTcSmem<MT> smem;
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int n0 = blockIdx.x * LIN_CTA_N;
  const int groups = a.k / W4_GROUP;
  const int first = blockIdx.y * a.steps_per_split;
  const int last = min(groups, first + a.steps_per_split);
  const int w_row = lane >> 1;
  const int w_half = lane & 1;
  const int w_col = w_half * VEC_HALVES;
  const int x_row = lane >> 2;
  const int x_col = (lane & 3) * 4;
  const int qp = (lane >> 2) & 3;
  const int n_sub = qp & 1;
  const int k_sub = qp >> 1;
  const int slot = tc_slot(lane);
  __half *ws = smem.stage.w[warp];
  __half *xs = smem.stage.x[warp];

  float acc[MT][8];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[mt][i] = 0.0f;
    }
  }

  const uint8_t *w_row_ptr =
      static_cast<const uint8_t *>(a.w) + (size_t)(n0 + w_row) * (a.k / 2) + (size_t)w_half * 16;
  const __half *sc_row_ptr = a.scales + (size_t)(n0 + w_row) * groups;

  int grp = first + warp;
  if (grp < last) {
    uint4 wp = __ldg(reinterpret_cast<const uint4 *>(w_row_ptr + (size_t)grp * 32));
    __half sc = __ldg(sc_row_ptr + grp);
    for (; grp < last; grp += LIN_WARPS) {
      const int next_grp = grp + LIN_WARPS;
      uint4 next_wp = {};
      __half next_sc = __float2half_rn(0.0f);
      if constexpr (MT <= 4) {
        if (next_grp < last) {
          next_wp = __ldg(reinterpret_cast<const uint4 *>(w_row_ptr + (size_t)next_grp * 32));
          next_sc = __ldg(sc_row_ptr + next_grp);
        }
      }
      const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
#pragma unroll
      for (int pass = 0; pass < 4; ++pass) {
        const uint4 wd = dequant_w4_vec(words[pass], sc);
        *reinterpret_cast<uint4 *>(ws + w_row * LIN_STAGE_LD + w_col) = wd;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          *reinterpret_cast<uint2 *>(xs + (mt * LIN_M_TILE + x_row) * LIN_STAGE_LD + x_col) =
              load_x_vec_w4(a.x, a.x_dt, a.m, a.k, mt * LIN_M_TILE, grp, pass, lane);
        }
        __syncwarp();
        const uint4 av =
            *reinterpret_cast<const uint4 *>(ws + (n_sub * LIN_M_TILE + slot) * LIN_STAGE_LD + k_sub * VEC_HALVES);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint4 bv =
              *reinterpret_cast<const uint4 *>(xs + (mt * LIN_M_TILE + slot) * LIN_STAGE_LD + k_sub * VEC_HALVES);
          mma_m8n8k4(acc[mt], av.x, av.y, bv.x, bv.y);
          mma_m8n8k4(acc[mt], av.z, av.w, bv.z, bv.w);
        }
        __syncwarp();
      }
      if constexpr (MT <= 4) {
        wp = next_wp;
        sc = next_sc;
      } else if (next_grp < last) {
        wp = __ldg(reinterpret_cast<const uint4 *>(w_row_ptr + (size_t)next_grp * 32));
        sc = __ldg(sc_row_ptr + next_grp);
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[mt][i] += __shfl_xor_sync(FULL_MASK, acc[mt][i], 8);
      if (k_sub == 0) {
        const int m_idx = mt * LIN_M_TILE + tc_acc_col(lane, i);
        const int n_idx = n_sub * LIN_M_TILE + tc_acc_row(lane, i);
        smem.red[warp][m_idx * LIN_CTA_N + n_idx] = acc[mt][i];
      }
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < MT * LIN_M_TILE * LIN_CTA_N; idx += LIN_THREADS) {
    const int m = idx / LIN_CTA_N;
    const int n = n0 + idx % LIN_CTA_N;
    if (m < a.m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < LIN_WARPS; ++w) {
        sum += smem.red[w][idx];
      }
      if (a.splits == 1) {
        lin_store(a, m, n, sum);
      } else {
        a.part[((size_t)blockIdx.y * a.m + m) * a.n + n] = sum;
      }
    }
  }
}

__global__ void __launch_bounds__(LIN_SPLITK_THREADS) linear_splitk_reduce_kernel(const LinArgs a) {
  const int total = a.m * a.n;
  const int idx = blockIdx.x * LIN_SPLITK_THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int m = idx / a.n;
  const int n = idx % a.n;
  float sum = 0.0f;
  for (int s = 0; s < a.splits; ++s) {
    sum += a.part[((size_t)s * a.m + m) * a.n + n];
  }
  lin_store(a, m, n, sum);
}

struct GluArgs {
  const void *gu;
  __half *out;
  float *row_scale;
  int32_t inter;
  int32_t gu_dt;
};

__device__ __forceinline__ float glu_value(const GluArgs &a, size_t row_off, int i) {
  const float g = load1(a.gu, row_off + i, a.gu_dt);
  const float u = load1(a.gu, row_off + a.inter + i, a.gu_dt);
  return g / (1.0f + __expf(-g)) * u;
}

__global__ void __launch_bounds__(GLU_THREADS) swiglu_scaled_kernel(const GluArgs a) {
  __shared__ float red[GLU_WARPS];
  const size_t row_off = (size_t)blockIdx.x * 2 * a.inter;
  const size_t out_off = (size_t)blockIdx.x * a.inter;
  const bool vec_ok = a.inter % 4 == 0 && a.inter <= GLU_MAX_INTER &&
                      ((reinterpret_cast<uintptr_t>(a.gu) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(a.out) & 7u) == 0u);
  if (vec_ok) {
    const int quads = a.inter / 4;
    float4 vals[GLU_MAX_QUADS];
    float mx = 0.0f;
#pragma unroll
    for (int u = 0; u < GLU_MAX_QUADS; ++u) {
      const int q = threadIdx.x + u * GLU_THREADS;
      if (q < quads) {
        const int ch = q * 4;
        const float4 g = load4(a.gu, row_off + ch, a.gu_dt);
        const float4 up = load4(a.gu, row_off + a.inter + ch, a.gu_dt);
        const float4 v = make_float4((g.x / (1.0f + __expf(-g.x))) * up.x, (g.y / (1.0f + __expf(-g.y))) * up.y,
                                     (g.z / (1.0f + __expf(-g.z))) * up.z, (g.w / (1.0f + __expf(-g.w))) * up.w);
        vals[u] = v;
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
      }
    }
    mx = block_max<GLU_WARPS>(mx, red) / GLU_LIMIT;
    float s = 1.0f;
    if (mx > 1.0f) {
      int e;
      const float f = frexpf(mx, &e);
      s = ldexpf(1.0f, f == 0.5f ? e - 1 : e);
    }
    const float inv = 1.0f / s;
#pragma unroll
    for (int u = 0; u < GLU_MAX_QUADS; ++u) {
      const int q = threadIdx.x + u * GLU_THREADS;
      if (q < quads) {
        const float4 y = make_float4(vals[u].x * inv, vals[u].y * inv, vals[u].z * inv, vals[u].w * inv);
        store4_half(a.out + out_off + q * 4, y);
      }
    }
    if (threadIdx.x == 0) {
      a.row_scale[blockIdx.x] = s;
    }
    return;
  }
  float mx = 0.0f;
  for (int i = threadIdx.x; i < a.inter; i += GLU_THREADS) {
    mx = fmaxf(mx, fabsf(glu_value(a, row_off, i)));
  }
  mx = block_max<GLU_WARPS>(mx, red) / GLU_LIMIT;
  float s = 1.0f;
  if (mx > 1.0f) {
    int e;
    const float f = frexpf(mx, &e);
    s = ldexpf(1.0f, f == 0.5f ? e - 1 : e);
  }
  const float inv = 1.0f / s;
  for (int i = threadIdx.x; i < a.inter; i += GLU_THREADS) {
    a.out[out_off + i] = __float2half_rn(glu_value(a, row_off, i) * inv);
  }
  if (threadIdx.x == 0) {
    a.row_scale[blockIdx.x] = s;
  }
}

// Keys order values descending, then ids ascending; NaN maps to value rank 0 (below -inf), 0 is the empty slot.
__device__ __forceinline__ uint64_t topk_key(float v, uint32_t id) {
  uint32_t ord;
  if (isnan(v)) {
    ord = 0u;
  } else {
    const uint32_t b = v == 0.0f ? 0u : __float_as_uint(v);
    ord = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  }
  return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xffffffffu - id);
}

__device__ __forceinline__ void topk_unkey(uint64_t key, float &v, uint32_t &id) {
  const uint32_t ord = static_cast<uint32_t>(key >> 32);
  id = 0xffffffffu - static_cast<uint32_t>(key & 0xffffffffu);
  if (ord == 0u) {
    v = __int_as_float(0x7fc00000);
  } else {
    v = __uint_as_float((ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord);
  }
}

// Lane i < TOPK of a warp holds the i-th best key; every lane offers one candidate.
__device__ __forceinline__ void warp_topk_offer(uint64_t &list, uint64_t cand, int lane) {
  uint64_t thr = __shfl_sync(FULL_MASK, list, TOPK - 1);
  unsigned pending = __ballot_sync(FULL_MASK, cand > thr);
  while (pending != 0u) {
    const int src = __ffs(pending) - 1;
    pending &= pending - 1u;
    const uint64_t c = __shfl_sync(FULL_MASK, cand, src);
    if (c <= thr) {
      continue;
    }
    const int pos = __popc(__ballot_sync(FULL_MASK, lane < TOPK && list > c));
    const uint64_t up = __shfl_up_sync(FULL_MASK, list, 1);
    if (lane < TOPK && lane >= pos) {
      list = lane == pos ? c : up;
    }
    thr = __shfl_sync(FULL_MASK, list, TOPK - 1);
  }
}

struct TopkArgs {
  const void *logits;
  uint64_t *keys;
  float *vals;
  uint32_t *ids;
  int32_t vocab;
  int32_t chunks;
  int32_t dt;
};

// Grid (chunks, rows): every warp leaves the top 16 keys of its span in keys[row][chunk * TK_WARPS + warp].
__global__ void __launch_bounds__(TK_THREADS) topk_partial_kernel(const TopkArgs a) {
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int row = blockIdx.y;
  const int begin = blockIdx.x * TK_CHUNK + warp * TK_WARP_SPAN;
  const int end = min(a.vocab, begin + TK_WARP_SPAN);
  const size_t roff = (size_t)row * a.vocab;
  const bool vec = a.vocab % VEC_HALVES == 0;
  uint64_t list = 0;
  for (int e0 = begin; e0 < end; e0 += WARP * TK_PER_LANE) {
    const int e = e0 + lane * TK_PER_LANE;
    float v[TK_PER_LANE];
    if (vec && e < end) {
      if (a.dt == DT_F32) {
        const float4 lo = *reinterpret_cast<const float4 *>(static_cast<const float *>(a.logits) + roff + e);
        const float4 hi = *reinterpret_cast<const float4 *>(static_cast<const float *>(a.logits) + roff + e + 4);
        v[0] = lo.x, v[1] = lo.y, v[2] = lo.z, v[3] = lo.w, v[4] = hi.x, v[5] = hi.y, v[6] = hi.z, v[7] = hi.w;
      } else {
        const uint4 raw = *reinterpret_cast<const uint4 *>(static_cast<const __half *>(a.logits) + roff + e);
        const __half2 *h = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
        for (int j = 0; j < TK_PER_LANE / 2; ++j) {
          const float2 f = __half22float2(h[j]);
          v[2 * j] = f.x;
          v[2 * j + 1] = f.y;
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < TK_PER_LANE; ++j) {
        v[j] = e + j < end ? load1(a.logits, roff + e + j, a.dt) : 0.0f;
      }
    }
#pragma unroll
    for (int j = 0; j < TK_PER_LANE; ++j) {
      const uint64_t cand = e + j < end ? topk_key(v[j], static_cast<uint32_t>(e + j)) : 0;
      warp_topk_offer(list, cand, lane);
    }
  }
  if (lane < TOPK) {
    a.keys[((size_t)row * a.chunks * TK_WARPS + blockIdx.x * TK_WARPS + warp) * TOPK + lane] = list;
  }
}

__global__ void __launch_bounds__(TK_THREADS) topk_merge_kernel(const TopkArgs a) {
  __shared__ uint64_t best[TK_WARPS * TOPK];
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int row = blockIdx.x;
  const int n = a.chunks * TK_WARPS * TOPK;
  const uint64_t *keys = a.keys + (size_t)row * n;
  uint64_t list = 0;
  for (int i0 = warp * WARP; i0 < n; i0 += TK_THREADS) {
    const int i = i0 + lane;
    warp_topk_offer(list, i < n ? keys[i] : 0, lane);
  }
  if (lane < TOPK) {
    best[warp * TOPK + lane] = list;
  }
  __syncthreads();
  if (warp != 0) {
    return;
  }
  list = 0;
  for (int i0 = 0; i0 < TK_WARPS * TOPK; i0 += WARP) {
    warp_topk_offer(list, best[i0 + lane], lane);
  }
  if (lane < TOPK) {
    float v;
    uint32_t id;
    topk_unkey(list, v, id);
    a.vals[row * TOPK + lane] = v;
    a.ids[row * TOPK + lane] = id;
  }
}

struct SelectorArgs {
  const float *vals;
  const uint32_t *ids;
  const float *g;
  const __half *pred;
  const __half *succ;
  const uint32_t *anchor;
  float *lattice;
  uint32_t *drafts;
};

// Grid SEL_STEPS: block s builds S[s][p][c] for all 16 x 16 (p, c).
__global__ void __launch_bounds__(SEL_THREADS) selector_lattice_kernel(const SelectorArgs a) {
  __shared__ float gp[TOPK * SEL_LD];
  __shared__ float sc[TOPK * SEL_LD];
  const int s = blockIdx.x;
  const uint32_t anchor = *a.anchor;
  for (int i = threadIdx.x; i < TOPK * SEL_ROW_VECS; i += SEL_THREADS) {
    const int p = i / SEL_ROW_VECS;
    const int r0 = (i % SEL_ROW_VECS) * VEC_HALVES;
    const uint32_t pid = s == 0 ? anchor : a.ids[(s - 1) * TOPK + p];
    const uint32_t cid = a.ids[s * TOPK + p];
    const uint4 pr = *reinterpret_cast<const uint4 *>(a.pred + (size_t)pid * SEL_RANK + r0);
    const uint4 sr = *reinterpret_cast<const uint4 *>(a.succ + (size_t)cid * SEL_RANK + r0);
    const __half *ph = reinterpret_cast<const __half *>(&pr);
    const __half *sh = reinterpret_cast<const __half *>(&sr);
#pragma unroll
    for (int j = 0; j < VEC_HALVES; ++j) {
      gp[p * SEL_LD + r0 + j] = __half2float(ph[j]) * a.g[s * SEL_RANK + r0 + j];
      sc[p * SEL_LD + r0 + j] = __half2float(sh[j]);
    }
  }
  __syncthreads();
  const int p = threadIdx.x / TOPK;
  const int c = threadIdx.x % TOPK;
  float acc = 0.0f;
#pragma unroll 8
  for (int r = 0; r < SEL_RANK; ++r) {
    acc = fmaf(gp[p * SEL_LD + r], sc[c * SEL_LD + r], acc);
  }
  a.lattice[(s * TOPK + p) * TOPK + c] = a.vals[s * TOPK + c] + acc;
}

// One warp: ties go to the lowest candidate index, NaN never wins.
__global__ void __launch_bounds__(WARP) selector_walk_kernel(const SelectorArgs a) {
  const int lane = threadIdx.x;
  int prev = 0;
  for (int s = 0; s < SEL_STEPS; ++s) {
    float v = -INFINITY;
    if (lane < TOPK) {
      v = a.lattice[(s * TOPK + prev) * TOPK + lane];
      if (isnan(v)) {
        v = -INFINITY;
      }
    }
    int idx = lane;
#pragma unroll
    for (int off = WARP / 2; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(FULL_MASK, v, off);
      const int oi = __shfl_xor_sync(FULL_MASK, idx, off);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0) {
      a.drafts[s] = a.ids[s * TOPK + idx];
    }
    prev = idx;
  }
}

// Subgroup hg owns 2 query heads (hg * 2 + 0..1) over 8 local query rows per q_block across n_ctx + q_rows keys.
struct AttnArgs {
  const __half *q;
  const __half *k_blk;
  const __half *v_blk;
  const __half *ring_k;
  const __half *ring_v;
  const int32_t *ctx_len;
  const int32_t *block_pos;
  float *part_o;
  float *part_ml;
  __half *out;
  int32_t cap;
  int32_t kv_heads;
  int32_t q_rows;
  int32_t splits;
  float scale;
  int32_t is_causal;
};

__device__ __forceinline__ int attn_ctx_rows(const AttnArgs &a) {
  return min(max(*a.ctx_len, 0), min(a.cap, WINDOW - 1));
}

__device__ __forceinline__ const __half *attn_key_row(const AttnArgs &a, const __half *ring, const __half *blk, int j,
                                                     int n_ctx, int pos0, int kvh) {
  if (j < n_ctx) {
    const int pos = pos0 - n_ctx + j;
    const int slot = ((pos % a.cap) + a.cap) % a.cap;
    return ring + ((size_t)slot * a.kv_heads + kvh) * HEAD_DIM;
  }
  return blk + ((size_t)(j - n_ctx) * a.kv_heads + kvh) * HEAD_DIM;
}

template <int GQA_N> __global__ void __launch_bounds__(AT_THREADS) block_attn_kernel(const AttnArgs a) {
  constexpr int SUBGROUPS = GQA_N / AT_GQA_SUB;
  using HFragA = wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>;
  using HFragBc = wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>;
  using HFragBr = wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major>;
  using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
  __shared__ __align__(32) unsigned char smem[AT_SMEM];
  __half *qs = reinterpret_cast<__half *>(smem);
  __half *ks = reinterpret_cast<__half *>(smem + AT_Q_BYTES);
  __half *vs = reinterpret_cast<__half *>(smem + AT_Q_BYTES + AT_K_BYTES);
  __half *ps = reinterpret_cast<__half *>(smem + AT_Q_BYTES + AT_K_BYTES + AT_V_BYTES);
  float *ss0 = reinterpret_cast<float *>(ks);
  float *ss1 = ss0 + AT_ROWS * AT_S_LD;

  const int split = blockIdx.x;
  const int hg = blockIdx.y;
  const int qb = blockIdx.z;
  const int kvh = hg / SUBGROUPS;
  const int hg_count = a.kv_heads * SUBGROUPS;
  const int q_blocks = (a.q_rows + AT_Q_TILE - 1) / AT_Q_TILE;
  const int group_idx = qb * hg_count + hg;
  const int heads = a.kv_heads * GQA_N;
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int n_ctx = attn_ctx_rows(a);
  const int n_total = n_ctx + a.q_rows;
  const int j0 = split * AT_KEYS;
  if (j0 >= n_total) {
    return;
  }
  const int pos0 = *a.block_pos;
  const size_t part_base = ((size_t)split * (q_blocks * hg_count) + group_idx) * AT_ROWS;
  float *ml = a.part_ml + part_base * 2;
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);

  for (int i = threadIdx.x; i < AT_ROWS * AT_ROW_VECS; i += AT_THREADS) {
    const int qr = i / AT_ROW_VECS;
    const int vv = i % AT_ROW_VECS;
    const int head = hg * AT_GQA_SUB + qr / AT_Q_TILE;
    const int r_global = qb * AT_Q_TILE + qr % AT_Q_TILE;
    const uint4 qv = r_global < a.q_rows
                         ? *reinterpret_cast<const uint4 *>(a.q + ((size_t)r_global * heads + head) * HEAD_DIM +
                                                            vv * VEC_HALVES)
                         : zero;
    *reinterpret_cast<uint4 *>(qs + qr * AT_Q_LD + vv * VEC_HALVES) = qv;
  }
  for (int i = threadIdx.x; i < AT_KEYS * AT_ROW_VECS; i += AT_THREADS) {
    const int key = i / AT_ROW_VECS;
    const int vv = i % AT_ROW_VECS;
    const int j = j0 + key;
    uint4 kv = zero;
    uint4 vv4 = zero;
    if (j < n_total) {
      kv = *reinterpret_cast<const uint4 *>(attn_key_row(a, a.ring_k, a.k_blk, j, n_ctx, pos0, kvh) + vv * VEC_HALVES);
      vv4 = *reinterpret_cast<const uint4 *>(attn_key_row(a, a.ring_v, a.v_blk, j, n_ctx, pos0, kvh) + vv * VEC_HALVES);
    }
    *reinterpret_cast<uint4 *>(ks + key * AT_K_LD + vv * VEC_HALVES) = kv;
    *reinterpret_cast<uint4 *>(vs + key * AT_V_LD + vv * VEC_HALVES) = vv4;
  }
  __syncthreads();

  {
    const int nt = warp >> 1;
    const int kt_half = warp & 1;
    Acc acc;
    wmma::fill_fragment(acc, 0.0f);
#pragma unroll
    for (int kk = 0; kk < (HEAD_DIM / 16) / 2; ++kk) {
      const int k_tile = kt_half * ((HEAD_DIM / 16) / 2) + kk;
      HFragA fa;
      HFragBc fb;
      wmma::load_matrix_sync(fa, qs + k_tile * 16, AT_Q_LD);
      wmma::load_matrix_sync(fb, ks + nt * 16 * AT_K_LD + k_tile * 16, AT_K_LD);
      wmma::mma_sync(acc, fa, fb, acc);
    }
    __syncthreads();
    float *dst_s = kt_half == 0 ? ss0 : ss1;
    wmma::store_matrix_sync(dst_s + nt * 16, acc, AT_S_LD, wmma::mem_row_major);
  }
  __syncthreads();

#pragma unroll
  for (int rr = 0; rr < AT_ROWS_PER_WARP; ++rr) {
    const int qr = warp * AT_ROWS_PER_WARP + rr;
    const int r_global = qb * AT_Q_TILE + qr % AT_Q_TILE;
    const int j = j0 + lane;
    const bool visible = r_global < a.q_rows && j < n_total && (j >= n_ctx || r_global + n_ctx - j < WINDOW) &&
                         (!a.is_causal || j <= n_ctx + r_global);
    const float sv = visible ? (ss0[qr * AT_S_LD + lane] + ss1[qr * AT_S_LD + lane]) * a.scale : -INFINITY;
    const float mx = warp_max(sv);
    const float p = mx == -INFINITY ? 0.0f : __expf(sv - mx);
    ps[qr * AT_P_LD + lane] = __float2half_rn(p);
    const float l = warp_sum(p);
    if (lane == 0) {
      ml[qr * 2] = mx;
      ml[qr * 2 + 1] = l;
    }
  }
  __syncthreads();

  {
    const int ct0 = warp * 2;
    Acc acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);
#pragma unroll
    for (int kk = 0; kk < AT_KEYS / 16; ++kk) {
      HFragA fa;
      wmma::load_matrix_sync(fa, ps + kk * 16, AT_P_LD);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        HFragBr fb;
        wmma::load_matrix_sync(fb, vs + kk * 16 * AT_V_LD + (ct0 + c) * 16, AT_V_LD);
        wmma::mma_sync(acc[c], fa, fb, acc[c]);
      }
    }
    float *po = a.part_o + part_base * HEAD_DIM;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      wmma::store_matrix_sync(po + (ct0 + c) * 16, acc[c], HEAD_DIM, wmma::mem_row_major);
    }
  }
}

// Grid (kv_heads * SUBGROUPS, q_blocks * AT_ROWS, 2), 64 threads per CTA, reading only splits < active_splits.
template <int GQA_N> __global__ void __launch_bounds__(AT_MERGE_THREADS) block_attn_merge_kernel(const AttnArgs a) {
  constexpr int SUBGROUPS = GQA_N / AT_GQA_SUB;
  const int hg_count = a.kv_heads * SUBGROUPS;
  const int q_blocks = (a.q_rows + AT_Q_TILE - 1) / AT_Q_TILE;
  const int hg = blockIdx.x;
  const int qb = blockIdx.y / AT_ROWS;
  const int qr = blockIdx.y % AT_ROWS;
  const int r_global = qb * AT_Q_TILE + qr % AT_Q_TILE;
  if (r_global >= a.q_rows) {
    return;
  }
  const int d = blockIdx.z * AT_MERGE_THREADS + threadIdx.x;
  const int n_ctx = attn_ctx_rows(a);
  const int active_splits = min(a.splits, (n_ctx + a.q_rows + AT_KEYS - 1) / AT_KEYS);
  const size_t group_rows = (size_t)q_blocks * hg_count * AT_ROWS;
  const size_t base_row = (size_t)(qb * hg_count + hg) * AT_ROWS + qr;
  float m = -INFINITY;
  for (int s = 0; s < active_splits; ++s) {
    m = fmaxf(m, a.part_ml[(s * group_rows + base_row) * 2]);
  }
  float l = 0.0f;
  float o = 0.0f;
  for (int s = 0; s < active_splits; ++s) {
    const size_t row = s * group_rows + base_row;
    const float ls = a.part_ml[row * 2 + 1];
    if (ls == 0.0f) {
      continue;
    }
    const float w = __expf(a.part_ml[row * 2] - m);
    l = fmaf(ls, w, l);
    o = fmaf(a.part_o[row * HEAD_DIM + d], w, o);
  }
  const int heads = a.kv_heads * GQA_N;
  const int head = hg * AT_GQA_SUB + qr / AT_Q_TILE;
  a.out[((size_t)r_global * heads + head) * HEAD_DIM + d] = __float2half_rn(l > 0.0f ? o / l : 0.0f);
}

struct PackTapsArgs {
  const void *taps[TAP_COUNT];
  __half *dst;
  int32_t row_offset;
  int32_t rows;
  int32_t dt[TAP_COUNT];
  int32_t col_start;
  int32_t col_len;
  int32_t pad;
};

template <int H>
__global__ void __launch_bounds__(PACK_THREADS) pack_taps_kernel(const PackTapsArgs a) {
  constexpr int QUADS = H / 4;
  const size_t idx = (size_t)blockIdx.x * PACK_THREADS + threadIdx.x;
  const size_t col_quads = static_cast<size_t>(a.col_len / 4);
  if (idx >= (size_t)a.rows * col_quads) {
    return;
  }
  const size_t row = idx / col_quads;
  const size_t local_q = idx % col_quads;
  const size_t global_q = static_cast<size_t>(a.col_start / 4) + local_q;
  const int tap = static_cast<int>(global_q / QUADS);
  const int ch = static_cast<int>(global_q % QUADS) * 4;
  const size_t src_off = ((size_t)a.row_offset + row) * H + ch;
  const size_t dst_off = row * static_cast<size_t>(a.col_len) + local_q * 4;
  store4_half(a.dst + dst_off, load4(a.taps[tap], src_off, a.dt[tap]));
}

struct PackEmbedsArgs {
  const void *anchor;
  const void *mask;
  float *dst;
  int32_t anchor_dt;
  int32_t mask_dt;
};

template <int H>
__global__ void __launch_bounds__(PACK_THREADS) pack_block_embeds_kernel(const PackEmbedsArgs a) {
  constexpr int QUADS = H / 4;
  const int idx = blockIdx.x * PACK_THREADS + threadIdx.x;
  if (idx >= QUADS) {
    return;
  }
  const int ch = idx * 4;
  *reinterpret_cast<float4 *>(a.dst + ch) = load4(a.anchor, ch, a.anchor_dt);
  const float4 mv = load4(a.mask, ch, a.mask_dt);
#pragma unroll
  for (int r = 1; r < BLOCK; ++r) {
    *reinterpret_cast<float4 *>(a.dst + (size_t)r * H + ch) = mv;
  }
}

struct MultiKvSlot {
  __half *ring_k;
  __half *ring_v;
  const int32_t *pos0;
  int32_t row_offset;
  int32_t rows;
};

struct QkMultiArgs {
  const void *x;
  const void *v;
  const float *w;
  int32_t total_rows;
  int32_t heads;
  int32_t x_stride;
  int32_t v_stride;
  int32_t x_dt;
  int32_t v_dt;
  int32_t ring_cap;
  int32_t n_slots;
  float eps;
  int32_t pad;
  MultiKvSlot slots[MAX_MULTI_SLOTS];
};

template <int ROPE_MODE> __global__ void __launch_bounds__(QK_THREADS) qk_norm_rope_multi_kernel(const QkMultiArgs a) {
  const int item = blockIdx.x * QK_WARPS + threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  if (item >= a.total_rows * a.heads) {
    return;
  }
  const int row = item / a.heads;
  const int head = item % a.heads;
  __half *ring_k = a.slots[0].ring_k;
  __half *ring_v = a.slots[0].ring_v;
  const int32_t *pos0 = a.slots[0].pos0;
  int32_t row_off = a.slots[0].row_offset;
  int32_t slot_rows = a.slots[0].rows;
#pragma unroll
  for (int i = 1; i < MAX_MULTI_SLOTS; ++i) {
    if (i < a.n_slots && row >= a.slots[i].row_offset) {
      ring_k = a.slots[i].ring_k;
      ring_v = a.slots[i].ring_v;
      pos0 = a.slots[i].pos0;
      row_off = a.slots[i].row_offset;
      slot_rows = a.slots[i].rows;
    }
  }
  const int local_row = row - row_off;
  if (local_row >= slot_rows) {
    return;
  }
  const size_t x_src = (size_t)row * a.x_stride + (size_t)head * HEAD_DIM;
  const int pos = *pos0 + local_row;
  const float fpos = static_cast<float>(pos);
  const int drow = ((pos % a.ring_cap) + a.ring_cap) % a.ring_cap;
  const size_t dst = ((size_t)drow * a.heads + head) * HEAD_DIM;
  qk_norm_rope_head<ROPE_MODE>(a.x, x_src, a.x_dt, a.w, fpos, a.eps, lane, ring_k + dst);
  if (ring_v != nullptr) {
    const size_t v_src = (size_t)row * a.v_stride + (size_t)head * HEAD_DIM;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      ring_v[dst + lane + j * WARP] = __float2half_rn(load1(a.v, v_src + lane + j * WARP, a.v_dt));
    }
  }
}

struct QkvSplitMultiArgs {
  const void *qkv;
  const float *q_w;
  const float *k_w;
  __half *q_out;
  __half *k_out;
  __half *v_out;
  const int32_t *pos0[MAX_MULTI_SLOTS];
  int32_t n_slots;
  int32_t q_heads;
  int32_t kv_heads;
  int32_t dt;
  float eps;
  int32_t pad;
};

template <int ROPE_MODE> __global__ void __launch_bounds__(QK_THREADS) qkv_split_multi_kernel(const QkvSplitMultiArgs a) {
  const int total_rows = a.n_slots * BLOCK;
  const int total_heads = a.q_heads + 2 * a.kv_heads;
  const int item = blockIdx.x * QK_WARPS + threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  if (item >= total_rows * total_heads) {
    return;
  }
  const int row = item / total_heads;
  const int h = item % total_heads;
  const size_t src = ((size_t)row * total_heads + h) * HEAD_DIM;
  if (h >= a.q_heads + a.kv_heads) {
    const int vh = h - (a.q_heads + a.kv_heads);
    const size_t dst = ((size_t)row * a.kv_heads + vh) * HEAD_DIM;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      a.v_out[dst + lane + j * WARP] = __float2half_rn(load1(a.qkv, src + lane + j * WARP, a.dt));
    }
    return;
  }
  const int slot = row / BLOCK;
  const int local_row = row % BLOCK;
  const int32_t *pos_ptr = a.pos0[0];
#pragma unroll
  for (int i = 1; i < MAX_MULTI_SLOTS; ++i) {
    if (slot == i) {
      pos_ptr = a.pos0[i];
    }
  }
  const float fpos = static_cast<float>(*pos_ptr + local_row);
  if (h < a.q_heads) {
    const size_t dst = ((size_t)row * a.q_heads + h) * HEAD_DIM;
    qk_norm_rope_head<ROPE_MODE>(a.qkv, src, a.dt, a.q_w, fpos, a.eps, lane, a.q_out + dst);
  } else {
    const int kh = h - a.q_heads;
    const size_t dst = ((size_t)row * a.kv_heads + kh) * HEAD_DIM;
    qk_norm_rope_head<ROPE_MODE>(a.qkv, src, a.dt, a.k_w, fpos, a.eps, lane, a.k_out + dst);
  }
}

struct MultiAttnSlot {
  const __half *ring_k;
  const __half *ring_v;
  const int32_t *ctx_len;
  const int32_t *block_pos;
  int32_t cap;
  int32_t pad;
};

struct MultiAttnArgs {
  const __half *q;
  const __half *k_blk;
  const __half *v_blk;
  float *part_o;
  float *part_ml;
  __half *out;
  int32_t n_slots;
  int32_t kv_heads;
  int32_t splits;
  float scale;
  int32_t is_causal;
  int32_t pad;
  MultiAttnSlot slots[MAX_MULTI_SLOTS];
};

__device__ __forceinline__ int multi_attn_ctx_rows(const MultiAttnSlot &sl) {
  return min(max(*sl.ctx_len, 0), min(sl.cap, WINDOW - 1));
}

__device__ __forceinline__ const __half *multi_attn_key_row(const MultiAttnSlot &sl, const __half *ring,
                                                            const __half *blk, int j, int n_ctx, int pos0,
                                                            int kv_heads, int kvh) {
  if (j < n_ctx) {
    const int pos = pos0 - n_ctx + j;
    const int slot = ((pos % sl.cap) + sl.cap) % sl.cap;
    return ring + ((size_t)slot * kv_heads + kvh) * HEAD_DIM;
  }
  return blk + ((size_t)(j - n_ctx) * kv_heads + kvh) * HEAD_DIM;
}

template <int GQA_N> __global__ void __launch_bounds__(AT_THREADS) block_attn_multi_kernel(const MultiAttnArgs a) {
  constexpr int SUBGROUPS = GQA_N / AT_GQA_SUB;
  using HFragA = wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>;
  using HFragBc = wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>;
  using HFragBr = wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major>;
  using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
  __shared__ __align__(32) unsigned char smem[AT_SMEM];
  __half *qs = reinterpret_cast<__half *>(smem);
  __half *ks = reinterpret_cast<__half *>(smem + AT_Q_BYTES);
  __half *vs = reinterpret_cast<__half *>(smem + AT_Q_BYTES + AT_K_BYTES);
  __half *ps = reinterpret_cast<__half *>(smem + AT_Q_BYTES + AT_K_BYTES + AT_V_BYTES);
  float *ss0 = reinterpret_cast<float *>(ks);
  float *ss1 = ss0 + AT_ROWS * AT_S_LD;

  const int split = blockIdx.x;
  const int hg = blockIdx.y;
  const int qb = blockIdx.z;
  const MultiAttnSlot &sl = a.slots[qb];
  const int kvh = hg / SUBGROUPS;
  const int hg_count = a.kv_heads * SUBGROUPS;
  const int group_idx = qb * hg_count + hg;
  const int heads = a.kv_heads * GQA_N;
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int n_ctx = multi_attn_ctx_rows(sl);
  const int n_total = n_ctx + BLOCK;
  const int j0 = split * AT_KEYS;
  if (j0 >= n_total) {
    return;
  }
  const int pos0 = *sl.block_pos;
  const size_t part_base = ((size_t)split * (a.n_slots * hg_count) + group_idx) * AT_ROWS;
  float *ml = a.part_ml + part_base * 2;
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  const __half *k_blk_slot = a.k_blk + ((size_t)qb * BLOCK * a.kv_heads) * HEAD_DIM;
  const __half *v_blk_slot = a.v_blk + ((size_t)qb * BLOCK * a.kv_heads) * HEAD_DIM;

  for (int i = threadIdx.x; i < AT_ROWS * AT_ROW_VECS; i += AT_THREADS) {
    const int qr = i / AT_ROW_VECS;
    const int vv = i % AT_ROW_VECS;
    const int head = hg * AT_GQA_SUB + qr / AT_Q_TILE;
    const int r_global = qb * BLOCK + qr % AT_Q_TILE;
    const uint4 qv =
        *reinterpret_cast<const uint4 *>(a.q + ((size_t)r_global * heads + head) * HEAD_DIM + vv * VEC_HALVES);
    *reinterpret_cast<uint4 *>(qs + qr * AT_Q_LD + vv * VEC_HALVES) = qv;
  }
  for (int i = threadIdx.x; i < AT_KEYS * AT_ROW_VECS; i += AT_THREADS) {
    const int key = i / AT_ROW_VECS;
    const int vv = i % AT_ROW_VECS;
    const int j = j0 + key;
    uint4 kv = zero;
    uint4 vv4 = zero;
    if (j < n_total) {
      kv = *reinterpret_cast<const uint4 *>(
          multi_attn_key_row(sl, sl.ring_k, k_blk_slot, j, n_ctx, pos0, a.kv_heads, kvh) + vv * VEC_HALVES);
      vv4 = *reinterpret_cast<const uint4 *>(
          multi_attn_key_row(sl, sl.ring_v, v_blk_slot, j, n_ctx, pos0, a.kv_heads, kvh) + vv * VEC_HALVES);
    }
    *reinterpret_cast<uint4 *>(ks + key * AT_K_LD + vv * VEC_HALVES) = kv;
    *reinterpret_cast<uint4 *>(vs + key * AT_V_LD + vv * VEC_HALVES) = vv4;
  }
  __syncthreads();

  {
    const int nt = warp >> 1;
    const int kt_half = warp & 1;
    Acc acc;
    wmma::fill_fragment(acc, 0.0f);
#pragma unroll
    for (int kk = 0; kk < (HEAD_DIM / 16) / 2; ++kk) {
      const int k_tile = kt_half * ((HEAD_DIM / 16) / 2) + kk;
      HFragA fa;
      HFragBc fb;
      wmma::load_matrix_sync(fa, qs + k_tile * 16, AT_Q_LD);
      wmma::load_matrix_sync(fb, ks + nt * 16 * AT_K_LD + k_tile * 16, AT_K_LD);
      wmma::mma_sync(acc, fa, fb, acc);
    }
    __syncthreads();
    float *dst_s = kt_half == 0 ? ss0 : ss1;
    wmma::store_matrix_sync(dst_s + nt * 16, acc, AT_S_LD, wmma::mem_row_major);
  }
  __syncthreads();

#pragma unroll
  for (int rr = 0; rr < AT_ROWS_PER_WARP; ++rr) {
    const int qr = warp * AT_ROWS_PER_WARP + rr;
    const int r_local = qr % AT_Q_TILE;
    const int j = j0 + lane;
    const bool visible =
        j < n_total && (j >= n_ctx || r_local + n_ctx - j < WINDOW) && (!a.is_causal || j <= n_ctx + r_local);
    const float sv = visible ? (ss0[qr * AT_S_LD + lane] + ss1[qr * AT_S_LD + lane]) * a.scale : -INFINITY;
    const float mx = warp_max(sv);
    const float p = mx == -INFINITY ? 0.0f : __expf(sv - mx);
    ps[qr * AT_P_LD + lane] = __float2half_rn(p);
    const float l = warp_sum(p);
    if (lane == 0) {
      ml[qr * 2] = mx;
      ml[qr * 2 + 1] = l;
    }
  }
  __syncthreads();

  {
    const int ct0 = warp * 2;
    Acc acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);
#pragma unroll
    for (int kk = 0; kk < AT_KEYS / 16; ++kk) {
      HFragA fa;
      wmma::load_matrix_sync(fa, ps + kk * 16, AT_P_LD);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        HFragBr fb;
        wmma::load_matrix_sync(fb, vs + kk * 16 * AT_V_LD + (ct0 + c) * 16, AT_V_LD);
        wmma::mma_sync(acc[c], fa, fb, acc[c]);
      }
    }
    float *po = a.part_o + part_base * HEAD_DIM;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      wmma::store_matrix_sync(po + (ct0 + c) * 16, acc[c], HEAD_DIM, wmma::mem_row_major);
    }
  }
}

template <int GQA_N>
__global__ void __launch_bounds__(AT_MERGE_THREADS) block_attn_multi_merge_kernel(const MultiAttnArgs a) {
  constexpr int SUBGROUPS = GQA_N / AT_GQA_SUB;
  const int hg_count = a.kv_heads * SUBGROUPS;
  const int hg = blockIdx.x;
  const int qb = blockIdx.y / AT_ROWS;
  const int qr = blockIdx.y % AT_ROWS;
  const int r_global = qb * BLOCK + qr % AT_Q_TILE;
  const int d = blockIdx.z * AT_MERGE_THREADS + threadIdx.x;
  const int n_ctx = multi_attn_ctx_rows(a.slots[qb]);
  const int active_splits = min(a.splits, (n_ctx + BLOCK + AT_KEYS - 1) / AT_KEYS);
  const size_t group_rows = (size_t)a.n_slots * hg_count * AT_ROWS;
  const size_t base_row = (size_t)(qb * hg_count + hg) * AT_ROWS + qr;
  float m = -INFINITY;
  for (int s = 0; s < active_splits; ++s) {
    m = fmaxf(m, a.part_ml[(s * group_rows + base_row) * 2]);
  }
  float l = 0.0f;
  float o = 0.0f;
  for (int s = 0; s < active_splits; ++s) {
    const size_t row = s * group_rows + base_row;
    const float ls = a.part_ml[row * 2 + 1];
    if (ls == 0.0f) {
      continue;
    }
    const float w = __expf(a.part_ml[row * 2] - m);
    l = fmaf(ls, w, l);
    o = fmaf(a.part_o[row * HEAD_DIM + d], w, o);
  }
  const int heads = a.kv_heads * GQA_N;
  const int head = hg * AT_GQA_SUB + qr / AT_Q_TILE;
  a.out[((size_t)r_global * heads + head) * HEAD_DIM + d] = __float2half_rn(l > 0.0f ? o / l : 0.0f);
}

struct PackMultiTapsArgs {
  const void *taps[TAP_COUNT];
  __half *dst;
  int32_t total_rows;
  int32_t n_slots;
  int32_t dt[TAP_COUNT];
  int32_t src_offsets[MAX_MULTI_SLOTS];
  int32_t dst_offsets[MAX_MULTI_SLOTS];
  int32_t rows[MAX_MULTI_SLOTS];
  int32_t col_start;
  int32_t col_len;
  int32_t pad;
};

template <int H>
__global__ void __launch_bounds__(PACK_THREADS) pack_multi_taps_kernel(const PackMultiTapsArgs a) {
  constexpr int QUADS = H / 4;
  const size_t idx = (size_t)blockIdx.x * PACK_THREADS + threadIdx.x;
  const size_t col_quads = static_cast<size_t>(a.col_len / 4);
  if (idx >= (size_t)a.total_rows * col_quads) {
    return;
  }
  const int dst_row = static_cast<int>(idx / col_quads);
  const size_t local_q = idx % col_quads;
  int dst_off_s = a.dst_offsets[0];
  int rows_s = a.rows[0];
  int src_off_s = a.src_offsets[0];
#pragma unroll
  for (int i = 1; i < MAX_MULTI_SLOTS; ++i) {
    if (i < a.n_slots && dst_row >= a.dst_offsets[i]) {
      dst_off_s = a.dst_offsets[i];
      rows_s = a.rows[i];
      src_off_s = a.src_offsets[i];
    }
  }
  const int local_row = dst_row - dst_off_s;
  if (local_row >= rows_s) {
    return;
  }
  const size_t global_q = static_cast<size_t>(a.col_start / 4) + local_q;
  const int tap = static_cast<int>(global_q / QUADS);
  const int ch = static_cast<int>(global_q % QUADS) * 4;
  const void *tap_ptr = a.taps[0];
  int32_t tap_dt = a.dt[0];
#pragma unroll
  for (int t = 1; t < TAP_COUNT; ++t) {
    if (tap == t) {
      tap_ptr = a.taps[t];
      tap_dt = a.dt[t];
    }
  }
  const size_t src_off = (size_t)(src_off_s + local_row) * H + ch;
  const size_t dst_off = (size_t)dst_row * static_cast<size_t>(a.col_len) + local_q * 4;
  store4_half(a.dst + dst_off, load4(tap_ptr, src_off, tap_dt));
}

struct PackMultiEmbedsArgs {
  const void *anchors;
  const void *mask;
  float *dst;
  int32_t n_slots;
  int32_t anchor_dt;
  int32_t mask_dt;
  int32_t pad;
};

template <int H>
__global__ void __launch_bounds__(PACK_THREADS) pack_multi_block_embeds_kernel(const PackMultiEmbedsArgs a) {
  constexpr int QUADS = H / 4;
  const int idx = blockIdx.x * PACK_THREADS + threadIdx.x;
  const int slot = blockIdx.y;
  if (idx >= QUADS || slot >= a.n_slots) {
    return;
  }
  const int ch = idx * 4;
  float *dst_slot = a.dst + (size_t)(slot * BLOCK) * H;
  *reinterpret_cast<float4 *>(dst_slot + ch) = load4(a.anchors, (size_t)slot * H + ch, a.anchor_dt);
  const float4 mv = load4(a.mask, ch, a.mask_dt);
#pragma unroll
  for (int r = 1; r < BLOCK; ++r) {
    *reinterpret_cast<float4 *>(dst_slot + (size_t)r * H + ch) = mv;
  }
}

struct EmbedPackBlockArgs {
  const __half *table;
  const uint32_t *anchor_ids;
  const void *mask;
  float *dst;
  uint32_t vocab;
  int32_t n_slots;
  int32_t mask_dt;
  int32_t pad;
};

template <int H>
__global__ void __launch_bounds__(PACK_THREADS) embed_and_pack_block_kernel(const EmbedPackBlockArgs a) {
  constexpr int QUADS = H / 4;
  const int slot = blockIdx.x;
  if (slot >= a.n_slots) {
    return;
  }
  uint32_t tok = a.anchor_ids[slot];
  if (tok >= a.vocab) {
    tok = 0u;
  }
  float *dst_slot = a.dst + (size_t)(slot * BLOCK) * H;
  for (int idx = threadIdx.x; idx < QUADS; idx += PACK_THREADS) {
    const int ch = idx * 4;
    *reinterpret_cast<float4 *>(dst_slot + ch) = load4(a.table, (size_t)tok * H + ch, DT_F16);
    const float4 mv = load4(a.mask, ch, a.mask_dt);
#pragma unroll
    for (int r = 1; r < BLOCK; ++r) {
      *reinterpret_cast<float4 *>(dst_slot + (size_t)r * H + ch) = mv;
    }
  }
}

} // namespace

extern "C" int32_t mistralrs_glm5_drafter_dyn_conv_h(const ConvArgs *a, int32_t hidden, cudaStream_t stream) {
  if (a->rows < 1 || a->side < 0 || a->side > 1) {
    return cudaErrorInvalidValue;
  }
  if (hidden == HIDDEN) {
    const int blocks = (a->rows * (HIDDEN / 4) + CONV_THREADS - 1) / CONV_THREADS;
    dyn_conv_kernel<HIDDEN><<<blocks, CONV_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (hidden == HIDDEN_2560) {
    const int blocks = (a->rows * (HIDDEN_2560 / 4) + CONV_THREADS - 1) / CONV_THREADS;
    dyn_conv_kernel<HIDDEN_2560><<<blocks, CONV_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (hidden == HIDDEN_2048) {
    const int blocks = (a->rows * (HIDDEN_2048 / 4) + CONV_THREADS - 1) / CONV_THREADS;
    dyn_conv_kernel<HIDDEN_2048><<<blocks, CONV_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}

extern "C" int32_t mistralrs_glm5_drafter_dyn_conv(const ConvArgs *a, cudaStream_t stream) {
  return mistralrs_glm5_drafter_dyn_conv_h(a, HIDDEN, stream);
}

extern "C" int32_t mistralrs_glm5_drafter_rms_norm(const NormArgs *a, int32_t rows, cudaStream_t stream) {
  if (rows < 1 || a->n < 1) {
    return cudaErrorInvalidValue;
  }
  rms_norm_kernel<<<rows, NORM_THREADS, 0, stream>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_drafter_conv_add_rms_norm_h(const ConvAddNormArgs *a,
                                                              int32_t hidden,
                                                              cudaStream_t stream) {
  if (a->rows < 1) {
    return cudaErrorInvalidValue;
  }
  if (hidden == HIDDEN) {
    dyn_conv_add_rms_norm_kernel<HIDDEN, NORM_THREADS><<<a->rows, NORM_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (hidden == HIDDEN_2560) {
    dyn_conv_add_rms_norm_kernel<HIDDEN_2560, NORM_THREADS_2560><<<a->rows, NORM_THREADS_2560, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (hidden == HIDDEN_2048) {
    dyn_conv_add_rms_norm_kernel<HIDDEN_2048, NORM_THREADS><<<a->rows, NORM_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}

extern "C" int32_t mistralrs_glm5_drafter_conv_add_rms_norm(const ConvAddNormArgs *a, cudaStream_t stream) {
  return mistralrs_glm5_drafter_conv_add_rms_norm_h(a, HIDDEN, stream);
}

extern "C" int32_t mistralrs_glm5_drafter_qk_norm_rope_theta(const QkArgs *a, int32_t rope_mode, cudaStream_t stream) {
  if (a->rows < 1 || a->heads < 1 || a->x_stride < a->heads * HEAD_DIM ||
      (a->out_v != nullptr && a->v_stride < a->heads * HEAD_DIM)) {
    return cudaErrorInvalidValue;
  }
  const int blocks = (a->rows * a->heads + QK_WARPS - 1) / QK_WARPS;
  if (rope_mode == ROPE_THETA_1E4) {
    qk_norm_rope_kernel<ROPE_THETA_1E4><<<blocks, QK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (rope_mode == ROPE_THETA_1E7) {
    qk_norm_rope_kernel<ROPE_THETA_1E7><<<blocks, QK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}

extern "C" int32_t mistralrs_glm5_drafter_qk_norm_rope(const QkArgs *a, cudaStream_t stream) {
  return mistralrs_glm5_drafter_qk_norm_rope_theta(a, ROPE_THETA_1E4, stream);
}

extern "C" int32_t mistralrs_glm5_drafter_qk_norm_rope_multi_theta(const QkMultiArgs *a,
                                                                   int32_t rope_mode,
                                                                   cudaStream_t stream) {
  if (a->total_rows < 1 || a->heads < 1 || a->ring_cap < 1 || a->n_slots < 1 || a->n_slots > MAX_MULTI_SLOTS ||
      a->x_stride < a->heads * HEAD_DIM || (a->v != nullptr && a->v_stride < a->heads * HEAD_DIM)) {
    return cudaErrorInvalidValue;
  }
  const int blocks = (a->total_rows * a->heads + QK_WARPS - 1) / QK_WARPS;
  if (rope_mode == ROPE_THETA_1E4) {
    qk_norm_rope_multi_kernel<ROPE_THETA_1E4><<<blocks, QK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (rope_mode == ROPE_THETA_1E7) {
    qk_norm_rope_multi_kernel<ROPE_THETA_1E7><<<blocks, QK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}

extern "C" int32_t mistralrs_glm5_drafter_qk_norm_rope_multi(const QkMultiArgs *a, cudaStream_t stream) {
  return mistralrs_glm5_drafter_qk_norm_rope_multi_theta(a, ROPE_THETA_1E4, stream);
}

extern "C" int32_t mistralrs_glm5_drafter_qkv_split_theta(const QkvSplitArgs *a,
                                                          int32_t rope_mode,
                                                          cudaStream_t stream) {
  if (a->rows < 1 || a->q_heads < 1 || a->kv_heads < 1) {
    return cudaErrorInvalidValue;
  }
  const int total_heads = a->q_heads + 2 * a->kv_heads;
  const int blocks = (a->rows * total_heads + QK_WARPS - 1) / QK_WARPS;
  if (rope_mode == ROPE_THETA_1E4) {
    qkv_split_kernel<ROPE_THETA_1E4><<<blocks, QK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (rope_mode == ROPE_THETA_1E7) {
    qkv_split_kernel<ROPE_THETA_1E7><<<blocks, QK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}

extern "C" int32_t mistralrs_glm5_drafter_qkv_split(const QkvSplitArgs *a, cudaStream_t stream) {
  return mistralrs_glm5_drafter_qkv_split_theta(a, ROPE_THETA_1E4, stream);
}

extern "C" int32_t mistralrs_glm5_drafter_qkv_split_multi_theta(const QkvSplitMultiArgs *a,
                                                                int32_t rope_mode,
                                                                cudaStream_t stream) {
  if (a->n_slots < 1 || a->n_slots > MAX_MULTI_SLOTS || a->q_heads < 1 || a->kv_heads < 1) {
    return cudaErrorInvalidValue;
  }
  const int total_rows = a->n_slots * BLOCK;
  const int total_heads = a->q_heads + 2 * a->kv_heads;
  const int blocks = (total_rows * total_heads + QK_WARPS - 1) / QK_WARPS;
  if (rope_mode == ROPE_THETA_1E4) {
    qkv_split_multi_kernel<ROPE_THETA_1E4><<<blocks, QK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (rope_mode == ROPE_THETA_1E7) {
    qkv_split_multi_kernel<ROPE_THETA_1E7><<<blocks, QK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}

extern "C" int32_t mistralrs_glm5_drafter_qkv_split_multi(const QkvSplitMultiArgs *a, cudaStream_t stream) {
  return mistralrs_glm5_drafter_qkv_split_multi_theta(a, ROPE_THETA_1E4, stream);
}

extern "C" int32_t mistralrs_glm5_drafter_w8_quantize(const QuantArgs *a, cudaStream_t stream) {
  if (a->n < 1 || a->n % LIN_W8_N_ALIGN != 0 || a->k < 1 || a->k % W8_GROUP != 0) {
    return cudaErrorInvalidValue;
  }
  const size_t groups = (size_t)a->n * (a->k / W8_GROUP);
  const size_t blocks = (groups + QUANT_WARPS - 1) / QUANT_WARPS;
  w8_quantize_kernel<<<static_cast<unsigned int>(blocks), QUANT_THREADS, 0, stream>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_drafter_w4_quantize(const QuantW4Args *a, cudaStream_t stream) {
  if (a->n < 1 || a->n % LIN_CTA_N != 0 || a->k < 1 || a->k % W4_GROUP != 0) {
    return cudaErrorInvalidValue;
  }
  const size_t groups = (size_t)a->n * (a->k / W4_GROUP);
  const size_t blocks = (groups + QUANT_WARPS - 1) / QUANT_WARPS;
  w4_quantize_kernel<<<static_cast<unsigned int>(blocks), QUANT_THREADS, 0, stream>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_drafter_linear_m8_w4(const LinArgs *a, cudaStream_t stream) {
  if (a->m < 1 || a->m > LIN_MAX_M || a->n < 1 || a->n % LIN_W8_N_ALIGN != 0 || a->k < 1 || a->k % W4_GROUP != 0 ||
      a->scales == nullptr || a->splits < 1 || a->steps_per_split * a->splits < a->k / W4_GROUP ||
      (a->splits > 1 && a->part == nullptr)) {
    return cudaErrorInvalidValue;
  }
  LinArgs b = *a;
  if (a->splits == 1) {
    b.part = nullptr;
  }
  const dim3 grid(a->n / LIN_CTA_N, a->splits);
  const int mt = (b.m + LIN_M_TILE - 1) / LIN_M_TILE;
  switch (mt) {
    case 1: linear_tc_w4_kernel<1><<<grid, LIN_THREADS, 0, stream>>>(b); break;
    case 2: linear_tc_w4_kernel<2><<<grid, LIN_THREADS, 0, stream>>>(b); break;
    case 3: linear_tc_w4_kernel<3><<<grid, LIN_THREADS, 0, stream>>>(b); break;
    case 4: linear_tc_w4_kernel<4><<<grid, LIN_THREADS, 0, stream>>>(b); break;
    case 5: linear_tc_w4_kernel<5><<<grid, LIN_THREADS, 0, stream>>>(b); break;
    case 6: linear_tc_w4_kernel<6><<<grid, LIN_THREADS, 0, stream>>>(b); break;
    case 7: linear_tc_w4_kernel<7><<<grid, LIN_THREADS, 0, stream>>>(b); break;
    default: linear_tc_w4_kernel<8><<<grid, LIN_THREADS, 0, stream>>>(b); break;
  }
  if (b.splits > 1) {
    const int total = b.m * b.n;
    const int blocks = (total + LIN_SPLITK_THREADS - 1) / LIN_SPLITK_THREADS;
    linear_splitk_reduce_kernel<<<blocks, LIN_SPLITK_THREADS, 0, stream>>>(b);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_drafter_linear_m8(const LinArgs *a, cudaStream_t stream) {
  const int k_align = a->scales != nullptr ? W8_GROUP : LIN_K;
  if (a->m < 1 || a->m > LIN_MAX_M || a->n < 1 || a->n % LIN_W8_N_ALIGN != 0 || a->k < 1 || a->k % k_align != 0 ||
      a->splits < 1 || a->steps_per_split * a->splits < a->k / LIN_K || (a->splits > 1 && a->part == nullptr)) {
    return cudaErrorInvalidValue;
  }
  LinArgs b = *a;
  if (a->splits == 1) {
    b.part = nullptr;
  }
  const dim3 grid(a->n / LIN_CTA_N, a->splits);
  const int mt = (b.m + LIN_M_TILE - 1) / LIN_M_TILE;
  if (b.scales != nullptr) {
    switch (mt) {
      case 1: linear_tc_kernel<true, 1><<<grid, LIN_THREADS, 0, stream>>>(b); break;
      case 2: linear_tc_kernel<true, 2><<<grid, LIN_THREADS, 0, stream>>>(b); break;
      case 3: linear_tc_kernel<true, 3><<<grid, LIN_THREADS, 0, stream>>>(b); break;
      case 4: linear_tc_kernel<true, 4><<<grid, LIN_THREADS, 0, stream>>>(b); break;
      case 5: linear_tc_kernel<true, 5><<<grid, LIN_THREADS, 0, stream>>>(b); break;
      case 6: linear_tc_kernel<true, 6><<<grid, LIN_THREADS, 0, stream>>>(b); break;
      case 7: linear_tc_kernel<true, 7><<<grid, LIN_THREADS, 0, stream>>>(b); break;
      default: linear_tc_kernel<true, 8><<<grid, LIN_THREADS, 0, stream>>>(b); break;
    }
  } else {
    switch (mt) {
      case 1: linear_tc_kernel<false, 1><<<grid, LIN_THREADS, 0, stream>>>(b); break;
      case 2: linear_tc_kernel<false, 2><<<grid, LIN_THREADS, 0, stream>>>(b); break;
      case 3: linear_tc_kernel<false, 3><<<grid, LIN_THREADS, 0, stream>>>(b); break;
      case 4: linear_tc_kernel<false, 4><<<grid, LIN_THREADS, 0, stream>>>(b); break;
      case 5: linear_tc_kernel<false, 5><<<grid, LIN_THREADS, 0, stream>>>(b); break;
      case 6: linear_tc_kernel<false, 6><<<grid, LIN_THREADS, 0, stream>>>(b); break;
      case 7: linear_tc_kernel<false, 7><<<grid, LIN_THREADS, 0, stream>>>(b); break;
      default: linear_tc_kernel<false, 8><<<grid, LIN_THREADS, 0, stream>>>(b); break;
    }
  }
  if (b.splits > 1) {
    const int total = b.m * b.n;
    const int blocks = (total + LIN_SPLITK_THREADS - 1) / LIN_SPLITK_THREADS;
    linear_splitk_reduce_kernel<<<blocks, LIN_SPLITK_THREADS, 0, stream>>>(b);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_drafter_swiglu_scaled(const GluArgs *a, int32_t rows, cudaStream_t stream) {
  if (rows < 1 || a->inter < 1) {
    return cudaErrorInvalidValue;
  }
  swiglu_scaled_kernel<<<rows, GLU_THREADS, 0, stream>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_drafter_topk16(const TopkArgs *a, int32_t rows, cudaStream_t stream) {
  if (rows < 1 || a->vocab < TOPK || a->chunks != (a->vocab + TK_CHUNK - 1) / TK_CHUNK) {
    return cudaErrorInvalidValue;
  }
  topk_partial_kernel<<<dim3(a->chunks, rows), TK_THREADS, 0, stream>>>(*a);
  topk_merge_kernel<<<rows, TK_THREADS, 0, stream>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_drafter_selector(const SelectorArgs *a, int32_t walk, cudaStream_t stream) {
  selector_lattice_kernel<<<SEL_STEPS, SEL_THREADS, 0, stream>>>(*a);
  if (walk != 0) {
    selector_walk_kernel<<<1, WARP, 0, stream>>>(*a);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_drafter_block_attn_gqa(const AttnArgs *a, int32_t gqa, cudaStream_t stream) {
  if (a->cap < 1 || a->kv_heads < 1 || a->q_rows < 1 || a->q_rows > LIN_MAX_M ||
      a->splits != (std::min(a->cap, WINDOW - 1) + a->q_rows + AT_KEYS - 1) / AT_KEYS) {
    return cudaErrorInvalidValue;
  }
  const int q_blocks = (a->q_rows + AT_Q_TILE - 1) / AT_Q_TILE;
  if (gqa == GQA) {
    const int hg_count = a->kv_heads * (GQA / AT_GQA_SUB);
    block_attn_kernel<GQA><<<dim3(a->splits, hg_count, q_blocks), AT_THREADS, 0, stream>>>(*a);
    block_attn_merge_kernel<GQA><<<dim3(hg_count, q_blocks * AT_ROWS, HEAD_DIM / AT_MERGE_THREADS), AT_MERGE_THREADS, 0,
                                   stream>>>(*a);
    return cudaGetLastError();
  }
  if (gqa == GQA_8) {
    const int hg_count = a->kv_heads * (GQA_8 / AT_GQA_SUB);
    block_attn_kernel<GQA_8><<<dim3(a->splits, hg_count, q_blocks), AT_THREADS, 0, stream>>>(*a);
    block_attn_merge_kernel<GQA_8><<<dim3(hg_count, q_blocks * AT_ROWS, HEAD_DIM / AT_MERGE_THREADS), AT_MERGE_THREADS,
                                     0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (gqa == GQA_2) {
    const int hg_count = a->kv_heads * (GQA_2 / AT_GQA_SUB);
    block_attn_kernel<GQA_2><<<dim3(a->splits, hg_count, q_blocks), AT_THREADS, 0, stream>>>(*a);
    block_attn_merge_kernel<GQA_2><<<dim3(hg_count, q_blocks * AT_ROWS, HEAD_DIM / AT_MERGE_THREADS), AT_MERGE_THREADS,
                                     0, stream>>>(*a);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}

extern "C" int32_t mistralrs_glm5_drafter_block_attn(const AttnArgs *a, cudaStream_t stream) {
  return mistralrs_glm5_drafter_block_attn_gqa(a, GQA, stream);
}

extern "C" int32_t mistralrs_glm5_drafter_block_attn_multi_gqa(const MultiAttnArgs *a,
                                                               int32_t gqa,
                                                               cudaStream_t stream) {
  if (a->n_slots < 1 || a->n_slots > MAX_MULTI_SLOTS || a->kv_heads < 1 || a->splits < 1) {
    return cudaErrorInvalidValue;
  }
  for (int i = 0; i < a->n_slots; ++i) {
    if (a->slots[i].cap < 1) {
      return cudaErrorInvalidValue;
    }
  }
  if (gqa == GQA) {
    const int hg_count = a->kv_heads * (GQA / AT_GQA_SUB);
    block_attn_multi_kernel<GQA><<<dim3(a->splits, hg_count, a->n_slots), AT_THREADS, 0, stream>>>(*a);
    block_attn_multi_merge_kernel<GQA><<<dim3(hg_count, a->n_slots * AT_ROWS, HEAD_DIM / AT_MERGE_THREADS),
                                         AT_MERGE_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (gqa == GQA_8) {
    const int hg_count = a->kv_heads * (GQA_8 / AT_GQA_SUB);
    block_attn_multi_kernel<GQA_8><<<dim3(a->splits, hg_count, a->n_slots), AT_THREADS, 0, stream>>>(*a);
    block_attn_multi_merge_kernel<GQA_8><<<dim3(hg_count, a->n_slots * AT_ROWS, HEAD_DIM / AT_MERGE_THREADS),
                                           AT_MERGE_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (gqa == GQA_2) {
    const int hg_count = a->kv_heads * (GQA_2 / AT_GQA_SUB);
    block_attn_multi_kernel<GQA_2><<<dim3(a->splits, hg_count, a->n_slots), AT_THREADS, 0, stream>>>(*a);
    block_attn_multi_merge_kernel<GQA_2><<<dim3(hg_count, a->n_slots * AT_ROWS, HEAD_DIM / AT_MERGE_THREADS),
                                           AT_MERGE_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}

extern "C" int32_t mistralrs_glm5_drafter_block_attn_multi(const MultiAttnArgs *a, cudaStream_t stream) {
  return mistralrs_glm5_drafter_block_attn_multi_gqa(a, GQA, stream);
}

extern "C" int32_t mistralrs_glm5_drafter_pack_taps_h(const PackTapsArgs *a, int32_t hidden, cudaStream_t stream) {
  if (hidden != HIDDEN && hidden != HIDDEN_2560 && hidden != HIDDEN_2048) {
    return cudaErrorInvalidValue;
  }
  const int32_t full_cols = TAP_COUNT * hidden;
  if (a->rows < 1 || a->row_offset < 0 || a->col_start < 0 || a->col_len < 4 || a->col_start % 4 != 0 ||
      a->col_len % 4 != 0 || a->col_len > full_cols || a->col_start > full_cols - a->col_len) {
    return cudaErrorInvalidValue;
  }
  const size_t quads = (size_t)a->rows * static_cast<size_t>(a->col_len / 4);
  const size_t blocks = (quads + PACK_THREADS - 1) / PACK_THREADS;
  if (hidden == HIDDEN) {
    pack_taps_kernel<HIDDEN><<<static_cast<unsigned int>(blocks), PACK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (hidden == HIDDEN_2560) {
    pack_taps_kernel<HIDDEN_2560><<<static_cast<unsigned int>(blocks), PACK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  pack_taps_kernel<HIDDEN_2048><<<static_cast<unsigned int>(blocks), PACK_THREADS, 0, stream>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_drafter_pack_taps(const PackTapsArgs *a, cudaStream_t stream) {
  return mistralrs_glm5_drafter_pack_taps_h(a, HIDDEN, stream);
}

extern "C" int32_t mistralrs_glm5_drafter_pack_multi_taps_h(const PackMultiTapsArgs *a,
                                                            int32_t hidden,
                                                            cudaStream_t stream) {
  if (hidden != HIDDEN && hidden != HIDDEN_2560 && hidden != HIDDEN_2048) {
    return cudaErrorInvalidValue;
  }
  const int32_t full_cols = TAP_COUNT * hidden;
  if (a->total_rows < 1 || a->n_slots < 1 || a->n_slots > MAX_MULTI_SLOTS || a->col_start < 0 || a->col_len < 4 ||
      a->col_start % 4 != 0 || a->col_len % 4 != 0 || a->col_len > full_cols ||
      a->col_start > full_cols - a->col_len) {
    return cudaErrorInvalidValue;
  }
  const size_t quads = (size_t)a->total_rows * static_cast<size_t>(a->col_len / 4);
  const size_t blocks = (quads + PACK_THREADS - 1) / PACK_THREADS;
  if (hidden == HIDDEN) {
    pack_multi_taps_kernel<HIDDEN><<<static_cast<unsigned int>(blocks), PACK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (hidden == HIDDEN_2560) {
    pack_multi_taps_kernel<HIDDEN_2560><<<static_cast<unsigned int>(blocks), PACK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  pack_multi_taps_kernel<HIDDEN_2048><<<static_cast<unsigned int>(blocks), PACK_THREADS, 0, stream>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_drafter_pack_multi_taps(const PackMultiTapsArgs *a, cudaStream_t stream) {
  return mistralrs_glm5_drafter_pack_multi_taps_h(a, HIDDEN, stream);
}

extern "C" int32_t mistralrs_glm5_drafter_pack_embeds_h(const PackEmbedsArgs *a,
                                                        int32_t hidden,
                                                        cudaStream_t stream) {
  if (hidden == HIDDEN) {
    const int blocks = ((HIDDEN / 4) + PACK_THREADS - 1) / PACK_THREADS;
    pack_block_embeds_kernel<HIDDEN><<<blocks, PACK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (hidden == HIDDEN_2560) {
    const int blocks = ((HIDDEN_2560 / 4) + PACK_THREADS - 1) / PACK_THREADS;
    pack_block_embeds_kernel<HIDDEN_2560><<<blocks, PACK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (hidden == HIDDEN_2048) {
    const int blocks = ((HIDDEN_2048 / 4) + PACK_THREADS - 1) / PACK_THREADS;
    pack_block_embeds_kernel<HIDDEN_2048><<<blocks, PACK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}

extern "C" int32_t mistralrs_glm5_drafter_pack_embeds(const PackEmbedsArgs *a, cudaStream_t stream) {
  return mistralrs_glm5_drafter_pack_embeds_h(a, HIDDEN, stream);
}

extern "C" int32_t mistralrs_glm5_drafter_pack_multi_embeds_h(const PackMultiEmbedsArgs *a,
                                                              int32_t hidden,
                                                              cudaStream_t stream) {
  if (a->n_slots < 1 || a->n_slots > MAX_MULTI_SLOTS) {
    return cudaErrorInvalidValue;
  }
  if (hidden == HIDDEN) {
    const int blocks = ((HIDDEN / 4) + PACK_THREADS - 1) / PACK_THREADS;
    pack_multi_block_embeds_kernel<HIDDEN><<<dim3(blocks, a->n_slots), PACK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (hidden == HIDDEN_2560) {
    const int blocks = ((HIDDEN_2560 / 4) + PACK_THREADS - 1) / PACK_THREADS;
    pack_multi_block_embeds_kernel<HIDDEN_2560><<<dim3(blocks, a->n_slots), PACK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (hidden == HIDDEN_2048) {
    const int blocks = ((HIDDEN_2048 / 4) + PACK_THREADS - 1) / PACK_THREADS;
    pack_multi_block_embeds_kernel<HIDDEN_2048><<<dim3(blocks, a->n_slots), PACK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}

extern "C" int32_t mistralrs_glm5_drafter_pack_multi_embeds(const PackMultiEmbedsArgs *a, cudaStream_t stream) {
  return mistralrs_glm5_drafter_pack_multi_embeds_h(a, HIDDEN, stream);
}

extern "C" int32_t mistralrs_glm5_drafter_embed_pack_h(const EmbedPackBlockArgs *a,
                                                       int32_t hidden,
                                                       cudaStream_t stream) {
  if (a->n_slots < 1 || a->n_slots > MAX_MULTI_SLOTS || a->vocab == 0u) {
    return cudaErrorInvalidValue;
  }
  if (hidden == HIDDEN) {
    embed_and_pack_block_kernel<HIDDEN><<<a->n_slots, PACK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (hidden == HIDDEN_2560) {
    embed_and_pack_block_kernel<HIDDEN_2560><<<a->n_slots, PACK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  if (hidden == HIDDEN_2048) {
    embed_and_pack_block_kernel<HIDDEN_2048><<<a->n_slots, PACK_THREADS, 0, stream>>>(*a);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}
