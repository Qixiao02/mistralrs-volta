// Rounding helpers of the DeepSeek-V4.1 fast attention kernels: the FP8 and FP4 round trips and the RoPE pair rotation. Shared by
// dsv41_idx.cu (the finish kernels) and dsv41_attn.cu (the decode kernels that fold a finish step into their own epilogue), so
// both produce the same bits. Every rounding is an explicit intrinsic, independent of --use_fast_math. Not under src/cuda: a header
// there would recompile every core kernel.
#pragma once

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace dsv41_num {

constexpr uint32_t FULL_MASK = 0xffffffffu;
constexpr float FP8_MAX = 448.0f;
constexpr float FP4_MAX = 6.0f;
constexpr float INV_FP8_MAX = 1.0f / 448.0f;
constexpr float INV_FP4_MAX = 1.0f / 6.0f;
constexpr float FP8_AMAX_FLOOR = 1e-4f;
// 6 * 2^-126 and 6 * 2^-9: the floors of the e8m0 and the e4m3 scale variants.
constexpr float FP4_E8M0_AMAX_FLOOR = 0x1.8p-124f;
constexpr float FP4_E4M3_AMAX_FLOOR = 0x1.8p-7f;
constexpr int E4M3_MIN_NORMAL_EXP = -6;
constexpr int E4M3_MANTISSA_BITS = 3;
constexpr int E4M3_EXP_BIAS = 7;
constexpr int F32_EXP_BIAS = 127;
constexpr int F32_MANTISSA_BITS = 23;
constexpr uint32_t F32_MANTISSA_MASK = 0x7fffffu;
constexpr uint32_t F32_INF_BITS = 0x7f800000u;

__device__ __forceinline__ float pos_inf() { return __uint_as_float(F32_INF_BITS); }

__device__ __forceinline__ float pow2f(int e) {
  return __uint_as_float(static_cast<uint32_t>(e + F32_EXP_BIAS) << F32_MANTISSA_BITS);
}

// ceil(log2(t)) from the float bits, as the reference's fast_log2_ceil.
__device__ __forceinline__ int ceil_log2_bits(float t) {
  const uint32_t bits = __float_as_uint(t);
  return static_cast<int>((bits >> F32_MANTISSA_BITS) & 0xffu) - F32_EXP_BIAS +
         ((bits & F32_MANTISSA_MASK) != 0u ? 1 : 0);
}

// a in [0, 448], nearest e4m3 value, ties to the even mantissa.
__device__ __forceinline__ float e4m3_round_abs(float a) {
  int e = static_cast<int>(__float_as_uint(a) >> F32_MANTISSA_BITS) - F32_EXP_BIAS;
  e = max(e, E4M3_MIN_NORMAL_EXP);
  const int step_exp = e - E4M3_MANTISSA_BITS;
  const float q = rintf(__fmul_rn(a, pow2f(-step_exp)));
  return __fmul_rn(q, pow2f(step_exp));
}

// a in [0, 6], nearest e2m1 value {0, .5, 1, 1.5, 2, 3, 4, 6}, ties to the even code.
__device__ __forceinline__ float e2m1_round_abs(float a) {
  const float up = a < 2.0f ? 2.0f : (a < 4.0f ? 1.0f : 0.5f);
  const float step = a < 2.0f ? 0.5f : (a < 4.0f ? 1.0f : 2.0f);
  return __fmul_rn(rintf(__fmul_rn(a, up)), step);
}

template <int GROUP_THREADS>
__device__ __forceinline__ float group_max(float v) {
#pragma unroll
  for (int o = 1; o < GROUP_THREADS; o <<= 1) {
    v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, o));
  }
  return v;
}

// FP8 round trip of the N values each of the group's threads holds (32 channels per group).
template <int N, int GROUP_THREADS>
__device__ __forceinline__ void fp8_roundtrip(float (&v)[N]) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    amax = fmaxf(amax, fabsf(v[i]));
  }
  amax = fmaxf(group_max<GROUP_THREADS>(amax), FP8_AMAX_FLOOR);
  const int e = ceil_log2_bits(__fmul_rn(amax, INV_FP8_MAX));
  const float s = pow2f(e);
  const float inv_s = pow2f(-e);
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const float y = fminf(fmaxf(__fmul_rn(v[i], inv_s), -FP8_MAX), FP8_MAX);
    v[i] = copysignf(__fmul_rn(e4m3_round_abs(fabsf(y)), s), y);
  }
}

template <int N, int GROUP_THREADS>
__device__ __forceinline__ int fp4_e8m0_scale_exp(const float (&v)[N]) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    amax = fmaxf(amax, fabsf(v[i]));
  }
  amax = fmaxf(group_max<GROUP_THREADS>(amax), FP4_E8M0_AMAX_FLOOR);
  return ceil_log2_bits(__fmul_rn(amax, INV_FP4_MAX));
}

// FP4 round trip with a power-of-two (e8m0) scale; the group is whatever the caller's shuffle group covers (32 channels).
template <int N, int GROUP_THREADS>
__device__ __forceinline__ void fp4_roundtrip_e8m0(float (&v)[N]) {
  const int e = fp4_e8m0_scale_exp<N, GROUP_THREADS>(v);
  const float s = pow2f(e);
  const float inv_s = pow2f(-e);
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const float y = fminf(fmaxf(__fmul_rn(v[i], inv_s), -FP4_MAX), FP4_MAX);
    v[i] = copysignf(__fmul_rn(e2m1_round_abs(fabsf(y)), s), y);
  }
}

template <int N, int GROUP_THREADS>
__device__ __forceinline__ float fp4_e4m3_scale(const float (&v)[N]) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    amax = fmaxf(amax, fabsf(v[i]));
  }
  amax = fmaxf(group_max<GROUP_THREADS>(amax), FP4_E4M3_AMAX_FLOOR);
  return e4m3_round_abs(fminf(__fdiv_rn(amax, FP4_MAX), FP8_MAX));
}

__device__ __forceinline__ uint8_t e4m3_scale_code(float scale) {
  if (scale < pow2f(E4M3_MIN_NORMAL_EXP)) {
    const float units = pow2f(E4M3_MANTISSA_BITS - E4M3_MIN_NORMAL_EXP);
    return static_cast<uint8_t>(__float2uint_rn(__fmul_rn(scale, units)));
  }
  const uint32_t bits = __float_as_uint(scale);
  const uint32_t exp = (bits >> F32_MANTISSA_BITS) - F32_EXP_BIAS + E4M3_EXP_BIAS;
  const uint32_t mant = (bits & F32_MANTISSA_MASK) >> (F32_MANTISSA_BITS - E4M3_MANTISSA_BITS);
  return static_cast<uint8_t>((exp << E4M3_MANTISSA_BITS) | mant);
}

__device__ __forceinline__ uint16_t e2m1_code(float x) {
  const float y = fminf(fmaxf(x, -FP4_MAX), FP4_MAX);
  const float a = fabsf(y);
  const uint32_t sign = (__float_as_uint(y) >> 28) & 8u;
  const uint32_t code = a < 2.0f ? __float2uint_rn(__fmul_rn(a, 2.0f))
                                : (a < 4.0f ? __float2uint_rn(a) + 2u : __float2uint_rn(__fmul_rn(a, 0.5f)) + 4u);
  return static_cast<uint16_t>(sign | code);
}

__device__ __forceinline__ uint16_t scaled_e2m1_code(float x, float scale) {
  return e2m1_code(__fdiv_rn(x, scale));
}

__device__ __forceinline__ uint16_t decode_e2m1_half(uint32_t code, float scale) {
  constexpr uint32_t kTwiceMagnitude = 0xc8643210u;
  const float magnitude = 0.5f * ((kTwiceMagnitude >> ((code & 7u) * 4)) & 15u);
  const float sign = __uint_as_float((code & 8u) << 28);
  return __half_as_ushort(__float2half_rn(copysignf(__fmul_rn(magnitude, scale), sign)));
}

// FP4 round trip with an e4m3 scale per 16 channels (the compressed KV).
template <int N, int GROUP_THREADS>
__device__ __forceinline__ void fp4_roundtrip_e4m3(float (&v)[N]) {
  const float s = fp4_e4m3_scale<N, GROUP_THREADS>(v);
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const float y = fminf(fmaxf(__fdiv_rn(v[i], s), -FP4_MAX), FP4_MAX);
    v[i] = copysignf(__fmul_rn(e2m1_round_abs(fabsf(y)), s), y);
  }
}

// One RoPE pair from the table entry (cos, sin) of its position.
__device__ __forceinline__ void rope_pair(float &x0, float &x1, float2 cs, bool inverse) {
  const float c = cs.x;
  const float s = inverse ? -cs.y : cs.y;
  const float y0 = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
  const float y1 = __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
  x0 = y0;
  x1 = y1;
}

} // namespace dsv41_num
