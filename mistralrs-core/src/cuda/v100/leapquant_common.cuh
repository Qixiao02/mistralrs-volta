#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

static constexpr int LEAPQUANT_RANK = 4;
static constexpr int LEAPQUANT_FLUSH_WIN = 16;
static constexpr int LEAPQUANT_RING_CAP = 32;
static constexpr float LEAPQUANT_QMAX = 127.0f;
static constexpr float LEAPQUANT_INV_QMAX = 1.0f / 127.0f;
static constexpr float LEAPQUANT_EPS = 1e-12f;

static constexpr uint32_t LEAPQUANT_MAGIC_XOR = 0x80808080u;
static constexpr uint32_t LEAPQUANT_H2_EXP = 0x64646464u;
static constexpr uint32_t LEAPQUANT_F32_EXP = 0x4B000000u;
static constexpr float LEAPQUANT_H2_BIAS = 1152.0f;
static constexpr float LEAPQUANT_F32_BIAS = 8388736.0f;
static constexpr float LEAPQUANT_RNE_MAGIC = 12582912.0f;

// Exact register-only signed int8x4 -> two half2 vectors without cvt instructions on SM70.
__device__ __forceinline__ void leapquant_i8x4_to_half2x2(
    uint32_t packed_i8x4,
    half2 &out_lo,
    half2 &out_hi
) {
    const uint32_t wa = packed_i8x4 ^ LEAPQUANT_MAGIC_XOR;
    const uint32_t raw_lo = __byte_perm(wa, LEAPQUANT_H2_EXP, 0x4140u);
    const uint32_t raw_hi = __byte_perm(wa, LEAPQUANT_H2_EXP, 0x4342u);
    const half2 bias = __float2half2_rn(LEAPQUANT_H2_BIAS);
    out_lo = __hsub2(*reinterpret_cast<const half2 *>(&raw_lo), bias);
    out_hi = __hsub2(*reinterpret_cast<const half2 *>(&raw_hi), bias);
}

// Exact signed int8 byte extraction -> float32 without cvt instructions.
__device__ __forceinline__ float leapquant_xored_byte_to_f32(uint32_t xored_i8x4, int byte_idx) {
    const uint32_t raw = __byte_perm(
        xored_i8x4,
        LEAPQUANT_F32_EXP,
        0x7650u + static_cast<uint32_t>(byte_idx)
    );
    return __uint_as_float(raw) - LEAPQUANT_F32_BIAS;
}

// Exact IEEE-754 round-to-nearest-even float32x4 -> packed int8x4 in [-127, 127].
__device__ __forceinline__ uint32_t leapquant_f32x4_to_i8x4(
    float x0,
    float x1,
    float x2,
    float x3
) {
    const float c0 = fminf(fmaxf(x0, -LEAPQUANT_QMAX), LEAPQUANT_QMAX) + LEAPQUANT_RNE_MAGIC;
    const float c1 = fminf(fmaxf(x1, -LEAPQUANT_QMAX), LEAPQUANT_QMAX) + LEAPQUANT_RNE_MAGIC;
    const float c2 = fminf(fmaxf(x2, -LEAPQUANT_QMAX), LEAPQUANT_QMAX) + LEAPQUANT_RNE_MAGIC;
    const float c3 = fminf(fmaxf(x3, -LEAPQUANT_QMAX), LEAPQUANT_QMAX) + LEAPQUANT_RNE_MAGIC;
    const uint32_t p01 = __byte_perm(__float_as_uint(c0), __float_as_uint(c1), 0x0040u);
    const uint32_t p23 = __byte_perm(__float_as_uint(c2), __float_as_uint(c3), 0x0040u);
    return __byte_perm(p01, p23, 0x5410u);
}

// Deterministic pseudo-random start matrix Q0[v, r] matching host reference without global reads.
__device__ __forceinline__ float leapquant_q0_elem(int v, int r) {
    uint32_t x = static_cast<uint32_t>(v * 4 + r) * 0x9E3779B9u + 0x7F4A7C15u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    x ^= (x >> 16);
    return static_cast<float>(static_cast<int32_t>(x >> 8)) * (1.0f / 8388608.0f) - 1.0f;
}

__device__ __forceinline__ float leapquant_warp_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float leapquant_warp_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}
