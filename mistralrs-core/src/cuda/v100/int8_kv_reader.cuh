#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mistralrs_qsa_i8g64 {

constexpr int HEAD_DIM = 256;
constexpr int GROUP_SIZE = 64;
constexpr int BLOCK_SIZE = 32;
constexpr int SCALE_OFFSET = HEAD_DIM;
constexpr int GROUPS = HEAD_DIM / GROUP_SIZE;
constexpr int ROW_BYTES = HEAD_DIM + GROUPS * sizeof(__half);
constexpr int VECTOR_DIMS = 8;
constexpr int VECTOR_WORDS = VECTOR_DIMS / 2;
constexpr float F16_MAX = 65504.0f;
constexpr uint32_t I8_SIGN_FLIP = 0x80808080u;
constexpr uint32_t I8_EXPONENT_BYTES = 0x64646464u;
constexpr uint32_t I8_BIAS_HALF2 = 0x64806480u;
constexpr uint32_t I8_PERM_LO = 0x5140u;
constexpr uint32_t I8_PERM_HI = 0x7362u;
constexpr uint32_t HALF_MAGNITUDE_MASK = 0x7fffu;
// 511.75: 128 * 511.75 == 65504.0 (F16_MAX), so int8 products never overflow f16.
constexpr uint32_t UNCLAMPED_SCALE_MAX = 0x5fffu;

static_assert(ROW_BYTES == 264 && ROW_BYTES % VECTOR_DIMS == 0, "I8G64 packed row ABI");
static_assert(ROW_BYTES % alignof(uint2) == 0 && SCALE_OFFSET % alignof(__half) == 0,
              "I8G64 packed row alignment");

struct RawVec {
  uint2 qw;
  __half scale;
};

__device__ __forceinline__ const uint8_t *row(const void *cache, size_t head, int token) {
  return static_cast<const uint8_t *>(cache) + (head * BLOCK_SIZE + token) * ROW_BYTES;
}

__device__ __forceinline__ __half2 as_half2(uint32_t bits) {
  return *reinterpret_cast<const __half2 *>(&bits);
}

__device__ __forceinline__ uint32_t as_u32(__half2 v) {
  return *reinterpret_cast<const uint32_t *>(&v);
}

__device__ __forceinline__ RawVec load_raw(const uint8_t *packed, int dim) {
  return RawVec{
      __ldg(reinterpret_cast<const uint2 *>(packed + dim)),
      __ldg(reinterpret_cast<const __half *>(packed + SCALE_OFFSET) + dim / GROUP_SIZE),
  };
}

__device__ __forceinline__ uint4 unpack_i8x8_scaled(uint2 qw, __half scale_h) {
  const __half2 bias = as_half2(I8_BIAS_HALF2);
  const uint32_t ux = qw.x ^ I8_SIGN_FLIP;
  const uint32_t uy = qw.y ^ I8_SIGN_FLIP;
  const __half2 p0 = __hsub2(as_half2(__byte_perm(ux, I8_EXPONENT_BYTES, I8_PERM_LO)), bias);
  const __half2 p1 = __hsub2(as_half2(__byte_perm(ux, I8_EXPONENT_BYTES, I8_PERM_HI)), bias);
  const __half2 p2 = __hsub2(as_half2(__byte_perm(uy, I8_EXPONENT_BYTES, I8_PERM_LO)), bias);
  const __half2 p3 = __hsub2(as_half2(__byte_perm(uy, I8_EXPONENT_BYTES, I8_PERM_HI)), bias);
  const uint32_t scale_bits = __half_as_ushort(scale_h);
  if ((scale_bits & HALF_MAGNITUDE_MASK) <= UNCLAMPED_SCALE_MAX) {
    const __half2 sc = __half2half2(scale_h);
    return make_uint4(as_u32(__hmul2(p0, sc)), as_u32(__hmul2(p1, sc)),
                      as_u32(__hmul2(p2, sc)), as_u32(__hmul2(p3, sc)));
  }
  const float scale = __half2float(scale_h);
  const __half2 pairs[VECTOR_WORDS] = {p0, p1, p2, p3};
  uint32_t words[VECTOR_WORDS];
#pragma unroll
  for (int i = 0; i < VECTOR_WORDS; ++i) {
    const float2 f = __half22float2(pairs[i]);
    const float lo = fminf(F16_MAX, fmaxf(-F16_MAX, f.x * scale));
    const float hi = fminf(F16_MAX, fmaxf(-F16_MAX, f.y * scale));
    words[i] = as_u32(__floats2half2_rn(lo, hi));
  }
  return make_uint4(words[0], words[1], words[2], words[3]);
}

__device__ __forceinline__ uint4 unpack_vec(uint2 qw, __half scale_h) {
  return unpack_i8x8_scaled(qw, scale_h);
}

__device__ __forceinline__ uint4 load_vec(const uint8_t *packed, int dim) {
  const RawVec raw = load_raw(packed, dim);
  return unpack_vec(raw.qw, raw.scale);
}

} // namespace mistralrs_qsa_i8g64
