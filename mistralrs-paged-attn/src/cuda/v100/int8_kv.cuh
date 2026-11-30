#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace mistralrs_int8_kv {
constexpr int HEAD_DIM = 256;
constexpr int GROUP_SIZE = 64;
constexpr int BLOCK_SIZE = 32;
constexpr int ROW_BYTES = 264;
constexpr int PARTITION_SIZE = 512;
constexpr int GROUPS = HEAD_DIM / GROUP_SIZE;
constexpr int SCALE_OFFSET = HEAD_DIM;
constexpr float QUANT_MAX = 127.0f;
constexpr float MIN_SCALE = 0x1p-24f;
constexpr float F16_MAX = 65504.0f;

static_assert(ROW_BYTES == HEAD_DIM + GROUPS * sizeof(__half));
static_assert(ROW_BYTES % alignof(__half) == 0);

__device__ __forceinline__ const uint8_t *row(const uint8_t *cache,
                                            int page, int head, int token,
                                            int heads) {
  return cache + ((int64_t)page * heads * BLOCK_SIZE +
                  head * BLOCK_SIZE + token) * ROW_BYTES;
}

__device__ __forceinline__ __half load(const uint8_t *packed, int dim) {
  const __half scale = __ldg(reinterpret_cast<const __half *>(
      packed + SCALE_OFFSET) + dim / GROUP_SIZE);
  const int value = (int)__ldg(reinterpret_cast<const int8_t *>(packed) + dim);
  const float decoded = (float)value * __half2float(scale);
  return __float2half_rn(fminf(F16_MAX, fmaxf(-F16_MAX, decoded)));
}
}
