// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Q8 decode and MMA mapping adapted from 1Cat-vLLM; see THIRD_PARTY_NOTICES.md.

#include "v100_gguf_common.cuh"

namespace {
constexpr int WARPS = 4;
constexpr int ACCUMULATORS = 8;
constexpr int TILE_VALUES = 256;
constexpr int X_VECTORS_PER_WARP = 128;

__device__ __forceinline__ uint32_t word(uint4 value, int index) {
  return index == 0 ? value.x : index == 1 ? value.y : index == 2 ? value.z : value.w;
}

__device__ __forceinline__ void mma(float (&acc)[ACCUMULATORS], uint4 x, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
        "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
      : "r"(x.x), "r"(x.y), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void decode(uint4 low, uint4 high, uint32_t scale, uint32_t (&out)[16]) {
  const half2 s = *reinterpret_cast<const half2*>(&scale);
  const uint32_t bias_bits = 0x64806480u;
  const half2 bias = *reinterpret_cast<const half2*>(&bias_bits);
#pragma unroll
  for (int index = 0; index < 8; ++index) {
    const uint32_t code = word(index < 4 ? low : high, index & 3) ^ 0x80808080u;
    uint32_t a, b;
    asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(a) : "r"(code), "r"(0x64646464u));
    asm("prmt.b32 %0, %1, %2, 0x4342;" : "=r"(b) : "r"(code), "r"(0x64646464u));
    const half2 ha = __hmul2(__hsub2(*reinterpret_cast<half2*>(&a), bias), s);
    const half2 hb = __hmul2(__hsub2(*reinterpret_cast<half2*>(&b), bias), s);
    out[index * 2] = *reinterpret_cast<const uint32_t*>(&ha);
    out[index * 2 + 1] = *reinterpret_cast<const uint32_t*>(&hb);
  }
}

__global__ void __launch_bounds__(WARPS * GGUF_Q8_WARP) q8_small(GgufQ8Matmul args) {
  extern __shared__ uint4 shared[];
  const int tile = blockIdx.x;
  const int warp = threadIdx.x / GGUF_Q8_WARP;
  const int lane = threadIdx.x % GGUF_Q8_WARP;
  const int token_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int steps = args.weight.k / GGUF_Q8_BLOCK;
  const int groups = (steps + 3) / 4;
  const int padded_steps = groups * 4;
  const auto* codes = reinterpret_cast<const uint4*>(args.weight.codes);
  const auto* scales = reinterpret_cast<const uint4*>(args.weight.scales);
  uint4* slot = shared + warp * X_VECTORS_PER_WARP;
  float acc[ACCUMULATORS] = {};
  for (int group = warp; group < groups; group += WARPS) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int index = lane + GGUF_Q8_WARP * j;
      const int row = index & 7;
      const int col = group * GGUF_Q8_TILE_K + (index >> 3) * 8;
      uint4 value = make_uint4(0, 0, 0, 0);
      if (row < args.m && col < args.weight.k) {
        value = __ldg(reinterpret_cast<const uint4*>(args.x + row * args.weight.k + col));
      }
      slot[index] = value;
    }
    __syncwarp();
    const uint4 scale = __ldg(scales + (static_cast<size_t>(tile) * groups + group) * GGUF_Q8_WARP + lane);
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int block = group * 4 + step;
      if (block < steps) {
        const size_t base = (static_cast<size_t>(tile) * padded_steps + block) * 2 * GGUF_Q8_WARP + lane;
        uint32_t weights[16];
        decode(__ldg(codes + base), __ldg(codes + base + GGUF_Q8_WARP), word(scale, step), weights);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint4 x = slot[(step * 4 + j) * 8 + token_row];
          mma(acc, x, weights[j * 4], weights[j * 4 + 1]);
          mma(acc, make_uint4(x.z, x.w, 0, 0), weights[j * 4 + 2], weights[j * 4 + 3]);
        }
      }
    }
    __syncwarp();
  }
  __syncthreads();
  auto* reduce = reinterpret_cast<float*>(shared);
#pragma unroll
  for (int i = 0; i < ACCUMULATORS; ++i) {
    reduce[warp * TILE_VALUES + lane * ACCUMULATORS + i] = acc[i];
  }
  __syncthreads();
  for (int value = threadIdx.x; value < TILE_VALUES; value += WARPS * GGUF_Q8_WARP) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) sum += reduce[w * TILE_VALUES + value];
    const int lv = value >> 3;
    const int i = value & 7;
    const int token = (i & 2) | ((lv & 16) ? 4 : 0) | (lv & 1);
    const int col = (i & 1) | (((lv >> 1) & 1) << 1) | ((i >> 2) << 2);
    const int row = tile * GGUF_Q8_WARP + ((lv >> 2) & 3) * 8 + col;
    if (token < args.m && row < args.weight.n) {
      args.y[static_cast<size_t>(token) * args.weight.n + row] = __float2half_rn(sum);
    }
  }
}
}

extern "C" int mistralrs_v100_gguf_q8_small(const GgufQ8Matmul* args, cudaStream_t stream) {
  if (args->m < 1 || args->m > 8 || args->weight.n < 1 || args->weight.k % GGUF_Q8_BLOCK != 0) {
    return cudaErrorInvalidValue;
  }
  const int tiles = (args->weight.n + GGUF_Q8_WARP - 1) / GGUF_Q8_WARP;
  q8_small<<<tiles, WARPS * GGUF_Q8_WARP, WARPS * X_VECTORS_PER_WARP * sizeof(uint4), stream>>>(*args);
  return cudaGetLastError();
}
