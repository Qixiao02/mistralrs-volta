#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

struct GgufQ8Weights {
  const uint32_t* codes;
  const uint32_t* scales;
  int n;
  int k;
};

struct GgufQ8Matmul {
  GgufQ8Weights weight;
  const half* x;
  half* y;
  int m;
};

struct GgufQ8Dequant {
  GgufQ8Weights weight;
  half* out;
  int start;
  int rows;
};

constexpr int GGUF_Q8_BLOCK = 32;
constexpr int GGUF_Q8_TILE_K = 128;
constexpr int GGUF_Q8_WARP = 32;
