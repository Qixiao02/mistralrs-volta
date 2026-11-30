#include "v100_gguf_common.cuh"
#include <cassert>

struct GgufQ8Embedding {
  GgufQ8Weights weight;
  const uint32_t* ids;
  half* out;
  int count;
};

namespace {
constexpr int THREADS = 256;

__device__ __forceinline__ half q8_value(GgufQ8Weights weight, int row, int k) {
  const int tile = row / GGUF_Q8_WARP;
  const int r = row % GGUF_Q8_WARP;
  const int lane = (r & 3) | ((r / 8) << 2) | ((r & 4) ? 16 : 0);
  const int block = k / GGUF_Q8_BLOCK;
  const int groups = (weight.k + GGUF_Q8_TILE_K - 1) / GGUF_Q8_TILE_K;
  const size_t code_index = ((((static_cast<size_t>(tile) * groups * 4 + block) * 2
      + ((k % GGUF_Q8_BLOCK) / 16)) * GGUF_Q8_WARP + lane) * 4) + (k % 16) / 4;
  const int8_t code = static_cast<int8_t>(weight.codes[code_index] >> ((k % 4) * 8));
  const size_t scale_index = ((static_cast<size_t>(tile) * groups + block / 4) * GGUF_Q8_WARP + lane) * 4 + block % 4;
  const half scale = __ushort_as_half(static_cast<unsigned short>(weight.scales[scale_index]));
  return __hmul(__int2half_rn(code), scale);
}

__global__ void q8_dequant(GgufQ8Dequant args) {
  const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<size_t>(args.rows) * args.weight.k) return;
  args.out[index] = q8_value(args.weight, args.start + index / args.weight.k, index % args.weight.k);
}

__global__ void q8_embedding(GgufQ8Embedding args) {
  const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<size_t>(args.count) * args.weight.k) return;
  const uint32_t row = args.ids[index / args.weight.k];
  assert(row < static_cast<uint32_t>(args.weight.n));
  args.out[index] = q8_value(args.weight, row, index % args.weight.k);
}
}

extern "C" int mistralrs_v100_gguf_q8_embedding(const GgufQ8Embedding* args, cudaStream_t stream) {
  if (args->count < 1 || args->weight.n < 1 || args->weight.k < 1) return cudaErrorInvalidValue;
  const size_t count = static_cast<size_t>(args->count) * args->weight.k;
  q8_embedding<<<(count + THREADS - 1) / THREADS, THREADS, 0, stream>>>(*args);
  return cudaGetLastError();
}

extern "C" int mistralrs_v100_gguf_q8_dequant(const GgufQ8Dequant* args, cudaStream_t stream) {
  if (args->start < 0 || args->rows < 1 || args->rows > args->weight.n - args->start
      || args->weight.k < 1 || args->weight.k % GGUF_Q8_BLOCK != 0) {
    return cudaErrorInvalidValue;
  }
  const size_t count = static_cast<size_t>(args->rows) * args->weight.k;
  q8_dequant<<<(count + THREADS - 1) / THREADS, THREADS, 0, stream>>>(*args);
  return cudaGetLastError();
}
