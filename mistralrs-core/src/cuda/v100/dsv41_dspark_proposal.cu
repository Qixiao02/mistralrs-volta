#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr uint32_t SIGN = 0x80000000u;
constexpr uint32_t EXPONENT = 0x7f800000u;
constexpr uint32_t VOCAB_LIMIT = 1u << 20;
constexpr uint32_t INVALID_ID = UINT32_MAX;
constexpr float INVALID_LOGITS = -1.0f;
constexpr float INVALID_TOKEN = -2.0f;
constexpr int MARKOV_WIDTH = 256;
constexpr uint32_t MIN_WORLD = 4;
constexpr uint32_t MAX_WORLD = 8;
constexpr int THREADS = 128;

// Integer ordering preserves subnormals even when the build enables FTZ.
__host__ __device__ constexpr uint32_t score_key(uint32_t bits) {
  if ((bits & ~SIGN) == 0) {
    bits = 0;
  }
  return (bits & SIGN) != 0 ? ~bits : bits ^ SIGN;
}

__global__ void select_and_continue(const float *pairs, const uint16_t *table, float *result,
                                    float *next, uint32_t begin, uint32_t rows, uint32_t world) {
  __shared__ uint32_t selected;
  if (threadIdx.x == 0) {
    uint32_t best = INVALID_ID;
    uint32_t best_key = 0;
    float invalid = 0.0f;
    for (uint32_t rank = 0; rank < world; ++rank) {
      const uint32_t score = __float_as_uint(pairs[2 * rank]);
      if ((score & EXPONENT) == EXPONENT) {
        invalid = INVALID_LOGITS;
        break;
      }
      const float id_float = pairs[2 * rank + 1];
      const uint32_t id_bits = __float_as_uint(id_float);
      const uint32_t lo = static_cast<uint32_t>(rank) * rows;
      if (id_bits < __float_as_uint(__uint2float_rn(lo)) ||
          id_bits >= __float_as_uint(__uint2float_rn(lo + rows))) {
        invalid = INVALID_TOKEN;
        break;
      }
      const uint32_t id = __float2uint_rz(id_float);
      if (__float_as_uint(__uint2float_rn(id)) != id_bits) {
        invalid = INVALID_TOKEN;
        break;
      }
      const uint32_t key = score_key(score);
      if (best == INVALID_ID || key > best_key || (key == best_key && id < best)) {
        best = id;
        best_key = key;
      }
    }
    selected = invalid != 0.0f ? INVALID_ID : best;
    *result = invalid != 0.0f ? invalid : __uint2float_rn(best);
  }
  if (next == nullptr) {
    return;
  }
  __syncthreads();
  const uint32_t row = selected - begin;
  for (int col = threadIdx.x; col < MARKOV_WIDTH; col += blockDim.x) {
    next[col] = row < rows ? __uint_as_float(static_cast<uint32_t>(table[row * MARKOV_WIDTH + col]) << 16) : 0.0f;
  }
}

}  // namespace

extern "C" int32_t mistralrs_v100_dsv41_dspark_continue(const float *pairs, const uint16_t *table,
                                                       float *result, float *next, uint32_t begin,
                                                       uint32_t rows, uint32_t world, int64_t stream) {
  if (pairs == nullptr || table == nullptr || result == nullptr || rows == 0 ||
      (world != MIN_WORLD && world != MAX_WORLD) || rows > VOCAB_LIMIT / world ||
      begin >= rows * world || begin % rows != 0) {
    return cudaErrorInvalidValue;
  }
  select_and_continue<<<1, next == nullptr ? 32 : THREADS, 0, (cudaStream_t)stream>>>(pairs, table, result, next,
                                                                                    begin, rows, world);
  return cudaGetLastError();
}
