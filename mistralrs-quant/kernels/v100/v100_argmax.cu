// Single-launch row-wise argmax along the last axis on SM70 for f16, bf16 and f32 logits.

#include <cstdint>

#include <cuda_runtime.h>

namespace {

constexpr int ARGMAX_THREADS = 512;
constexpr int WARP = 32;
constexpr int ARGMAX_WARPS = ARGMAX_THREADS / WARP;
constexpr int VEC_BYTES = 16;
constexpr int WORDS_PER_VEC = VEC_BYTES / sizeof(uint32_t);
constexpr int ARGMAX_UNROLL = 4;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr uint32_t HALF_WORD_MASK = 0xffffu;
constexpr int HALF_WORD_BITS = 16;
constexpr uint32_t LOW_ALL = 0xffffffffu;
constexpr unsigned long long LOW_ALL_64 = 0xffffffffull;
constexpr int KEY_SHIFT = 32;

// Element codes of mistralrs_v100_argmax; keep in sync with ArgmaxDType in v100/argmax.rs.
constexpr int32_t ARGMAX_F16 = 0;
constexpr int32_t ARGMAX_BF16 = 1;
constexpr int32_t ARGMAX_F32 = 2;

struct HalfBits {
  using Raw = uint16_t;
  static constexpr uint32_t SIGN = 0x8000u;
  static constexpr uint32_t MAG_MASK = 0x7fffu;
  static constexpr uint32_t INF_MAG = 0x7c00u;
  static constexpr uint32_t FULL = 0xffffu;
};

struct Bf16Bits {
  using Raw = uint16_t;
  static constexpr uint32_t SIGN = 0x8000u;
  static constexpr uint32_t MAG_MASK = 0x7fffu;
  static constexpr uint32_t INF_MAG = 0x7f80u;
  static constexpr uint32_t FULL = 0xffffu;
};

struct FloatBits {
  using Raw = uint32_t;
  static constexpr uint32_t SIGN = 0x80000000u;
  static constexpr uint32_t MAG_MASK = 0x7fffffffu;
  static constexpr uint32_t INF_MAG = 0x7f800000u;
  static constexpr uint32_t FULL = 0xffffffffu;
};

// Monotonic unsigned key from raw IEEE bits: NaN maps to 0, -0 and +0 tie at SIGN.
template <class Spec>
__device__ __forceinline__ uint32_t order_bits(uint32_t raw) {
  const uint32_t mag = raw & Spec::MAG_MASK;
  if (mag > Spec::INF_MAG) {
    return 0u;
  }
  if (mag == 0u) {
    return Spec::SIGN;
  }
  return (raw & Spec::SIGN) != 0u ? ((~raw) & Spec::FULL) : (raw | Spec::SIGN);
}

// Packs the value rank above the inverted index so equal values resolve to the lowest index.
template <class Spec>
__device__ __forceinline__ unsigned long long score_key(uint32_t raw, uint32_t index) {
  return (static_cast<unsigned long long>(order_bits<Spec>(raw)) << KEY_SHIFT) |
         static_cast<unsigned long long>(LOW_ALL - index);
}

__device__ __forceinline__ unsigned long long umax64(unsigned long long a,
                                                     unsigned long long b) {
  return a > b ? a : b;
}

__device__ __forceinline__ unsigned long long warp_max_key(unsigned long long key) {
#pragma unroll
  for (int mask = WARP / 2; mask > 0; mask >>= 1) {
    key = umax64(key, __shfl_xor_sync(FULL_MASK, key, mask));
  }
  return key;
}

template <class Spec>
__global__ void __launch_bounds__(ARGMAX_THREADS)
    argmax_row_kernel(const typename Spec::Raw *__restrict__ logits,
                      uint32_t *__restrict__ out, uint32_t cols) {
  using Raw = typename Spec::Raw;
  constexpr uint32_t VEC_ELEMS = VEC_BYTES / sizeof(Raw);
  __shared__ unsigned long long s_warp[ARGMAX_WARPS];

  const Raw *row = logits + static_cast<size_t>(blockIdx.x) * cols;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(row);
  const uint32_t misalign = static_cast<uint32_t>(addr & static_cast<uintptr_t>(VEC_BYTES - 1));
  const uint32_t head_cand =
      misalign == 0u ? 0u : (VEC_BYTES - misalign) / static_cast<uint32_t>(sizeof(Raw));
  const uint32_t head = head_cand < cols ? head_cand : cols;
  const uint32_t n_vecs = (cols - head) / VEC_ELEMS;
  const uint32_t tail = head + n_vecs * VEC_ELEMS;

  const uint32_t tid = threadIdx.x;
  unsigned long long best = 0ull;

  for (uint32_t i = tid; i < head; i += ARGMAX_THREADS) {
    best = umax64(best, score_key<Spec>(static_cast<uint32_t>(row[i]), i));
  }

  const uint4 *vecs = reinterpret_cast<const uint4 *>(row + head);
#pragma unroll ARGMAX_UNROLL
  for (uint32_t v = tid; v < n_vecs; v += ARGMAX_THREADS) {
    const uint4 raw = vecs[v];
    const uint32_t words[WORDS_PER_VEC] = {raw.x, raw.y, raw.z, raw.w};
    const uint32_t base = head + v * VEC_ELEMS;
    if constexpr (sizeof(Raw) == sizeof(uint16_t)) {
#pragma unroll
      for (int w = 0; w < WORDS_PER_VEC; ++w) {
        const uint32_t lo = words[w] & HALF_WORD_MASK;
        const uint32_t hi = words[w] >> HALF_WORD_BITS;
        const uint32_t idx = base + static_cast<uint32_t>(2 * w);
        best = umax64(best, umax64(score_key<Spec>(lo, idx),
                                   score_key<Spec>(hi, idx + 1u)));
      }
    } else {
#pragma unroll
      for (int w = 0; w < WORDS_PER_VEC; ++w) {
        best = umax64(best, score_key<Spec>(words[w], base + static_cast<uint32_t>(w)));
      }
    }
  }

  for (uint32_t i = tail + tid; i < cols; i += ARGMAX_THREADS) {
    best = umax64(best, score_key<Spec>(static_cast<uint32_t>(row[i]), i));
  }

  best = warp_max_key(best);
  if (tid % WARP == 0u) {
    s_warp[tid / WARP] = best;
  }
  __syncthreads();
  if (tid < WARP) {
    best = tid < ARGMAX_WARPS ? s_warp[tid] : 0ull;
    best = warp_max_key(best);
    if (tid == 0u) {
      out[blockIdx.x] = LOW_ALL - static_cast<uint32_t>(best & LOW_ALL_64);
    }
  }
}

}  // namespace

extern "C" int32_t mistralrs_v100_argmax(const void *logits, uint32_t *out,
                                         int32_t rows, int32_t cols,
                                         int32_t dtype, cudaStream_t stream) {
  if (logits == nullptr || out == nullptr || rows <= 0 || cols <= 0) {
    return cudaErrorInvalidValue;
  }
  const uintptr_t addr = reinterpret_cast<uintptr_t>(logits);
  const dim3 grid(static_cast<unsigned int>(rows));
  const uint32_t ucols = static_cast<uint32_t>(cols);
  switch (dtype) {
    case ARGMAX_F16:
      if (addr % alignof(uint16_t) != 0) {
        return cudaErrorInvalidValue;
      }
      argmax_row_kernel<HalfBits><<<grid, ARGMAX_THREADS, 0, stream>>>(
          static_cast<const uint16_t *>(logits), out, ucols);
      return cudaGetLastError();
    case ARGMAX_BF16:
      if (addr % alignof(uint16_t) != 0) {
        return cudaErrorInvalidValue;
      }
      argmax_row_kernel<Bf16Bits><<<grid, ARGMAX_THREADS, 0, stream>>>(
          static_cast<const uint16_t *>(logits), out, ucols);
      return cudaGetLastError();
    case ARGMAX_F32:
      if (addr % alignof(uint32_t) != 0) {
        return cudaErrorInvalidValue;
      }
      argmax_row_kernel<FloatBits><<<grid, ARGMAX_THREADS, 0, stream>>>(
          static_cast<const uint32_t *>(logits), out, ucols);
      return cudaGetLastError();
    default:
      return cudaErrorInvalidValue;
  }
}
