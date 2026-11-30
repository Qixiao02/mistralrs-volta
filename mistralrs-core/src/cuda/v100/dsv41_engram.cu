// Stream-side wait for Engram rows the host is still copying: one thread polls a pinned flag the fetch worker sets, then clears
// it for the next replay, so a captured graph can start before the rows are in staging and the host stays out of the loop.

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr unsigned int FLAG_SET = 1;
constexpr unsigned int STATUS_TIMED_OUT = 1;
constexpr unsigned int POLL_NS = 200;

constexpr int DECODE_THREADS = 256;
constexpr int MAX_DECODE_GRID = 4096;
constexpr int MXFP4_BLOCK = 32;
constexpr int MXFP4_BLOCK_SHIFT = 5;
constexpr uint32_t E8M0_ZERO_SUBNORMAL_BITS = 1u << 22;
constexpr uint32_t E8M0_NAN_CODE = 255u;
constexpr uint32_t F32_NAN_BITS = 0x7fc00000u;
constexpr uint32_t F32_SIGN_SHIFT = 31u;
constexpr uint32_t F32_EXP_SHIFT = 23u;
constexpr uint32_t FP8_EXP_SHIFT = 3u;
constexpr uint32_t FP8_EXP_MASK = 0xfu;
constexpr uint32_t FP8_MANT_MASK = 0x7u;
constexpr uint32_t FP8_MANT_SHIFT = 20u;
constexpr uint32_t FP8_EXP_BIAS_DIFF = 120u;
constexpr uint32_t FP8_NAN_EXP = 15u;
constexpr uint32_t FP8_NAN_MANT = 7u;
constexpr int FP8_SUBNORMAL_EXP = -9;
constexpr uint32_t NIBBLE_MASK = 0x0fu;
constexpr uint32_t NIBBLE_SHIFT = 4u;

__constant__ float FP4_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Gives up after `timeout_cycles` so a missing fetch cannot hang the stream; the host reads `status` after the step.
__global__ void engram_wait_kernel(volatile unsigned int *flag, volatile unsigned int *status,
                                   unsigned long long timeout_cycles) {
  const long long start = clock64();
  while (*flag != FLAG_SET) {
    if ((unsigned long long)(clock64() - start) > timeout_cycles) {
      *status = STATUS_TIMED_OUT;
      return;
    }
    __nanosleep(POLL_NS);
  }
  *flag = 0;
}

// Preserves E8M0 code 0 (2^-127) and subnormal products under fast-math FTZ builds.
__device__ __forceinline__ float mul_rn_noftz(float a, float b) {
  float out;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
  return out;
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
  if (e == 0) {
    return __uint_as_float(E8M0_ZERO_SUBNORMAL_BITS);
  }
  if (e == E8M0_NAN_CODE) {
    return __uint_as_float(F32_NAN_BITS);
  }
  return __uint_as_float(static_cast<uint32_t>(e) << F32_EXP_SHIFT);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
  const uint32_t bits = static_cast<uint32_t>(b);
  const uint32_t sign = (bits >> 7) & 1u;
  const uint32_t exp = (bits >> FP8_EXP_SHIFT) & FP8_EXP_MASK;
  const uint32_t mant = bits & FP8_MANT_MASK;
  if (exp == FP8_NAN_EXP && mant == FP8_NAN_MANT) {
    return __uint_as_float((sign << F32_SIGN_SHIFT) | F32_NAN_BITS);
  }
  if (exp == 0u) {
    const float mag = ldexpf(static_cast<float>(mant), FP8_SUBNORMAL_EXP);
    return __uint_as_float((sign << F32_SIGN_SHIFT) | __float_as_uint(mag));
  }
  return __uint_as_float((sign << F32_SIGN_SHIFT) | ((exp + FP8_EXP_BIAS_DIFF) << F32_EXP_SHIFT) |
                         (mant << FP8_MANT_SHIFT));
}

template <typename OutT>
__device__ __forceinline__ OutT convert_out(float v);

template <>
__device__ __forceinline__ float convert_out<float>(float v) {
  return v;
}

template <>
__device__ __forceinline__ __half convert_out<__half>(float v) {
  return __float2half_rn(v);
}

template <typename OutT>
__global__ void __launch_bounds__(DECODE_THREADS)
    engram_decode_fp8_e8m0_kernel(const uint8_t *__restrict__ src, OutT *__restrict__ dst,
                                  int32_t rows, int32_t row_values, int32_t row_bytes) {
  for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
    const uint8_t *src_row = src + static_cast<size_t>(r) * static_cast<size_t>(row_bytes);
    const uint8_t *scale_row = src_row + row_values;
    OutT *dst_row = dst + static_cast<size_t>(r) * static_cast<size_t>(row_values);
    for (int c = static_cast<int>(threadIdx.x); c < row_values; c += static_cast<int>(blockDim.x)) {
      const float val = fp8_e4m3_to_f32(src_row[c]);
      const float scale = e8m0_to_f32(scale_row[c >> MXFP4_BLOCK_SHIFT]);
      dst_row[c] = convert_out<OutT>(mul_rn_noftz(val, scale));
    }
  }
}

template <typename OutT>
__global__ void __launch_bounds__(DECODE_THREADS)
    engram_decode_mxfp4_e8m0_kernel(const uint8_t *__restrict__ src, OutT *__restrict__ dst,
                                    int32_t rows, int32_t row_values, int32_t row_bytes) {
  const int weight_bytes = row_values >> 1;
  for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
    const uint8_t *src_row = src + static_cast<size_t>(r) * static_cast<size_t>(row_bytes);
    const uint8_t *scale_row = src_row + weight_bytes;
    OutT *dst_row = dst + static_cast<size_t>(r) * static_cast<size_t>(row_values);
    for (int c = static_cast<int>(threadIdx.x); c < row_values; c += static_cast<int>(blockDim.x)) {
      const uint8_t packed = src_row[c >> 1];
      const uint32_t nibble = (c & 1) ? (static_cast<uint32_t>(packed) >> NIBBLE_SHIFT)
                                      : (static_cast<uint32_t>(packed) & NIBBLE_MASK);
      const float val = FP4_LUT[nibble];
      const float scale = e8m0_to_f32(scale_row[c >> MXFP4_BLOCK_SHIFT]);
      dst_row[c] = convert_out<OutT>(mul_rn_noftz(val, scale));
    }
  }
}

}  // namespace

extern "C" int32_t mistralrs_v100_dsv41_engram_wait(unsigned int *flag, unsigned int *status, uint64_t timeout_cycles,
                                                    int64_t stream) {
  engram_wait_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(flag, status, timeout_cycles);
  return (int32_t)cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_engram_decode_fp8_e8m0(const uint8_t *src, void *dst, int32_t rows,
                                                               int32_t row_values, int32_t row_bytes,
                                                               int32_t out_f16, int64_t stream) {
  if (rows == 0) {
    return cudaSuccess;
  }
  if (rows < 0 || row_values <= 0 || (row_values % MXFP4_BLOCK) != 0 ||
      row_bytes < row_values + (row_values / MXFP4_BLOCK) || src == nullptr || dst == nullptr) {
    return cudaErrorInvalidValue;
  }
  const int blocks = rows < MAX_DECODE_GRID ? rows : MAX_DECODE_GRID;
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (out_f16 != 0) {
    engram_decode_fp8_e8m0_kernel<__half><<<blocks, DECODE_THREADS, 0, s>>>(
        src, static_cast<__half *>(dst), rows, row_values, row_bytes);
  } else {
    engram_decode_fp8_e8m0_kernel<float><<<blocks, DECODE_THREADS, 0, s>>>(
        src, static_cast<float *>(dst), rows, row_values, row_bytes);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t mistralrs_v100_dsv41_engram_decode_mxfp4_e8m0(const uint8_t *src, void *dst, int32_t rows,
                                                                 int32_t row_values, int32_t row_bytes,
                                                                 int32_t out_f16, int64_t stream) {
  if (rows == 0) {
    return cudaSuccess;
  }
  if (rows < 0 || row_values <= 0 || (row_values % MXFP4_BLOCK) != 0 ||
      row_bytes < (row_values / 2) + (row_values / MXFP4_BLOCK) || src == nullptr || dst == nullptr) {
    return cudaErrorInvalidValue;
  }
  const int blocks = rows < MAX_DECODE_GRID ? rows : MAX_DECODE_GRID;
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (out_f16 != 0) {
    engram_decode_mxfp4_e8m0_kernel<__half><<<blocks, DECODE_THREADS, 0, s>>>(
        src, static_cast<__half *>(dst), rows, row_values, row_bytes);
  } else {
    engram_decode_mxfp4_e8m0_kernel<float><<<blocks, DECODE_THREADS, 0, s>>>(
        src, static_cast<float *>(dst), rows, row_values, row_bytes);
  }
  return static_cast<int32_t>(cudaGetLastError());
}
