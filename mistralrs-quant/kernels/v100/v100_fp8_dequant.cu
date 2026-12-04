// SM70 blockwise FP8 E4M3FN dequantization for rank-2 [N, K] and rank-3 [E, N, K] tensors.

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int DEQUANT_THREADS = 256;
constexpr int GRID_Y_LIMIT = 65535;

constexpr int32_t DEQUANT_F32 = 0;
constexpr int32_t DEQUANT_F16 = 1;
constexpr int32_t DEQUANT_BF16 = 2;

constexpr uint32_t FP8_E4M3_SIGN_MASK = 0x80u;
constexpr uint32_t FP8_E4M3_ABS_MASK = 0x7fu;
constexpr uint32_t FP8_E4M3_NAN_ABS = 0x7fu;
constexpr uint32_t F32_QNAN = 0x7fc00000u;
constexpr uint16_t FP16_SCALE_256 = 0x5c00u;

// Exact E4M3FN to FP32 via FP16 shift and *256; Volta HMUL preserves all 14 FP16 subnormals.
__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
  const uint32_t raw = static_cast<uint32_t>(b);
  const uint32_t abs_b = raw & FP8_E4M3_ABS_MASK;
  if (abs_b == FP8_E4M3_NAN_ABS) {
    return __uint_as_float(F32_QNAN);
  }
  const uint16_t shifted =
      static_cast<uint16_t>(((raw & FP8_E4M3_SIGN_MASK) << 8) | (abs_b << 7));
  const __half h = __hmul(__ushort_as_half(shifted), __ushort_as_half(FP16_SCALE_256));
  return __half2float(h);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
  const uint32_t bits = __float_as_uint(x);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  return static_cast<uint16_t>((bits + 0x7fffu + lsb) >> 16);
}

template <int32_t OutDType>
__device__ __forceinline__ void store_dequant(void *out, size_t off, float val);

template <>
__device__ __forceinline__ void store_dequant<DEQUANT_F32>(void *out, size_t off, float val) {
  static_cast<float *>(out)[off] = val;
}

template <>
__device__ __forceinline__ void store_dequant<DEQUANT_F16>(void *out, size_t off, float val) {
  static_cast<__half *>(out)[off] = __float2half_rn(val);
}

template <>
__device__ __forceinline__ void store_dequant<DEQUANT_BF16>(void *out, size_t off, float val) {
  static_cast<uint16_t *>(out)[off] = f32_to_bf16_rn(val);
}

template <int32_t OutDType>
__global__ void __launch_bounds__(DEQUANT_THREADS)
    dequant_fp8_blockwise_kernel(const uint8_t *__restrict__ weight,
                                 const float *__restrict__ scale,
                                 void *__restrict__ out,
                                 int32_t height,
                                 int32_t width,
                                 int32_t scale_h,
                                 int32_t scale_w,
                                 int32_t grid_y_blocks,
                                 int32_t total_row_blocks,
                                 int32_t block_y,
                                 int32_t block_x) {
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t col0 = bx * block_x;
  const int32_t cols = (width - col0) < block_x ? (width - col0) : block_x;
  const size_t plane_elems = static_cast<size_t>(height) * static_cast<size_t>(width);

  for (int32_t row_block = static_cast<int32_t>(blockIdx.y);
       row_block < total_row_blocks;
       row_block += static_cast<int32_t>(gridDim.y)) {
    const int32_t b = row_block / grid_y_blocks;
    const int32_t by = row_block - b * grid_y_blocks;
    const int32_t row0 = by * block_y;
    const int32_t rows = (height - row0) < block_y ? (height - row0) : block_y;
    const float s = scale[(static_cast<size_t>(b) * static_cast<size_t>(scale_h) + by) *
                              static_cast<size_t>(scale_w) +
                          bx];
    const size_t plane_off = static_cast<size_t>(b) * plane_elems;
    const size_t tile_elems = static_cast<size_t>(rows) * static_cast<size_t>(cols);

    for (size_t idx = threadIdx.x; idx < tile_elems; idx += DEQUANT_THREADS) {
      const int32_t r = row0 + static_cast<int32_t>(idx / static_cast<size_t>(cols));
      const int32_t c = col0 + static_cast<int32_t>(idx % static_cast<size_t>(cols));
      const size_t off = plane_off + static_cast<size_t>(r) * static_cast<size_t>(width) + c;
      store_dequant<OutDType>(out, off, e4m3_to_f32(weight[off]) * s);
    }
  }
}

}  // namespace

extern "C" int32_t mistralrs_v100_dequant_fp8_blockwise(const uint8_t *weight,
                                                        const float *scale,
                                                        void *out,
                                                        int32_t batch,
                                                        int32_t height,
                                                        int32_t width,
                                                        int32_t scale_h,
                                                        int32_t scale_w,
                                                        int32_t block_y,
                                                        int32_t block_x,
                                                        int32_t out_dtype,
                                                        cudaStream_t stream) {
  if (batch < 0 || height < 0 || width < 0 || block_y <= 0 || block_x <= 0) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  if (batch == 0 || height == 0 || width == 0) {
    return 0;
  }
  const int32_t grid_y_blocks = (height + block_y - 1) / block_y;
  const int32_t grid_x_blocks = (width + block_x - 1) / block_x;
  if (scale_h < grid_y_blocks || scale_w < grid_x_blocks) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int64_t total_row_blocks_64 =
      static_cast<int64_t>(batch) * static_cast<int64_t>(grid_y_blocks);
  if (total_row_blocks_64 > INT32_MAX) {
    return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  const int32_t total_row_blocks = static_cast<int32_t>(total_row_blocks_64);
  const int32_t launch_y = total_row_blocks < GRID_Y_LIMIT ? total_row_blocks : GRID_Y_LIMIT;
  const dim3 grid(static_cast<unsigned int>(grid_x_blocks),
                  static_cast<unsigned int>(launch_y));
  const dim3 block(DEQUANT_THREADS);

  switch (out_dtype) {
    case DEQUANT_F32:
      dequant_fp8_blockwise_kernel<DEQUANT_F32><<<grid, block, 0, stream>>>(
          weight, scale, out, height, width, scale_h, scale_w, grid_y_blocks, total_row_blocks,
          block_y, block_x);
      break;
    case DEQUANT_F16:
      dequant_fp8_blockwise_kernel<DEQUANT_F16><<<grid, block, 0, stream>>>(
          weight, scale, out, height, width, scale_h, scale_w, grid_y_blocks, total_row_blocks,
          block_y, block_x);
      break;
    case DEQUANT_BF16:
      dequant_fp8_blockwise_kernel<DEQUANT_BF16><<<grid, block, 0, stream>>>(
          weight, scale, out, height, width, scale_h, scale_w, grid_y_blocks, total_row_blocks,
          block_y, block_x);
      break;
    default:
      return static_cast<int32_t>(cudaErrorInvalidValue);
  }
  return static_cast<int32_t>(cudaGetLastError());
}
