#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int HIDDEN_COLS = 4096;
constexpr int BAND_COLS = 2048;
constexpr int HALVES_PER_VEC = 8;
constexpr int BAND_VECS = BAND_COLS / HALVES_PER_VEC;
constexpr int HIDDEN_VECS = HIDDEN_COLS / HALVES_PER_VEC;
constexpr int SPLIT_STITCH_THREADS = BAND_VECS;
constexpr uintptr_t VEC_ALIGN_MASK = 15u;

static_assert(BAND_COLS * 2 == HIDDEN_COLS, "two equal column bands cover hidden");
static_assert(SPLIT_STITCH_THREADS == 256, "one 128-bit vector per thread per band");

__host__ inline bool host_aligned16(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & VEC_ALIGN_MASK) == 0;
}

union Vec128Half2 {
  uint4 u4;
  __half2 h2[4];
};

__device__ __forceinline__ uint4 scale_vec_f16(uint4 raw, float scale) {
  Vec128Half2 in_v;
  Vec128Half2 out_v;
  in_v.u4 = raw;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(in_v.h2[i]);
    out_v.h2[i] = __floats2half2_rn(f.x * scale, f.y * scale);
  }
  return out_v.u4;
}

__global__ void __launch_bounds__(SPLIT_STITCH_THREADS)
    glm5_split_2band_copy_kernel(const uint4 *__restrict__ src, uint4 *__restrict__ band0, uint4 *__restrict__ band1) {
  const size_t row = blockIdx.x;
  const size_t tid = threadIdx.x;
  const uint4 *src_row = src + row * HIDDEN_VECS;
  const size_t dst_idx = row * BAND_VECS + tid;
  band0[dst_idx] = __ldg(src_row + tid);
  band1[dst_idx] = __ldg(src_row + BAND_VECS + tid);
}

__global__ void __launch_bounds__(SPLIT_STITCH_THREADS)
    glm5_split_2band_zero_kernel(uint4 *__restrict__ band0, uint4 *__restrict__ band1) {
  const size_t dst_idx = static_cast<size_t>(blockIdx.x) * BAND_VECS + threadIdx.x;
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  band0[dst_idx] = zero;
  band1[dst_idx] = zero;
}

__global__ void __launch_bounds__(SPLIT_STITCH_THREADS)
    glm5_split_2band_scale_kernel(const uint4 *__restrict__ src, uint4 *__restrict__ band0, uint4 *__restrict__ band1,
                                  float scale) {
  const size_t row = blockIdx.x;
  const size_t tid = threadIdx.x;
  const uint4 *src_row = src + row * HIDDEN_VECS;
  const size_t dst_idx = row * BAND_VECS + tid;
  band0[dst_idx] = scale_vec_f16(__ldg(src_row + tid), scale);
  band1[dst_idx] = scale_vec_f16(__ldg(src_row + BAND_VECS + tid), scale);
}

__global__ void __launch_bounds__(SPLIT_STITCH_THREADS)
    glm5_stitch_2band_kernel(const uint4 *__restrict__ band0, const uint4 *__restrict__ band1,
                             uint4 *__restrict__ dst) {
  const size_t row = blockIdx.x;
  const size_t tid = threadIdx.x;
  const size_t src_idx = row * BAND_VECS + tid;
  uint4 *dst_row = dst + row * HIDDEN_VECS;
  const uint4 v0 = __ldg(band0 + src_idx);
  const uint4 v1 = __ldg(band1 + src_idx);
  dst_row[tid] = v0;
  dst_row[BAND_VECS + tid] = v1;
}

}  // namespace

struct Glm5Split2BandArgs {
  const void *src;
  void *band0;
  void *band1;
  int32_t rows;
  float scale;
};

struct Glm5Stitch2BandArgs {
  const void *band0;
  const void *band1;
  void *dst;
  int32_t rows;
};

extern "C" int32_t mistralrs_v100_glm5_split_2band_f16(const Glm5Split2BandArgs *args, int64_t stream_raw) {
  if (args == nullptr || args->rows <= 0 || args->band0 == nullptr || args->band1 == nullptr ||
      !host_aligned16(args->band0) || !host_aligned16(args->band1)) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  uint4 *b0 = static_cast<uint4 *>(args->band0);
  uint4 *b1 = static_cast<uint4 *>(args->band1);
  if (args->scale == 0.0f) {
    glm5_split_2band_zero_kernel<<<args->rows, SPLIT_STITCH_THREADS, 0, stream>>>(b0, b1);
    return cudaGetLastError();
  }
  if (args->src == nullptr || !host_aligned16(args->src)) {
    return cudaErrorInvalidValue;
  }
  const uint4 *src = static_cast<const uint4 *>(args->src);
  if (args->scale == 1.0f) {
    glm5_split_2band_copy_kernel<<<args->rows, SPLIT_STITCH_THREADS, 0, stream>>>(src, b0, b1);
  } else {
    glm5_split_2band_scale_kernel<<<args->rows, SPLIT_STITCH_THREADS, 0, stream>>>(src, b0, b1, args->scale);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_glm5_stitch_2band_f16(const Glm5Stitch2BandArgs *args, int64_t stream_raw) {
  if (args == nullptr || args->rows <= 0 || args->band0 == nullptr || args->band1 == nullptr || args->dst == nullptr ||
      !host_aligned16(args->band0) || !host_aligned16(args->band1) || !host_aligned16(args->dst)) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  glm5_stitch_2band_kernel<<<args->rows, SPLIT_STITCH_THREADS, 0, stream>>>(
      static_cast<const uint4 *>(args->band0), static_cast<const uint4 *>(args->band1), static_cast<uint4 *>(args->dst));
  return cudaGetLastError();
}
