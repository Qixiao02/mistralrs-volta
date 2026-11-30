// Small kernels of the DeepSeek-V4.1 attention sublayer for SM70 that no larger kernel covers. RMSNorm of f16 rows with an f32
// weight (the q_a norm between the query projections): the rows sum their squares in one fixed order, so a row's result does not
// depend on how many rows share the launch. Every rounding is an explicit intrinsic, independent of --use_fast_math.

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int WARP = 32;
constexpr int NORM_THREADS = 256;
constexpr int NORM_WARPS = NORM_THREADS / WARP;
constexpr uint32_t FULL_MASK = 0xffffffffu;

}  // namespace

struct Dsv41RmsNormF16 {
  const uint16_t *x;  // [rows,n] f16
  const float *w;     // [n]
  uint16_t *out;      // [rows,n] f16
  int32_t rows;
  int32_t n;
  float inv_n;        // 1 / n rounded to f32, the factor of the mean
  float eps;
};

namespace {

__global__ void __launch_bounds__(NORM_THREADS) rmsnorm_f16_kernel(Dsv41RmsNormF16 a) {
  __shared__ float partial[NORM_WARPS];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * a.n;
  const __half *x = reinterpret_cast<const __half *>(a.x) + base;
  __half *out = reinterpret_cast<__half *>(a.out) + base;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < a.n; i += NORM_THREADS) {
    const float v = __half2float(x[i]);
    acc = fmaf(v, v, acc);
  }
#pragma unroll
  for (int offset = WARP / 2; offset > 0; offset >>= 1) {
    acc += __shfl_xor_sync(FULL_MASK, acc, offset);
  }
  if ((threadIdx.x & (WARP - 1)) == 0) {
    partial[threadIdx.x / WARP] = acc;
  }
  __syncthreads();
  float total = partial[0];
#pragma unroll
  for (int i = 1; i < NORM_WARPS; ++i) {
    total += partial[i];
  }
  const float mean = __fmul_rn(total, a.inv_n);
  const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, a.eps)));
  for (int i = threadIdx.x; i < a.n; i += NORM_THREADS) {
    out[i] = __float2half_rn(__fmul_rn(__fmul_rn(__half2float(x[i]), inv), a.w[i]));
  }
}

}  // namespace

extern "C" int32_t mistralrs_v100_dsv41_rmsnorm_f16(const Dsv41RmsNormF16 *a, int64_t stream) {
  if (a->rows <= 0) {
    return cudaSuccess;
  }
  if (a->n <= 0) {
    return cudaErrorInvalidValue;
  }
  rmsnorm_f16_kernel<<<static_cast<unsigned int>(a->rows), NORM_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
  return cudaGetLastError();
}
