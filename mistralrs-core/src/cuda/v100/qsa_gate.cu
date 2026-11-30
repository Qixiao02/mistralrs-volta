// QSA output gate on SM70: `y * sigmoid(gate)` in one kernel that reads the gate straight out of the
// merged q|gate projection, so the gate row never has to be materialized as its own tensor.

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 256;
// Eight halfs per thread: one 16-byte load per operand, so the strided gate row costs the same
// transactions as the dense one.
constexpr int VEC = 8;

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

// y rows: token t at y + t * (heads * head_dim); gate: y's row with the head at gate + t * gate_row +
// head * gate_head. out is laid out like y over `total = rows * heads * head_dim / VEC` vectors.
__global__ void __launch_bounds__(THREADS)
    qsa_gate_mul_kernel(const __half *__restrict__ y,
                        const __half *__restrict__ gate, int64_t gate_row,
                        int64_t gate_head, __half *__restrict__ out,
                        int groups_per_row, int groups_per_head, int total) {
  const int idx = blockIdx.x * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int row = idx / groups_per_row;
  const int inner = idx - row * groups_per_row;
  const int head = inner / groups_per_head;
  const int d = (inner - head * groups_per_head) * VEC;
  const uint4 yv = *reinterpret_cast<const uint4 *>(y + (int64_t)idx * VEC);
  const uint4 gv = *reinterpret_cast<const uint4 *>(
      gate + (int64_t)row * gate_row + (int64_t)head * gate_head + d);
  const __half *ys = reinterpret_cast<const __half *>(&yv);
  const __half *gs = reinterpret_cast<const __half *>(&gv);
  __half *o = reinterpret_cast<__half *>(&out[(int64_t)idx * VEC]);
  // The sigmoid keeps the f16 rounding of the separate op it replaces, then multiplies in half.
#pragma unroll
  for (int i = 0; i < VEC; ++i) {
    const __half g = __float2half_rn(sigmoid_f32(__half2float(gs[i])));
    o[i] = __hmul(ys[i], g);
  }
}

}  // namespace

extern "C" int32_t mistralrs_v100_qsa_gate_mul(const void *y, const void *gate,
                                               int64_t gate_row,
                                               int64_t gate_head, void *out,
                                               int32_t groups_per_row,
                                               int32_t groups_per_head,
                                               int32_t total, int64_t stream) {
  if (groups_per_row < 1 || groups_per_head < 1 || total < 0 || gate_row < 0 ||
      gate_head < 0 || gate_row % VEC != 0 || gate_head % VEC != 0) {
    return cudaErrorInvalidValue;
  }
  if (total == 0) {
    return cudaSuccess;
  }
  qsa_gate_mul_kernel<<<(total + THREADS - 1) / THREADS, THREADS, 0,
                        (cudaStream_t)stream>>>(
      static_cast<const __half *>(y), static_cast<const __half *>(gate),
      gate_row, gate_head, static_cast<__half *>(out), groups_per_row,
      groups_per_head, total);
  return cudaGetLastError();
}
