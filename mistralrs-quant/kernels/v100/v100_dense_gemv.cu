// f16 row GEMV for decode batches on SM70: the CUDA-core device code is in v100_dense_gemv.cuh, the tensor-core kernel
// that takes over from 2 rows in v100_dense_tc.cuh.

#include "v100_dense_gemv.cuh"
#include "v100_dense_tc.cuh"

using namespace v100_gemv;

namespace {

// x: TOKENS rows of k (after the GLU); w: [n, k]; bias: [n] or null; out: the split buffers.
template <int LANES, int TOKENS, bool GLU>
__global__ void __launch_bounds__(GEMV_THREADS)
    dense_gemv_kernel(XRows xr, const __half *__restrict__ w,
                      const __half *__restrict__ bias, SplitOut out, int n,
                      int k) {
  dense_gemv_block<LANES, TOKENS, GLU>(xr, w, bias, out, n, k, blockIdx.x);
}

template <int LANES, int TOKENS, bool GLU>
cudaError_t launch(const XRows &x, const void *w, const void *bias,
                   const SplitOut &out, int n, int k, cudaStream_t stream) {
  constexpr int ROWS_PER_BLOCK = GEMV_THREADS / LANES;
  dense_gemv_kernel<LANES, TOKENS, GLU>
      <<<(n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, GEMV_THREADS, 0,
         stream>>>(x, static_cast<const __half *>(w),
                   static_cast<const __half *>(bias), out, n, k);
  return cudaGetLastError();
}

template <int LANES, bool GLU>
cudaError_t launch_tokens(const XRows &x, const void *w, const void *bias,
                          const SplitOut &out, int tokens, int n, int k,
                          cudaStream_t stream) {
  switch (tokens) {
#define V100_GEMV_TOKENS(T)                                                   \
  case T:                                                                     \
    return launch<LANES, T, GLU>(x, w, bias, out, n, k, stream);
    V100_GEMV_TOKENS(1)
    V100_GEMV_TOKENS(2)
    V100_GEMV_TOKENS(3)
    V100_GEMV_TOKENS(4)
    V100_GEMV_TOKENS(5)
    V100_GEMV_TOKENS(6)
    V100_GEMV_TOKENS(7)
    V100_GEMV_TOKENS(8)
#undef V100_GEMV_TOKENS
    default:
      return cudaErrorInvalidValue;
  }
}

template <bool GLU>
cudaError_t launch_lanes(const XRows &x, const void *w, const void *bias,
                         const SplitOut &out, int tokens, int n, int k,
                         cudaStream_t stream) {
  if (k % HALVES_PER_VEC != 0) {
    return cudaErrorInvalidValue;
  }
  switch (lanes_for(k)) {
#define V100_GEMV_LANES(L)                                                    \
  case L:                                                                     \
    return launch_tokens<L, GLU>(x, w, bias, out, tokens, n, k, stream);
    V100_GEMV_LANES(1)
    V100_GEMV_LANES(2)
    V100_GEMV_LANES(4)
    V100_GEMV_LANES(8)
    V100_GEMV_LANES(16)
    V100_GEMV_LANES(32)
#undef V100_GEMV_LANES
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace

extern "C" int32_t mistralrs_v100_dense_gemv_max_tokens() { return MAX_TOKENS; }

// out->start[0] = 0 and out->start[out->parts] = n; every part is a non-empty [tokens, rows] buffer.
extern "C" int32_t mistralrs_v100_dense_gemv(const void *x, const void *w,
                                             const void *bias,
                                             const SplitOut *out,
                                             int32_t tokens, int32_t n,
                                             int32_t k, cudaStream_t stream) {
  if (out->parts < 1 || out->parts > MAX_PARTS || out->start[0] != 0 ||
      out->start[out->parts] != n) {
    return cudaErrorInvalidValue;
  }
  const XRows rows = {static_cast<const __half *>(x), k, 0};
  if (v100_tc::applies(tokens, k)) {
    return v100_tc::launch(rows, w, bias, *out, tokens, n, k, stream);
  }
  return launch_lanes<false>(rows, w, bias, *out, tokens, n, k, stream);
}

// x: token rows `ld` halves apart holding [gate (k) | up (k)]; y = (silu(gate) * up) @ w.T.
extern "C" int32_t mistralrs_v100_glu_gemv(const void *x, int32_t ld,
                                           const void *w, void *y,
                                           int32_t tokens, int32_t n, int32_t k,
                                           cudaStream_t stream) {
  const XRows rows = {static_cast<const __half *>(x), ld, k};
  SplitOut out = {};
  out.ptr[0] = static_cast<__half *>(y);
  out.start[1] = n;
  out.parts = 1;
  return launch_lanes<true>(rows, w, nullptr, out, tokens, n, k, stream);
}
