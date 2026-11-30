// Device side of the f16 row GEMV for decode batches on SM70: LANES lanes per output row with 16-byte weight loads,
// several in flight per lane, and f32 accumulation. cuBLAS and the generic GEMV read too little per load on Volta.
// The GLU variant reads x as [gate | up] rows and multiplies by silu(gate) * up on the fly.
#pragma once

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

constexpr int MAX_PARTS = 8;

// Output rows [start[p], start[p + 1]) go to their own buffer ptr[p] of [tokens, start[p + 1] - start[p]], so a fused
// projection reaches its consumers as contiguous tensors instead of strided column views.
struct SplitOut {
  __half *ptr[MAX_PARTS];
  int start[MAX_PARTS + 1];
  int parts;
};

namespace v100_gemv {

constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int HALVES_PER_VEC = 8;
constexpr int GEMV_WARPS = 4;
constexpr int GEMV_THREADS = GEMV_WARPS * WARP;
// Weights and the first token's x for this many vectors go out per lane before any math.
constexpr int VECS_IN_FLIGHT = 4;
constexpr int MAX_TOKENS = 8;
// Lanes per row are picked so each lane walks at least this many vectors.
constexpr int MIN_VECS_PER_LANE = 2;

// Lanes per row for a k-wide row.
inline int lanes_for(int k) {
  const int k_vecs = k / HALVES_PER_VEC;
  int lanes = 1;
  while (lanes < WARP && lanes * 2 * MIN_VECS_PER_LANE <= k_vecs) {
    lanes *= 2;
  }
  return lanes;
}

__device__ __forceinline__ float dot8(const uint4 &a, const uint4 &b) {
  const __half2 *ha = reinterpret_cast<const __half2 *>(&a);
  const __half2 *hb = reinterpret_cast<const __half2 *>(&b);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < HALVES_PER_VEC / 2; ++i) {
    const float2 fa = __half22float2(ha[i]);
    const float2 fb = __half22float2(hb[i]);
    acc = fmaf(fa.x, fb.x, acc);
    acc = fmaf(fa.y, fb.y, acc);
  }
  return acc;
}

// Token rows of x: `ld` halves apart; with GLU the up half starts `glu_offset` halves into each row.
struct XRows {
  const __half *x;
  int ld;
  int glu_offset;
};

// silu(gate) * up, rounded to f16 like a separate GLU kernel's output.
__device__ __forceinline__ uint4 glu8(const uint4 &gate, const uint4 &up) {
  const __half2 *g = reinterpret_cast<const __half2 *>(&gate);
  const __half2 *u = reinterpret_cast<const __half2 *>(&up);
  uint4 out;
  __half2 *o = reinterpret_cast<__half2 *>(&out);
#pragma unroll
  for (int i = 0; i < HALVES_PER_VEC / 2; ++i) {
    const float2 fg = __half22float2(g[i]);
    const float2 fu = __half22float2(u[i]);
    o[i] = __floats2half2_rn(fg.x / (1.0f + __expf(-fg.x)) * fu.x,
                             fg.y / (1.0f + __expf(-fg.y)) * fu.y);
  }
  return out;
}

template <bool GLU>
__device__ __forceinline__ uint4 load_x(const XRows &rows, int t, int c) {
  const __half *row = rows.x + (size_t)t * rows.ld;
  const uint4 a = __ldg(reinterpret_cast<const uint4 *>(row) + c);
  if constexpr (GLU) {
    return glu8(a, __ldg(reinterpret_cast<const uint4 *>(row + rows.glu_offset) + c));
  } else {
    return a;
  }
}

// Block number `block` of the GEMV: GEMV_THREADS / LANES output rows starting at block * (GEMV_THREADS / LANES).
// x: TOKENS rows of k (after the GLU); w: [n, k]; bias: [n] or null; out: the split buffers above.
template <int LANES, int TOKENS, bool GLU>
__device__ __forceinline__ void dense_gemv_block(XRows xr, const __half *__restrict__ w,
                                                 const __half *__restrict__ bias, SplitOut out,
                                                 int n, int k, int block) {
  constexpr int ROWS_PER_BLOCK = GEMV_THREADS / LANES;
  const int row = block * ROWS_PER_BLOCK + threadIdx.x / LANES;
  const int lane = threadIdx.x % LANES;
  const bool valid = row < n;
  const int k_vecs = k / HALVES_PER_VEC;
  const uint4 *wr = reinterpret_cast<const uint4 *>(w + (size_t)(valid ? row : 0) * k);

  float acc[TOKENS] = {};
  for (int base = 0; base < k_vecs; base += LANES * VECS_IN_FLIGHT) {
    uint4 wv[VECS_IN_FLIGHT], x0[VECS_IN_FLIGHT];
#pragma unroll
    for (int v = 0; v < VECS_IN_FLIGHT; ++v) {
      const int c = base + lane + v * LANES;
      if (valid && c < k_vecs) {
        wv[v] = __ldg(wr + c);
        x0[v] = load_x<GLU>(xr, 0, c);
      }
    }
#pragma unroll
    for (int v = 0; v < VECS_IN_FLIGHT; ++v) {
      const int c = base + lane + v * LANES;
      if (valid && c < k_vecs) {
        acc[0] += dot8(wv[v], x0[v]);
#pragma unroll
        for (int t = 1; t < TOKENS; ++t) {
          acc[t] += dot8(wv[v], load_x<GLU>(xr, t, c));
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < TOKENS; ++t) {
#pragma unroll
    for (int offset = LANES / 2; offset > 0; offset /= 2) {
      acc[t] += __shfl_xor_sync(FULL_MASK, acc[t], offset);
    }
  }
  if (!valid || lane != 0) {
    return;
  }
  const float b = bias != nullptr ? __half2float(bias[row]) : 0.0f;
  // Constant indices only: a runtime index into the argument struct would copy it to a per-thread stack.
  __half *dst = out.ptr[0];
  int first = 0;
  int width = out.start[1];
#pragma unroll
  for (int p = 1; p < MAX_PARTS; ++p) {
    if (p < out.parts && row >= out.start[p]) {
      dst = out.ptr[p];
      first = out.start[p];
      width = out.start[p + 1] - out.start[p];
    }
  }
  dst += row - first;
#pragma unroll
  for (int t = 0; t < TOKENS; ++t) {
    dst[(size_t)t * width] = __float2half_rn(acc[t] + b);
  }
}

__device__ __forceinline__ void write_split_elem(const SplitOut &out, int row, int t, __half val) {
  __half *dst = out.ptr[0];
  int first = 0;
  int width = out.start[1];
#pragma unroll
  for (int p = 1; p < MAX_PARTS; ++p) {
    if (p < out.parts && row >= out.start[p]) {
      dst = out.ptr[p];
      first = out.start[p];
      width = out.start[p + 1] - out.start[p];
    }
  }
  dst[(size_t)t * width + (row - first)] = val;
}

}  // namespace v100_gemv
