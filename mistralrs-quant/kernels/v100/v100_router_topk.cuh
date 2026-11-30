// Softmax top-k MoE routing on SM70, one warp per row. Experts are ranked on their raw logits (softmax is
// monotonic) through a 32-bit key that packs an order-preserving logit with the expert id, so every argmax
// step is one shuffle per level; only the selected logits go through exp.
#pragma once

#include <cfloat>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace v100_router {

constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int ID_BITS = 10;
constexpr int MAX_EXPERTS = 1 << ID_BITS;
constexpr int MAX_TOPK = WARP;
constexpr int ROWS_PER_BLOCK = 4;
constexpr unsigned int ID_MASK = (1u << ID_BITS) - 1;

// Slots per lane that hold n_experts, rounded up to a power of two: expert e lives in lane e % WARP, slot e / WARP.
inline int slots_for(int n_experts) {
  int slots = 1;
  while (slots * WARP < n_experts) {
    slots *= 2;
  }
  return slots;
}

struct RouterArgs {
  const __half *logits;  // [n_rows, n_experts]
  float *weights;        // [n_rows, top_k]
  uint32_t *ids;         // [n_rows, top_k]
  int n_rows;
  int n_experts;
  int top_k;
  bool renormalize;
  float output_scale;
};

// f16 logits widen to f32 with the low 13 mantissa bits zero, so dropping ID_BITS of them keeps the order exact.
__device__ __forceinline__ unsigned int order_key(float v, int expert) {
  unsigned int b = __float_as_uint(v);
  b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  // Ties go to the lower expert id, like the generic router.
  return (b & ~ID_MASK) | (unsigned int)(MAX_EXPERTS - 1 - expert);
}

// Row `row` of the logits, routed by the warp that this thread's `lane` belongs to; the row must exist.
template <int SLOTS>
__device__ __forceinline__ void router_topk_row(const RouterArgs &a, int row, int lane) {
  const __half *in = a.logits + (size_t)row * a.n_experts;
  float raw[SLOTS];
  unsigned int key[SLOTS];
  float row_max = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < SLOTS; ++i) {
    const int e = lane + i * WARP;
    float v = e < a.n_experts ? __half2float(in[e]) : -INFINITY;
    if (v != v) {
      v = -INFINITY;
    }
    raw[i] = v;
    key[i] = e < a.n_experts ? order_key(v, e) : 0u;
    row_max = fmaxf(row_max, v);
  }

  float my_raw = -INFINITY;
  uint32_t my_id = 0;
  for (int k = 0; k < a.top_k; ++k) {
    unsigned int best = key[0];
#pragma unroll
    for (int i = 1; i < SLOTS; ++i) {
      best = max(best, key[i]);
    }
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) {
      best = max(best, __shfl_xor_sync(FULL_MASK, best, o));
    }
    const int expert = MAX_EXPERTS - 1 - (int)(best & ID_MASK);
    const int owner = expert % WARP;
    const int slot = expert / WARP;
    float r = 0.0f;
#pragma unroll
    for (int i = 0; i < SLOTS; ++i) {
      if (lane == owner && i == slot) {
        r = raw[i];
        key[i] = 0u;
      }
    }
    r = __shfl_sync(FULL_MASK, r, owner);
    if (lane == k) {
      my_raw = r;
      my_id = (uint32_t)expert;
    }
  }

  float e = 0.0f;
  float denom;
  if (a.renormalize) {
    const float top_max = __shfl_sync(FULL_MASK, my_raw, 0);
    e = lane < a.top_k ? __expf(my_raw - top_max) : 0.0f;
    denom = e;
  } else {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) {
      row_max = fmaxf(row_max, __shfl_xor_sync(FULL_MASK, row_max, o));
    }
    denom = 0.0f;
#pragma unroll
    for (int i = 0; i < SLOTS; ++i) {
      denom += __expf(raw[i] - row_max);
    }
    e = lane < a.top_k ? __expf(my_raw - row_max) : 0.0f;
  }
#pragma unroll
  for (int o = WARP / 2; o > 0; o >>= 1) {
    denom += __shfl_xor_sync(FULL_MASK, denom, o);
  }
  if (lane < a.top_k) {
    a.weights[(size_t)row * a.top_k + lane] = e / denom * a.output_scale;
    a.ids[(size_t)row * a.top_k + lane] = my_id;
  }
}

}  // namespace v100_router
