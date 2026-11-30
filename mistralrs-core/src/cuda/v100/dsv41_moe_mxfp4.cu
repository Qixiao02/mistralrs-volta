#include <cmath>
#include <cstdint>
#include <cstring>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "v100_sm70_mma.cuh"

namespace {

constexpr int WARP = v100_sm70::SM70_WARP;
constexpr int TILE_ROWS = WARP;
constexpr int MXFP4_BLOCK = 32;
constexpr int NVFP4_GROUP = 16;
constexpr int HALVES_PER_VEC = 8;
constexpr int FLOATS_PER_VEC = 4;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int ROW0_LANE_MASK = 17;

constexpr int MAX_TOPK = 16;
constexpr int MAX_ROUTE_EXPERTS = 512;
constexpr int ROUTE_WARPS = 4;
constexpr int ROUTE_SLOTS = MAX_ROUTE_EXPERTS / WARP;
constexpr int ROUTE_NO_EXPERT = 0x7fffffff;
constexpr float ROUTE_NORM_EPS = 1e-20f;
constexpr int SCORE_SQRT_SOFTPLUS = 0;
constexpr int SCORE_SIGMOID = 1;
constexpr int SCORE_SOFTMAX = 2;
constexpr int DTYPE_F32 = 0;
constexpr int DTYPE_F16 = 1;
constexpr float SOFTPLUS_LINEAR_ABOVE = 20.0f;

constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2_HI = 0.693145751953125f;
constexpr float LN2_LO = 1.428606765330187e-06f;
constexpr float EXP_MIN_ARG = -88.0f;
constexpr float EXP_MAX_ARG = 88.0f;
constexpr int F32_MANTISSA_BITS = 23;
constexpr float LOG1P_TAYLOR_CUTOFF = 1e-4f;

constexpr int V100_SMS = 80;
constexpr int GATE_UP_SM_THREADS = 1024;
constexpr int GATE_UP_MAX_LAUNCH_BLOCKS = 16;
constexpr int GATE_UP_MAX_SPLIT = 32;
constexpr int GATE_UP_PAIR_SLICES = 2;
constexpr int GATE_UP_SHORT_TAIL = 4;
constexpr int GATE_UP_MIN_GROUPS_DECODE = 5;
constexpr int GATE_UP_MIN_GROUPS_PREFILL = 8;
constexpr int GATE_UP_PREFILL_BLOCKS = 320;
constexpr int GATE_UP_PREFILL_MAX_SPLIT = 8;

constexpr int DOWN_DECODE_MAX_TOKENS = 4;
constexpr int DOWN_KSPLIT_MAX_TOPK = 8;
constexpr int DOWN_MIN_BLOCKS = 2;
constexpr int MAX_GRID_Y = 65535;
constexpr uintptr_t ALIGN_16_MASK = 15u;
constexpr uintptr_t ALIGN_8_MASK = 7u;

constexpr int ROW_BLOCK = 8;
constexpr int WARP_ROW_BLOCKS = 4;
constexpr int WARP_M_ROWS = WARP_ROW_BLOCKS * ROW_BLOCK;
constexpr int PREFILL_BLOCK_M_SMALL = 32;
constexpr int PREFILL_BLOCK_M_LARGE = 64;
constexpr int W13_WARPS_N = 2;
constexpr int W13_BLOCK_COLS = W13_WARPS_N * TILE_ROWS;
constexpr int W2_WARPS_N = 4;
constexpr int W2_BLOCK_COLS = W2_WARPS_N * TILE_ROWS;
constexpr int PREFILL_M64_AVG_ROUTES_THRESHOLD = 48;
constexpr int SINGLE_DISPATCH_THREADS = 512;
constexpr int SINGLE_DISPATCH_WARPS = SINGLE_DISPATCH_THREADS / WARP;
constexpr int SINGLE_DISPATCH_MAX_SLOTS = 512;
constexpr int SINGLE_DISPATCH_MAX_ROUTES = 16384;
constexpr int MULTI_DISPATCH_THREADS = 256;
constexpr int MULTI_DISPATCH_WARPS = MULTI_DISPATCH_THREADS / WARP;
constexpr int FINALIZE_THREADS = 256;
constexpr int W13_SMALL_MIN_BLOCKS = 6;
constexpr int W13_LARGE_MIN_BLOCKS = 3;
constexpr int W2_SMALL_MIN_BLOCKS = 4;
constexpr int W2_LARGE_MIN_BLOCKS = 2;
constexpr int MAX_GROUPED_TILE_CTAS = 4 * V100_SMS;

__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Cody-Waite range reduction matches standard and fast-math builds.
__device__ __forceinline__ float exp_f32(float x) {
  if (x <= EXP_MIN_ARG) {
    return 0.0f;
  }
  x = fminf(x, EXP_MAX_ARG);
  const float n = rintf(__fmul_rn(x, LOG2E));
  float f = __fmaf_rn(n, -LN2_HI, x);
  f = __fmaf_rn(n, -LN2_LO, f);
  const float p = ex2_approx(__fmul_rn(f, LOG2E));
  return __int_as_float(__float_as_int(p) + static_cast<int>(n) * (1 << F32_MANTISSA_BITS));
}

__device__ __forceinline__ float log1p_safe(float e) {
  if (e < LOG1P_TAYLOR_CUTOFF) {
    return __fmul_rn(e, __fmaf_rn(-0.5f, e, 1.0f));
  }
  const float u = __fadd_rn(1.0f, e);
  const float d = __fsub_rn(u, 1.0f);
  return __fmul_rn(logf(u), __fdiv_rn(e, d));
}

__device__ __forceinline__ float sqrt_softplus_f32(float x) {
  const float sp = (x > SOFTPLUS_LINEAR_ABOVE) ? x : log1p_safe(exp_f32(x));
  return __fsqrt_rn(fmaxf(sp, 0.0f));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  if (x >= 0.0f) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, exp_f32(-x)));
  }
  const float e = exp_f32(x);
  return __fdiv_rn(e, __fadd_rn(1.0f, e));
}

__device__ __forceinline__ float silu_f32(float g) {
  if (g >= 0.0f) {
    return __fdiv_rn(g, __fadd_rn(1.0f, exp_f32(-g)));
  }
  const float e = exp_f32(g);
  return __fdiv_rn(__fmul_rn(g, e), __fadd_rn(1.0f, e));
}

__device__ __forceinline__ float clamped_swiglu_f32(float g, float u, float limit) {
  if (limit > 0.0f && isfinite(limit)) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  return __fmul_rn(silu_f32(g), u);
}

__device__ __forceinline__ void load_a16(const __half *x, int g16, uint4 &a01, uint4 &a23) {
  a01 = __ldg(reinterpret_cast<const uint4 *>(x + g16 * NVFP4_GROUP));
  a23 = __ldg(reinterpret_cast<const uint4 *>(x + g16 * NVFP4_GROUP + HALVES_PER_VEC));
}

__device__ __forceinline__ int row0_base(int lane) {
  return ((lane >> 2) & 3) * 8 | (((lane >> 1) & 1) << 1);
}

__device__ __forceinline__ void store_row0(float *dst, const float c[8], int lane) {
  if ((lane & ROW0_LANE_MASK) == 0) {
    const int base = row0_base(lane);
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
      for (int off = 0; off < 2; ++off) {
        dst[base | off | (pair << 2)] = c[pair * 4 + off];
      }
    }
  }
}

__device__ __forceinline__ void gate_up_group32(float cg[8], float cu[8], const uint2 *gw, const uint2 *uw,
                                                const uint8_t *gs, const uint8_t *us, const __half *xr, int g32) {
  const __half2 sg = v100_sm70::mxfp4_e8m0_half2(__ldg(gs + g32 * WARP));
  const __half2 su = v100_sm70::mxfp4_e8m0_half2(__ldg(us + g32 * WARP));
  const int g_even = g32 * 2;
  const int g_odd = g_even + 1;
  uint4 a01, a23;
  load_a16(xr, g_even, a01, a23);
  v100_sm70::mma_mxfp4_group16_rc(cg, __ldcs(gw + g_even * WARP), sg, a01, a23);
  v100_sm70::mma_mxfp4_group16_rc(cu, __ldcs(uw + g_even * WARP), su, a01, a23);
  load_a16(xr, g_odd, a01, a23);
  v100_sm70::mma_mxfp4_group16_rc(cg, __ldcs(gw + g_odd * WARP), sg, a01, a23);
  v100_sm70::mma_mxfp4_group16_rc(cu, __ldcs(uw + g_odd * WARP), su, a01, a23);
}

__device__ __forceinline__ void down_group32(float c[8], const uint2 *wp, const uint8_t *sp, const __half *xr,
                                             int g32) {
  const __half2 sc = v100_sm70::mxfp4_e8m0_half2(__ldg(sp + g32 * WARP));
  const int g_even = g32 * 2;
  const int g_odd = g_even + 1;
  uint4 a01, a23;
  load_a16(xr, g_even, a01, a23);
  v100_sm70::mma_mxfp4_group16_rc(c, __ldcs(wp + g_even * WARP), sc, a01, a23);
  load_a16(xr, g_odd, a01, a23);
  v100_sm70::mma_mxfp4_group16_rc(c, __ldcs(wp + g_odd * WARP), sc, a01, a23);
}

__device__ __forceinline__ int resolve_slot(const int32_t *slot_of_expert, uint32_t expert, int experts,
                                            int expert_base, int local_experts, int eff_slots) {
  if (expert >= static_cast<uint32_t>(experts)) {
    return -1;
  }
  const int rel = static_cast<int>(expert) - expert_base;
  if (rel < 0 || rel >= local_experts) {
    return -1;
  }
  const int slot = (slot_of_expert != nullptr) ? __ldg(slot_of_expert + rel) : rel;
  return (slot >= 0 && slot < eff_slots) ? slot : -1;
}

__device__ __forceinline__ float load_logit_elem(const float *row, int e) {
  return __ldg(row + e);
}

__device__ __forceinline__ float load_logit_elem(const __half *row, int e) {
  return __half2float(__ldg(row + e));
}

template <typename LogitT>
__global__ void __launch_bounds__(ROUTE_WARPS *WARP)
    dsv41_mxfp4_route_topk_kernel(const LogitT *__restrict__ logits, const float *__restrict__ bias,
                                  uint32_t *__restrict__ ids, float *__restrict__ weights, int tokens, int experts,
                                  int topk, int score_func, int norm_topk, float scale) {
  __shared__ float s_score[ROUTE_WARPS][MAX_ROUTE_EXPERTS];
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int token = static_cast<int>(blockIdx.x) * ROUTE_WARPS + warp;
  if (token >= tokens) {
    return;
  }
  const LogitT *logits_row = logits + static_cast<size_t>(token) * experts;
  float sel[ROUTE_SLOTS];

  if (score_func == SCORE_SOFTMAX) {
    float lmax = -INFINITY;
#pragma unroll
    for (int i = 0; i < ROUTE_SLOTS; ++i) {
      const int e = lane + WARP * i;
      if (e < experts) {
        const float x = load_logit_elem(logits_row, e);
        sel[i] = x;
        lmax = fmaxf(lmax, x);
      } else {
        sel[i] = -INFINITY;
      }
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
      lmax = fmaxf(lmax, __shfl_xor_sync(FULL_MASK, lmax, offset));
    }
    if (!isfinite(lmax)) {
      lmax = 0.0f;
    }
    float lsum = 0.0f;
#pragma unroll
    for (int i = 0; i < ROUTE_SLOTS; ++i) {
      const int e = lane + WARP * i;
      float s = 0.0f;
      if (e < experts) {
        s = exp_f32(__fsub_rn(sel[i], lmax));
        lsum = __fadd_rn(lsum, s);
      }
      sel[i] = s;
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
      lsum = __fadd_rn(lsum, __shfl_xor_sync(FULL_MASK, lsum, offset));
    }
#pragma unroll
    for (int i = 0; i < ROUTE_SLOTS; ++i) {
      const int e = lane + WARP * i;
      if (e < experts) {
        const float s = __fdiv_rn(sel[i], lsum);
        s_score[warp][e] = s;
        sel[i] = (bias != nullptr) ? __fadd_rn(s, __ldg(bias + e)) : s;
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < ROUTE_SLOTS; ++i) {
      const int e = lane + WARP * i;
      if (e < experts) {
        const float x = load_logit_elem(logits_row, e);
        const float s = (score_func == SCORE_SIGMOID) ? sigmoid_f32(x) : sqrt_softplus_f32(x);
        s_score[warp][e] = s;
        sel[i] = (bias != nullptr) ? __fadd_rn(s, __ldg(bias + e)) : s;
      } else {
        sel[i] = -INFINITY;
      }
    }
  }

  uint32_t taken = 0u;
  int top_e = 0;
  float top_s = 0.0f;
  float sum = 0.0f;
  for (int r = 0; r < topk; ++r) {
    float best = -INFINITY;
    int best_e = ROUTE_NO_EXPERT;
#pragma unroll
    for (int i = 0; i < ROUTE_SLOTS; ++i) {
      const int e = lane + WARP * i;
      if (e < experts && ((taken >> i) & 1u) == 0u && (best_e == ROUTE_NO_EXPERT || sel[i] > best)) {
        best = sel[i];
        best_e = e;
      }
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
      const float other = __shfl_xor_sync(FULL_MASK, best, offset);
      const int other_e = __shfl_xor_sync(FULL_MASK, best_e, offset);
      if (other_e != ROUTE_NO_EXPERT &&
          (best_e == ROUTE_NO_EXPERT || other > best || (other == best && other_e < best_e))) {
        best = other;
        best_e = other_e;
      }
    }
    if ((best_e & (WARP - 1)) == lane) {
      taken |= (1u << (best_e / WARP));
    }
    const float picked = s_score[warp][best_e];
    sum = __fadd_rn(sum, picked);
    if (lane == r) {
      top_e = best_e;
      top_s = picked;
    }
  }

  if (lane < topk) {
    const size_t out_idx = static_cast<size_t>(token) * topk + lane;
    ids[out_idx] = static_cast<uint32_t>(top_e);
    float w = top_s;
    if (norm_topk != 0 && topk > 1) {
      w = __fdiv_rn(w, __fadd_rn(sum, ROUTE_NORM_EPS));
    }
    weights[out_idx] = __fmul_rn(w, scale);
  }
}

constexpr int gate_up_min_blocks(int threads) {
  const int blocks = GATE_UP_SM_THREADS / threads;
  return blocks < GATE_UP_MAX_LAUNCH_BLOCKS ? blocks : GATE_UP_MAX_LAUNCH_BLOCKS;
}

}  // namespace

struct Dsv41Mxfp4GateUpArgs {
  const void *x;
  const uint8_t *w1_weight;
  const uint8_t *w1_scales;
  const float *w1_row_scales;
  const uint8_t *w3_weight;
  const uint8_t *w3_scales;
  const float *w3_row_scales;
  const uint32_t *ids;
  const float *topk_weights;
  const int32_t *slot_of_expert;
  void *act;
  int32_t tokens;
  int32_t experts;
  int32_t slots;
  int32_t topk;
  int32_t hidden;
  int32_t inter;
  float swiglu_limit;
  int32_t fold_weight;
  int32_t expert_base;
  int32_t local_experts;
};

struct Dsv41Mxfp4DownArgs {
  const void *act;
  const uint8_t *w2_weight;
  const uint8_t *w2_scales;
  const float *w2_row_scales;
  const uint32_t *ids;
  const float *topk_weights;
  const int32_t *slot_of_expert;
  const float *shared_out;
  float *out;
  int32_t tokens;
  int32_t experts;
  int32_t slots;
  int32_t topk;
  int32_t hidden;
  int32_t inter;
  int32_t weight_folded;
  int32_t expert_base;
  int32_t local_experts;
};

struct Dsv41Mxfp4ForwardArgs {
  const void *x;
  const uint8_t *w1_weight;
  const uint8_t *w1_scales;
  const float *w1_row_scales;
  const uint8_t *w3_weight;
  const uint8_t *w3_scales;
  const float *w3_row_scales;
  const uint8_t *w2_weight;
  const uint8_t *w2_scales;
  const float *w2_row_scales;
  const uint32_t *ids;
  const float *topk_weights;
  const int32_t *slot_of_expert;
  const float *shared_out;
  void *act;
  float *out;
  int32_t tokens;
  int32_t experts;
  int32_t slots;
  int32_t topk;
  int32_t hidden;
  int32_t inter;
  float swiglu_limit;
  int32_t fold_weight;
  int32_t expert_base;
  int32_t local_experts;
};

struct Dsv41Mxfp4PrefillArgs {
  const void *x;
  const uint8_t *w1_weight;
  const uint8_t *w1_scales;
  const float *w1_row_scales;
  const uint8_t *w3_weight;
  const uint8_t *w3_scales;
  const float *w3_row_scales;
  const uint8_t *w2_weight;
  const uint8_t *w2_scales;
  const float *w2_row_scales;
  const uint32_t *ids;
  const float *topk_weights;
  const int32_t *slot_of_expert;
  const void *shared_out;
  void *act;
  float *slice_buf;
  int32_t *sorted_route_ids;
  int32_t *route_to_pos;
  int32_t *tile_expert_slot;
  int32_t *tile_m_start;
  int32_t *tile_m_count;
  int32_t *dispatch_scratch;
  float *out;
  int32_t tokens;
  int32_t experts;
  int32_t slots;
  int32_t topk;
  int32_t hidden;
  int32_t inter;
  int32_t max_tokens;
  int32_t slice_buf_floats;
  int32_t shared_dtype;
  int32_t fold_weight;
  float swiglu_limit;
  int32_t block_m_override;
  int32_t expert_base;
  int32_t local_experts;
  int32_t atomic_free;
};

namespace {

template <int SPLIT, int SLICES>
__global__ void __launch_bounds__((SPLIT / SLICES) * WARP, gate_up_min_blocks((SPLIT / SLICES) * WARP))
    dsv41_mxfp4_gate_up_kernel(Dsv41Mxfp4GateUpArgs a) {
  constexpr int WARPS = SPLIT / SLICES;
  __shared__ float part[2][SPLIT][TILE_ROWS];
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int tile = static_cast<int>(blockIdx.x);
  const int routes = a.tokens * a.topk;
  const int groups32 = a.hidden / MXFP4_BLOCK;
  const int groups16 = groups32 * 2;
  const int per = (groups32 + SPLIT - 1) / SPLIT;
  const __half *x_ptr = static_cast<const __half *>(a.x);
  __half *act_ptr = static_cast<__half *>(a.act);

  for (int route = static_cast<int>(blockIdx.y); route < routes; route += static_cast<int>(gridDim.y)) {
    const int local_experts = (a.local_experts > 0) ? a.local_experts : (a.experts - a.expert_base);
    const int eff_slots = (a.slots > 0) ? a.slots : local_experts;
    const int slot = resolve_slot(a.slot_of_expert, a.ids[route], a.experts, a.expert_base, local_experts, eff_slots);
    if (slot < 0) {
      if (warp == 0) {
        act_ptr[static_cast<size_t>(route) * a.inter + static_cast<size_t>(tile) * TILE_ROWS + lane] =
            __float2half_rn(0.0f);
      }
    } else {
      const size_t row0 = static_cast<size_t>(slot) * a.inter + static_cast<size_t>(tile) * TILE_ROWS;
      const uint2 *gw = reinterpret_cast<const uint2 *>(a.w1_weight) + row0 * groups16 + lane;
      const uint2 *uw = reinterpret_cast<const uint2 *>(a.w3_weight) + row0 * groups16 + lane;
      const uint8_t *gs = a.w1_scales + row0 * groups32 + lane;
      const uint8_t *us = a.w3_scales + row0 * groups32 + lane;
      const int token = route / a.topk;
      const __half *xr = x_ptr + static_cast<size_t>(token) * a.hidden;

#pragma unroll
      for (int s = 0; s < SLICES; ++s) {
        const int slice = s * WARPS + warp;
        const int g0 = slice * per;
        const int g1 = min(groups32, (slice + 1) * per);
        float cg[8] = {};
        float cu[8] = {};
        for (int g32 = g0; g32 < g1; ++g32) {
          gate_up_group32(cg, cu, gw, uw, gs, us, xr, g32);
        }
        store_row0(part[0][slice], cg, lane);
        store_row0(part[1][slice], cu, lane);
      }

      float rs_g = 0.0f;
      float rs_u = 0.0f;
      float rw = 1.0f;
      if (warp == 0) {
        rs_g = __ldg(a.w1_row_scales + row0 + lane);
        rs_u = __ldg(a.w3_row_scales + row0 + lane);
        if (a.fold_weight != 0) {
          rw = __ldg(a.topk_weights + route);
        }
      }
      __syncthreads();

      if (warp == 0) {
        float g = 0.0f;
        float u = 0.0f;
#pragma unroll
        for (int i = 0; i < SPLIT; ++i) {
          g = __fadd_rn(g, part[0][i][lane]);
          u = __fadd_rn(u, part[1][i][lane]);
        }
        g = __fmul_rn(g, rs_g);
        u = __fmul_rn(u, rs_u);
        float y = clamped_swiglu_f32(g, u, a.swiglu_limit);
        if (a.fold_weight != 0) {
          y = __fmul_rn(y, rw);
        }
        act_ptr[static_cast<size_t>(route) * a.inter + static_cast<size_t>(tile) * TILE_ROWS + lane] =
            __float2half_rn(y);
      }
    }
    if (routes > static_cast<int>(gridDim.y)) {
      __syncthreads();
    }
  }
}

template <int KSPLIT>
__global__ void __launch_bounds__(MAX_TOPK *WARP, DOWN_MIN_BLOCKS)
    dsv41_mxfp4_down_sum_kernel(Dsv41Mxfp4DownArgs a) {
  __shared__ float part[MAX_TOPK][TILE_ROWS];
  __shared__ float s_rscale[KSPLIT > 1 ? DOWN_KSPLIT_MAX_TOPK : 1][TILE_ROWS];
  __shared__ float s_weight[KSPLIT > 1 ? DOWN_KSPLIT_MAX_TOPK : 1];

  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int k_idx = warp / KSPLIT;
  const int ks = warp % KSPLIT;
  const int tile = static_cast<int>(blockIdx.x);
  const int col = tile * TILE_ROWS + lane;
  const int groups32 = a.inter / MXFP4_BLOCK;
  const int groups16 = groups32 * 2;
  const int per = (groups32 + KSPLIT - 1) / KSPLIT;
  const int g0 = ks * per;
  const int g1 = min(groups32, (ks + 1) * per);
  const int local_experts = (a.local_experts > 0) ? a.local_experts : (a.experts - a.expert_base);
  const int eff_slots = (a.slots > 0) ? a.slots : local_experts;
  const __half *act_ptr = static_cast<const __half *>(a.act);
  const bool writer = (lane & ROW0_LANE_MASK) == 0;
  const int base = row0_base(lane);

  for (int token = static_cast<int>(blockIdx.y); token < a.tokens; token += static_cast<int>(gridDim.y)) {
    const int route = token * a.topk + k_idx;
    const int slot = resolve_slot(a.slot_of_expert, a.ids[route], a.experts, a.expert_base, local_experts, eff_slots);
    const float rw = (a.weight_folded != 0) ? 1.0f : __ldg(a.topk_weights + route);
    if constexpr (KSPLIT > 1) {
      if (ks == 0 && lane == 0) {
        s_weight[k_idx] = (slot >= 0) ? rw : 0.0f;
      }
    }

    if (slot >= 0) {
      const size_t row0 = static_cast<size_t>(slot) * a.hidden + static_cast<size_t>(tile) * TILE_ROWS;
      const uint2 *wp = reinterpret_cast<const uint2 *>(a.w2_weight) + row0 * groups16 + lane;
      const uint8_t *sp = a.w2_scales + row0 * groups32 + lane;
      const __half *xr = act_ptr + static_cast<size_t>(route) * a.inter;
      float c[8] = {};
      for (int g32 = g0; g32 < g1; ++g32) {
        down_group32(c, wp, sp, xr, g32);
      }
      if constexpr (KSPLIT == 1) {
        if (writer) {
          const float *rs_ptr = a.w2_row_scales + row0 + base;
          const float r0 = __ldg(rs_ptr);
          const float r1 = __ldg(rs_ptr + 1);
          const float r4 = __ldg(rs_ptr + 4);
          const float r5 = __ldg(rs_ptr + 5);
          part[k_idx][base] = __fmul_rn(__fmul_rn(c[0], r0), rw);
          part[k_idx][base | 1] = __fmul_rn(__fmul_rn(c[1], r1), rw);
          part[k_idx][base | 4] = __fmul_rn(__fmul_rn(c[4], r4), rw);
          part[k_idx][base | 5] = __fmul_rn(__fmul_rn(c[5], r5), rw);
        }
      } else {
        store_row0(part[warp], c, lane);
        if (ks == 0 && writer) {
          const float *rs_ptr = a.w2_row_scales + row0 + base;
          s_rscale[k_idx][base] = __ldg(rs_ptr);
          s_rscale[k_idx][base | 1] = __ldg(rs_ptr + 1);
          s_rscale[k_idx][base | 4] = __ldg(rs_ptr + 4);
          s_rscale[k_idx][base | 5] = __ldg(rs_ptr + 5);
        }
      }
    } else if (writer) {
      part[warp][base] = 0.0f;
      part[warp][base | 1] = 0.0f;
      part[warp][base | 4] = 0.0f;
      part[warp][base | 5] = 0.0f;
      if constexpr (KSPLIT > 1) {
        if (ks == 0) {
          s_rscale[k_idx][base] = 0.0f;
          s_rscale[k_idx][base | 1] = 0.0f;
          s_rscale[k_idx][base | 4] = 0.0f;
          s_rscale[k_idx][base | 5] = 0.0f;
        }
      }
    }

    __syncthreads();

    if (warp == 0) {
      float total = 0.0f;
      if constexpr (KSPLIT == 1) {
        for (int r = 0; r < a.topk; ++r) {
          total = __fadd_rn(total, part[r][lane]);
        }
      } else {
        for (int r = 0; r < a.topk; ++r) {
          const float psum = __fadd_rn(part[r * KSPLIT][lane], part[r * KSPLIT + 1][lane]);
          total = __fmaf_rn(__fmul_rn(psum, s_rscale[r][lane]), s_weight[r], total);
        }
      }
      if (a.shared_out != nullptr) {
        total = __fadd_rn(total, a.shared_out[static_cast<size_t>(token) * a.hidden + col]);
      }
      a.out[static_cast<size_t>(token) * a.hidden + col] = total;
    }

    if (a.tokens > static_cast<int>(gridDim.y)) {
      __syncthreads();
    }
  }
}

__global__ void __launch_bounds__(SINGLE_DISPATCH_THREADS)
    dsv41_mxfp4_prefill_dispatch_single_cta_kernel(const uint32_t *__restrict__ ids,
                                                   const int32_t *__restrict__ slot_of_expert,
                                                   int32_t *__restrict__ sorted_route_ids,
                                                   int32_t *__restrict__ route_to_pos,
                                                   int32_t *__restrict__ tile_expert_slot,
                                                   int32_t *__restrict__ tile_m_start,
                                                   int32_t *__restrict__ tile_m_count,
                                                   int32_t *__restrict__ dispatch_scratch, int routes, int experts,
                                                   int expert_base, int local_experts, int eff_slots, int block_m) {
  __shared__ int s_counts[SINGLE_DISPATCH_MAX_SLOTS];
  __shared__ int s_cursors[SINGLE_DISPATCH_MAX_SLOTS];
  __shared__ int s_warp_rows[SINGLE_DISPATCH_WARPS];
  __shared__ int s_warp_tiles[SINGLE_DISPATCH_WARPS];

  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  s_counts[tid] = 0;
  __syncthreads();

  for (int r = tid; r < routes; r += SINGLE_DISPATCH_THREADS) {
    const int slot = resolve_slot(slot_of_expert, __ldg(ids + r), experts, expert_base, local_experts, eff_slots);
    if (slot >= 0) {
      atomicAdd(&s_counts[slot], 1);
    }
  }
  __syncthreads();

  const int rows = (tid < eff_slots) ? s_counts[tid] : 0;
  const int tiles = (rows + block_m - 1) / block_m;
  int r_inc = rows;
  int t_inc = tiles;
#pragma unroll
  for (int off = 1; off < WARP; off <<= 1) {
    const int nr = __shfl_up_sync(FULL_MASK, r_inc, off);
    const int nt = __shfl_up_sync(FULL_MASK, t_inc, off);
    if (lane >= off) {
      r_inc += nr;
      t_inc += nt;
    }
  }
  if (lane == WARP - 1) {
    s_warp_rows[warp] = r_inc;
    s_warp_tiles[warp] = t_inc;
  }
  __syncthreads();

  if (warp == 0) {
    int wr = (lane < SINGLE_DISPATCH_WARPS) ? s_warp_rows[lane] : 0;
    int wt = (lane < SINGLE_DISPATCH_WARPS) ? s_warp_tiles[lane] : 0;
#pragma unroll
    for (int off = 1; off < SINGLE_DISPATCH_WARPS; off <<= 1) {
      const int nr = __shfl_up_sync(FULL_MASK, wr, off);
      const int nt = __shfl_up_sync(FULL_MASK, wt, off);
      if (lane >= off) {
        wr += nr;
        wt += nt;
      }
    }
    if (lane < SINGLE_DISPATCH_WARPS) {
      s_warp_rows[lane] = wr;
      s_warp_tiles[lane] = wt;
    }
  }
  __syncthreads();

  const int base_r = ((warp > 0) ? s_warp_rows[warp - 1] : 0) + (r_inc - rows);
  const int base_t = ((warp > 0) ? s_warp_tiles[warp - 1] : 0) + (t_inc - tiles);
  if (tid < eff_slots) {
    s_cursors[tid] = base_r;
    for (int t = 0; t < tiles; ++t) {
      const int m_off = t * block_m;
      tile_expert_slot[base_t + t] = tid;
      tile_m_start[base_t + t] = base_r + m_off;
      tile_m_count[base_t + t] = min(block_m, rows - m_off);
    }
  }
  if (tid == 0) {
    dispatch_scratch[0] = s_warp_tiles[SINGLE_DISPATCH_WARPS - 1];
    dispatch_scratch[1] = s_warp_rows[SINGLE_DISPATCH_WARPS - 1];
  }
  __syncthreads();

  for (int r = tid; r < routes; r += SINGLE_DISPATCH_THREADS) {
    const int slot = resolve_slot(slot_of_expert, __ldg(ids + r), experts, expert_base, local_experts, eff_slots);
    if (slot >= 0) {
      const int pos = atomicAdd(&s_cursors[slot], 1);
      sorted_route_ids[pos] = r;
      if (route_to_pos != nullptr) {
        route_to_pos[r] = pos;
      }
    } else if (route_to_pos != nullptr) {
      route_to_pos[r] = -1;
    }
  }
}

__global__ void __launch_bounds__(MULTI_DISPATCH_THREADS)
    dsv41_mxfp4_prefill_zero_counts_kernel(int32_t *__restrict__ counts, int eff_slots) {
  const int i = static_cast<int>(blockIdx.x) * MULTI_DISPATCH_THREADS + static_cast<int>(threadIdx.x);
  if (i < eff_slots) {
    counts[i] = 0;
  }
}

__global__ void __launch_bounds__(MULTI_DISPATCH_THREADS)
    dsv41_mxfp4_prefill_count_kernel(const uint32_t *__restrict__ ids, const int32_t *__restrict__ slot_of_expert,
                                     int32_t *__restrict__ counts, int routes, int experts, int expert_base,
                                     int local_experts, int eff_slots) {
  const int r = static_cast<int>(blockIdx.x) * MULTI_DISPATCH_THREADS + static_cast<int>(threadIdx.x);
  if (r < routes) {
    const int slot = resolve_slot(slot_of_expert, __ldg(ids + r), experts, expert_base, local_experts, eff_slots);
    if (slot >= 0) {
      atomicAdd(counts + slot, 1);
    }
  }
}

__global__ void __launch_bounds__(MULTI_DISPATCH_THREADS)
    dsv41_mxfp4_prefill_scan_tiles_kernel(const int32_t *__restrict__ counts, int32_t *__restrict__ cursors,
                                          int32_t *__restrict__ tile_expert_slot, int32_t *__restrict__ tile_m_start,
                                          int32_t *__restrict__ tile_m_count, int32_t *__restrict__ header,
                                          int eff_slots, int block_m) {
  __shared__ int s_warp_rows[MULTI_DISPATCH_WARPS];
  __shared__ int s_warp_tiles[MULTI_DISPATCH_WARPS];
  __shared__ int carry[2];

  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  if (tid < 2) {
    carry[tid] = 0;
  }
  __syncthreads();

  for (int s0 = 0; s0 < eff_slots; s0 += MULTI_DISPATCH_THREADS) {
    const int s = s0 + tid;
    const int rows = (s < eff_slots) ? counts[s] : 0;
    const int tiles = (rows + block_m - 1) / block_m;
    int r_inc = rows;
    int t_inc = tiles;
#pragma unroll
    for (int off = 1; off < WARP; off <<= 1) {
      const int nr = __shfl_up_sync(FULL_MASK, r_inc, off);
      const int nt = __shfl_up_sync(FULL_MASK, t_inc, off);
      if (lane >= off) {
        r_inc += nr;
        t_inc += nt;
      }
    }
    if (lane == WARP - 1) {
      s_warp_rows[warp] = r_inc;
      s_warp_tiles[warp] = t_inc;
    }
    __syncthreads();

    if (warp == 0) {
      int wr = (lane < MULTI_DISPATCH_WARPS) ? s_warp_rows[lane] : 0;
      int wt = (lane < MULTI_DISPATCH_WARPS) ? s_warp_tiles[lane] : 0;
#pragma unroll
      for (int off = 1; off < MULTI_DISPATCH_WARPS; off <<= 1) {
        const int nr = __shfl_up_sync(FULL_MASK, wr, off);
        const int nt = __shfl_up_sync(FULL_MASK, wt, off);
        if (lane >= off) {
          wr += nr;
          wt += nt;
        }
      }
      if (lane < MULTI_DISPATCH_WARPS) {
        s_warp_rows[lane] = wr;
        s_warp_tiles[lane] = wt;
      }
    }
    __syncthreads();

    const int base_r = carry[0] + ((warp > 0) ? s_warp_rows[warp - 1] : 0) + (r_inc - rows);
    const int base_t = carry[1] + ((warp > 0) ? s_warp_tiles[warp - 1] : 0) + (t_inc - tiles);
    if (s < eff_slots) {
      cursors[s] = base_r;
      for (int t = 0; t < tiles; ++t) {
        const int m_off = t * block_m;
        tile_expert_slot[base_t + t] = s;
        tile_m_start[base_t + t] = base_r + m_off;
        tile_m_count[base_t + t] = min(block_m, rows - m_off);
      }
    }
    __syncthreads();
    if (tid == 0) {
      carry[0] += s_warp_rows[MULTI_DISPATCH_WARPS - 1];
      carry[1] += s_warp_tiles[MULTI_DISPATCH_WARPS - 1];
    }
    __syncthreads();
  }

  if (tid == 0) {
    header[0] = carry[1];
    header[1] = carry[0];
  }
}

__global__ void __launch_bounds__(MULTI_DISPATCH_THREADS)
    dsv41_mxfp4_prefill_scatter_kernel(const uint32_t *__restrict__ ids, const int32_t *__restrict__ slot_of_expert,
                                       int32_t *__restrict__ cursors, int32_t *__restrict__ sorted_route_ids,
                                       int32_t *__restrict__ route_to_pos, int routes, int experts, int expert_base,
                                       int local_experts, int eff_slots) {
  const int r = static_cast<int>(blockIdx.x) * MULTI_DISPATCH_THREADS + static_cast<int>(threadIdx.x);
  if (r < routes) {
    const int slot = resolve_slot(slot_of_expert, __ldg(ids + r), experts, expert_base, local_experts, eff_slots);
    if (slot >= 0) {
      const int pos = atomicAdd(cursors + slot, 1);
      sorted_route_ids[pos] = r;
      if (route_to_pos != nullptr) {
        route_to_pos[r] = pos;
      }
    } else if (route_to_pos != nullptr) {
      route_to_pos[r] = -1;
    }
  }
}

template <int WARPS_M, int WARPS_N>
struct PrefillStage {
  static constexpr int WARPS = WARPS_M * WARPS_N;
  static constexpr int THREADS = WARPS * WARP;
  static constexpr int ROWS = WARPS_M * WARP_M_ROWS;
  static constexpr int COLS = WARPS_N * TILE_ROWS;
  static constexpr int ROW_VECS = MXFP4_BLOCK / HALVES_PER_VEC;
  static constexpr int VECS = (ROWS * ROW_VECS) / THREADS;
  static constexpr int STAGE_VEC4S = v100_sm70::smem_stage_vec4s(ROWS);
  static constexpr int OUT_HALF_LD = COLS + HALVES_PER_VEC;
  static constexpr int OUT_ROW_VECS = COLS / HALVES_PER_VEC;
  static constexpr int OUT_F32_LD = COLS + 1;
  static constexpr int STAGE_BYTES = 2 * STAGE_VEC4S * static_cast<int>(sizeof(uint4));
  static constexpr int OUT_HALF_BYTES = ROWS * OUT_HALF_LD * static_cast<int>(sizeof(__half));
  static constexpr int OUT_F32_BYTES = ROWS * OUT_F32_LD * static_cast<int>(sizeof(float));
  static constexpr int W13_UNION_VEC4S =
      ((STAGE_BYTES >= OUT_HALF_BYTES ? STAGE_BYTES : OUT_HALF_BYTES) + 15) / 16;
  static constexpr int W2_UNION_VEC4S =
      ((STAGE_BYTES >= OUT_F32_BYTES ? STAGE_BYTES : OUT_F32_BYTES) + 15) / 16;
  static constexpr int W13_MIN_CTA = (WARPS_M == 1) ? W13_SMALL_MIN_BLOCKS : W13_LARGE_MIN_BLOCKS;
  static constexpr int W2_MIN_CTA = (WARPS_M == 1) ? W2_SMALL_MIN_BLOCKS : W2_LARGE_MIN_BLOCKS;
  static_assert(VECS * THREADS == ROWS * ROW_VECS, "stage vectors must partition evenly across threads");
};

template <typename S>
__device__ __forceinline__ void load_x_stage(uint4 reg[S::VECS], const __half *x, const int tok[S::VECS], int k,
                                             int k0) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < S::VECS; ++i) {
    const int v = tid + i * S::THREADS;
    const int slot4 = v & (S::ROW_VECS - 1);
    reg[i] = (tok[i] >= 0)
                 ? __ldg(reinterpret_cast<const uint4 *>(
                       x + static_cast<size_t>(tok[i]) * k + k0 + slot4 * HALVES_PER_VEC))
                 : make_uint4(0, 0, 0, 0);
  }
}

template <typename S>
__device__ __forceinline__ void load_act_stage(uint4 reg[S::VECS], const __half *act, int m_start, int m_count, int k,
                                               int k0) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < S::VECS; ++i) {
    const int v = tid + i * S::THREADS;
    const int row = v / S::ROW_VECS;
    const int slot4 = v & (S::ROW_VECS - 1);
    reg[i] = (row < m_count)
                 ? __ldg(reinterpret_cast<const uint4 *>(
                       act + static_cast<size_t>(m_start + row) * k + k0 + slot4 * HALVES_PER_VEC))
                 : make_uint4(0, 0, 0, 0);
  }
}

template <typename S>
__device__ __forceinline__ void store_stage_idx17(uint4 *stage_buf, const uint4 reg[S::VECS]) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < S::VECS; ++i) {
    const int v = tid + i * S::THREADS;
    const int row = v / S::ROW_VECS;
    const int slot4 = v & (S::ROW_VECS - 1);
    stage_buf[v100_sm70::smem_idx17(row, slot4)] = reg[i];
  }
}

__device__ __forceinline__ void load_lane_row_scales(float rs[4], const float *row_scales, size_t row0, int lane) {
  const int qp = (lane >> 2) & 3;
  const float *p = row_scales + row0 + qp * 8 + 2 * ((lane >> 1) & 1);
  rs[0] = __ldg(p);
  rs[1] = __ldg(p + 1);
  rs[2] = __ldg(p + 4);
  rs[3] = __ldg(p + 5);
}

__device__ __forceinline__ void mma_decoded_b(float c[8], const uint4 &a01, const uint4 &a23, const __half2 d[8]) {
  const uint32_t *b = reinterpret_cast<const uint32_t *>(d);
  v100_sm70::mma_m8n8k4_rc(c, a01.x, a01.y, b[0], b[1]);
  v100_sm70::mma_m8n8k4_rc(c, a01.z, a01.w, b[2], b[3]);
  v100_sm70::mma_m8n8k4_rc(c, a23.x, a23.y, b[4], b[5]);
  v100_sm70::mma_m8n8k4_rc(c, a23.z, a23.w, b[6], b[7]);
}

template <int WARPS_M, int WARPS_N>
__global__ void __launch_bounds__(PrefillStage<WARPS_M, WARPS_N>::THREADS, PrefillStage<WARPS_M, WARPS_N>::W13_MIN_CTA)
    dsv41_mxfp4_w13_swiglu_pipelined_kernel(
        const __half *__restrict__ x, const uint8_t *__restrict__ w1_weight, const uint8_t *__restrict__ w1_scales,
        const float *__restrict__ w1_row_scales, const uint8_t *__restrict__ w3_weight,
        const uint8_t *__restrict__ w3_scales, const float *__restrict__ w3_row_scales,
        const float *__restrict__ topk_weights, const int32_t *__restrict__ sorted_route_ids,
        const int32_t *__restrict__ tile_expert_slot, const int32_t *__restrict__ tile_m_start,
        const int32_t *__restrict__ tile_m_count, const int32_t *__restrict__ dispatch_header,
        __half *__restrict__ act, int topk, int hidden, int inter, float swiglu_limit, int fold_weight) {
  using S = PrefillStage<WARPS_M, WARPS_N>;
  __shared__ __align__(16) uint4 sh_raw[S::W13_UNION_VEC4S];
  __shared__ float s_rw[S::ROWS];

  const int active_tiles = __ldg(dispatch_header);
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int warp_m = (WARPS_M == 1) ? 0 : (warp / WARPS_N);
  const int warp_n = (WARPS_M == 1) ? warp : (warp % WARPS_N);
  const int m0 = warp_m * WARP_M_ROWS;
  const int n0 = static_cast<int>(blockIdx.y) * S::COLS;
  const int col0 = n0 + warp_n * TILE_ROWS;

  for (int tile_id = static_cast<int>(blockIdx.x); tile_id < active_tiles;
       tile_id += static_cast<int>(gridDim.x)) {
    const int slot = __ldg(tile_expert_slot + tile_id);
    const int m_start = __ldg(tile_m_start + tile_id);
    const int m_count = __ldg(tile_m_count + tile_id);
    const int rem_rows = m_count - m0;
    const int blocks = (rem_rows <= 0) ? 0 : min(WARP_ROW_BLOCKS, (rem_rows + ROW_BLOCK - 1) / ROW_BLOCK);
    const bool live = (blocks > 0) && (col0 < inter);

  for (int r = tid; r < S::ROWS; r += S::THREADS) {
    if (r < m_count && fold_weight != 0) {
      const int route = __ldg(sorted_route_ids + m_start + r);
      s_rw[r] = __ldg(topk_weights + route);
    } else {
      s_rw[r] = 1.0f;
    }
  }

  int a_tok[S::VECS];
#pragma unroll
  for (int i = 0; i < S::VECS; ++i) {
    const int row = (tid + i * S::THREADS) / S::ROW_VECS;
    a_tok[i] = (row < m_count) ? (__ldg(sorted_route_ids + m_start + row) / topk) : -1;
  }

  const int groups32 = hidden / MXFP4_BLOCK;
  const int groups16 = groups32 * 2;
  const size_t row0 = static_cast<size_t>(slot) * inter + static_cast<size_t>(live ? col0 : 0);
  const uint2 *gw = reinterpret_cast<const uint2 *>(w1_weight) + row0 * groups16 + lane;
  const uint2 *uw = reinterpret_cast<const uint2 *>(w3_weight) + row0 * groups16 + lane;
  const uint8_t *gs = w1_scales + row0 * groups32 + lane;
  const uint8_t *us = w3_scales + row0 * groups32 + lane;

  float cg[WARP_ROW_BLOCKS][8];
  float cu[WARP_ROW_BLOCKS][8];
#pragma unroll
  for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      cg[r][i] = 0.0f;
      cu[r][i] = 0.0f;
    }
  }

  uint4 a_reg[S::VECS];
  load_x_stage<S>(a_reg, x, a_tok, hidden, 0);
  store_stage_idx17<S>(sh_raw, a_reg);

  uint2 pg0 = make_uint2(0, 0);
  uint2 pg1 = make_uint2(0, 0);
  uint2 pu0 = make_uint2(0, 0);
  uint2 pu1 = make_uint2(0, 0);
  unsigned int sg = 0;
  unsigned int su = 0;
  if (live) {
    pg0 = __ldg(gw);
    pg1 = __ldg(gw + WARP);
    pu0 = __ldg(uw);
    pu1 = __ldg(uw + WARP);
    sg = __ldg(gs);
    su = __ldg(us);
  }
  __syncthreads();

  const int a_lane_row = v100_sm70::mma884_a_row(lane);
  for (int ch = 0; ch < groups32; ++ch) {
    const uint4 *stage_cur = sh_raw + (ch & 1) * S::STAGE_VEC4S;
    const bool has_next = (ch + 1 < groups32);
    if (has_next) {
      load_x_stage<S>(a_reg, x, a_tok, hidden, (ch + 1) * MXFP4_BLOCK);
    }
    if (live) {
      const __half2 sg_h2 = v100_sm70::mxfp4_e8m0_half2(sg);
      const __half2 su_h2 = v100_sm70::mxfp4_e8m0_half2(su);
      __half2 dg[8];
      __half2 du[8];

      v100_sm70::decode_e2m1x16_half2(pg0, sg_h2, dg);
      v100_sm70::decode_e2m1x16_half2(pu0, su_h2, du);
      if (has_next) {
        pg0 = __ldg(gw + (2 * ch + 2) * WARP);
        pu0 = __ldg(uw + (2 * ch + 2) * WARP);
      }
#pragma unroll
      for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
        if (r < blocks) {
          const int row = m0 + r * ROW_BLOCK + a_lane_row;
          const uint4 a01 = stage_cur[v100_sm70::smem_idx17(row, 0)];
          const uint4 a23 = stage_cur[v100_sm70::smem_idx17(row, 1)];
          mma_decoded_b(cg[r], a01, a23, dg);
          mma_decoded_b(cu[r], a01, a23, du);
        }
      }

      v100_sm70::decode_e2m1x16_half2(pg1, sg_h2, dg);
      v100_sm70::decode_e2m1x16_half2(pu1, su_h2, du);
      if (has_next) {
        pg1 = __ldg(gw + (2 * ch + 3) * WARP);
        pu1 = __ldg(uw + (2 * ch + 3) * WARP);
        sg = __ldg(gs + (ch + 1) * WARP);
        su = __ldg(us + (ch + 1) * WARP);
      }
#pragma unroll
      for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
        if (r < blocks) {
          const int row = m0 + r * ROW_BLOCK + a_lane_row;
          const uint4 a01 = stage_cur[v100_sm70::smem_idx17(row, 2)];
          const uint4 a23 = stage_cur[v100_sm70::smem_idx17(row, 3)];
          mma_decoded_b(cg[r], a01, a23, dg);
          mma_decoded_b(cu[r], a01, a23, du);
        }
      }
    }
    if (has_next) {
      store_stage_idx17<S>(sh_raw + ((ch + 1) & 1) * S::STAGE_VEC4S, a_reg);
      __syncthreads();
    }
  }

  float rs_g[4] = {};
  float rs_u[4] = {};
  if (live) {
    load_lane_row_scales(rs_g, w1_row_scales, row0, lane);
    load_lane_row_scales(rs_u, w3_row_scales, row0, lane);
  }
  __syncthreads();

  __half *sh_out = reinterpret_cast<__half *>(sh_raw);
  if (live) {
    const int warp_col_base = warp_n * TILE_ROWS;
#pragma unroll
    for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
      if (r < blocks) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int row_in_tile = m0 + r * ROW_BLOCK + v100_sm70::mma884_c_row(lane, i);
          if (row_in_tile < m_count) {
            const int sc_idx = v100_sm70::mma884_scale_slot(i);
            const float g = __fmul_rn(cg[r][i], rs_g[sc_idx]);
            const float u = __fmul_rn(cu[r][i], rs_u[sc_idx]);
            const float y = __fmul_rn(clamped_swiglu_f32(g, u, swiglu_limit), s_rw[row_in_tile]);
            const int local_col = warp_col_base + v100_sm70::mma884_c_col(lane, i);
            sh_out[row_in_tile * S::OUT_HALF_LD + local_col] = __float2half_rn(y);
          }
        }
      }
    }
  }
  __syncthreads();

  for (int v = tid; v < S::ROWS * S::OUT_ROW_VECS; v += S::THREADS) {
    const int row = v / S::OUT_ROW_VECS;
    const int vec_col = (v % S::OUT_ROW_VECS) * HALVES_PER_VEC;
    if (row < m_count && n0 + vec_col < inter) {
      *reinterpret_cast<uint4 *>(act + static_cast<size_t>(m_start + row) * inter + n0 + vec_col) =
          *reinterpret_cast<const uint4 *>(sh_out + row * S::OUT_HALF_LD + vec_col);
    }
  }
  __syncthreads();
  }
}

template <int WARPS_M, int WARPS_N>
__device__ __forceinline__ void w2_tile_compute_to_smem(
    uint4 *sh_raw, const float *s_rw, const __half *act, const uint8_t *w2_weight, const uint8_t *w2_scales,
    const float *w2_row_scales, int slot, int m_start, int m_count, int m0, int warp_n, int blocks, int col0, bool live,
    int hidden, int inter) {
  using S = PrefillStage<WARPS_M, WARPS_N>;
  const int lane = threadIdx.x % WARP;
  const int groups32 = inter / MXFP4_BLOCK;
  const int groups16 = groups32 * 2;
  const size_t row0 = static_cast<size_t>(slot) * hidden + static_cast<size_t>(live ? col0 : 0);
  const uint2 *wp = reinterpret_cast<const uint2 *>(w2_weight) + row0 * groups16 + lane;
  const uint8_t *sp = w2_scales + row0 * groups32 + lane;

  float c[WARP_ROW_BLOCKS][8];
#pragma unroll
  for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      c[r][i] = 0.0f;
    }
  }

  uint4 a_reg[S::VECS];
  load_act_stage<S>(a_reg, act, m_start, m_count, inter, 0);
  store_stage_idx17<S>(sh_raw, a_reg);

  uint2 p0 = make_uint2(0, 0);
  uint2 p1 = make_uint2(0, 0);
  unsigned int sc = 0;
  if (live) {
    p0 = __ldg(wp);
    p1 = __ldg(wp + WARP);
    sc = __ldg(sp);
  }
  __syncthreads();

  const int a_lane_row = v100_sm70::mma884_a_row(lane);
  for (int ch = 0; ch < groups32; ++ch) {
    const uint4 *stage_cur = sh_raw + (ch & 1) * S::STAGE_VEC4S;
    const bool has_next = (ch + 1 < groups32);
    if (has_next) {
      load_act_stage<S>(a_reg, act, m_start, m_count, inter, (ch + 1) * MXFP4_BLOCK);
    }
    if (live) {
      const __half2 sc_h2 = v100_sm70::mxfp4_e8m0_half2(sc);
      __half2 d[8];

      v100_sm70::decode_e2m1x16_half2(p0, sc_h2, d);
      if (has_next) {
        p0 = __ldg(wp + (2 * ch + 2) * WARP);
      }
#pragma unroll
      for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
        if (r < blocks) {
          const int row = m0 + r * ROW_BLOCK + a_lane_row;
          const uint4 a01 = stage_cur[v100_sm70::smem_idx17(row, 0)];
          const uint4 a23 = stage_cur[v100_sm70::smem_idx17(row, 1)];
          mma_decoded_b(c[r], a01, a23, d);
        }
      }

      v100_sm70::decode_e2m1x16_half2(p1, sc_h2, d);
      if (has_next) {
        p1 = __ldg(wp + (2 * ch + 3) * WARP);
        sc = __ldg(sp + (ch + 1) * WARP);
      }
#pragma unroll
      for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
        if (r < blocks) {
          const int row = m0 + r * ROW_BLOCK + a_lane_row;
          const uint4 a01 = stage_cur[v100_sm70::smem_idx17(row, 2)];
          const uint4 a23 = stage_cur[v100_sm70::smem_idx17(row, 3)];
          mma_decoded_b(c[r], a01, a23, d);
        }
      }
    }
    if (has_next) {
      store_stage_idx17<S>(sh_raw + ((ch + 1) & 1) * S::STAGE_VEC4S, a_reg);
      __syncthreads();
    }
  }

  float rs[4] = {};
  if (live) {
    load_lane_row_scales(rs, w2_row_scales, row0, lane);
  }
  __syncthreads();

  float *sh_f32 = reinterpret_cast<float *>(sh_raw);
  if (live) {
    const int warp_col_base = warp_n * TILE_ROWS;
#pragma unroll
    for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
      if (r < blocks) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int row_in_tile = m0 + r * ROW_BLOCK + v100_sm70::mma884_c_row(lane, i);
          if (row_in_tile < m_count) {
            const int sc_idx = v100_sm70::mma884_scale_slot(i);
            const float val = __fmul_rn(__fmul_rn(c[r][i], rs[sc_idx]), s_rw[row_in_tile]);
            const int local_col = warp_col_base + v100_sm70::mma884_c_col(lane, i);
            sh_f32[row_in_tile * S::OUT_F32_LD + local_col] = val;
          }
        }
      }
    }
  }
  __syncthreads();
}

template <int WARPS_M, int WARPS_N>
__global__ void __launch_bounds__(PrefillStage<WARPS_M, WARPS_N>::THREADS, PrefillStage<WARPS_M, WARPS_N>::W2_MIN_CTA)
    dsv41_mxfp4_w2_grouped_preload_kernel(
        const __half *__restrict__ act, const uint8_t *__restrict__ w2_weight, const uint8_t *__restrict__ w2_scales,
        const float *__restrict__ w2_row_scales, const float *__restrict__ topk_weights,
        const int32_t *__restrict__ sorted_route_ids, const int32_t *__restrict__ tile_expert_slot,
        const int32_t *__restrict__ tile_m_start, const int32_t *__restrict__ tile_m_count,
        const int32_t *__restrict__ dispatch_header, float *__restrict__ slice_buf, int tokens, int topk, int hidden,
        int inter, int slice_col_base, int slice_cols, int weight_folded) {
  using S = PrefillStage<WARPS_M, WARPS_N>;
  __shared__ __align__(16) uint4 sh_raw[S::W2_UNION_VEC4S];
  __shared__ int s_tok[S::ROWS];
  __shared__ float s_rw[S::ROWS];

  const int active_tiles = __ldg(dispatch_header);
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int warp_m = (WARPS_M == 1) ? 0 : (warp / WARPS_N);
  const int warp_n = (WARPS_M == 1) ? warp : (warp % WARPS_N);
  const int m0 = warp_m * WARP_M_ROWS;
  const int slice_idx = static_cast<int>(blockIdx.y);
  const int local_n0 = slice_idx * S::COLS;
  const int col0 = slice_col_base + local_n0 + warp_n * TILE_ROWS;
  const size_t slice_base =
      static_cast<size_t>(slice_idx) * static_cast<size_t>(tokens) * static_cast<size_t>(S::COLS);

  for (int tile_id = static_cast<int>(blockIdx.x); tile_id < active_tiles;
       tile_id += static_cast<int>(gridDim.x)) {
    const int slot = __ldg(tile_expert_slot + tile_id);
    const int m_start = __ldg(tile_m_start + tile_id);
    const int m_count = __ldg(tile_m_count + tile_id);
    const int rem_rows = m_count - m0;
    const int blocks = (rem_rows <= 0) ? 0 : min(WARP_ROW_BLOCKS, (rem_rows + ROW_BLOCK - 1) / ROW_BLOCK);
    const bool live = (blocks > 0) && (local_n0 + warp_n * TILE_ROWS < slice_cols);

    for (int r = tid; r < S::ROWS; r += S::THREADS) {
      if (r < m_count) {
        const int route = __ldg(sorted_route_ids + m_start + r);
        s_tok[r] = route / topk;
        s_rw[r] = (weight_folded != 0) ? 1.0f : __ldg(topk_weights + route);
      } else {
        s_tok[r] = 0;
        s_rw[r] = 0.0f;
      }
    }

    w2_tile_compute_to_smem<WARPS_M, WARPS_N>(sh_raw, s_rw, act, w2_weight, w2_scales, w2_row_scales, slot, m_start,
                                              m_count, m0, warp_n, blocks, col0, live, hidden, inter);

    const float *sh_f32 = reinterpret_cast<const float *>(sh_raw);
    for (int row = warp; row < m_count; row += S::WARPS) {
      float *dst_row = slice_buf + slice_base + static_cast<size_t>(s_tok[row]) * S::COLS;
#pragma unroll
      for (int c_off = 0; c_off < S::COLS; c_off += WARP) {
        const int c_idx = c_off + lane;
        if (local_n0 + c_idx < slice_cols) {
          atomicAdd(dst_row + c_idx, sh_f32[row * S::OUT_F32_LD + c_idx]);
        }
      }
    }
    __syncthreads();
  }
}

template <int WARPS_M, int WARPS_N>
__global__ void __launch_bounds__(PrefillStage<WARPS_M, WARPS_N>::THREADS, PrefillStage<WARPS_M, WARPS_N>::W2_MIN_CTA)
    dsv41_mxfp4_w2_grouped_atomic_free_kernel(
        const __half *__restrict__ act, const uint8_t *__restrict__ w2_weight, const uint8_t *__restrict__ w2_scales,
        const float *__restrict__ w2_row_scales, const float *__restrict__ topk_weights,
        const int32_t *__restrict__ sorted_route_ids, const int32_t *__restrict__ tile_expert_slot,
        const int32_t *__restrict__ tile_m_start, const int32_t *__restrict__ tile_m_count,
        const int32_t *__restrict__ dispatch_header, float *__restrict__ sorted_out, int routes, int hidden,
        int inter, int slice_col_base, int slice_cols, int weight_folded) {
  using S = PrefillStage<WARPS_M, WARPS_N>;
  __shared__ __align__(16) uint4 sh_raw[S::W2_UNION_VEC4S];
  __shared__ float s_rw[S::ROWS];

  const int active_tiles = __ldg(dispatch_header);
  const int header_routes = __ldg(dispatch_header + 1);
  const int slice_stride_rows = (header_routes > 0 && header_routes <= routes) ? header_routes : routes;
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int warp_m = (WARPS_M == 1) ? 0 : (warp / WARPS_N);
  const int warp_n = (WARPS_M == 1) ? warp : (warp % WARPS_N);
  const int m0 = warp_m * WARP_M_ROWS;
  const int slice_idx = static_cast<int>(blockIdx.y);
  const int local_n0 = slice_idx * S::COLS;
  const int col0 = slice_col_base + local_n0 + warp_n * TILE_ROWS;
  const size_t slice_base =
      static_cast<size_t>(slice_idx) * static_cast<size_t>(slice_stride_rows) * static_cast<size_t>(S::COLS);
  constexpr int VECS_PER_ROW = S::COLS / FLOATS_PER_VEC;
  static_assert(VECS_PER_ROW <= WARP, "row vectors must fit within one warp");

  for (int tile_id = static_cast<int>(blockIdx.x); tile_id < active_tiles;
       tile_id += static_cast<int>(gridDim.x)) {
    const int slot = __ldg(tile_expert_slot + tile_id);
    const int m_start = __ldg(tile_m_start + tile_id);
    const int m_count = __ldg(tile_m_count + tile_id);
    const int rem_rows = m_count - m0;
    const int blocks = (rem_rows <= 0) ? 0 : min(WARP_ROW_BLOCKS, (rem_rows + ROW_BLOCK - 1) / ROW_BLOCK);
    const bool live = (blocks > 0) && (local_n0 + warp_n * TILE_ROWS < slice_cols);

    for (int r = tid; r < S::ROWS; r += S::THREADS) {
      if (r < m_count) {
        s_rw[r] = (weight_folded != 0) ? 1.0f : __ldg(topk_weights + __ldg(sorted_route_ids + m_start + r));
      } else {
        s_rw[r] = 0.0f;
      }
    }

    w2_tile_compute_to_smem<WARPS_M, WARPS_N>(sh_raw, s_rw, act, w2_weight, w2_scales, w2_row_scales, slot, m_start,
                                              m_count, m0, warp_n, blocks, col0, live, hidden, inter);

    const float *sh_f32 = reinterpret_cast<const float *>(sh_raw);
    for (int row = warp; row < m_count; row += S::WARPS) {
      float *dst_row = sorted_out + slice_base + static_cast<size_t>(m_start + row) * S::COLS;
      const float *src_row = sh_f32 + row * S::OUT_F32_LD;
      if (lane < VECS_PER_ROW) {
        const int c4 = lane * FLOATS_PER_VEC;
        const int rem = slice_cols - (local_n0 + c4);
        if (rem >= FLOATS_PER_VEC) {
          const float4 v = make_float4(src_row[c4], src_row[c4 + 1], src_row[c4 + 2], src_row[c4 + 3]);
          if ((reinterpret_cast<uintptr_t>(dst_row + c4) & ALIGN_16_MASK) == 0) {
            *reinterpret_cast<float4 *>(dst_row + c4) = v;
          } else {
            dst_row[c4] = v.x;
            dst_row[c4 + 1] = v.y;
            dst_row[c4 + 2] = v.z;
            dst_row[c4 + 3] = v.w;
          }
        } else if (rem > 0) {
          for (int j = 0; j < rem; ++j) {
            dst_row[c4 + j] = src_row[c4 + j];
          }
        }
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void add_shared_vec4(float4 &acc, const void *shared_out, size_t off, int shared_dtype) {
  if (shared_out == nullptr) {
    return;
  }
  if (shared_dtype == DTYPE_F16) {
    const __half *sh_h = static_cast<const __half *>(shared_out) + off;
    if ((reinterpret_cast<uintptr_t>(sh_h) & ALIGN_8_MASK) == 0) {
      const uint2 packed = __ldg(reinterpret_cast<const uint2 *>(sh_h));
      __half2 h01;
      __half2 h23;
      memcpy(&h01, &packed.x, sizeof(h01));
      memcpy(&h23, &packed.y, sizeof(h23));
      const float2 f01 = __half22float2(h01);
      const float2 f23 = __half22float2(h23);
      acc.x = __fadd_rn(acc.x, f01.x);
      acc.y = __fadd_rn(acc.y, f01.y);
      acc.z = __fadd_rn(acc.z, f23.x);
      acc.w = __fadd_rn(acc.w, f23.y);
    } else {
      acc.x = __fadd_rn(acc.x, __half2float(__ldg(sh_h)));
      acc.y = __fadd_rn(acc.y, __half2float(__ldg(sh_h + 1)));
      acc.z = __fadd_rn(acc.z, __half2float(__ldg(sh_h + 2)));
      acc.w = __fadd_rn(acc.w, __half2float(__ldg(sh_h + 3)));
    }
  } else {
    const float *sh_f = static_cast<const float *>(shared_out) + off;
    if ((reinterpret_cast<uintptr_t>(sh_f) & ALIGN_16_MASK) == 0) {
      const float4 sv = __ldg(reinterpret_cast<const float4 *>(sh_f));
      acc.x = __fadd_rn(acc.x, sv.x);
      acc.y = __fadd_rn(acc.y, sv.y);
      acc.z = __fadd_rn(acc.z, sv.z);
      acc.w = __fadd_rn(acc.w, sv.w);
    } else {
      acc.x = __fadd_rn(acc.x, __ldg(sh_f));
      acc.y = __fadd_rn(acc.y, __ldg(sh_f + 1));
      acc.z = __fadd_rn(acc.z, __ldg(sh_f + 2));
      acc.w = __fadd_rn(acc.w, __ldg(sh_f + 3));
    }
  }
}

__device__ __forceinline__ void store_out_vec4(void *out, size_t off, int out_dtype, const float4 &acc) {
  if (out_dtype == DTYPE_F16) {
    __half *dst = static_cast<__half *>(out) + off;
    const __half2 h01 = __floats2half2_rn(acc.x, acc.y);
    const __half2 h23 = __floats2half2_rn(acc.z, acc.w);
    if ((reinterpret_cast<uintptr_t>(dst) & ALIGN_8_MASK) == 0) {
      uint2 packed;
      memcpy(&packed.x, &h01, sizeof(h01));
      memcpy(&packed.y, &h23, sizeof(h23));
      *reinterpret_cast<uint2 *>(dst) = packed;
    } else {
      dst[0] = __low2half(h01);
      dst[1] = __high2half(h01);
      dst[2] = __low2half(h23);
      dst[3] = __high2half(h23);
    }
  } else {
    float *dst = static_cast<float *>(out) + off;
    if ((reinterpret_cast<uintptr_t>(dst) & ALIGN_16_MASK) == 0) {
      *reinterpret_cast<float4 *>(dst) = acc;
    } else {
      dst[0] = acc.x;
      dst[1] = acc.y;
      dst[2] = acc.z;
      dst[3] = acc.w;
    }
  }
}

__global__ void __launch_bounds__(FINALIZE_THREADS)
    dsv41_mxfp4_finalize_shared_kernel(float *__restrict__ slice_buf, const void *__restrict__ shared_out,
                                       float *__restrict__ out, int tokens, int hidden, int col_base, int slice_cols,
                                       int shared_dtype) {
  constexpr int VECS_PER_SLICE_ROW = W2_BLOCK_COLS / FLOATS_PER_VEC;
  const int slice_idx = static_cast<int>(gridDim.y - 1u - blockIdx.y);
  const int idx = static_cast<int>(blockIdx.x) * FINALIZE_THREADS + static_cast<int>(threadIdx.x);
  const int tok = idx / VECS_PER_SLICE_ROW;
  if (tok >= tokens) {
    return;
  }
  const int local_c = (idx % VECS_PER_SLICE_ROW) * FLOATS_PER_VEC;
  const int rel_col = slice_idx * W2_BLOCK_COLS + local_c;
  if (rel_col >= slice_cols) {
    return;
  }

  float *sb_ptr = slice_buf +
                  (static_cast<size_t>(slice_idx) * static_cast<size_t>(tokens) + static_cast<size_t>(tok)) *
                      W2_BLOCK_COLS +
                  local_c;
  float4 acc = *reinterpret_cast<const float4 *>(sb_ptr);
  v100_sm70::st_global_cs_zero_v4_f32(sb_ptr);

  const size_t out_off = static_cast<size_t>(tok) * hidden + col_base + rel_col;
  add_shared_vec4(acc, shared_out, out_off, shared_dtype);
  store_out_vec4(out, out_off, DTYPE_F32, acc);
}

__global__ void __launch_bounds__(FINALIZE_THREADS)
    dsv41_mxfp4_finalize_atomic_free_kernel(const float *__restrict__ sorted_out,
                                            const int32_t *__restrict__ route_to_pos,
                                            const int32_t *__restrict__ dispatch_header,
                                            const void *__restrict__ shared_out, void *__restrict__ out, int tokens,
                                            int routes, int topk, int hidden, int col_base, int slice_cols,
                                            int shared_dtype, int out_dtype, int out_col_origin, int out_stride) {
  constexpr int VECS_PER_SLICE_ROW = W2_BLOCK_COLS / FLOATS_PER_VEC;
  const int slice_idx = static_cast<int>(gridDim.y - 1u - blockIdx.y);
  const int idx = static_cast<int>(blockIdx.x) * FINALIZE_THREADS + static_cast<int>(threadIdx.x);
  const int tok = idx / VECS_PER_SLICE_ROW;
  if (tok >= tokens) {
    return;
  }
  const int local_c = (idx % VECS_PER_SLICE_ROW) * FLOATS_PER_VEC;
  const int rel_col = slice_idx * W2_BLOCK_COLS + local_c;
  if (rel_col >= slice_cols) {
    return;
  }

  const int header_routes = __ldg(dispatch_header + 1);
  const int slice_stride_rows = (header_routes > 0 && header_routes <= routes) ? header_routes : routes;
  float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
  const int32_t *rpos = route_to_pos + static_cast<size_t>(tok) * topk;
  const size_t slice_off = static_cast<size_t>(slice_idx) * static_cast<size_t>(slice_stride_rows);
  for (int k = 0; k < topk; ++k) {
    const int pos = __ldg(rpos + k);
    if (pos >= 0) {
      const float4 v = __ldg(reinterpret_cast<const float4 *>(
          sorted_out + (slice_off + static_cast<size_t>(pos)) * W2_BLOCK_COLS + local_c));
      acc.x = __fadd_rn(acc.x, v.x);
      acc.y = __fadd_rn(acc.y, v.y);
      acc.z = __fadd_rn(acc.z, v.z);
      acc.w = __fadd_rn(acc.w, v.w);
    }
  }

  const size_t sh_off = static_cast<size_t>(tok) * hidden + col_base + rel_col;
  add_shared_vec4(acc, shared_out, sh_off, shared_dtype);

  const size_t dst_off =
      static_cast<size_t>(tok) * out_stride + static_cast<size_t>(col_base - out_col_origin) + rel_col;
  store_out_vec4(out, dst_off, out_dtype, acc);
}

inline bool gate_up_pairs(int blocks, int sms) {
  const int slots = GATE_UP_PAIR_SLICES * sms;
  const int tail = blocks % slots;
  const bool short_tail = blocks - tail <= slots && tail != 0 && tail * GATE_UP_SHORT_TAIL <= slots;
  return blocks > sms && !short_tail;
}

inline int select_gate_up_split(int groups32, int total_blocks) {
  const bool prefill_like = total_blocks >= GATE_UP_PREFILL_BLOCKS;
  const int min_groups = prefill_like ? GATE_UP_MIN_GROUPS_PREFILL : GATE_UP_MIN_GROUPS_DECODE;
  const int cap = prefill_like ? GATE_UP_PREFILL_MAX_SPLIT : GATE_UP_MAX_SPLIT;
  int split = 1;
  while (split * 2 <= cap && split * 2 * min_groups <= groups32) {
    split *= 2;
  }
  return split;
}

template <int SPLIT, int SLICES>
inline cudaError_t launch_gate_up(dim3 grid, const Dsv41Mxfp4GateUpArgs &a, cudaStream_t stream) {
  constexpr int WARPS = SPLIT / SLICES;
  dsv41_mxfp4_gate_up_kernel<SPLIT, SLICES><<<grid, WARPS * WARP, 0, stream>>>(a);
  return cudaGetLastError();
}

inline int prefill_max_tiles(int routes, int eff_slots, int block_m) {
  const int upper = routes / block_m + eff_slots;
  return routes < upper ? routes : upper;
}

inline int effective_local_routes(int routes, int experts, int local_experts) {
  if (experts > 0 && local_experts > 0 && local_experts < experts) {
    return static_cast<int>((static_cast<int64_t>(routes) * local_experts) / experts);
  }
  return routes;
}

inline int select_prefill_block_m(int routes, int eff_slots, int override_m) {
  if (override_m == PREFILL_BLOCK_M_SMALL || override_m == PREFILL_BLOCK_M_LARGE) {
    return override_m;
  }
  return (routes >= eff_slots * PREFILL_M64_AVG_ROUTES_THRESHOLD) ? PREFILL_BLOCK_M_LARGE : PREFILL_BLOCK_M_SMALL;
}

inline bool resolve_expert_range(int experts, int expert_base, int local_experts_arg, int &local_experts) {
  if (experts < 1 || expert_base < 0 || expert_base >= experts || local_experts_arg < 0) {
    return false;
  }
  local_experts = (local_experts_arg > 0) ? local_experts_arg : (experts - expert_base);
  return local_experts >= 1 && expert_base + local_experts <= experts;
}

inline cudaError_t run_prefill_dispatch_and_w13(const Dsv41Mxfp4PrefillArgs &a, int local_experts, int eff_slots,
                                                int tok_offset, int chunk_tokens, int block_m, int max_tiles,
                                                cudaStream_t stream) {
  const int routes = chunk_tokens * a.topk;
  const __half *x_chunk = static_cast<const __half *>(a.x) + static_cast<size_t>(tok_offset) * a.hidden;
  const uint32_t *ids_chunk = a.ids + static_cast<size_t>(tok_offset) * a.topk;
  const float *weights_chunk =
      (a.topk_weights != nullptr) ? (a.topk_weights + static_cast<size_t>(tok_offset) * a.topk) : nullptr;
  int32_t *header = a.dispatch_scratch;

  if (eff_slots <= SINGLE_DISPATCH_MAX_SLOTS && routes <= SINGLE_DISPATCH_MAX_ROUTES) {
    dsv41_mxfp4_prefill_dispatch_single_cta_kernel<<<1, SINGLE_DISPATCH_THREADS, 0, stream>>>(
        ids_chunk, a.slot_of_expert, a.sorted_route_ids, a.route_to_pos, a.tile_expert_slot, a.tile_m_start,
        a.tile_m_count, header, routes, a.experts, a.expert_base, local_experts, eff_slots, block_m);
  } else {
    int32_t *counts = a.dispatch_scratch + 4;
    int32_t *cursors = counts + eff_slots;
    const int slot_blocks = (eff_slots + MULTI_DISPATCH_THREADS - 1) / MULTI_DISPATCH_THREADS;
    const int route_blocks = (routes + MULTI_DISPATCH_THREADS - 1) / MULTI_DISPATCH_THREADS;
    dsv41_mxfp4_prefill_zero_counts_kernel<<<slot_blocks, MULTI_DISPATCH_THREADS, 0, stream>>>(counts, eff_slots);
    dsv41_mxfp4_prefill_count_kernel<<<route_blocks, MULTI_DISPATCH_THREADS, 0, stream>>>(
        ids_chunk, a.slot_of_expert, counts, routes, a.experts, a.expert_base, local_experts, eff_slots);
    dsv41_mxfp4_prefill_scan_tiles_kernel<<<1, MULTI_DISPATCH_THREADS, 0, stream>>>(
        counts, cursors, a.tile_expert_slot, a.tile_m_start, a.tile_m_count, header, eff_slots, block_m);
    dsv41_mxfp4_prefill_scatter_kernel<<<route_blocks, MULTI_DISPATCH_THREADS, 0, stream>>>(
        ids_chunk, a.slot_of_expert, cursors, a.sorted_route_ids, a.route_to_pos, routes, a.experts, a.expert_base,
        local_experts, eff_slots);
  }

  const int w13_col_blocks = (a.inter + W13_BLOCK_COLS - 1) / W13_BLOCK_COLS;
  const int w13_tile_ctas = (max_tiles < MAX_GROUPED_TILE_CTAS) ? max_tiles : MAX_GROUPED_TILE_CTAS;
  if (block_m == PREFILL_BLOCK_M_LARGE) {
    using S = PrefillStage<2, W13_WARPS_N>;
    dsv41_mxfp4_w13_swiglu_pipelined_kernel<2, W13_WARPS_N><<<dim3(w13_tile_ctas, w13_col_blocks), S::THREADS, 0, stream>>>(
        x_chunk, a.w1_weight, a.w1_scales, a.w1_row_scales, a.w3_weight, a.w3_scales, a.w3_row_scales, weights_chunk,
        a.sorted_route_ids, a.tile_expert_slot, a.tile_m_start, a.tile_m_count, header, static_cast<__half *>(a.act),
        a.topk, a.hidden, a.inter, a.swiglu_limit, a.fold_weight);
  } else {
    using S = PrefillStage<1, W13_WARPS_N>;
    dsv41_mxfp4_w13_swiglu_pipelined_kernel<1, W13_WARPS_N><<<dim3(w13_tile_ctas, w13_col_blocks), S::THREADS, 0, stream>>>(
        x_chunk, a.w1_weight, a.w1_scales, a.w1_row_scales, a.w3_weight, a.w3_scales, a.w3_row_scales, weights_chunk,
        a.sorted_route_ids, a.tile_expert_slot, a.tile_m_start, a.tile_m_count, header, static_cast<__half *>(a.act),
        a.topk, a.hidden, a.inter, a.swiglu_limit, a.fold_weight);
  }
  return cudaGetLastError();
}

inline cudaError_t run_prefill_w2_column_range(const Dsv41Mxfp4PrefillArgs &a, int tok_offset, int chunk_tokens,
                                               int block_m, int max_tiles, int col_begin, int col_count,
                                               void *band_out, int band_dtype, int band_stride, cudaStream_t stream) {
  const int routes = chunk_tokens * a.topk;
  const int64_t floats_per_slice = (a.atomic_free != 0) ? (static_cast<int64_t>(routes) * W2_BLOCK_COLS)
                                                        : (static_cast<int64_t>(chunk_tokens) * W2_BLOCK_COLS);
  if (floats_per_slice <= 0 || a.slice_buf_floats < floats_per_slice) {
    return cudaErrorInvalidValue;
  }

  const float *weights_chunk =
      (a.topk_weights != nullptr) ? (a.topk_weights + static_cast<size_t>(tok_offset) * a.topk) : nullptr;
  const void *shared_chunk = nullptr;
  if (a.shared_out != nullptr) {
    const size_t sh_elem_off = static_cast<size_t>(tok_offset) * a.hidden;
    shared_chunk = (a.shared_dtype == DTYPE_F16)
                       ? static_cast<const void *>(static_cast<const __half *>(a.shared_out) + sh_elem_off)
                       : static_cast<const void *>(static_cast<const float *>(a.shared_out) + sh_elem_off);
  }
  int32_t *header = a.dispatch_scratch;

  const int total_slices = (col_count + W2_BLOCK_COLS - 1) / W2_BLOCK_COLS;
  const int max_slices = static_cast<int>(static_cast<int64_t>(a.slice_buf_floats) / floats_per_slice);
  const int slices_per_pass = (max_slices < total_slices) ? max_slices : total_slices;
  const int w2_tile_ctas = (max_tiles < MAX_GROUPED_TILE_CTAS) ? max_tiles : MAX_GROUPED_TILE_CTAS;
  constexpr int VECS_PER_SLICE_ROW = W2_BLOCK_COLS / FLOATS_PER_VEC;
  const int fin_blocks_x = (chunk_tokens * VECS_PER_SLICE_ROW + FINALIZE_THREADS - 1) / FINALIZE_THREADS;

  for (int s0 = 0; s0 < total_slices; s0 += slices_per_pass) {
    const int cur_slices = (total_slices - s0 < slices_per_pass) ? (total_slices - s0) : slices_per_pass;
    const int rel_off = s0 * W2_BLOCK_COLS;
    const int pass_col_base = col_begin + rel_off;
    const int cur_cols = (col_count - rel_off < cur_slices * W2_BLOCK_COLS) ? (col_count - rel_off)
                                                                            : (cur_slices * W2_BLOCK_COLS);
    if (a.atomic_free != 0) {
      if (block_m == PREFILL_BLOCK_M_LARGE) {
        using S = PrefillStage<2, W2_WARPS_N>;
        dsv41_mxfp4_w2_grouped_atomic_free_kernel<2, W2_WARPS_N>
            <<<dim3(w2_tile_ctas, cur_slices), S::THREADS, 0, stream>>>(
                static_cast<const __half *>(a.act), a.w2_weight, a.w2_scales, a.w2_row_scales, weights_chunk,
                a.sorted_route_ids, a.tile_expert_slot, a.tile_m_start, a.tile_m_count, header, a.slice_buf, routes,
                a.hidden, a.inter, pass_col_base, cur_cols, a.fold_weight);
      } else {
        using S = PrefillStage<1, W2_WARPS_N>;
        dsv41_mxfp4_w2_grouped_atomic_free_kernel<1, W2_WARPS_N>
            <<<dim3(w2_tile_ctas, cur_slices), S::THREADS, 0, stream>>>(
                static_cast<const __half *>(a.act), a.w2_weight, a.w2_scales, a.w2_row_scales, weights_chunk,
                a.sorted_route_ids, a.tile_expert_slot, a.tile_m_start, a.tile_m_count, header, a.slice_buf, routes,
                a.hidden, a.inter, pass_col_base, cur_cols, a.fold_weight);
      }
      dsv41_mxfp4_finalize_atomic_free_kernel<<<dim3(fin_blocks_x, cur_slices), FINALIZE_THREADS, 0, stream>>>(
          a.slice_buf, a.route_to_pos, header, shared_chunk, band_out, chunk_tokens, routes, a.topk, a.hidden,
          pass_col_base, cur_cols, a.shared_dtype, band_dtype, col_begin, band_stride);
    } else {
      if (band_dtype != DTYPE_F32 || col_begin != 0 || band_stride != a.hidden) {
        return cudaErrorInvalidValue;
      }
      if (block_m == PREFILL_BLOCK_M_LARGE) {
        using S = PrefillStage<2, W2_WARPS_N>;
        dsv41_mxfp4_w2_grouped_preload_kernel<2, W2_WARPS_N>
            <<<dim3(w2_tile_ctas, cur_slices), S::THREADS, 0, stream>>>(
                static_cast<const __half *>(a.act), a.w2_weight, a.w2_scales, a.w2_row_scales, weights_chunk,
                a.sorted_route_ids, a.tile_expert_slot, a.tile_m_start, a.tile_m_count, header, a.slice_buf,
                chunk_tokens, a.topk, a.hidden, a.inter, pass_col_base, cur_cols, a.fold_weight);
      } else {
        using S = PrefillStage<1, W2_WARPS_N>;
        dsv41_mxfp4_w2_grouped_preload_kernel<1, W2_WARPS_N>
            <<<dim3(w2_tile_ctas, cur_slices), S::THREADS, 0, stream>>>(
                static_cast<const __half *>(a.act), a.w2_weight, a.w2_scales, a.w2_row_scales, weights_chunk,
                a.sorted_route_ids, a.tile_expert_slot, a.tile_m_start, a.tile_m_count, header, a.slice_buf,
                chunk_tokens, a.topk, a.hidden, a.inter, pass_col_base, cur_cols, a.fold_weight);
      }
      dsv41_mxfp4_finalize_shared_kernel<<<dim3(fin_blocks_x, cur_slices), FINALIZE_THREADS, 0, stream>>>(
          a.slice_buf, shared_chunk, static_cast<float *>(band_out), chunk_tokens, a.hidden, pass_col_base, cur_cols,
          a.shared_dtype);
    }
  }

  return cudaGetLastError();
}

inline cudaError_t launch_prefill_chunk(const Dsv41Mxfp4PrefillArgs &a, int tok_offset, int chunk_tokens,
                                        cudaStream_t stream) {
  const int local_experts = (a.local_experts > 0) ? a.local_experts : (a.experts - a.expert_base);
  const int eff_slots = (a.slots > 0) ? a.slots : local_experts;
  const int routes = chunk_tokens * a.topk;
  const int block_m =
      select_prefill_block_m(effective_local_routes(routes, a.experts, local_experts), eff_slots, a.block_m_override);
  const int max_tiles = prefill_max_tiles(routes, eff_slots, block_m);

  const cudaError_t err =
      run_prefill_dispatch_and_w13(a, local_experts, eff_slots, tok_offset, chunk_tokens, block_m, max_tiles, stream);
  if (err != cudaSuccess) {
    return err;
  }
  float *out_chunk = a.out + static_cast<size_t>(tok_offset) * a.hidden;
  return run_prefill_w2_column_range(a, tok_offset, chunk_tokens, block_m, max_tiles, 0, a.hidden, out_chunk,
                                     DTYPE_F32, a.hidden, stream);
}

inline bool prefill_dims_supported(int32_t topk, int32_t hidden, int32_t inter) {
  return topk >= 1 && topk <= MAX_TOPK && hidden > 0 && (hidden % MXFP4_BLOCK) == 0 && inter > 0 &&
         (inter % MXFP4_BLOCK) == 0;
}

inline bool validate_prefill_base(const Dsv41Mxfp4PrefillArgs &a, int &local_experts) {
  if (!prefill_dims_supported(a.topk, a.hidden, a.inter) || a.tokens < 0 ||
      !resolve_expert_range(a.experts, a.expert_base, a.local_experts, local_experts) || a.max_tokens < 1 ||
      (a.shared_dtype != DTYPE_F32 && a.shared_dtype != DTYPE_F16)) {
    return false;
  }
  if (a.slot_of_expert != nullptr && a.slots < 1) {
    return false;
  }
  if (a.slot_of_expert == nullptr && a.slots > 0 && a.slots < local_experts) {
    return false;
  }
  return true;
}

}  // namespace

extern "C" bool mistralrs_v100_dsv41_mxfp4_supported(int32_t topk, int32_t hidden, int32_t inter) {
  return prefill_dims_supported(topk, hidden, inter);
}

extern "C" int32_t mistralrs_v100_dsv41_mxfp4_route_topk_typed(const void *logits, int32_t logits_dtype,
                                                               const float *bias, uint32_t *ids, float *weights,
                                                               int32_t tokens, int32_t experts, int32_t topk,
                                                               int32_t score_func, int32_t norm_topk, float scale,
                                                               int64_t stream_raw) {
  if (tokens < 0 || experts < 1 || experts > MAX_ROUTE_EXPERTS || topk < 1 || topk > MAX_TOPK || topk > experts ||
      score_func < SCORE_SQRT_SOFTPLUS || score_func > SCORE_SOFTMAX ||
      (logits_dtype != DTYPE_F32 && logits_dtype != DTYPE_F16)) {
    return cudaErrorInvalidValue;
  }
  if (tokens == 0) {
    return cudaSuccess;
  }
  if (logits == nullptr || ids == nullptr || weights == nullptr) {
    return cudaErrorInvalidValue;
  }
  const int blocks = (tokens + ROUTE_WARPS - 1) / ROUTE_WARPS;
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  if (logits_dtype == DTYPE_F16) {
    dsv41_mxfp4_route_topk_kernel<__half><<<blocks, ROUTE_WARPS * WARP, 0, stream>>>(
        static_cast<const __half *>(logits), bias, ids, weights, tokens, experts, topk, score_func, norm_topk, scale);
  } else {
    dsv41_mxfp4_route_topk_kernel<float><<<blocks, ROUTE_WARPS * WARP, 0, stream>>>(
        static_cast<const float *>(logits), bias, ids, weights, tokens, experts, topk, score_func, norm_topk, scale);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_mxfp4_route_topk(const float *logits, const float *bias, uint32_t *ids,
                                                         float *weights, int32_t tokens, int32_t experts,
                                                         int32_t topk, int32_t score_func, int32_t norm_topk,
                                                         float scale, int64_t stream_raw) {
  return mistralrs_v100_dsv41_mxfp4_route_topk_typed(logits, DTYPE_F32, bias, ids, weights, tokens, experts, topk,
                                                     score_func, norm_topk, scale, stream_raw);
}

extern "C" int32_t mistralrs_v100_dsv41_mxfp4_moe_gate_up_swiglu(const Dsv41Mxfp4GateUpArgs *args,
                                                                 int64_t stream_raw) {
  if (args == nullptr) {
    return cudaErrorInvalidValue;
  }
  const Dsv41Mxfp4GateUpArgs &a = *args;
  int local_experts = 0;
  if (!mistralrs_v100_dsv41_mxfp4_supported(a.topk, a.hidden, a.inter) || a.tokens < 0 ||
      !resolve_expert_range(a.experts, a.expert_base, a.local_experts, local_experts)) {
    return cudaErrorInvalidValue;
  }
  if (a.slot_of_expert != nullptr && a.slots < 1) {
    return cudaErrorInvalidValue;
  }
  if (a.slot_of_expert == nullptr && a.slots > 0 && a.slots < local_experts) {
    return cudaErrorInvalidValue;
  }
  if (a.tokens == 0) {
    return cudaSuccess;
  }
  if (a.x == nullptr || a.w1_weight == nullptr || a.w1_scales == nullptr || a.w1_row_scales == nullptr ||
      a.w3_weight == nullptr || a.w3_scales == nullptr || a.w3_row_scales == nullptr || a.ids == nullptr ||
      a.act == nullptr || (a.fold_weight != 0 && a.topk_weights == nullptr)) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<uintptr_t>(a.x) & ALIGN_16_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(a.act) & ALIGN_16_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(a.w1_weight) & ALIGN_8_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(a.w3_weight) & ALIGN_8_MASK) != 0) {
    return cudaErrorInvalidValue;
  }

  const int routes = a.tokens * a.topk;
  const int n_tiles = a.inter / TILE_ROWS;
  const int grid_y = routes < MAX_GRID_Y ? routes : MAX_GRID_Y;
  const dim3 grid(n_tiles, grid_y);
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  const int groups32 = a.hidden / MXFP4_BLOCK;
  const int split = select_gate_up_split(groups32, n_tiles * routes);
  if (split == GATE_UP_MAX_SPLIT && gate_up_pairs(n_tiles * routes, V100_SMS)) {
    return launch_gate_up<GATE_UP_MAX_SPLIT, GATE_UP_PAIR_SLICES>(grid, a, stream);
  }
  switch (split) {
    case 1:
      return launch_gate_up<1, 1>(grid, a, stream);
    case 2:
      return launch_gate_up<2, 1>(grid, a, stream);
    case 4:
      return launch_gate_up<4, 1>(grid, a, stream);
    case 8:
      return launch_gate_up<8, 1>(grid, a, stream);
    case 16:
      return launch_gate_up<16, 1>(grid, a, stream);
    case 32:
      return launch_gate_up<32, 1>(grid, a, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

extern "C" int32_t mistralrs_v100_dsv41_mxfp4_moe_down_sum(const Dsv41Mxfp4DownArgs *args, int64_t stream_raw) {
  if (args == nullptr) {
    return cudaErrorInvalidValue;
  }
  const Dsv41Mxfp4DownArgs &a = *args;
  int local_experts = 0;
  if (!mistralrs_v100_dsv41_mxfp4_supported(a.topk, a.hidden, a.inter) || a.tokens < 0 ||
      !resolve_expert_range(a.experts, a.expert_base, a.local_experts, local_experts)) {
    return cudaErrorInvalidValue;
  }
  if (a.slot_of_expert != nullptr && a.slots < 1) {
    return cudaErrorInvalidValue;
  }
  if (a.slot_of_expert == nullptr && a.slots > 0 && a.slots < local_experts) {
    return cudaErrorInvalidValue;
  }
  if (a.tokens == 0) {
    return cudaSuccess;
  }
  if (a.act == nullptr || a.w2_weight == nullptr || a.w2_scales == nullptr || a.w2_row_scales == nullptr ||
      a.ids == nullptr || a.out == nullptr || (a.weight_folded == 0 && a.topk_weights == nullptr)) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<uintptr_t>(a.act) & ALIGN_16_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(a.w2_weight) & ALIGN_8_MASK) != 0) {
    return cudaErrorInvalidValue;
  }

  const int grid_y = a.tokens < MAX_GRID_Y ? a.tokens : MAX_GRID_Y;
  const dim3 grid(a.hidden / TILE_ROWS, grid_y);
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  const int groups32 = a.inter / MXFP4_BLOCK;
  if (a.tokens <= DOWN_DECODE_MAX_TOKENS && a.topk <= DOWN_KSPLIT_MAX_TOPK && groups32 >= 2) {
    dsv41_mxfp4_down_sum_kernel<2><<<grid, a.topk * 2 * WARP, 0, stream>>>(a);
  } else {
    dsv41_mxfp4_down_sum_kernel<1><<<grid, a.topk * WARP, 0, stream>>>(a);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_mxfp4_moe_forward(const Dsv41Mxfp4ForwardArgs *args, int64_t stream_raw) {
  if (args == nullptr) {
    return cudaErrorInvalidValue;
  }
  const Dsv41Mxfp4ForwardArgs &a = *args;
  Dsv41Mxfp4GateUpArgs gu = {};
  gu.x = a.x;
  gu.w1_weight = a.w1_weight;
  gu.w1_scales = a.w1_scales;
  gu.w1_row_scales = a.w1_row_scales;
  gu.w3_weight = a.w3_weight;
  gu.w3_scales = a.w3_scales;
  gu.w3_row_scales = a.w3_row_scales;
  gu.ids = a.ids;
  gu.topk_weights = a.topk_weights;
  gu.slot_of_expert = a.slot_of_expert;
  gu.act = a.act;
  gu.tokens = a.tokens;
  gu.experts = a.experts;
  gu.slots = a.slots;
  gu.topk = a.topk;
  gu.hidden = a.hidden;
  gu.inter = a.inter;
  gu.swiglu_limit = a.swiglu_limit;
  gu.fold_weight = a.fold_weight;
  gu.expert_base = a.expert_base;
  gu.local_experts = a.local_experts;
  const int32_t err = mistralrs_v100_dsv41_mxfp4_moe_gate_up_swiglu(&gu, stream_raw);
  if (err != cudaSuccess) {
    return err;
  }
  Dsv41Mxfp4DownArgs dn = {};
  dn.act = a.act;
  dn.w2_weight = a.w2_weight;
  dn.w2_scales = a.w2_scales;
  dn.w2_row_scales = a.w2_row_scales;
  dn.ids = a.ids;
  dn.topk_weights = a.topk_weights;
  dn.slot_of_expert = a.slot_of_expert;
  dn.shared_out = a.shared_out;
  dn.out = a.out;
  dn.tokens = a.tokens;
  dn.experts = a.experts;
  dn.slots = a.slots;
  dn.topk = a.topk;
  dn.hidden = a.hidden;
  dn.inter = a.inter;
  dn.weight_folded = a.fold_weight;
  dn.expert_base = a.expert_base;
  dn.local_experts = a.local_experts;
  return mistralrs_v100_dsv41_mxfp4_moe_down_sum(&dn, stream_raw);
}

extern "C" int32_t mistralrs_v100_dsv41_mxfp4_moe_prefill(const Dsv41Mxfp4PrefillArgs *args, int64_t stream_raw) {
  if (args == nullptr) {
    return cudaErrorInvalidValue;
  }
  const Dsv41Mxfp4PrefillArgs &a = *args;
  int local_experts = 0;
  if (!validate_prefill_base(a, local_experts) || a.slice_buf_floats < MXFP4_BLOCK) {
    return cudaErrorInvalidValue;
  }
  if (a.tokens == 0) {
    return cudaSuccess;
  }
  if (a.x == nullptr || a.w1_weight == nullptr || a.w1_scales == nullptr || a.w1_row_scales == nullptr ||
      a.w3_weight == nullptr || a.w3_scales == nullptr || a.w3_row_scales == nullptr || a.w2_weight == nullptr ||
      a.w2_scales == nullptr || a.w2_row_scales == nullptr || a.ids == nullptr || a.topk_weights == nullptr ||
      a.act == nullptr || a.slice_buf == nullptr || a.sorted_route_ids == nullptr || a.tile_expert_slot == nullptr ||
      a.tile_m_start == nullptr || a.tile_m_count == nullptr || a.dispatch_scratch == nullptr || a.out == nullptr ||
      (a.atomic_free != 0 && a.route_to_pos == nullptr)) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<uintptr_t>(a.x) & ALIGN_16_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(a.act) & ALIGN_16_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(a.slice_buf) & ALIGN_16_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(a.w1_weight) & ALIGN_8_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(a.w3_weight) & ALIGN_8_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(a.w2_weight) & ALIGN_8_MASK) != 0) {
    return cudaErrorInvalidValue;
  }

  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  for (int m0 = 0; m0 < a.tokens; m0 += a.max_tokens) {
    const int chunk = (a.tokens - m0 < a.max_tokens) ? (a.tokens - m0) : a.max_tokens;
    const cudaError_t err = launch_prefill_chunk(a, m0, chunk, stream);
    if (err != cudaSuccess) {
      return err;
    }
  }
  return cudaSuccess;
}

extern "C" int32_t mistralrs_v100_dsv41_mxfp4_moe_prefill_w13(const Dsv41Mxfp4PrefillArgs *args, int64_t stream_raw) {
  if (args == nullptr) {
    return cudaErrorInvalidValue;
  }
  const Dsv41Mxfp4PrefillArgs &a = *args;
  int local_experts = 0;
  if (!validate_prefill_base(a, local_experts) || a.tokens > a.max_tokens) {
    return cudaErrorInvalidValue;
  }
  if (a.tokens == 0) {
    return cudaSuccess;
  }
  if (a.x == nullptr || a.w1_weight == nullptr || a.w1_scales == nullptr || a.w1_row_scales == nullptr ||
      a.w3_weight == nullptr || a.w3_scales == nullptr || a.w3_row_scales == nullptr || a.ids == nullptr ||
      (a.fold_weight != 0 && a.topk_weights == nullptr) || a.act == nullptr || a.sorted_route_ids == nullptr ||
      a.tile_expert_slot == nullptr || a.tile_m_start == nullptr || a.tile_m_count == nullptr ||
      a.dispatch_scratch == nullptr || (a.atomic_free != 0 && a.route_to_pos == nullptr)) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<uintptr_t>(a.x) & ALIGN_16_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(a.act) & ALIGN_16_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(a.w1_weight) & ALIGN_8_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(a.w3_weight) & ALIGN_8_MASK) != 0) {
    return cudaErrorInvalidValue;
  }

  const int eff_slots = (a.slots > 0) ? a.slots : local_experts;
  const int routes = a.tokens * a.topk;
  const int block_m =
      select_prefill_block_m(effective_local_routes(routes, a.experts, local_experts), eff_slots, a.block_m_override);
  const int max_tiles = prefill_max_tiles(routes, eff_slots, block_m);
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  return run_prefill_dispatch_and_w13(a, local_experts, eff_slots, 0, a.tokens, block_m, max_tiles, stream);
}

extern "C" int32_t mistralrs_v100_dsv41_mxfp4_moe_prefill_w2_band(const Dsv41Mxfp4PrefillArgs *args, int32_t col_base,
                                                                   int32_t col_count, void *band_out,
                                                                   int32_t band_dtype, int32_t band_stride,
                                                                   int64_t stream_raw) {
  if (args == nullptr) {
    return cudaErrorInvalidValue;
  }
  const Dsv41Mxfp4PrefillArgs &a = *args;
  int local_experts = 0;
  if (!validate_prefill_base(a, local_experts) || a.tokens > a.max_tokens || a.atomic_free == 0 ||
      a.slice_buf_floats < MXFP4_BLOCK || (band_dtype != DTYPE_F32 && band_dtype != DTYPE_F16)) {
    return cudaErrorInvalidValue;
  }
  if (col_base < 0 || col_count <= 0 || col_base + col_count > a.hidden || (col_base % W2_BLOCK_COLS) != 0 ||
      (col_count % W2_BLOCK_COLS != 0 && col_base + col_count != a.hidden) || band_stride < col_count) {
    return cudaErrorInvalidValue;
  }
  if (a.tokens == 0) {
    return cudaSuccess;
  }
  if (a.w2_weight == nullptr || a.w2_scales == nullptr || a.w2_row_scales == nullptr ||
      (a.fold_weight == 0 && a.topk_weights == nullptr) || a.act == nullptr || a.slice_buf == nullptr ||
      a.sorted_route_ids == nullptr || a.route_to_pos == nullptr || a.tile_expert_slot == nullptr ||
      a.tile_m_start == nullptr || a.tile_m_count == nullptr || a.dispatch_scratch == nullptr ||
      band_out == nullptr) {
    return cudaErrorInvalidValue;
  }
  const uintptr_t band_align = (band_dtype == DTYPE_F32) ? ALIGN_16_MASK : ALIGN_8_MASK;
  if ((reinterpret_cast<uintptr_t>(a.act) & ALIGN_16_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(a.slice_buf) & ALIGN_16_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(a.w2_weight) & ALIGN_8_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(band_out) & band_align) != 0) {
    return cudaErrorInvalidValue;
  }

  const int eff_slots = (a.slots > 0) ? a.slots : local_experts;
  const int routes = a.tokens * a.topk;
  const int block_m =
      select_prefill_block_m(effective_local_routes(routes, a.experts, local_experts), eff_slots, a.block_m_override);
  const int max_tiles = prefill_max_tiles(routes, eff_slots, block_m);
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  return run_prefill_w2_column_range(a, 0, a.tokens, block_m, max_tiles, col_base, col_count, band_out, band_dtype,
                                     band_stride, stream);
}
