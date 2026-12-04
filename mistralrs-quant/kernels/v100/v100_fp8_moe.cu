// W8A16 blockwise [128, 128] FP8 E4M3FN MoE kernels for SM70.
// Expert weights are repacked once at load into 32-row lane-major tiles (16 K-values = uint4 per lane,
// bytes ordered [k3, k1, k2, k0] per u32) for zero-LUT branchless decode into mma.m8n8k4 B fragments.

#include <atomic>
#include <cmath>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int FP8_GROUP = 16;
constexpr int FP8_BLOCK = 128;
constexpr int FP8_BLOCK_SHIFT = 7;
constexpr int FP8_BLOCK_GROUPS = FP8_BLOCK / FP8_GROUP;
constexpr int FP8_GROUP_SHIFT = 3;
constexpr int HALVES_PER_VEC = 8;
constexpr int HALVES2_PER_VEC = HALVES_PER_VEC / 2;
constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int TILE_ROWS = WARP;
constexpr int PACK_THREADS = 256;
constexpr int kMaxGridY = 65535;
constexpr uint32_t FP8_BYTE_PERM_K0213 = 0x3120u;
constexpr uint32_t FP8_H2_SIGN = 0x80008000u;
constexpr uint32_t FP8_H2_ABSM = 0x3f803f80u;
constexpr uint16_t FP16_SCALE_256 = 0x5c00u;

constexpr int ROW0_LANE_MASK = 17;
constexpr int M1_GROUPS_PER_WARP = 4;
constexpr int M1_MAX_SPLIT = 32;
constexpr int GATE_UP_SM_THREADS = 1024;
constexpr int GATE_UP_PAIR_SLICES = 2;
constexpr int GATE_UP_SHORT_TAIL = 4;
constexpr int DECODE_TILE_M = 8;
constexpr int DECODE_TILE_HALF_M = 4;
constexpr int MAX_DECODE_EXPERTS = 1024;
constexpr int MAX_DECODE_ROUTES = 800;
constexpr int BIN_WARPS = 8;
constexpr int BIN_THREADS = BIN_WARPS * WARP;
constexpr int BIN_EXP_PER_THREAD = MAX_DECODE_EXPERTS / BIN_THREADS;
constexpr int PART_STRIDE = TILE_ROWS + 1;
constexpr int DOWN_KSPLIT = 2;
constexpr int MAX_DOWN_TOPK = 16;
constexpr int GATE_PARTS = DOWN_KSPLIT * MAX_DOWN_TOPK;
constexpr int DOWN_SM_THREADS = 1280;
constexpr int DOWN_GROUPED_PAIRS_NARROW = 2;
constexpr int DOWN_GROUPED_PAIRS_WIDE = 4;
constexpr int DOWN_GROUPED_WIDE_COL_TILES = 16;
constexpr int DOWN_ATOMIC_MAX_INTER = 256;
constexpr int DOWN_ATOMIC_MAX_TOKENS = 16;
constexpr int DOWN_ATOMIC_WARPS = 4;
constexpr int M1_FUSED_WARPS = 16;
constexpr int GROUPED_HEAVY_ROUTES = 512;
constexpr int GROUPED_SMALL_GRID_MAX_BLOCKS = 320;
constexpr int GROUPED_MAX_SPLIT_SMALL = 16;
constexpr int GROUPED_MAX_SPLIT_LIGHT = 8;
constexpr int GROUPED_MAX_SPLIT_HEAVY = 4;
constexpr uintptr_t VEC_ALIGN_MASK = 15u;
constexpr int V100_DEFAULT_SMS = 80;
constexpr int ROUTE_SUM_THREADS = 256;
constexpr int FINALIZE_THREADS = WARP;
constexpr int FINALIZE_VEC = 4;
constexpr int FINALIZE_COLS = FINALIZE_THREADS * FINALIZE_VEC;

constexpr int SMEM_IDX17_STRIDE = 17;
constexpr int SMEM_PAD = 8;
constexpr int PTX_ROW_BLOCK = 8;
constexpr int PTX_K_STEP = 32;
constexpr int PTX_ROW_VECS = PTX_K_STEP / HALVES_PER_VEC;
constexpr int PTX_PREFILL_BLOCK_M = 32;
constexpr int PTX_PREFILL_BLOCK_M_LARGE = 64;
constexpr int PTX_LARGE_M_AVG_ROUTES = 640;

// W13 holds per-block part + acc for both gate and up; 2 row-blocks/warp keeps it at 64 acc regs (zero spill).
constexpr int W13_WARP_ROW_BLOCKS = 2;
constexpr int W13_WARP_M_ROWS = PTX_ROW_BLOCK * W13_WARP_ROW_BLOCKS;
constexpr int W13_WARPS_M_M32 = PTX_PREFILL_BLOCK_M / W13_WARP_M_ROWS;
constexpr int W13_WARPS_M_M64 = PTX_PREFILL_BLOCK_M_LARGE / W13_WARP_M_ROWS;
constexpr int W13_STD_WARPS_N = 4;
constexpr int W13_WIDE_WARPS_N = 5;
constexpr int W13_MIN_CTA_M32_STD = 2;
constexpr int W13_MIN_CTA_M32_WIDE = 1;
constexpr int W13_MIN_CTA_M64 = 1;

constexpr int W2_WARP_ROW_BLOCKS = 4;
constexpr int W2_WARP_M_ROWS = PTX_ROW_BLOCK * W2_WARP_ROW_BLOCKS;
constexpr int W2_WARPS_M_M32 = PTX_PREFILL_BLOCK_M / W2_WARP_M_ROWS;
constexpr int W2_WARPS_M_M64 = PTX_PREFILL_BLOCK_M_LARGE / W2_WARP_M_ROWS;
constexpr int W2_WARPS_N = 8;
constexpr int W2_SLICE_COLS = W2_WARPS_N * TILE_ROWS;
constexpr int W2_PASS_MAX_SLICES = 10;
constexpr int W2_NARROW_PASS_MAX_SLICES = 5;
constexpr int W2_WIDE_PASS_MAX_TOKENS = 20480;
constexpr int W2_DEFAULT_TOPK = 10;
constexpr int W2_MAX_TOPK_RESERVE = 16;
constexpr int W2_PRELOAD_MAX_INTER = 192;
constexpr int W2_SMEM_CARVEOUT_MAX = 100;
constexpr int W2_PRELOAD_MIN_CTA_M32 = 2;
constexpr int W2_PRELOAD_MIN_CTA_M64 = 1;
constexpr int W2_STREAM_MIN_CTA_M32 = 2;
constexpr int W2_STREAM_MIN_CTA_M64 = 1;

constexpr int PTX_DISPATCH_THREADS = 256;
constexpr int PTX_DISPATCH_WARPS = PTX_DISPATCH_THREADS / WARP;
constexpr int PTX_MAX_EXPERTS = 1024;
constexpr int PTX_EXP_PER_THREAD = PTX_MAX_EXPERTS / PTX_DISPATCH_THREADS;
constexpr int PTX_UNPERM_WARPS = 4;
constexpr int PTX_UNPERM_THREADS = PTX_UNPERM_WARPS * WARP;
constexpr int PTX_FLOATS_PER_VEC = 4;
constexpr int PTX_UNPERM_WARP_COLS = WARP * PTX_FLOATS_PER_VEC;
constexpr uint16_t INVALID_EXPERT_U16 = 0xffffu;

static_assert(PTX_EXP_PER_THREAD * PTX_DISPATCH_THREADS == PTX_MAX_EXPERTS,
              "prefill experts split across threads");
static_assert(BIN_EXP_PER_THREAD * BIN_THREADS == MAX_DECODE_EXPERTS,
              "decode experts split across bin threads");

__host__ __device__ __forceinline__ int lane_col(int lane) {
  return ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
}

__device__ __forceinline__ size_t tile_offset(size_t row0, int groups, int lane) {
  return row0 * static_cast<size_t>(groups) + static_cast<size_t>(lane);
}

__host__ __device__ __forceinline__ int ceil_div_block(int x) {
  return (x + FP8_BLOCK - 1) >> FP8_BLOCK_SHIFT;
}

__device__ __forceinline__ uint4 permute_fp8_vec(uint4 v) {
  v.x = __byte_perm(v.x, 0u, FP8_BYTE_PERM_K0213);
  v.y = __byte_perm(v.y, 0u, FP8_BYTE_PERM_K0213);
  v.z = __byte_perm(v.z, 0u, FP8_BYTE_PERM_K0213);
  v.w = __byte_perm(v.w, 0u, FP8_BYTE_PERM_K0213);
  return v;
}

__global__ void fp8_lane_major_kernel(const uint4 *__restrict__ src, uint4 *__restrict__ dst,
                                      size_t total_vecs, int groups) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total_vecs) {
    return;
  }
  const int lane = static_cast<int>(i & (WARP - 1));
  const size_t o = i >> 5;
  const size_t tile = o / static_cast<size_t>(groups);
  const size_t g = o - tile * static_cast<size_t>(groups);
  const size_t row = tile * TILE_ROWS + static_cast<size_t>(lane_col(lane));
  dst[i] = permute_fp8_vec(src[row * static_cast<size_t>(groups) + g]);
}

__global__ void fp8_from_lane_major_kernel(const uint4 *__restrict__ src, uint4 *__restrict__ dst,
                                           size_t total_vecs, int groups) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total_vecs) {
    return;
  }
  const int lane = static_cast<int>(i & (WARP - 1));
  const size_t o = i >> 5;
  const size_t tile = o / static_cast<size_t>(groups);
  const size_t g = o - tile * static_cast<size_t>(groups);
  const size_t row = tile * TILE_ROWS + static_cast<size_t>(lane_col(lane));
  dst[row * static_cast<size_t>(groups) + g] = permute_fp8_vec(src[i]);
}

__device__ __forceinline__ __half2 fp8_h2_scale_256() {
  const __half s = __ushort_as_half(FP16_SCALE_256);
  return __halves2half2(s, s);
}

// 4 lane-major E4M3FN bytes [k3, k1, k2, k0] -> half2(k0, k1) and half2(k2, k3); exact incl. subnormals.
__device__ __forceinline__ void decode4_fp8(uint32_t w, __half2 h2_256, __half2 *out) {
  const uint32_t u01 = ((w << 8) & FP8_H2_SIGN) | ((w << 7) & FP8_H2_ABSM);
  const uint32_t u23 = (w & FP8_H2_SIGN) | ((w >> 1) & FP8_H2_ABSM);
  out[0] = __hmul2(*reinterpret_cast<const __half2 *>(&u01), h2_256);
  out[1] = __hmul2(*reinterpret_cast<const __half2 *>(&u23), h2_256);
}

__device__ __forceinline__ void decode16_fp8(const uint4 &w, __half2 *out) {
  const __half2 h2_256 = fp8_h2_scale_256();
  decode4_fp8(w.x, h2_256, out);
  decode4_fp8(w.y, h2_256, out + 2);
  decode4_fp8(w.z, h2_256, out + 4);
  decode4_fp8(w.w, h2_256, out + 6);
}

#define V100_FP8_MMA_M8N8K4(C, A0, A1, B0, B1)                                \
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "             \
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "              \
               "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                 \
               : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
                 "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                           \
               : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ void mma_decoded_b(float c[8], const uint4 &a01, const uint4 &a23,
                                              const __half2 d[8]) {
  const unsigned int *b = reinterpret_cast<const unsigned int *>(d);
  V100_FP8_MMA_M8N8K4(c, a01.x, a01.y, b[0], b[1]);
  V100_FP8_MMA_M8N8K4(c, a01.z, a01.w, b[2], b[3]);
  V100_FP8_MMA_M8N8K4(c, a23.x, a23.y, b[4], b[5]);
  V100_FP8_MMA_M8N8K4(c, a23.z, a23.w, b[6], b[7]);
}

__device__ __forceinline__ void mma_fp8_group(float c[8], const uint4 &w, const uint4 &a01,
                                              const uint4 &a23) {
  __half2 d[8];
  decode16_fp8(w, d);
  mma_decoded_b(c, a01, a23, d);
}

__device__ __forceinline__ void load_a(const __half *x, int g, uint4 &a01, uint4 &a23) {
  const uint4 *xp = reinterpret_cast<const uint4 *>(x + g * FP8_GROUP);
  a01 = __ldg(xp);
  a23 = __ldg(xp + 1);
}

__host__ __device__ __forceinline__ constexpr int smem_stage_vec4s(int rows) {
  return (rows >> 2) * SMEM_IDX17_STRIDE;
}

__device__ __forceinline__ int smem_idx17(int row, int slot4) {
  return (row >> 2) * SMEM_IDX17_STRIDE + (row & 3) * 4 + (slot4 ^ (row & 2) ^ ((row >> 3) & 1));
}

__device__ __forceinline__ int mma884_a_row(int lane) {
  return (lane & 3) + ((lane & 16) ? 4 : 0);
}

__device__ __forceinline__ int mma884_c_row(int lane, int i) {
  return (lane & 1) + 2 * ((i >> 1) & 1) + 4 * ((lane >> 4) & 1);
}

__device__ __forceinline__ int mma884_c_col(int lane, int i) {
  return ((lane >> 2) & 3) * 8 + 2 * ((lane >> 1) & 1) + (i & 1) + 4 * (i >> 2);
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

__device__ __forceinline__ float silu_f(float v) {
  return v / (1.0f + __expf(-v));
}

__device__ __forceinline__ void st_global_cs_zero_v4_f32(float *addr) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(addr), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f)
               : "memory");
}

struct Fp8Experts {
  const uint8_t *weight;
  const float *scales;
};

struct SharedExpert {
  const __half *out;
  const __half *gate_weight;
  const __half *x;
  const float *precomputed_gate;
};

__device__ __forceinline__ const float *expert_tile_scales(const float *scales, int expert,
                                                           int col0, int scale_n, int scale_k) {
  const int sn = col0 >> FP8_BLOCK_SHIFT;
  return scales + (static_cast<size_t>(expert) * static_cast<size_t>(scale_n) + sn) *
                      static_cast<size_t>(scale_k);
}

template <bool CACHE_L2>
__device__ __forceinline__ void fp8_raw_groups(float c[8], const uint4 *wp, const __half *x,
                                               int g0, int g1) {
#pragma unroll 2
  for (int g = g0; g < g1; ++g) {
    const uint4 p = CACHE_L2 ? __ldg(wp + g * WARP) : __ldcs(wp + g * WARP);
    uint4 a01, a23;
    load_a(x, g, a01, a23);
    mma_fp8_group(c, p, a01, a23);
  }
}

template <int COUNT, bool CACHE_L2 = false>
__device__ __forceinline__ void fp8_raw_groups_fixed(float c[8], const uint4 *wp, const __half *x,
                                                     int g0) {
#pragma unroll
  for (int i = 0; i < COUNT; ++i) {
    const int g = g0 + i;
    const uint4 p = CACHE_L2 ? __ldg(wp + g * WARP) : __ldcs(wp + g * WARP);
    uint4 a01, a23;
    load_a(x, g, a01, a23);
    mma_fp8_group(c, p, a01, a23);
  }
}

template <bool CACHE_L2>
__device__ __forceinline__ void fp8_scaled_groups(float acc[8], const uint4 *wp,
                                                  const float *ts, const __half *x, int g0,
                                                  int g1) {
  if (g0 >= g1) {
    return;
  }
  const int bk0 = g0 >> FP8_GROUP_SHIFT;
  const int bk1 = (g1 - 1) >> FP8_GROUP_SHIFT;
  if (bk0 == bk1) {
    fp8_raw_groups<CACHE_L2>(acc, wp, x, g0, g1);
    const float s = __ldg(ts + bk0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] *= s;
    }
    return;
  }
  int g = g0;
  while (g < g1) {
    const int bk = g >> FP8_GROUP_SHIFT;
    const int bk_end = min(g1, (bk + 1) << FP8_GROUP_SHIFT);
    float part[8] = {};
    fp8_raw_groups<CACHE_L2>(part, wp, x, g, bk_end);
    const float s = __ldg(ts + bk);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] = fmaf(part[i], s, acc[i]);
    }
    g = bk_end;
  }
}

template <int SPLIT>
__global__ void __launch_bounds__(SPLIT *WARP)
    fp8_moe_m1_kernel(const __half *__restrict__ x, int x_per_route, Fp8Experts w,
                      const uint32_t *__restrict__ ids, __half *__restrict__ out, int route_base,
                      int topk, int n, int k) {
  __shared__ float part[SPLIT][TILE_ROWS];
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int route = route_base + static_cast<int>(blockIdx.y);
  const int expert = static_cast<int>(ids[route]);
  const int col0 = static_cast<int>(blockIdx.x) * TILE_ROWS;
  const size_t row0 = static_cast<size_t>(expert) * n + col0;
  const int groups = k / FP8_GROUP;
  const int per = (groups + SPLIT - 1) / SPLIT;
  const int g0 = warp * per;
  const int g1 = min(groups, g0 + per);
  const uint4 *wp = reinterpret_cast<const uint4 *>(w.weight) + tile_offset(row0, groups, lane);
  const float *ts = expert_tile_scales(w.scales, expert, col0, ceil_div_block(n), ceil_div_block(k));
  const __half *xr = x + static_cast<size_t>(x_per_route ? route : route / topk) * k;
  float c[8] = {};
  fp8_scaled_groups<false>(c, wp, ts, xr, g0, g1);
  store_row0(part[warp], c, lane);
  __syncthreads();
  if (warp == 0) {
    float v = 0.0f;
#pragma unroll
    for (int i = 0; i < SPLIT; ++i) {
      v += part[i][lane];
    }
    out[static_cast<size_t>(route) * n + col0 + lane] = __float2half_rn(v);
  }
}

__device__ __forceinline__ float dot8_half(const uint4 &a, const uint4 &b) {
  const __half2 *ha = reinterpret_cast<const __half2 *>(&a);
  const __half2 *hb = reinterpret_cast<const __half2 *>(&b);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < HALVES2_PER_VEC; ++i) {
    const float2 fa = __half22float2(ha[i]);
    const float2 fb = __half22float2(hb[i]);
    acc = fmaf(fa.x, fb.x, acc);
    acc = fmaf(fa.y, fb.y, acc);
  }
  return acc;
}

template <int SPLIT>
__device__ __forceinline__ void shared_gate_partials(const __half *x, const __half *gate_weight,
                                                     float *gate_part, int token, int topk,
                                                     int k) {
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int warps = topk * DOWN_KSPLIT;
  const uint4 *xs = reinterpret_cast<const uint4 *>(x + static_cast<size_t>(token) * k);
  const uint4 *ws = reinterpret_cast<const uint4 *>(gate_weight);
  for (int w = warp; w < warps; w += SPLIT) {
    float g = 0.0f;
    for (int v = w * WARP + lane; v < k / HALVES_PER_VEC; v += warps * WARP) {
      g += dot8_half(__ldg(ws + v), __ldg(xs + v));
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
      g += __shfl_xor_sync(FULL_MASK, g, offset);
    }
    if (lane == 0) {
      gate_part[w] = g;
    }
  }
}

__device__ __forceinline__ float shared_gate_factor(const float *gate_part, int warps) {
  float logit = 0.0f;
  for (int i = 0; i < warps; ++i) {
    logit += gate_part[i];
  }
  return 1.0f / (1.0f + __expf(-__half2float(__float2half_rn(logit))));
}

template <bool CACHE_L2>
__device__ __forceinline__ void fp8_gate_up_raw(float cg[8], float cu[8], const uint4 *gw,
                                                const uint4 *uw, const __half *xr, int g0,
                                                int g1) {
  if (g0 >= g1) {
    return;
  }
  uint4 pg = CACHE_L2 ? __ldg(gw + g0 * WARP) : __ldcs(gw + g0 * WARP);
  uint4 pu = CACHE_L2 ? __ldg(uw + g0 * WARP) : __ldcs(uw + g0 * WARP);
  // Decode and prefetch gate then up sequentially so only one d[8] is live at a time (0 lmem spill).
#pragma unroll 1
  for (int g = g0; g < g1; ++g) {
    uint4 a01, a23;
    load_a(xr, g, a01, a23);
    {
      __half2 d[8];
      decode16_fp8(pg, d);
      if (g + 1 < g1) {
        pg = CACHE_L2 ? __ldg(gw + (g + 1) * WARP) : __ldcs(gw + (g + 1) * WARP);
      }
      mma_decoded_b(cg, a01, a23, d);
    }
    {
      __half2 d[8];
      decode16_fp8(pu, d);
      if (g + 1 < g1) {
        pu = CACHE_L2 ? __ldg(uw + (g + 1) * WARP) : __ldcs(uw + (g + 1) * WARP);
      }
      mma_decoded_b(cu, a01, a23, d);
    }
  }
}

template <bool CACHE_L2>
__device__ __forceinline__ void fp8_gate_up_single_block(float cg[8], float cu[8], const uint4 *gw,
                                                         const uint4 *uw, const float *gs_tile,
                                                         const float *us_tile, const __half *xr,
                                                         int g0, int g1) {
  if (g0 >= g1) {
    return;
  }
  fp8_gate_up_raw<CACHE_L2>(cg, cu, gw, uw, xr, g0, g1);
  const int bk = g0 >> FP8_GROUP_SHIFT;
  const float sg = __ldg(gs_tile + bk);
  const float su = __ldg(us_tile + bk);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    cg[i] *= sg;
    cu[i] *= su;
  }
}

template <bool CACHE_L2>
__device__ __forceinline__ void fp8_gate_up_scaled(float cg[8], float cu[8], const uint4 *gw,
                                                   const uint4 *uw, const float *gs_tile,
                                                   const float *us_tile, const __half *xr, int g0,
                                                   int g1) {
  if (g0 >= g1) {
    return;
  }
  const int bk0 = g0 >> FP8_GROUP_SHIFT;
  const int bk1 = (g1 - 1) >> FP8_GROUP_SHIFT;
  if (bk0 == bk1) {
    fp8_gate_up_single_block<CACHE_L2>(cg, cu, gw, uw, gs_tile, us_tile, xr, g0, g1);
    return;
  }
  int g = g0;
  while (g < g1) {
    const int bk = g >> FP8_GROUP_SHIFT;
    const int bk_end = min(g1, (bk + 1) << FP8_GROUP_SHIFT);
    float pg[8] = {};
    float pu[8] = {};
    fp8_gate_up_raw<CACHE_L2>(pg, pu, gw, uw, xr, g, bk_end);
    const float sg = __ldg(gs_tile + bk);
    const float su = __ldg(us_tile + bk);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      cg[i] = fmaf(pg[i], sg, cg[i]);
      cu[i] = fmaf(pu[i], su, cu[i]);
    }
    g = bk_end;
  }
}

constexpr int gate_up_min_blocks(int threads) {
  return threads >= GATE_UP_SM_THREADS ? 1 : GATE_UP_SM_THREADS / threads;
}

template <int SPLIT, int SLICES>
__global__ void __launch_bounds__(SPLIT / SLICES * WARP, gate_up_min_blocks(SPLIT / SLICES * WARP))
    fp8_moe_gate_up_kernel(const __half *__restrict__ x, Fp8Experts gate, Fp8Experts up,
                           const uint32_t *__restrict__ ids,
                           const __half *__restrict__ shared_gate_weight,
                           float *__restrict__ shared_gate, __half *__restrict__ out, int topk,
                           int n, int k, int expert_base, int local_experts) {
  constexpr int WARPS = SPLIT / SLICES;
  __shared__ float part[2][SPLIT][TILE_ROWS];
  __shared__ float gate_part[GATE_PARTS];
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int route = static_cast<int>(blockIdx.y);
  const int local_e = static_cast<int>(ids[route]) - expert_base;
  const bool active_route = (local_e >= 0 && local_e < local_experts);
  const bool forms_gate = shared_gate != nullptr && shared_gate_weight != nullptr &&
                          blockIdx.x == 0 && blockIdx.y < gridDim.y / static_cast<unsigned>(topk);
  if (!active_route && !forms_gate) {
    return;
  }
  const int col0 = static_cast<int>(blockIdx.x) * TILE_ROWS;
  const int groups = k / FP8_GROUP;
  const int per = (groups + SPLIT - 1) / SPLIT;
  const int scale_n = ceil_div_block(n);
  const int scale_k = ceil_div_block(k);
  const size_t row0 = active_route ? (static_cast<size_t>(local_e) * n + col0) : 0;
  const size_t off = tile_offset(row0, groups, lane);
  const uint4 *gw = reinterpret_cast<const uint4 *>(gate.weight) + off;
  const uint4 *uw = reinterpret_cast<const uint4 *>(up.weight) + off;
  const float *gs_tile =
      active_route ? expert_tile_scales(gate.scales, local_e, col0, scale_n, scale_k) : nullptr;
  const float *us_tile =
      active_route ? expert_tile_scales(up.scales, local_e, col0, scale_n, scale_k) : nullptr;
  const __half *xr = x + static_cast<size_t>(route / topk) * k;

  if (active_route) {
#pragma unroll
    for (int s = 0; s < SLICES; ++s) {
      const int slice = s * WARPS + warp;
      float cg[8] = {};
      float cu[8] = {};
      fp8_gate_up_scaled<false>(cg, cu, gw, uw, gs_tile, us_tile, xr, slice * per,
                                min(groups, (slice + 1) * per));
      store_row0(part[0][slice], cg, lane);
      store_row0(part[1][slice], cu, lane);
    }
  }
  if (forms_gate) {
    shared_gate_partials<WARPS>(x, shared_gate_weight, gate_part, static_cast<int>(blockIdx.y),
                                topk, k);
  }
  __syncthreads();
  if (warp == 0) {
    if (active_route) {
      float g = 0.0f;
      float u = 0.0f;
#pragma unroll
      for (int i = 0; i < SPLIT; ++i) {
        g += part[0][i][lane];
        u += part[1][i][lane];
      }
      const __half gh = __float2half_rn(g);
      const __half uh = __float2half_rn(u);
      const __half act = __float2half_rn(silu_f(__half2float(gh)));
      out[static_cast<size_t>(route) * n + col0 + lane] =
          __float2half_rn(__half2float(uh) * __half2float(act));
    }
    if (forms_gate && lane == 0) {
      shared_gate[blockIdx.y] = shared_gate_factor(gate_part, topk * DOWN_KSPLIT);
    }
  }
}

inline bool gate_up_pairs(int blocks, int sms) {
  const int slots = GATE_UP_PAIR_SLICES * sms;
  const int tail = blocks % slots;
  const bool short_tail =
      blocks - tail <= slots && tail != 0 && tail * GATE_UP_SHORT_TAIL <= slots;
  return blocks > sms && !short_tail;
}

constexpr int down_min_blocks(int warps) {
  const int blocks = DOWN_SM_THREADS / (warps * WARP);
  return blocks < 1 ? 1 : (blocks > 32 ? 32 : blocks);
}

template <int TOPK>
__global__ void __launch_bounds__(TOPK *WARP, down_min_blocks(TOPK))
    fp8_moe_down_reduce_kernel(const __half *__restrict__ act, Fp8Experts down,
                               const uint32_t *__restrict__ ids,
                               const float *__restrict__ topk_weights,
                               const __half *__restrict__ shared_out,
                               const float *__restrict__ shared_gate, __half *__restrict__ out,
                               int n, int k, int expert_base, int local_experts) {
  __shared__ float part[TOPK][TILE_ROWS];
  const int lane = threadIdx.x % WARP;
  const int slot = threadIdx.x / WARP;
  const int token = static_cast<int>(blockIdx.y);
  const int route = token * TOPK + slot;
  const int col0 = static_cast<int>(blockIdx.x) * TILE_ROWS;
  const int col = col0 + lane;
  const int local_e = static_cast<int>(ids[route]) - expert_base;
  const bool row0_lane = (lane & ROW0_LANE_MASK) == 0;
  if (local_e >= 0 && local_e < local_experts) {
    const size_t row0 = static_cast<size_t>(local_e) * n + col0;
    const int groups = k / FP8_GROUP;
    const int scale_n = ceil_div_block(n);
    const int scale_k = ceil_div_block(k);
    const uint4 *wp =
        reinterpret_cast<const uint4 *>(down.weight) + tile_offset(row0, groups, lane);
    const float *ts = expert_tile_scales(down.scales, local_e, col0, scale_n, scale_k);
    const __half *xr = act + static_cast<size_t>(route) * k;
    float v[4] = {};
    if (scale_k == 1) {
      float c[8] = {};
      if (groups == FP8_BLOCK_GROUPS) {
        fp8_raw_groups_fixed<FP8_BLOCK_GROUPS>(c, wp, xr, 0);
      } else if (groups == FP8_BLOCK_GROUPS / 2) {
        fp8_raw_groups_fixed<FP8_BLOCK_GROUPS / 2>(c, wp, xr, 0);
      } else {
        fp8_raw_groups<false>(c, wp, xr, 0, groups);
      }
      if (row0_lane) {
        const float s = __ldg(ts);
        v[0] = c[0] * s;
        v[1] = c[1] * s;
        v[2] = c[4] * s;
        v[3] = c[5] * s;
      }
    } else if (groups == 2 * FP8_BLOCK_GROUPS) {
      float c0[8] = {};
      fp8_raw_groups_fixed<FP8_BLOCK_GROUPS>(c0, wp, xr, 0);
      const float s0 = __ldg(ts);
      float c1[8] = {};
      fp8_raw_groups_fixed<FP8_BLOCK_GROUPS>(c1, wp, xr, FP8_BLOCK_GROUPS);
      const float s1 = __ldg(ts + 1);
      if (row0_lane) {
        v[0] = fmaf(c1[0], s1, c0[0] * s0);
        v[1] = fmaf(c1[1], s1, c0[1] * s0);
        v[2] = fmaf(c1[4], s1, c0[4] * s0);
        v[3] = fmaf(c1[5], s1, c0[5] * s0);
      }
    } else {
      for (int bk = 0; bk < scale_k; ++bk) {
        const int g0 = bk * FP8_BLOCK_GROUPS;
        const int g1 = min(groups, g0 + FP8_BLOCK_GROUPS);
        float c[8] = {};
        fp8_raw_groups<false>(c, wp, xr, g0, g1);
        const float s = __ldg(ts + bk);
        v[0] = fmaf(c[0], s, v[0]);
        v[1] = fmaf(c[1], s, v[1]);
        v[2] = fmaf(c[4], s, v[2]);
        v[3] = fmaf(c[5], s, v[3]);
      }
    }
    if (row0_lane) {
      const int base = row0_base(lane);
      const float weight = topk_weights[route];
      const int cols[4] = {base, base | 1, base | 4, base | 5};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        part[slot][cols[i]] = weight * __half2float(__float2half_rn(v[i]));
      }
    }
  } else if (row0_lane) {
    const int base = row0_base(lane);
    part[slot][base] = 0.0f;
    part[slot][base | 1] = 0.0f;
    part[slot][base | 4] = 0.0f;
    part[slot][base | 5] = 0.0f;
  }
  float shared_value = 0.0f;
  float gate = 0.0f;
  if (slot == 0 && shared_out != nullptr) {
    shared_value = __half2float(shared_out[static_cast<size_t>(token) * n + col]);
    gate = shared_gate[token];
  }
  __syncthreads();
  if (slot != 0) {
    return;
  }
  float total = 0.0f;
#pragma unroll
  for (int i = 0; i < TOPK; ++i) {
    total += part[i][lane];
  }
  if (shared_out != nullptr) {
    total = fmaf(gate, shared_value, total);
  }
  out[static_cast<size_t>(token) * n + col] = __float2half_rn(total);
}

inline int m1_split(int groups) {
  int split = 1;
  while (split * 2 <= M1_MAX_SPLIT && split * 2 * M1_GROUPS_PER_WARP <= groups) {
    split *= 2;
  }
  return split;
}

#define V100_FP8_M1_SPLITS(X) X(1) X(2) X(4) X(8) X(16) X(32)
#define V100_FP8_GROUPED_GU_SPLITS(X) X(1) X(2) X(4) X(8) X(16)
#define V100_FP8_DOWN_TOPKS(X)                                                                 \
  X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16)

struct __align__(16) MoeDecodeTile {
  int32_t expert;
  int32_t count;
  uint16_t routes[DECODE_TILE_M];
  uint32_t pad[2];
};
static_assert(sizeof(MoeDecodeTile) == 32, "32B decode tile");

struct __align__(16) BinSmem {
  uint16_t warp_counts[BIN_WARPS * MAX_DECODE_EXPERTS];
  uint16_t exp_route_base[MAX_DECODE_EXPERTS];
  uint16_t ids[MAX_DECODE_ROUTES];
  uint16_t local_rank[MAX_DECODE_ROUTES];
  uint16_t sorted_routes[MAX_DECODE_ROUTES];
  uint16_t tile_exp[MAX_DECODE_ROUTES];
  uint16_t tile_off[MAX_DECODE_ROUTES];
  uint8_t tile_cnt[MAX_DECODE_ROUTES];
  int32_t warp_routes[BIN_WARPS];
  int32_t warp_tiles[BIN_WARPS];
  int32_t total_tiles;
};
static_assert(sizeof(BinSmem) <= 48 * 1024, "BinSmem exceeds SM70 static shared memory");

__device__ __forceinline__ unsigned int match_same_u32(unsigned int mask, uint32_t val) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  return __match_any_sync(mask, val);
#else
  unsigned int peers = 0u;
  unsigned int rem = mask;
  while (rem != 0u) {
    const int src = __ffs(rem) - 1;
    const uint32_t leader_val = __shfl_sync(mask, val, src);
    const unsigned int eq = __ballot_sync(mask, val == leader_val);
    if (val == leader_val) {
      peers = eq;
    }
    rem &= ~eq;
  }
  return peers;
#endif
}

__device__ __forceinline__ int tile_route_lo(const uint4 &td0, int r) {
  const uint32_t pair = (r & 2) ? td0.w : td0.z;
  return static_cast<int>((pair >> ((r & 1) * 16)) & 0xffffu);
}

__device__ __forceinline__ int tile_route_hi(const uint2 &td1, int r_hi_local) {
  const uint32_t pair = (r_hi_local & 2) ? td1.y : td1.x;
  return static_cast<int>((pair >> ((r_hi_local & 1) * 16)) & 0xffffu);
}

__device__ __forceinline__ int tile_route_any(const uint4 &td0, const uint2 &td1, int r) {
  return r < DECODE_TILE_HALF_M ? tile_route_lo(td0, r)
                                : tile_route_hi(td1, r - DECODE_TILE_HALF_M);
}

__device__ __forceinline__ int frag_row(int lane) {
  return (lane & 3) + ((lane & 16) ? 4 : 0);
}

__device__ __forceinline__ int frag_local_row(int lane, int i) {
  return (lane & 1) + 2 * ((i >> 1) & 1);
}

__device__ __forceinline__ int frag_col(int lane, int i) {
  return ((lane >> 2) & 3) * 8 + 2 * ((lane >> 1) & 1) + (i & 1) + 4 * (i >> 2);
}

__device__ __forceinline__ void store_half4(float dst[DECODE_TILE_HALF_M][PART_STRIDE],
                                            const float c[8], int lane, bool upper) {
  if ((lane >= 16) == upper) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      dst[frag_local_row(lane, i)][frag_col(lane, i)] = c[i];
    }
  }
}

__global__ void __launch_bounds__(BIN_THREADS)
    fp8_bin_routes_kernel(const uint32_t *__restrict__ ids, int routes, int experts,
                          int expert_base, MoeDecodeTile *__restrict__ tiles,
                          int32_t *__restrict__ num_tiles_out) {
  __shared__ BinSmem s;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int wc_vecs = (BIN_WARPS * experts) / HALVES_PER_VEC;
  for (int v = tid; v < wc_vecs; v += BIN_THREADS) {
    reinterpret_cast<uint4 *>(s.warp_counts)[v] = make_uint4(0u, 0u, 0u, 0u);
  }
  for (int r = tid; r < routes; r += BIN_THREADS) {
    const int le = static_cast<int>(__ldg(ids + r)) - expert_base;
    s.ids[r] = (le >= 0 && le < experts) ? static_cast<uint16_t>(le) : INVALID_EXPERT_U16;
  }
  __syncthreads();

  const int chunk = (routes + BIN_WARPS - 1) / BIN_WARPS;
  const int r_begin = min(routes, warp * chunk);
  const int r_end = min(routes, r_begin + chunk);
  const int steps = (r_end - r_begin + WARP - 1) / WARP;
  for (int it = 0; it < steps; ++it) {
    const int r = r_begin + it * WARP + lane;
    const uint32_t e =
        (r < r_end) ? static_cast<uint32_t>(s.ids[r]) : static_cast<uint32_t>(INVALID_EXPERT_U16);
    const bool valid = (r < r_end) && (e != static_cast<uint32_t>(INVALID_EXPERT_U16));
    const unsigned int active = __ballot_sync(FULL_MASK, valid);
    if (valid) {
      const unsigned int peers = match_same_u32(active, e);
      const int peer_rank = __popc(peers & ((1u << lane) - 1u));
      const int leader = __ffs(peers) - 1;
      uint32_t base_cnt = 0u;
      if (lane == leader) {
        base_cnt = s.warp_counts[warp * experts + e];
        s.warp_counts[warp * experts + e] = static_cast<uint16_t>(base_cnt + __popc(peers));
      }
      base_cnt = __shfl_sync(peers, base_cnt, leader);
      s.local_rank[r] = static_cast<uint16_t>(base_cnt + peer_rank);
    }
  }
  __syncthreads();

  int cnt[BIN_EXP_PER_THREAD];
  int ntiles[BIN_EXP_PER_THREAD];
  int my_routes = 0;
  int my_tiles = 0;
#pragma unroll
  for (int j = 0; j < BIN_EXP_PER_THREAD; ++j) {
    const int e = tid * BIN_EXP_PER_THREAD + j;
    int sum = 0;
    if (e < experts) {
#pragma unroll
      for (int w = 0; w < BIN_WARPS; ++w) {
        const uint16_t wc = s.warp_counts[w * experts + e];
        s.warp_counts[w * experts + e] = static_cast<uint16_t>(sum);
        sum += wc;
      }
    }
    cnt[j] = sum;
    ntiles[j] = (sum + DECODE_TILE_M - 1) / DECODE_TILE_M;
    my_routes += sum;
    my_tiles += ntiles[j];
  }

  int route_inc = my_routes;
  int tile_inc = my_tiles;
#pragma unroll
  for (int offset = 1; offset < WARP; offset <<= 1) {
    const int r_up = __shfl_up_sync(FULL_MASK, route_inc, offset);
    const int t_up = __shfl_up_sync(FULL_MASK, tile_inc, offset);
    if (lane >= offset) {
      route_inc += r_up;
      tile_inc += t_up;
    }
  }
  if (lane == WARP - 1) {
    s.warp_routes[warp] = route_inc;
    s.warp_tiles[warp] = tile_inc;
  }
  __syncthreads();

  int r_cur = route_inc - my_routes;
  int t_cur = tile_inc - my_tiles;
#pragma unroll
  for (int w = 0; w < BIN_WARPS; ++w) {
    if (w < warp) {
      r_cur += s.warp_routes[w];
      t_cur += s.warp_tiles[w];
    }
  }
  if (tid == BIN_THREADS - 1) {
    const int total = t_cur + my_tiles;
    s.total_tiles = total;
    *num_tiles_out = total;
  }

#pragma unroll
  for (int j = 0; j < BIN_EXP_PER_THREAD; ++j) {
    const int e = tid * BIN_EXP_PER_THREAD + j;
    const int c = cnt[j];
    if (c > 0) {
      s.exp_route_base[e] = static_cast<uint16_t>(r_cur);
      int rem = c;
      int roff = r_cur;
      for (int ti = 0; ti < ntiles[j]; ++ti) {
        const int tc = rem < DECODE_TILE_M ? rem : DECODE_TILE_M;
        s.tile_exp[t_cur + ti] = static_cast<uint16_t>(e);
        s.tile_off[t_cur + ti] = static_cast<uint16_t>(roff);
        s.tile_cnt[t_cur + ti] = static_cast<uint8_t>(tc);
        roff += DECODE_TILE_M;
        rem -= DECODE_TILE_M;
      }
      r_cur += c;
      t_cur += ntiles[j];
    }
  }
  __syncthreads();

  for (int r = r_begin + lane; r < r_end; r += WARP) {
    const uint16_t e = s.ids[r];
    if (e != INVALID_EXPERT_U16) {
      const uint16_t rk = s.warp_counts[warp * experts + e] + s.local_rank[r];
      s.sorted_routes[s.exp_route_base[e] + rk] = static_cast<uint16_t>(r);
    }
  }
  __syncthreads();

  const int total_vecs = s.total_tiles * 2;
  uint4 *dst_vecs = reinterpret_cast<uint4 *>(tiles);
  for (int v = tid; v < total_vecs; v += BIN_THREADS) {
    const int t = v >> 1;
    const int cnt_t = s.tile_cnt[t];
    const uint16_t *rp = s.sorted_routes + s.tile_off[t];
    if ((v & 1) == 0) {
      const uint32_t r0 = 0 < cnt_t ? rp[0] : 0u;
      const uint32_t r1 = 1 < cnt_t ? rp[1] : 0u;
      const uint32_t r2 = 2 < cnt_t ? rp[2] : 0u;
      const uint32_t r3 = 3 < cnt_t ? rp[3] : 0u;
      dst_vecs[v] = make_uint4(s.tile_exp[t], static_cast<uint32_t>(cnt_t), r0 | (r1 << 16),
                               r2 | (r3 << 16));
    } else {
      const uint32_t r4 = 4 < cnt_t ? rp[4] : 0u;
      const uint32_t r5 = 5 < cnt_t ? rp[5] : 0u;
      const uint32_t r6 = 6 < cnt_t ? rp[6] : 0u;
      const uint32_t r7 = 7 < cnt_t ? rp[7] : 0u;
      dst_vecs[v] = make_uint4(r4 | (r5 << 16), r6 | (r7 << 16), 0u, 0u);
    }
  }
}

template <int SPLIT, bool SINGLE_BLOCK>
__global__ void __launch_bounds__(SPLIT *WARP, gate_up_min_blocks(SPLIT *WARP))
    fp8_moe_grouped_gate_up_kernel(const __half *__restrict__ x, Fp8Experts gate, Fp8Experts up,
                                   const MoeDecodeTile *__restrict__ tiles,
                                   const int32_t *__restrict__ num_tiles,
                                   __half *__restrict__ out, int topk, int n, int k) {
  if (static_cast<int>(blockIdx.y) >= __ldg(num_tiles)) {
    return;
  }
  __shared__ float part[2][SPLIT][DECODE_TILE_HALF_M][PART_STRIDE];
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const MoeDecodeTile *tp = tiles + blockIdx.y;
  const uint4 td0 = __ldg(reinterpret_cast<const uint4 *>(tp));
  const int td_expert = static_cast<int>(td0.x);
  const int td_count = static_cast<int>(td0.y);
  const uint2 td1 = td_count > DECODE_TILE_HALF_M
                        ? __ldg(reinterpret_cast<const uint2 *>(tp) + 2)
                        : make_uint2(0u, 0u);
  const int col0 = static_cast<int>(blockIdx.x) * TILE_ROWS;
  const size_t row0 = static_cast<size_t>(td_expert) * n + col0;
  const int groups = k / FP8_GROUP;
  const int per = (groups + SPLIT - 1) / SPLIT;
  const int scale_n = ceil_div_block(n);
  const int scale_k = ceil_div_block(k);
  const size_t off = tile_offset(row0, groups, lane);
  const uint4 *gw = reinterpret_cast<const uint4 *>(gate.weight) + off;
  const uint4 *uw = reinterpret_cast<const uint4 *>(up.weight) + off;
  const float *gs_tile = expert_tile_scales(gate.scales, td_expert, col0, scale_n, scale_k);
  const float *us_tile = expert_tile_scales(up.scales, td_expert, col0, scale_n, scale_k);
  const int r_in = frag_row(lane);
  const int route_in = tile_route_any(td0, td1, r_in < td_count ? r_in : 0);
  const __half *xr = x + static_cast<size_t>(route_in / topk) * k;

  float cg[8] = {};
  float cu[8] = {};
  const int g0 = warp * per;
  const int g1 = min(groups, g0 + per);
  if constexpr (SINGLE_BLOCK) {
    if (td_count == DECODE_TILE_M) {
      fp8_gate_up_single_block<true>(cg, cu, gw, uw, gs_tile, us_tile, xr, g0, g1);
    } else {
      fp8_gate_up_single_block<false>(cg, cu, gw, uw, gs_tile, us_tile, xr, g0, g1);
    }
  } else {
    if (td_count == DECODE_TILE_M) {
      fp8_gate_up_scaled<true>(cg, cu, gw, uw, gs_tile, us_tile, xr, g0, g1);
    } else {
      fp8_gate_up_scaled<false>(cg, cu, gw, uw, gs_tile, us_tile, xr, g0, g1);
    }
  }
  if (td_count == 1) {
    store_row0(part[0][warp][0], cg, lane);
    store_row0(part[1][warp][0], cu, lane);
    __syncthreads();
    if (warp == 0) {
      float g = 0.0f;
      float u = 0.0f;
#pragma unroll
      for (int i = 0; i < SPLIT; ++i) {
        g += part[0][i][0][lane];
        u += part[1][i][0][lane];
      }
      const __half gh = __float2half_rn(g);
      const __half uh = __float2half_rn(u);
      const __half act = __float2half_rn(silu_f(__half2float(gh)));
      out[static_cast<size_t>(tile_route_lo(td0, 0)) * n + col0 + lane] =
          __float2half_rn(__half2float(uh) * __half2float(act));
    }
    return;
  }
  store_half4(part[0][warp], cg, lane, false);
  store_half4(part[1][warp], cu, lane, false);
  const int n_lo = min(DECODE_TILE_HALF_M, td_count);
  __syncthreads();
  for (int r = warp; r < n_lo; r += SPLIT) {
    float g = 0.0f;
    float u = 0.0f;
#pragma unroll
    for (int i = 0; i < SPLIT; ++i) {
      g += part[0][i][r][lane];
      u += part[1][i][r][lane];
    }
    const __half gh = __float2half_rn(g);
    const __half uh = __float2half_rn(u);
    const __half act = __float2half_rn(silu_f(__half2float(gh)));
    out[static_cast<size_t>(tile_route_lo(td0, r)) * n + col0 + lane] =
        __float2half_rn(__half2float(uh) * __half2float(act));
  }
  if (td_count > DECODE_TILE_HALF_M) {
    __syncthreads();
    store_half4(part[0][warp], cg, lane, true);
    store_half4(part[1][warp], cu, lane, true);
    __syncthreads();
    const int n_hi = td_count - DECODE_TILE_HALF_M;
    for (int r = warp; r < n_hi; r += SPLIT) {
      float g = 0.0f;
      float u = 0.0f;
#pragma unroll
      for (int i = 0; i < SPLIT; ++i) {
        g += part[0][i][r][lane];
        u += part[1][i][r][lane];
      }
      const __half gh = __float2half_rn(g);
      const __half uh = __float2half_rn(u);
      const __half act = __float2half_rn(silu_f(__half2float(gh)));
      out[static_cast<size_t>(tile_route_hi(td1, r)) * n + col0 + lane] =
          __float2half_rn(__half2float(uh) * __half2float(act));
    }
  }
}

// DOWN_KSPLIT=1 grouped down for inter <= 256 and tokens <= 16: warp-local 2.1 KiB SMEM transpose (0 syncthreads)
// emitting 100%-coalesced 128B L2 FP32 atomicAdd into acc_buf.
template <bool SINGLE_K_BLOCK>
__global__ void __launch_bounds__(DOWN_ATOMIC_WARPS *WARP,
                                  gate_up_min_blocks(DOWN_ATOMIC_WARPS *WARP))
    fp8_moe_grouped_down_atomic_kernel(const __half *__restrict__ act, Fp8Experts down,
                                       const MoeDecodeTile *__restrict__ tiles,
                                       const int32_t *__restrict__ num_tiles,
                                       const float *__restrict__ topk_weights,
                                       float *__restrict__ acc_buf, int topk, int n, int k) {
  if (static_cast<int>(blockIdx.y) >= __ldg(num_tiles)) {
    return;
  }
  __shared__ float part[DOWN_ATOMIC_WARPS][DECODE_TILE_HALF_M][PART_STRIDE];
  const int lane = static_cast<int>(threadIdx.x) % WARP;
  const int warp = static_cast<int>(threadIdx.x) / WARP;
  const int col_tile = static_cast<int>(blockIdx.x) * DOWN_ATOMIC_WARPS + warp;
  if (col_tile >= n / TILE_ROWS) {
    return;
  }
  const MoeDecodeTile *tp = tiles + blockIdx.y;
  const uint4 td0 = __ldg(reinterpret_cast<const uint4 *>(tp));
  const int td_expert = static_cast<int>(td0.x);
  const int td_count = static_cast<int>(td0.y);
  const uint2 td1 = td_count > DECODE_TILE_HALF_M
                        ? __ldg(reinterpret_cast<const uint2 *>(tp) + 2)
                        : make_uint2(0u, 0u);
  const int col0 = col_tile * TILE_ROWS;
  const size_t row0 = static_cast<size_t>(td_expert) * n + col0;
  const int groups = k / FP8_GROUP;
  const int scale_n = ceil_div_block(n);
  const int scale_k = ceil_div_block(k);
  const uint4 *wp =
      reinterpret_cast<const uint4 *>(down.weight) + tile_offset(row0, groups, lane);
  const float *ts = expert_tile_scales(down.scales, td_expert, col0, scale_n, scale_k);
  const int r_in = frag_row(lane);
  const int route_in = tile_route_any(td0, td1, r_in < td_count ? r_in : 0);
  const __half *xr = act + static_cast<size_t>(route_in) * k;

  float c[8] = {};
  float tile_scale = 1.0f;
  if constexpr (SINGLE_K_BLOCK) {
    if (td_count == DECODE_TILE_M) {
      if (groups == FP8_BLOCK_GROUPS) {
        fp8_raw_groups_fixed<FP8_BLOCK_GROUPS, true>(c, wp, xr, 0);
      } else if (groups == FP8_BLOCK_GROUPS / 2) {
        fp8_raw_groups_fixed<FP8_BLOCK_GROUPS / 2, true>(c, wp, xr, 0);
      } else {
        fp8_raw_groups<true>(c, wp, xr, 0, groups);
      }
    } else {
      if (groups == FP8_BLOCK_GROUPS) {
        fp8_raw_groups_fixed<FP8_BLOCK_GROUPS, false>(c, wp, xr, 0);
      } else if (groups == FP8_BLOCK_GROUPS / 2) {
        fp8_raw_groups_fixed<FP8_BLOCK_GROUPS / 2, false>(c, wp, xr, 0);
      } else {
        fp8_raw_groups<false>(c, wp, xr, 0, groups);
      }
    }
    tile_scale = __ldg(ts);
  } else {
    float p1[8] = {};
    if (td_count == DECODE_TILE_M) {
      fp8_raw_groups_fixed<FP8_BLOCK_GROUPS, true>(c, wp, xr, 0);
      if (groups == 2 * FP8_BLOCK_GROUPS) {
        fp8_raw_groups_fixed<FP8_BLOCK_GROUPS, true>(p1, wp, xr, FP8_BLOCK_GROUPS);
      } else {
        fp8_raw_groups<true>(p1, wp, xr, FP8_BLOCK_GROUPS, groups);
      }
    } else {
      fp8_raw_groups_fixed<FP8_BLOCK_GROUPS, false>(c, wp, xr, 0);
      if (groups == 2 * FP8_BLOCK_GROUPS) {
        fp8_raw_groups_fixed<FP8_BLOCK_GROUPS, false>(p1, wp, xr, FP8_BLOCK_GROUPS);
      } else {
        fp8_raw_groups<false>(p1, wp, xr, FP8_BLOCK_GROUPS, groups);
      }
    }
    const float s0 = __ldg(ts);
    const float s1 = __ldg(ts + 1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      c[i] = fmaf(p1[i], s1, c[i] * s0);
    }
  }

  const int col = col0 + lane;
  if (td_count == 1) {
    store_row0(part[warp][0], c, lane);
    __syncwarp();
    const int route = tile_route_lo(td0, 0);
    const int tok = route / topk;
    const float rw = SINGLE_K_BLOCK ? (__ldg(topk_weights + route) * tile_scale)
                                    : __ldg(topk_weights + route);
    atomicAdd(acc_buf + static_cast<size_t>(tok) * n + col, rw * part[warp][0][lane]);
    return;
  }
  store_half4(part[warp], c, lane, false);
  __syncwarp();
  const int n_lo = min(DECODE_TILE_HALF_M, td_count);
  for (int r = 0; r < n_lo; ++r) {
    const int route = tile_route_lo(td0, r);
    const int tok = route / topk;
    const float rw = SINGLE_K_BLOCK ? (__ldg(topk_weights + route) * tile_scale)
                                    : __ldg(topk_weights + route);
    atomicAdd(acc_buf + static_cast<size_t>(tok) * n + col, rw * part[warp][r][lane]);
  }
  if (td_count > DECODE_TILE_HALF_M) {
    __syncwarp();
    store_half4(part[warp], c, lane, true);
    __syncwarp();
    const int n_hi = td_count - DECODE_TILE_HALF_M;
    for (int r = 0; r < n_hi; ++r) {
      const int route = tile_route_hi(td1, r);
      const int tok = route / topk;
      const float rw = SINGLE_K_BLOCK ? (__ldg(topk_weights + route) * tile_scale)
                                      : __ldg(topk_weights + route);
      atomicAdd(acc_buf + static_cast<size_t>(tok) * n + col, rw * part[warp][r][lane]);
    }
  }
}

template <int TILE_PAIRS, bool SINGLE_K_BLOCK, bool ATOMIC>
__global__ void __launch_bounds__(TILE_PAIRS * DOWN_KSPLIT * WARP,
                                  gate_up_min_blocks(TILE_PAIRS * DOWN_KSPLIT * WARP))
    fp8_moe_grouped_down_kernel(const __half *__restrict__ act, Fp8Experts down,
                                const MoeDecodeTile *__restrict__ tiles,
                                const int32_t *__restrict__ num_tiles,
                                const float *__restrict__ topk_weights, float *__restrict__ acc_buf,
                                __half *__restrict__ ys, int topk, int n, int k) {
  if (static_cast<int>(blockIdx.y) >= __ldg(num_tiles)) {
    return;
  }
  __shared__ float part[TILE_PAIRS][DOWN_KSPLIT][DECODE_TILE_M][PART_STRIDE];
  const MoeDecodeTile *tp = tiles + blockIdx.y;
  const uint4 td0 = __ldg(reinterpret_cast<const uint4 *>(tp));
  const int td_expert = static_cast<int>(td0.x);
  const int td_count = static_cast<int>(td0.y);
  const uint2 td1 = td_count > DECODE_TILE_HALF_M
                        ? __ldg(reinterpret_cast<const uint2 *>(tp) + 2)
                        : make_uint2(0u, 0u);
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int pair = warp / DOWN_KSPLIT;
  const int khalf = warp % DOWN_KSPLIT;
  const int col_tile = static_cast<int>(blockIdx.x) * TILE_PAIRS + pair;
  const bool valid_col = col_tile < n / TILE_ROWS;
  const int groups = k / FP8_GROUP;
  const int per = groups / DOWN_KSPLIT;
  const int g0 = khalf == 0 ? 0 : per;
  const int g1 = khalf == 0 ? per : groups;
  const int scale_n = ceil_div_block(n);
  const int scale_k = ceil_div_block(k);
  const int col0 = col_tile * TILE_ROWS;

  if (valid_col) {
    const size_t row0 = static_cast<size_t>(td_expert) * n + col0;
    const uint4 *wp =
        reinterpret_cast<const uint4 *>(down.weight) + tile_offset(row0, groups, lane);
    const int r_in = frag_row(lane);
    const int route_in = tile_route_any(td0, td1, r_in < td_count ? r_in : 0);
    const __half *xr = act + static_cast<size_t>(route_in) * k;
    float c[8] = {};
    if constexpr (SINGLE_K_BLOCK) {
      if (td_count == DECODE_TILE_M) {
        fp8_raw_groups<true>(c, wp, xr, g0, g1);
      } else if (g1 - g0 == FP8_BLOCK_GROUPS / 2) {
        fp8_raw_groups_fixed<FP8_BLOCK_GROUPS / 2, false>(c, wp, xr, g0);
      } else {
        fp8_raw_groups<false>(c, wp, xr, g0, g1);
      }
    } else {
      const float *ts = expert_tile_scales(down.scales, td_expert, col0, scale_n, scale_k);
      if (td_count == DECODE_TILE_M) {
        fp8_scaled_groups<true>(c, wp, ts, xr, g0, g1);
      } else {
        fp8_scaled_groups<false>(c, wp, ts, xr, g0, g1);
      }
    }
    const int r_hi = (lane & 16) ? DECODE_TILE_HALF_M : 0;
    if (r_hi < td_count) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        part[pair][khalf][r_hi + frag_local_row(lane, i)][frag_col(lane, i)] = c[i];
      }
    }
  }
  __syncthreads();
  if (valid_col && khalf < td_count) {
    const float scale =
        SINGLE_K_BLOCK ? __ldg(expert_tile_scales(down.scales, td_expert, col0, scale_n, scale_k))
                       : 1.0f;
    const int col = col0 + lane;
    for (int r = khalf; r < td_count; r += DOWN_KSPLIT) {
      const int route = tile_route_any(td0, td1, r);
      const float sum = part[pair][0][r][lane] + part[pair][1][r][lane];
      const float val = SINGLE_K_BLOCK ? sum * scale : sum;
      if constexpr (ATOMIC) {
        const int tok = route / topk;
        const float rw = __ldg(topk_weights + route);
        atomicAdd(acc_buf + static_cast<size_t>(tok) * n + col, rw * val);
      } else {
        ys[static_cast<size_t>(route) * n + col] = __float2half_rn(val);
      }
    }
  }
}

// Single-kernel fused-SRAM MoE for tokens == 1: 1.0x HBM reads, register-resident act, pipelined down -> L2 atomicAdd.
__global__ void __launch_bounds__(M1_FUSED_WARPS *WARP, 1)
    fp8_moe_m1_fused_sram_kernel(const __half *__restrict__ x, Fp8Experts gate, Fp8Experts up,
                                 Fp8Experts down, const uint32_t *__restrict__ ids,
                                 const float *__restrict__ topk_weights,
                                 const __half *__restrict__ shared_gate_weight,
                                 float *__restrict__ shared_gate, float *__restrict__ acc_buf,
                                 int hidden, int inter, int expert_base, int local_experts) {
  __shared__ union {
    float phase_a[2][M1_FUSED_WARPS][TILE_ROWS];
    float phase_b[M1_FUSED_WARPS][PART_STRIDE];
  } part;
  __shared__ __align__(16) __half act_sh[TILE_ROWS];
  __shared__ float gate_part[M1_FUSED_WARPS];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int inter_tile = static_cast<int>(blockIdx.x);
  const int route = static_cast<int>(blockIdx.y);
  const int local_e = static_cast<int>(__ldg(ids + route)) - expert_base;
  const bool active = (local_e >= 0 && local_e < local_experts);
  const bool forms_gate = (shared_gate != nullptr && shared_gate_weight != nullptr &&
                           blockIdx.x == 0 && blockIdx.y == 0);
  if (!active && !forms_gate) {
    return;
  }

  const int inter0 = inter_tile * TILE_ROWS;
  if (active) {
    const int groups_h = hidden / FP8_GROUP;
    const int per = (groups_h + M1_FUSED_WARPS - 1) / M1_FUSED_WARPS;
    const int g0 = warp * per;
    const int g1 = min(groups_h, g0 + per);
    const size_t row0_gu = static_cast<size_t>(local_e) * inter + inter0;
    const size_t off_gu = tile_offset(row0_gu, groups_h, lane);
    const uint4 *gw = reinterpret_cast<const uint4 *>(gate.weight) + off_gu;
    const uint4 *uw = reinterpret_cast<const uint4 *>(up.weight) + off_gu;
    const int scale_n_gu = ceil_div_block(inter);
    const int scale_k_gu = ceil_div_block(hidden);
    const float *gs_tile =
        expert_tile_scales(gate.scales, local_e, inter0, scale_n_gu, scale_k_gu);
    const float *us_tile = expert_tile_scales(up.scales, local_e, inter0, scale_n_gu, scale_k_gu);
    float cg[8] = {};
    float cu[8] = {};
    fp8_gate_up_scaled<false>(cg, cu, gw, uw, gs_tile, us_tile, x, g0, g1);
    store_row0(part.phase_a[0][warp], cg, lane);
    store_row0(part.phase_a[1][warp], cu, lane);
  }
  if (forms_gate) {
    const __half2 *xs = reinterpret_cast<const __half2 *>(x);
    const __half2 *ws = reinterpret_cast<const __half2 *>(shared_gate_weight);
    const int cols2 = hidden / 2;
    float g = 0.0f;
    for (int c = tid; c < cols2; c += M1_FUSED_WARPS * WARP) {
      const float2 xv = __half22float2(__ldg(xs + c));
      const float2 wv = __half22float2(__ldg(ws + c));
      g = fmaf(xv.x, wv.x, g);
      g = fmaf(xv.y, wv.y, g);
    }
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
      g += __shfl_xor_sync(FULL_MASK, g, offset);
    }
    if (lane == 0) {
      gate_part[warp] = g;
    }
  }
  __syncthreads();

  if (warp == 0) {
    if (active) {
      float g = 0.0f;
      float u = 0.0f;
#pragma unroll
      for (int i = 0; i < M1_FUSED_WARPS; ++i) {
        g += part.phase_a[0][i][lane];
        u += part.phase_a[1][i][lane];
      }
      const __half gh = __float2half_rn(g);
      const __half uh = __float2half_rn(u);
      const __half act = __float2half_rn(silu_f(__half2float(gh)));
      act_sh[lane] = __float2half_rn(__half2float(uh) * __half2float(act));
    }
    if (forms_gate && lane == 0) {
      float logit = 0.0f;
#pragma unroll
      for (int i = 0; i < M1_FUSED_WARPS; ++i) {
        logit += gate_part[i];
      }
      shared_gate[0] = 1.0f / (1.0f + __expf(-__half2float(__float2half_rn(logit))));
    }
  }
  __syncthreads();
  if (!active) {
    return;
  }

  const int col_tiles = hidden / TILE_ROWS;
  if (warp >= col_tiles) {
    return;
  }
  const uint4 *act_v = reinterpret_cast<const uint4 *>(act_sh);
  const uint4 a01_0 = act_v[0];
  const uint4 a23_0 = act_v[1];
  const uint4 a01_1 = act_v[2];
  const uint4 a23_1 = act_v[3];
  const float rw = __ldg(topk_weights + route);
  const int groups_i = inter / FP8_GROUP;
  const int g_inter0 = inter_tile * 2;
  const int bk_down = inter0 >> FP8_BLOCK_SHIFT;
  const int scale_n_d = ceil_div_block(hidden);
  const int scale_k_d = ceil_div_block(inter);
  const uint4 *dw_base = reinterpret_cast<const uint4 *>(down.weight);

  const int col0_init = warp * TILE_ROWS;
  const size_t row0_init = static_cast<size_t>(local_e) * hidden + col0_init;
  const uint4 *wp_init = dw_base + tile_offset(row0_init, groups_i, lane) + g_inter0 * WARP;
  uint4 w0_cur = __ldcs(wp_init);
  uint4 w1_cur = __ldcs(wp_init + WARP);
  float sc_cur =
      __ldg(expert_tile_scales(down.scales, local_e, col0_init, scale_n_d, scale_k_d) + bk_down) *
      rw;

  for (int col_tile = warp; col_tile < col_tiles; col_tile += M1_FUSED_WARPS) {
    const int next_ct = col_tile + M1_FUSED_WARPS;
    uint4 w0_next = w0_cur;
    uint4 w1_next = w1_cur;
    float sc_next = sc_cur;
    if (next_ct < col_tiles) {
      const int col0_n = next_ct * TILE_ROWS;
      const size_t row0_n = static_cast<size_t>(local_e) * hidden + col0_n;
      const uint4 *wp_n = dw_base + tile_offset(row0_n, groups_i, lane) + g_inter0 * WARP;
      w0_next = __ldcs(wp_n);
      w1_next = __ldcs(wp_n + WARP);
      sc_next =
          __ldg(expert_tile_scales(down.scales, local_e, col0_n, scale_n_d, scale_k_d) + bk_down) *
          rw;
    }
    float c[8] = {};
    {
      __half2 d[8];
      decode16_fp8(w0_cur, d);
      mma_decoded_b(c, a01_0, a23_0, d);
    }
    {
      __half2 d[8];
      decode16_fp8(w1_cur, d);
      mma_decoded_b(c, a01_1, a23_1, d);
    }
    store_row0(part.phase_b[warp], c, lane);
    __syncwarp();
    atomicAdd(acc_buf + col_tile * TILE_ROWS + lane, part.phase_b[warp][lane] * sc_cur);
    __syncwarp();
    w0_cur = w0_next;
    w1_cur = w1_next;
    sc_cur = sc_next;
  }
}

__global__ void __launch_bounds__(ROUTE_SUM_THREADS)
    fp8_weighted_route_sum_kernel(const __half2 *__restrict__ ys,
                                  const float *__restrict__ weights, SharedExpert shared,
                                  __half2 *__restrict__ out, int topk, int cols2,
                                  const uint32_t *__restrict__ ids, int expert_base,
                                  int local_experts) {
  __shared__ float partial[ROUTE_SUM_THREADS / WARP];
  __shared__ float s_w[MAX_DOWN_TOPK];
  const int t = static_cast<int>(blockIdx.x);
  float gate = 0.0f;
  if (shared.out != nullptr) {
    if (shared.precomputed_gate != nullptr && shared.gate_weight == nullptr) {
      gate = __ldg(shared.precomputed_gate + t);
    } else {
      const __half2 *xs =
          reinterpret_cast<const __half2 *>(shared.x) + static_cast<size_t>(t) * cols2;
      const __half2 *ws = reinterpret_cast<const __half2 *>(shared.gate_weight);
      float g = 0.0f;
      for (int c = threadIdx.x; c < cols2; c += ROUTE_SUM_THREADS) {
        const float2 xv = __half22float2(xs[c]);
        const float2 wv = __half22float2(ws[c]);
        g = fmaf(xv.x, wv.x, g);
        g = fmaf(xv.y, wv.y, g);
      }
#pragma unroll
      for (int offset = WARP / 2; offset > 0; offset /= 2) {
        g += __shfl_xor_sync(FULL_MASK, g, offset);
      }
      if (threadIdx.x % WARP == 0) {
        partial[threadIdx.x / WARP] = g;
      }
      __syncthreads();
      g = 0.0f;
#pragma unroll
      for (int i = 0; i < ROUTE_SUM_THREADS / WARP; ++i) {
        g += partial[i];
      }
      gate = 1.0f / (1.0f + __expf(-__half2float(__float2half_rn(g))));
    }
  }
  if (topk <= MAX_DOWN_TOPK && cols2 % HALVES2_PER_VEC == 0 &&
      ((reinterpret_cast<uintptr_t>(ys) | reinterpret_cast<uintptr_t>(out) |
        reinterpret_cast<uintptr_t>(shared.out)) &
       VEC_ALIGN_MASK) == 0u) {
    if (static_cast<int>(threadIdx.x) < topk) {
      const size_t ridx = static_cast<size_t>(t) * topk + threadIdx.x;
      bool keep = true;
      if (ids != nullptr) {
        const int le = static_cast<int>(ids[ridx]) - expert_base;
        keep = (le >= 0 && le < local_experts);
      }
      s_w[threadIdx.x] = keep ? weights[ridx] : 0.0f;
    }
    __syncthreads();
    const int cols8 = cols2 / HALVES2_PER_VEC;
    const uint4 *ys8 = reinterpret_cast<const uint4 *>(ys);
    uint4 *out8 = reinterpret_cast<uint4 *>(out) + static_cast<size_t>(t) * cols8;
    for (int c8 = threadIdx.x; c8 < cols8; c8 += ROUTE_SUM_THREADS) {
      float2 acc[HALVES2_PER_VEC] = {};
      for (int k = 0; k < topk; ++k) {
        const float w = s_w[k];
        if (w == 0.0f) {
          continue;
        }
        const uint4 raw = __ldcs(ys8 + (static_cast<size_t>(t) * topk + k) * cols8 + c8);
        const __half2 *hv = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
        for (int j = 0; j < HALVES2_PER_VEC; ++j) {
          const float2 v = __half22float2(hv[j]);
          acc[j].x = fmaf(w, v.x, acc[j].x);
          acc[j].y = fmaf(w, v.y, acc[j].y);
        }
      }
      if (shared.out != nullptr) {
        const uint4 *sh8 =
            reinterpret_cast<const uint4 *>(shared.out) + static_cast<size_t>(t) * cols8;
        const uint4 sraw = __ldg(sh8 + c8);
        const __half2 *shv = reinterpret_cast<const __half2 *>(&sraw);
#pragma unroll
        for (int j = 0; j < HALVES2_PER_VEC; ++j) {
          const float2 s = __half22float2(shv[j]);
          acc[j].x = fmaf(gate, s.x, acc[j].x);
          acc[j].y = fmaf(gate, s.y, acc[j].y);
        }
      }
      uint4 packed;
      __half2 *oh = reinterpret_cast<__half2 *>(&packed);
#pragma unroll
      for (int j = 0; j < HALVES2_PER_VEC; ++j) {
        oh[j] = __floats2half2_rn(acc[j].x, acc[j].y);
      }
      out8[c8] = packed;
    }
    return;
  }
  const __half2 *shared_row =
      reinterpret_cast<const __half2 *>(shared.out) + static_cast<size_t>(t) * cols2;
  for (int c = threadIdx.x; c < cols2; c += ROUTE_SUM_THREADS) {
    float2 acc = make_float2(0.0f, 0.0f);
    for (int k = 0; k < topk; ++k) {
      const size_t ridx = static_cast<size_t>(t) * topk + k;
      if (ids != nullptr) {
        const int le = static_cast<int>(ids[ridx]) - expert_base;
        if (le < 0 || le >= local_experts) {
          continue;
        }
      }
      const float w = weights[ridx];
      const float2 v = __half22float2(ys[ridx * cols2 + c]);
      acc.x = fmaf(w, v.x, acc.x);
      acc.y = fmaf(w, v.y, acc.y);
    }
    if (shared.out != nullptr) {
      const float2 s = __half22float2(shared_row[c]);
      acc.x = fmaf(gate, s.x, acc.x);
      acc.y = fmaf(gate, s.y, acc.y);
    }
    out[static_cast<size_t>(t) * cols2 + c] = __floats2half2_rn(acc.x, acc.y);
  }
}

// High-occupancy self-zeroing finalize: reads L2-hot acc_buf, adds gated shared_out, writes F16 out, zeroes acc_buf.
__global__ void __launch_bounds__(FINALIZE_THREADS)
    fp8_moe_decode_finalize_kernel(float *__restrict__ acc_buf,
                                   const __half *__restrict__ shared_out,
                                   const float *__restrict__ shared_gate, __half *__restrict__ out,
                                   int tokens, int hidden) {
  const int tok = static_cast<int>(blockIdx.y);
  const int col =
      static_cast<int>(blockIdx.x) * FINALIZE_COLS + static_cast<int>(threadIdx.x) * FINALIZE_VEC;
  if (tok >= tokens || col >= hidden) {
    return;
  }
  const size_t idx = static_cast<size_t>(tok) * hidden + col;
  float *acc_ptr = acc_buf + idx;
  const float4 v = *reinterpret_cast<const float4 *>(acc_ptr);
  st_global_cs_zero_v4_f32(acc_ptr);
  float a0 = v.x;
  float a1 = v.y;
  float a2 = v.z;
  float a3 = v.w;
  if (shared_out != nullptr) {
    const float gate = __ldg(shared_gate + tok);
    const uint2 sraw = __ldg(reinterpret_cast<const uint2 *>(shared_out + idx));
    const __half2 *sh = reinterpret_cast<const __half2 *>(&sraw);
    const float2 s01 = __half22float2(sh[0]);
    const float2 s23 = __half22float2(sh[1]);
    a0 = fmaf(gate, s01.x, a0);
    a1 = fmaf(gate, s01.y, a1);
    a2 = fmaf(gate, s23.x, a2);
    a3 = fmaf(gate, s23.y, a3);
  }
  uint2 packed;
  __half2 *oh = reinterpret_cast<__half2 *>(&packed);
  oh[0] = __floats2half2_rn(a0, a1);
  oh[1] = __floats2half2_rn(a2, a3);
  *reinterpret_cast<uint2 *>(out + idx) = packed;
}

template <int WARPS_M, int WARPS_N>
struct Fp8W13Stage {
  static constexpr int WARPS = WARPS_M * WARPS_N;
  static constexpr int THREADS = WARPS * WARP;
  static constexpr int ROWS = WARPS_M * W13_WARP_M_ROWS;
  static constexpr int COLS = WARPS_N * TILE_ROWS;
  static constexpr int STAGE_VEC4S = smem_stage_vec4s(ROWS);
  static constexpr int TOTAL_A_VECS = ROWS * PTX_ROW_VECS;
  static constexpr int STAGE_BYTES = 2 * STAGE_VEC4S * static_cast<int>(sizeof(uint4));
  static constexpr int OUT_HALF_LD = COLS + SMEM_PAD;
  static constexpr int OUT_HALF_BYTES = ROWS * OUT_HALF_LD * static_cast<int>(sizeof(__half));
  static constexpr int OUT_ROW_VECS = COLS / HALVES_PER_VEC;
  static constexpr int W13_UNION_VEC4S =
      ((STAGE_BYTES >= OUT_HALF_BYTES ? STAGE_BYTES : OUT_HALF_BYTES) + 15) / 16;
  static constexpr int MIN_CTA =
      (WARPS_M == W13_WARPS_M_M64)
          ? W13_MIN_CTA_M64
          : ((WARPS_N == W13_WIDE_WARPS_N) ? W13_MIN_CTA_M32_WIDE : W13_MIN_CTA_M32_STD);
  static_assert(TOTAL_A_VECS <= THREADS, "one uint4 load per thread");
};

template <int WARPS_M, int WARPS_N>
struct Fp8W2Stage {
  static constexpr int WARPS = WARPS_M * WARPS_N;
  static constexpr int THREADS = WARPS * WARP;
  static constexpr int ROWS = WARPS_M * W2_WARP_M_ROWS;
  static constexpr int COLS = WARPS_N * TILE_ROWS;
  static constexpr int STAGE_VEC4S = smem_stage_vec4s(ROWS);
  static constexpr int TOTAL_A_VECS = ROWS * PTX_ROW_VECS;
  static constexpr int A_VECS_PER_THREAD = (TOTAL_A_VECS + THREADS - 1) / THREADS;
  static constexpr int STAGE_BYTES = 2 * STAGE_VEC4S * static_cast<int>(sizeof(uint4));
  static constexpr int OUT_HALF_LD = COLS + SMEM_PAD;
  static constexpr int OUT_HALF_BYTES = ROWS * OUT_HALF_LD * static_cast<int>(sizeof(__half));
  static constexpr int W2_UNION_VEC4S =
      ((STAGE_BYTES >= OUT_HALF_BYTES ? STAGE_BYTES : OUT_HALF_BYTES) + 15) / 16;
  static constexpr int PRELOAD_MIN_CTA =
      (WARPS_M == W2_WARPS_M_M64) ? W2_PRELOAD_MIN_CTA_M64 : W2_PRELOAD_MIN_CTA_M32;
  static constexpr int STREAM_MIN_CTA =
      (WARPS_M == W2_WARPS_M_M64) ? W2_STREAM_MIN_CTA_M64 : W2_STREAM_MIN_CTA_M32;
};

__host__ __device__ inline int max_tiles(int routes, int experts, int block_m) {
  return (routes + block_m - 1) / block_m + experts;
}

__global__ void __launch_bounds__(PTX_DISPATCH_THREADS)
    fp8_prefill_count_kernel(const uint32_t *__restrict__ ids, int routes, int expert_base,
                             int local_experts, int32_t *__restrict__ expert_counts) {
  const int r = static_cast<int>(blockIdx.x) * PTX_DISPATCH_THREADS + static_cast<int>(threadIdx.x);
  if (r >= routes) {
    return;
  }
  const int le = static_cast<int>(__ldg(ids + r)) - expert_base;
  if (le >= 0 && le < local_experts) {
    atomicAdd(expert_counts + le, 1);
  }
}

__global__ void __launch_bounds__(PTX_DISPATCH_THREADS)
    fp8_prefill_plan_tiles_kernel(int32_t *__restrict__ expert_counts,
                                  int32_t *__restrict__ expert_bounds,
                                  int32_t *__restrict__ tile_expert,
                                  int32_t *__restrict__ tile_m_start,
                                  int32_t *__restrict__ tile_m_count,
                                  int32_t *__restrict__ num_tiles, int local_experts,
                                  int block_m) {
  __shared__ int warp_routes[PTX_DISPATCH_WARPS];
  __shared__ int warp_tiles[PTX_DISPATCH_WARPS];
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;

  int cnt[PTX_EXP_PER_THREAD];
  int ntiles[PTX_EXP_PER_THREAD];
  int my_routes = 0;
  int my_tiles = 0;
#pragma unroll
  for (int j = 0; j < PTX_EXP_PER_THREAD; ++j) {
    const int e = tid * PTX_EXP_PER_THREAD + j;
    const int c = (e < local_experts) ? expert_counts[e] : 0;
    cnt[j] = c;
    ntiles[j] = (c + block_m - 1) / block_m;
    my_routes += c;
    my_tiles += ntiles[j];
  }

  int r_inc = my_routes;
  int t_inc = my_tiles;
#pragma unroll
  for (int o = 1; o < WARP; o <<= 1) {
    const int r_up = __shfl_up_sync(FULL_MASK, r_inc, o);
    const int t_up = __shfl_up_sync(FULL_MASK, t_inc, o);
    if (lane >= o) {
      r_inc += r_up;
      t_inc += t_up;
    }
  }
  if (lane == WARP - 1) {
    warp_routes[warp] = r_inc;
    warp_tiles[warp] = t_inc;
  }
  __syncthreads();

  int r_cur = r_inc - my_routes;
  int t_cur = t_inc - my_tiles;
#pragma unroll
  for (int w = 0; w < PTX_DISPATCH_WARPS; ++w) {
    if (w < warp) {
      r_cur += warp_routes[w];
      t_cur += warp_tiles[w];
    }
  }

#pragma unroll
  for (int j = 0; j < PTX_EXP_PER_THREAD; ++j) {
    const int e = tid * PTX_EXP_PER_THREAD + j;
    if (e < local_experts) {
      expert_bounds[e] = r_cur;
      expert_counts[e] = r_cur;
      const int c = cnt[j];
      int rem = c;
      int m0 = r_cur;
      for (int ti = 0; ti < ntiles[j]; ++ti) {
        const int tc = rem < block_m ? rem : block_m;
        tile_expert[t_cur + ti] = e;
        tile_m_start[t_cur + ti] = m0;
        tile_m_count[t_cur + ti] = tc;
        m0 += block_m;
        rem -= block_m;
      }
      r_cur += c;
      t_cur += ntiles[j];
    }
  }
  if (tid == PTX_DISPATCH_THREADS - 1) {
    expert_bounds[local_experts] = r_cur;
    num_tiles[0] = t_cur;
  }
}

__global__ void __launch_bounds__(PTX_DISPATCH_THREADS)
    fp8_prefill_scatter_kernel(const uint32_t *__restrict__ ids, int routes, int expert_base,
                               int local_experts, int32_t *__restrict__ write_cursor,
                               int32_t *__restrict__ sorted_routes,
                               int32_t *__restrict__ route_pos) {
  const int r = static_cast<int>(blockIdx.x) * PTX_DISPATCH_THREADS + static_cast<int>(threadIdx.x);
  if (r >= routes) {
    return;
  }
  const int le = static_cast<int>(__ldg(ids + r)) - expert_base;
  if (le >= 0 && le < local_experts) {
    const int pos = atomicAdd(write_cursor + le, 1);
    sorted_routes[pos] = r;
    if (route_pos != nullptr) {
      route_pos[r] = pos;
    }
  } else if (route_pos != nullptr) {
    route_pos[r] = -1;
  }
}

__global__ void __launch_bounds__(ROUTE_SUM_THREADS)
    fp8_shared_gate_kernel(const __half2 *__restrict__ x, const __half2 *__restrict__ gate_weight,
                           float *__restrict__ shared_gate, int cols2) {
  __shared__ float partial[ROUTE_SUM_THREADS / WARP];
  const int t = static_cast<int>(blockIdx.x);
  const __half2 *xs = x + static_cast<size_t>(t) * cols2;
  float g = 0.0f;
  for (int c = threadIdx.x; c < cols2; c += ROUTE_SUM_THREADS) {
    const float2 xv = __half22float2(__ldg(xs + c));
    const float2 wv = __half22float2(__ldg(gate_weight + c));
    g = fmaf(xv.x, wv.x, g);
    g = fmaf(xv.y, wv.y, g);
  }
#pragma unroll
  for (int offset = WARP / 2; offset > 0; offset /= 2) {
    g += __shfl_xor_sync(FULL_MASK, g, offset);
  }
  if ((threadIdx.x % WARP) == 0) {
    partial[threadIdx.x / WARP] = g;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < ROUTE_SUM_THREADS / WARP; ++i) {
      total += partial[i];
    }
    shared_gate[t] = 1.0f / (1.0f + __expf(-__half2float(__float2half_rn(total))));
  }
}

template <int WARPS_M, int WARPS_N>
__global__ void __launch_bounds__(Fp8W13Stage<WARPS_M, WARPS_N>::THREADS,
                                  Fp8W13Stage<WARPS_M, WARPS_N>::MIN_CTA)
    fp8_moe_w13_swiglu_ptx_kernel(const __half *__restrict__ x, Fp8Experts gate, Fp8Experts up,
                                  const int32_t *__restrict__ sorted_routes,
                                  const int32_t *__restrict__ tile_expert,
                                  const int32_t *__restrict__ tile_m_start,
                                  const int32_t *__restrict__ tile_m_count,
                                  const int32_t *__restrict__ num_tiles, __half *__restrict__ act,
                                  int tile_base, int topk, int hidden, int inter) {
  using S = Fp8W13Stage<WARPS_M, WARPS_N>;
  __shared__ __align__(16) uint4 sh_raw[S::W13_UNION_VEC4S];

  const int tile_id = static_cast<int>(blockIdx.y) + tile_base;
  if (tile_id >= __ldg(num_tiles)) {
    return;
  }

  const int expert = __ldg(tile_expert + tile_id);
  const int m_start = __ldg(tile_m_start + tile_id);
  const int m_count = __ldg(tile_m_count + tile_id);
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int warp_m = warp / WARPS_N;
  const int warp_n = warp % WARPS_N;
  const int m0 = warp_m * W13_WARP_M_ROWS;
  const int rem_m = m_count - m0;
  const int blocks = rem_m <= 0
                         ? 0
                         : (rem_m < W13_WARP_M_ROWS ? (rem_m + PTX_ROW_BLOCK - 1) / PTX_ROW_BLOCK
                                                    : W13_WARP_ROW_BLOCKS);
  const int n0 = static_cast<int>(blockIdx.x) * S::COLS;
  const int col0 = n0 + warp_n * TILE_ROWS;
  const bool live = (blocks > 0) && (col0 < inter);

  const bool loads_a = (tid < S::TOTAL_A_VECS);
  const int a_row = tid / PTX_ROW_VECS;
  const int a_slot4 = tid & (PTX_ROW_VECS - 1);
  const int a_tok =
      (loads_a && a_row < m_count) ? (__ldg(sorted_routes + m_start + a_row) / topk) : -1;

  const int groups32 = hidden / PTX_K_STEP;
  const int groups16 = groups32 * 2;
  const int scale_n = ceil_div_block(inter);
  const int scale_k = ceil_div_block(hidden);
  const size_t row0 = static_cast<size_t>(expert) * inter + static_cast<size_t>(live ? col0 : 0);
  size_t off_g = tile_offset(row0, groups16, lane);
  const uint4 *gw = reinterpret_cast<const uint4 *>(gate.weight);
  const uint4 *uw = reinterpret_cast<const uint4 *>(up.weight);
  const float *gs_tile =
      live ? expert_tile_scales(gate.scales, expert, col0, scale_n, scale_k) : nullptr;
  const float *us_tile =
      live ? expert_tile_scales(up.scales, expert, col0, scale_n, scale_k) : nullptr;

  float acc_g[W13_WARP_ROW_BLOCKS][8];
  float acc_u[W13_WARP_ROW_BLOCKS][8];
  float part_g[W13_WARP_ROW_BLOCKS][8];
  float part_u[W13_WARP_ROW_BLOCKS][8];
#pragma unroll
  for (int r = 0; r < W13_WARP_ROW_BLOCKS; ++r) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc_g[r][i] = 0.0f;
      acc_u[r][i] = 0.0f;
      part_g[r][i] = 0.0f;
      part_u[r][i] = 0.0f;
    }
  }

  uint4 a_reg = make_uint4(0u, 0u, 0u, 0u);
  if (loads_a) {
    if (a_tok >= 0) {
      a_reg = __ldg(reinterpret_cast<const uint4 *>(x + static_cast<size_t>(a_tok) * hidden +
                                                    a_slot4 * HALVES_PER_VEC));
    }
    sh_raw[smem_idx17(a_row, a_slot4)] = a_reg;
  }

  uint4 pg = make_uint4(0u, 0u, 0u, 0u);
  uint4 pu = make_uint4(0u, 0u, 0u, 0u);
  if (live) {
    pg = __ldg(gw + off_g);
    pu = __ldg(uw + off_g);
  }
  __syncthreads();

  const int a_lane_row = mma884_a_row(lane);
  for (int ch = 0; ch < groups32; ++ch) {
    const uint4 *stage_cur = sh_raw + (ch & 1) * S::STAGE_VEC4S;
    const bool has_next = (ch + 1 < groups32);
    if (has_next && loads_a) {
      a_reg = (a_tok >= 0)
                  ? __ldg(reinterpret_cast<const uint4 *>(x + static_cast<size_t>(a_tok) * hidden +
                                                          (ch + 1) * PTX_K_STEP +
                                                          a_slot4 * HALVES_PER_VEC))
                  : make_uint4(0u, 0u, 0u, 0u);
    }
    if (live) {
#pragma unroll 1
      for (int gq = 0; gq < 2; ++gq) {
        const int g = 2 * ch + gq;
        __half2 dg[8];
        __half2 du[8];
        decode16_fp8(pg, dg);
        decode16_fp8(pu, du);
        off_g += WARP;
        if (g + 1 < groups16) {
          pg = __ldg(gw + off_g);
          pu = __ldg(uw + off_g);
        }
        const int s0 = gq * 2;
        const int s1 = s0 + 1;
#pragma unroll
        for (int r = 0; r < W13_WARP_ROW_BLOCKS; ++r) {
          if (r < blocks) {
            const int row = m0 + r * PTX_ROW_BLOCK + a_lane_row;
            const uint4 a01 = stage_cur[smem_idx17(row, s0)];
            const uint4 a23 = stage_cur[smem_idx17(row, s1)];
            mma_decoded_b(part_g[r], a01, a23, dg);
            mma_decoded_b(part_u[r], a01, a23, du);
          }
        }
      }
      if (((ch & 3) == 3) || !has_next) {
        const int bk = ch >> 2;
        const float sg = __ldg(gs_tile + bk);
        const float su = __ldg(us_tile + bk);
#pragma unroll
        for (int r = 0; r < W13_WARP_ROW_BLOCKS; ++r) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc_g[r][i] = fmaf(part_g[r][i], sg, acc_g[r][i]);
            acc_u[r][i] = fmaf(part_u[r][i], su, acc_u[r][i]);
            part_g[r][i] = 0.0f;
            part_u[r][i] = 0.0f;
          }
        }
      }
    }
    if (has_next) {
      if (loads_a) {
        sh_raw[((ch + 1) & 1) * S::STAGE_VEC4S + smem_idx17(a_row, a_slot4)] = a_reg;
      }
      __syncthreads();
    }
  }
  __syncthreads();

  __half *sh_out = reinterpret_cast<__half *>(sh_raw);
  if (live) {
    const int warp_col_base = warp_n * TILE_ROWS;
#pragma unroll
    for (int r = 0; r < W13_WARP_ROW_BLOCKS; ++r) {
      if (r < blocks) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int row_in_tile = m0 + r * PTX_ROW_BLOCK + mma884_c_row(lane, i);
          if (row_in_tile < m_count) {
            const __half gh = __float2half_rn(acc_g[r][i]);
            const __half uh = __float2half_rn(acc_u[r][i]);
            const __half act_h = __float2half_rn(silu_f(__half2float(gh)));
            const int local_col = warp_col_base + mma884_c_col(lane, i);
            sh_out[row_in_tile * S::OUT_HALF_LD + local_col] =
                __float2half_rn(__half2float(uh) * __half2float(act_h));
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
}

template <int WARPS_M, int WARPS_N, bool SINGLE_K_BLOCK>
__global__ void __launch_bounds__(Fp8W2Stage<WARPS_M, WARPS_N>::THREADS,
                                  Fp8W2Stage<WARPS_M, WARPS_N>::PRELOAD_MIN_CTA)
    fp8_moe_w2_preload_ptx_kernel(const __half *__restrict__ act, Fp8Experts down,
                                  const float *__restrict__ topk_weights,
                                  const int32_t *__restrict__ sorted_routes,
                                  const int32_t *__restrict__ tile_expert,
                                  const int32_t *__restrict__ tile_m_start,
                                  const int32_t *__restrict__ tile_m_count,
                                  const int32_t *__restrict__ num_tiles,
                                  __half *__restrict__ sorted_out, int pass_stride_cols,
                                  int hidden, int inter, int pass_col_base, int pass_col_count) {
  using S = Fp8W2Stage<WARPS_M, WARPS_N>;
  extern __shared__ uint4 sh_dyn[];
  __shared__ float s_rw[S::ROWS];

  const int tile_id = static_cast<int>(blockIdx.x);
  if (tile_id >= __ldg(num_tiles)) {
    return;
  }

  const int expert = __ldg(tile_expert + tile_id);
  const int m_start = __ldg(tile_m_start + tile_id);
  const int m_count = __ldg(tile_m_count + tile_id);
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int warp_m = warp / WARPS_N;
  const int warp_n = warp % WARPS_N;
  const int m0 = warp_m * W2_WARP_M_ROWS;
  const int rem_m = m_count - m0;
  const int blocks = rem_m <= 0
                         ? 0
                         : (rem_m < W2_WARP_M_ROWS ? (rem_m + PTX_ROW_BLOCK - 1) / PTX_ROW_BLOCK
                                                   : W2_WARP_ROW_BLOCKS);
  const int slice_idx = static_cast<int>(blockIdx.y);
  const int slice_col_base = slice_idx * S::COLS;
  const int local_col0 = slice_col_base + warp_n * TILE_ROWS;
  const int global_col0 = pass_col_base + local_col0;
  const bool live = (blocks > 0) && (local_col0 < pass_col_count) && (global_col0 < hidden);

  for (int r = tid; r < S::ROWS; r += S::THREADS) {
    s_rw[r] = (r < m_count) ? __ldg(topk_weights + __ldg(sorted_routes + m_start + r)) : 0.0f;
  }

  const int act_row_vecs = inter / HALVES_PER_VEC;
  const int act_ld_vecs = act_row_vecs | 1;
  const int pad_rows = ((m_count + PTX_ROW_BLOCK - 1) / PTX_ROW_BLOCK) * PTX_ROW_BLOCK;
  for (int row = warp; row < pad_rows; row += S::WARPS) {
    uint4 *dst = sh_dyn + row * act_ld_vecs;
    if (row < m_count) {
      const uint4 *src =
          reinterpret_cast<const uint4 *>(act + static_cast<size_t>(m_start + row) * inter);
      for (int vc = lane; vc < act_row_vecs; vc += WARP) {
        dst[vc] = __ldg(src + vc);
      }
    } else {
      for (int vc = lane; vc < act_row_vecs; vc += WARP) {
        dst[vc] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }

  const int groups16 = inter / FP8_GROUP;
  const int scale_n = ceil_div_block(hidden);
  const int scale_k = ceil_div_block(inter);
  const size_t row0 =
      static_cast<size_t>(expert) * hidden + static_cast<size_t>(live ? global_col0 : 0);
  const uint4 *wp =
      reinterpret_cast<const uint4 *>(down.weight) + tile_offset(row0, groups16, lane);
  const float *ts =
      live ? expert_tile_scales(down.scales, expert, global_col0, scale_n, scale_k) : nullptr;

  float acc[W2_WARP_ROW_BLOCKS][8];
#pragma unroll
  for (int r = 0; r < W2_WARP_ROW_BLOCKS; ++r) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[r][i] = 0.0f;
    }
  }

  uint4 p = make_uint4(0u, 0u, 0u, 0u);
  if (live) {
    p = __ldg(wp);
  }
  __syncthreads();

  if (live) {
    const int row_step = PTX_ROW_BLOCK * act_ld_vecs;
    const uint4 *sh_a_base = sh_dyn + (m0 + mma884_a_row(lane)) * act_ld_vecs;
    if constexpr (SINGLE_K_BLOCK) {
#pragma unroll 1
      for (int g = 0; g < groups16; ++g) {
        __half2 d[8];
        decode16_fp8(p, d);
        if (g + 1 < groups16) {
          p = __ldg(wp + (g + 1) * WARP);
        }
        const uint4 *ar = sh_a_base + g * 2;
#pragma unroll
        for (int r = 0; r < W2_WARP_ROW_BLOCKS; ++r) {
          if (r < blocks) {
            const uint4 a01 = ar[r * row_step];
            const uint4 a23 = ar[r * row_step + 1];
            mma_decoded_b(acc[r], a01, a23, d);
          }
        }
      }
    } else {
      float part[W2_WARP_ROW_BLOCKS][8];
#pragma unroll
      for (int r = 0; r < W2_WARP_ROW_BLOCKS; ++r) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          part[r][i] = 0.0f;
        }
      }
#pragma unroll 1
      for (int g = 0; g < groups16; ++g) {
        __half2 d[8];
        decode16_fp8(p, d);
        if (g + 1 < groups16) {
          p = __ldg(wp + (g + 1) * WARP);
        }
        const uint4 *ar = sh_a_base + g * 2;
#pragma unroll
        for (int r = 0; r < W2_WARP_ROW_BLOCKS; ++r) {
          if (r < blocks) {
            const uint4 a01 = ar[r * row_step];
            const uint4 a23 = ar[r * row_step + 1];
            mma_decoded_b(part[r], a01, a23, d);
          }
        }
        if (((g & (FP8_BLOCK_GROUPS - 1)) == (FP8_BLOCK_GROUPS - 1)) || (g + 1 == groups16)) {
          const float s = __ldg(ts + (g >> FP8_GROUP_SHIFT));
#pragma unroll
          for (int r = 0; r < W2_WARP_ROW_BLOCKS; ++r) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              acc[r][i] = fmaf(part[r][i], s, acc[r][i]);
              part[r][i] = 0.0f;
            }
          }
        }
      }
    }
  }

  const float block_scale = (SINGLE_K_BLOCK && live) ? __ldg(ts) : 1.0f;
  __syncthreads();
  __half *sh_h = reinterpret_cast<__half *>(sh_dyn);
  if (live) {
    const int warp_col_base = warp_n * TILE_ROWS;
#pragma unroll
    for (int r = 0; r < W2_WARP_ROW_BLOCKS; ++r) {
      if (r < blocks) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int row_in_tile = m0 + r * PTX_ROW_BLOCK + mma884_c_row(lane, i);
          if (row_in_tile < m_count) {
            const float scaled = SINGLE_K_BLOCK ? __fmul_rn(acc[r][i], block_scale) : acc[r][i];
            const float val = __fmul_rn(scaled, s_rw[row_in_tile]);
            sh_h[row_in_tile * S::OUT_HALF_LD + warp_col_base + mma884_c_col(lane, i)] =
                __float2half_rn(val);
          }
        }
      }
    }
  }
  __syncthreads();

  const int c8 = lane * HALVES_PER_VEC;
  const int rem_cols = pass_col_count - (slice_col_base + c8);
  const int rem_global = hidden - (pass_col_base + slice_col_base + c8);
  const int valid_cols = rem_cols < rem_global ? rem_cols : rem_global;
  if (valid_cols >= HALVES_PER_VEC) {
    for (int row = warp; row < m_count; row += S::WARPS) {
      __half *dst =
          sorted_out + static_cast<size_t>(m_start + row) * pass_stride_cols + slice_col_base + c8;
      const uint4 v = *reinterpret_cast<const uint4 *>(sh_h + row * S::OUT_HALF_LD + c8);
      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                   :
                   : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                   : "memory");
    }
  } else if (valid_cols >= PTX_FLOATS_PER_VEC) {
    for (int row = warp; row < m_count; row += S::WARPS) {
      __half *dst =
          sorted_out + static_cast<size_t>(m_start + row) * pass_stride_cols + slice_col_base + c8;
      *reinterpret_cast<uint2 *>(dst) =
          *reinterpret_cast<const uint2 *>(sh_h + row * S::OUT_HALF_LD + c8);
    }
  }
}

template <int WARPS_M, int WARPS_N>
__global__ void __launch_bounds__(Fp8W2Stage<WARPS_M, WARPS_N>::THREADS,
                                  Fp8W2Stage<WARPS_M, WARPS_N>::STREAM_MIN_CTA)
    fp8_moe_w2_slice_ptx_kernel(const __half *__restrict__ act, Fp8Experts down,
                                const float *__restrict__ topk_weights,
                                const int32_t *__restrict__ sorted_routes,
                                const int32_t *__restrict__ tile_expert,
                                const int32_t *__restrict__ tile_m_start,
                                const int32_t *__restrict__ tile_m_count,
                                const int32_t *__restrict__ num_tiles,
                                __half *__restrict__ sorted_out, int pass_stride_cols, int hidden,
                                int inter, int pass_col_base, int pass_col_count) {
  using S = Fp8W2Stage<WARPS_M, WARPS_N>;
  __shared__ __align__(16) uint4 sh_raw[S::W2_UNION_VEC4S];
  __shared__ float s_rw[S::ROWS];

  const int tile_id = static_cast<int>(blockIdx.x);
  if (tile_id >= __ldg(num_tiles)) {
    return;
  }

  const int expert = __ldg(tile_expert + tile_id);
  const int m_start = __ldg(tile_m_start + tile_id);
  const int m_count = __ldg(tile_m_count + tile_id);
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int warp_m = warp / WARPS_N;
  const int warp_n = warp % WARPS_N;
  const int m0 = warp_m * W2_WARP_M_ROWS;
  const int rem_m = m_count - m0;
  const int blocks = rem_m <= 0
                         ? 0
                         : (rem_m < W2_WARP_M_ROWS ? (rem_m + PTX_ROW_BLOCK - 1) / PTX_ROW_BLOCK
                                                   : W2_WARP_ROW_BLOCKS);
  const int slice_idx = static_cast<int>(blockIdx.y);
  const int slice_col_base = slice_idx * S::COLS;
  const int local_col0 = slice_col_base + warp_n * TILE_ROWS;
  const int global_col0 = pass_col_base + local_col0;
  const bool live = (blocks > 0) && (local_col0 < pass_col_count) && (global_col0 < hidden);

  for (int r = tid; r < S::ROWS; r += S::THREADS) {
    s_rw[r] = (r < m_count) ? __ldg(topk_weights + __ldg(sorted_routes + m_start + r)) : 0.0f;
  }

  const int groups32 = inter / PTX_K_STEP;
  const int groups16 = groups32 * 2;
  const int scale_n = ceil_div_block(hidden);
  const int scale_k = ceil_div_block(inter);
  const size_t row0 =
      static_cast<size_t>(expert) * hidden + static_cast<size_t>(live ? global_col0 : 0);
  const uint4 *wp =
      reinterpret_cast<const uint4 *>(down.weight) + tile_offset(row0, groups16, lane);
  const float *ts =
      live ? expert_tile_scales(down.scales, expert, global_col0, scale_n, scale_k) : nullptr;

  float acc[W2_WARP_ROW_BLOCKS][8];
  float part[W2_WARP_ROW_BLOCKS][8];
#pragma unroll
  for (int r = 0; r < W2_WARP_ROW_BLOCKS; ++r) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[r][i] = 0.0f;
      part[r][i] = 0.0f;
    }
  }

  uint4 a_reg[S::A_VECS_PER_THREAD];
#pragma unroll
  for (int ai = 0; ai < S::A_VECS_PER_THREAD; ++ai) {
    const int vi = tid + ai * S::THREADS;
    if (vi < S::TOTAL_A_VECS) {
      const int a_row = vi / PTX_ROW_VECS;
      const int a_slot4 = vi & (PTX_ROW_VECS - 1);
      a_reg[ai] = (a_row < m_count)
                      ? __ldg(reinterpret_cast<const uint4 *>(
                            act + static_cast<size_t>(m_start + a_row) * inter +
                            a_slot4 * HALVES_PER_VEC))
                      : make_uint4(0u, 0u, 0u, 0u);
      sh_raw[smem_idx17(a_row, a_slot4)] = a_reg[ai];
    }
  }

  uint4 p0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 p1 = make_uint4(0u, 0u, 0u, 0u);
  if (live) {
    p0 = __ldg(wp);
    p1 = __ldg(wp + WARP);
  }
  __syncthreads();

  const int a_lane_row = mma884_a_row(lane);
  for (int ch = 0; ch < groups32; ++ch) {
    const uint4 *stage_cur = sh_raw + (ch & 1) * S::STAGE_VEC4S;
    const bool has_next = (ch + 1 < groups32);
    if (has_next) {
#pragma unroll
      for (int ai = 0; ai < S::A_VECS_PER_THREAD; ++ai) {
        const int vi = tid + ai * S::THREADS;
        if (vi < S::TOTAL_A_VECS) {
          const int a_row = vi / PTX_ROW_VECS;
          const int a_slot4 = vi & (PTX_ROW_VECS - 1);
          a_reg[ai] = (a_row < m_count)
                          ? __ldg(reinterpret_cast<const uint4 *>(
                                act + static_cast<size_t>(m_start + a_row) * inter +
                                (ch + 1) * PTX_K_STEP + a_slot4 * HALVES_PER_VEC))
                          : make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    if (live) {
      __half2 d[8];
      decode16_fp8(p0, d);
      if (has_next) {
        p0 = __ldg(wp + (2 * ch + 2) * WARP);
      }
#pragma unroll
      for (int r = 0; r < W2_WARP_ROW_BLOCKS; ++r) {
        if (r < blocks) {
          const int row = m0 + r * PTX_ROW_BLOCK + a_lane_row;
          const uint4 a01 = stage_cur[smem_idx17(row, 0)];
          const uint4 a23 = stage_cur[smem_idx17(row, 1)];
          mma_decoded_b(part[r], a01, a23, d);
        }
      }

      decode16_fp8(p1, d);
      if (has_next) {
        p1 = __ldg(wp + (2 * ch + 3) * WARP);
      }
#pragma unroll
      for (int r = 0; r < W2_WARP_ROW_BLOCKS; ++r) {
        if (r < blocks) {
          const int row = m0 + r * PTX_ROW_BLOCK + a_lane_row;
          const uint4 a01 = stage_cur[smem_idx17(row, 2)];
          const uint4 a23 = stage_cur[smem_idx17(row, 3)];
          mma_decoded_b(part[r], a01, a23, d);
        }
      }

      if (((ch & 3) == 3) || !has_next) {
        const float s = __ldg(ts + (ch >> 2));
#pragma unroll
        for (int r = 0; r < W2_WARP_ROW_BLOCKS; ++r) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc[r][i] = fmaf(part[r][i], s, acc[r][i]);
            part[r][i] = 0.0f;
          }
        }
      }
    }
    if (has_next) {
#pragma unroll
      for (int ai = 0; ai < S::A_VECS_PER_THREAD; ++ai) {
        const int vi = tid + ai * S::THREADS;
        if (vi < S::TOTAL_A_VECS) {
          const int a_row = vi / PTX_ROW_VECS;
          const int a_slot4 = vi & (PTX_ROW_VECS - 1);
          sh_raw[((ch + 1) & 1) * S::STAGE_VEC4S + smem_idx17(a_row, a_slot4)] = a_reg[ai];
        }
      }
      __syncthreads();
    }
  }

  __syncthreads();
  __half *sh_h = reinterpret_cast<__half *>(sh_raw);
  if (live) {
    const int warp_col_base = warp_n * TILE_ROWS;
#pragma unroll
    for (int r = 0; r < W2_WARP_ROW_BLOCKS; ++r) {
      if (r < blocks) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int row_in_tile = m0 + r * PTX_ROW_BLOCK + mma884_c_row(lane, i);
          if (row_in_tile < m_count) {
            const float val = __fmul_rn(acc[r][i], s_rw[row_in_tile]);
            sh_h[row_in_tile * S::OUT_HALF_LD + warp_col_base + mma884_c_col(lane, i)] =
                __float2half_rn(val);
          }
        }
      }
    }
  }
  __syncthreads();

  const int c8 = lane * HALVES_PER_VEC;
  const int rem_cols = pass_col_count - (slice_col_base + c8);
  const int rem_global = hidden - (pass_col_base + slice_col_base + c8);
  const int valid_cols = rem_cols < rem_global ? rem_cols : rem_global;
  if (valid_cols >= HALVES_PER_VEC) {
    for (int row = warp; row < m_count; row += S::WARPS) {
      __half *dst =
          sorted_out + static_cast<size_t>(m_start + row) * pass_stride_cols + slice_col_base + c8;
      const uint4 v = *reinterpret_cast<const uint4 *>(sh_h + row * S::OUT_HALF_LD + c8);
      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                   :
                   : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                   : "memory");
    }
  } else if (valid_cols >= PTX_FLOATS_PER_VEC) {
    for (int row = warp; row < m_count; row += S::WARPS) {
      __half *dst =
          sorted_out + static_cast<size_t>(m_start + row) * pass_stride_cols + slice_col_base + c8;
      *reinterpret_cast<uint2 *>(dst) =
          *reinterpret_cast<const uint2 *>(sh_h + row * S::OUT_HALF_LD + c8);
    }
  }
}

__global__ void __launch_bounds__(PTX_UNPERM_THREADS)
    fp8_moe_unpermute_sum_kernel(const __half *__restrict__ sorted_out,
                                 const int32_t *__restrict__ route_pos,
                                 const __half *__restrict__ shared_out,
                                 const float *__restrict__ shared_gate, __half *__restrict__ out,
                                 int tokens, int topk, int hidden, int col_base, int out_cols,
                                 int band_col_off, int pass_col_count, int pass_stride_cols,
                                 int chunks_per_row) {
  const int global_warp =
      static_cast<int>(blockIdx.x) * PTX_UNPERM_WARPS + (static_cast<int>(threadIdx.x) / WARP);
  const int lane = static_cast<int>(threadIdx.x) % WARP;
  const int tok = global_warp / chunks_per_row;
  if (tok >= tokens) {
    return;
  }
  const int chunk_idx = global_warp % chunks_per_row;
  const int pass_c = chunk_idx * PTX_UNPERM_WARP_COLS + lane * PTX_FLOATS_PER_VEC;
  const int band_c = band_col_off + pass_c;
  const int global_c = col_base + band_c;
  const bool col_valid = (pass_c < pass_col_count) && (band_c < out_cols) && (global_c < hidden);

  int p_cached = -1;
  if (topk <= WARP && lane < topk) {
    p_cached = __ldg(route_pos + static_cast<size_t>(tok) * topk + lane);
  }

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
  for (int k = 0; k < topk; ++k) {
    const int pos = (topk <= WARP) ? __shfl_sync(FULL_MASK, p_cached, k)
                                   : __ldg(route_pos + static_cast<size_t>(tok) * topk + k);
    if (pos >= 0 && col_valid) {
      const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(
          sorted_out + static_cast<size_t>(pos) * pass_stride_cols + pass_c));
      const __half2 *hv = reinterpret_cast<const __half2 *>(&raw);
      const float2 f01 = __half22float2(hv[0]);
      const float2 f23 = __half22float2(hv[1]);
      acc0 += f01.x;
      acc1 += f01.y;
      acc2 += f23.x;
      acc3 += f23.y;
    }
  }

  float gate = 0.0f;
  if (shared_out != nullptr) {
    if (lane == 0) {
      gate = __ldg(shared_gate + tok);
    }
    gate = __shfl_sync(FULL_MASK, gate, 0);
  }
  if (!col_valid) {
    return;
  }
  if (shared_out != nullptr) {
    const uint2 sraw = __ldg(
        reinterpret_cast<const uint2 *>(shared_out + static_cast<size_t>(tok) * hidden + global_c));
    const __half2 *shv = reinterpret_cast<const __half2 *>(&sraw);
    const float2 s01 = __half22float2(shv[0]);
    const float2 s23 = __half22float2(shv[1]);
    acc0 = fmaf(gate, s01.x, acc0);
    acc1 = fmaf(gate, s01.y, acc1);
    acc2 = fmaf(gate, s23.x, acc2);
    acc3 = fmaf(gate, s23.y, acc3);
  }

  uint2 packed;
  __half2 *oh = reinterpret_cast<__half2 *>(&packed);
  oh[0] = __floats2half2_rn(acc0, acc1);
  oh[1] = __floats2half2_rn(acc2, acc3);
  *reinterpret_cast<uint2 *>(out + static_cast<size_t>(tok) * out_cols + band_c) = packed;
}

template <typename KernelFn>
static void ensure_max_smem_carveout(KernelFn kernel, std::atomic<uint32_t> &configured_mask) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
    return;
  }
  const uint32_t bit = 1u << static_cast<unsigned int>(dev);
  if ((configured_mask.load(std::memory_order_relaxed) & bit) != 0u) {
    return;
  }
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                           W2_SMEM_CARVEOUT_MAX) == cudaSuccess) {
    configured_mask.fetch_or(bit, std::memory_order_relaxed);
  }
}

}  // namespace

struct Fp8MoeDecodeArgs {
  const void *x;
  const uint8_t *weight[3];
  const float *scales[3];
  const uint32_t *ids;
  const float *topk_weights;
  const void *shared_out;
  const void *shared_gate_weight;
  void *shared_gate;
  void *act;
  float *acc_buf;
  void *ys;
  void *tiles;
  int32_t *num_tiles;
  void *out;
  int32_t tokens;
  int32_t experts;
  int32_t topk;
  int32_t hidden;
  int32_t inter;
  int32_t expert_base;
  int32_t prebinned;
  int32_t skip_finalize;
};

struct Fp8MoePrefillArgs {
  const void *x;
  const uint8_t *weight[3];
  const float *scales[3];
  const uint32_t *ids;
  const float *topk_weights;
  const void *shared_out;
  const void *shared_gate_weight;
  float *shared_gate;
  void *act;
  float *slice_buf;
  int32_t *expert_counts;
  int32_t *expert_bounds;
  int32_t *sorted_routes;
  int32_t *tile_expert;
  int32_t *tile_m_start;
  int32_t *tile_m_count;
  int32_t *num_tiles;
  void *out;
  int32_t tokens;
  int32_t local_experts;
  int32_t expert_base;
  int32_t topk;
  int32_t hidden;
  int32_t inter;
  int64_t slice_buf_floats;
};

static int max_decode_tiles(int routes, int experts) {
  const int active = routes < experts ? routes : experts;
  return active + (routes - active) / DECODE_TILE_M;
}

static bool use_atomic_grouped_down(const Fp8MoeDecodeArgs &a) {
  return a.tokens <= DOWN_ATOMIC_MAX_TOKENS && a.acc_buf != nullptr && a.hidden % FINALIZE_VEC == 0;
}

static bool use_grouped_decode(const Fp8MoeDecodeArgs &a) {
  return a.tokens > 1 && a.tokens * a.topk <= MAX_DECODE_ROUTES && a.experts > 0 &&
         a.experts <= MAX_DECODE_EXPERTS && a.tiles != nullptr && a.num_tiles != nullptr &&
         (use_atomic_grouped_down(a) || (a.ys != nullptr && a.hidden % 2 == 0));
}

static cudaError_t launch_grouped_fp8_gate_up(const Fp8MoeDecodeArgs &a, cudaStream_t stream) {
  const Fp8Experts gate = {a.weight[0], a.scales[0]};
  const Fp8Experts up = {a.weight[1], a.scales[1]};
  const __half *x = static_cast<const __half *>(a.x);
  const MoeDecodeTile *tiles = static_cast<const MoeDecodeTile *>(a.tiles);
  __half *act = static_cast<__half *>(a.act);
  const int routes = a.tokens * a.topk;
  const int max_t = max_decode_tiles(routes, a.experts);
  const int n_blocks = a.inter / TILE_ROWS;
  const dim3 grid(n_blocks, max_t);
  const int cap = routes > GROUPED_HEAVY_ROUTES
                      ? GROUPED_MAX_SPLIT_HEAVY
                      : (n_blocks * max_t <= GROUPED_SMALL_GRID_MAX_BLOCKS
                             ? GROUPED_MAX_SPLIT_SMALL
                             : GROUPED_MAX_SPLIT_LIGHT);
  const int groups = a.hidden / FP8_GROUP;
  const int raw_split = m1_split(groups);
  const int split = raw_split < cap ? raw_split : cap;
  const int per = (groups + split - 1) / split;
  const bool single_block = (per <= FP8_BLOCK_GROUPS) && ((FP8_BLOCK_GROUPS % per) == 0);
  if (single_block) {
    switch (split) {
#define V100_FP8_GROUPED_GU_SB_CASE(S)                                                             \
  case S:                                                                                          \
    fp8_moe_grouped_gate_up_kernel<S, true><<<grid, S * WARP, 0, stream>>>(                        \
        x, gate, up, tiles, a.num_tiles, act, a.topk, a.inter, a.hidden);                          \
    break;
      V100_FP8_GROUPED_GU_SPLITS(V100_FP8_GROUPED_GU_SB_CASE)
#undef V100_FP8_GROUPED_GU_SB_CASE
      default:
        return cudaErrorInvalidValue;
    }
  } else {
    switch (split) {
#define V100_FP8_GROUPED_GU_MB_CASE(S)                                                             \
  case S:                                                                                          \
    fp8_moe_grouped_gate_up_kernel<S, false><<<grid, S * WARP, 0, stream>>>(                       \
        x, gate, up, tiles, a.num_tiles, act, a.topk, a.inter, a.hidden);                          \
    break;
      V100_FP8_GROUPED_GU_SPLITS(V100_FP8_GROUPED_GU_MB_CASE)
#undef V100_FP8_GROUPED_GU_MB_CASE
      default:
        return cudaErrorInvalidValue;
    }
  }
  return cudaGetLastError();
}

template <int TILE_PAIRS, bool SINGLE_K_BLOCK>
static cudaError_t launch_grouped_fp8_down_pairs(const Fp8MoeDecodeArgs &a, const Fp8Experts &down,
                                                 const MoeDecodeTile *tiles, dim3 grid,
                                                 bool use_atomic, cudaStream_t stream) {
  const int threads = TILE_PAIRS * DOWN_KSPLIT * WARP;
  const __half *act = static_cast<const __half *>(a.act);
  if (use_atomic) {
    fp8_moe_grouped_down_kernel<TILE_PAIRS, SINGLE_K_BLOCK, true><<<grid, threads, 0, stream>>>(
        act, down, tiles, a.num_tiles, a.topk_weights, a.acc_buf, nullptr, a.topk, a.hidden,
        a.inter);
  } else {
    fp8_moe_grouped_down_kernel<TILE_PAIRS, SINGLE_K_BLOCK, false><<<grid, threads, 0, stream>>>(
        act, down, tiles, a.num_tiles, a.topk_weights, nullptr, static_cast<__half *>(a.ys), a.topk,
        a.hidden, a.inter);
  }
  return cudaGetLastError();
}

static cudaError_t launch_grouped_fp8_down(const Fp8MoeDecodeArgs &a, const Fp8Experts &down,
                                           const MoeDecodeTile *tiles, int routes, bool use_atomic,
                                           cudaStream_t stream) {
  const int col_tiles = a.hidden / TILE_ROWS;
  const int max_t = max_decode_tiles(routes, a.experts);
  const __half *act = static_cast<const __half *>(a.act);
  const bool single_k = (a.inter <= FP8_BLOCK);
  if (use_atomic && a.inter <= DOWN_ATOMIC_MAX_INTER) {
    const dim3 grid((col_tiles + DOWN_ATOMIC_WARPS - 1) / DOWN_ATOMIC_WARPS, max_t);
    if (single_k) {
      fp8_moe_grouped_down_atomic_kernel<true><<<grid, DOWN_ATOMIC_WARPS * WARP, 0, stream>>>(
          act, down, tiles, a.num_tiles, a.topk_weights, a.acc_buf, a.topk, a.hidden, a.inter);
    } else {
      fp8_moe_grouped_down_atomic_kernel<false><<<grid, DOWN_ATOMIC_WARPS * WARP, 0, stream>>>(
          act, down, tiles, a.num_tiles, a.topk_weights, a.acc_buf, a.topk, a.hidden, a.inter);
    }
    return cudaGetLastError();
  }
  if (col_tiles >= DOWN_GROUPED_WIDE_COL_TILES) {
    const dim3 grid((col_tiles + DOWN_GROUPED_PAIRS_WIDE - 1) / DOWN_GROUPED_PAIRS_WIDE, max_t);
    return single_k ? launch_grouped_fp8_down_pairs<DOWN_GROUPED_PAIRS_WIDE, true>(
                          a, down, tiles, grid, use_atomic, stream)
                    : launch_grouped_fp8_down_pairs<DOWN_GROUPED_PAIRS_WIDE, false>(
                          a, down, tiles, grid, use_atomic, stream);
  }
  const dim3 grid((col_tiles + DOWN_GROUPED_PAIRS_NARROW - 1) / DOWN_GROUPED_PAIRS_NARROW, max_t);
  return single_k ? launch_grouped_fp8_down_pairs<DOWN_GROUPED_PAIRS_NARROW, true>(
                        a, down, tiles, grid, use_atomic, stream)
                  : launch_grouped_fp8_down_pairs<DOWN_GROUPED_PAIRS_NARROW, false>(
                        a, down, tiles, grid, use_atomic, stream);
}

static cudaError_t launch_fp8_gate_up(const Fp8MoeDecodeArgs &a, cudaStream_t stream) {
  const Fp8Experts gate = {a.weight[0], a.scales[0]};
  const Fp8Experts up = {a.weight[1], a.scales[1]};
  const __half *x = static_cast<const __half *>(a.x);
  const __half *shared_gate_weight = static_cast<const __half *>(a.shared_gate_weight);
  float *shared_gate = static_cast<float *>(a.shared_gate);
  __half *act = static_cast<__half *>(a.act);
  const dim3 grid(a.inter / TILE_ROWS, a.tokens * a.topk);
  const int split = m1_split(a.hidden / FP8_GROUP);
  if (split == M1_MAX_SPLIT && gate_up_pairs(static_cast<int>(grid.x * grid.y), V100_DEFAULT_SMS)) {
    fp8_moe_gate_up_kernel<M1_MAX_SPLIT, GATE_UP_PAIR_SLICES>
        <<<grid, M1_MAX_SPLIT / GATE_UP_PAIR_SLICES * WARP, 0, stream>>>(
            x, gate, up, a.ids, shared_gate_weight, shared_gate, act, a.topk, a.inter, a.hidden,
            a.expert_base, a.experts);
    return cudaGetLastError();
  }
  switch (split) {
#define V100_FP8_GU_CASE(S)                                                                        \
  case S:                                                                                          \
    fp8_moe_gate_up_kernel<S, 1><<<grid, S * WARP, 0, stream>>>(                                   \
        x, gate, up, a.ids, shared_gate_weight, shared_gate, act, a.topk, a.inter, a.hidden,       \
        a.expert_base, a.experts);                                                                 \
    break;
    V100_FP8_M1_SPLITS(V100_FP8_GU_CASE)
#undef V100_FP8_GU_CASE
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

static inline bool ptx_prefill_use_m64(int routes, int local_experts) {
  return local_experts > 0 && routes >= local_experts * PTX_LARGE_M_AVG_ROUTES;
}

template <int WARPS_M>
static cudaError_t launch_fp8_w13_m(const Fp8MoePrefillArgs &a, const Fp8Experts &gate,
                                    const Fp8Experts &up, int tiles, cudaStream_t stream) {
  const __half *x = static_cast<const __half *>(a.x);
  __half *act = static_cast<__half *>(a.act);
  if constexpr (WARPS_M == W13_WARPS_M_M32) {
    if (a.inter % (W13_WIDE_WARPS_N * TILE_ROWS) == 0) {
      constexpr int W13_COLS = W13_WIDE_WARPS_N * TILE_ROWS;
      const int n_blocks = a.inter / W13_COLS;
      for (int tile0 = 0; tile0 < tiles; tile0 += kMaxGridY) {
        const int chunk = tiles - tile0 < kMaxGridY ? tiles - tile0 : kMaxGridY;
        fp8_moe_w13_swiglu_ptx_kernel<WARPS_M, W13_WIDE_WARPS_N>
            <<<dim3(n_blocks, chunk), Fp8W13Stage<WARPS_M, W13_WIDE_WARPS_N>::THREADS, 0, stream>>>(
                x, gate, up, a.sorted_routes, a.tile_expert, a.tile_m_start, a.tile_m_count,
                a.num_tiles, act, tile0, a.topk, a.hidden, a.inter);
      }
      return cudaGetLastError();
    }
  }
  if constexpr (WARPS_M == W13_WARPS_M_M64) {
    static std::atomic<uint32_t> carveout_w13_std{0u};
    ensure_max_smem_carveout(fp8_moe_w13_swiglu_ptx_kernel<WARPS_M, W13_STD_WARPS_N>,
                             carveout_w13_std);
  }
  constexpr int W13_COLS = W13_STD_WARPS_N * TILE_ROWS;
  const int n_blocks = (a.inter + W13_COLS - 1) / W13_COLS;
  for (int tile0 = 0; tile0 < tiles; tile0 += kMaxGridY) {
    const int chunk = tiles - tile0 < kMaxGridY ? tiles - tile0 : kMaxGridY;
    fp8_moe_w13_swiglu_ptx_kernel<WARPS_M, W13_STD_WARPS_N>
        <<<dim3(n_blocks, chunk), Fp8W13Stage<WARPS_M, W13_STD_WARPS_N>::THREADS, 0, stream>>>(
            x, gate, up, a.sorted_routes, a.tile_expert, a.tile_m_start, a.tile_m_count,
            a.num_tiles, act, tile0, a.topk, a.hidden, a.inter);
  }
  return cudaGetLastError();
}

template <int WARPS_M>
static cudaError_t launch_fp8_w2_m(const Fp8MoePrefillArgs &a, const Fp8Experts &down,
                                   __half *sorted_out, int tiles, int n_slices,
                                   int pass_stride_cols, int pass_col_base, int pass_col_count,
                                   cudaStream_t stream) {
  using S = Fp8W2Stage<WARPS_M, W2_WARPS_N>;
  const __half *act = static_cast<const __half *>(a.act);
  if (a.inter <= W2_PRELOAD_MAX_INTER) {
    const int act_ld_vecs = (a.inter / HALVES_PER_VEC) | 1;
    const int act_bytes = S::ROWS * act_ld_vecs * static_cast<int>(sizeof(uint4));
    const int smem_bytes = act_bytes >= S::OUT_HALF_BYTES ? act_bytes : S::OUT_HALF_BYTES;
    if (a.inter <= FP8_BLOCK) {
      static std::atomic<uint32_t> carveout_mask_single{0u};
      ensure_max_smem_carveout(fp8_moe_w2_preload_ptx_kernel<WARPS_M, W2_WARPS_N, true>,
                               carveout_mask_single);
      fp8_moe_w2_preload_ptx_kernel<WARPS_M, W2_WARPS_N, true>
          <<<dim3(tiles, n_slices), S::THREADS, static_cast<size_t>(smem_bytes), stream>>>(
              act, down, a.topk_weights, a.sorted_routes, a.tile_expert, a.tile_m_start,
              a.tile_m_count, a.num_tiles, sorted_out, pass_stride_cols, a.hidden, a.inter,
              pass_col_base, pass_col_count);
    } else {
      static std::atomic<uint32_t> carveout_mask_multi{0u};
      ensure_max_smem_carveout(fp8_moe_w2_preload_ptx_kernel<WARPS_M, W2_WARPS_N, false>,
                               carveout_mask_multi);
      fp8_moe_w2_preload_ptx_kernel<WARPS_M, W2_WARPS_N, false>
          <<<dim3(tiles, n_slices), S::THREADS, static_cast<size_t>(smem_bytes), stream>>>(
              act, down, a.topk_weights, a.sorted_routes, a.tile_expert, a.tile_m_start,
              a.tile_m_count, a.num_tiles, sorted_out, pass_stride_cols, a.hidden, a.inter,
              pass_col_base, pass_col_count);
    }
  } else {
    static std::atomic<uint32_t> carveout_slice{0u};
    ensure_max_smem_carveout(fp8_moe_w2_slice_ptx_kernel<WARPS_M, W2_WARPS_N>, carveout_slice);
    fp8_moe_w2_slice_ptx_kernel<WARPS_M, W2_WARPS_N><<<dim3(tiles, n_slices), S::THREADS, 0, stream>>>(
        act, down, a.topk_weights, a.sorted_routes, a.tile_expert, a.tile_m_start, a.tile_m_count,
        a.num_tiles, sorted_out, pass_stride_cols, a.hidden, a.inter, pass_col_base,
        pass_col_count);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_fp8_lane_major(const uint8_t *weight, uint8_t *weight_out,
                                                 int64_t rows, int32_t k, cudaStream_t stream) {
  if (rows < 0 || k <= 0 || rows % TILE_ROWS != 0 || k % FP8_GROUP != 0 ||
      ((reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(weight_out)) &
       VEC_ALIGN_MASK) != 0u) {
    return cudaErrorInvalidValue;
  }
  if (rows == 0) {
    return cudaSuccess;
  }
  const int groups = k / FP8_GROUP;
  const size_t total_vecs = static_cast<size_t>(rows) * static_cast<size_t>(groups);
  const unsigned int blocks =
      static_cast<unsigned int>((total_vecs + PACK_THREADS - 1) / PACK_THREADS);
  fp8_lane_major_kernel<<<blocks, PACK_THREADS, 0, stream>>>(
      reinterpret_cast<const uint4 *>(weight), reinterpret_cast<uint4 *>(weight_out), total_vecs,
      groups);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_fp8_from_lane_major(const uint8_t *weight, uint8_t *weight_out,
                                                      int64_t rows, int32_t k,
                                                      cudaStream_t stream) {
  if (rows < 0 || k <= 0 || rows % TILE_ROWS != 0 || k % FP8_GROUP != 0 ||
      ((reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(weight_out)) &
       VEC_ALIGN_MASK) != 0u) {
    return cudaErrorInvalidValue;
  }
  if (rows == 0) {
    return cudaSuccess;
  }
  const int groups = k / FP8_GROUP;
  const size_t total_vecs = static_cast<size_t>(rows) * static_cast<size_t>(groups);
  const unsigned int blocks =
      static_cast<unsigned int>((total_vecs + PACK_THREADS - 1) / PACK_THREADS);
  fp8_from_lane_major_kernel<<<blocks, PACK_THREADS, 0, stream>>>(
      reinterpret_cast<const uint4 *>(weight), reinterpret_cast<uint4 *>(weight_out), total_vecs,
      groups);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_fp8_moe_gemv(const void *x, int32_t x_per_route,
                                               const uint8_t *weight, const float *scales,
                                               const uint32_t *ids, void *out, int32_t routes,
                                               int32_t topk, int32_t n, int32_t k,
                                               cudaStream_t stream) {
  if (routes < 0 || topk <= 0 || n <= 0 || k <= 0 || n % TILE_ROWS != 0 || k % FP8_GROUP != 0) {
    return cudaErrorInvalidValue;
  }
  if (routes == 0) {
    return cudaSuccess;
  }
  const Fp8Experts w = {weight, scales};
  const int split = m1_split(k / FP8_GROUP);
  for (int route0 = 0; route0 < routes; route0 += kMaxGridY) {
    const int chunk = routes - route0 < kMaxGridY ? routes - route0 : kMaxGridY;
    const dim3 grid(n / TILE_ROWS, chunk);
    switch (split) {
#define V100_FP8_M1_CASE(S)                                                                        \
  case S:                                                                                          \
    fp8_moe_m1_kernel<S><<<grid, S * WARP, 0, stream>>>(                                           \
        static_cast<const __half *>(x), x_per_route, w, ids, static_cast<__half *>(out), route0,   \
        topk, n, k);                                                                               \
    break;
      V100_FP8_M1_SPLITS(V100_FP8_M1_CASE)
#undef V100_FP8_M1_CASE
      default:
        return cudaErrorInvalidValue;
    }
  }
  return cudaGetLastError();
}

extern "C" bool mistralrs_v100_fp8_moe_decode_supported(int32_t topk, int32_t hidden,
                                                        int32_t inter) {
  return hidden > 0 && inter > 0 && hidden % TILE_ROWS == 0 && inter % TILE_ROWS == 0 &&
         topk >= 1 && topk <= MAX_DOWN_TOPK;
}

extern "C" int32_t mistralrs_v100_fp8_moe_decode(const Fp8MoeDecodeArgs *args,
                                                 cudaStream_t stream) {
  const Fp8MoeDecodeArgs &a = *args;
  if (!mistralrs_v100_fp8_moe_decode_supported(a.topk, a.hidden, a.inter) || a.tokens <= 0 ||
      a.experts <= 0 ||
      (a.shared_out != nullptr && a.shared_gate == nullptr && a.shared_gate_weight == nullptr)) {
    return cudaErrorInvalidValue;
  }
  const Fp8Experts gate = {a.weight[0], a.scales[0]};
  const Fp8Experts up = {a.weight[1], a.scales[1]};
  const Fp8Experts down = {a.weight[2], a.scales[2]};
  if (a.tokens == 1 && a.acc_buf != nullptr && a.hidden % FINALIZE_VEC == 0) {
    if ((a.shared_out != nullptr && a.shared_gate == nullptr) ||
        (!a.skip_finalize && a.out == nullptr)) {
      return cudaErrorInvalidValue;
    }
    const dim3 grid(a.inter / TILE_ROWS, a.topk);
    fp8_moe_m1_fused_sram_kernel<<<grid, M1_FUSED_WARPS * WARP, 0, stream>>>(
        static_cast<const __half *>(a.x), gate, up, down, a.ids, a.topk_weights,
        static_cast<const __half *>(a.shared_gate_weight), static_cast<float *>(a.shared_gate),
        a.acc_buf, a.hidden, a.inter, a.expert_base, a.experts);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || a.skip_finalize) {
      return err;
    }
    const dim3 fin_grid((a.hidden + FINALIZE_COLS - 1) / FINALIZE_COLS, 1);
    fp8_moe_decode_finalize_kernel<<<fin_grid, FINALIZE_THREADS, 0, stream>>>(
        a.acc_buf, static_cast<const __half *>(a.shared_out),
        static_cast<const float *>(a.shared_gate), static_cast<__half *>(a.out), 1, a.hidden);
    return cudaGetLastError();
  }
  if (use_grouped_decode(a)) {
    const int routes = a.tokens * a.topk;
    const bool use_atomic = use_atomic_grouped_down(a);
    if ((a.skip_finalize && !use_atomic) ||
        (use_atomic && a.shared_out != nullptr && a.shared_gate == nullptr) ||
        (!a.skip_finalize && a.out == nullptr) || a.act == nullptr) {
      return cudaErrorInvalidValue;
    }
    MoeDecodeTile *tiles = static_cast<MoeDecodeTile *>(a.tiles);
    cudaError_t err = cudaSuccess;
    if (!a.prebinned) {
      fp8_bin_routes_kernel<<<1, BIN_THREADS, 0, stream>>>(a.ids, routes, a.experts, a.expert_base,
                                                           tiles, a.num_tiles);
      err = cudaGetLastError();
      if (err != cudaSuccess) {
        return err;
      }
    }
    err = launch_grouped_fp8_gate_up(a, stream);
    if (err != cudaSuccess) {
      return err;
    }
    err = launch_grouped_fp8_down(a, down, tiles, routes, use_atomic, stream);
    if (err != cudaSuccess) {
      return err;
    }
    if (use_atomic) {
      if (a.shared_out != nullptr && a.shared_gate_weight != nullptr) {
        fp8_shared_gate_kernel<<<a.tokens, ROUTE_SUM_THREADS, 0, stream>>>(
            static_cast<const __half2 *>(a.x), static_cast<const __half2 *>(a.shared_gate_weight),
            static_cast<float *>(a.shared_gate), a.hidden / 2);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
          return err;
        }
      }
      if (a.skip_finalize) {
        return cudaSuccess;
      }
      const dim3 fin_grid((a.hidden + FINALIZE_COLS - 1) / FINALIZE_COLS, a.tokens);
      fp8_moe_decode_finalize_kernel<<<fin_grid, FINALIZE_THREADS, 0, stream>>>(
          a.acc_buf, static_cast<const __half *>(a.shared_out),
          static_cast<const float *>(a.shared_gate), static_cast<__half *>(a.out), a.tokens,
          a.hidden);
      return cudaGetLastError();
    }
    fp8_weighted_route_sum_kernel<<<a.tokens, ROUTE_SUM_THREADS, 0, stream>>>(
        static_cast<const __half2 *>(a.ys), a.topk_weights,
        SharedExpert{static_cast<const __half *>(a.shared_out),
                     static_cast<const __half *>(a.shared_gate_weight),
                     static_cast<const __half *>(a.x),
                     static_cast<const float *>(a.shared_gate)},
        static_cast<__half2 *>(a.out), a.topk, a.hidden / 2, a.ids, a.expert_base, a.experts);
    return cudaGetLastError();
  }
  if (a.skip_finalize || a.act == nullptr || a.out == nullptr ||
      (a.shared_out != nullptr && a.shared_gate == nullptr)) {
    return cudaErrorInvalidValue;
  }
  const cudaError_t err = launch_fp8_gate_up(a, stream);
  if (err != cudaSuccess) {
    return err;
  }
  const dim3 down_grid(a.hidden / TILE_ROWS, a.tokens);
  switch (a.topk) {
#define V100_FP8_DOWN_CASE(T)                                                                      \
  case T:                                                                                          \
    fp8_moe_down_reduce_kernel<T><<<down_grid, T * WARP, 0, stream>>>(                             \
        static_cast<const __half *>(a.act), down, a.ids, a.topk_weights,                           \
        static_cast<const __half *>(a.shared_out), static_cast<const float *>(a.shared_gate),      \
        static_cast<__half *>(a.out), a.hidden, a.inter, a.expert_base, a.experts);                \
    break;
    V100_FP8_DOWN_TOPKS(V100_FP8_DOWN_CASE)
#undef V100_FP8_DOWN_CASE
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

extern "C" int64_t mistralrs_v100_fp8_moe_prefill_slice_floats(int32_t tokens, int32_t topk,
                                                               int32_t hidden) {
  if (tokens <= 0 || topk <= 0 || hidden <= 0 || hidden % TILE_ROWS != 0) {
    return 0;
  }
  const int64_t total_slices = (static_cast<int64_t>(hidden) + W2_SLICE_COLS - 1) / W2_SLICE_COLS;
  const int64_t max_slices =
      (tokens <= W2_WIDE_PASS_MAX_TOKENS) ? W2_PASS_MAX_SLICES : W2_NARROW_PASS_MAX_SLICES;
  const int64_t pass_slices = total_slices < max_slices ? total_slices : max_slices;
  const int64_t eff_topk = topk > W2_DEFAULT_TOPK ? topk : W2_DEFAULT_TOPK;
  const int64_t reserve_topk = topk > W2_MAX_TOPK_RESERVE ? topk : W2_MAX_TOPK_RESERVE;
  const int64_t est_routes = static_cast<int64_t>(tokens) * eff_topk;
  const int64_t route_pos_floats =
      ((static_cast<int64_t>(tokens) * reserve_topk) + 7) & ~static_cast<int64_t>(7);
  const int64_t sorted_floats = (est_routes * pass_slices * W2_SLICE_COLS + 1) / 2;
  return route_pos_floats + sorted_floats;
}

extern "C" int32_t mistralrs_v100_fp8_moe_prefill_max_tiles(int32_t routes,
                                                            int32_t local_experts) {
  return max_tiles(routes, local_experts, PTX_PREFILL_BLOCK_M);
}

extern "C" int32_t mistralrs_v100_fp8_moe_prefill_w13(const Fp8MoePrefillArgs *args,
                                                      cudaStream_t stream) {
  const Fp8MoePrefillArgs &a = *args;
  if (a.tokens <= 0 || a.topk <= 0 || a.local_experts <= 0 || a.local_experts > PTX_MAX_EXPERTS ||
      a.hidden <= 0 || a.inter <= 0 || a.hidden % PTX_K_STEP != 0 || a.inter % PTX_K_STEP != 0) {
    return cudaErrorInvalidValue;
  }
  const int routes = a.tokens * a.topk;
  const bool use_m64 = ptx_prefill_use_m64(routes, a.local_experts);
  const int block_m = use_m64 ? PTX_PREFILL_BLOCK_M_LARGE : PTX_PREFILL_BLOCK_M;
  cudaError_t err =
      cudaMemsetAsync(a.expert_counts, 0, static_cast<size_t>(a.local_experts) * sizeof(int32_t),
                      stream);
  if (err != cudaSuccess) {
    return err;
  }
  int32_t *route_pos = (a.slice_buf != nullptr && a.slice_buf_floats >= routes)
                           ? reinterpret_cast<int32_t *>(a.slice_buf)
                           : nullptr;
  const int route_blocks = (routes + PTX_DISPATCH_THREADS - 1) / PTX_DISPATCH_THREADS;
  fp8_prefill_count_kernel<<<route_blocks, PTX_DISPATCH_THREADS, 0, stream>>>(
      a.ids, routes, a.expert_base, a.local_experts, a.expert_counts);
  fp8_prefill_plan_tiles_kernel<<<1, PTX_DISPATCH_THREADS, 0, stream>>>(
      a.expert_counts, a.expert_bounds, a.tile_expert, a.tile_m_start, a.tile_m_count, a.num_tiles,
      a.local_experts, block_m);
  fp8_prefill_scatter_kernel<<<route_blocks, PTX_DISPATCH_THREADS, 0, stream>>>(
      a.ids, routes, a.expert_base, a.local_experts, a.expert_counts, a.sorted_routes, route_pos);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    return err;
  }

  const Fp8Experts gate = {a.weight[0], a.scales[0]};
  const Fp8Experts up = {a.weight[1], a.scales[1]};
  const int tiles = max_tiles(routes, a.local_experts, block_m);
  err = use_m64 ? launch_fp8_w13_m<W13_WARPS_M_M64>(a, gate, up, tiles, stream)
                : launch_fp8_w13_m<W13_WARPS_M_M32>(a, gate, up, tiles, stream);
  if (err != cudaSuccess) {
    return err;
  }

  if (a.shared_out != nullptr && a.shared_gate_weight != nullptr) {
    fp8_shared_gate_kernel<<<a.tokens, ROUTE_SUM_THREADS, 0, stream>>>(
        static_cast<const __half2 *>(a.x), static_cast<const __half2 *>(a.shared_gate_weight),
        a.shared_gate, a.hidden / 2);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      return err;
    }
  }
  return cudaSuccess;
}

extern "C" int32_t mistralrs_v100_fp8_moe_prefill_w2_band(const Fp8MoePrefillArgs *args,
                                                          int32_t col_base, int32_t col_count,
                                                          void *band_out, cudaStream_t stream) {
  const Fp8MoePrefillArgs &a = *args;
  if (band_out == nullptr || col_base < 0 || col_count <= 0 || col_base + col_count > a.hidden ||
      col_base % TILE_ROWS != 0 || col_count % PTX_FLOATS_PER_VEC != 0 || a.tokens <= 0 ||
      a.topk <= 0 || a.slice_buf == nullptr) {
    return cudaErrorInvalidValue;
  }
  const int routes = a.tokens * a.topk;
  const int64_t route_pos_ints = (static_cast<int64_t>(routes) + 7) & ~static_cast<int64_t>(7);
  const int64_t avail_floats = a.slice_buf_floats - route_pos_ints;
  const int64_t max_slices_in_buf =
      avail_floats > 0 ? (avail_floats * 2) / (static_cast<int64_t>(routes) * W2_SLICE_COLS) : 0;
  if (max_slices_in_buf <= 0) {
    return cudaErrorInvalidValue;
  }

  int32_t *route_pos = reinterpret_cast<int32_t *>(a.slice_buf);
  __half *sorted_out = reinterpret_cast<__half *>(route_pos + route_pos_ints);
  const bool use_m64 = ptx_prefill_use_m64(routes, a.local_experts);
  const int block_m = use_m64 ? PTX_PREFILL_BLOCK_M_LARGE : PTX_PREFILL_BLOCK_M;
  const int tiles = max_tiles(routes, a.local_experts, block_m);
  const int total_slices = (col_count + W2_SLICE_COLS - 1) / W2_SLICE_COLS;
  const int step_slices =
      static_cast<int>(max_slices_in_buf < total_slices ? max_slices_in_buf : total_slices);
  const int step_cols = step_slices * W2_SLICE_COLS;
  const Fp8Experts down = {a.weight[2], a.scales[2]};

  for (int band_off = 0; band_off < col_count; band_off += step_cols) {
    const int cur_cols = (col_count - band_off) < step_cols ? (col_count - band_off) : step_cols;
    const int cur_slices = (cur_cols + W2_SLICE_COLS - 1) / W2_SLICE_COLS;
    const int pass_stride_cols = cur_slices * W2_SLICE_COLS;
    cudaError_t err =
        use_m64
            ? launch_fp8_w2_m<W2_WARPS_M_M64>(a, down, sorted_out, tiles, cur_slices,
                                              pass_stride_cols, col_base + band_off, cur_cols,
                                              stream)
            : launch_fp8_w2_m<W2_WARPS_M_M32>(a, down, sorted_out, tiles, cur_slices,
                                              pass_stride_cols, col_base + band_off, cur_cols,
                                              stream);
    if (err != cudaSuccess) {
      return err;
    }

    const int chunks_per_row = (cur_cols + PTX_UNPERM_WARP_COLS - 1) / PTX_UNPERM_WARP_COLS;
    const int total_warps = a.tokens * chunks_per_row;
    const int unperm_blocks = (total_warps + PTX_UNPERM_WARPS - 1) / PTX_UNPERM_WARPS;
    fp8_moe_unpermute_sum_kernel<<<unperm_blocks, PTX_UNPERM_THREADS, 0, stream>>>(
        sorted_out, route_pos, static_cast<const __half *>(a.shared_out), a.shared_gate,
        static_cast<__half *>(band_out), a.tokens, a.topk, a.hidden, col_base, col_count, band_off,
        cur_cols, pass_stride_cols, chunks_per_row);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      return err;
    }
  }
  return cudaSuccess;
}

extern "C" int32_t mistralrs_v100_fp8_moe_prefill_fused(const Fp8MoePrefillArgs *args,
                                                        cudaStream_t stream) {
  const int32_t st = mistralrs_v100_fp8_moe_prefill_w13(args, stream);
  if (st != 0) {
    return st;
  }
  return mistralrs_v100_fp8_moe_prefill_w2_band(args, 0, args->hidden, args->out, stream);
}
