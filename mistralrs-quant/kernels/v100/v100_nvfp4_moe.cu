// Portions adapted from 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM), Apache License 2.0, and through it from
// v100-skinny (https://github.com/dnv2003/v100-skinny), MIT License; modified. See THIRD_PARTY_NOTICES.md.
// W4A16 NVFP4 MoE for SM70. Packed e2m1 weights times their e4m3 block scale are exact in f16; the
// per-row f32 global scale is applied when results are stored.
// Expert stacks are repacked once at load into a lane-major layout (after 1Cat-vLLM's QPN m1 kernels): per 32-row
// tile and 16-value group, lane l of a warp holds the 8 packed bytes and the scale of row lane_col(l), with the
// nibbles ordered for the B fragment of mma.m8n8k4. Memory matches the checkpoint.
//   m1: few routes (decode); one 32-row output tile of one route per block, k split over warps, on mma.m8n8k4.
//   gemm: grouped by expert; each weight tile is decoded into shared memory and multiplied with WMMA.

#include <atomic>
#include <cmath>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

namespace {

using namespace nvcuda::wmma;

constexpr int NVFP4_GROUP = 16;
constexpr int VALUES_PER_BYTE = 2;
constexpr int HALVES_PER_VEC = 8;
constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int TILE_ROWS = WARP;
// One lane's packed bytes of a 16-value group.
constexpr int GROUP_BYTES = NVFP4_GROUP / VALUES_PER_BYTE;
constexpr int PACK_THREADS = 256;
// e4m3 bits shifted into f16 read as the scale times 2^-8; times 2^15 the f16 scale is s * 2^7, finite for every
// e4m3 value, so decoded weights carry w * s * 2^-7 exactly.
constexpr unsigned short F16_2POW15 = 0x7800;
constexpr float DECODED_SCALE = 128.0f;
// Lanes that hold row 0 of their quad pair's 8x8 result.
constexpr int ROW0_LANE_MASK = 17;
// The m1 kernels split k so each warp walks about this many groups.
constexpr int M1_GROUPS_PER_WARP = 5;
constexpr int M1_MAX_SPLIT = 32;
// Resident threads per SM the gate/up kernel's register budget (64) is sized for.
constexpr int GATE_UP_SM_THREADS = 1024;
// k slices per warp of the two-CTAs-per-SM gate/up kernel.
constexpr int GATE_UP_PAIR_SLICES = 2;
// A tail of at most 1 / GATE_UP_SHORT_TAIL of the pair slots after one full wave runs faster as one CTA per SM.
constexpr int GATE_UP_SHORT_TAIL = 4;
constexpr int DECODE_TILE_M = 8;
constexpr int DECODE_TILE_HALF_M = 4;
constexpr int MAX_DECODE_EXPERTS = 1024;
constexpr int MAX_DECODE_ROUTES = 800;
constexpr int BIN_WARPS = 8;
constexpr int BIN_THREADS = BIN_WARPS * WARP;
constexpr int BIN_EXP_PER_THREAD = MAX_DECODE_EXPERTS / BIN_THREADS;
// +1 column pads 32-float rows so all 32 lanes access distinct shared-memory banks on write and read.
constexpr int PART_STRIDE = TILE_ROWS + 1;
constexpr int DOWN_GROUPED_PAIRS_NARROW = 2;
constexpr int DOWN_GROUPED_PAIRS_WIDE = 4;
constexpr int DOWN_GROUPED_WIDE_COL_TILES = 16;
constexpr int DOWN_ATOMIC_MAX_INTER = 256;
constexpr int DOWN_ATOMIC_MAX_TOKENS = 16;
constexpr int DOWN_ATOMIC_WARPS = 4;
constexpr int M1_FUSED_WARPS = 16;
constexpr int DOWN_ATOMIC_GROUPS_64 = 4;
constexpr int DOWN_ATOMIC_GROUPS_128 = 8;
constexpr int DOWN_ATOMIC_GROUPS_160 = 10;
constexpr int DOWN_ATOMIC_GROUPS_256 = 16;
constexpr int DOWN_UNROLL_TP8 = 3;
constexpr int DOWN_UNROLL_TP4_128 = 4;
constexpr int DOWN_UNROLL_TP4_160 = 5;
constexpr int GROUPED_HEAVY_ROUTES = 512;
constexpr int GROUPED_SMALL_GRID_MAX_BLOCKS = 320;
constexpr int GROUPED_MAX_SPLIT_SMALL = 16;
constexpr int GROUPED_MAX_SPLIT_LIGHT = 8;
constexpr int GROUPED_MAX_SPLIT_HEAVY = 4;
constexpr int FINALIZE_THREADS = WARP;
constexpr int FINALIZE_VEC = 4;
constexpr int FINALIZE_COLS = FINALIZE_THREADS * FINALIZE_VEC;
constexpr int HALVES2_PER_VEC = HALVES_PER_VEC / 2;
constexpr uintptr_t VEC_ALIGN_MASK = 15u;
constexpr int V100_DEFAULT_SMS = 80;
constexpr int SMEM_IDX17_STRIDE = 17;
constexpr int PTX_ROW_BLOCK = 8;
constexpr int PTX_WARP_ROW_BLOCKS = 4;
constexpr int PTX_WARP_M_ROWS = PTX_ROW_BLOCK * PTX_WARP_ROW_BLOCKS;
constexpr int PTX_K_STEP = 32;
constexpr int PTX_ROW_VECS = PTX_K_STEP / HALVES_PER_VEC;
constexpr int PTX_PREFILL_BLOCK_M = PTX_WARP_M_ROWS;
constexpr int PTX_PREFILL_BLOCK_M_LARGE = 2 * PTX_WARP_M_ROWS;
constexpr int PTX_LARGE_M_AVG_ROUTES = 640;
constexpr int PTX_W13_WIDE_WARPS_N = 5;
constexpr int PTX_W13_STD_WARPS_N = 4;
constexpr int PTX_W2_WARP_ROW_BLOCKS = 4;
constexpr int PTX_W2_WARP_M_ROWS = PTX_ROW_BLOCK * PTX_W2_WARP_ROW_BLOCKS;
constexpr int PTX_W2_WARPS_M_M32 = 1;
constexpr int PTX_W2_WARPS_M_M64 = 2;
constexpr int PTX_W2_WARPS_N = 8;
constexpr int PTX_W2_SLICE_COLS = PTX_W2_WARPS_N * TILE_ROWS;
constexpr int PTX_W2_PASS_MAX_SLICES = 10;
constexpr int PTX_W2_NARROW_PASS_MAX_SLICES = 5;
constexpr int PTX_W2_WIDE_PASS_MAX_TOKENS = 20480;
constexpr int PTX_W2_DEFAULT_TOPK = 10;
constexpr int PTX_W2_MAX_TOPK_RESERVE = 16;
constexpr int PTX_W2_PRELOAD_MAX_INTER = 192;
constexpr int PTX_W2_SMEM_CARVEOUT_MAX = 100;
constexpr int PTX_W13_MIN_CTA_STD = 4;
constexpr int PTX_W13_MIN_CTA_WIDE = 3;
constexpr int PTX_W13_MIN_CTA_M64 = 2;
constexpr int PTX_W13_MIN_CTA_M64_WIDE = 1;
constexpr int PTX_W2_PRELOAD_MIN_CTA_M32 = 2;
constexpr int PTX_W2_PRELOAD_MIN_CTA_M64 = 1;
constexpr int PTX_W2_STREAM_MIN_CTA_M32 = 2;
constexpr int PTX_W2_STREAM_MIN_CTA_M64 = 1;
constexpr int PTX_DISPATCH_THREADS = 256;
constexpr int PTX_DISPATCH_WARPS = PTX_DISPATCH_THREADS / WARP;
constexpr int PTX_MAX_EXPERTS = 1024;
constexpr int PTX_EXP_PER_THREAD = PTX_MAX_EXPERTS / PTX_DISPATCH_THREADS;
constexpr int PTX_UNPERM_WARPS = 4;
constexpr int PTX_UNPERM_THREADS = PTX_UNPERM_WARPS * WARP;
constexpr int PTX_FLOATS_PER_VEC = 4;
constexpr int PTX_UNPERM_WARP_COLS = WARP * PTX_FLOATS_PER_VEC;
constexpr uint16_t INVALID_EXPERT_U16 = 0xffffu;

static_assert(PTX_EXP_PER_THREAD * PTX_DISPATCH_THREADS == PTX_MAX_EXPERTS, "prefill experts split across threads");

static_assert(BIN_EXP_PER_THREAD * BIN_THREADS == MAX_DECODE_EXPERTS, "experts split across bin threads");

constexpr int GEMM_BLOCK_K_WIDE = 64;
constexpr int GEMM_BLOCK_K_NARROW = 32;
constexpr int WMMA_DIM = 16;
constexpr int GEMM_WARPS = 4;
constexpr int GEMM_THREADS = GEMM_WARPS * WARP;
constexpr int BLOCK_N = 64;
// CUDA caps gridDim.y / gridDim.z at 65535; the MoE grids put the m tiles on y, so the launcher splits that axis.
constexpr int kMaxGridY = 65535;
constexpr int GEMM_BLOCK_M_SMALL = 32;
constexpr int GEMM_BLOCK_M_LARGE = 64;
// Average routed rows per expert above which the 64-row tile avoids decoding weights twice.
constexpr int GEMM_LARGE_M_ROWS = 24;
// Padding keeps WMMA leading dimensions legal (multiples of 8 halves / 4 floats) and staggers banks.
constexpr int SMEM_PAD = 8;
constexpr int C_STRIDE = BLOCK_N + 4;

static_assert(BLOCK_N * 2 == GEMM_THREADS, "one thread per weight row and K half");

// Column of the 32-row tile that `lane` feeds in mma.m8n8k4: quad pair q owns columns 8q..8q+7.
__host__ __device__ __forceinline__ int lane_col(int lane) {
  return ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
}

__device__ __forceinline__ int col_lane(int col) {
  return (col & 3) | ((col >> 3) << 2) | ((col & 4) << 2);
}

// Nibble p of a lane-major word holds value nibble_k(p) of its 8: decode8 pairs nibbles p and p + 4.
__device__ __forceinline__ int nibble_k(int p) { return ((p & 3) << 1) | (p >> 2); }

// Offset of `lane`'s group 0 in the tile of rows [row0, row0 + 32): uint2 units for weights, bytes for scales.
// Group g sits g * WARP further.
__device__ __forceinline__ size_t tile_offset(size_t row0, int groups, int lane) {
  return row0 * groups + lane;
}

// Row-major [rows, k / 2] to lane-major; one output byte per thread.
__global__ void lane_major_weights_kernel(const uint8_t *__restrict__ src,
                                          uint8_t *__restrict__ dst, size_t bytes,
                                          int k) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= bytes) {
    return;
  }
  const int groups = k / NVFP4_GROUP;
  const int byte = i % GROUP_BYTES;
  const size_t o = i / GROUP_BYTES;
  const size_t g = o / WARP;
  const size_t row = (g / groups) * TILE_ROWS + lane_col(o % WARP);
  const uint8_t *src_row = src + row * (k / VALUES_PER_BYTE);
  unsigned int out = 0;
  // Byte b holds nibbles 2(b % 4) and 2(b % 4) + 1 of word b / 4.
  for (int h = 0; h < 2; ++h) {
    const int kk = (int)(g % groups) * NVFP4_GROUP + (byte / 4) * 8 +
                   nibble_k((byte % 4) * 2 + h);
    out |= ((src_row[kk / 2] >> ((kk % 2) * 4)) & 0xfu) << (h * 4);
  }
  dst[i] = (uint8_t)out;
}

__global__ void lane_major_scales_kernel(const uint8_t *__restrict__ src,
                                         uint8_t *__restrict__ dst, size_t count,
                                         int k) {
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const int groups = k / NVFP4_GROUP;
  const size_t g = i / WARP;
  const size_t row = (g / groups) * TILE_ROWS + lane_col(i % WARP);
  dst[i] = src[row * groups + g % groups];
}

__device__ __forceinline__ __half2 group_scale(unsigned int code) {
  const unsigned short bits =
      (unsigned short)(((code & 0x80u) << 8) | ((code & 0x7fu) << 7));
  const __half s = __hmul(__ushort_as_half(bits), __ushort_as_half(F16_2POW15));
  return __halves2half2(s, s);
}

// 8 lane-major e2m1 values as 4 f16 pairs in k order, times `scale`. e2m1 bits at f16 bits 11..9 read as the
// value times 2^-14.
__device__ __forceinline__ void decode8(unsigned int w, __half2 scale, __half2 *out) {
  constexpr unsigned int SIGN = 0x80008000u;
  constexpr unsigned int EXP_MANT = 0x0e000e00u;
  const unsigned int v[4] = {
      ((w << 12) & SIGN) | ((w << 9) & EXP_MANT),
      ((w << 8) & SIGN) | ((w << 5) & EXP_MANT),
      ((w << 4) & SIGN) | ((w << 1) & EXP_MANT),
      (w & SIGN) | ((w >> 3) & EXP_MANT),
  };
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[i] = __hmul2(*reinterpret_cast<const __half2 *>(&v[i]), scale);
  }
}

#define V100_MMA_M8N8K4(C, A0, A1, B0, B1)                                    \
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "             \
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "              \
               "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                 \
               : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
                 "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                           \
               : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ void mma_decoded_b(float c[8], const uint4 &a01, const uint4 &a23, const __half2 d[8]) {
  const unsigned int *b = reinterpret_cast<const unsigned int *>(d);
  V100_MMA_M8N8K4(c, a01.x, a01.y, b[0], b[1]);
  V100_MMA_M8N8K4(c, a01.z, a01.w, b[2], b[3]);
  V100_MMA_M8N8K4(c, a23.x, a23.y, b[4], b[5]);
  V100_MMA_M8N8K4(c, a23.z, a23.w, b[6], b[7]);
}

__host__ __device__ __forceinline__ constexpr int smem_stage_vec4s(int rows) {
  return (rows >> 2) * SMEM_IDX17_STRIDE;
}

__device__ __forceinline__ int smem_idx17(int row, int slot4) {
  return (row >> 2) * SMEM_IDX17_STRIDE + (row & 3) * 4 + (slot4 ^ (row & 2) ^ ((row >> 3) & 1));
}

__device__ __forceinline__ int mma884_a_row(int lane) { return (lane & 3) + ((lane & 16) ? 4 : 0); }

__device__ __forceinline__ int mma884_c_row(int lane, int i) {
  return (lane & 1) + 2 * ((i >> 1) & 1) + 4 * ((lane >> 4) & 1);
}

__device__ __forceinline__ int mma884_c_col(int lane, int i) {
  return ((lane >> 2) & 3) * 8 + 2 * ((lane >> 1) & 1) + (i & 1) + 4 * (i >> 2);
}

__device__ __forceinline__ int mma884_scale_slot(int i) { return (i & 1) | ((i >> 2) << 1); }

__device__ __forceinline__ void st_global_cs_zero_v4_f32(float *addr) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(addr), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f)
               : "memory");
}

__device__ __forceinline__ void load_lane_global_scales(float rs[4], const float *global_scales, size_t row0,
                                                        int lane) {
  const int qp = (lane >> 2) & 3;
  const float *p = global_scales + row0 + qp * 8 + 2 * ((lane >> 1) & 1);
  rs[0] = __ldg(p) * DECODED_SCALE;
  rs[1] = __ldg(p + 1) * DECODED_SCALE;
  rs[2] = __ldg(p + 4) * DECODED_SCALE;
  rs[3] = __ldg(p + 5) * DECODED_SCALE;
}

// One group: this lane's tile row times the A row. Rows of A and of the result are independent and only row 0 is read,
// so every lane carries the activation row.
__device__ __forceinline__ void mma_group(float c[8], const uint2 &w, unsigned int code,
                                          const uint4 &a01, const uint4 &a23) {
  __half2 d[8];
  const __half2 scale = group_scale(code);
  decode8(w.x, scale, d);
  decode8(w.y, scale, d + 4);
  mma_decoded_b(c, a01, a23, d);
}

__device__ __forceinline__ unsigned int ldcs_u8(const uint8_t *p) {
  return __ldcs(reinterpret_cast<const unsigned char *>(p));
}

__device__ __forceinline__ void load_a(const __half *x, int g, uint4 &a01, uint4 &a23) {
  const uint4 *xp = reinterpret_cast<const uint4 *>(x + g * NVFP4_GROUP);
  a01 = __ldg(xp);
  a23 = __ldg(xp + 1);
}

// First of the four columns a row-0 lane holds: accumulators 0, 1, 4, 5 are columns base, base + 1, base + 4, base + 5.
__device__ __forceinline__ int row0_base(int lane) {
  return ((lane >> 2) & 3) * 8 | (((lane >> 1) & 1) << 1);
}

// Row 0 of each quad pair's result sits in accumulators 0, 1, 4, 5 of two lanes; dst gets the tile's 32 columns.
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

struct Nvfp4Experts {
  const uint8_t *weight;
  const uint8_t *scales;
  const float *global_scales;
};

// Groups [g0, g1) of the tile at `off` times activation row x, into c.
__device__ __forceinline__ void m1_groups(float c[8], const Nvfp4Experts &w, size_t off,
                                          const __half *x, int g0, int g1) {
  const uint2 *wp = reinterpret_cast<const uint2 *>(w.weight) + off;
  const uint8_t *sp = w.scales + off;
#pragma unroll 2
  for (int g = g0; g < g1; ++g) {
    const uint2 p = __ldcs(wp + g * WARP);
    const unsigned int sc = ldcs_u8(sp + g * WARP);
    uint4 a01, a23;
    load_a(x, g, a01, a23);
    mma_group(c, p, sc, a01, a23);
  }
}

__device__ __forceinline__ float silu_f(float v) {
  return v / (1.0f + __expf(-v));
}

// grid: (n / 32, routes), block: SPLIT warps over k. Route r uses expert ids[r] and input row r (per-route x) or
// r / topk; it writes output row r.
template <int SPLIT>
__global__ void __launch_bounds__(SPLIT *WARP)
    nvfp4_moe_m1_kernel(const __half *__restrict__ x, int x_per_route, Nvfp4Experts w,
                        const uint32_t *__restrict__ ids, __half *__restrict__ out,
                        int topk, int n, int k) {
  __shared__ float part[SPLIT][TILE_ROWS];
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int route = blockIdx.y;
  const size_t row0 = (size_t)ids[route] * n + blockIdx.x * TILE_ROWS;
  const int groups = k / NVFP4_GROUP;
  const int per = (groups + SPLIT - 1) / SPLIT;
  const __half *xr = x + (size_t)(x_per_route ? route : route / topk) * k;
  float c[8] = {};
  m1_groups(c, w, tile_offset(row0, groups, lane), xr, warp * per,
            min(groups, (warp + 1) * per));
  store_row0(part[warp], c, lane);
  __syncthreads();
  if (warp == 0) {
    float v = 0.0f;
#pragma unroll
    for (int i = 0; i < SPLIT; ++i) {
      v += part[i][lane];
    }
    out[(size_t)route * n + blockIdx.x * TILE_ROWS + lane] =
        __float2half_rn(v * DECODED_SCALE * w.global_scales[row0 + lane]);
  }
}

constexpr int DOWN_KSPLIT = 2;
constexpr int MAX_DOWN_TOPK = 16;
// Per-warp partials of the shared gate dot, DOWN_KSPLIT per route slot.
constexpr int GATE_PARTS = DOWN_KSPLIT * MAX_DOWN_TOPK;

__device__ __forceinline__ float dot8_half(const uint4 &a, const uint4 &b) {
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

// Gate logit partials in a fixed f32 order (topk * DOWN_KSPLIT virtual warps) so the factor ignores the block size.
template <int SPLIT>
__device__ __forceinline__ void shared_gate_partials(const __half *x, const __half *gate_weight,
                                                     float *gate_part, int token, int topk, int k) {
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int warps = topk * DOWN_KSPLIT;
  const uint4 *xs = reinterpret_cast<const uint4 *>(x + (size_t)token * k);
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

// The logit is rounded to f16 first, as the unfused gate matmul would.
__device__ __forceinline__ float shared_gate_factor(const float *gate_part, int warps) {
  float logit = 0.0f;
  for (int i = 0; i < warps; ++i) {
    logit += gate_part[i];
  }
  return 1.0f / (1.0f + __expf(-__half2float(__float2half_rn(logit))));
}

__device__ __forceinline__ void gate_up_group(float cg[8], float cu[8], const uint2 *gw, const uint2 *uw,
                                              const uint8_t *gs, const uint8_t *us, const __half *xr, int g) {
  const uint2 pg = __ldcs(gw + g * WARP);
  const uint2 pu = __ldcs(uw + g * WARP);
  const unsigned int sg = ldcs_u8(gs + g * WARP);
  const unsigned int su = ldcs_u8(us + g * WARP);
  uint4 a01, a23;
  load_a(xr, g, a01, a23);
  mma_group(cg, pg, sg, a01, a23);
  mma_group(cu, pu, su, a01, a23);
}

// Groups [g0, g1); UNROLLED runs an M1_GROUPS_PER_WARP slice straight so the two-CTA kernel overlaps its two slices.
template <bool UNROLLED>
__device__ __forceinline__ void gate_up_slice(float cg[8], float cu[8], const uint2 *gw, const uint2 *uw,
                                              const uint8_t *gs, const uint8_t *us, const __half *xr, int g0,
                                              int g1) {
  if (UNROLLED && g1 - g0 == M1_GROUPS_PER_WARP) {
#pragma unroll
    for (int i = 0; i < M1_GROUPS_PER_WARP; ++i) {
      gate_up_group(cg, cu, gw, uw, gs, us, xr, g0 + i);
    }
    return;
  }
#pragma unroll M1_GROUPS_PER_WARP
  for (int g = g0; g < g1; ++g) {
    gate_up_group(cg, cu, gw, uw, gs, us, xr, g);
  }
}

constexpr int gate_up_min_blocks(int threads) {
  return threads >= GATE_UP_SM_THREADS ? 1 : GATE_UP_SM_THREADS / threads;
}

// grid: (n / 32, routes), block: SPLIT / SLICES warps, each walking SLICES of the SPLIT k slices (the same f32 partials).
// Writes silu(gate) * up with the unfused ops' f16 roundings; block (0, t) with a shared expert forms t's gate factor.
template <int SPLIT, int SLICES>
__global__ void __launch_bounds__(SPLIT / SLICES * WARP, gate_up_min_blocks(SPLIT / SLICES * WARP))
    nvfp4_moe_gate_up_kernel(const __half *__restrict__ x, Nvfp4Experts gate, Nvfp4Experts up,
                             const uint32_t *__restrict__ ids, const __half *__restrict__ shared_gate_weight,
                             float *__restrict__ shared_gate, __half *__restrict__ out, int topk, int n, int k,
                             int expert_base, int local_experts) {
  constexpr int WARPS = SPLIT / SLICES;
  __shared__ float part[2][SPLIT][TILE_ROWS];
  __shared__ float gate_part[GATE_PARTS];
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int route = blockIdx.y;
  const int local_e = static_cast<int>(ids[route]) - expert_base;
  const bool active_route = (local_e >= 0 && local_e < local_experts);
  // Before the main loop: ptxas schedules the loop worse around this division when it comes after.
  const bool forms_gate =
      shared_gate != nullptr && shared_gate_weight != nullptr && blockIdx.x == 0 && blockIdx.y < gridDim.y / topk;
  if (!active_route && !forms_gate) {
    return;
  }
  const size_t row0 = active_route ? ((size_t)local_e * n + blockIdx.x * TILE_ROWS) : 0;
  const int groups = k / NVFP4_GROUP;
  const int per = (groups + SPLIT - 1) / SPLIT;
  const size_t off = tile_offset(row0, groups, lane);
  const uint2 *gw = reinterpret_cast<const uint2 *>(gate.weight) + off;
  const uint2 *uw = reinterpret_cast<const uint2 *>(up.weight) + off;
  const uint8_t *gs = gate.scales + off;
  const uint8_t *us = up.scales + off;
  const __half *xr = x + (size_t)(route / topk) * k;
  if (active_route) {
#pragma unroll
    for (int s = 0; s < SLICES; ++s) {
      const int slice = s * WARPS + warp;
      float cg[8] = {};
      float cu[8] = {};
      gate_up_slice<(SLICES > 1)>(cg, cu, gw, uw, gs, us, xr, slice * per, min(groups, (slice + 1) * per));
      store_row0(part[0][slice], cg, lane);
      store_row0(part[1][slice], cu, lane);
    }
  }
  // Read before the barrier so the latency hides behind slower warps; the two-CTA kernel spills holding them there.
  float gate_scale = 0.0f;
  float up_scale = 0.0f;
  if (active_route && SLICES == 1 && warp == 0) {
    gate_scale = gate.global_scales[row0 + lane];
    up_scale = up.global_scales[row0 + lane];
  }
  if (forms_gate) {
    shared_gate_partials<WARPS>(x, shared_gate_weight, gate_part, blockIdx.y, topk, k);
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
      if (SLICES > 1) {
        gate_scale = gate.global_scales[row0 + lane];
        up_scale = up.global_scales[row0 + lane];
      }
      const __half gh = __float2half_rn(g * DECODED_SCALE * gate_scale);
      const __half uh = __float2half_rn(u * DECODED_SCALE * up_scale);
      const __half act = __float2half_rn(silu_f(__half2float(gh)));
      out[(size_t)route * n + blockIdx.x * TILE_ROWS + lane] =
          __float2half_rn(__half2float(uh) * __half2float(act));
    }
    if (forms_gate && lane == 0) {
      shared_gate[blockIdx.y] = shared_gate_factor(gate_part, topk * DOWN_KSPLIT);
    }
  }
}

// Two CTAs per SM hide each other's prologue and epilogue; one per SM wins a partial wave or one wave and a short tail.
inline bool gate_up_pairs(int blocks, int sms) {
  const int slots = GATE_UP_PAIR_SLICES * sms;
  const int tail = blocks % slots;
  const bool short_tail = blocks - tail <= slots && tail != 0 && tail * GATE_UP_SHORT_TAIL <= slots;
  return blocks > sms && !short_tail;
}

// The shared expert's output and its scalar sigmoid gate, added after the routed sum.
struct SharedExpert {
  const __half *out;
  const __half *gate_weight;
  const __half *x;
  const float *precomputed_gate;
};

// Resident threads per SM the down kernel's register budget is sized for.
constexpr int DOWN_SM_THREADS = 1280;
constexpr int DOWN_FIXED_PER_128 = 4;
constexpr int DOWN_FIXED_PER_160 = 5;
constexpr int DOWN_FIXED_PER_256 = 8;

constexpr int down_min_blocks(int warps) {
  const int blocks = DOWN_SM_THREADS / (warps * WARP);
  return blocks < 1 ? 1 : (blocks > 32 ? 32 : blocks);
}

template <int COUNT>
__device__ __forceinline__ void down_half_fixed(float c[8], const uint2 *wp, const uint8_t *sp,
                                                const __half *x, int g0) {
#pragma unroll
  for (int g = g0; g < g0 + COUNT; ++g) {
    const uint2 p = __ldcs(wp + g * WARP);
    const unsigned int sc = ldcs_u8(sp + g * WARP);
    uint4 a01, a23;
    load_a(x, g, a01, a23);
    mma_group(c, p, sc, a01, a23);
  }
}

// Row 0 of the four columns a row-0 lane holds, taken out of the accumulators c, which restart from zero.
__device__ __forceinline__ void take_row0(float row[4], float c[8]) {
  row[0] = c[0];
  row[1] = c[1];
  row[2] = c[4];
  row[3] = c[5];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    c[i] = 0.0f;
  }
}

template <int FIXED_PER>
__device__ __forceinline__ void down_sums_fixed(float v[4], const Nvfp4Experts &w, size_t off, const __half *x) {
  float c[8] = {};
  float lo[4];
  float hi[4];
  const uint2 *wp = reinterpret_cast<const uint2 *>(w.weight) + off;
  const uint8_t *sp = w.scales + off;
  down_half_fixed<FIXED_PER>(c, wp, sp, x, 0);
  take_row0(lo, c);
  down_half_fixed<FIXED_PER>(c, wp, sp, x, FIXED_PER);
  take_row0(hi, c);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = lo[i] + hi[i];
  }
}

__device__ __forceinline__ void down_sums_dynamic(float v[4], const Nvfp4Experts &w, size_t off, const __half *x,
                                                  int per, int groups) {
  float c[8] = {};
  float lo[4];
  float hi[4];
  m1_groups(c, w, off, x, 0, per);
  take_row0(lo, c);
  m1_groups(c, w, off, x, per, groups);
  take_row0(hi, c);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = lo[i] + hi[i];
  }
}

// grid: (n / 32, tokens), block: TOPK warps, warp w owns route slot w and walks both k halves into registers. Route outputs
// are rounded to f16 like the unfused gather, summed weighted in slot order, then the gated shared expert output is added.
template <int TOPK>
__global__ void __launch_bounds__(TOPK *WARP, down_min_blocks(TOPK))
    nvfp4_moe_down_reduce_kernel(const __half *__restrict__ act, Nvfp4Experts down,
                                 const uint32_t *__restrict__ ids,
                                 const float *__restrict__ topk_weights,
                                 const __half *__restrict__ shared_out,
                                 const float *__restrict__ shared_gate, __half *__restrict__ out,
                                 int n, int k, int expert_base, int local_experts) {
  __shared__ float part[TOPK][TILE_ROWS];
  const int lane = threadIdx.x % WARP;
  const int slot = threadIdx.x / WARP;
  const int token = blockIdx.y;
  const int route = token * TOPK + slot;
  const int col = blockIdx.x * TILE_ROWS + lane;
  const int local_e = static_cast<int>(ids[route]) - expert_base;
  const bool row0_lane = (lane & ROW0_LANE_MASK) == 0;
  if (local_e >= 0 && local_e < local_experts) {
    const size_t row0 = (size_t)local_e * n + blockIdx.x * TILE_ROWS;
    const int groups = k / NVFP4_GROUP;
    const int per = groups / DOWN_KSPLIT;
    const size_t off = tile_offset(row0, groups, lane);
    const __half *xr = act + (size_t)route * k;
    float v[4];
    if (groups == DOWN_KSPLIT * DOWN_FIXED_PER_128) {
      down_sums_fixed<DOWN_FIXED_PER_128>(v, down, off, xr);
    } else if (groups == DOWN_KSPLIT * DOWN_FIXED_PER_160) {
      down_sums_fixed<DOWN_FIXED_PER_160>(v, down, off, xr);
    } else if (groups == DOWN_KSPLIT * DOWN_FIXED_PER_256) {
      down_sums_fixed<DOWN_FIXED_PER_256>(v, down, off, xr);
    } else {
      down_sums_dynamic(v, down, off, xr, per, groups);
    }
    if (row0_lane) {
      const int base = row0_base(lane);
      const float2 scale_lo = *reinterpret_cast<const float2 *>(down.global_scales + row0 + base);
      const float2 scale_hi = *reinterpret_cast<const float2 *>(down.global_scales + row0 + base + 4);
      const float weight = topk_weights[route];
      const float scale[4] = {scale_lo.x, scale_lo.y, scale_hi.x, scale_hi.y};
      const int cols[4] = {base, base | 1, base | 4, base | 5};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        part[slot][cols[i]] =
            weight * __half2float(__float2half_rn(v[i] * DECODED_SCALE * scale[i]));
      }
    }
  } else if (row0_lane) {
    const int base = row0_base(lane);
    part[slot][base] = 0.0f;
    part[slot][base | 1] = 0.0f;
    part[slot][base | 4] = 0.0f;
    part[slot][base | 5] = 0.0f;
  }
  // Read after the main loop: held across it these spill, and a spilling kernel slows the next one.
  float shared_value = 0.0f;
  float gate = 0.0f;
  if (slot == 0 && shared_out != nullptr) {
    shared_value = __half2float(shared_out[(size_t)token * n + col]);
    gate = shared_gate[token];
  }
  __syncthreads();
  if (slot != 0) {
    return;
  }
  float total = 0.0f;
  for (int i = 0; i < TOPK; ++i) {
    total += part[i][lane];
  }
  if (shared_out != nullptr) {
    total = fmaf(gate, shared_value, total);
  }
  out[(size_t)token * n + col] = __float2half_rn(total);
}

// Warps over k for an m1 kernel with `groups` k groups: a power of two up to M1_MAX_SPLIT.
inline int m1_split(int groups) {
  int split = 1;
  while (split * 2 <= M1_MAX_SPLIT && split * 2 * M1_GROUPS_PER_WARP <= groups) {
    split *= 2;
  }
  return split;
}

#define V100_M1_SPLITS(X) X(1) X(2) X(4) X(8) X(16) X(32)
#define V100_GROUPED_GU_SPLITS(X) X(1) X(2) X(4) X(8) X(16)
#define V100_DOWN_TOPKS(X)                                                                         \
  X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16)

template <int BLOCK_K, int BLOCK_M>
struct GemmTile {
  static constexpr int WARPS_M = BLOCK_M / WMMA_DIM;
  static constexpr int WARPS_N = GEMM_WARPS / WARPS_M;
  static constexpr int WARP_N_FRAGS = BLOCK_N / (WARPS_N * WMMA_DIM);
  static_assert(WARPS_M * WARPS_N == GEMM_WARPS, "warps tile the block");
  static constexpr int A_STRIDE = BLOCK_K + SMEM_PAD;
  static constexpr int B_STRIDE = BLOCK_K + SMEM_PAD;
  // Each thread decodes one weight row's half of the K tile.
  static constexpr int THREAD_VALUES = BLOCK_K / 2;
  static constexpr int THREAD_GROUPS = THREAD_VALUES / NVFP4_GROUP;
  static constexpr int A_ROW_VECS = BLOCK_K / HALVES_PER_VEC;
  static constexpr int A_VECS = BLOCK_M * A_ROW_VECS / GEMM_THREADS;
  static constexpr int A_BYTES = BLOCK_M * A_STRIDE * (int)sizeof(__half);
  static constexpr int B_BYTES = BLOCK_N * B_STRIDE * (int)sizeof(__half);
  static constexpr int C_BYTES = BLOCK_M * C_STRIDE * (int)sizeof(float);
  // The f32 output tile reuses the operand tiles once the K loop is done.
  static constexpr int SMEM_BYTES =
      A_BYTES + B_BYTES > C_BYTES ? A_BYTES + B_BYTES : C_BYTES;
  static_assert(A_VECS * GEMM_THREADS == BLOCK_M * A_ROW_VECS, "A tile splits evenly");
  static_assert(THREAD_GROUPS >= 1, "whole groups per thread");
};

// One thread's slice of a K tile, loaded ahead so global latency overlaps the previous tile's MMA.
template <int BLOCK_K, int BLOCK_M>
struct TileRegs {
  using T = GemmTile<BLOCK_K, BLOCK_M>;
  uint2 words[T::THREAD_GROUPS];
  unsigned int scales[T::THREAD_GROUPS];
  uint4 a[T::A_VECS];
};

// A grouped GEMM over the experts' routed rows. With `up` set (GATE_UP), each block's B tile holds BLOCK_N / 2
// gate rows followed by the matching up rows and the block writes silu(gate) * up for those columns.
struct GroupedGemm {
  const __half *x;
  int x_per_route;
  Nvfp4Experts w;
  Nvfp4Experts up;
  const int32_t *expert_bounds;
  const int32_t *sorted_routes;
  // [experts + 1] exclusive prefix of each expert's BLOCK_M tile count.
  const int32_t *tile_offsets;
  __half *out;
  int num_experts;
  int topk;
  int n;
  int k;
};

// Upper bound on the BLOCK_M tiles of `routes` rows over `experts`: each expert adds at most one partial tile.
__host__ __device__ inline int max_tiles(int routes, int experts, int block_m) {
  return (routes + block_m - 1) / block_m + experts;
}

// One warp: tile_offsets[e] = sum over e' < e of ceil(rows(e') / block_m).
__global__ void moe_tile_offsets_kernel(const int32_t *__restrict__ expert_bounds,
                                        int32_t *__restrict__ tile_offsets,
                                        int experts, int block_m) {
  const int lane = threadIdx.x;
  const int per_lane = (experts + WARP - 1) / WARP;
  const int first = lane * per_lane;
  const int last = min(first + per_lane, experts);
  int local = 0;
  for (int e = first; e < last; ++e) {
    local += (expert_bounds[e + 1] - expert_bounds[e] + block_m - 1) / block_m;
  }
  int prefix = local;
#pragma unroll
  for (int o = 1; o < WARP; o <<= 1) {
    const int other = __shfl_up_sync(FULL_MASK, prefix, o);
    if (lane >= o) {
      prefix += other;
    }
  }
  int running = prefix - local;
  for (int e = first; e < last; ++e) {
    tile_offsets[e] = running;
    running += (expert_bounds[e + 1] - expert_bounds[e] + block_m - 1) / block_m;
  }
  if (lane == WARP - 1) {
    tile_offsets[experts] = prefix;
  }
}

// The last expert whose first tile is at or before `tile`; empty experts own no tiles.
__device__ __forceinline__ int tile_expert(const GroupedGemm &a, int tile) {
  int lo = 0;
  int hi = a.num_experts - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (a.tile_offsets[mid] <= tile) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

// grid: (ceil(n / output columns per block), m tiles of this launch); block y takes one BLOCK_M tile of one
// expert's routed rows, so a heavily routed expert spreads over many blocks. The n axis is the fast one, so the
// CTAs that share one gathered activation tile are adjacent in launch order and find it in L2 instead of each
// streaming A from DRAM. Route p reads input row p / topk when x has one row per token, else row p; it writes
// output row p. tile_base lets the launcher split the m axis into several launches, since gridDim.y is capped
// at 65535 and a long enough prefill produces more tiles than that. (Do not name it tile_offset: that is the
// device helper below, and a parameter of the same name shadows it.)
template <int BLOCK_K, int BLOCK_M, bool GATE_UP>
__global__ void __launch_bounds__(GEMM_THREADS)
    nvfp4_moe_gemm_kernel(GroupedGemm a, int tile_base) {
  using T = GemmTile<BLOCK_K, BLOCK_M>;
  constexpr int OUT_N = GATE_UP ? BLOCK_N / 2 : BLOCK_N;
  const int tile = blockIdx.y + tile_base;
  if (tile >= a.tile_offsets[a.num_experts]) {
    return;
  }
  const int expert = tile_expert(a, tile);
  const int seg_start = a.expert_bounds[expert];
  const int seg_rows = a.expert_bounds[expert + 1] - seg_start;
  const int m_base = (tile - a.tile_offsets[expert]) * BLOCK_M;
  const int n_base = blockIdx.x * OUT_N;
  const int n = a.n;
  const int k = a.k;
  const int topk = a.topk;
  if (n_base >= n) {
    return;
  }

  __shared__ __align__(32) unsigned char smem[T::SMEM_BYTES];
  __half *a_sh = reinterpret_cast<__half *>(smem);
  __half *b_sh = reinterpret_cast<__half *>(smem + T::A_BYTES);
  float *c_sh = reinterpret_cast<float *>(smem);

  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int warp_m = warp / T::WARPS_N;
  const int warp_n = warp % T::WARPS_N;
  const int groups_k = k / NVFP4_GROUP;

  const int b_row = tid / 2;
  const int b_half = tid % 2;
  const bool b_up = GATE_UP && b_row >= OUT_N;
  const Nvfp4Experts &b_proj = b_up ? a.up : a.w;
  const int b_n = n_base + (GATE_UP ? b_row % OUT_N : b_row);
  const bool b_valid = b_n < n;
  const size_t b_global = (size_t)expert * n + b_n;
  const size_t b_off = tile_offset(b_global - b_global % TILE_ROWS, groups_k,
                                   col_lane(b_n % TILE_ROWS)) +
                       (size_t)b_half * T::THREAD_GROUPS * WARP;
  const uint2 *w_src = reinterpret_cast<const uint2 *>(b_proj.weight) + b_off;
  const uint8_t *s_src = b_proj.scales + b_off;
  __half2 *b_dst = reinterpret_cast<__half2 *>(b_sh + b_row * T::B_STRIDE +
                                               b_half * T::THREAD_VALUES);
  const __half *x = a.x;
  const int32_t *sorted_routes = a.sorted_routes;
  const int x_per_route = a.x_per_route;

  {
    const __half *a_src[T::A_VECS];
    int a_dst[T::A_VECS];
#pragma unroll
    for (int i = 0; i < T::A_VECS; ++i) {
      const int v = tid + i * GEMM_THREADS;
      const int row = v / T::A_ROW_VECS;
      const int col = (v % T::A_ROW_VECS) * HALVES_PER_VEC;
      a_dst[i] = row * T::A_STRIDE + col;
      a_src[i] = nullptr;
      if (m_base + row < seg_rows) {
        const int route = sorted_routes[seg_start + m_base + row];
        const int x_row = x_per_route ? route : route / topk;
        a_src[i] = x + (size_t)x_row * k + col;
      }
    }

    auto load = [&](TileRegs<BLOCK_K, BLOCK_M> &r, int k_base) {
      if (b_valid) {
        const int g0 = k_base / NVFP4_GROUP;
#pragma unroll
        for (int g = 0; g < T::THREAD_GROUPS; ++g) {
          r.words[g] = __ldg(w_src + (g0 + g) * WARP);
          r.scales[g] = __ldg(s_src + (g0 + g) * WARP);
        }
      }
#pragma unroll
      for (int i = 0; i < T::A_VECS; ++i) {
        r.a[i] = a_src[i] ? *reinterpret_cast<const uint4 *>(a_src[i] + k_base)
                          : make_uint4(0, 0, 0, 0);
      }
    };

    auto store = [&](const TileRegs<BLOCK_K, BLOCK_M> &r) {
      if (b_valid) {
#pragma unroll
        for (int g = 0; g < T::THREAD_GROUPS; ++g) {
          const __half2 scale = group_scale(r.scales[g]);
          decode8(r.words[g].x, scale, b_dst + g * NVFP4_GROUP / 2);
          decode8(r.words[g].y, scale, b_dst + g * NVFP4_GROUP / 2 + 4);
        }
      } else {
#pragma unroll
        for (int i = 0; i < T::THREAD_VALUES / 2; ++i) {
          b_dst[i] = __float2half2_rn(0.0f);
        }
      }
#pragma unroll
      for (int i = 0; i < T::A_VECS; ++i) {
        *reinterpret_cast<uint4 *>(a_sh + a_dst[i]) = r.a[i];
      }
    };

    fragment<accumulator, WMMA_DIM, WMMA_DIM, WMMA_DIM, float> acc[T::WARP_N_FRAGS];
#pragma unroll
    for (int f = 0; f < T::WARP_N_FRAGS; ++f) {
      fill_fragment(acc[f], 0.0f);
    }

    TileRegs<BLOCK_K, BLOCK_M> regs;
    load(regs, 0);
    for (int k_base = 0; k_base < k; k_base += BLOCK_K) {
      store(regs);
      __syncthreads();
      if (k_base + BLOCK_K < k) {
        load(regs, k_base + BLOCK_K);
      }
#pragma unroll
      for (int kk = 0; kk < BLOCK_K; kk += WMMA_DIM) {
        fragment<matrix_a, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, row_major> a_frag;
        load_matrix_sync(a_frag, a_sh + warp_m * WMMA_DIM * T::A_STRIDE + kk,
                         T::A_STRIDE);
#pragma unroll
        for (int f = 0; f < T::WARP_N_FRAGS; ++f) {
          fragment<matrix_b, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, col_major> b_frag;
          const int n_local = (warp_n * T::WARP_N_FRAGS + f) * WMMA_DIM;
          load_matrix_sync(b_frag, b_sh + n_local * T::B_STRIDE + kk, T::B_STRIDE);
          mma_sync(acc[f], a_frag, b_frag, acc[f]);
        }
      }
      __syncthreads();
    }

#pragma unroll
    for (int f = 0; f < T::WARP_N_FRAGS; ++f) {
      const int n_local = (warp_n * T::WARP_N_FRAGS + f) * WMMA_DIM;
      store_matrix_sync(c_sh + warp_m * WMMA_DIM * C_STRIDE + n_local, acc[f],
                        C_STRIDE, mem_row_major);
    }
    __syncthreads();

    const float *gate_g = a.w.global_scales + (size_t)expert * n;
    for (int i = tid; i < BLOCK_M * OUT_N; i += GEMM_THREADS) {
      const int row = i / OUT_N;
      const int col = i % OUT_N;
      const int out_n = n_base + col;
      if (m_base + row < seg_rows && out_n < n) {
        const int route = sorted_routes[seg_start + m_base + row];
        const float g = c_sh[row * C_STRIDE + col] * DECODED_SCALE * gate_g[out_n];
        if constexpr (GATE_UP) {
          // The f16 roundings of separate gate, up, SiLU and product.
          const float u = c_sh[row * C_STRIDE + col + OUT_N] * DECODED_SCALE *
                          a.up.global_scales[(size_t)expert * n + out_n];
          const float gh = __half2float(__float2half_rn(g));
          const float act = __half2float(__float2half_rn(silu_f(gh)));
          a.out[(size_t)route * n + out_n] =
              __float2half_rn(__half2float(__float2half_rn(u)) * act);
        } else {
          a.out[(size_t)route * n + out_n] = __float2half_rn(g);
        }
      }
    }
  }
}

template <int BLOCK_K, int BLOCK_M, bool GATE_UP>
cudaError_t launch_gemm(const GroupedGemm &a, int routes, cudaStream_t stream) {
  moe_tile_offsets_kernel<<<1, WARP, 0, stream>>>(
      a.expert_bounds, const_cast<int32_t *>(a.tile_offsets), a.num_experts, BLOCK_M);
  constexpr int OUT_N = GATE_UP ? BLOCK_N / 2 : BLOCK_N;
  const int n_blocks = (a.n + OUT_N - 1) / OUT_N;
  const int tiles = max_tiles(routes, a.num_experts, BLOCK_M);
  for (int tile0 = 0; tile0 < tiles; tile0 += kMaxGridY) {
    const int chunk = tiles - tile0 < kMaxGridY ? tiles - tile0 : kMaxGridY;
    const dim3 grid(n_blocks, chunk);
    nvfp4_moe_gemm_kernel<BLOCK_K, BLOCK_M, GATE_UP><<<grid, GEMM_THREADS, 0, stream>>>(a, tile0);
  }
  return cudaGetLastError();
}

// Row of accumulator i of an m8n8k4 quad pair's 8x8 f32 result, and its column.
__device__ __forceinline__ int acc_row(int lane, int i) {
  return (lane & 1) + 2 * ((i >> 1) & 1) + 4 * ((lane >> 4) & 1);
}

__device__ __forceinline__ int acc_col(int lane, int i) {
  return 2 * ((lane >> 1) & 1) + (i & 1) + 4 * (i >> 2);
}

// Warps per block of the mma grouped GEMM, each MMA_ROW_BLOCKS blocks of 8 routed rows by one 32-row weight tile.
constexpr int MMA_WARPS_N = GEMM_WARPS;
constexpr int MMA_ROW_BLOCKS = 8;
constexpr int MMA_BLOCK_M = MMA_ROW_BLOCKS * 8;
constexpr int MMA_BLOCK_N = MMA_WARPS_N * TILE_ROWS;
// Past this K the WMMA kernel's shared B tile keeps up (k = 2560: 0.87 vs 0.90 ms); below it the register decode
// wins (TP4 down, k = 160: 1.48 vs 1.19 ms).
constexpr int MMA_MAX_K = 256;

// The grouped GEMM without the gate/up pairing on mma.m8n8k4: each warp decodes its lane-major weight tile straight
// into B fragments, so only the routed activation rows go through shared memory, staged KC values at a time.
// grid is (n-blocks, tiles): the CTAs that share one A tile land next to each other in launch order. tile_base
// is the launcher's m-axis chunk offset, since gridDim.y is capped at 65535 (and, unlike tile_offset above, it
// must not shadow the device helper of that name).
template <int KC>
__global__ void __launch_bounds__(GEMM_THREADS) nvfp4_moe_mma_gemm_kernel(GroupedGemm a, int tile_base) {
  constexpr int A_LD = KC + SMEM_PAD;
  constexpr int A_ROW_VECS = KC / HALVES_PER_VEC;
  constexpr int A_VECS = MMA_BLOCK_M * A_ROW_VECS / GEMM_THREADS;
  static_assert(A_VECS * GEMM_THREADS == MMA_BLOCK_M * A_ROW_VECS, "A chunk splits evenly");
  __shared__ __align__(16) __half a_sh[2][MMA_BLOCK_M * A_LD];
  const int tile = blockIdx.y + tile_base;
  if (tile >= a.tile_offsets[a.num_experts]) {
    return;
  }
  const int n = a.n;
  const int k = a.k;
  const int n0 = blockIdx.x * MMA_BLOCK_N;
  if (n0 >= n) {
    return;
  }
  const int expert = tile_expert(a, tile);
  const int seg_start = a.expert_bounds[expert];
  const int seg_rows = a.expert_bounds[expert + 1] - seg_start;
  const int m_base = (tile - a.tile_offsets[expert]) * MMA_BLOCK_M;
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int groups = k / NVFP4_GROUP;

  const __half *a_src[A_VECS];
  int a_dst[A_VECS];
#pragma unroll
  for (int i = 0; i < A_VECS; ++i) {
    const int v = tid + i * GEMM_THREADS;
    const int row = v / A_ROW_VECS;
    const int col = (v % A_ROW_VECS) * HALVES_PER_VEC;
    a_dst[i] = row * A_LD + col;
    a_src[i] = nullptr;
    if (m_base + row < seg_rows) {
      const int route = a.sorted_routes[seg_start + m_base + row];
      const int x_row = a.x_per_route ? route : route / a.topk;
      a_src[i] = a.x + (size_t)x_row * k + col;
    }
  }
  uint4 a_reg[A_VECS];
  auto load_a = [&](int k0) {
#pragma unroll
    for (int i = 0; i < A_VECS; ++i) {
      a_reg[i] = a_src[i] ? *reinterpret_cast<const uint4 *>(a_src[i] + k0) : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_a = [&](int buf) {
#pragma unroll
    for (int i = 0; i < A_VECS; ++i) {
      *reinterpret_cast<uint4 *>(a_sh[buf] + a_dst[i]) = a_reg[i];
    }
  };

  const int col0 = n0 + warp * TILE_ROWS;
  const bool b_valid = col0 < n;
  const size_t b_off = tile_offset((size_t)expert * n + (b_valid ? col0 : 0), groups, lane);
  const uint2 *w = reinterpret_cast<const uint2 *>(a.w.weight) + b_off;
  const uint8_t *s = a.w.scales + b_off;
  const int a_row = (lane & 3) + ((lane & 16) ? 4 : 0);

  float c[MMA_ROW_BLOCKS][8];
#pragma unroll
  for (int r = 0; r < MMA_ROW_BLOCKS; ++r) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      c[r][i] = 0.0f;
    }
  }
  const int chunks = k / KC;
  load_a(0);
  store_a(0);
  __syncthreads();
  for (int ch = 0; ch < chunks; ++ch) {
    const int buf = ch & 1;
    if (ch + 1 < chunks) {
      load_a((ch + 1) * KC);
    }
    const __half *as = a_sh[buf] + a_row * A_LD;
#pragma unroll
    for (int gq = 0; gq < KC / NVFP4_GROUP; ++gq) {
      const int g = ch * (KC / NVFP4_GROUP) + gq;
      uint2 p = make_uint2(0, 0);
      unsigned int sc = 0;
      if (b_valid) {
        p = __ldg(w + g * WARP);
        sc = __ldg(s + g * WARP);
      }
      __half2 d[8];
      const __half2 scale = group_scale(sc);
      decode8(p.x, scale, d);
      decode8(p.y, scale, d + 4);
      const unsigned int *b = reinterpret_cast<const unsigned int *>(d);
#pragma unroll
      for (int r = 0; r < MMA_ROW_BLOCKS; ++r) {
        const uint4 a01 = *reinterpret_cast<const uint4 *>(as + r * 8 * A_LD + gq * NVFP4_GROUP);
        const uint4 a23 =
            *reinterpret_cast<const uint4 *>(as + r * 8 * A_LD + gq * NVFP4_GROUP + HALVES_PER_VEC);
        V100_MMA_M8N8K4(c[r], a01.x, a01.y, b[0], b[1]);
        V100_MMA_M8N8K4(c[r], a01.z, a01.w, b[2], b[3]);
        V100_MMA_M8N8K4(c[r], a23.x, a23.y, b[4], b[5]);
        V100_MMA_M8N8K4(c[r], a23.z, a23.w, b[6], b[7]);
      }
    }
    if (ch + 1 < chunks) {
      store_a(buf ^ 1);
      __syncthreads();
    }
  }
  // The tile leaves through the A buffers half its rows at a time, so each routed row goes out as whole 16-byte
  // vectors instead of scattered halves.
  constexpr int OUT_ROWS = MMA_BLOCK_M / 2;
  constexpr int OUT_LD = MMA_BLOCK_N + SMEM_PAD;
  constexpr int ROW_VECS = MMA_BLOCK_N / HALVES_PER_VEC;
  static_assert(OUT_ROWS * OUT_LD <= 2 * MMA_BLOCK_M * A_LD, "half the output tile fits the A buffers");
  __half *out_sh = a_sh[0];
  const int qp = (lane >> 2) & 3;
  const int col_sh = warp * TILE_ROWS + qp * 8;
  float gs[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int out_n = col0 + qp * 8 + acc_col(lane, i);
    gs[i] = b_valid && out_n < n ? a.w.global_scales[(size_t)expert * n + out_n] * DECODED_SCALE : 0.0f;
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    __syncthreads();
#pragma unroll
    for (int r = 0; r < MMA_ROW_BLOCKS / 2; ++r) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        out_sh[(r * 8 + acc_row(lane, i)) * OUT_LD + col_sh + acc_col(lane, i)] =
            __float2half_rn(c[half * (MMA_ROW_BLOCKS / 2) + r][i] * gs[i]);
      }
    }
    __syncthreads();
    for (int v = tid; v < OUT_ROWS * ROW_VECS; v += GEMM_THREADS) {
      const int row = v / ROW_VECS;
      const int out_n = n0 + (v % ROW_VECS) * HALVES_PER_VEC;
      const int m = m_base + half * OUT_ROWS + row;
      if (m < seg_rows && out_n < n) {
        const int route = a.sorted_routes[seg_start + m];
        *reinterpret_cast<uint4 *>(a.out + (size_t)route * n + out_n) =
            *reinterpret_cast<const uint4 *>(out_sh + row * OUT_LD + (v % ROW_VECS) * HALVES_PER_VEC);
      }
    }
  }
}

template <int KC>
cudaError_t launch_mma_gemm(const GroupedGemm &a, int routes, cudaStream_t stream) {
  moe_tile_offsets_kernel<<<1, WARP, 0, stream>>>(
      a.expert_bounds, const_cast<int32_t *>(a.tile_offsets), a.num_experts, MMA_BLOCK_M);
  const int n_blocks = (a.n + MMA_BLOCK_N - 1) / MMA_BLOCK_N;
  const int tiles = max_tiles(routes, a.num_experts, MMA_BLOCK_M);
  for (int tile0 = 0; tile0 < tiles; tile0 += kMaxGridY) {
    const int chunk = tiles - tile0 < kMaxGridY ? tiles - tile0 : kMaxGridY;
    const dim3 grid(n_blocks, chunk);
    nvfp4_moe_mma_gemm_kernel<KC><<<grid, GEMM_THREADS, 0, stream>>>(a, tile0);
  }
  return cudaGetLastError();
}

template <bool GATE_UP>
cudaError_t dispatch_gemm(const GroupedGemm &a, int routes, cudaStream_t stream) {
  const bool large_m = routes > GEMM_LARGE_M_ROWS * a.num_experts;
  if constexpr (!GATE_UP) {
    if (a.n % TILE_ROWS == 0 && a.k <= MMA_MAX_K) {
      if (a.k % GEMM_BLOCK_K_WIDE == 0) {
        return launch_mma_gemm<GEMM_BLOCK_K_WIDE>(a, routes, stream);
      }
      if (a.k % GEMM_BLOCK_K_NARROW == 0) {
        return launch_mma_gemm<GEMM_BLOCK_K_NARROW>(a, routes, stream);
      }
    }
  }
  if (a.k % GEMM_BLOCK_K_WIDE == 0) {
    return large_m ? launch_gemm<GEMM_BLOCK_K_WIDE, GEMM_BLOCK_M_LARGE, GATE_UP>(a, routes, stream)
                   : launch_gemm<GEMM_BLOCK_K_WIDE, GEMM_BLOCK_M_SMALL, GATE_UP>(a, routes, stream);
  }
  if (a.k % GEMM_BLOCK_K_NARROW == 0) {
    return large_m ? launch_gemm<GEMM_BLOCK_K_NARROW, GEMM_BLOCK_M_LARGE, GATE_UP>(a, routes, stream)
                   : launch_gemm<GEMM_BLOCK_K_NARROW, GEMM_BLOCK_M_SMALL, GATE_UP>(a, routes, stream);
  }
  return cudaErrorInvalidValue;
}

constexpr int ROUTE_SUM_THREADS = 256;

// grid: tokens. out[t, :] = sum_k weights[t, k] * ys[t, k, :] in f32, plus the shared expert's output scaled by
// sigmoid(x_t . gate_weight) when given, written as f16. When ids != nullptr, routes outside [expert_base, expert_base
// + local_experts) are skipped so Hybrid EP ranks only sum their local experts.
__global__ void __launch_bounds__(ROUTE_SUM_THREADS)
    weighted_route_sum_kernel(const __half2 *__restrict__ ys,
                              const float *__restrict__ weights, SharedExpert shared,
                              __half2 *__restrict__ out, int topk, int cols2,
                              const uint32_t *__restrict__ ids, int expert_base,
                              int local_experts) {
  __shared__ float partial[ROUTE_SUM_THREADS / WARP];
  __shared__ float s_w[MAX_DOWN_TOPK];
  const int t = blockIdx.x;
  float gate = 0.0f;
  if (shared.out != nullptr) {
    if (shared.precomputed_gate != nullptr && shared.gate_weight == nullptr) {
      gate = __ldg(shared.precomputed_gate + t);
    } else {
      const __half2 *xs = reinterpret_cast<const __half2 *>(shared.x) + (size_t)t * cols2;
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
    if (threadIdx.x < topk) {
      const size_t ridx = (size_t)t * topk + threadIdx.x;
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
    uint4 *out8 = reinterpret_cast<uint4 *>(out) + (size_t)t * cols8;
    for (int c8 = threadIdx.x; c8 < cols8; c8 += ROUTE_SUM_THREADS) {
      float2 acc[HALVES2_PER_VEC] = {};
      for (int k = 0; k < topk; ++k) {
        const float w = s_w[k];
        if (w == 0.0f) {
          continue;
        }
        const uint4 raw = __ldcs(ys8 + ((size_t)t * topk + k) * cols8 + c8);
        const __half2 *hv = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
        for (int j = 0; j < HALVES2_PER_VEC; ++j) {
          const float2 v = __half22float2(hv[j]);
          acc[j].x = fmaf(w, v.x, acc[j].x);
          acc[j].y = fmaf(w, v.y, acc[j].y);
        }
      }
      if (shared.out != nullptr) {
        const uint4 *sh8 = reinterpret_cast<const uint4 *>(shared.out) + (size_t)t * cols8;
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
      reinterpret_cast<const __half2 *>(shared.out) + (size_t)t * cols2;
  for (int c = threadIdx.x; c < cols2; c += ROUTE_SUM_THREADS) {
    float2 acc = make_float2(0.0f, 0.0f);
    for (int k = 0; k < topk; ++k) {
      const size_t ridx = (size_t)t * topk + k;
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
    out[(size_t)t * cols2 + c] = __floats2half2_rn(acc.x, acc.y);
  }
}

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
  return r < DECODE_TILE_HALF_M ? tile_route_lo(td0, r) : tile_route_hi(td1, r - DECODE_TILE_HALF_M);
}

__device__ __forceinline__ int frag_row(int lane) { return (lane & 3) + ((lane & 16) ? 4 : 0); }

__device__ __forceinline__ int frag_local_row(int lane, int i) { return (lane & 1) + 2 * ((i >> 1) & 1); }

__device__ __forceinline__ int frag_col(int lane, int i) {
  return ((lane >> 2) & 3) * 8 + 2 * ((lane >> 1) & 1) + (i & 1) + 4 * (i >> 2);
}

__device__ __forceinline__ void store_half4(float dst[DECODE_TILE_HALF_M][PART_STRIDE], const float c[8], int lane,
                                            bool upper) {
  if ((lane >= 16) == upper) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      dst[frag_local_row(lane, i)][frag_col(lane, i)] = c[i];
    }
  }
}

// Parallel expert-major route binning preserving exact ascending route order within each expert.
__device__ __forceinline__ void bin_decode_routes(const uint32_t *ids, int routes, int experts, int expert_base,
                                                  MoeDecodeTile *tiles, int32_t *num_tiles_out, BinSmem &s) {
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
    const uint32_t e = (r < r_end) ? static_cast<uint32_t>(s.ids[r]) : static_cast<uint32_t>(INVALID_EXPERT_U16);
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
      dst_vecs[v] = make_uint4(s.tile_exp[t], static_cast<uint32_t>(cnt_t), r0 | (r1 << 16), r2 | (r3 << 16));
    } else {
      const uint32_t r4 = 4 < cnt_t ? rp[4] : 0u;
      const uint32_t r5 = 5 < cnt_t ? rp[5] : 0u;
      const uint32_t r6 = 6 < cnt_t ? rp[6] : 0u;
      const uint32_t r7 = 7 < cnt_t ? rp[7] : 0u;
      dst_vecs[v] = make_uint4(r4 | (r5 << 16), r6 | (r7 << 16), 0u, 0u);
    }
  }
}

__global__ void __launch_bounds__(BIN_THREADS)
    nvfp4_bin_routes_kernel(const uint32_t *__restrict__ ids, int routes, int experts, int expert_base,
                            MoeDecodeTile *__restrict__ tiles, int32_t *__restrict__ num_tiles) {
  __shared__ BinSmem s;
  bin_decode_routes(ids, routes, experts, expert_base, tiles, num_tiles, s);
}

template <bool CACHE_L2>
__device__ __forceinline__ void grouped_gate_up_slice(float cg[8], float cu[8], const uint2 *gw, const uint2 *uw,
                                                      const uint8_t *gs, const uint8_t *us, const __half *xr, int g0,
                                                      int g1) {
  if (g0 >= g1) {
    return;
  }
  uint2 pg = CACHE_L2 ? __ldg(gw + g0 * WARP) : __ldcs(gw + g0 * WARP);
  uint2 pu = CACHE_L2 ? __ldg(uw + g0 * WARP) : __ldcs(uw + g0 * WARP);
  unsigned int sg = CACHE_L2 ? __ldg(gs + g0 * WARP) : ldcs_u8(gs + g0 * WARP);
  unsigned int su = CACHE_L2 ? __ldg(us + g0 * WARP) : ldcs_u8(us + g0 * WARP);
  // Decode and prefetch gate then up sequentially so only one d[8] is live at a time (0 lmem spill).
#pragma unroll 1
  for (int g = g0; g < g1; ++g) {
    uint4 a01, a23;
    load_a(xr, g, a01, a23);
    {
      __half2 d[8];
      const __half2 sc = group_scale(sg);
      decode8(pg.x, sc, d);
      decode8(pg.y, sc, d + 4);
      if (g + 1 < g1) {
        pg = CACHE_L2 ? __ldg(gw + (g + 1) * WARP) : __ldcs(gw + (g + 1) * WARP);
        sg = CACHE_L2 ? __ldg(gs + (g + 1) * WARP) : ldcs_u8(gs + (g + 1) * WARP);
      }
      mma_decoded_b(cg, a01, a23, d);
    }
    {
      __half2 d[8];
      const __half2 sc = group_scale(su);
      decode8(pu.x, sc, d);
      decode8(pu.y, sc, d + 4);
      if (g + 1 < g1) {
        pu = CACHE_L2 ? __ldg(uw + (g + 1) * WARP) : __ldcs(uw + (g + 1) * WARP);
        su = CACHE_L2 ? __ldg(us + (g + 1) * WARP) : ldcs_u8(us + (g + 1) * WARP);
      }
      mma_decoded_b(cu, a01, a23, d);
    }
  }
}

template <int SPLIT>
__global__ void __launch_bounds__(SPLIT *WARP, gate_up_min_blocks(SPLIT *WARP))
    nvfp4_moe_grouped_gate_up_kernel(const __half *__restrict__ x, Nvfp4Experts gate, Nvfp4Experts up,
                                     const MoeDecodeTile *__restrict__ tiles, const int32_t *__restrict__ num_tiles,
                                     __half *__restrict__ out, int topk, int n, int k) {
  if ((int)blockIdx.y >= __ldg(num_tiles)) {
    return;
  }
  __shared__ float part[2][SPLIT][DECODE_TILE_HALF_M][PART_STRIDE];
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const MoeDecodeTile *tp = tiles + blockIdx.y;
  const uint4 td0 = __ldg(reinterpret_cast<const uint4 *>(tp));
  const int td_expert = static_cast<int>(td0.x);
  const int td_count = static_cast<int>(td0.y);
  const uint2 td1 =
      td_count > DECODE_TILE_HALF_M ? __ldg(reinterpret_cast<const uint2 *>(tp) + 2) : make_uint2(0u, 0u);
  const size_t row0 = (size_t)td_expert * n + blockIdx.x * TILE_ROWS;
  const int groups = k / NVFP4_GROUP;
  const int per = (groups + SPLIT - 1) / SPLIT;
  const size_t off = tile_offset(row0, groups, lane);
  const uint2 *gw = reinterpret_cast<const uint2 *>(gate.weight) + off;
  const uint2 *uw = reinterpret_cast<const uint2 *>(up.weight) + off;
  const uint8_t *gs = gate.scales + off;
  const uint8_t *us = up.scales + off;
  const int r_in = frag_row(lane);
  const int route_in = tile_route_any(td0, td1, r_in < td_count ? r_in : 0);
  const __half *xr = x + (size_t)(route_in / topk) * k;
  float cg[8] = {};
  float cu[8] = {};
  const int g0 = warp * per;
  const int g1 = min(groups, g0 + per);
  if (td_count == DECODE_TILE_M) {
    grouped_gate_up_slice<true>(cg, cu, gw, uw, gs, us, xr, g0, g1);
  } else {
    grouped_gate_up_slice<false>(cg, cu, gw, uw, gs, us, xr, g0, g1);
  }
  if (td_count == 1) {
    store_row0(part[0][warp][0], cg, lane);
    store_row0(part[1][warp][0], cu, lane);
    float gate_scale = 0.0f;
    float up_scale = 0.0f;
    if (warp == 0) {
      gate_scale = __ldcs(gate.global_scales + row0 + lane);
      up_scale = __ldcs(up.global_scales + row0 + lane);
    }
    __syncthreads();
    if (warp == 0) {
      float g = 0.0f;
      float u = 0.0f;
#pragma unroll
      for (int i = 0; i < SPLIT; ++i) {
        g += part[0][i][0][lane];
        u += part[1][i][0][lane];
      }
      const __half gh = __float2half_rn(g * DECODED_SCALE * gate_scale);
      const __half uh = __float2half_rn(u * DECODED_SCALE * up_scale);
      const __half act = __float2half_rn(silu_f(__half2float(gh)));
      out[(size_t)tile_route_lo(td0, 0) * n + blockIdx.x * TILE_ROWS + lane] =
          __float2half_rn(__half2float(uh) * __half2float(act));
    }
    return;
  }
  store_half4(part[0][warp], cg, lane, false);
  store_half4(part[1][warp], cu, lane, false);
  float gate_scale = 0.0f;
  float up_scale = 0.0f;
  const int n_lo = min(DECODE_TILE_HALF_M, td_count);
  if (warp < n_lo) {
    gate_scale = __ldcs(gate.global_scales + row0 + lane);
    up_scale = __ldcs(up.global_scales + row0 + lane);
  }
  __syncthreads();
  for (int r = warp; r < n_lo; r += SPLIT) {
    float g = 0.0f;
    float u = 0.0f;
#pragma unroll
    for (int i = 0; i < SPLIT; ++i) {
      g += part[0][i][r][lane];
      u += part[1][i][r][lane];
    }
    const __half gh = __float2half_rn(g * DECODED_SCALE * gate_scale);
    const __half uh = __float2half_rn(u * DECODED_SCALE * up_scale);
    const __half act = __float2half_rn(silu_f(__half2float(gh)));
    out[(size_t)tile_route_lo(td0, r) * n + blockIdx.x * TILE_ROWS + lane] =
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
      const __half gh = __float2half_rn(g * DECODED_SCALE * gate_scale);
      const __half uh = __float2half_rn(u * DECODED_SCALE * up_scale);
      const __half act = __float2half_rn(silu_f(__half2float(gh)));
      out[(size_t)tile_route_hi(td1, r) * n + blockIdx.x * TILE_ROWS + lane] =
          __float2half_rn(__half2float(uh) * __half2float(act));
    }
  }
}

template <int COUNT, bool CACHE_L2>
__device__ __forceinline__ void nvfp4_down_groups_fixed(float c[8], const uint2 *wp, const uint8_t *sp,
                                                        const __half *xr, int g0) {
#pragma unroll
  for (int i = 0; i < COUNT; ++i) {
    const int g = g0 + i;
    const uint2 p = CACHE_L2 ? __ldg(wp + g * WARP) : __ldcs(wp + g * WARP);
    const unsigned int sc = CACHE_L2 ? __ldg(sp + g * WARP) : ldcs_u8(sp + g * WARP);
    uint4 a01, a23;
    load_a(xr, g, a01, a23);
    mma_group(c, p, sc, a01, a23);
  }
}

template <bool CACHE_L2>
__device__ __forceinline__ void nvfp4_down_groups_range(float c[8], const uint2 *wp, const uint8_t *sp,
                                                        const __half *xr, int g0, int g1) {
#pragma unroll 2
  for (int g = g0; g < g1; ++g) {
    const uint2 p = CACHE_L2 ? __ldg(wp + g * WARP) : __ldcs(wp + g * WARP);
    const unsigned int sc = CACHE_L2 ? __ldg(sp + g * WARP) : ldcs_u8(sp + g * WARP);
    uint4 a01, a23;
    load_a(xr, g, a01, a23);
    mma_group(c, p, sc, a01, a23);
  }
}

template <bool CACHE_L2>
__device__ __forceinline__ void grouped_down_slice(float c[8], const Nvfp4Experts &down, size_t off, const __half *xr,
                                                   int2 span) {
  const uint2 *wp = reinterpret_cast<const uint2 *>(down.weight) + off;
  const uint8_t *sp = down.scales + off;
  const int count = span.y - span.x;
  if (count == DOWN_UNROLL_TP4_128) {
    nvfp4_down_groups_fixed<DOWN_UNROLL_TP4_128, CACHE_L2>(c, wp, sp, xr, span.x);
    return;
  }
  if (count == DOWN_UNROLL_TP4_160) {
    nvfp4_down_groups_fixed<DOWN_UNROLL_TP4_160, CACHE_L2>(c, wp, sp, xr, span.x);
    return;
  }
  if (count == DOWN_UNROLL_TP8) {
    nvfp4_down_groups_fixed<DOWN_UNROLL_TP8, CACHE_L2>(c, wp, sp, xr, span.x);
    return;
  }
  nvfp4_down_groups_range<CACHE_L2>(c, wp, sp, xr, span.x, span.y);
}

// DOWN_KSPLIT=1 grouped down for inter <= 256 and tokens <= 16: warp-local 2.1 KiB SMEM transpose (0 syncthreads)
// emitting 100%-coalesced 128B L2 FP32 atomicAdd into acc_buf.
__global__ void __launch_bounds__(DOWN_ATOMIC_WARPS *WARP, gate_up_min_blocks(DOWN_ATOMIC_WARPS *WARP))
    nvfp4_moe_grouped_down_atomic_kernel(const __half *__restrict__ act, Nvfp4Experts down,
                                         const MoeDecodeTile *__restrict__ tiles,
                                         const int32_t *__restrict__ num_tiles,
                                         const float *__restrict__ topk_weights, float *__restrict__ acc_buf, int topk,
                                         int n, int k) {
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
  const uint2 td1 =
      td_count > DECODE_TILE_HALF_M ? __ldg(reinterpret_cast<const uint2 *>(tp) + 2) : make_uint2(0u, 0u);
  const int col0 = col_tile * TILE_ROWS;
  const size_t row0 = static_cast<size_t>(td_expert) * n + col0;
  const int groups = k / NVFP4_GROUP;
  const size_t off = tile_offset(row0, groups, lane);
  const uint2 *wp = reinterpret_cast<const uint2 *>(down.weight) + off;
  const uint8_t *sp = down.scales + off;
  const int r_in = frag_row(lane);
  const int route_in = tile_route_any(td0, td1, r_in < td_count ? r_in : 0);
  const __half *xr = act + static_cast<size_t>(route_in) * k;

  float c[8] = {};
  if (td_count == DECODE_TILE_M) {
    if (groups == DOWN_ATOMIC_GROUPS_128) {
      nvfp4_down_groups_fixed<DOWN_ATOMIC_GROUPS_128, true>(c, wp, sp, xr, 0);
    } else if (groups == DOWN_ATOMIC_GROUPS_256) {
      nvfp4_down_groups_fixed<DOWN_ATOMIC_GROUPS_256, true>(c, wp, sp, xr, 0);
    } else if (groups == DOWN_ATOMIC_GROUPS_64) {
      nvfp4_down_groups_fixed<DOWN_ATOMIC_GROUPS_64, true>(c, wp, sp, xr, 0);
    } else if (groups == DOWN_ATOMIC_GROUPS_160) {
      nvfp4_down_groups_fixed<DOWN_ATOMIC_GROUPS_160, true>(c, wp, sp, xr, 0);
    } else {
      nvfp4_down_groups_range<true>(c, wp, sp, xr, 0, groups);
    }
  } else {
    if (groups == DOWN_ATOMIC_GROUPS_128) {
      nvfp4_down_groups_fixed<DOWN_ATOMIC_GROUPS_128, false>(c, wp, sp, xr, 0);
    } else if (groups == DOWN_ATOMIC_GROUPS_256) {
      nvfp4_down_groups_fixed<DOWN_ATOMIC_GROUPS_256, false>(c, wp, sp, xr, 0);
    } else if (groups == DOWN_ATOMIC_GROUPS_64) {
      nvfp4_down_groups_fixed<DOWN_ATOMIC_GROUPS_64, false>(c, wp, sp, xr, 0);
    } else if (groups == DOWN_ATOMIC_GROUPS_160) {
      nvfp4_down_groups_fixed<DOWN_ATOMIC_GROUPS_160, false>(c, wp, sp, xr, 0);
    } else {
      nvfp4_down_groups_range<false>(c, wp, sp, xr, 0, groups);
    }
  }

  const float scale = __ldcs(down.global_scales + row0 + lane) * DECODED_SCALE;
  const int col = col0 + lane;
  if (td_count == 1) {
    store_row0(part[warp][0], c, lane);
    __syncwarp();
    const int route = tile_route_lo(td0, 0);
    const int tok = route / topk;
    const float rw = __ldg(topk_weights + route);
    atomicAdd(acc_buf + static_cast<size_t>(tok) * n + col, rw * (part[warp][0][lane] * scale));
    return;
  }
  store_half4(part[warp], c, lane, false);
  __syncwarp();
  const int n_lo = min(DECODE_TILE_HALF_M, td_count);
  for (int r = 0; r < n_lo; ++r) {
    const int route = tile_route_lo(td0, r);
    const int tok = route / topk;
    const float rw = __ldg(topk_weights + route);
    atomicAdd(acc_buf + static_cast<size_t>(tok) * n + col, rw * (part[warp][r][lane] * scale));
  }
  if (td_count > DECODE_TILE_HALF_M) {
    __syncwarp();
    store_half4(part[warp], c, lane, true);
    __syncwarp();
    const int n_hi = td_count - DECODE_TILE_HALF_M;
    for (int r = 0; r < n_hi; ++r) {
      const int route = tile_route_hi(td1, r);
      const int tok = route / topk;
      const float rw = __ldg(topk_weights + route);
      atomicAdd(acc_buf + static_cast<size_t>(tok) * n + col, rw * (part[warp][r][lane] * scale));
    }
  }
}

template <int TILE_PAIRS, bool ATOMIC>
__global__ void __launch_bounds__(TILE_PAIRS * DOWN_KSPLIT * WARP, gate_up_min_blocks(TILE_PAIRS * DOWN_KSPLIT * WARP))
    nvfp4_moe_grouped_down_kernel(const __half *__restrict__ act, Nvfp4Experts down,
                                  const MoeDecodeTile *__restrict__ tiles, const int32_t *__restrict__ num_tiles,
                                  const float *__restrict__ topk_weights, float *__restrict__ acc_buf,
                                  __half *__restrict__ ys, int topk, int n, int k) {
  if ((int)blockIdx.y >= __ldg(num_tiles)) {
    return;
  }
  __shared__ float part[TILE_PAIRS][DOWN_KSPLIT][DECODE_TILE_M][PART_STRIDE];
  const MoeDecodeTile *tp = tiles + blockIdx.y;
  const uint4 td0 = __ldg(reinterpret_cast<const uint4 *>(tp));
  const int td_expert = static_cast<int>(td0.x);
  const int td_count = static_cast<int>(td0.y);
  const uint2 td1 =
      td_count > DECODE_TILE_HALF_M ? __ldg(reinterpret_cast<const uint2 *>(tp) + 2) : make_uint2(0u, 0u);
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  const int pair = warp / DOWN_KSPLIT;
  const int khalf = warp % DOWN_KSPLIT;
  const int col_tile = blockIdx.x * TILE_PAIRS + pair;
  const bool valid_col = col_tile < n / TILE_ROWS;
  const int groups = k / NVFP4_GROUP;
  const int per = groups / DOWN_KSPLIT;
  const int g0 = khalf == 0 ? 0 : per;
  const int g1 = khalf == 0 ? per : groups;
  if (valid_col) {
    const size_t row0 = (size_t)td_expert * n + col_tile * TILE_ROWS;
    const size_t off = tile_offset(row0, groups, lane);
    const int r_in = frag_row(lane);
    const int route_in = tile_route_any(td0, td1, r_in < td_count ? r_in : 0);
    const __half *xr = act + (size_t)route_in * k;
    float c[8] = {};
    if (td_count == DECODE_TILE_M) {
      grouped_down_slice<true>(c, down, off, xr, make_int2(g0, g1));
    } else {
      grouped_down_slice<false>(c, down, off, xr, make_int2(g0, g1));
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
    const size_t row0 = (size_t)td_expert * n + col_tile * TILE_ROWS;
    const float scale = __ldcs(down.global_scales + row0 + lane) * DECODED_SCALE;
    const int col = col_tile * TILE_ROWS + lane;
    for (int r = khalf; r < td_count; r += DOWN_KSPLIT) {
      const int route = tile_route_any(td0, td1, r);
      const float sum = part[pair][0][r][lane] + part[pair][1][r][lane];
      if constexpr (ATOMIC) {
        const int tok = route / topk;
        const float rw = __ldg(topk_weights + route);
        atomicAdd(acc_buf + static_cast<size_t>(tok) * n + col, rw * (sum * scale));
      } else {
        ys[static_cast<size_t>(route) * n + col] = __float2half_rn(sum * scale);
      }
    }
  }
}

// Single-kernel fused-SRAM MoE for tokens == 1: 1.0x HBM reads, register-resident act, pipelined down -> L2 atomicAdd.
__global__ void __launch_bounds__(M1_FUSED_WARPS *WARP, 1)
    nvfp4_moe_m1_fused_sram_kernel(const __half *__restrict__ x, Nvfp4Experts gate, Nvfp4Experts up,
                                   Nvfp4Experts down, const uint32_t *__restrict__ ids,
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
  const size_t row0_gu = static_cast<size_t>(local_e) * inter + inter0;
  if (active) {
    const int groups_h = hidden / NVFP4_GROUP;
    const int per = (groups_h + M1_FUSED_WARPS - 1) / M1_FUSED_WARPS;
    const int g0 = warp * per;
    const int g1 = min(groups_h, g0 + per);
    const size_t off_gu = tile_offset(row0_gu, groups_h, lane);
    const uint2 *gw = reinterpret_cast<const uint2 *>(gate.weight) + off_gu;
    const uint2 *uw = reinterpret_cast<const uint2 *>(up.weight) + off_gu;
    const uint8_t *gs = gate.scales + off_gu;
    const uint8_t *us = up.scales + off_gu;
    float cg[8] = {};
    float cu[8] = {};
    grouped_gate_up_slice<false>(cg, cu, gw, uw, gs, us, x, g0, g1);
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
      const float g_sc = __ldcs(gate.global_scales + row0_gu + lane) * DECODED_SCALE;
      const float u_sc = __ldcs(up.global_scales + row0_gu + lane) * DECODED_SCALE;
      const __half gh = __float2half_rn(g * g_sc);
      const __half uh = __float2half_rn(u * u_sc);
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
  const float rw_scale = __ldg(topk_weights + route) * DECODED_SCALE;
  const int groups_i = inter / NVFP4_GROUP;
  const int g_inter0 = inter_tile * 2;
  const uint2 *dw_base = reinterpret_cast<const uint2 *>(down.weight);
  const uint8_t *ds_base = down.scales;

  const int col0_init = warp * TILE_ROWS;
  const size_t row0_init = static_cast<size_t>(local_e) * hidden + col0_init;
  const size_t off_init = tile_offset(row0_init, groups_i, lane) + static_cast<size_t>(g_inter0) * WARP;
  uint2 w0_cur = __ldcs(dw_base + off_init);
  uint2 w1_cur = __ldcs(dw_base + off_init + WARP);
  unsigned int s0_cur = ldcs_u8(ds_base + off_init);
  unsigned int s1_cur = ldcs_u8(ds_base + off_init + WARP);
  float sc_cur = __ldcs(down.global_scales + row0_init + lane) * rw_scale;

  for (int col_tile = warp; col_tile < col_tiles; col_tile += M1_FUSED_WARPS) {
    const int next_ct = col_tile + M1_FUSED_WARPS;
    uint2 w0_next = w0_cur;
    uint2 w1_next = w1_cur;
    unsigned int s0_next = s0_cur;
    unsigned int s1_next = s1_cur;
    float sc_next = sc_cur;
    if (next_ct < col_tiles) {
      const int col0_n = next_ct * TILE_ROWS;
      const size_t row0_n = static_cast<size_t>(local_e) * hidden + col0_n;
      const size_t off_n = tile_offset(row0_n, groups_i, lane) + static_cast<size_t>(g_inter0) * WARP;
      w0_next = __ldcs(dw_base + off_n);
      w1_next = __ldcs(dw_base + off_n + WARP);
      s0_next = ldcs_u8(ds_base + off_n);
      s1_next = ldcs_u8(ds_base + off_n + WARP);
      sc_next = __ldcs(down.global_scales + row0_n + lane) * rw_scale;
    }
    float c[8] = {};
    mma_group(c, w0_cur, s0_cur, a01_0, a23_0);
    mma_group(c, w1_cur, s1_cur, a01_1, a23_1);
    store_row0(part.phase_b[warp], c, lane);
    __syncwarp();
    atomicAdd(acc_buf + col_tile * TILE_ROWS + lane, part.phase_b[warp][lane] * sc_cur);
    __syncwarp();
    w0_cur = w0_next;
    w1_cur = w1_next;
    s0_cur = s0_next;
    s1_cur = s1_next;
    sc_cur = sc_next;
  }
}

// High-occupancy self-zeroing finalize: reads L2-hot acc_buf, adds gated shared_out, writes F16 out, zeroes acc_buf.
__global__ void __launch_bounds__(FINALIZE_THREADS)
    nvfp4_moe_decode_finalize_kernel(float *__restrict__ acc_buf, const __half *__restrict__ shared_out,
                                     const float *__restrict__ shared_gate, __half *__restrict__ out, int tokens,
                                     int hidden) {
  const int tok = static_cast<int>(blockIdx.y);
  const int col = static_cast<int>(blockIdx.x) * FINALIZE_COLS + static_cast<int>(threadIdx.x) * FINALIZE_VEC;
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

// SM70 PTX prefill fusion: EP-filtered tile dispatch, double-buffered mma.m8n8k4 W13+SwiGLU with smem_idx17,
// L2-resident FP32 W2 slice accumulation, and streaming st.global.cs.v4.f32 zeroing Finalize with shared expert.

template <int WARPS_M, int WARPS_N>
struct PtxPrefillStage {
  static constexpr int WARPS = WARPS_M * WARPS_N;
  static constexpr int THREADS = WARPS * WARP;
  static constexpr int ROWS = WARPS_M * PTX_WARP_M_ROWS;
  static constexpr int COLS = WARPS_N * TILE_ROWS;
  static constexpr int STAGE_VEC4S = smem_stage_vec4s(ROWS);
  static constexpr int TOTAL_A_VECS = ROWS * PTX_ROW_VECS;
  static constexpr int STAGE_BYTES = 2 * STAGE_VEC4S * static_cast<int>(sizeof(uint4));
  static constexpr int OUT_HALF_LD = COLS + SMEM_PAD;
  static constexpr int OUT_HALF_BYTES = ROWS * OUT_HALF_LD * static_cast<int>(sizeof(__half));
  static constexpr int OUT_ROW_VECS = COLS / HALVES_PER_VEC;
  static constexpr int W13_UNION_VEC4S = ((STAGE_BYTES >= OUT_HALF_BYTES ? STAGE_BYTES : OUT_HALF_BYTES) + 15) / 16;
  static constexpr int W13_MIN_CTA =
      (WARPS_M == 2) ? ((WARPS_N == PTX_W13_WIDE_WARPS_N) ? PTX_W13_MIN_CTA_M64_WIDE : PTX_W13_MIN_CTA_M64)
                     : ((WARPS_N == PTX_W13_WIDE_WARPS_N) ? PTX_W13_MIN_CTA_WIDE : PTX_W13_MIN_CTA_STD);
  static_assert(TOTAL_A_VECS <= THREADS, "one uint4 load per thread");
};

template <int WARPS_M, int WARPS_N>
struct PtxW2Stage {
  static constexpr int WARPS = WARPS_M * WARPS_N;
  static constexpr int THREADS = WARPS * WARP;
  static constexpr int ROWS = WARPS_M * PTX_W2_WARP_M_ROWS;
  static constexpr int COLS = WARPS_N * TILE_ROWS;
  static constexpr int STAGE_VEC4S = smem_stage_vec4s(ROWS);
  static constexpr int TOTAL_A_VECS = ROWS * PTX_ROW_VECS;
  static constexpr int A_VECS_PER_THREAD = (TOTAL_A_VECS + THREADS - 1) / THREADS;
  static constexpr int STAGE_BYTES = 2 * STAGE_VEC4S * static_cast<int>(sizeof(uint4));
  static constexpr int OUT_HALF_LD = COLS + SMEM_PAD;
  static constexpr int OUT_HALF_BYTES = ROWS * OUT_HALF_LD * static_cast<int>(sizeof(__half));
  static constexpr int W2_UNION_VEC4S = ((STAGE_BYTES >= OUT_HALF_BYTES ? STAGE_BYTES : OUT_HALF_BYTES) + 15) / 16;
  static constexpr int PRELOAD_MIN_CTA =
      (WARPS_M == PTX_W2_WARPS_M_M64) ? PTX_W2_PRELOAD_MIN_CTA_M64 : PTX_W2_PRELOAD_MIN_CTA_M32;
  static constexpr int STREAM_MIN_CTA =
      (WARPS_M == PTX_W2_WARPS_M_M64) ? PTX_W2_STREAM_MIN_CTA_M64 : PTX_W2_STREAM_MIN_CTA_M32;
};

__global__ void __launch_bounds__(PTX_DISPATCH_THREADS)
    nvfp4_prefill_count_kernel(const uint32_t *__restrict__ ids, int routes, int expert_base, int local_experts,
                               int32_t *__restrict__ expert_counts) {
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
    nvfp4_prefill_plan_tiles_kernel(int32_t *__restrict__ expert_counts, int32_t *__restrict__ expert_bounds,
                                    int32_t *__restrict__ tile_expert, int32_t *__restrict__ tile_m_start,
                                    int32_t *__restrict__ tile_m_count, int32_t *__restrict__ num_tiles,
                                    int local_experts, int block_m) {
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
    nvfp4_prefill_scatter_kernel(const uint32_t *__restrict__ ids, int routes, int expert_base, int local_experts,
                                 int32_t *__restrict__ write_cursor, int32_t *__restrict__ sorted_routes,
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
    nvfp4_shared_gate_kernel(const __half2 *__restrict__ x, const __half2 *__restrict__ gate_weight,
                             float *__restrict__ shared_gate, int cols2) {
  __shared__ float partial[ROUTE_SUM_THREADS / WARP];
  const int t = blockIdx.x;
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
__global__ void __launch_bounds__(PtxPrefillStage<WARPS_M, WARPS_N>::THREADS,
                                  PtxPrefillStage<WARPS_M, WARPS_N>::W13_MIN_CTA)
    nvfp4_moe_w13_swiglu_ptx_kernel(const __half *__restrict__ x, Nvfp4Experts gate, Nvfp4Experts up,
                                    const int32_t *__restrict__ sorted_routes,
                                    const int32_t *__restrict__ tile_expert,
                                    const int32_t *__restrict__ tile_m_start,
                                    const int32_t *__restrict__ tile_m_count,
                                    const int32_t *__restrict__ num_tiles, __half *__restrict__ act, int tile_base,
                                    int topk, int hidden, int inter) {
  using S = PtxPrefillStage<WARPS_M, WARPS_N>;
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
  const int warp_m = (WARPS_M == 1) ? 0 : (warp / WARPS_N);
  const int warp_n = (WARPS_M == 1) ? warp : (warp % WARPS_N);
  const int m0 = warp_m * PTX_WARP_M_ROWS;
  const int rem_m = m_count - m0;
  const int blocks =
      rem_m <= 0 ? 0 : (rem_m < PTX_WARP_M_ROWS ? (rem_m + PTX_ROW_BLOCK - 1) / PTX_ROW_BLOCK : PTX_WARP_ROW_BLOCKS);
  const int n0 = static_cast<int>(blockIdx.x) * S::COLS;
  const int col0 = n0 + warp_n * TILE_ROWS;
  const bool live = (blocks > 0) && (col0 < inter);

  const bool loads_a = (tid < S::TOTAL_A_VECS);
  const int a_row = tid / PTX_ROW_VECS;
  const int a_slot4 = tid & (PTX_ROW_VECS - 1);
  const int a_tok = (loads_a && a_row < m_count) ? (__ldg(sorted_routes + m_start + a_row) / topk) : -1;

  const int groups32 = hidden / PTX_K_STEP;
  const int groups16 = groups32 * 2;
  const size_t row0 = static_cast<size_t>(expert) * inter + static_cast<size_t>(live ? col0 : 0);
  uint32_t off_g = static_cast<uint32_t>(tile_offset(row0, groups16, lane));

  float cg[PTX_WARP_ROW_BLOCKS][8];
  float cu[PTX_WARP_ROW_BLOCKS][8];
#pragma unroll
  for (int r = 0; r < PTX_WARP_ROW_BLOCKS; ++r) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      cg[r][i] = 0.0f;
      cu[r][i] = 0.0f;
    }
  }

  uint4 a_reg = make_uint4(0u, 0u, 0u, 0u);
  if (loads_a) {
    if (a_tok >= 0) {
      a_reg = __ldg(reinterpret_cast<const uint4 *>(x + static_cast<size_t>(a_tok) * hidden + a_slot4 * HALVES_PER_VEC));
    }
    sh_raw[smem_idx17(a_row, a_slot4)] = a_reg;
  }

  uint2 pg = make_uint2(0u, 0u);
  uint2 pu = make_uint2(0u, 0u);
  unsigned int sg = 0u;
  unsigned int su = 0u;
  if (live) {
    // Sorted tiles of the same expert run concurrently across SMs, so __ldg shares active K-slices in L2.
    pg = __ldg(reinterpret_cast<const uint2 *>(gate.weight) + off_g);
    pu = __ldg(reinterpret_cast<const uint2 *>(up.weight) + off_g);
    sg = __ldg(gate.scales + off_g);
    su = __ldg(up.scales + off_g);
  }
  __syncthreads();

  const int a_lane_row = mma884_a_row(lane);
  for (int ch = 0; ch < groups32; ++ch) {
    const uint4 *stage_cur = sh_raw + (ch & 1) * S::STAGE_VEC4S;
    const bool has_next = (ch + 1 < groups32);
    if (has_next && loads_a) {
      a_reg = (a_tok >= 0) ? __ldg(reinterpret_cast<const uint4 *>(
                                 x + static_cast<size_t>(a_tok) * hidden + (ch + 1) * PTX_K_STEP +
                                 a_slot4 * HALVES_PER_VEC))
                           : make_uint4(0u, 0u, 0u, 0u);
    }
    if (live) {
#pragma unroll 1
      for (int gq = 0; gq < 2; ++gq) {
        const int g = 2 * ch + gq;
        __half2 dg[8];
        __half2 du[8];
        const __half2 sg_h = group_scale(sg);
        const __half2 su_h = group_scale(su);
        decode8(pg.x, sg_h, dg);
        decode8(pg.y, sg_h, dg + 4);
        decode8(pu.x, su_h, du);
        decode8(pu.y, su_h, du + 4);
        off_g += WARP;
        if (g + 1 < groups16) {
          pg = __ldg(reinterpret_cast<const uint2 *>(gate.weight) + off_g);
          pu = __ldg(reinterpret_cast<const uint2 *>(up.weight) + off_g);
          sg = __ldg(gate.scales + off_g);
          su = __ldg(up.scales + off_g);
        }
        const int s0 = gq * 2;
        const int s1 = s0 + 1;
#pragma unroll
        for (int r = 0; r < PTX_WARP_ROW_BLOCKS; ++r) {
          if (r < blocks) {
            const int row = m0 + r * PTX_ROW_BLOCK + a_lane_row;
            const uint4 a01 = stage_cur[smem_idx17(row, s0)];
            const uint4 a23 = stage_cur[smem_idx17(row, s1)];
            mma_decoded_b(cg[r], a01, a23, dg);
            mma_decoded_b(cu[r], a01, a23, du);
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

  float rs_g[4] = {};
  float rs_u[4] = {};
  if (live) {
    load_lane_global_scales(rs_g, gate.global_scales, row0, lane);
    load_lane_global_scales(rs_u, up.global_scales, row0, lane);
  }
  __syncthreads();

  __half *sh_out = reinterpret_cast<__half *>(sh_raw);
  if (live) {
    const int warp_col_base = warp_n * TILE_ROWS;
#pragma unroll
    for (int r = 0; r < PTX_WARP_ROW_BLOCKS; ++r) {
      if (r < blocks) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int row_in_tile = m0 + r * PTX_ROW_BLOCK + mma884_c_row(lane, i);
          if (row_in_tile < m_count) {
            const int sc_idx = mma884_scale_slot(i);
            const __half gh = __float2half_rn(__fmul_rn(cg[r][i], rs_g[sc_idx]));
            const __half uh = __float2half_rn(__fmul_rn(cu[r][i], rs_u[sc_idx]));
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

template <int WARPS_M, int WARPS_N>
__global__ void __launch_bounds__(PtxW2Stage<WARPS_M, WARPS_N>::THREADS,
                                  PtxW2Stage<WARPS_M, WARPS_N>::PRELOAD_MIN_CTA)
    nvfp4_moe_w2_preload_ptx_kernel(const __half *__restrict__ act, Nvfp4Experts down,
                                    const float *__restrict__ topk_weights,
                                    const int32_t *__restrict__ sorted_routes,
                                    const int32_t *__restrict__ tile_expert,
                                    const int32_t *__restrict__ tile_m_start,
                                    const int32_t *__restrict__ tile_m_count,
                                    const int32_t *__restrict__ num_tiles, __half *__restrict__ sorted_out,
                                    int pass_stride_cols, int hidden, int inter, int pass_col_base,
                                    int pass_col_count) {
  using S = PtxW2Stage<WARPS_M, WARPS_N>;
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
  const int m0 = warp_m * PTX_W2_WARP_M_ROWS;
  const int rem_m = m_count - m0;
  const int blocks = rem_m <= 0
                         ? 0
                         : (rem_m < PTX_W2_WARP_M_ROWS ? (rem_m + PTX_ROW_BLOCK - 1) / PTX_ROW_BLOCK
                                                       : PTX_W2_WARP_ROW_BLOCKS);
  const int slice_idx = static_cast<int>(blockIdx.y);
  const int slice_col_base = slice_idx * S::COLS;
  const int local_col0 = slice_col_base + warp_n * TILE_ROWS;
  const int global_col0 = pass_col_base + local_col0;
  const bool live = (blocks > 0) && (local_col0 < pass_col_count) && (global_col0 < hidden);

  for (int r = tid; r < S::ROWS; r += S::THREADS) {
    s_rw[r] = (r < m_count) ? __ldg(topk_weights + __ldg(sorted_routes + m_start + r)) : 0.0f;
  }

  const int act_row_vecs = inter / HALVES_PER_VEC;
  // Odd uint4 stride makes all 8 mma.m8n8k4 rows hit disjoint 4-bank slices (0 LDS.128 conflicts).
  const int act_ld_vecs = act_row_vecs | 1;
  const int pad_rows = ((m_count + PTX_ROW_BLOCK - 1) / PTX_ROW_BLOCK) * PTX_ROW_BLOCK;
  for (int row = warp; row < pad_rows; row += S::WARPS) {
    uint4 *dst = sh_dyn + row * act_ld_vecs;
    if (row < m_count) {
      const uint4 *src = reinterpret_cast<const uint4 *>(act + static_cast<size_t>(m_start + row) * inter);
      for (int vc = lane; vc < act_row_vecs; vc += WARP) {
        dst[vc] = __ldg(src + vc);
      }
    } else {
      for (int vc = lane; vc < act_row_vecs; vc += WARP) {
        dst[vc] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }

  const int groups16 = inter / NVFP4_GROUP;
  const size_t row0 = static_cast<size_t>(expert) * hidden + static_cast<size_t>(live ? global_col0 : 0);
  const size_t off = tile_offset(row0, groups16, lane);
  const uint2 *wp = reinterpret_cast<const uint2 *>(down.weight) + off;
  const uint8_t *sp = down.scales + off;

  float c[PTX_W2_WARP_ROW_BLOCKS][8];
#pragma unroll
  for (int r = 0; r < PTX_W2_WARP_ROW_BLOCKS; ++r) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      c[r][i] = 0.0f;
    }
  }

  uint2 p = make_uint2(0u, 0u);
  unsigned int sc = 0u;
  if (live) {
    p = __ldg(wp);
    sc = __ldg(sp);
  }
  __syncthreads();

  if (live) {
    const int row_step = PTX_ROW_BLOCK * act_ld_vecs;
    const uint4 *sh_a_base = sh_dyn + (m0 + mma884_a_row(lane)) * act_ld_vecs;
#pragma unroll 1
    for (int g = 0; g < groups16; ++g) {
      __half2 d[8];
      const __half2 sc_h = group_scale(sc);
      decode8(p.x, sc_h, d);
      decode8(p.y, sc_h, d + 4);
      if (g + 1 < groups16) {
        p = __ldg(wp + (g + 1) * WARP);
        sc = __ldg(sp + (g + 1) * WARP);
      }
      const uint4 *ar = sh_a_base + g * 2;
#pragma unroll
      for (int r = 0; r < PTX_W2_WARP_ROW_BLOCKS; ++r) {
        if (r < blocks) {
          const uint4 a01 = ar[r * row_step];
          const uint4 a23 = ar[r * row_step + 1];
          mma_decoded_b(c[r], a01, a23, d);
        }
      }
    }
  }

  float rs[4] = {};
  if (live) {
    load_lane_global_scales(rs, down.global_scales, row0, lane);
  }

  __syncthreads();
  __half *sh_h = reinterpret_cast<__half *>(sh_dyn);
  if (live) {
    const int warp_col_base = warp_n * TILE_ROWS;
#pragma unroll
    for (int r = 0; r < PTX_W2_WARP_ROW_BLOCKS; ++r) {
      if (r < blocks) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int row_in_tile = m0 + r * PTX_ROW_BLOCK + mma884_c_row(lane, i);
          if (row_in_tile < m_count) {
            const int sc_idx = mma884_scale_slot(i);
            const float val = __fmul_rn(__fmul_rn(c[r][i], rs[sc_idx]), s_rw[row_in_tile]);
            sh_h[row_in_tile * S::OUT_HALF_LD + warp_col_base + mma884_c_col(lane, i)] = __float2half_rn(val);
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
      __half *dst = sorted_out + static_cast<size_t>(m_start + row) * pass_stride_cols + slice_col_base + c8;
      const uint4 v = *reinterpret_cast<const uint4 *>(sh_h + row * S::OUT_HALF_LD + c8);
      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                   :
                   : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                   : "memory");
    }
  } else if (valid_cols >= PTX_FLOATS_PER_VEC) {
    for (int row = warp; row < m_count; row += S::WARPS) {
      __half *dst = sorted_out + static_cast<size_t>(m_start + row) * pass_stride_cols + slice_col_base + c8;
      *reinterpret_cast<uint2 *>(dst) = *reinterpret_cast<const uint2 *>(sh_h + row * S::OUT_HALF_LD + c8);
    }
  }
}

template <int WARPS_M, int WARPS_N>
__global__ void __launch_bounds__(PtxW2Stage<WARPS_M, WARPS_N>::THREADS,
                                  PtxW2Stage<WARPS_M, WARPS_N>::STREAM_MIN_CTA)
    nvfp4_moe_w2_slice_ptx_kernel(const __half *__restrict__ act, Nvfp4Experts down,
                                  const float *__restrict__ topk_weights,
                                  const int32_t *__restrict__ sorted_routes,
                                  const int32_t *__restrict__ tile_expert,
                                  const int32_t *__restrict__ tile_m_start,
                                  const int32_t *__restrict__ tile_m_count,
                                  const int32_t *__restrict__ num_tiles, __half *__restrict__ sorted_out,
                                  int pass_stride_cols, int hidden, int inter, int pass_col_base,
                                  int pass_col_count) {
  using S = PtxW2Stage<WARPS_M, WARPS_N>;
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
  const int m0 = warp_m * PTX_W2_WARP_M_ROWS;
  const int rem_m = m_count - m0;
  const int blocks = rem_m <= 0
                         ? 0
                         : (rem_m < PTX_W2_WARP_M_ROWS ? (rem_m + PTX_ROW_BLOCK - 1) / PTX_ROW_BLOCK
                                                       : PTX_W2_WARP_ROW_BLOCKS);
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
  const size_t row0 = static_cast<size_t>(expert) * hidden + static_cast<size_t>(live ? global_col0 : 0);
  const size_t off = tile_offset(row0, groups16, lane);
  const uint2 *wp = reinterpret_cast<const uint2 *>(down.weight) + off;
  const uint8_t *sp = down.scales + off;

  float c[PTX_W2_WARP_ROW_BLOCKS][8];
#pragma unroll
  for (int r = 0; r < PTX_W2_WARP_ROW_BLOCKS; ++r) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      c[r][i] = 0.0f;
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
                            act + static_cast<size_t>(m_start + a_row) * inter + a_slot4 * HALVES_PER_VEC))
                      : make_uint4(0u, 0u, 0u, 0u);
      sh_raw[smem_idx17(a_row, a_slot4)] = a_reg[ai];
    }
  }

  uint2 p0 = make_uint2(0u, 0u);
  uint2 p1 = make_uint2(0u, 0u);
  unsigned int sc_pair = 0u;
  if (live) {
    p0 = __ldg(wp);
    p1 = __ldg(wp + WARP);
    sc_pair = static_cast<unsigned int>(__ldg(sp)) | (static_cast<unsigned int>(__ldg(sp + WARP)) << 8);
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
                          ? __ldg(reinterpret_cast<const uint4 *>(act + static_cast<size_t>(m_start + a_row) * inter +
                                                                  (ch + 1) * PTX_K_STEP + a_slot4 * HALVES_PER_VEC))
                          : make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    if (live) {
      __half2 d[8];
      const __half2 sc0 = group_scale(sc_pair & 0xffu);
      decode8(p0.x, sc0, d);
      decode8(p0.y, sc0, d + 4);
      if (has_next) {
        p0 = __ldg(wp + (2 * ch + 2) * WARP);
      }
#pragma unroll
      for (int r = 0; r < PTX_W2_WARP_ROW_BLOCKS; ++r) {
        if (r < blocks) {
          const int row = m0 + r * PTX_ROW_BLOCK + a_lane_row;
          const uint4 a01 = stage_cur[smem_idx17(row, 0)];
          const uint4 a23 = stage_cur[smem_idx17(row, 1)];
          mma_decoded_b(c[r], a01, a23, d);
        }
      }

      const __half2 sc1 = group_scale(sc_pair >> 8);
      decode8(p1.x, sc1, d);
      decode8(p1.y, sc1, d + 4);
      if (has_next) {
        p1 = __ldg(wp + (2 * ch + 3) * WARP);
        sc_pair = static_cast<unsigned int>(__ldg(sp + (2 * ch + 2) * WARP)) |
                  (static_cast<unsigned int>(__ldg(sp + (2 * ch + 3) * WARP)) << 8);
      }
#pragma unroll
      for (int r = 0; r < PTX_W2_WARP_ROW_BLOCKS; ++r) {
        if (r < blocks) {
          const int row = m0 + r * PTX_ROW_BLOCK + a_lane_row;
          const uint4 a01 = stage_cur[smem_idx17(row, 2)];
          const uint4 a23 = stage_cur[smem_idx17(row, 3)];
          mma_decoded_b(c[r], a01, a23, d);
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

  float rs[4] = {};
  if (live) {
    load_lane_global_scales(rs, down.global_scales, row0, lane);
  }

  __syncthreads();
  __half *sh_h = reinterpret_cast<__half *>(sh_raw);
  if (live) {
    const int warp_col_base = warp_n * TILE_ROWS;
#pragma unroll
    for (int r = 0; r < PTX_W2_WARP_ROW_BLOCKS; ++r) {
      if (r < blocks) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int row_in_tile = m0 + r * PTX_ROW_BLOCK + mma884_c_row(lane, i);
          if (row_in_tile < m_count) {
            const int sc_idx = mma884_scale_slot(i);
            const float val = __fmul_rn(__fmul_rn(c[r][i], rs[sc_idx]), s_rw[row_in_tile]);
            sh_h[row_in_tile * S::OUT_HALF_LD + warp_col_base + mma884_c_col(lane, i)] = __float2half_rn(val);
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
      __half *dst = sorted_out + static_cast<size_t>(m_start + row) * pass_stride_cols + slice_col_base + c8;
      const uint4 v = *reinterpret_cast<const uint4 *>(sh_h + row * S::OUT_HALF_LD + c8);
      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                   :
                   : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                   : "memory");
    }
  } else if (valid_cols >= PTX_FLOATS_PER_VEC) {
    for (int row = warp; row < m_count; row += S::WARPS) {
      __half *dst = sorted_out + static_cast<size_t>(m_start + row) * pass_stride_cols + slice_col_base + c8;
      *reinterpret_cast<uint2 *>(dst) = *reinterpret_cast<const uint2 *>(sh_h + row * S::OUT_HALF_LD + c8);
    }
  }
}

__global__ void __launch_bounds__(PTX_UNPERM_THREADS)
    nvfp4_moe_unpermute_sum_kernel(const __half *__restrict__ sorted_out, const int32_t *__restrict__ route_pos,
                                   const __half *__restrict__ shared_out, const float *__restrict__ shared_gate,
                                   __half *__restrict__ out, int tokens, int topk, int hidden, int col_base,
                                   int out_cols, int band_col_off, int pass_col_count, int pass_stride_cols,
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
      const uint2 raw =
          __ldg(reinterpret_cast<const uint2 *>(sorted_out + static_cast<size_t>(pos) * pass_stride_cols + pass_c));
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
    const uint2 sraw = __ldg(reinterpret_cast<const uint2 *>(shared_out + static_cast<size_t>(tok) * hidden + global_c));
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
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, PTX_W2_SMEM_CARVEOUT_MAX) ==
      cudaSuccess) {
    configured_mask.fetch_or(bit, std::memory_order_relaxed);
  }
}

}  // namespace

struct Nvfp4MoeDecodeArgs {
  const void *x;
  const uint8_t *weight[3];
  const uint8_t *scales[3];
  const float *global_scales[3];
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

struct Nvfp4MoePrefillArgs {
  const void *x;
  const uint8_t *weight[3];
  const uint8_t *scales[3];
  const float *global_scales[3];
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
  const int active = min(routes, experts);
  return active + (routes - active) / DECODE_TILE_M;
}

static bool use_atomic_grouped_down(const Nvfp4MoeDecodeArgs &a) {
  return a.tokens <= DOWN_ATOMIC_MAX_TOKENS && a.acc_buf != nullptr && a.hidden % FINALIZE_VEC == 0;
}

static bool use_grouped_decode(const Nvfp4MoeDecodeArgs &a) {
  return a.tokens > 1 && a.tokens * a.topk <= MAX_DECODE_ROUTES && a.experts > 0 && a.experts <= MAX_DECODE_EXPERTS &&
         a.tiles != nullptr && a.num_tiles != nullptr &&
         (use_atomic_grouped_down(a) || (a.ys != nullptr && a.hidden % 2 == 0));
}

static cudaError_t launch_grouped_moe_gate_up(const Nvfp4MoeDecodeArgs &a, cudaStream_t stream) {
  const Nvfp4Experts gate = {a.weight[0], a.scales[0], a.global_scales[0]};
  const Nvfp4Experts up = {a.weight[1], a.scales[1], a.global_scales[1]};
  const __half *x = static_cast<const __half *>(a.x);
  const MoeDecodeTile *tiles = static_cast<const MoeDecodeTile *>(a.tiles);
  __half *act = static_cast<__half *>(a.act);
  const int routes = a.tokens * a.topk;
  const int max_t = max_decode_tiles(routes, a.experts);
  const int n_blocks = a.inter / TILE_ROWS;
  const dim3 grid(n_blocks, max_t);
  const int cap = routes > GROUPED_HEAVY_ROUTES
                      ? GROUPED_MAX_SPLIT_HEAVY
                      : (n_blocks * max_t <= GROUPED_SMALL_GRID_MAX_BLOCKS ? GROUPED_MAX_SPLIT_SMALL
                                                                           : GROUPED_MAX_SPLIT_LIGHT);
  const int split = min(m1_split(a.hidden / NVFP4_GROUP), cap);
  switch (split) {
#define V100_GROUPED_GATE_UP_CASE(S)                                                                                \
  case S:                                                                                                           \
    nvfp4_moe_grouped_gate_up_kernel<S><<<grid, S * WARP, 0, stream>>>(x, gate, up, tiles, a.num_tiles, act,        \
                                                                        a.topk, a.inter, a.hidden);                 \
    break;
    V100_GROUPED_GU_SPLITS(V100_GROUPED_GATE_UP_CASE)
#undef V100_GROUPED_GATE_UP_CASE
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

static cudaError_t launch_grouped_moe_down(const Nvfp4MoeDecodeArgs &a, const Nvfp4Experts &down,
                                           const MoeDecodeTile *tiles, int routes, bool use_atomic,
                                           cudaStream_t stream) {
  const int col_tiles = a.hidden / TILE_ROWS;
  const int max_t = max_decode_tiles(routes, a.experts);
  const __half *act = static_cast<const __half *>(a.act);
  __half *ys = static_cast<__half *>(a.ys);
  if (use_atomic && a.inter <= DOWN_ATOMIC_MAX_INTER) {
    const dim3 grid((col_tiles + DOWN_ATOMIC_WARPS - 1) / DOWN_ATOMIC_WARPS, max_t);
    nvfp4_moe_grouped_down_atomic_kernel<<<grid, DOWN_ATOMIC_WARPS * WARP, 0, stream>>>(
        act, down, tiles, a.num_tiles, a.topk_weights, a.acc_buf, a.topk, a.hidden, a.inter);
    return cudaGetLastError();
  }
  if (col_tiles >= DOWN_GROUPED_WIDE_COL_TILES) {
    const dim3 grid((col_tiles + DOWN_GROUPED_PAIRS_WIDE - 1) / DOWN_GROUPED_PAIRS_WIDE, max_t);
    const int threads = DOWN_GROUPED_PAIRS_WIDE * DOWN_KSPLIT * WARP;
    if (use_atomic) {
      nvfp4_moe_grouped_down_kernel<DOWN_GROUPED_PAIRS_WIDE, true><<<grid, threads, 0, stream>>>(
          act, down, tiles, a.num_tiles, a.topk_weights, a.acc_buf, nullptr, a.topk, a.hidden, a.inter);
    } else {
      nvfp4_moe_grouped_down_kernel<DOWN_GROUPED_PAIRS_WIDE, false><<<grid, threads, 0, stream>>>(
          act, down, tiles, a.num_tiles, a.topk_weights, nullptr, ys, a.topk, a.hidden, a.inter);
    }
  } else {
    const dim3 grid((col_tiles + DOWN_GROUPED_PAIRS_NARROW - 1) / DOWN_GROUPED_PAIRS_NARROW, max_t);
    const int threads = DOWN_GROUPED_PAIRS_NARROW * DOWN_KSPLIT * WARP;
    if (use_atomic) {
      nvfp4_moe_grouped_down_kernel<DOWN_GROUPED_PAIRS_NARROW, true><<<grid, threads, 0, stream>>>(
          act, down, tiles, a.num_tiles, a.topk_weights, a.acc_buf, nullptr, a.topk, a.hidden, a.inter);
    } else {
      nvfp4_moe_grouped_down_kernel<DOWN_GROUPED_PAIRS_NARROW, false><<<grid, threads, 0, stream>>>(
          act, down, tiles, a.num_tiles, a.topk_weights, nullptr, ys, a.topk, a.hidden, a.inter);
    }
  }
  return cudaGetLastError();
}

static cudaError_t launch_moe_gate_up(const Nvfp4MoeDecodeArgs &a, cudaStream_t stream) {
  const Nvfp4Experts gate = {a.weight[0], a.scales[0], a.global_scales[0]};
  const Nvfp4Experts up = {a.weight[1], a.scales[1], a.global_scales[1]};
  const __half *x = static_cast<const __half *>(a.x);
  const __half *shared_gate_weight = static_cast<const __half *>(a.shared_gate_weight);
  float *shared_gate = static_cast<float *>(a.shared_gate);
  __half *act = static_cast<__half *>(a.act);
  const dim3 grid(a.inter / TILE_ROWS, a.tokens * a.topk);
  const int split = m1_split(a.hidden / NVFP4_GROUP);
  if (split == M1_MAX_SPLIT && gate_up_pairs(grid.x * grid.y, V100_DEFAULT_SMS)) {
    nvfp4_moe_gate_up_kernel<M1_MAX_SPLIT, GATE_UP_PAIR_SLICES>
        <<<grid, M1_MAX_SPLIT / GATE_UP_PAIR_SLICES * WARP, 0, stream>>>(x, gate, up, a.ids, shared_gate_weight,
                                                                          shared_gate, act, a.topk, a.inter, a.hidden,
                                                                          a.expert_base, a.experts);
    return cudaGetLastError();
  }
  switch (split) {
#define V100_GATE_UP_CASE(S)                                                                                       \
  case S:                                                                                                          \
    nvfp4_moe_gate_up_kernel<S, 1><<<grid, S * WARP, 0, stream>>>(x, gate, up, a.ids, shared_gate_weight,          \
                                                                   shared_gate, act, a.topk, a.inter, a.hidden,    \
                                                                   a.expert_base, a.experts);                      \
    break;
    V100_M1_SPLITS(V100_GATE_UP_CASE)
#undef V100_GATE_UP_CASE
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

// Row-major experts (weight [rows, k / 2], e4m3 scales [rows, k / 16]) into the lane-major layout of the kernels
// here; rows a multiple of 32 and k of 16.
extern "C" int32_t mistralrs_v100_nvfp4_lane_major(const uint8_t *weight,
                                                   const uint8_t *scales,
                                                   uint8_t *weight_out,
                                                   uint8_t *scales_out, int64_t rows,
                                                   int32_t k, cudaStream_t stream) {
  if (rows % TILE_ROWS != 0 || k % NVFP4_GROUP != 0) {
    return cudaErrorInvalidValue;
  }
  const size_t bytes = (size_t)rows * k / VALUES_PER_BYTE;
  const size_t count = (size_t)rows * k / NVFP4_GROUP;
  lane_major_weights_kernel<<<(unsigned)((bytes + PACK_THREADS - 1) / PACK_THREADS),
                              PACK_THREADS, 0, stream>>>(weight, weight_out, bytes, k);
  lane_major_scales_kernel<<<(unsigned)((count + PACK_THREADS - 1) / PACK_THREADS),
                             PACK_THREADS, 0, stream>>>(scales, scales_out, count, k);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_nvfp4_moe_gemv(
    const void *x, int32_t x_per_route, const uint8_t *weight,
    const uint8_t *scales, const float *global_scales, const uint32_t *ids,
    void *out, int32_t routes, int32_t topk, int32_t n, int32_t k,
    cudaStream_t stream) {
  if (n % TILE_ROWS != 0 || k % NVFP4_GROUP != 0) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid(n / TILE_ROWS, routes);
  const Nvfp4Experts w = {weight, scales, global_scales};
  switch (m1_split(k / NVFP4_GROUP)) {
#define V100_M1_CASE(S)                                                         \
  case S:                                                                       \
    nvfp4_moe_m1_kernel<S><<<grid, S * WARP, 0, stream>>>(                      \
        static_cast<const __half *>(x), x_per_route, w, ids,                    \
        static_cast<__half *>(out), topk, n, k);                                \
    break;
    V100_M1_SPLITS(V100_M1_CASE)
#undef V100_M1_CASE
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

// tile_offsets: scratch of num_experts + 1 i32.
extern "C" int32_t mistralrs_v100_nvfp4_moe_gemm(
    const void *x, int32_t x_per_route, const uint8_t *weight,
    const uint8_t *scales, const float *global_scales,
    const int32_t *expert_bounds, const int32_t *sorted_routes,
    int32_t *tile_offsets, void *out, int32_t routes, int32_t num_experts,
    int32_t topk, int32_t n, int32_t k, cudaStream_t stream) {
  GroupedGemm a = {};
  a.x = static_cast<const __half *>(x);
  a.x_per_route = x_per_route;
  a.w = {weight, scales, global_scales};
  a.expert_bounds = expert_bounds;
  a.sorted_routes = sorted_routes;
  a.tile_offsets = tile_offsets;
  a.out = static_cast<__half *>(out);
  a.num_experts = num_experts;
  a.topk = topk;
  a.n = n;
  a.k = k;
  return dispatch_gemm<false>(a, routes, stream);
}

// silu(x W_gate^T) * (x W_up^T) per route into out [routes, n]; x has one row per token.
extern "C" int32_t mistralrs_v100_nvfp4_moe_gate_up_gemm(
    const void *x, const uint8_t *gate_weight, const uint8_t *gate_scales,
    const float *gate_global, const uint8_t *up_weight, const uint8_t *up_scales,
    const float *up_global, const int32_t *expert_bounds,
    const int32_t *sorted_routes, int32_t *tile_offsets, void *out,
    int32_t routes, int32_t num_experts, int32_t topk, int32_t n, int32_t k,
    cudaStream_t stream) {
  GroupedGemm a = {};
  a.x = static_cast<const __half *>(x);
  a.x_per_route = 0;
  a.w = {gate_weight, gate_scales, gate_global};
  a.up = {up_weight, up_scales, up_global};
  a.expert_bounds = expert_bounds;
  a.sorted_routes = sorted_routes;
  a.tile_offsets = tile_offsets;
  a.out = static_cast<__half *>(out);
  a.num_experts = num_experts;
  a.topk = topk;
  a.n = n;
  a.k = k;
  return dispatch_gemm<true>(a, routes, stream);
}

extern "C" bool mistralrs_v100_nvfp4_moe_decode_supported(int32_t topk,
                                                          int32_t hidden,
                                                          int32_t inter) {
  return hidden % TILE_ROWS == 0 && inter % TILE_ROWS == 0 && topk >= 1 &&
         topk <= MAX_DOWN_TOPK;
}

// x: [tokens, hidden]; ids, topk_weights: [tokens, topk]; act: scratch [tokens * topk, inter];
// out: [tokens, hidden]. All activations are f16.
extern "C" int32_t mistralrs_v100_nvfp4_moe_decode(
    const Nvfp4MoeDecodeArgs *args, cudaStream_t stream) {
  const Nvfp4MoeDecodeArgs &a = *args;
  if (!mistralrs_v100_nvfp4_moe_decode_supported(a.topk, a.hidden, a.inter) || a.tokens <= 0 || a.experts <= 0 ||
      (a.shared_out != nullptr && a.shared_gate == nullptr && a.shared_gate_weight == nullptr)) {
    return cudaErrorInvalidValue;
  }
  const Nvfp4Experts gate = {a.weight[0], a.scales[0], a.global_scales[0]};
  const Nvfp4Experts up = {a.weight[1], a.scales[1], a.global_scales[1]};
  const Nvfp4Experts down = {a.weight[2], a.scales[2], a.global_scales[2]};
  if (a.tokens == 1 && a.acc_buf != nullptr && a.hidden % FINALIZE_VEC == 0) {
    if ((a.shared_out != nullptr && a.shared_gate == nullptr) || (!a.skip_finalize && a.out == nullptr)) {
      return cudaErrorInvalidValue;
    }
    const dim3 grid(a.inter / TILE_ROWS, a.topk);
    nvfp4_moe_m1_fused_sram_kernel<<<grid, M1_FUSED_WARPS * WARP, 0, stream>>>(
        static_cast<const __half *>(a.x), gate, up, down, a.ids, a.topk_weights,
        static_cast<const __half *>(a.shared_gate_weight), static_cast<float *>(a.shared_gate), a.acc_buf, a.hidden,
        a.inter, a.expert_base, a.experts);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || a.skip_finalize) {
      return err;
    }
    const dim3 fin_grid((a.hidden + FINALIZE_COLS - 1) / FINALIZE_COLS, 1);
    nvfp4_moe_decode_finalize_kernel<<<fin_grid, FINALIZE_THREADS, 0, stream>>>(
        a.acc_buf, static_cast<const __half *>(a.shared_out), static_cast<const float *>(a.shared_gate),
        static_cast<__half *>(a.out), 1, a.hidden);
    return cudaGetLastError();
  }
  if (use_grouped_decode(a)) {
    const int routes = a.tokens * a.topk;
    const bool use_atomic = use_atomic_grouped_down(a);
    if ((a.skip_finalize && !use_atomic) || (use_atomic && a.shared_out != nullptr && a.shared_gate == nullptr) ||
        (!a.skip_finalize && a.out == nullptr) || a.act == nullptr) {
      return cudaErrorInvalidValue;
    }
    MoeDecodeTile *tiles = static_cast<MoeDecodeTile *>(a.tiles);
    cudaError_t err = cudaSuccess;
    if (!a.prebinned) {
      nvfp4_bin_routes_kernel<<<1, BIN_THREADS, 0, stream>>>(a.ids, routes, a.experts, a.expert_base, tiles,
                                                             a.num_tiles);
      err = cudaGetLastError();
      if (err != cudaSuccess) {
        return err;
      }
    }
    err = launch_grouped_moe_gate_up(a, stream);
    if (err != cudaSuccess) {
      return err;
    }
    err = launch_grouped_moe_down(a, down, tiles, routes, use_atomic, stream);
    if (err != cudaSuccess) {
      return err;
    }
    if (use_atomic) {
      if (a.shared_out != nullptr && a.shared_gate_weight != nullptr) {
        nvfp4_shared_gate_kernel<<<a.tokens, ROUTE_SUM_THREADS, 0, stream>>>(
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
      nvfp4_moe_decode_finalize_kernel<<<fin_grid, FINALIZE_THREADS, 0, stream>>>(
          a.acc_buf, static_cast<const __half *>(a.shared_out), static_cast<const float *>(a.shared_gate),
          static_cast<__half *>(a.out), a.tokens, a.hidden);
      return cudaGetLastError();
    }
    weighted_route_sum_kernel<<<a.tokens, ROUTE_SUM_THREADS, 0, stream>>>(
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
  const cudaError_t err = launch_moe_gate_up(a, stream);
  if (err != cudaSuccess) {
    return err;
  }
  const dim3 down_grid(a.hidden / TILE_ROWS, a.tokens);
  switch (a.topk) {
#define V100_DOWN_CASE(T)                                                                                 \
  case T:                                                                                                 \
    nvfp4_moe_down_reduce_kernel<T><<<down_grid, T * WARP, 0, stream>>>(                                  \
        static_cast<const __half *>(a.act), down, a.ids, a.topk_weights,                                  \
        static_cast<const __half *>(a.shared_out), static_cast<const float *>(a.shared_gate),             \
        static_cast<__half *>(a.out), a.hidden, a.inter, a.expert_base, a.experts);                       \
    break;
    V100_DOWN_TOPKS(V100_DOWN_CASE)
#undef V100_DOWN_CASE
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

extern "C" int64_t mistralrs_v100_nvfp4_moe_prefill_slice_floats(int32_t tokens, int32_t hidden) {
  if (tokens <= 0 || hidden <= 0 || hidden % TILE_ROWS != 0) {
    return 0;
  }
  const int64_t total_slices = (static_cast<int64_t>(hidden) + PTX_W2_SLICE_COLS - 1) / PTX_W2_SLICE_COLS;
  const int64_t max_slices =
      (tokens <= PTX_W2_WIDE_PASS_MAX_TOKENS) ? PTX_W2_PASS_MAX_SLICES : PTX_W2_NARROW_PASS_MAX_SLICES;
  const int64_t pass_slices = total_slices < max_slices ? total_slices : max_slices;
  const int64_t est_routes = static_cast<int64_t>(tokens) * PTX_W2_DEFAULT_TOPK;
  const int64_t route_pos_floats = ((static_cast<int64_t>(tokens) * PTX_W2_MAX_TOPK_RESERVE) + 7) & ~static_cast<int64_t>(7);
  const int64_t sorted_floats = (est_routes * pass_slices * PTX_W2_SLICE_COLS + 1) / 2;
  return route_pos_floats + sorted_floats;
}

extern "C" int32_t mistralrs_v100_nvfp4_moe_prefill_max_tiles(int32_t routes, int32_t local_experts) {
  return max_tiles(routes, local_experts, PTX_PREFILL_BLOCK_M);
}

static inline bool ptx_prefill_use_m64(int routes, int local_experts) {
  return local_experts > 0 && routes >= local_experts * PTX_LARGE_M_AVG_ROUTES;
}

template <int WARPS_M>
static cudaError_t launch_ptx_w13_m(const Nvfp4MoePrefillArgs &a, const Nvfp4Experts &gate, const Nvfp4Experts &up,
                                    int tiles, cudaStream_t stream) {
  const __half *x = static_cast<const __half *>(a.x);
  __half *act = static_cast<__half *>(a.act);
  if (a.inter % (PTX_W13_WIDE_WARPS_N * TILE_ROWS) == 0) {
    if constexpr (WARPS_M == 2) {
      static std::atomic<uint32_t> carveout_w13_wide{0u};
      ensure_max_smem_carveout(nvfp4_moe_w13_swiglu_ptx_kernel<WARPS_M, PTX_W13_WIDE_WARPS_N>, carveout_w13_wide);
    }
    constexpr int W13_COLS = PTX_W13_WIDE_WARPS_N * TILE_ROWS;
    const int n_blocks = a.inter / W13_COLS;
    for (int tile0 = 0; tile0 < tiles; tile0 += kMaxGridY) {
      const int chunk = tiles - tile0 < kMaxGridY ? tiles - tile0 : kMaxGridY;
      nvfp4_moe_w13_swiglu_ptx_kernel<WARPS_M, PTX_W13_WIDE_WARPS_N>
          <<<dim3(n_blocks, chunk), PtxPrefillStage<WARPS_M, PTX_W13_WIDE_WARPS_N>::THREADS, 0, stream>>>(
              x, gate, up, a.sorted_routes, a.tile_expert, a.tile_m_start, a.tile_m_count, a.num_tiles, act, tile0,
              a.topk, a.hidden, a.inter);
    }
    return cudaGetLastError();
  }
  if constexpr (WARPS_M == 2) {
    static std::atomic<uint32_t> carveout_w13_std{0u};
    ensure_max_smem_carveout(nvfp4_moe_w13_swiglu_ptx_kernel<WARPS_M, PTX_W13_STD_WARPS_N>, carveout_w13_std);
  }
  constexpr int W13_COLS = PTX_W13_STD_WARPS_N * TILE_ROWS;
  const int n_blocks = (a.inter + W13_COLS - 1) / W13_COLS;
  for (int tile0 = 0; tile0 < tiles; tile0 += kMaxGridY) {
    const int chunk = tiles - tile0 < kMaxGridY ? tiles - tile0 : kMaxGridY;
    nvfp4_moe_w13_swiglu_ptx_kernel<WARPS_M, PTX_W13_STD_WARPS_N>
        <<<dim3(n_blocks, chunk), PtxPrefillStage<WARPS_M, PTX_W13_STD_WARPS_N>::THREADS, 0, stream>>>(
            x, gate, up, a.sorted_routes, a.tile_expert, a.tile_m_start, a.tile_m_count, a.num_tiles, act, tile0,
            a.topk, a.hidden, a.inter);
  }
  return cudaGetLastError();
}

template <int WARPS_M>
static cudaError_t launch_ptx_w2_m(const Nvfp4MoePrefillArgs &a, const Nvfp4Experts &down, __half *sorted_out,
                                   int tiles, int n_slices, int pass_stride_cols, int pass_col_base,
                                   int pass_col_count, cudaStream_t stream) {
  using S = PtxW2Stage<WARPS_M, PTX_W2_WARPS_N>;
  const __half *act = static_cast<const __half *>(a.act);
  if (a.inter <= PTX_W2_PRELOAD_MAX_INTER) {
    static std::atomic<uint32_t> carveout_mask{0u};
    ensure_max_smem_carveout(nvfp4_moe_w2_preload_ptx_kernel<WARPS_M, PTX_W2_WARPS_N>, carveout_mask);
    const int act_ld_vecs = (a.inter / HALVES_PER_VEC) | 1;
    const int act_bytes = S::ROWS * act_ld_vecs * static_cast<int>(sizeof(uint4));
    const int smem_bytes = act_bytes >= S::OUT_HALF_BYTES ? act_bytes : S::OUT_HALF_BYTES;
    nvfp4_moe_w2_preload_ptx_kernel<WARPS_M, PTX_W2_WARPS_N>
        <<<dim3(tiles, n_slices), S::THREADS, static_cast<size_t>(smem_bytes), stream>>>(
            act, down, a.topk_weights, a.sorted_routes, a.tile_expert, a.tile_m_start, a.tile_m_count, a.num_tiles,
            sorted_out, pass_stride_cols, a.hidden, a.inter, pass_col_base, pass_col_count);
  } else {
    static std::atomic<uint32_t> carveout_slice{0u};
    ensure_max_smem_carveout(nvfp4_moe_w2_slice_ptx_kernel<WARPS_M, PTX_W2_WARPS_N>, carveout_slice);
    nvfp4_moe_w2_slice_ptx_kernel<WARPS_M, PTX_W2_WARPS_N><<<dim3(tiles, n_slices), S::THREADS, 0, stream>>>(
        act, down, a.topk_weights, a.sorted_routes, a.tile_expert, a.tile_m_start, a.tile_m_count, a.num_tiles,
        sorted_out, pass_stride_cols, a.hidden, a.inter, pass_col_base, pass_col_count);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_nvfp4_moe_prefill_w13(const Nvfp4MoePrefillArgs *args, cudaStream_t stream) {
  const Nvfp4MoePrefillArgs &a = *args;
  if (a.tokens <= 0 || a.topk <= 0 || a.local_experts <= 0 || a.local_experts > PTX_MAX_EXPERTS ||
      a.hidden <= 0 || a.inter <= 0 || a.hidden % PTX_K_STEP != 0 || a.inter % PTX_K_STEP != 0) {
    return cudaErrorInvalidValue;
  }
  const int routes = a.tokens * a.topk;
  const bool use_m64 = ptx_prefill_use_m64(routes, a.local_experts);
  const int block_m = use_m64 ? PTX_PREFILL_BLOCK_M_LARGE : PTX_PREFILL_BLOCK_M;
  cudaError_t err = cudaMemsetAsync(a.expert_counts, 0, static_cast<size_t>(a.local_experts) * sizeof(int32_t), stream);
  if (err != cudaSuccess) {
    return err;
  }
  int32_t *route_pos =
      (a.slice_buf != nullptr && a.slice_buf_floats >= routes) ? reinterpret_cast<int32_t *>(a.slice_buf) : nullptr;
  const int route_blocks = (routes + PTX_DISPATCH_THREADS - 1) / PTX_DISPATCH_THREADS;
  nvfp4_prefill_count_kernel<<<route_blocks, PTX_DISPATCH_THREADS, 0, stream>>>(
      a.ids, routes, a.expert_base, a.local_experts, a.expert_counts);
  nvfp4_prefill_plan_tiles_kernel<<<1, PTX_DISPATCH_THREADS, 0, stream>>>(
      a.expert_counts, a.expert_bounds, a.tile_expert, a.tile_m_start, a.tile_m_count, a.num_tiles, a.local_experts,
      block_m);
  nvfp4_prefill_scatter_kernel<<<route_blocks, PTX_DISPATCH_THREADS, 0, stream>>>(
      a.ids, routes, a.expert_base, a.local_experts, a.expert_counts, a.sorted_routes, route_pos);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    return err;
  }

  const Nvfp4Experts gate = {a.weight[0], a.scales[0], a.global_scales[0]};
  const Nvfp4Experts up = {a.weight[1], a.scales[1], a.global_scales[1]};
  const int tiles = max_tiles(routes, a.local_experts, block_m);
  err = use_m64 ? launch_ptx_w13_m<2>(a, gate, up, tiles, stream)
                : launch_ptx_w13_m<1>(a, gate, up, tiles, stream);
  if (err != cudaSuccess) {
    return err;
  }

  if (a.shared_out != nullptr && a.shared_gate_weight != nullptr) {
    nvfp4_shared_gate_kernel<<<a.tokens, ROUTE_SUM_THREADS, 0, stream>>>(
        static_cast<const __half2 *>(a.x), static_cast<const __half2 *>(a.shared_gate_weight), a.shared_gate,
        a.hidden / 2);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      return err;
    }
  }
  return cudaSuccess;
}

namespace {

__global__ void __launch_bounds__(PACK_THREADS)
    nvfp4_split_merged_router_shared_kernel(const __half *__restrict__ merged, __half *__restrict__ router_out,
                                            __half *__restrict__ act_out, float *__restrict__ shared_gate_out,
                                            int tokens, int merged_cols, int n_experts, int shared_inter) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= tokens) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const __half *src = merged + static_cast<size_t>(row) * merged_cols;
  __half *r_dst = router_out + static_cast<size_t>(row) * n_experts;
  __half *a_dst = act_out + static_cast<size_t>(row) * shared_inter;

  if ((merged_cols & 7) == 0 && (n_experts & 7) == 0 && (shared_inter & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(src) & VEC_ALIGN_MASK) == 0 &&
      (reinterpret_cast<uintptr_t>(r_dst) & VEC_ALIGN_MASK) == 0 &&
      (reinterpret_cast<uintptr_t>(a_dst) & VEC_ALIGN_MASK) == 0) {
    const int r_vecs = n_experts / HALVES_PER_VEC;
    const uint4 *src_v = reinterpret_cast<const uint4 *>(src);
    uint4 *rdst_v = reinterpret_cast<uint4 *>(r_dst);
    for (int v = tid; v < r_vecs; v += PACK_THREADS) {
      rdst_v[v] = __ldg(src_v + v);
    }
    const int a_vecs = shared_inter / HALVES_PER_VEC;
    const uint4 *g_v = src_v + r_vecs;
    const uint4 *u_v = g_v + a_vecs;
    uint4 *adst_v = reinterpret_cast<uint4 *>(a_dst);
    for (int v = tid; v < a_vecs; v += PACK_THREADS) {
      const uint4 gv = __ldg(g_v + v);
      const uint4 uv = __ldg(u_v + v);
      const __half2 *gh = reinterpret_cast<const __half2 *>(&gv);
      const __half2 *uh = reinterpret_cast<const __half2 *>(&uv);
      uint4 av;
      __half2 *ah = reinterpret_cast<__half2 *>(&av);
#pragma unroll
      for (int j = 0; j < HALVES2_PER_VEC; ++j) {
        const float2 gf = __half22float2(gh[j]);
        const float2 uf = __half22float2(uh[j]);
        ah[j] = __floats2half2_rn(silu_f(gf.x) * uf.x, silu_f(gf.y) * uf.y);
      }
      adst_v[v] = av;
    }
  } else {
    for (int c = tid; c < n_experts; c += PACK_THREADS) {
      r_dst[c] = __ldg(src + c);
    }
    const __half *g_src = src + n_experts;
    const __half *u_src = g_src + shared_inter;
    for (int c = tid; c < shared_inter; c += PACK_THREADS) {
      const float gf = __half2float(__ldg(g_src + c));
      const float uf = __half2float(__ldg(u_src + c));
      a_dst[c] = __float2half_rn(silu_f(gf) * uf);
    }
  }
  if (tid == 0) {
    const float gl = __half2float(__ldg(src + n_experts + 2 * shared_inter));
    shared_gate_out[row] = 1.0f / (1.0f + __expf(-gl));
  }
}

}  // namespace

extern "C" int32_t mistralrs_v100_nvfp4_split_merged_router_shared(const void *merged, void *router_out, void *act_out,
                                                                   float *shared_gate_out, int32_t tokens,
                                                                   int32_t merged_cols, int32_t n_experts,
                                                                   int32_t shared_inter, cudaStream_t stream) {
  if (tokens < 0 || n_experts <= 0 || shared_inter <= 0 || merged_cols < n_experts + 2 * shared_inter + 1) {
    return cudaErrorInvalidValue;
  }
  if (tokens == 0) {
    return cudaSuccess;
  }
  nvfp4_split_merged_router_shared_kernel<<<tokens, PACK_THREADS, 0, stream>>>(
      static_cast<const __half *>(merged), static_cast<__half *>(router_out), static_cast<__half *>(act_out),
      shared_gate_out, tokens, merged_cols, n_experts, shared_inter);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_nvfp4_moe_prefill_w2_band(const Nvfp4MoePrefillArgs *args, int32_t col_base,
                                                            int32_t col_count, void *band_out, cudaStream_t stream) {
  const Nvfp4MoePrefillArgs &a = *args;
  if (band_out == nullptr || col_base < 0 || col_count <= 0 || col_base + col_count > a.hidden ||
      col_base % TILE_ROWS != 0 || col_count % PTX_FLOATS_PER_VEC != 0 || a.tokens <= 0 || a.topk <= 0 ||
      a.slice_buf == nullptr) {
    return cudaErrorInvalidValue;
  }
  const int routes = a.tokens * a.topk;
  const int64_t route_pos_ints = (static_cast<int64_t>(routes) + 7) & ~static_cast<int64_t>(7);
  const int64_t avail_floats = a.slice_buf_floats - route_pos_ints;
  const int64_t max_slices_in_buf =
      avail_floats > 0 ? (avail_floats * 2) / (static_cast<int64_t>(routes) * PTX_W2_SLICE_COLS) : 0;
  if (max_slices_in_buf <= 0) {
    return cudaErrorInvalidValue;
  }

  int32_t *route_pos = reinterpret_cast<int32_t *>(a.slice_buf);
  __half *sorted_out = reinterpret_cast<__half *>(route_pos + route_pos_ints);
  const bool use_m64 = ptx_prefill_use_m64(routes, a.local_experts);
  const int block_m = use_m64 ? PTX_PREFILL_BLOCK_M_LARGE : PTX_PREFILL_BLOCK_M;
  const int tiles = max_tiles(routes, a.local_experts, block_m);
  const int total_slices = (col_count + PTX_W2_SLICE_COLS - 1) / PTX_W2_SLICE_COLS;
  const int step_slices = static_cast<int>(max_slices_in_buf < total_slices ? max_slices_in_buf : total_slices);
  const int step_cols = step_slices * PTX_W2_SLICE_COLS;
  const Nvfp4Experts down = {a.weight[2], a.scales[2], a.global_scales[2]};

  for (int band_off = 0; band_off < col_count; band_off += step_cols) {
    const int cur_cols = (col_count - band_off) < step_cols ? (col_count - band_off) : step_cols;
    const int cur_slices = (cur_cols + PTX_W2_SLICE_COLS - 1) / PTX_W2_SLICE_COLS;
    const int pass_stride_cols = cur_slices * PTX_W2_SLICE_COLS;
    cudaError_t err = use_m64
                          ? launch_ptx_w2_m<PTX_W2_WARPS_M_M64>(a, down, sorted_out, tiles, cur_slices,
                                                                pass_stride_cols, col_base + band_off, cur_cols, stream)
                          : launch_ptx_w2_m<PTX_W2_WARPS_M_M32>(a, down, sorted_out, tiles, cur_slices,
                                                                pass_stride_cols, col_base + band_off, cur_cols, stream);
    if (err != cudaSuccess) {
      return err;
    }

    const int chunks_per_row = (cur_cols + PTX_UNPERM_WARP_COLS - 1) / PTX_UNPERM_WARP_COLS;
    const int total_warps = a.tokens * chunks_per_row;
    const int unperm_blocks = (total_warps + PTX_UNPERM_WARPS - 1) / PTX_UNPERM_WARPS;
    nvfp4_moe_unpermute_sum_kernel<<<unperm_blocks, PTX_UNPERM_THREADS, 0, stream>>>(
        sorted_out, route_pos, static_cast<const __half *>(a.shared_out), a.shared_gate,
        static_cast<__half *>(band_out), a.tokens, a.topk, a.hidden, col_base, col_count, band_off, cur_cols,
        pass_stride_cols, chunks_per_row);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      return err;
    }
  }
  return cudaSuccess;
}

extern "C" int32_t mistralrs_v100_nvfp4_moe_prefill_fused(const Nvfp4MoePrefillArgs *args, cudaStream_t stream) {
  const int32_t st = mistralrs_v100_nvfp4_moe_prefill_w13(args, stream);
  if (st != 0) {
    return st;
  }
  return mistralrs_v100_nvfp4_moe_prefill_w2_band(args, 0, args->hidden, args->out, stream);
}

// ys: [tokens, topk, cols] f16 with even cols; weights: [tokens, topk] f32; out: [tokens, cols] f16. With a
// shared expert, shared_out and x are [tokens, cols] and shared_gate_weight [cols], all f16; else all null.
extern "C" int32_t mistralrs_v100_weighted_route_sum(const void *ys,
                                                     const float *weights,
                                                     const void *shared_out,
                                                     const void *shared_gate_weight,
                                                     const void *x, void *out,
                                                     int32_t tokens, int32_t topk,
                                                     int32_t cols, cudaStream_t stream) {
  if (cols % 2 != 0) {
    return cudaErrorInvalidValue;
  }
  if (tokens == 0) {
    return cudaSuccess;
  }
  weighted_route_sum_kernel<<<tokens, ROUTE_SUM_THREADS, 0, stream>>>(
      static_cast<const __half2 *>(ys), weights,
      SharedExpert{static_cast<const __half *>(shared_out),
                   static_cast<const __half *>(shared_gate_weight),
                   static_cast<const __half *>(x), nullptr},
      static_cast<__half2 *>(out), topk, cols / 2, nullptr, 0, 0);
  return cudaGetLastError();
}
