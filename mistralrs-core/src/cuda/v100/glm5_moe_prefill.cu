#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "v100_sm70_mma.cuh"

namespace {

constexpr int NVFP4_GROUP = 16;
constexpr int HALVES_PER_VEC = 8;
constexpr int FLOATS_PER_VEC = 4;
constexpr int WARP = v100_sm70::SM70_WARP;
constexpr int TILE_ROWS = WARP;
constexpr unsigned short F16_2POW15 = 0x7800;
constexpr float DECODED_SCALE = 128.0f;
constexpr int WARPS_N = 4;
constexpr int BLOCK_COLS = WARPS_N * TILE_ROWS;
constexpr int WARPS_N_WN3 = 3;
constexpr int BLOCK_COLS_WN3 = WARPS_N_WN3 * TILE_ROWS;
constexpr int ROW_BLOCK = 8;
constexpr int WARP_ROW_BLOCKS = 4;
constexpr int WARP_M_ROWS = WARP_ROW_BLOCKS * ROW_BLOCK;
constexpr int BLOCK_ROWS_LARGE = 2 * WARP_M_ROWS;
constexpr int STAGE_K_NARROW = 32;
constexpr int STAGE_K_WIDE = 64;
constexpr int SMEM_PAD = 8;
constexpr int OUT_HALF_LD = BLOCK_COLS + SMEM_PAD;
constexpr int OUT_ROW_VECS = BLOCK_COLS / HALVES_PER_VEC;
constexpr int OUT_HALF_LD_WN3 = BLOCK_COLS_WN3 + SMEM_PAD;
constexpr int OUT_ROW_VECS_WN3 = BLOCK_COLS_WN3 / HALVES_PER_VEC;
constexpr int OUT_F32_LD = BLOCK_COLS + 1;
constexpr int ROW_BLOCK_IDX17_STEP = 2 * v100_sm70::SM70_SMEM_IDX17_STRIDE;
constexpr int kMaxGridY = 65535;
constexpr int DISPATCH_THREADS = 256;
constexpr int DISPATCH_WARPS = DISPATCH_THREADS / WARP;
constexpr int FINALIZE_THREADS = 256;
constexpr int MIN_BLOCKS_SMALL = 4;
constexpr int MIN_BLOCKS_LARGE = 2;
constexpr int MIN_BLOCKS_WN3_SMALL = 4;
constexpr int MIN_BLOCKS_WN3_LARGE = 2;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int W2_WARPS_N = 8;
constexpr int W2_SLICE_COLS = W2_WARPS_N * TILE_ROWS;
constexpr int W2_PRELOAD_MAX_INTER = 512;
constexpr int W2_SMEM_CARVEOUT_MAX = 100;
// Leave 1 KiB headroom under SM70's 96 KiB SMEM ceiling for static s_rw/s_tok arrays.
constexpr int W2_MAX_DYN_SMEM = 95 * 1024;
constexpr int W2_MIN_CTA_M32 = 2;
constexpr int W2_MIN_CTA_M64 = 1;
constexpr int UNPERM_WARPS = 4;
constexpr int UNPERM_THREADS = UNPERM_WARPS * WARP;
constexpr int UNPERM_WARP_COLS = WARP * FLOATS_PER_VEC;
constexpr int DISPATCH_PRIV_MAX_EXPERTS = 512;
constexpr int COUNT_MAX_BLOCKS = 256;
constexpr int SCATTER_ITEMS_PER_THREAD = 4;
constexpr int W2_MODE_SLICE_F32 = 0;
constexpr int W2_MODE_ATOMIC_FREE = 1;
constexpr int W2_MODE_F16_ATOMIC = 2;
constexpr int INIT_BAND_THREADS = 256;
constexpr size_t INIT_BAND_MAX_BLOCKS = 4096;
constexpr unsigned int FAST_PACK_A_MASK = 0x8e8e8e8eu;
constexpr unsigned int FAST_PACK_B_MAG_MASK = 0x0e0e0e0eu;
constexpr unsigned int FAST_PACK_B_SIGN_MASK = 0x80808080u;
constexpr unsigned int FAST_PACK_PRMT_EVEN = 0x2404u;
constexpr unsigned int FAST_PACK_PRMT_ODD = 0x3414u;
constexpr float FP16_FINITE_MAX = 65504.0f;
constexpr float SILU_NEG_INF_CUTOFF = -80.0f;

__device__ __forceinline__ __half2 group_scale(unsigned int code) {
  const unsigned short bits = (unsigned short)(((code & 0x80u) << 8) | ((code & 0x7fu) << 7));
  const __half s = __hmul(__ushort_as_half(bits), __ushort_as_half(F16_2POW15));
  return __halves2half2(s, s);
}

__device__ __forceinline__ unsigned int lop3_or_and(unsigned int a, unsigned int b, unsigned int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  unsigned int out;
  asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
  return out;
#else
  return a | (b & c);
#endif
}

// Inline 9-op SM70 fast decoder for load-time nibble-repacked NVFP4 words (18 INT32 ops per 16-value group vs 30).
template <bool FAST_PACK = false>
__device__ __forceinline__ void decode_e2m1x8(unsigned int w, __half2 scale, __half2 out[4]) {
  if constexpr (FAST_PACK) {
    const unsigned int a = w & FAST_PACK_A_MASK;
    const unsigned int v0 = __byte_perm(a, 0u, FAST_PACK_PRMT_EVEN);
    const unsigned int v1 = __byte_perm(a, 0u, FAST_PACK_PRMT_ODD);
    const unsigned int bm = (w >> 3) & FAST_PACK_B_MAG_MASK;
    const unsigned int bs = w << 7;
    const unsigned int b = lop3_or_and(bm, bs, FAST_PACK_B_SIGN_MASK);
    const unsigned int v2 = __byte_perm(b, 0u, FAST_PACK_PRMT_EVEN);
    const unsigned int v3 = __byte_perm(b, 0u, FAST_PACK_PRMT_ODD);
    __half2 h0, h1, h2, h3;
    memcpy(&h0, &v0, sizeof(h0));
    memcpy(&h1, &v1, sizeof(h1));
    memcpy(&h2, &v2, sizeof(h2));
    memcpy(&h3, &v3, sizeof(h3));
    out[0] = __hmul2(h0, scale);
    out[1] = __hmul2(h1, scale);
    out[2] = __hmul2(h2, scale);
    out[3] = __hmul2(h3, scale);
    return;
  }
  v100_sm70::decode_e2m1x8_half2(w, scale, out);
}

template <bool FAST_PACK = false>
__device__ __forceinline__ void decode_group(const uint2 &w, unsigned int code, __half2 d[8]) {
  const __half2 sc = group_scale(code);
  decode_e2m1x8<FAST_PACK>(w.x, sc, d);
  decode_e2m1x8<FAST_PACK>(w.y, sc, d + 4);
}

__device__ __forceinline__ void mma_decoded_b(float c[8], const uint4 &a01, const uint4 &a23, const __half2 d[8]) {
  const uint32_t *b = reinterpret_cast<const uint32_t *>(d);
  v100_sm70::mma_m8n8k4_rc(c, a01.x, a01.y, b[0], b[1]);
  v100_sm70::mma_m8n8k4_rc(c, a01.z, a01.w, b[2], b[3]);
  v100_sm70::mma_m8n8k4_rc(c, a23.x, a23.y, b[4], b[5]);
  v100_sm70::mma_m8n8k4_rc(c, a23.z, a23.w, b[6], b[7]);
}

__device__ __forceinline__ void mma_decoded_pair_k8(float cg[8], float cu[8], const uint4 &a, const __half2 dg[4],
                                                    const __half2 du[4]) {
  const uint32_t *bg = reinterpret_cast<const uint32_t *>(dg);
  const uint32_t *bu = reinterpret_cast<const uint32_t *>(du);
  v100_sm70::mma_m8n8k4_rc(cg, a.x, a.y, bg[0], bg[1]);
  v100_sm70::mma_m8n8k4_rc(cu, a.x, a.y, bu[0], bu[1]);
  v100_sm70::mma_m8n8k4_rc(cg, a.z, a.w, bg[2], bg[3]);
  v100_sm70::mma_m8n8k4_rc(cu, a.z, a.w, bu[2], bu[3]);
}

__device__ __forceinline__ void atomic_add_half2(__half2 *dst, __half2 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  atomicAdd(dst, val);
#else
  (void)dst;
  (void)val;
  __trap();
#endif
}

__device__ __forceinline__ size_t tile_offset(size_t row0, int groups, int lane) { return row0 * groups + lane; }

__device__ __forceinline__ void load_lane_scales(float s[4], const float *global_scales, size_t row0, int lane) {
  const int qp = (lane >> 2) & 3;
  const float *p = global_scales + row0 + qp * 8 + 2 * ((lane >> 1) & 1);
  s[0] = __ldg(p);
  s[1] = __ldg(p + 1);
  s[2] = __ldg(p + 4);
  s[3] = __ldg(p + 5);
}

__device__ __forceinline__ float saturate_f16(float v) {
  return fminf(fmaxf(v, -FP16_FINITE_MAX), FP16_FINITE_MAX);
}

__device__ __forceinline__ float silu_f(float v) {
  return v <= SILU_NEG_INF_CUTOFF ? 0.0f : v / (1.0f + __expf(-v));
}

__device__ __forceinline__ float clamped_swiglu_ff(float g, float u, float limit) {
  if (isfinite(limit)) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  return silu_f(g) * u;
}

__device__ __forceinline__ float clamped_swiglu_f(__half gate, __half up, float limit) {
  return clamped_swiglu_ff(__half2float(gate), __half2float(up), limit);
}

struct Nvfp4Experts {
  const uint8_t *weight;
  const uint8_t *scales;
  const float *global_scales;
};

struct Tiles {
  const int32_t *bounds;
  const int32_t *sorted;
  const int32_t *offsets;
  const int32_t *tile_expert;
  int experts;
};

struct Tile {
  int expert;
  int first;
  int rows;
};

__device__ __forceinline__ Tile find_tile(const Tiles &t, int tile, int block_rows) {
  Tile out;
  out.expert = __ldg(t.tile_expert + tile);
  const int start = __ldg(t.bounds + out.expert);
  const int skip = (tile - __ldg(t.offsets + out.expert)) * block_rows;
  out.first = start + skip;
  out.rows = __ldg(t.bounds + out.expert + 1) - out.first;
  return out;
}

template <int WARPS_M, int KC>
struct Stage {
  static constexpr int WARPS = WARPS_M * WARPS_N;
  static constexpr int THREADS = WARPS * WARP;
  static constexpr int ROWS = WARPS_M * WARP_M_ROWS;
  static constexpr int ROW_VECS = KC / HALVES_PER_VEC;
  static constexpr int VECS = (ROWS * ROW_VECS) / THREADS;
  static constexpr int KC_VAL = KC;
  static constexpr int GROUPS = KC / NVFP4_GROUP;
  static constexpr int SLABS = KC / STAGE_K_NARROW;
  static constexpr int SLAB_VEC4S = v100_sm70::smem_stage_vec4s(ROWS);
  static constexpr int STAGE_VEC4S = SLABS * SLAB_VEC4S;
  static constexpr int PAD_STAGE_BYTES = 2 * ROWS * (KC + 8) * static_cast<int>(sizeof(__half));
  static constexpr int IDX_STAGE_BYTES = 2 * STAGE_VEC4S * static_cast<int>(sizeof(uint4));
  static constexpr int STAGE_BYTES = IDX_STAGE_BYTES >= PAD_STAGE_BYTES ? IDX_STAGE_BYTES : PAD_STAGE_BYTES;
  static constexpr int OUT_HALF_BYTES = ROWS * OUT_HALF_LD * static_cast<int>(sizeof(__half));
  static constexpr int W13_UNION_VEC4S =
      ((STAGE_BYTES >= OUT_HALF_BYTES ? STAGE_BYTES : OUT_HALF_BYTES) + 15) / 16;
  static constexpr int B_EXCH_VEC4S = WARPS_M == 2 ? (2 * WARPS_N * WARP) : 0;
  static constexpr int W13_SMEM_VEC4S = W13_UNION_VEC4S + B_EXCH_VEC4S;
  static constexpr int MIN_BLOCKS = WARPS_M == 2 ? MIN_BLOCKS_LARGE : MIN_BLOCKS_SMALL;
  static_assert(VECS * THREADS == ROWS * ROW_VECS, "staged chunk splits evenly across threads");
  static_assert(SLABS * STAGE_K_NARROW == KC, "KC must be a multiple of 32");
};
static_assert(Stage<2, STAGE_K_WIDE>::W13_SMEM_VEC4S * static_cast<int>(sizeof(uint4)) * MIN_BLOCKS_LARGE <= 48 * 1024,
              "M=64 gate/up must fit 2 CTAs/SM within 48 KiB default SMEM");

template <typename S>
__device__ __forceinline__ void load_token_rows(uint4 *reg, const __half *x, const int *tok, int k, int k0) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < S::VECS; ++i) {
    const int v = tid + i * S::THREADS;
    const int col = (v % S::ROW_VECS) * HALVES_PER_VEC;
    reg[i] = tok[i] >= 0 ? __ldg(reinterpret_cast<const uint4 *>(x + (size_t)tok[i] * k + k0 + col))
                         : make_uint4(0, 0, 0, 0);
  }
}

template <typename S>
__device__ __forceinline__ void load_sorted_rows(uint4 *reg, const __half *act, int first_row, int tile_rows, int k,
                                                 int k0) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < S::VECS; ++i) {
    const int v = tid + i * S::THREADS;
    const int row = v / S::ROW_VECS;
    const int col = (v % S::ROW_VECS) * HALVES_PER_VEC;
    reg[i] = row < tile_rows
                 ? __ldg(reinterpret_cast<const uint4 *>(act + (size_t)(first_row + row) * k + k0 + col))
                 : make_uint4(0, 0, 0, 0);
  }
}

template <typename S>
__device__ __forceinline__ void store_staged_idx17(uint4 *buf, const uint4 *reg) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < S::VECS; ++i) {
    const int v = tid + i * S::THREADS;
    const int row = v / S::ROW_VECS;
    const int vec = v % S::ROW_VECS;
    const int slab = vec >> 2;
    const int slot4 = vec & 3;
    buf[slab * S::SLAB_VEC4S + v100_sm70::smem_idx17(row, slot4)] = reg[i];
  }
}


template <typename S>
__device__ __forceinline__ void store_staged_padded(__half *buf, const uint4 *reg) {
  constexpr int LD = S::KC_VAL + 8;
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < S::VECS; ++i) {
    const int v = tid + i * S::THREADS;
    const int row = v / S::ROW_VECS;
    const int col = (v % S::ROW_VECS) * HALVES_PER_VEC;
    *reinterpret_cast<uint4 *>(buf + row * LD + col) = reg[i];
  }
}

template <int WARPS_M, int KC, bool FAST_PACK = false>
__global__ void __launch_bounds__(Stage<WARPS_M, KC>::THREADS, Stage<WARPS_M, KC>::MIN_BLOCKS)
    glm5_prefill_gate_up_kernel(const __half *__restrict__ x, Nvfp4Experts gate, Nvfp4Experts up, Tiles t,
                                __half *__restrict__ act, int tile_base, int topk, int n, int k, float limit) {
  using S = Stage<WARPS_M, KC>;
  __shared__ __align__(16) uint4 sh_raw[S::W13_SMEM_VEC4S];
  const int tile_id = blockIdx.y + tile_base;
  if (tile_id >= __ldg(t.offsets + t.experts)) {
    return;
  }
  const Tile tile = find_tile(t, tile_id, S::ROWS);
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int warp_m = WARPS_M == 1 ? 0 : warp / WARPS_N;
  const int warp_n = WARPS_M == 1 ? warp : warp % WARPS_N;
  const int m0 = warp_m * WARP_M_ROWS;
  const int rem_rows = WARPS_M == 1 ? tile.rows : tile.rows - m0;
  const int blocks = rem_rows <= 0 ? 0 : min(WARP_ROW_BLOCKS, (rem_rows + ROW_BLOCK - 1) / ROW_BLOCK);
  const int groups = k / NVFP4_GROUP;
  const int n0 = blockIdx.x * BLOCK_COLS;

  int a_tok[S::VECS];
#pragma unroll
  for (int i = 0; i < S::VECS; ++i) {
    const int row = (tid + i * S::THREADS) / S::ROW_VECS;
    a_tok[i] = row < tile.rows ? __ldg(t.sorted + tile.first + row) / topk : -1;
  }

  const int col0 = n0 + warp_n * TILE_ROWS;
  const bool col_live = col0 < n;
  const bool m_live = (WARPS_M == 1 || blocks > 0) && col_live;
  const size_t off = tile_offset((size_t)tile.expert * n + (col_live ? col0 : 0), groups, lane);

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

  constexpr int P_LD = KC + SMEM_PAD;
  constexpr int P_BUF = S::ROWS * P_LD;
  __half *sh_h = reinterpret_cast<__half *>(sh_raw);
  uint4 a_reg[S::VECS];
  load_token_rows<S>(a_reg, x, a_tok, k, 0);
  store_staged_padded<S>(sh_h, a_reg);

  uint32_t off_g = static_cast<uint32_t>(off);
  const int chunks = k / KC;
  if constexpr (WARPS_M == 2) {
    const uint2 *w_ptr = reinterpret_cast<const uint2 *>(warp_m == 0 ? gate.weight : up.weight);
    const uint8_t *s_ptr = (warp_m == 0) ? gate.scales : up.scales;
    uint4 *sh_b = sh_raw + S::W13_UNION_VEC4S;
    const int b_write_idx = (warp_m * WARPS_N + warp_n) * WARP + lane;
    const int b_read_idx = ((warp_m ^ 1) * WARPS_N + warp_n) * WARP + lane;

    uint2 pw = make_uint2(0, 0);
    unsigned int sw = 0;
    if (col_live) {
      pw = __ldg(w_ptr + off_g);
      sw = __ldg(s_ptr + off_g);
    }
    __syncthreads();

    for (int ch = 0; ch < chunks; ++ch) {
      const int buf = ch & 1;
      const bool has_next_ch = (ch + 1 < chunks);
      if (has_next_ch) {
        load_token_rows<S>(a_reg, x, a_tok, k, (ch + 1) * KC);
      }
      const __half *as = sh_h + buf * P_BUF + (m0 + v100_sm70::mma884_a_row(lane)) * P_LD;
#pragma unroll 1
      for (int gq = 0; gq < S::GROUPS; ++gq) {
        const int g = ch * S::GROUPS + gq;
        const __half2 sc2 = col_live ? group_scale(sw) : __halves2half2(__ushort_as_half(0), __ushort_as_half(0));
        __half2 d_own[4];
        if (col_live) {
          decode_e2m1x8<FAST_PACK>(pw.x, sc2, d_own);
          uint4 packed_own;
          memcpy(&packed_own, d_own, sizeof(packed_own));
          sh_b[b_write_idx] = packed_own;
        }
        __syncthreads();
        uint4 packed_other = make_uint4(0u, 0u, 0u, 0u);
        if (m_live) {
          packed_other = sh_b[b_read_idx];
        }
        __syncthreads();
        if (m_live) {
          __half2 d_other[4];
          memcpy(d_other, &packed_other, sizeof(d_other));
          const __half2 *dg = (warp_m == 0) ? d_own : d_other;
          const __half2 *du = (warp_m == 0) ? d_other : d_own;
#pragma unroll
          for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
            if (r < blocks) {
              const __half *ar = as + r * ROW_BLOCK * P_LD + gq * NVFP4_GROUP;
              const uint4 a01 = *reinterpret_cast<const uint4 *>(ar);
              mma_decoded_pair_k8(cg[r], cu[r], a01, dg, du);
            }
          }
        }
        if (col_live) {
          decode_e2m1x8<FAST_PACK>(pw.y, sc2, d_own);
          off_g += WARP;
          if (g + 1 < groups) {
            pw = __ldg(w_ptr + off_g);
            sw = __ldg(s_ptr + off_g);
          }
          uint4 packed_own;
          memcpy(&packed_own, d_own, sizeof(packed_own));
          sh_b[b_write_idx] = packed_own;
        }
        __syncthreads();
        if (m_live) {
          packed_other = sh_b[b_read_idx];
        }
        __syncthreads();
        if (m_live) {
          __half2 d_other[4];
          memcpy(d_other, &packed_other, sizeof(d_other));
          const __half2 *dg = (warp_m == 0) ? d_own : d_other;
          const __half2 *du = (warp_m == 0) ? d_other : d_own;
#pragma unroll
          for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
            if (r < blocks) {
              const __half *ar = as + r * ROW_BLOCK * P_LD + gq * NVFP4_GROUP + HALVES_PER_VEC;
              const uint4 a23 = *reinterpret_cast<const uint4 *>(ar);
              mma_decoded_pair_k8(cg[r], cu[r], a23, dg, du);
            }
          }
        }
      }
      if (has_next_ch) {
        store_staged_padded<S>(sh_h + (buf ^ 1) * P_BUF, a_reg);
        __syncthreads();
      }
    }
  } else {
    uint2 pg = make_uint2(0, 0);
    uint2 pu = make_uint2(0, 0);
    unsigned int sg = 0;
    unsigned int su = 0;
    if (m_live) {
      pg = __ldg(reinterpret_cast<const uint2 *>(gate.weight) + off_g);
      pu = __ldg(reinterpret_cast<const uint2 *>(up.weight) + off_g);
      sg = __ldg(gate.scales + off_g);
      su = __ldg(up.scales + off_g);
    }
    __syncthreads();

    for (int ch = 0; ch < chunks; ++ch) {
      const int buf = ch & 1;
      const bool has_next_ch = (ch + 1 < chunks);
      if (has_next_ch) {
        load_token_rows<S>(a_reg, x, a_tok, k, (ch + 1) * KC);
      }
      const __half *as = sh_h + buf * P_BUF + (m0 + v100_sm70::mma884_a_row(lane)) * P_LD;
      if (m_live) {
#pragma unroll 1
        for (int gq = 0; gq < S::GROUPS; ++gq) {
          const int g = ch * S::GROUPS + gq;
          const __half2 scg = group_scale(sg);
          const __half2 scu = group_scale(su);
          __half2 dg[4];
          __half2 du[4];
          decode_e2m1x8<FAST_PACK>(pg.x, scg, dg);
          decode_e2m1x8<FAST_PACK>(pu.x, scu, du);
#pragma unroll
          for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
            if (r < blocks) {
              const __half *ar = as + r * ROW_BLOCK * P_LD + gq * NVFP4_GROUP;
              const uint4 a01 = *reinterpret_cast<const uint4 *>(ar);
              mma_decoded_pair_k8(cg[r], cu[r], a01, dg, du);
            }
          }
          decode_e2m1x8<FAST_PACK>(pg.y, scg, dg);
          decode_e2m1x8<FAST_PACK>(pu.y, scu, du);
          off_g += WARP;
          if (g + 1 < groups) {
            pg = __ldg(reinterpret_cast<const uint2 *>(gate.weight) + off_g);
            pu = __ldg(reinterpret_cast<const uint2 *>(up.weight) + off_g);
            sg = __ldg(gate.scales + off_g);
            su = __ldg(up.scales + off_g);
          }
#pragma unroll
          for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
            if (r < blocks) {
              const __half *ar = as + r * ROW_BLOCK * P_LD + gq * NVFP4_GROUP + HALVES_PER_VEC;
              const uint4 a23 = *reinterpret_cast<const uint4 *>(ar);
              mma_decoded_pair_k8(cg[r], cu[r], a23, dg, du);
            }
          }
        }
      }
      if (has_next_ch) {
        store_staged_padded<S>(sh_h + (buf ^ 1) * P_BUF, a_reg);
        __syncthreads();
      }
    }
  }

  float gate_scale[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float up_scale[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (m_live) {
    const size_t row0 = (size_t)tile.expert * n + col0;
    load_lane_scales(gate_scale, gate.global_scales, row0, lane);
    load_lane_scales(up_scale, up.global_scales, row0, lane);
  }
  __syncthreads();
  __half *sh_out = reinterpret_cast<__half *>(sh_raw);
  if (m_live) {
    const int warp_col = warp_n * TILE_ROWS;
#pragma unroll
    for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
      if (r < blocks) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int sc = v100_sm70::mma884_scale_slot(i);
          const float gf = cg[r][i] * DECODED_SCALE * gate_scale[sc];
          const float uf = cu[r][i] * DECODED_SCALE * up_scale[sc];
          const int row_out = m0 + r * ROW_BLOCK + v100_sm70::mma884_c_row(lane, i);
          const int col_out = warp_col + v100_sm70::mma884_c_col(lane, i);
          sh_out[row_out * OUT_HALF_LD + col_out] = __float2half_rn(saturate_f16(clamped_swiglu_ff(gf, uf, limit)));
        }
      }
    }
  }
  __syncthreads();
  for (int v = tid; v < S::ROWS * OUT_ROW_VECS; v += S::THREADS) {
    const int row = v / OUT_ROW_VECS;
    const int vec = (v % OUT_ROW_VECS) * HALVES_PER_VEC;
    if (row < tile.rows && n0 + vec < n) {
      *reinterpret_cast<uint4 *>(act + (size_t)(tile.first + row) * n + n0 + vec) =
          *reinterpret_cast<const uint4 *>(sh_out + row * OUT_HALF_LD + vec);
    }
  }
}

template <int WARPS_M, int KC>
struct StageWn3 {
  static constexpr int WARPS = WARPS_M * WARPS_N_WN3;
  static constexpr int THREADS = WARPS * WARP;
  static constexpr int ROWS = WARPS_M * WARP_M_ROWS;
  static constexpr int ROW_VECS = KC / HALVES_PER_VEC;
  static constexpr int TOTAL_A_VECS = ROWS * ROW_VECS;
  static constexpr int VECS = (TOTAL_A_VECS + THREADS - 1) / THREADS;
  static constexpr int KC_VAL = KC;
  static constexpr int GROUPS = KC / NVFP4_GROUP;
  static constexpr int PAD_STAGE_BYTES = 2 * ROWS * (KC + SMEM_PAD) * static_cast<int>(sizeof(__half));
  static constexpr int OUT_HALF_BYTES = ROWS * OUT_HALF_LD_WN3 * static_cast<int>(sizeof(__half));
  static constexpr int W13_UNION_VEC4S =
      ((PAD_STAGE_BYTES >= OUT_HALF_BYTES ? PAD_STAGE_BYTES : OUT_HALF_BYTES) + 15) / 16;
  static constexpr int B_EXCH_VEC4S = WARPS_M == 2 ? (2 * WARPS_N_WN3 * WARP) : 0;
  static constexpr int W13_SMEM_VEC4S = W13_UNION_VEC4S + B_EXCH_VEC4S;
  static constexpr int MIN_BLOCKS = WARPS_M == 2 ? MIN_BLOCKS_WN3_LARGE : MIN_BLOCKS_WN3_SMALL;
};
static_assert(StageWn3<2, STAGE_K_WIDE>::W13_SMEM_VEC4S * static_cast<int>(sizeof(uint4)) * MIN_BLOCKS_WN3_LARGE <=
                  48 * 1024,
              "M=64 wn3 gate/up must fit 2 CTAs/SM within 48 KiB default SMEM");

template <typename S>
__device__ __forceinline__ void load_token_rows_bounded(uint4 *reg, const __half *x, const int *tok, int k, int k0) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < S::VECS; ++i) {
    const int v = tid + i * S::THREADS;
    if (v < S::TOTAL_A_VECS) {
      const int col = (v % S::ROW_VECS) * HALVES_PER_VEC;
      reg[i] = tok[i] >= 0 ? __ldg(reinterpret_cast<const uint4 *>(x + (size_t)tok[i] * k + k0 + col))
                           : make_uint4(0, 0, 0, 0);
    }
  }
}

template <typename S>
__device__ __forceinline__ void store_staged_padded_bounded(__half *buf, const uint4 *reg) {
  constexpr int LD = S::KC_VAL + SMEM_PAD;
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < S::VECS; ++i) {
    const int v = tid + i * S::THREADS;
    if (v < S::TOTAL_A_VECS) {
      const int row = v / S::ROW_VECS;
      const int col = (v % S::ROW_VECS) * HALVES_PER_VEC;
      *reinterpret_cast<uint4 *>(buf + row * LD + col) = reg[i];
    }
  }
}

// 96-col CTA avoids dead warps when inter is divisible by 96 but not 128 (e.g. TP8 inter=192).
template <int WARPS_M, int KC, bool FAST_PACK = false>
__global__ void __launch_bounds__(StageWn3<WARPS_M, KC>::THREADS, StageWn3<WARPS_M, KC>::MIN_BLOCKS)
    glm5_prefill_gate_up_wn3_kernel(const __half *__restrict__ x, Nvfp4Experts gate, Nvfp4Experts up, Tiles t,
                                    __half *__restrict__ act, int tile_base, int topk, int n, int k, float limit) {
  using S = StageWn3<WARPS_M, KC>;
  __shared__ __align__(16) uint4 sh_raw[S::W13_SMEM_VEC4S];
  const int tile_id = blockIdx.y + tile_base;
  if (tile_id >= __ldg(t.offsets + t.experts)) {
    return;
  }
  const Tile tile = find_tile(t, tile_id, S::ROWS);
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int warp_m = WARPS_M == 1 ? 0 : warp / WARPS_N_WN3;
  const int warp_n = WARPS_M == 1 ? warp : warp % WARPS_N_WN3;
  const int m0 = warp_m * WARP_M_ROWS;
  const int rem_rows = WARPS_M == 1 ? tile.rows : tile.rows - m0;
  const int blocks = rem_rows <= 0 ? 0 : min(WARP_ROW_BLOCKS, (rem_rows + ROW_BLOCK - 1) / ROW_BLOCK);
  const int groups = k / NVFP4_GROUP;
  const int n0 = blockIdx.x * BLOCK_COLS_WN3;

  int a_tok[S::VECS];
#pragma unroll
  for (int i = 0; i < S::VECS; ++i) {
    const int v = tid + i * S::THREADS;
    if (v < S::TOTAL_A_VECS) {
      const int row = v / S::ROW_VECS;
      a_tok[i] = row < tile.rows ? __ldg(t.sorted + tile.first + row) / topk : -1;
    } else {
      a_tok[i] = -1;
    }
  }

  const int col0 = n0 + warp_n * TILE_ROWS;
  const bool col_live = col0 < n;
  const bool m_live = (WARPS_M == 1 || blocks > 0) && col_live;
  const size_t off = tile_offset((size_t)tile.expert * n + (col_live ? col0 : 0), groups, lane);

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

  constexpr int P_LD = KC + SMEM_PAD;
  constexpr int P_BUF = S::ROWS * P_LD;
  __half *sh_h = reinterpret_cast<__half *>(sh_raw);
  uint4 a_reg[S::VECS];
  load_token_rows_bounded<S>(a_reg, x, a_tok, k, 0);
  store_staged_padded_bounded<S>(sh_h, a_reg);

  uint32_t off_g = static_cast<uint32_t>(off);
  const int chunks = k / KC;
  if constexpr (WARPS_M == 2) {
    const uint2 *w_ptr = reinterpret_cast<const uint2 *>(warp_m == 0 ? gate.weight : up.weight);
    const uint8_t *s_ptr = (warp_m == 0) ? gate.scales : up.scales;
    uint4 *sh_b = sh_raw + S::W13_UNION_VEC4S;
    const int b_write_idx = (warp_m * WARPS_N_WN3 + warp_n) * WARP + lane;
    const int b_read_idx = ((warp_m ^ 1) * WARPS_N_WN3 + warp_n) * WARP + lane;

    uint2 pw = make_uint2(0, 0);
    unsigned int sw = 0;
    if (col_live) {
      pw = __ldg(w_ptr + off_g);
      sw = __ldg(s_ptr + off_g);
    }
    __syncthreads();

    for (int ch = 0; ch < chunks; ++ch) {
      const int buf = ch & 1;
      const bool has_next_ch = (ch + 1 < chunks);
      if (has_next_ch) {
        load_token_rows_bounded<S>(a_reg, x, a_tok, k, (ch + 1) * KC);
      }
      const __half *as = sh_h + buf * P_BUF + (m0 + v100_sm70::mma884_a_row(lane)) * P_LD;
#pragma unroll 1
      for (int gq = 0; gq < S::GROUPS; ++gq) {
        const int g = ch * S::GROUPS + gq;
        const __half2 sc2 = col_live ? group_scale(sw) : __halves2half2(__ushort_as_half(0), __ushort_as_half(0));
        __half2 d_own[4];
        if (col_live) {
          decode_e2m1x8<FAST_PACK>(pw.x, sc2, d_own);
          uint4 packed_own;
          memcpy(&packed_own, d_own, sizeof(packed_own));
          sh_b[b_write_idx] = packed_own;
        }
        __syncthreads();
        uint4 packed_other = make_uint4(0u, 0u, 0u, 0u);
        if (m_live) {
          packed_other = sh_b[b_read_idx];
        }
        __syncthreads();
        if (m_live) {
          __half2 d_other[4];
          memcpy(d_other, &packed_other, sizeof(d_other));
          const __half2 *dg = (warp_m == 0) ? d_own : d_other;
          const __half2 *du = (warp_m == 0) ? d_other : d_own;
#pragma unroll
          for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
            if (r < blocks) {
              const __half *ar = as + r * ROW_BLOCK * P_LD + gq * NVFP4_GROUP;
              const uint4 a01 = *reinterpret_cast<const uint4 *>(ar);
              mma_decoded_pair_k8(cg[r], cu[r], a01, dg, du);
            }
          }
        }
        if (col_live) {
          decode_e2m1x8<FAST_PACK>(pw.y, sc2, d_own);
          off_g += WARP;
          if (g + 1 < groups) {
            pw = __ldg(w_ptr + off_g);
            sw = __ldg(s_ptr + off_g);
          }
          uint4 packed_own;
          memcpy(&packed_own, d_own, sizeof(packed_own));
          sh_b[b_write_idx] = packed_own;
        }
        __syncthreads();
        if (m_live) {
          packed_other = sh_b[b_read_idx];
        }
        __syncthreads();
        if (m_live) {
          __half2 d_other[4];
          memcpy(d_other, &packed_other, sizeof(d_other));
          const __half2 *dg = (warp_m == 0) ? d_own : d_other;
          const __half2 *du = (warp_m == 0) ? d_other : d_own;
#pragma unroll
          for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
            if (r < blocks) {
              const __half *ar = as + r * ROW_BLOCK * P_LD + gq * NVFP4_GROUP + HALVES_PER_VEC;
              const uint4 a23 = *reinterpret_cast<const uint4 *>(ar);
              mma_decoded_pair_k8(cg[r], cu[r], a23, dg, du);
            }
          }
        }
      }
      if (has_next_ch) {
        store_staged_padded_bounded<S>(sh_h + (buf ^ 1) * P_BUF, a_reg);
        __syncthreads();
      }
    }
  } else {
    uint2 pg = make_uint2(0, 0);
    uint2 pu = make_uint2(0, 0);
    unsigned int sg = 0;
    unsigned int su = 0;
    if (m_live) {
      pg = __ldg(reinterpret_cast<const uint2 *>(gate.weight) + off_g);
      pu = __ldg(reinterpret_cast<const uint2 *>(up.weight) + off_g);
      sg = __ldg(gate.scales + off_g);
      su = __ldg(up.scales + off_g);
    }
    __syncthreads();

    for (int ch = 0; ch < chunks; ++ch) {
      const int buf = ch & 1;
      const bool has_next_ch = (ch + 1 < chunks);
      if (has_next_ch) {
        load_token_rows_bounded<S>(a_reg, x, a_tok, k, (ch + 1) * KC);
      }
      const __half *as = sh_h + buf * P_BUF + (m0 + v100_sm70::mma884_a_row(lane)) * P_LD;
      if (m_live) {
#pragma unroll 1
        for (int gq = 0; gq < S::GROUPS; ++gq) {
          const int g = ch * S::GROUPS + gq;
          const __half2 scg = group_scale(sg);
          const __half2 scu = group_scale(su);
          __half2 dg[4];
          __half2 du[4];
          decode_e2m1x8<FAST_PACK>(pg.x, scg, dg);
          decode_e2m1x8<FAST_PACK>(pu.x, scu, du);
#pragma unroll
          for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
            if (r < blocks) {
              const __half *ar = as + r * ROW_BLOCK * P_LD + gq * NVFP4_GROUP;
              const uint4 a01 = *reinterpret_cast<const uint4 *>(ar);
              mma_decoded_pair_k8(cg[r], cu[r], a01, dg, du);
            }
          }
          decode_e2m1x8<FAST_PACK>(pg.y, scg, dg);
          decode_e2m1x8<FAST_PACK>(pu.y, scu, du);
          off_g += WARP;
          if (g + 1 < groups) {
            pg = __ldg(reinterpret_cast<const uint2 *>(gate.weight) + off_g);
            pu = __ldg(reinterpret_cast<const uint2 *>(up.weight) + off_g);
            sg = __ldg(gate.scales + off_g);
            su = __ldg(up.scales + off_g);
          }
#pragma unroll
          for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
            if (r < blocks) {
              const __half *ar = as + r * ROW_BLOCK * P_LD + gq * NVFP4_GROUP + HALVES_PER_VEC;
              const uint4 a23 = *reinterpret_cast<const uint4 *>(ar);
              mma_decoded_pair_k8(cg[r], cu[r], a23, dg, du);
            }
          }
        }
      }
      if (has_next_ch) {
        store_staged_padded_bounded<S>(sh_h + (buf ^ 1) * P_BUF, a_reg);
        __syncthreads();
      }
    }
  }

  float gate_scale[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float up_scale[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (m_live) {
    const size_t row0 = (size_t)tile.expert * n + col0;
    load_lane_scales(gate_scale, gate.global_scales, row0, lane);
    load_lane_scales(up_scale, up.global_scales, row0, lane);
  }
  __syncthreads();
  __half *sh_out = reinterpret_cast<__half *>(sh_raw);
  if (m_live) {
    const int warp_col = warp_n * TILE_ROWS;
#pragma unroll
    for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
      if (r < blocks) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int sc = v100_sm70::mma884_scale_slot(i);
          const float gf = cg[r][i] * DECODED_SCALE * gate_scale[sc];
          const float uf = cu[r][i] * DECODED_SCALE * up_scale[sc];
          const int row_out = m0 + r * ROW_BLOCK + v100_sm70::mma884_c_row(lane, i);
          const int col_out = warp_col + v100_sm70::mma884_c_col(lane, i);
          sh_out[row_out * OUT_HALF_LD_WN3 + col_out] = __float2half_rn(saturate_f16(clamped_swiglu_ff(gf, uf, limit)));
        }
      }
    }
  }
  __syncthreads();
  for (int v = tid; v < S::ROWS * OUT_ROW_VECS_WN3; v += S::THREADS) {
    const int row = v / OUT_ROW_VECS_WN3;
    const int vec = (v % OUT_ROW_VECS_WN3) * HALVES_PER_VEC;
    if (row < tile.rows && n0 + vec < n) {
      *reinterpret_cast<uint4 *>(act + (size_t)(tile.first + row) * n + n0 + vec) =
          *reinterpret_cast<const uint4 *>(sh_out + row * OUT_HALF_LD_WN3 + vec);
    }
  }
}

template <int WARPS_M, int KC, bool FAST_PACK = false>
__global__ void __launch_bounds__(Stage<WARPS_M, KC>::THREADS, Stage<WARPS_M, KC>::MIN_BLOCKS)
    glm5_prefill_down_slice_kernel(const __half *__restrict__ act, Nvfp4Experts down, Tiles t,
                                   const float *__restrict__ topk_weights, float *__restrict__ slice_buf, int tokens,
                                   int topk, int n, int k, int band_col_base, int band_cols) {
  using S = Stage<WARPS_M, KC>;
  constexpr int OUT_F32_BYTES = S::ROWS * OUT_F32_LD * static_cast<int>(sizeof(float));
  constexpr int W2_UNION_VEC4S = ((S::STAGE_BYTES >= OUT_F32_BYTES ? S::STAGE_BYTES : OUT_F32_BYTES) + 15) / 16;
  __shared__ __align__(16) uint4 sh_raw[W2_UNION_VEC4S];
  __shared__ int s_tok[S::ROWS];
  __shared__ float s_rw[S::ROWS];

  const int tile_id = static_cast<int>(blockIdx.x);
  if (tile_id >= __ldg(t.offsets + t.experts)) {
    return;
  }
  const Tile tile = find_tile(t, tile_id, S::ROWS);
  const int rows = min(tile.rows, S::ROWS);
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int warp_m = WARPS_M == 1 ? 0 : warp / WARPS_N;
  const int warp_n = WARPS_M == 1 ? warp : warp % WARPS_N;
  const int m0 = warp_m * WARP_M_ROWS;
  const int rem_rows = WARPS_M == 1 ? rows : rows - m0;
  const int blocks = rem_rows <= 0 ? 0 : min(WARP_ROW_BLOCKS, (rem_rows + ROW_BLOCK - 1) / ROW_BLOCK);
  const int groups = k / NVFP4_GROUP;
  const int slice_idx = static_cast<int>(blockIdx.y);
  const int local_n0 = slice_idx * BLOCK_COLS;
  const int col0 = band_col_base + local_n0 + warp_n * TILE_ROWS;
  const bool live = (WARPS_M == 1 || blocks > 0) && (local_n0 + warp_n * TILE_ROWS < band_cols);

  for (int r = tid; r < S::ROWS; r += S::THREADS) {
    if (r < rows) {
      const int route = __ldg(t.sorted + tile.first + r);
      s_tok[r] = route / topk;
      s_rw[r] = __ldg(topk_weights + route);
    } else {
      s_tok[r] = 0;
      s_rw[r] = 0.0f;
    }
  }

  const size_t row0 = (size_t)tile.expert * n + (live ? col0 : 0);
  const size_t off = tile_offset(row0, groups, lane);
  const uint2 *w = reinterpret_cast<const uint2 *>(down.weight) + off;
  const uint8_t *s = down.scales + off;

  float c[WARP_ROW_BLOCKS][8];
#pragma unroll
  for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      c[r][i] = 0.0f;
    }
  }

  uint4 a_reg[S::VECS];
  load_sorted_rows<S>(a_reg, act, tile.first, rows, k, 0);
  store_staged_idx17<S>(sh_raw, a_reg);

  uint2 p0 = make_uint2(0, 0);
  uint2 p1 = make_uint2(0, 0);
  unsigned int sc0 = 0;
  unsigned int sc1 = 0;
  if (live) {
    p0 = __ldg(w);
    p1 = __ldg(w + WARP);
    sc0 = __ldg(s);
    sc1 = __ldg(s + WARP);
  }
  __syncthreads();

  const int a_lane_row = v100_sm70::mma884_a_row(lane);
  const int a_base_off = ((m0 + a_lane_row) >> 2) * v100_sm70::SM70_SMEM_IDX17_STRIDE + (a_lane_row & 3) * 4;
  const int a_swz0 = a_lane_row & 2;
  const int a_swz1 = a_swz0 ^ 1;
  const int chunks = k / KC;
  for (int ch = 0; ch < chunks; ++ch) {
    const uint4 *stage_base = sh_raw + (ch & 1) * S::STAGE_VEC4S + a_base_off;
    const bool has_next_ch = (ch + 1 < chunks);
    if (has_next_ch) {
      load_sorted_rows<S>(a_reg, act, tile.first, rows, k, (ch + 1) * KC);
    }
    if (live) {
      __half2 d[8];
      decode_group<FAST_PACK>(p0, sc0, d);
      if (has_next_ch) {
        p0 = __ldg(w + (2 * ch + 2) * WARP);
        sc0 = __ldg(s + (2 * ch + 2) * WARP);
      }
#pragma unroll
      for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
        if (r < blocks) {
          const int swz = (r & 1) ? a_swz1 : a_swz0;
          const uint4 a01 = stage_base[r * ROW_BLOCK_IDX17_STEP + (0 ^ swz)];
          const uint4 a23 = stage_base[r * ROW_BLOCK_IDX17_STEP + (1 ^ swz)];
          mma_decoded_b(c[r], a01, a23, d);
        }
      }
      decode_group<FAST_PACK>(p1, sc1, d);
      if (has_next_ch) {
        p1 = __ldg(w + (2 * ch + 3) * WARP);
        sc1 = __ldg(s + (2 * ch + 3) * WARP);
      }
#pragma unroll
      for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
        if (r < blocks) {
          const int swz = (r & 1) ? a_swz1 : a_swz0;
          const uint4 a01 = stage_base[r * ROW_BLOCK_IDX17_STEP + (2 ^ swz)];
          const uint4 a23 = stage_base[r * ROW_BLOCK_IDX17_STEP + (3 ^ swz)];
          mma_decoded_b(c[r], a01, a23, d);
        }
      }
    }
    if (has_next_ch) {
      store_staged_idx17<S>(sh_raw + ((ch + 1) & 1) * S::STAGE_VEC4S, a_reg);
      __syncthreads();
    }
  }

  float scale[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (live) {
    load_lane_scales(scale, down.global_scales, row0, lane);
  }
  __syncthreads();

  float *sh_f32 = reinterpret_cast<float *>(sh_raw);
  if (live) {
    const int warp_col = warp_n * TILE_ROWS;
#pragma unroll
    for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
      if (r < blocks) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int row_out = m0 + r * ROW_BLOCK + v100_sm70::mma884_c_row(lane, i);
          if (row_out < rows) {
            const int sc_i = v100_sm70::mma884_scale_slot(i);
            const float val = c[r][i] * DECODED_SCALE * scale[sc_i] * s_rw[row_out];
            const int col_out = warp_col + v100_sm70::mma884_c_col(lane, i);
            sh_f32[row_out * OUT_F32_LD + col_out] = val;
          }
        }
      }
    }
  }
  __syncthreads();

  const size_t slice_base =
      static_cast<size_t>(slice_idx) * static_cast<size_t>(tokens) * static_cast<size_t>(BLOCK_COLS);
  for (int row = warp; row < rows; row += S::WARPS) {
    float *dst_row = slice_buf + slice_base + static_cast<size_t>(s_tok[row]) * BLOCK_COLS;
#pragma unroll
    for (int c_off = 0; c_off < BLOCK_COLS; c_off += WARP) {
      const int c_idx = c_off + lane;
      if (local_n0 + c_idx < band_cols) {
        atomicAdd(dst_row + c_idx, sh_f32[row * OUT_F32_LD + c_idx]);
      }
    }
  }
}

__global__ void __launch_bounds__(FINALIZE_THREADS)
    glm5_prefill_finalize_slice_kernel(float *__restrict__ slice_buf, const __half *__restrict__ add_src,
                                       __half *__restrict__ out, int tokens, int band_cols, int add_col_base,
                                       int add_stride, int out_col_base, int out_stride) {
  constexpr int VECS_PER_SLICE_ROW = BLOCK_COLS / FLOATS_PER_VEC;
  const int slice_idx = static_cast<int>(gridDim.y - 1u - blockIdx.y);
  const int idx = static_cast<int>(blockIdx.x) * FINALIZE_THREADS + static_cast<int>(threadIdx.x);
  const int tok = idx / VECS_PER_SLICE_ROW;
  if (tok >= tokens) {
    return;
  }
  const int local_c = (idx % VECS_PER_SLICE_ROW) * FLOATS_PER_VEC;
  const int rel_col = slice_idx * BLOCK_COLS + local_c;
  if (rel_col >= band_cols) {
    return;
  }

  float *sb_ptr =
      slice_buf +
      (static_cast<size_t>(slice_idx) * static_cast<size_t>(tokens) + static_cast<size_t>(tok)) * BLOCK_COLS + local_c;
  float4 acc = *reinterpret_cast<const float4 *>(sb_ptr);
  v100_sm70::st_global_cs_zero_v4_f32(sb_ptr);

  if (add_src != nullptr) {
    const __half *src_p = add_src + static_cast<size_t>(tok) * add_stride + add_col_base + rel_col;
    const uint2 packed = __ldg(reinterpret_cast<const uint2 *>(src_p));
    __half2 h01;
    __half2 h23;
    memcpy(&h01, &packed.x, sizeof(h01));
    memcpy(&h23, &packed.y, sizeof(h23));
    const float2 f01 = __half22float2(h01);
    const float2 f23 = __half22float2(h23);
    acc.x += f01.x;
    acc.y += f01.y;
    acc.z += f23.x;
    acc.w += f23.y;
  }

  const __half2 o01 = __floats2half2_rn(saturate_f16(acc.x), saturate_f16(acc.y));
  const __half2 o23 = __floats2half2_rn(saturate_f16(acc.z), saturate_f16(acc.w));
  uint2 out_packed;
  memcpy(&out_packed.x, &o01, sizeof(o01));
  memcpy(&out_packed.y, &o23, sizeof(o23));
  *reinterpret_cast<uint2 *>(out + static_cast<size_t>(tok) * out_stride + out_col_base + rel_col) = out_packed;
}

template <int WARPS_M, int WARPS_N_W2>
struct W2Stage {
  static constexpr int WARPS = WARPS_M * WARPS_N_W2;
  static constexpr int THREADS = WARPS * WARP;
  static constexpr int ROWS = WARPS_M * WARP_M_ROWS;
  static constexpr int COLS = WARPS_N_W2 * TILE_ROWS;
  static constexpr int ROW_VECS = STAGE_K_NARROW / HALVES_PER_VEC;
  static constexpr int STAGE_VEC4S = v100_sm70::smem_stage_vec4s(ROWS);
  static constexpr int TOTAL_A_VECS = ROWS * ROW_VECS;
  static constexpr int A_VECS_PER_THREAD = (TOTAL_A_VECS + THREADS - 1) / THREADS;
  static constexpr int STAGE_BYTES = 2 * STAGE_VEC4S * static_cast<int>(sizeof(uint4));
  static constexpr int OUT_HALF_LD = COLS + SMEM_PAD;
  static constexpr int OUT_HALF_BYTES = ROWS * OUT_HALF_LD * static_cast<int>(sizeof(__half));
  static constexpr int W2_UNION_VEC4S = ((STAGE_BYTES >= OUT_HALF_BYTES ? STAGE_BYTES : OUT_HALF_BYTES) + 15) / 16;
  static constexpr int MIN_CTA = (WARPS_M == 2) ? W2_MIN_CTA_M64 : W2_MIN_CTA_M32;
};

static_assert(W2Stage<2, W2_WARPS_N>::W2_UNION_VEC4S * static_cast<int>(sizeof(uint4)) +
                      W2Stage<2, W2_WARPS_N>::ROWS * static_cast<int>(sizeof(float)) <=
                  48 * 1024,
              "atomic-free W2 CTA must stay within 48 KB SMEM");

template <int WARPS_M, int WARPS_N_W2, int SLICE_LOOP = 1, bool F16_ATOMIC = false, bool FAST_PACK = false>
__global__ void __launch_bounds__(W2Stage<WARPS_M, WARPS_N_W2>::THREADS, W2Stage<WARPS_M, WARPS_N_W2>::MIN_CTA)
    glm5_prefill_down_preload_kernel(const __half *__restrict__ act, Nvfp4Experts down, Tiles t,
                                     const float *__restrict__ topk_weights, __half *__restrict__ sorted_out,
                                     int pass_stride_cols, int n, int k, int pass_col_base, int pass_col_count,
                                     int total_slices, int topk) {
  using S = W2Stage<WARPS_M, WARPS_N_W2>;
  extern __shared__ uint4 sh_dyn[];
  __shared__ float s_rw[S::ROWS];
  __shared__ int s_tok[F16_ATOMIC ? S::ROWS : 1];

  const int tile_id = static_cast<int>(blockIdx.x);
  if (tile_id >= __ldg(t.offsets + t.experts)) {
    return;
  }
  const Tile tile = find_tile(t, tile_id, S::ROWS);
  const int rows = min(tile.rows, S::ROWS);
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int warp_m = WARPS_M == 1 ? 0 : warp / WARPS_N_W2;
  const int warp_n = WARPS_M == 1 ? warp : warp % WARPS_N_W2;
  const int m0 = warp_m * WARP_M_ROWS;
  const int rem_rows = WARPS_M == 1 ? rows : rows - m0;
  const int blocks = rem_rows <= 0 ? 0 : min(WARP_ROW_BLOCKS, (rem_rows + ROW_BLOCK - 1) / ROW_BLOCK);

  for (int r = tid; r < S::ROWS; r += S::THREADS) {
    if (r < rows) {
      const int route = __ldg(t.sorted + tile.first + r);
      s_rw[r] = __ldg(topk_weights + route);
      if constexpr (F16_ATOMIC) {
        s_tok[r] = route / topk;
      }
    } else {
      s_rw[r] = 0.0f;
      if constexpr (F16_ATOMIC) {
        s_tok[r] = 0;
      }
    }
  }

  const int act_row_vecs = k / HALVES_PER_VEC;
  // Odd uint4 stride makes all 8 mma.m8n8k4 rows hit disjoint 4-bank slices (0 LDS.128 conflicts).
  const int act_ld_vecs = act_row_vecs | 1;
  const int pad_rows = ((rows + ROW_BLOCK - 1) / ROW_BLOCK) * ROW_BLOCK;
  for (int row = warp; row < pad_rows; row += S::WARPS) {
    uint4 *dst = sh_dyn + row * act_ld_vecs;
    if (row < rows) {
      const uint4 *src = reinterpret_cast<const uint4 *>(act + static_cast<size_t>(tile.first + row) * k);
      for (int vc = lane; vc < act_row_vecs; vc += WARP) {
        dst[vc] = __ldg(src + vc);
      }
    } else {
      for (int vc = lane; vc < act_row_vecs; vc += WARP) {
        dst[vc] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  __syncthreads();

  const int groups16 = k / NVFP4_GROUP;
  const int row_step = ROW_BLOCK * act_ld_vecs;
  const uint4 *sh_a_base = sh_dyn + (m0 + v100_sm70::mma884_a_row(lane)) * act_ld_vecs;
  // Keep act intact in sh_dyn when looping across multiple 256-col slices; overlap when SLICE_LOOP == 1.
  __half *sh_h = reinterpret_cast<__half *>(SLICE_LOOP > 1 ? (sh_dyn + S::ROWS * act_ld_vecs) : sh_dyn);
  const int slice_base_idx = static_cast<int>(blockIdx.y) * SLICE_LOOP;
  const int warp_col = warp_n * TILE_ROWS;
  const int c8 = lane * HALVES_PER_VEC;

#pragma unroll 1
  for (int sl = 0; sl < SLICE_LOOP; ++sl) {
    const int slice_idx = slice_base_idx + sl;
    if (slice_idx >= total_slices) {
      break;
    }
    const int slice_col_base = slice_idx * S::COLS;
    const int local_col0 = slice_col_base + warp_n * TILE_ROWS;
    const int global_col0 = pass_col_base + local_col0;
    const bool live = (WARPS_M == 1 || blocks > 0) && (local_col0 < pass_col_count) && (global_col0 < n);

    const size_t row0 = static_cast<size_t>(tile.expert) * n + static_cast<size_t>(live ? global_col0 : 0);
    const size_t off = tile_offset(row0, groups16, lane);
    const uint2 *wp = reinterpret_cast<const uint2 *>(down.weight) + off;
    const uint8_t *sp = down.scales + off;

    float c[WARP_ROW_BLOCKS][8];
#pragma unroll
    for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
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
#pragma unroll 1
      for (int g = 0; g < groups16; ++g) {
        __half2 d[8];
        decode_group<FAST_PACK>(p, sc, d);
        if (g + 1 < groups16) {
          p = __ldg(wp + (g + 1) * WARP);
          sc = __ldg(sp + (g + 1) * WARP);
        }
        const uint4 *ar = sh_a_base + g * 2;
#pragma unroll
        for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
          if (r < blocks) {
            const uint4 a01 = ar[r * row_step];
            const uint4 a23 = ar[r * row_step + 1];
            mma_decoded_b(c[r], a01, a23, d);
          }
        }
      }
    }

    float scale[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (live) {
      load_lane_scales(scale, down.global_scales, row0, lane);
#pragma unroll
      for (int si = 0; si < 4; ++si) {
        scale[si] *= DECODED_SCALE;
      }
    }
    if constexpr (SLICE_LOOP == 1) {
      __syncthreads();
    }

    const int rem_cols = pass_col_count - (slice_col_base + c8);
    const int rem_global = n - (pass_col_base + slice_col_base + c8);
    const int valid_cols = rem_cols < rem_global ? rem_cols : rem_global;
    const auto store_epi_rows = [&](int row_base, int half_rows) {
      if (valid_cols >= HALVES_PER_VEC) {
        for (int lr = warp; lr < half_rows; lr += S::WARPS) {
          const int abs_row = row_base + lr;
          const uint4 v = *reinterpret_cast<const uint4 *>(sh_h + lr * S::OUT_HALF_LD + c8);
          if constexpr (F16_ATOMIC) {
            __half *dst = sorted_out + static_cast<size_t>(s_tok[abs_row]) * pass_stride_cols + slice_col_base + c8;
            const __half2 *h2 = reinterpret_cast<const __half2 *>(&v);
            __half2 *dst2 = reinterpret_cast<__half2 *>(dst);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              atomic_add_half2(dst2 + p, h2[p]);
            }
          } else {
            __half *dst =
                sorted_out + static_cast<size_t>(tile.first + abs_row) * pass_stride_cols + slice_col_base + c8;
            asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                         :
                         : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                         : "memory");
          }
        }
      } else if (valid_cols >= FLOATS_PER_VEC) {
        for (int lr = warp; lr < half_rows; lr += S::WARPS) {
          const int abs_row = row_base + lr;
          const uint2 v = *reinterpret_cast<const uint2 *>(sh_h + lr * S::OUT_HALF_LD + c8);
          if constexpr (F16_ATOMIC) {
            __half *dst = sorted_out + static_cast<size_t>(s_tok[abs_row]) * pass_stride_cols + slice_col_base + c8;
            const __half2 *h2 = reinterpret_cast<const __half2 *>(&v);
            __half2 *dst2 = reinterpret_cast<__half2 *>(dst);
            atomic_add_half2(dst2, h2[0]);
            atomic_add_half2(dst2 + 1, h2[1]);
          } else {
            __half *dst =
                sorted_out + static_cast<size_t>(tile.first + abs_row) * pass_stride_cols + slice_col_base + c8;
            *reinterpret_cast<uint2 *>(dst) = v;
          }
        }
      }
    };

    // Two half-height epilogue passes halve SMEM so both M=32 (48 KiB, 2 CTAs) and M=64 (81.5 KiB <= 96 KiB) fit.
    if constexpr (WARPS_M == 1 && SLICE_LOOP > 1) {
      for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int r_base = half_idx * 2;
        const int row_base = half_idx * (2 * ROW_BLOCK);
        if (live) {
#pragma unroll
          for (int dr = 0; dr < 2; ++dr) {
            const int r = r_base + dr;
            if (r < blocks) {
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                const int local_r = dr * ROW_BLOCK + v100_sm70::mma884_c_row(lane, i);
                const int row_out = row_base + local_r;
                if (row_out < rows) {
                  const int sc_i = v100_sm70::mma884_scale_slot(i);
                  const float val = __fmul_rn(__fmul_rn(c[r][i], scale[sc_i]), s_rw[row_out]);
                  sh_h[local_r * S::OUT_HALF_LD + warp_col + v100_sm70::mma884_c_col(lane, i)] =
                      __float2half_rn(saturate_f16(val));
                }
              }
            }
          }
        }
        __syncthreads();
        const int half_rows = min(2 * ROW_BLOCK, max(0, rows - row_base));
        store_epi_rows(row_base, half_rows);
        if (half_idx == 0) {
          __syncthreads();
        }
      }
    } else if constexpr (WARPS_M == 2 && SLICE_LOOP > 1) {
      if (warp_m == 0 && live) {
#pragma unroll
        for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
          if (r < blocks) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int local_r = r * ROW_BLOCK + v100_sm70::mma884_c_row(lane, i);
              if (local_r < rows) {
                const int sc_i = v100_sm70::mma884_scale_slot(i);
                const float val = __fmul_rn(__fmul_rn(c[r][i], scale[sc_i]), s_rw[local_r]);
                sh_h[local_r * S::OUT_HALF_LD + warp_col + v100_sm70::mma884_c_col(lane, i)] =
                    __float2half_rn(saturate_f16(val));
              }
            }
          }
        }
      }
      __syncthreads();
      store_epi_rows(0, min(WARP_M_ROWS, rows));
      if (rows > WARP_M_ROWS) {
        __syncthreads();
        if (warp_m == 1 && live) {
#pragma unroll
          for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
            if (r < blocks) {
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                const int local_r = r * ROW_BLOCK + v100_sm70::mma884_c_row(lane, i);
                const int row_out = WARP_M_ROWS + local_r;
                if (row_out < rows) {
                  const int sc_i = v100_sm70::mma884_scale_slot(i);
                  const float val = __fmul_rn(__fmul_rn(c[r][i], scale[sc_i]), s_rw[row_out]);
                  sh_h[local_r * S::OUT_HALF_LD + warp_col + v100_sm70::mma884_c_col(lane, i)] =
                      __float2half_rn(saturate_f16(val));
                }
              }
            }
          }
        }
        __syncthreads();
        store_epi_rows(WARP_M_ROWS, rows - WARP_M_ROWS);
      }
    } else {
      if (live) {
#pragma unroll
        for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
          if (r < blocks) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int row_out = m0 + r * ROW_BLOCK + v100_sm70::mma884_c_row(lane, i);
              if (row_out < rows) {
                const int sc_i = v100_sm70::mma884_scale_slot(i);
                const float val = __fmul_rn(__fmul_rn(c[r][i], scale[sc_i]), s_rw[row_out]);
                sh_h[row_out * S::OUT_HALF_LD + warp_col + v100_sm70::mma884_c_col(lane, i)] =
                    __float2half_rn(saturate_f16(val));
              }
            }
          }
        }
      }
      __syncthreads();
      store_epi_rows(0, rows);
    }
    if constexpr (SLICE_LOOP > 1) {
      if (sl + 1 < SLICE_LOOP) {
        __syncthreads();
      }
    }
  }
}

template <int WARPS_M, int WARPS_N_W2, bool FAST_PACK = false>
__global__ void __launch_bounds__(W2Stage<WARPS_M, WARPS_N_W2>::THREADS, W2Stage<WARPS_M, WARPS_N_W2>::MIN_CTA)
    glm5_prefill_down_stream_kernel(const __half *__restrict__ act, Nvfp4Experts down, Tiles t,
                                    const float *__restrict__ topk_weights, __half *__restrict__ sorted_out,
                                    int pass_stride_cols, int n, int k, int pass_col_base, int pass_col_count) {
  using S = W2Stage<WARPS_M, WARPS_N_W2>;
  __shared__ __align__(16) uint4 sh_raw[S::W2_UNION_VEC4S];
  __shared__ float s_rw[S::ROWS];

  const int tile_id = static_cast<int>(blockIdx.x);
  if (tile_id >= __ldg(t.offsets + t.experts)) {
    return;
  }
  const Tile tile = find_tile(t, tile_id, S::ROWS);
  const int rows = min(tile.rows, S::ROWS);
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int warp_m = WARPS_M == 1 ? 0 : warp / WARPS_N_W2;
  const int warp_n = WARPS_M == 1 ? warp : warp % WARPS_N_W2;
  const int m0 = warp_m * WARP_M_ROWS;
  const int rem_rows = WARPS_M == 1 ? rows : rows - m0;
  const int blocks = rem_rows <= 0 ? 0 : min(WARP_ROW_BLOCKS, (rem_rows + ROW_BLOCK - 1) / ROW_BLOCK);
  const int slice_idx = static_cast<int>(blockIdx.y);
  const int slice_col_base = slice_idx * S::COLS;
  const int local_col0 = slice_col_base + warp_n * TILE_ROWS;
  const int global_col0 = pass_col_base + local_col0;
  const bool live = (WARPS_M == 1 || blocks > 0) && (local_col0 < pass_col_count) && (global_col0 < n);

  for (int r = tid; r < S::ROWS; r += S::THREADS) {
    s_rw[r] = (r < rows) ? __ldg(topk_weights + __ldg(t.sorted + tile.first + r)) : 0.0f;
  }

  const int groups32 = k / STAGE_K_NARROW;
  const int groups16 = groups32 * 2;
  const size_t row0 = static_cast<size_t>(tile.expert) * n + static_cast<size_t>(live ? global_col0 : 0);
  const size_t off = tile_offset(row0, groups16, lane);
  const uint2 *wp = reinterpret_cast<const uint2 *>(down.weight) + off;
  const uint8_t *sp = down.scales + off;

  float c[WARP_ROW_BLOCKS][8];
#pragma unroll
  for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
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
      const int a_row = vi / S::ROW_VECS;
      const int a_slot4 = vi & (S::ROW_VECS - 1);
      a_reg[ai] = (a_row < rows)
                      ? __ldg(reinterpret_cast<const uint4 *>(
                            act + static_cast<size_t>(tile.first + a_row) * k + a_slot4 * HALVES_PER_VEC))
                      : make_uint4(0u, 0u, 0u, 0u);
      sh_raw[v100_sm70::smem_idx17(a_row, a_slot4)] = a_reg[ai];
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

  const int a_lane_row = v100_sm70::mma884_a_row(lane);
  const int a_base_off = ((m0 + a_lane_row) >> 2) * v100_sm70::SM70_SMEM_IDX17_STRIDE + (a_lane_row & 3) * 4;
  const int a_swz0 = a_lane_row & 2;
  const int a_swz1 = a_swz0 ^ 1;
  for (int ch = 0; ch < groups32; ++ch) {
    const uint4 *stage_base = sh_raw + (ch & 1) * S::STAGE_VEC4S + a_base_off;
    const bool has_next = (ch + 1 < groups32);
    if (has_next) {
#pragma unroll
      for (int ai = 0; ai < S::A_VECS_PER_THREAD; ++ai) {
        const int vi = tid + ai * S::THREADS;
        if (vi < S::TOTAL_A_VECS) {
          const int a_row = vi / S::ROW_VECS;
          const int a_slot4 = vi & (S::ROW_VECS - 1);
          a_reg[ai] = (a_row < rows)
                          ? __ldg(reinterpret_cast<const uint4 *>(act + static_cast<size_t>(tile.first + a_row) * k +
                                                                  (ch + 1) * STAGE_K_NARROW + a_slot4 * HALVES_PER_VEC))
                          : make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    if (live) {
      __half2 d[8];
      decode_group<FAST_PACK>(p0, sc_pair & 0xffu, d);
      if (has_next) {
        p0 = __ldg(wp + (2 * ch + 2) * WARP);
      }
#pragma unroll
      for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
        if (r < blocks) {
          const int swz = (r & 1) ? a_swz1 : a_swz0;
          const uint4 a01 = stage_base[r * ROW_BLOCK_IDX17_STEP + (0 ^ swz)];
          const uint4 a23 = stage_base[r * ROW_BLOCK_IDX17_STEP + (1 ^ swz)];
          mma_decoded_b(c[r], a01, a23, d);
        }
      }
      decode_group<FAST_PACK>(p1, sc_pair >> 8, d);
      if (has_next) {
        p1 = __ldg(wp + (2 * ch + 3) * WARP);
        sc_pair = static_cast<unsigned int>(__ldg(sp + (2 * ch + 2) * WARP)) |
                  (static_cast<unsigned int>(__ldg(sp + (2 * ch + 3) * WARP)) << 8);
      }
#pragma unroll
      for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
        if (r < blocks) {
          const int swz = (r & 1) ? a_swz1 : a_swz0;
          const uint4 a01 = stage_base[r * ROW_BLOCK_IDX17_STEP + (2 ^ swz)];
          const uint4 a23 = stage_base[r * ROW_BLOCK_IDX17_STEP + (3 ^ swz)];
          mma_decoded_b(c[r], a01, a23, d);
        }
      }
    }
    if (has_next) {
#pragma unroll
      for (int ai = 0; ai < S::A_VECS_PER_THREAD; ++ai) {
        const int vi = tid + ai * S::THREADS;
        if (vi < S::TOTAL_A_VECS) {
          const int a_row = vi / S::ROW_VECS;
          const int a_slot4 = vi & (S::ROW_VECS - 1);
          sh_raw[((ch + 1) & 1) * S::STAGE_VEC4S + v100_sm70::smem_idx17(a_row, a_slot4)] = a_reg[ai];
        }
      }
      __syncthreads();
    }
  }

  float scale[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (live) {
    load_lane_scales(scale, down.global_scales, row0, lane);
#pragma unroll
    for (int si = 0; si < 4; ++si) {
      scale[si] *= DECODED_SCALE;
    }
  }
  __syncthreads();

  __half *sh_h = reinterpret_cast<__half *>(sh_raw);
  if (live) {
    const int warp_col = warp_n * TILE_ROWS;
#pragma unroll
    for (int r = 0; r < WARP_ROW_BLOCKS; ++r) {
      if (r < blocks) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int row_out = m0 + r * ROW_BLOCK + v100_sm70::mma884_c_row(lane, i);
          if (row_out < rows) {
            const int sc_i = v100_sm70::mma884_scale_slot(i);
            const float val = __fmul_rn(__fmul_rn(c[r][i], scale[sc_i]), s_rw[row_out]);
            sh_h[row_out * S::OUT_HALF_LD + warp_col + v100_sm70::mma884_c_col(lane, i)] =
                __float2half_rn(saturate_f16(val));
          }
        }
      }
    }
  }
  __syncthreads();

  const int c8 = lane * HALVES_PER_VEC;
  const int rem_cols = pass_col_count - (slice_col_base + c8);
  const int rem_global = n - (pass_col_base + slice_col_base + c8);
  const int valid_cols = rem_cols < rem_global ? rem_cols : rem_global;
  if (valid_cols >= HALVES_PER_VEC) {
    for (int row = warp; row < rows; row += S::WARPS) {
      __half *dst = sorted_out + static_cast<size_t>(tile.first + row) * pass_stride_cols + slice_col_base + c8;
      const uint4 v = *reinterpret_cast<const uint4 *>(sh_h + row * S::OUT_HALF_LD + c8);
      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                   :
                   : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                   : "memory");
    }
  } else if (valid_cols >= FLOATS_PER_VEC) {
    for (int row = warp; row < rows; row += S::WARPS) {
      __half *dst = sorted_out + static_cast<size_t>(tile.first + row) * pass_stride_cols + slice_col_base + c8;
      *reinterpret_cast<uint2 *>(dst) = *reinterpret_cast<const uint2 *>(sh_h + row * S::OUT_HALF_LD + c8);
    }
  }
}

__global__ void __launch_bounds__(UNPERM_THREADS)
    glm5_prefill_unpermute_sum_kernel(const __half *__restrict__ sorted_out, const int32_t *__restrict__ route_pos,
                                      const __half *add_src, __half *out, int tokens, int topk, int band_cols,
                                      int band_col_off, int pass_col_count, int pass_stride_cols, int add_col_base,
                                      int add_stride, int out_col_base, int out_stride, int chunks_per_row) {
  const int global_warp = static_cast<int>(blockIdx.x) * UNPERM_WARPS + (static_cast<int>(threadIdx.x) / WARP);
  const int lane = static_cast<int>(threadIdx.x) % WARP;
  const int tok = global_warp / chunks_per_row;
  if (tok >= tokens) {
    return;
  }
  const int chunk_idx = global_warp % chunks_per_row;
  const int pass_c = chunk_idx * UNPERM_WARP_COLS + lane * FLOATS_PER_VEC;
  const int rel_col = band_col_off + pass_c;
  const bool col_valid = (pass_c < pass_col_count) && (rel_col < band_cols);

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
      __half2 h01;
      __half2 h23;
      memcpy(&h01, &raw.x, sizeof(h01));
      memcpy(&h23, &raw.y, sizeof(h23));
      const float2 f01 = __half22float2(h01);
      const float2 f23 = __half22float2(h23);
      acc0 += f01.x;
      acc1 += f01.y;
      acc2 += f23.x;
      acc3 += f23.y;
    }
  }
  if (!col_valid) {
    return;
  }

  if (add_src != nullptr) {
    const uint2 sraw =
        __ldg(reinterpret_cast<const uint2 *>(add_src + static_cast<size_t>(tok) * add_stride + add_col_base + rel_col));
    __half2 s01h;
    __half2 s23h;
    memcpy(&s01h, &sraw.x, sizeof(s01h));
    memcpy(&s23h, &sraw.y, sizeof(s23h));
    const float2 s01 = __half22float2(s01h);
    const float2 s23 = __half22float2(s23h);
    acc0 += s01.x;
    acc1 += s01.y;
    acc2 += s23.x;
    acc3 += s23.y;
  }

  const __half2 o01 = __floats2half2_rn(saturate_f16(acc0), saturate_f16(acc1));
  const __half2 o23 = __floats2half2_rn(saturate_f16(acc2), saturate_f16(acc3));
  uint2 packed;
  memcpy(&packed.x, &o01, sizeof(o01));
  memcpy(&packed.y, &o23, sizeof(o23));
  *reinterpret_cast<uint2 *>(out + static_cast<size_t>(tok) * out_stride + out_col_base + rel_col) = packed;
}

__global__ void __launch_bounds__(UNPERM_THREADS)
    glm5_prefill_unpermute_sum_u4_kernel(const __half *__restrict__ sorted_out, const int32_t *__restrict__ route_pos,
                                         const __half *add_src, __half *out, int tokens, int topk, int band_cols,
                                         int band_col_off, int pass_col_count, int pass_stride_cols, int add_col_base,
                                         int add_stride, int out_col_base, int out_stride, int chunks_per_row) {
  constexpr int UNPERM_WARP_COLS_U4 = WARP * HALVES_PER_VEC;
  const int global_warp = static_cast<int>(blockIdx.x) * UNPERM_WARPS + (static_cast<int>(threadIdx.x) / WARP);
  const int lane = static_cast<int>(threadIdx.x) % WARP;
  const int tok = global_warp / chunks_per_row;
  if (tok >= tokens) {
    return;
  }
  const int chunk_idx = global_warp % chunks_per_row;
  const int pass_c = chunk_idx * UNPERM_WARP_COLS_U4 + lane * HALVES_PER_VEC;
  const int rel_col = band_col_off + pass_c;
  const bool col_valid = (pass_c < pass_col_count) && (rel_col < band_cols);

  int p_cached = -1;
  if (topk <= WARP && lane < topk) {
    p_cached = __ldg(route_pos + static_cast<size_t>(tok) * topk + lane);
  }

  float a0 = 0.0f;
  float a1 = 0.0f;
  float a2 = 0.0f;
  float a3 = 0.0f;
  float a4 = 0.0f;
  float a5 = 0.0f;
  float a6 = 0.0f;
  float a7 = 0.0f;
  for (int k = 0; k < topk; ++k) {
    const int pos = (topk <= WARP) ? __shfl_sync(FULL_MASK, p_cached, k)
                                   : __ldg(route_pos + static_cast<size_t>(tok) * topk + k);
    if (pos >= 0 && col_valid) {
      const uint4 raw =
          __ldg(reinterpret_cast<const uint4 *>(sorted_out + static_cast<size_t>(pos) * pass_stride_cols + pass_c));
      const __half2 *h = reinterpret_cast<const __half2 *>(&raw);
      const float2 f0 = __half22float2(h[0]);
      const float2 f1 = __half22float2(h[1]);
      const float2 f2 = __half22float2(h[2]);
      const float2 f3 = __half22float2(h[3]);
      a0 += f0.x;
      a1 += f0.y;
      a2 += f1.x;
      a3 += f1.y;
      a4 += f2.x;
      a5 += f2.y;
      a6 += f3.x;
      a7 += f3.y;
    }
  }
  if (!col_valid) {
    return;
  }

  if (add_src != nullptr) {
    const uint4 sraw =
        __ldg(reinterpret_cast<const uint4 *>(add_src + static_cast<size_t>(tok) * add_stride + add_col_base + rel_col));
    const __half2 *sh = reinterpret_cast<const __half2 *>(&sraw);
    const float2 s0 = __half22float2(sh[0]);
    const float2 s1 = __half22float2(sh[1]);
    const float2 s2 = __half22float2(sh[2]);
    const float2 s3 = __half22float2(sh[3]);
    a0 += s0.x;
    a1 += s0.y;
    a2 += s1.x;
    a3 += s1.y;
    a4 += s2.x;
    a5 += s2.y;
    a6 += s3.x;
    a7 += s3.y;
  }

  uint4 packed;
  __half2 *oh = reinterpret_cast<__half2 *>(&packed);
  oh[0] = __floats2half2_rn(saturate_f16(a0), saturate_f16(a1));
  oh[1] = __floats2half2_rn(saturate_f16(a2), saturate_f16(a3));
  oh[2] = __floats2half2_rn(saturate_f16(a4), saturate_f16(a5));
  oh[3] = __floats2half2_rn(saturate_f16(a6), saturate_f16(a7));
  *reinterpret_cast<uint4 *>(out + static_cast<size_t>(tok) * out_stride + out_col_base + rel_col) = packed;
}

__global__ void __launch_bounds__(INIT_BAND_THREADS)
    glm5_prefill_init_band_kernel(const __half *__restrict__ add_src, __half *__restrict__ out, int tokens, int cols,
                                  int add_col_base, int add_stride, int out_col_base, int out_stride) {
  const int row_vecs = cols / HALVES_PER_VEC;
  const size_t total = static_cast<size_t>(tokens) * static_cast<size_t>(row_vecs);
  const size_t step = static_cast<size_t>(gridDim.x) * INIT_BAND_THREADS;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * INIT_BAND_THREADS + threadIdx.x; idx < total; idx += step) {
    const int tok = static_cast<int>(idx / row_vecs);
    const int col = static_cast<int>(idx % row_vecs) * HALVES_PER_VEC;
    const uint4 v =
        add_src != nullptr
            ? __ldg(reinterpret_cast<const uint4 *>(add_src + static_cast<size_t>(tok) * add_stride + add_col_base + col))
            : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4 *>(out + static_cast<size_t>(tok) * out_stride + out_col_base + col) = v;
  }
}

template <typename KernelFn>
static void ensure_max_smem_carveout(KernelFn kernel, std::atomic<uint32_t> &configured_mask,
                                     bool extend_dyn_smem = false) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
    return;
  }
  const uint32_t bit = 1u << static_cast<unsigned int>(dev);
  if ((configured_mask.load(std::memory_order_relaxed) & bit) != 0u) {
    return;
  }
  if (extend_dyn_smem &&
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, W2_MAX_DYN_SMEM) != cudaSuccess) {
    return;
  }
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, W2_SMEM_CARVEOUT_MAX) ==
      cudaSuccess) {
    configured_mask.fetch_or(bit, std::memory_order_relaxed);
  }
}

__device__ __forceinline__ int map_local_expert(int global_e, int expert_base, int expert_stride, int experts) {
  const int rel = global_e - expert_base;
  if (rel < 0) {
    return -1;
  }
  int local_e;
  if (expert_stride <= 1) {
    local_e = rel;
  } else if (expert_stride == 2) {
    if ((rel & 1) != 0) {
      return -1;
    }
    local_e = rel >> 1;
  } else {
    if (rel % expert_stride != 0) {
      return -1;
    }
    local_e = rel / expert_stride;
  }
  return local_e < experts ? local_e : -1;
}

__global__ void __launch_bounds__(DISPATCH_THREADS)
    glm5_prefill_count_kernel(const uint32_t *__restrict__ ids, int32_t *__restrict__ counts, int routes,
                              int expert_base, int expert_stride, int experts) {
  if (experts <= DISPATCH_PRIV_MAX_EXPERTS) {
    __shared__ int32_t s_counts[DISPATCH_PRIV_MAX_EXPERTS];
    for (int e = threadIdx.x; e < experts; e += DISPATCH_THREADS) {
      s_counts[e] = 0;
    }
    __syncthreads();
    const int stride = gridDim.x * DISPATCH_THREADS;
    for (int i = blockIdx.x * DISPATCH_THREADS + threadIdx.x; i < routes; i += stride) {
      const int e = map_local_expert(static_cast<int>(ids[i]), expert_base, expert_stride, experts);
      if (e >= 0) {
        atomicAdd(s_counts + e, 1);
      }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < experts; e += DISPATCH_THREADS) {
      const int c = s_counts[e];
      if (c > 0) {
        atomicAdd(counts + e, c);
      }
    }
    return;
  }
  const int stride = gridDim.x * DISPATCH_THREADS;
  for (int i = blockIdx.x * DISPATCH_THREADS + threadIdx.x; i < routes; i += stride) {
    const int e = map_local_expert(static_cast<int>(ids[i]), expert_base, expert_stride, experts);
    if (e >= 0) {
      atomicAdd(counts + e, 1);
    }
  }
}

__global__ void __launch_bounds__(DISPATCH_THREADS)
    glm5_prefill_bounds_kernel(const int32_t *__restrict__ counts, int32_t *__restrict__ cursors,
                               int32_t *__restrict__ bounds, int32_t *__restrict__ gate_up_tiles,
                               int32_t *__restrict__ down_tiles, int32_t *__restrict__ gu_tile_expert,
                               int32_t *__restrict__ dn_tile_expert, int experts, int gate_up_rows, int down_rows) {
  __shared__ int warp_rows[DISPATCH_WARPS];
  __shared__ int warp_gu[DISPATCH_WARPS];
  __shared__ int warp_dn[DISPATCH_WARPS];
  __shared__ int carry[3];
  __shared__ uint64_t s_key[DISPATCH_PRIV_MAX_EXPERTS];

  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const bool use_lpt = experts <= DISPATCH_PRIV_MAX_EXPERTS;
  if (tid < 3) {
    carry[tid] = 0;
  }
  __syncthreads();

  for (int e0 = 0; e0 < experts; e0 += DISPATCH_THREADS) {
    const int e = e0 + tid;
    const int rows = e < experts ? counts[e] : 0;
    const int gu = (!use_lpt && e < experts) ? (rows + gate_up_rows - 1) / gate_up_rows : 0;
    const int dn = (!use_lpt && e < experts) ? (rows + down_rows - 1) / down_rows : 0;

    int r_inc = rows;
    int g_inc = gu;
    int d_inc = dn;
#pragma unroll
    for (int off = 1; off < WARP; off <<= 1) {
      const int nr = __shfl_up_sync(FULL_MASK, r_inc, off);
      const int ng = __shfl_up_sync(FULL_MASK, g_inc, off);
      const int nd = __shfl_up_sync(FULL_MASK, d_inc, off);
      if (lane >= off) {
        r_inc += nr;
        g_inc += ng;
        d_inc += nd;
      }
    }
    if (lane == WARP - 1) {
      warp_rows[warp] = r_inc;
      warp_gu[warp] = g_inc;
      warp_dn[warp] = d_inc;
    }
    __syncthreads();

    if (warp == 0) {
      int wr = lane < DISPATCH_WARPS ? warp_rows[lane] : 0;
      int wg = lane < DISPATCH_WARPS ? warp_gu[lane] : 0;
      int wd = lane < DISPATCH_WARPS ? warp_dn[lane] : 0;
#pragma unroll
      for (int off = 1; off < DISPATCH_WARPS; off <<= 1) {
        const int nr = __shfl_up_sync(FULL_MASK, wr, off);
        const int ng = __shfl_up_sync(FULL_MASK, wg, off);
        const int nd = __shfl_up_sync(FULL_MASK, wd, off);
        if (lane >= off) {
          wr += nr;
          wg += ng;
          wd += nd;
        }
      }
      if (lane < DISPATCH_WARPS) {
        warp_rows[lane] = wr;
        warp_gu[lane] = wg;
        warp_dn[lane] = wd;
      }
    }
    __syncthreads();

    const int base_r = carry[0] + (warp > 0 ? warp_rows[warp - 1] : 0) + (r_inc - rows);
    const int base_g = carry[1] + (warp > 0 ? warp_gu[warp - 1] : 0) + (g_inc - gu);
    const int base_d = carry[2] + (warp > 0 ? warp_dn[warp - 1] : 0) + (d_inc - dn);
    if (e < experts) {
      bounds[e] = base_r;
      cursors[e] = base_r;
      if (!use_lpt) {
        gate_up_tiles[e] = base_g;
        down_tiles[e] = base_d;
        for (int t = 0; t < gu; ++t) {
          gu_tile_expert[base_g + t] = e;
        }
        for (int t = 0; t < dn; ++t) {
          dn_tile_expert[base_d + t] = e;
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      carry[0] += warp_rows[DISPATCH_WARPS - 1];
      if (!use_lpt) {
        carry[1] += warp_gu[DISPATCH_WARPS - 1];
        carry[2] += warp_dn[DISPATCH_WARPS - 1];
      }
    }
    __syncthreads();
  }

  if (use_lpt) {
    int sort_n = WARP;
    while (sort_n < experts) {
      sort_n <<= 1;
    }
    // Descending by count; invert expert id in low 16 bits for deterministic ascending tie-break.
    for (int i = tid; i < sort_n; i += DISPATCH_THREADS) {
      s_key[i] = i < experts
                     ? ((static_cast<uint64_t>(counts[i]) << 16) |
                        static_cast<uint64_t>(0xffffu - static_cast<uint32_t>(i)))
                     : 0ull;
    }
    __syncthreads();
    for (int k = 2; k <= sort_n; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        if (tid < (sort_n >> 1)) {
          const int low = tid & (j - 1);
          const int idx = ((tid - low) << 1) + low;
          const int ixj = idx | j;
          const bool desc = (idx & k) == 0;
          const uint64_t a = s_key[idx];
          const uint64_t b = s_key[ixj];
          if (desc ? (a < b) : (a > b)) {
            s_key[idx] = b;
            s_key[ixj] = a;
          }
        }
        __syncthreads();
      }
    }
    for (int r0 = 0; r0 < experts; r0 += DISPATCH_THREADS) {
      const int rank = r0 + tid;
      const uint64_t kv = rank < experts ? s_key[rank] : 0ull;
      const int e = rank < experts ? static_cast<int>(0xffffu - static_cast<uint32_t>(kv & 0xffffu)) : -1;
      const int rows = rank < experts ? static_cast<int>(kv >> 16) : 0;
      const int gu = rank < experts ? (rows + gate_up_rows - 1) / gate_up_rows : 0;
      const int dn = rank < experts ? (rows + down_rows - 1) / down_rows : 0;

      int g_inc = gu;
      int d_inc = dn;
#pragma unroll
      for (int off = 1; off < WARP; off <<= 1) {
        const int ng = __shfl_up_sync(FULL_MASK, g_inc, off);
        const int nd = __shfl_up_sync(FULL_MASK, d_inc, off);
        if (lane >= off) {
          g_inc += ng;
          d_inc += nd;
        }
      }
      if (lane == WARP - 1) {
        warp_gu[warp] = g_inc;
        warp_dn[warp] = d_inc;
      }
      __syncthreads();

      if (warp == 0) {
        int wg = lane < DISPATCH_WARPS ? warp_gu[lane] : 0;
        int wd = lane < DISPATCH_WARPS ? warp_dn[lane] : 0;
#pragma unroll
        for (int off = 1; off < DISPATCH_WARPS; off <<= 1) {
          const int ng = __shfl_up_sync(FULL_MASK, wg, off);
          const int nd = __shfl_up_sync(FULL_MASK, wd, off);
          if (lane >= off) {
            wg += ng;
            wd += nd;
          }
        }
        if (lane < DISPATCH_WARPS) {
          warp_gu[lane] = wg;
          warp_dn[lane] = wd;
        }
      }
      __syncthreads();

      const int base_g = carry[1] + (warp > 0 ? warp_gu[warp - 1] : 0) + (g_inc - gu);
      const int base_d = carry[2] + (warp > 0 ? warp_dn[warp - 1] : 0) + (d_inc - dn);
      if (rank < experts) {
        gate_up_tiles[e] = base_g;
        down_tiles[e] = base_d;
        for (int t = 0; t < gu; ++t) {
          gu_tile_expert[base_g + t] = e;
        }
        for (int t = 0; t < dn; ++t) {
          dn_tile_expert[base_d + t] = e;
        }
      }
      __syncthreads();
      if (tid == 0) {
        carry[1] += warp_gu[DISPATCH_WARPS - 1];
        carry[2] += warp_dn[DISPATCH_WARPS - 1];
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    bounds[experts] = carry[0];
    gate_up_tiles[experts] = carry[1];
    down_tiles[experts] = carry[2];
  }
}

__global__ void __launch_bounds__(DISPATCH_THREADS)
    glm5_prefill_scatter_kernel(const uint32_t *__restrict__ ids, int32_t *__restrict__ cursors,
                                int32_t *__restrict__ sorted, int32_t *__restrict__ route_pos, int routes,
                                int expert_base, int expert_stride, int experts) {
  const int tid = threadIdx.x;
  const int base = blockIdx.x * (DISPATCH_THREADS * SCATTER_ITEMS_PER_THREAD);
  if (experts <= DISPATCH_PRIV_MAX_EXPERTS) {
    __shared__ int32_t s_counts[DISPATCH_PRIV_MAX_EXPERTS];
    __shared__ int32_t s_bases[DISPATCH_PRIV_MAX_EXPERTS];
    for (int e = tid; e < experts; e += DISPATCH_THREADS) {
      s_counts[e] = 0;
    }
    __syncthreads();
    int e_reg[SCATTER_ITEMS_PER_THREAD];
    int off_reg[SCATTER_ITEMS_PER_THREAD];
#pragma unroll
    for (int k = 0; k < SCATTER_ITEMS_PER_THREAD; ++k) {
      const int idx = base + k * DISPATCH_THREADS + tid;
      if (idx < routes) {
        const int e = map_local_expert(static_cast<int>(ids[idx]), expert_base, expert_stride, experts);
        e_reg[k] = e;
        off_reg[k] = e >= 0 ? atomicAdd(s_counts + e, 1) : 0;
      } else {
        e_reg[k] = -1;
        off_reg[k] = 0;
      }
    }
    __syncthreads();
    for (int e = tid; e < experts; e += DISPATCH_THREADS) {
      const int c = s_counts[e];
      if (c > 0) {
        s_bases[e] = atomicAdd(cursors + e, c);
      }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < SCATTER_ITEMS_PER_THREAD; ++k) {
      const int idx = base + k * DISPATCH_THREADS + tid;
      if (idx < routes) {
        const int e = e_reg[k];
        if (e >= 0) {
          const int pos = s_bases[e] + off_reg[k];
          sorted[pos] = idx;
          if (route_pos != nullptr) {
            route_pos[idx] = pos;
          }
        } else if (route_pos != nullptr) {
          route_pos[idx] = -1;
        }
      }
    }
    return;
  }
#pragma unroll
  for (int k = 0; k < SCATTER_ITEMS_PER_THREAD; ++k) {
    const int i = base + k * DISPATCH_THREADS + tid;
    if (i < routes) {
      const int e = map_local_expert(static_cast<int>(ids[i]), expert_base, expert_stride, experts);
      if (e >= 0) {
        const int pos = atomicAdd(cursors + e, 1);
        sorted[pos] = i;
        if (route_pos != nullptr) {
          route_pos[i] = pos;
        }
      } else if (route_pos != nullptr) {
        route_pos[i] = -1;
      }
    }
  }
}

inline int max_tiles(int routes, int experts, int block_rows) {
  return (routes + block_rows - 1) / block_rows + experts;
}

}  // namespace

struct Glm5MoePrefillArgs {
  const void *x;
  const uint8_t *weight[3];
  const uint8_t *scales[3];
  const float *global_scales[3];
  const uint32_t *ids;
  const float *topk_weights;
  const void *shared;
  int32_t *expert_counts;
  int32_t *expert_bounds;
  int32_t *tile_offsets;
  int32_t *tile_experts;
  int32_t *sorted_routes;
  int32_t *route_pos;
  void *act;
  void *out;
  void *w2_buf;
  float *slice_buf;
  int64_t w2_buf_halves;
  int32_t tokens;
  int32_t topk;
  int32_t experts;
  int32_t hidden;
  int32_t inter;
  int32_t gate_up_block_rows;
  int32_t down_block_rows;
  int32_t band;
  float swiglu_limit;
  int32_t expert_base;
  int32_t slice_buf_floats;
  int32_t atomic_free;
  int32_t expert_stride;
  int32_t fast_pack;
};

extern "C" bool mistralrs_v100_glm5_moe_prefill_supported(int32_t hidden, int32_t inter) {
  return hidden >= TILE_ROWS && inter >= TILE_ROWS && hidden % TILE_ROWS == 0 && inter % TILE_ROWS == 0;
}

static Tiles gate_up_dispatch(const Glm5MoePrefillArgs &a) {
  return Tiles{a.expert_bounds, a.sorted_routes, a.tile_offsets, a.tile_experts, a.experts};
}

static Tiles down_dispatch(const Glm5MoePrefillArgs &a) {
  const int gu_cap = max_tiles(a.tokens * a.topk, a.experts, a.gate_up_block_rows);
  return Tiles{a.expert_bounds, a.sorted_routes, a.tile_offsets + a.experts + 1, a.tile_experts + gu_cap, a.experts};
}

extern "C" int32_t mistralrs_v100_glm5_moe_prefill_dispatch(const Glm5MoePrefillArgs *args, int64_t stream_raw) {
  const Glm5MoePrefillArgs &a = *args;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  const int routes = a.tokens * a.topk;
  const int raw_blocks = (routes + DISPATCH_THREADS - 1) / DISPATCH_THREADS;
  const int count_blocks = raw_blocks < COUNT_MAX_BLOCKS ? raw_blocks : COUNT_MAX_BLOCKS;
  const int scatter_chunk = DISPATCH_THREADS * SCATTER_ITEMS_PER_THREAD;
  const int scatter_blocks = (routes + scatter_chunk - 1) / scatter_chunk;
  cudaMemsetAsync(a.expert_counts, 0, (size_t)a.experts * sizeof(int32_t), stream);
  int32_t *cursors = a.expert_counts + a.experts;
  const int gu_cap = max_tiles(routes, a.experts, a.gate_up_block_rows);
  if (count_blocks > 0) {
    glm5_prefill_count_kernel<<<count_blocks, DISPATCH_THREADS, 0, stream>>>(a.ids, a.expert_counts, routes,
                                                                             a.expert_base, a.expert_stride, a.experts);
  }
  glm5_prefill_bounds_kernel<<<1, DISPATCH_THREADS, 0, stream>>>(a.expert_counts, cursors, a.expert_bounds,
      a.tile_offsets, a.tile_offsets + a.experts + 1, a.tile_experts, a.tile_experts + gu_cap, a.experts,
      a.gate_up_block_rows, a.down_block_rows);
  if (scatter_blocks > 0) {
    glm5_prefill_scatter_kernel<<<scatter_blocks, DISPATCH_THREADS, 0, stream>>>(
        a.ids, cursors, a.sorted_routes, a.route_pos, routes, a.expert_base, a.expert_stride, a.experts);
  }
  return cudaGetLastError();
}

template <int WARPS_M, int KC, bool FAST_PACK>
static cudaError_t launch_gu(const Glm5MoePrefillArgs &a, cudaStream_t stream) {
  using S = Stage<WARPS_M, KC>;
  const Nvfp4Experts gate = {a.weight[0], a.scales[0], a.global_scales[0]};
  const Nvfp4Experts up = {a.weight[1], a.scales[1], a.global_scales[1]};
  const int col_blocks = (a.inter + BLOCK_COLS - 1) / BLOCK_COLS;
  const int tiles = max_tiles(a.tokens * a.topk, a.experts, a.gate_up_block_rows);
  for (int tile0 = 0; tile0 < tiles; tile0 += kMaxGridY) {
    const int count = tiles - tile0 < kMaxGridY ? tiles - tile0 : kMaxGridY;
    glm5_prefill_gate_up_kernel<WARPS_M, KC, FAST_PACK><<<dim3(col_blocks, count), S::THREADS, 0, stream>>>(
        static_cast<const __half *>(a.x), gate, up, gate_up_dispatch(a), static_cast<__half *>(a.act), tile0, a.topk,
        a.inter, a.hidden, a.swiglu_limit);
  }
  return cudaGetLastError();
}

template <int WARPS_M, int KC, bool FAST_PACK>
static cudaError_t launch_gu_wn3(const Glm5MoePrefillArgs &a, cudaStream_t stream) {
  using S = StageWn3<WARPS_M, KC>;
  const Nvfp4Experts gate = {a.weight[0], a.scales[0], a.global_scales[0]};
  const Nvfp4Experts up = {a.weight[1], a.scales[1], a.global_scales[1]};
  const int col_blocks = (a.inter + BLOCK_COLS_WN3 - 1) / BLOCK_COLS_WN3;
  const int tiles = max_tiles(a.tokens * a.topk, a.experts, a.gate_up_block_rows);
  for (int tile0 = 0; tile0 < tiles; tile0 += kMaxGridY) {
    const int count = tiles - tile0 < kMaxGridY ? tiles - tile0 : kMaxGridY;
    glm5_prefill_gate_up_wn3_kernel<WARPS_M, KC, FAST_PACK><<<dim3(col_blocks, count), S::THREADS, 0, stream>>>(
        static_cast<const __half *>(a.x), gate, up, gate_up_dispatch(a), static_cast<__half *>(a.act), tile0, a.topk,
        a.inter, a.hidden, a.swiglu_limit);
  }
  return cudaGetLastError();
}

template <bool FAST_PACK>
static cudaError_t launch_gate_up_impl(const Glm5MoePrefillArgs &a, cudaStream_t stream) {
  if (a.inter % BLOCK_COLS_WN3 == 0 && a.inter % BLOCK_COLS != 0) {
    if (a.gate_up_block_rows == BLOCK_ROWS_LARGE) {
      return a.hidden % STAGE_K_WIDE == 0 ? launch_gu_wn3<2, STAGE_K_WIDE, FAST_PACK>(a, stream)
                                          : launch_gu_wn3<2, STAGE_K_NARROW, FAST_PACK>(a, stream);
    }
    return a.hidden % STAGE_K_WIDE == 0 ? launch_gu_wn3<1, STAGE_K_WIDE, FAST_PACK>(a, stream)
                                        : launch_gu_wn3<1, STAGE_K_NARROW, FAST_PACK>(a, stream);
  }
  if (a.gate_up_block_rows == BLOCK_ROWS_LARGE) {
    return a.hidden % STAGE_K_WIDE == 0 ? launch_gu<2, STAGE_K_WIDE, FAST_PACK>(a, stream)
                                        : launch_gu<2, STAGE_K_NARROW, FAST_PACK>(a, stream);
  }
  return a.hidden % STAGE_K_WIDE == 0 ? launch_gu<1, STAGE_K_WIDE, FAST_PACK>(a, stream)
                                      : launch_gu<1, STAGE_K_NARROW, FAST_PACK>(a, stream);
}

extern "C" int32_t mistralrs_v100_glm5_moe_prefill_gate_up(const Glm5MoePrefillArgs *args, int64_t stream_raw) {
  const Glm5MoePrefillArgs &a = *args;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  return a.fast_pack != 0 ? launch_gate_up_impl<true>(a, stream) : launch_gate_up_impl<false>(a, stream);
}

template <int WARPS_M, int KC, bool FAST_PACK>
static cudaError_t launch_dn(const Glm5MoePrefillArgs &a, int band_col_base, int band_cols, int n_slices,
                             cudaStream_t stream) {
  using S = Stage<WARPS_M, KC>;
  const Nvfp4Experts down = {a.weight[2], a.scales[2], a.global_scales[2]};
  const int tiles = max_tiles(a.tokens * a.topk, a.experts, a.down_block_rows);
  glm5_prefill_down_slice_kernel<WARPS_M, KC, FAST_PACK><<<dim3(tiles, n_slices), S::THREADS, 0, stream>>>(
      static_cast<const __half *>(a.act), down, down_dispatch(a), a.topk_weights, a.slice_buf, a.tokens, a.topk,
      a.hidden, a.inter, band_col_base, band_cols);
  return cudaGetLastError();
}

template <bool FAST_PACK>
static cudaError_t launch_down_slice_major(const Glm5MoePrefillArgs &a, int col_base, int cols,
                                           const __half *add_src, int add_col_origin, int add_stride, __half *out_h,
                                           int out_col_origin, int out_stride, cudaStream_t stream) {
  const int64_t floats_per_slice = static_cast<int64_t>(a.tokens) * BLOCK_COLS;
  if (a.slice_buf == nullptr || floats_per_slice <= 0 || a.slice_buf_floats < floats_per_slice) {
    return cudaErrorInvalidValue;
  }
  const int total_slices = (cols + BLOCK_COLS - 1) / BLOCK_COLS;
  const int max_slices = static_cast<int>(static_cast<int64_t>(a.slice_buf_floats) / floats_per_slice);
  const int slices_per_pass = max_slices < total_slices ? max_slices : total_slices;
  constexpr int VECS_PER_SLICE_ROW = BLOCK_COLS / FLOATS_PER_VEC;
  const int fin_blocks_x = (a.tokens * VECS_PER_SLICE_ROW + FINALIZE_THREADS - 1) / FINALIZE_THREADS;

  for (int s0 = 0; s0 < total_slices; s0 += slices_per_pass) {
    const int cur_slices = total_slices - s0 < slices_per_pass ? total_slices - s0 : slices_per_pass;
    const int rel_off = s0 * BLOCK_COLS;
    const int cur_cols = cols - rel_off < cur_slices * BLOCK_COLS ? cols - rel_off : cur_slices * BLOCK_COLS;
    const cudaError_t err =
        a.down_block_rows == BLOCK_ROWS_LARGE
            ? launch_dn<2, STAGE_K_NARROW, FAST_PACK>(a, col_base + rel_off, cur_cols, cur_slices, stream)
            : launch_dn<1, STAGE_K_NARROW, FAST_PACK>(a, col_base + rel_off, cur_cols, cur_slices, stream);
    if (err != cudaSuccess) {
      return err;
    }
    glm5_prefill_finalize_slice_kernel<<<dim3(fin_blocks_x, cur_slices), FINALIZE_THREADS, 0, stream>>>(
        a.slice_buf, add_src, out_h, a.tokens, cur_cols, add_col_origin + rel_off, add_stride,
        out_col_origin + rel_off, out_stride);
    const cudaError_t fin_err = cudaGetLastError();
    if (fin_err != cudaSuccess) {
      return fin_err;
    }
  }
  return cudaSuccess;
}

template <int WARPS_M, bool F16_ATOMIC, bool FAST_PACK>
static cudaError_t launch_dn_preload(const Glm5MoePrefillArgs &a, __half *dst_buf, int dst_stride_cols,
                                     int pass_col_base, int pass_col_count, int n_slices, cudaStream_t stream) {
  using S = W2Stage<WARPS_M, W2_WARPS_N>;
  const Nvfp4Experts down = {a.weight[2], a.scales[2], a.global_scales[2]};
  const int tiles = max_tiles(a.tokens * a.topk, a.experts, a.down_block_rows);
  const int act_ld_vecs = (a.inter / HALVES_PER_VEC) | 1;
  const int act_bytes = S::ROWS * act_ld_vecs * static_cast<int>(sizeof(uint4));
  const int epi_bytes = S::OUT_HALF_BYTES / 2;
  const int split_smem_bytes = act_bytes + epi_bytes;
  if (n_slices == 5 && split_smem_bytes <= W2_MAX_DYN_SMEM) {
    static std::atomic<uint32_t> carveout_s5{0u};
    ensure_max_smem_carveout(glm5_prefill_down_preload_kernel<WARPS_M, W2_WARPS_N, 5, F16_ATOMIC, FAST_PACK>,
                             carveout_s5, true);
    glm5_prefill_down_preload_kernel<WARPS_M, W2_WARPS_N, 5, F16_ATOMIC, FAST_PACK>
        <<<dim3(tiles, 1), S::THREADS, static_cast<size_t>(split_smem_bytes), stream>>>(
            static_cast<const __half *>(a.act), down, down_dispatch(a), a.topk_weights, dst_buf, dst_stride_cols,
            a.hidden, a.inter, pass_col_base, pass_col_count, n_slices, a.topk);
  } else if (n_slices >= 4 && split_smem_bytes <= W2_MAX_DYN_SMEM) {
    static std::atomic<uint32_t> carveout_s4{0u};
    ensure_max_smem_carveout(glm5_prefill_down_preload_kernel<WARPS_M, W2_WARPS_N, 4, F16_ATOMIC, FAST_PACK>,
                             carveout_s4, true);
    const int grid_y = (n_slices + 3) / 4;
    glm5_prefill_down_preload_kernel<WARPS_M, W2_WARPS_N, 4, F16_ATOMIC, FAST_PACK>
        <<<dim3(tiles, grid_y), S::THREADS, static_cast<size_t>(split_smem_bytes), stream>>>(
            static_cast<const __half *>(a.act), down, down_dispatch(a), a.topk_weights, dst_buf, dst_stride_cols,
            a.hidden, a.inter, pass_col_base, pass_col_count, n_slices, a.topk);
  } else if (n_slices == 3 && split_smem_bytes <= W2_MAX_DYN_SMEM) {
    static std::atomic<uint32_t> carveout_s3{0u};
    ensure_max_smem_carveout(glm5_prefill_down_preload_kernel<WARPS_M, W2_WARPS_N, 3, F16_ATOMIC, FAST_PACK>,
                             carveout_s3, true);
    glm5_prefill_down_preload_kernel<WARPS_M, W2_WARPS_N, 3, F16_ATOMIC, FAST_PACK>
        <<<dim3(tiles, 1), S::THREADS, static_cast<size_t>(split_smem_bytes), stream>>>(
            static_cast<const __half *>(a.act), down, down_dispatch(a), a.topk_weights, dst_buf, dst_stride_cols,
            a.hidden, a.inter, pass_col_base, pass_col_count, n_slices, a.topk);
  } else if (n_slices >= 2 && split_smem_bytes <= W2_MAX_DYN_SMEM) {
    static std::atomic<uint32_t> carveout_s2{0u};
    ensure_max_smem_carveout(glm5_prefill_down_preload_kernel<WARPS_M, W2_WARPS_N, 2, F16_ATOMIC, FAST_PACK>,
                             carveout_s2, true);
    const int grid_y = (n_slices + 1) / 2;
    glm5_prefill_down_preload_kernel<WARPS_M, W2_WARPS_N, 2, F16_ATOMIC, FAST_PACK>
        <<<dim3(tiles, grid_y), S::THREADS, static_cast<size_t>(split_smem_bytes), stream>>>(
            static_cast<const __half *>(a.act), down, down_dispatch(a), a.topk_weights, dst_buf, dst_stride_cols,
            a.hidden, a.inter, pass_col_base, pass_col_count, n_slices, a.topk);
  } else {
    static std::atomic<uint32_t> carveout_preload{0u};
    const int smem_bytes = act_bytes >= S::OUT_HALF_BYTES ? act_bytes : S::OUT_HALF_BYTES;
    ensure_max_smem_carveout(glm5_prefill_down_preload_kernel<WARPS_M, W2_WARPS_N, 1, F16_ATOMIC, FAST_PACK>,
                             carveout_preload, true);
    glm5_prefill_down_preload_kernel<WARPS_M, W2_WARPS_N, 1, F16_ATOMIC, FAST_PACK>
        <<<dim3(tiles, n_slices), S::THREADS, static_cast<size_t>(smem_bytes), stream>>>(
            static_cast<const __half *>(a.act), down, down_dispatch(a), a.topk_weights, dst_buf, dst_stride_cols,
            a.hidden, a.inter, pass_col_base, pass_col_count, n_slices, a.topk);
  }
  return cudaGetLastError();
}

template <int WARPS_M, bool FAST_PACK>
static cudaError_t launch_dn_atomic_free(const Glm5MoePrefillArgs &a, __half *sorted_out, int pass_stride_cols,
                                         int pass_col_base, int pass_col_count, int n_slices, cudaStream_t stream) {
  using S = W2Stage<WARPS_M, W2_WARPS_N>;
  const Nvfp4Experts down = {a.weight[2], a.scales[2], a.global_scales[2]};
  const int tiles = max_tiles(a.tokens * a.topk, a.experts, a.down_block_rows);
  if (a.inter <= W2_PRELOAD_MAX_INTER) {
    return launch_dn_preload<WARPS_M, false, FAST_PACK>(a, sorted_out, pass_stride_cols, pass_col_base, pass_col_count,
                                                        n_slices, stream);
  }
  static std::atomic<uint32_t> carveout_stream{0u};
  ensure_max_smem_carveout(glm5_prefill_down_stream_kernel<WARPS_M, W2_WARPS_N, FAST_PACK>, carveout_stream);
  glm5_prefill_down_stream_kernel<WARPS_M, W2_WARPS_N, FAST_PACK><<<dim3(tiles, n_slices), S::THREADS, 0, stream>>>(
      static_cast<const __half *>(a.act), down, down_dispatch(a), a.topk_weights, sorted_out, pass_stride_cols,
      a.hidden, a.inter, pass_col_base, pass_col_count);
  return cudaGetLastError();
}

template <bool FAST_PACK>
static cudaError_t launch_down_f16_atomic(const Glm5MoePrefillArgs &a, int col_base, int cols, const __half *add_src,
                                          int add_col_origin, int add_stride, __half *out_h, int out_col_origin,
                                          int out_stride, cudaStream_t stream) {
  const bool in_place =
      (add_src == out_h) && (add_col_origin == out_col_origin) && (add_stride == out_stride);
  if (!in_place) {
    const int row_vecs = cols / HALVES_PER_VEC;
    const size_t total = static_cast<size_t>(a.tokens) * static_cast<size_t>(row_vecs);
    const size_t needed = (total + INIT_BAND_THREADS - 1) / INIT_BAND_THREADS;
    const unsigned int blocks =
        static_cast<unsigned int>(needed < INIT_BAND_MAX_BLOCKS ? needed : INIT_BAND_MAX_BLOCKS);
    if (blocks > 0) {
      glm5_prefill_init_band_kernel<<<blocks, INIT_BAND_THREADS, 0, stream>>>(
          add_src, out_h, a.tokens, cols, add_col_origin, add_stride, out_col_origin, out_stride);
      const cudaError_t ierr = cudaGetLastError();
      if (ierr != cudaSuccess) {
        return ierr;
      }
    }
  }
  const int n_slices = (cols + W2_SLICE_COLS - 1) / W2_SLICE_COLS;
  __half *dst_origin = out_h + out_col_origin;
  return a.down_block_rows == BLOCK_ROWS_LARGE
             ? launch_dn_preload<2, true, FAST_PACK>(a, dst_origin, out_stride, col_base, cols, n_slices, stream)
             : launch_dn_preload<1, true, FAST_PACK>(a, dst_origin, out_stride, col_base, cols, n_slices, stream);
}

template <bool FAST_PACK>
static cudaError_t launch_down_atomic_free(const Glm5MoePrefillArgs &a, int col_base, int cols, const __half *add_src,
                                           int add_col_origin, int add_stride, __half *out_h, int out_col_origin,
                                           int out_stride, cudaStream_t stream) {
  const int64_t routes = static_cast<int64_t>(a.tokens) * a.topk;
  const int64_t halves_per_slice = routes * W2_SLICE_COLS;
  if (a.w2_buf == nullptr || a.route_pos == nullptr || halves_per_slice <= 0 || a.w2_buf_halves < halves_per_slice) {
    return cudaErrorInvalidValue;
  }
  const int total_slices = (cols + W2_SLICE_COLS - 1) / W2_SLICE_COLS;
  const int64_t max_slices = a.w2_buf_halves / halves_per_slice;
  const int step_slices = static_cast<int>(max_slices < total_slices ? max_slices : total_slices);
  const int step_cols = step_slices * W2_SLICE_COLS;
  __half *sorted_out = static_cast<__half *>(a.w2_buf);

  for (int band_off = 0; band_off < cols; band_off += step_cols) {
    const int cur_cols = (cols - band_off) < step_cols ? (cols - band_off) : step_cols;
    const int cur_slices = (cur_cols + W2_SLICE_COLS - 1) / W2_SLICE_COLS;
    const int pass_stride_cols = cur_slices * W2_SLICE_COLS;
    const cudaError_t err =
        a.down_block_rows == BLOCK_ROWS_LARGE
            ? launch_dn_atomic_free<2, FAST_PACK>(a, sorted_out, pass_stride_cols, col_base + band_off, cur_cols,
                                                  cur_slices, stream)
            : launch_dn_atomic_free<1, FAST_PACK>(a, sorted_out, pass_stride_cols, col_base + band_off, cur_cols,
                                                  cur_slices, stream);
    if (err != cudaSuccess) {
      return err;
    }
    const bool aligned_u4 = (cur_cols % HALVES_PER_VEC == 0) && (pass_stride_cols % HALVES_PER_VEC == 0) &&
                            (band_off % HALVES_PER_VEC == 0) && (add_col_origin % HALVES_PER_VEC == 0) &&
                            (add_stride % HALVES_PER_VEC == 0) && (out_col_origin % HALVES_PER_VEC == 0) &&
                            (out_stride % HALVES_PER_VEC == 0) &&
                            (reinterpret_cast<uintptr_t>(sorted_out) % 16 == 0) &&
                            (reinterpret_cast<uintptr_t>(out_h) % 16 == 0) &&
                            (add_src == nullptr || reinterpret_cast<uintptr_t>(add_src) % 16 == 0);
    if (aligned_u4) {
      constexpr int UNPERM_WARP_COLS_U4 = WARP * HALVES_PER_VEC;
      const int chunks_per_row = (cur_cols + UNPERM_WARP_COLS_U4 - 1) / UNPERM_WARP_COLS_U4;
      const int total_warps = a.tokens * chunks_per_row;
      const int unperm_blocks = (total_warps + UNPERM_WARPS - 1) / UNPERM_WARPS;
      glm5_prefill_unpermute_sum_u4_kernel<<<unperm_blocks, UNPERM_THREADS, 0, stream>>>(
          sorted_out, a.route_pos, add_src, out_h, a.tokens, a.topk, cols, band_off, cur_cols, pass_stride_cols,
          add_col_origin, add_stride, out_col_origin, out_stride, chunks_per_row);
    } else {
      const int chunks_per_row = (cur_cols + UNPERM_WARP_COLS - 1) / UNPERM_WARP_COLS;
      const int total_warps = a.tokens * chunks_per_row;
      const int unperm_blocks = (total_warps + UNPERM_WARPS - 1) / UNPERM_WARPS;
      glm5_prefill_unpermute_sum_kernel<<<unperm_blocks, UNPERM_THREADS, 0, stream>>>(
          sorted_out, a.route_pos, add_src, out_h, a.tokens, a.topk, cols, band_off, cur_cols, pass_stride_cols,
          add_col_origin, add_stride, out_col_origin, out_stride, chunks_per_row);
    }
    const cudaError_t uerr = cudaGetLastError();
    if (uerr != cudaSuccess) {
      return uerr;
    }
  }
  return cudaSuccess;
}

template <bool FAST_PACK>
static cudaError_t launch_down_dispatch_impl(const Glm5MoePrefillArgs &a, int col_base, int cols, const __half *add_src,
                                             int add_col_origin, int add_stride, __half *out_h, int out_col_origin,
                                             int out_stride, cudaStream_t stream) {
  if (a.atomic_free == W2_MODE_F16_ATOMIC && a.inter <= W2_PRELOAD_MAX_INTER && (cols % HALVES_PER_VEC == 0) &&
      (out_col_origin % HALVES_PER_VEC == 0) && (out_stride % HALVES_PER_VEC == 0) &&
      (add_col_origin % HALVES_PER_VEC == 0) && (add_stride % HALVES_PER_VEC == 0) &&
      (reinterpret_cast<uintptr_t>(out_h) % 16 == 0) &&
      (add_src == nullptr || reinterpret_cast<uintptr_t>(add_src) % 16 == 0)) {
    return launch_down_f16_atomic<FAST_PACK>(a, col_base, cols, add_src, add_col_origin, add_stride, out_h,
                                             out_col_origin, out_stride, stream);
  }
  if (a.atomic_free != W2_MODE_SLICE_F32) {
    return launch_down_atomic_free<FAST_PACK>(a, col_base, cols, add_src, add_col_origin, add_stride, out_h,
                                              out_col_origin, out_stride, stream);
  }
  return launch_down_slice_major<FAST_PACK>(a, col_base, cols, add_src, add_col_origin, add_stride, out_h,
                                            out_col_origin, out_stride, stream);
}

static cudaError_t launch_down_dispatch(const Glm5MoePrefillArgs &a, int col_base, int cols, const __half *add_src,
                                        int add_col_origin, int add_stride, __half *out_h, int out_col_origin,
                                        int out_stride, cudaStream_t stream) {
  return a.fast_pack != 0 ? launch_down_dispatch_impl<true>(a, col_base, cols, add_src, add_col_origin, add_stride,
                                                            out_h, out_col_origin, out_stride, stream)
                          : launch_down_dispatch_impl<false>(a, col_base, cols, add_src, add_col_origin, add_stride,
                                                             out_h, out_col_origin, out_stride, stream);
}

extern "C" int32_t mistralrs_v100_glm5_moe_prefill_down(const Glm5MoePrefillArgs *args, int64_t stream_raw) {
  const Glm5MoePrefillArgs &a = *args;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  const __half *shared_h = static_cast<const __half *>(a.shared);
  __half *out_h = static_cast<__half *>(a.out);
  return launch_down_dispatch(a, 0, a.hidden, shared_h, 0, a.hidden, out_h, 0, a.hidden, stream);
}

extern "C" int32_t mistralrs_v100_glm5_moe_prefill_down_band(const Glm5MoePrefillArgs *args, int32_t col_base,
                                                             int32_t cols, int64_t stream_raw) {
  const Glm5MoePrefillArgs &a = *args;
  if (col_base < 0 || cols <= 0 || col_base + cols > a.hidden || (col_base % TILE_ROWS) != 0 ||
      (cols % TILE_ROWS) != 0) {
    return cudaErrorInvalidValue;
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  __half *out_h = static_cast<__half *>(a.out);
  return launch_down_dispatch(a, col_base, cols, out_h, 0, cols, out_h, 0, cols, stream);
}

extern "C" int32_t mistralrs_v100_glm5_moe_prefill_down_band_shared(const Glm5MoePrefillArgs *args, int32_t col_base,
                                                                    int32_t cols, int64_t stream_raw) {
  const Glm5MoePrefillArgs &a = *args;
  if (col_base < 0 || cols <= 0 || col_base + cols > a.hidden || (col_base % TILE_ROWS) != 0 ||
      (cols % TILE_ROWS) != 0) {
    return cudaErrorInvalidValue;
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
  const __half *shared_h = static_cast<const __half *>(a.shared);
  __half *out_h = static_cast<__half *>(a.out);
  return launch_down_dispatch(a, col_base, cols, shared_h, col_base, a.hidden, out_h, 0, cols, stream);
}

