// SM70 Volta PTX chunked gated delta rule prefill: fused cumsum + KKT + A_bar + P preparation across (chunks, bh),
// followed by an 80-CTA non-uniform V-slice recurrent state + output pass on mma.sync.aligned.m8n8k4.

#include <algorithm>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int CHUNK = 64;
constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int BLOCK_THREADS = 256;
constexpr int PREP_MIN_BLOCKS = 2;
constexpr int REC_MIN_BLOCKS = 1;
constexpr int SOLVE_DIAG = 16;
constexpr int SOLVE_HALF = 32;
constexpr int SOLVE_DIAG_WARPS = CHUNK / SOLVE_DIAG;
constexpr int INV_STRIDE = CHUNK + 1;
constexpr int AP_STRIDE = CHUNK + 8;
constexpr int K_PAD = 8;
constexpr int V_SLICE_MAX = 32;
constexpr int HV_STRIDE = V_SLICE_MAX + 4;
constexpr int HALVES_PER_U4 = 8;
constexpr int FLOATS_PER_VEC = 4;
constexpr int QWEN_HEADS = 12;
constexpr int QWEN_TP8_HEADS = 6;
constexpr int QWEN4_TP2_HEADS = 16;
constexpr int QWEN4_HEADS = 8;
constexpr int QWEN4_TP8_HEADS = 4;
constexpr int QWEN_DK = 128;
constexpr int QWEN_DV = 128;
constexpr int V100_SMS = 80;
constexpr int SPLIT5_CTAS = 5;
constexpr int SPLIT5_FULL_SLICES = 1;
constexpr int SPLIT7_HEADS = 8;
constexpr int SPLIT7_CTAS = 7;
constexpr int SPLIT7_TOTAL_CTAS = SPLIT7_HEADS * SPLIT7_CTAS;
constexpr int SPLIT6_CTAS = 6;
constexpr int SPLIT14_HEADS = 2;
constexpr int SPLIT14_CTAS = 14;
constexpr int SPLIT14_TOTAL_CTAS = SPLIT14_HEADS * SPLIT14_CTAS;
constexpr int SPLIT13_CTAS = 13;
constexpr int SPLIT10_CTAS = 10;
constexpr int SPLIT10_NARROW_SLICES = 6;
constexpr int SPLIT20_CTAS = 20;
constexpr int SPLIT20_THIN_SLICES = 12;
constexpr int WIDE_SLICE = 24;
constexpr int NARROW_SLICE = 16;
constexpr int THIN_SLICE = 8;
constexpr int MICRO_SLICE = 4;
constexpr int FULL_SLICE = 32;
constexpr int REC_MODE_GENERIC = 0;
constexpr int REC_MODE_80CTA_H12 = 1;
constexpr int REC_MODE_80CTA_H6 = 2;
constexpr int REC_MODE_80CTA_H8 = 3;
constexpr int REC_MODE_80CTA_H4 = 4;
constexpr int REC_MODE_80CTA_H16 = 5;
constexpr float LOG2E = 1.4426950408889634f;
static_assert(QWEN4_TP2_HEADS * SPLIT5_CTAS == V100_SMS, "H16 split saturates all 80 V100 SMs");
static_assert(SPLIT5_FULL_SLICES * FULL_SLICE + (SPLIT5_CTAS - SPLIT5_FULL_SLICES) * WIDE_SLICE == QWEN_DV,
              "H16 slices cover DV=128");
static_assert(QWEN4_HEADS * SPLIT10_CTAS == V100_SMS, "H8 split saturates all 80 V100 SMs");
static_assert(SPLIT10_NARROW_SLICES * NARROW_SLICE + (SPLIT10_CTAS - SPLIT10_NARROW_SLICES) * THIN_SLICE == QWEN_DV,
              "H8 slices cover DV=128");
static_assert(QWEN4_TP8_HEADS * SPLIT20_CTAS == V100_SMS, "H4 split saturates all 80 V100 SMs");
static_assert(SPLIT20_THIN_SLICES * THIN_SLICE + (SPLIT20_CTAS - SPLIT20_THIN_SLICES) * MICRO_SLICE == QWEN_DV,
              "H4 slices cover DV=128");

struct Scratch {
  __half *qh;
  __half *kh;
  __half *a_bar;
  __half *p;
  float *g;
};

__device__ __forceinline__ void mma_m8n8k4_rc(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
               "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  (void)c;
  (void)a0;
  (void)a1;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_m8n8k4_rr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
               "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  (void)c;
  (void)a0;
  (void)a1;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_m8n8k4_cr(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  asm volatile("mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
               "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  (void)c;
  (void)a0;
  (void)a1;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ bool padding_row(const int32_t *slot_indices, int bidx) {
  return slot_indices && slot_indices[bidx] < 0;
}

__device__ __forceinline__ size_t state_row(const int32_t *slot_indices, int bh, int num_heads) {
  const int bidx = bh / num_heads;
  const size_t slot = slot_indices ? static_cast<size_t>(slot_indices[bidx]) : static_cast<size_t>(bidx);
  return slot * num_heads + bh % num_heads;
}

__device__ __forceinline__ uint4 pack_f32x8_to_h8(const float *p) {
  const float4 f0 = *reinterpret_cast<const float4 *>(p);
  const float4 f1 = *reinterpret_cast<const float4 *>(p + FLOATS_PER_VEC);
  uint4 out;
  __half2 *h = reinterpret_cast<__half2 *>(&out);
  h[0] = __floats2half2_rn(f0.x, f0.y);
  h[1] = __floats2half2_rn(f0.z, f0.w);
  h[2] = __floats2half2_rn(f1.x, f1.y);
  h[3] = __floats2half2_rn(f1.z, f1.w);
  return out;
}

// Swizzles 16B slots so STS.128 and m8n8k4 RC LDS.128 have zero shared-memory bank conflicts.
__device__ __forceinline__ int swz_slot(int row, int slot) {
  return slot ^ (((row & 3) << 1) | ((row >> 3) & 1));
}

template <int DK>
union FusedPrepSmem {
  struct {
    __half s_q[CHUNK][DK];
    __half s_k[CHUNK][DK];
  } qk;
  struct {
    // Odd stride 65 avoids 32-way bank conflicts during columnwise triangular inversion.
    float s_a[CHUNK][INV_STRIDE];
    __half s_p[CHUNK][AP_STRIDE];
  } inv;
};

template <int DK>
__device__ __forceinline__ void gdn_solve_chunk_from_smem(FusedPrepSmem<DK> &smem, const float (&s_g)[CHUNK],
                                                          const float (&s_b)[CHUNK], Scratch s, size_t prow,
                                                          int valid_len);

template <int DK>
__global__ void __launch_bounds__(BLOCK_THREADS, PREP_MIN_BLOCKS)
    gdn_cumsum_kkt_prep_ap_kernel(const float *__restrict__ q, const float *__restrict__ k,
                                  const float *__restrict__ g_in, const float *__restrict__ beta,
                                  Scratch s, int seq_len, int chunks,
                                  const int32_t *__restrict__ slot_indices, int num_heads) {
  const int c = blockIdx.x;
  const int bh = blockIdx.y;
  if (padding_row(slot_indices, bh / num_heads)) {
    return;
  }
  const int t0 = c * CHUNK;
  const int valid_len = min(CHUNK, max(0, seq_len - t0));
  if (valid_len <= 0) {
    return;
  }

  __shared__ __align__(16) FusedPrepSmem<DK> smem;
  __shared__ float s_g[CHUNK];
  __shared__ float s_b[CHUNK];

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int warp = tx >> 5;
  const size_t in_row = static_cast<size_t>(bh) * seq_len;
  const size_t prow = (static_cast<size_t>(bh) * chunks + c) * CHUNK;

  if (warp == 0) {
    const int r0 = lane;
    const int r1 = lane + WARP;
    float gv0 = (r0 < valid_len) ? __ldg(g_in + in_row + t0 + r0) : 0.0f;
    float gv1 = (r1 < valid_len) ? __ldg(g_in + in_row + t0 + r1) : 0.0f;
#pragma unroll
    for (int d = 1; d < WARP; d <<= 1) {
      const float n0 = __shfl_up_sync(FULL_MASK, gv0, d);
      const float n1 = __shfl_up_sync(FULL_MASK, gv1, d);
      if (lane >= d) {
        gv0 += n0;
        gv1 += n1;
      }
    }
    gv1 += __shfl_sync(FULL_MASK, gv0, WARP - 1);
    s_g[r0] = gv0;
    s_g[r1] = gv1;
    s.g[prow + r0] = gv0;
    s.g[prow + r1] = gv1;
  } else if (warp == 1) {
    const int r0 = lane;
    const int r1 = lane + WARP;
    s_b[r0] = (r0 < valid_len) ? __ldg(beta + in_row + t0 + r0) : 0.0f;
    s_b[r1] = (r1 < valid_len) ? __ldg(beta + in_row + t0 + r1) : 0.0f;
  }

  constexpr int U4_PER_ROW = DK / HALVES_PER_U4;
  constexpr int TOTAL_U4 = CHUNK * U4_PER_ROW;
  constexpr int U4_ITERS = TOTAL_U4 / BLOCK_THREADS;
#pragma unroll
  for (int i = 0; i < U4_ITERS; ++i) {
    const int idx = tx + i * BLOCK_THREADS;
    const int r = idx / U4_PER_ROW;
    const int slot = idx % U4_PER_ROW;
    const int c8 = slot * HALVES_PER_U4;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    uint4 kv = make_uint4(0u, 0u, 0u, 0u);
    if (r < valid_len) {
      const size_t off = (in_row + t0 + r) * DK + c8;
      qv = pack_f32x8_to_h8(q + off);
      kv = pack_f32x8_to_h8(k + off);
    }
    const int swz = swz_slot(r, slot) * HALVES_PER_U4;
    *reinterpret_cast<uint4 *>(&smem.qk.s_q[r][swz]) = qv;
    *reinterpret_cast<uint4 *>(&smem.qk.s_k[r][swz]) = kv;
    const size_t out_off = (prow + r) * DK + c8;
    *reinterpret_cast<uint4 *>(s.qh + out_off) = qv;
    *reinterpret_cast<uint4 *>(s.kh + out_off) = kv;
  }
  __syncthreads();
  gdn_solve_chunk_from_smem<DK>(smem, s_g, s_b, s, prow, valid_len);
}

template <int DK>
__device__ __forceinline__ void gdn_solve_chunk_from_smem(FusedPrepSmem<DK> &smem, const float (&s_g)[CHUNK],
                                                          const float (&s_b)[CHUNK], Scratch s, size_t prow,
                                                          int valid_len) {
  constexpr int U4_PER_ROW = DK / HALVES_PER_U4;
  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int warp = tx >> 5;
  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int rq = warp * 8 + mma_row;
  const int ck0 = quad * 8 + mma_row;
  const int ck1 = SOLVE_HALF + ck0;
  float p0[8] = {};
  float p1[8] = {};
  float k0[8] = {};
  float k1[8] = {};

#pragma unroll
  for (int slot = 0; slot < U4_PER_ROW; ++slot) {
    const uint4 qa = *reinterpret_cast<const uint4 *>(&smem.qk.s_q[rq][swz_slot(rq, slot) * HALVES_PER_U4]);
    const uint4 ka = *reinterpret_cast<const uint4 *>(&smem.qk.s_k[rq][swz_slot(rq, slot) * HALVES_PER_U4]);
    const uint4 kb0 = *reinterpret_cast<const uint4 *>(&smem.qk.s_k[ck0][swz_slot(ck0, slot) * HALVES_PER_U4]);
    const uint4 kb1 = *reinterpret_cast<const uint4 *>(&smem.qk.s_k[ck1][swz_slot(ck1, slot) * HALVES_PER_U4]);
    mma_m8n8k4_rc(p0, qa.x, qa.y, kb0.x, kb0.y);
    mma_m8n8k4_rc(p0, qa.z, qa.w, kb0.z, kb0.w);
    mma_m8n8k4_rc(p1, qa.x, qa.y, kb1.x, kb1.y);
    mma_m8n8k4_rc(p1, qa.z, qa.w, kb1.z, kb1.w);
    mma_m8n8k4_rc(k0, ka.x, ka.y, kb0.x, kb0.y);
    mma_m8n8k4_rc(k0, ka.z, ka.w, kb0.z, kb0.w);
    mma_m8n8k4_rc(k1, ka.x, ka.y, kb1.x, kb1.y);
    mma_m8n8k4_rc(k1, ka.z, ka.w, kb1.z, kb1.w);
  }
  __syncthreads();

  const int r_off = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int r0 = warp * 8 + r_off;
  const int r2 = r0 + 2;
  const int c_sub = quad * 8 + (((lane >> 1) & 1) << 1);
  const float gr0 = s_g[r0];
  const float gr2 = s_g[r2];
  const float br0 = s_b[r0];
  const float br2 = s_b[r2];

  auto stage_pk_half = [&](const float (&pa)[8], const float (&ka)[8], int c_half) {
    const int cb = c_half + c_sub;
    const float gc0 = s_g[cb];
    const float gc1 = s_g[cb + 1];
    const float gc4 = s_g[cb + 4];
    const float gc5 = s_g[cb + 5];

    const float d00 = (r0 >= cb && r0 < valid_len) ? exp2f((gr0 - gc0) * LOG2E) : 0.0f;
    const float d01 = (r0 >= cb + 1 && r0 < valid_len) ? exp2f((gr0 - gc1) * LOG2E) : 0.0f;
    const float d20 = (r2 >= cb && r2 < valid_len) ? exp2f((gr2 - gc0) * LOG2E) : 0.0f;
    const float d21 = (r2 >= cb + 1 && r2 < valid_len) ? exp2f((gr2 - gc1) * LOG2E) : 0.0f;
    const float d04 = (r0 >= cb + 4 && r0 < valid_len) ? exp2f((gr0 - gc4) * LOG2E) : 0.0f;
    const float d05 = (r0 >= cb + 5 && r0 < valid_len) ? exp2f((gr0 - gc5) * LOG2E) : 0.0f;
    const float d24 = (r2 >= cb + 4 && r2 < valid_len) ? exp2f((gr2 - gc4) * LOG2E) : 0.0f;
    const float d25 = (r2 >= cb + 5 && r2 < valid_len) ? exp2f((gr2 - gc5) * LOG2E) : 0.0f;

    *reinterpret_cast<__half2 *>(&smem.inv.s_p[r0][cb]) = __floats2half2_rn(pa[0] * d00, pa[1] * d01);
    *reinterpret_cast<__half2 *>(&smem.inv.s_p[r2][cb]) = __floats2half2_rn(pa[2] * d20, pa[3] * d21);
    *reinterpret_cast<__half2 *>(&smem.inv.s_p[r0][cb + 4]) = __floats2half2_rn(pa[4] * d04, pa[5] * d05);
    *reinterpret_cast<__half2 *>(&smem.inv.s_p[r2][cb + 4]) = __floats2half2_rn(pa[6] * d24, pa[7] * d25);

    auto init_a = [&](int r, int col, float br, float kv, float dec) -> float {
      if (r == col) {
        return 1.0f;
      }
      return (r > col && r < valid_len && col < valid_len) ? (-br * kv * dec) : 0.0f;
    };
    smem.inv.s_a[r0][cb + 0] = init_a(r0, cb + 0, br0, ka[0], d00);
    smem.inv.s_a[r0][cb + 1] = init_a(r0, cb + 1, br0, ka[1], d01);
    smem.inv.s_a[r2][cb + 0] = init_a(r2, cb + 0, br2, ka[2], d20);
    smem.inv.s_a[r2][cb + 1] = init_a(r2, cb + 1, br2, ka[3], d21);
    smem.inv.s_a[r0][cb + 4] = init_a(r0, cb + 4, br0, ka[4], d04);
    smem.inv.s_a[r0][cb + 5] = init_a(r0, cb + 5, br0, ka[5], d05);
    smem.inv.s_a[r2][cb + 4] = init_a(r2, cb + 4, br2, ka[6], d24);
    smem.inv.s_a[r2][cb + 5] = init_a(r2, cb + 5, br2, ka[7], d25);
  };
  stage_pk_half(p0, k0, 0);
  stage_pk_half(p1, k1, SOLVE_HALF);
  __syncthreads();

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = tx + i * BLOCK_THREADS;
    const int r = idx >> 3;
    const int c0 = (idx & 7) * HALVES_PER_U4;
    *reinterpret_cast<uint4 *>(s.p + (prow + r) * CHUNK + c0) =
        *reinterpret_cast<const uint4 *>(&smem.inv.s_p[r][c0]);
  }

  if (warp < SOLVE_DIAG_WARPS) {
    const int base = warp * SOLVE_DIAG;
    for (int i = 1; i < SOLVE_DIAG; ++i) {
      const int r = base + i;
      const float a_rc = (lane < i) ? smem.inv.s_a[r][base + lane] : 0.0f;
      float sum = 0.0f;
      for (int m = 1; m < i; ++m) {
        const float neg_l_rm = __shfl_sync(FULL_MASK, a_rc, m);
        if (lane < m) {
          sum = __fmaf_rn(neg_l_rm, smem.inv.s_a[base + m][base + lane], sum);
        }
      }
      if (lane < i) {
        smem.inv.s_a[r][base + lane] = a_rc + sum;
      }
      __syncwarp(FULL_MASK);
    }
  }
  __syncthreads();

  {
    const int lr = tx >> 4;
    const int lc = tx & 15;
    float t10 = 0.0f;
    float t32 = 0.0f;
#pragma unroll
    for (int m = 0; m < SOLVE_DIAG; ++m) {
      t10 = __fmaf_rn(smem.inv.s_a[SOLVE_DIAG + lr][m], smem.inv.s_a[m][lc], t10);
      t32 = __fmaf_rn(smem.inv.s_a[3 * SOLVE_DIAG + lr][SOLVE_HALF + m],
                      smem.inv.s_a[SOLVE_HALF + m][SOLVE_HALF + lc], t32);
    }
    __syncthreads();
    smem.inv.s_a[SOLVE_DIAG + lr][lc] = t10;
    smem.inv.s_a[3 * SOLVE_DIAG + lr][SOLVE_HALF + lc] = t32;
    __syncthreads();

    float a10 = 0.0f;
    float a32 = 0.0f;
#pragma unroll
    for (int m = 0; m < SOLVE_DIAG; ++m) {
      a10 = __fmaf_rn(smem.inv.s_a[SOLVE_DIAG + lr][SOLVE_DIAG + m], smem.inv.s_a[SOLVE_DIAG + m][lc], a10);
      a32 = __fmaf_rn(smem.inv.s_a[3 * SOLVE_DIAG + lr][3 * SOLVE_DIAG + m],
                      smem.inv.s_a[3 * SOLVE_DIAG + m][SOLVE_HALF + lc], a32);
    }
    __syncthreads();
    smem.inv.s_a[SOLVE_DIAG + lr][lc] = a10;
    smem.inv.s_a[3 * SOLVE_DIAG + lr][SOLVE_HALF + lc] = a32;
    __syncthreads();
  }

  {
    const int lr = tx >> 3;
    const int c_base = (tx & 7) * 4;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
    for (int m = 0; m < SOLVE_HALF; ++m) {
      const float lhs = smem.inv.s_a[SOLVE_HALF + lr][m];
      t0 = __fmaf_rn(lhs, smem.inv.s_a[m][c_base + 0], t0);
      t1 = __fmaf_rn(lhs, smem.inv.s_a[m][c_base + 1], t1);
      t2 = __fmaf_rn(lhs, smem.inv.s_a[m][c_base + 2], t2);
      t3 = __fmaf_rn(lhs, smem.inv.s_a[m][c_base + 3], t3);
    }
    __syncthreads();
    smem.inv.s_a[SOLVE_HALF + lr][c_base + 0] = t0;
    smem.inv.s_a[SOLVE_HALF + lr][c_base + 1] = t1;
    smem.inv.s_a[SOLVE_HALF + lr][c_base + 2] = t2;
    smem.inv.s_a[SOLVE_HALF + lr][c_base + 3] = t3;
    __syncthreads();

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
#pragma unroll
    for (int m = 0; m < SOLVE_HALF; ++m) {
      const float lhs = smem.inv.s_a[SOLVE_HALF + lr][SOLVE_HALF + m];
      m0 = __fmaf_rn(lhs, smem.inv.s_a[SOLVE_HALF + m][c_base + 0], m0);
      m1 = __fmaf_rn(lhs, smem.inv.s_a[SOLVE_HALF + m][c_base + 1], m1);
      m2 = __fmaf_rn(lhs, smem.inv.s_a[SOLVE_HALF + m][c_base + 2], m2);
      m3 = __fmaf_rn(lhs, smem.inv.s_a[SOLVE_HALF + m][c_base + 3], m3);
    }
    __syncthreads();
    smem.inv.s_a[SOLVE_HALF + lr][c_base + 0] = m0;
    smem.inv.s_a[SOLVE_HALF + lr][c_base + 1] = m1;
    smem.inv.s_a[SOLVE_HALF + lr][c_base + 2] = m2;
    smem.inv.s_a[SOLVE_HALF + lr][c_base + 3] = m3;
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = tx + i * BLOCK_THREADS;
    const int r = idx >> 3;
    const int c0 = (idx & 7) * HALVES_PER_U4;
    uint4 av = make_uint4(0u, 0u, 0u, 0u);
    if (r < valid_len) {
      __half *ah = reinterpret_cast<__half *>(&av);
#pragma unroll
      for (int j = 0; j < HALVES_PER_U4; ++j) {
        const int col = c0 + j;
        ah[j] = __float2half_rn((r >= col && col < valid_len) ? smem.inv.s_a[r][col] * s_b[col] : 0.0f);
      }
    }
    *reinterpret_cast<uint4 *>(s.a_bar + (prow + r) * CHUNK + c0) = av;
  }
}

template <int DK, int DV>
__global__ void __launch_bounds__(BLOCK_THREADS, PREP_MIN_BLOCKS)
    gdn_cumsum_kkt_prep_ap_f16_kernel(const __half *__restrict__ mixed_qkv, const __half *__restrict__ b,
                                      const __half *__restrict__ a, const float *__restrict__ a_log,
                                      const float *__restrict__ dt_bias, Scratch s, int seq_len, int chunks,
                                      const int32_t *__restrict__ slot_indices, int num_k_heads, int num_heads,
                                      int tiled_v_heads) {
  static_assert(DK == QWEN_DK, "f16 convolved GDN prep assumes DK == 128");
  const int c = blockIdx.x;
  const int bh = blockIdx.y;
  const int bidx = bh / num_heads;
  if (padding_row(slot_indices, bidx)) {
    return;
  }
  const int t0 = c * CHUNK;
  const int valid_len = min(CHUNK, max(0, seq_len - t0));
  if (valid_len <= 0) {
    return;
  }

  __shared__ __align__(16) FusedPrepSmem<DK> smem;
  __shared__ float s_g[CHUNK];
  __shared__ float s_b[CHUNK];

  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int warp = tx >> 5;
  const int hv = bh % num_heads;
  const int v_per_group = num_heads / num_k_heads;
  const int hk = tiled_v_heads ? (hv % num_k_heads) : (hv / v_per_group);
  const size_t key_dim = static_cast<size_t>(num_k_heads) * DK;
  const size_t conv_dim = 2 * key_dim + static_cast<size_t>(num_heads) * DV;
  const size_t seq_base = static_cast<size_t>(bidx) * seq_len;
  const size_t prow = (static_cast<size_t>(bh) * chunks + c) * CHUNK;

  if (warp == 0) {
    const float alog = __ldg(a_log + hv);
    const float dtb = __ldg(dt_bias + hv);
    const float neg_exp_alog = -expf(alog);
    auto eval_g = [&](int r) -> float {
      if (r >= valid_len) {
        return 0.0f;
      }
      const float av = __half2float(__ldg(a + (seq_base + t0 + r) * num_heads + hv)) + dtb;
      const float sp = av > 20.0f ? av : (av > 0.0f ? av + log1pf(expf(-av)) : log1pf(expf(av)));
      return neg_exp_alog * sp;
    };
    const int r0 = lane;
    const int r1 = lane + WARP;
    float gv0 = eval_g(r0);
    float gv1 = eval_g(r1);
#pragma unroll
    for (int d = 1; d < WARP; d <<= 1) {
      const float n0 = __shfl_up_sync(FULL_MASK, gv0, d);
      const float n1 = __shfl_up_sync(FULL_MASK, gv1, d);
      if (lane >= d) {
        gv0 += n0;
        gv1 += n1;
      }
    }
    gv1 += __shfl_sync(FULL_MASK, gv0, WARP - 1);
    s_g[r0] = gv0;
    s_g[r1] = gv1;
    s.g[prow + r0] = gv0;
    s.g[prow + r1] = gv1;
  } else if (warp == 1) {
    auto eval_b = [&](int r) -> float {
      if (r >= valid_len) {
        return 0.0f;
      }
      const float bv = __half2float(__ldg(b + (seq_base + t0 + r) * num_heads + hv));
      return 1.0f / (1.0f + expf(-bv));
    };
    const int r0 = lane;
    const int r1 = lane + WARP;
    s_b[r0] = eval_b(r0);
    s_b[r1] = eval_b(r1);
  }

  constexpr int WARPS_PER_CTA = BLOCK_THREADS / WARP;
  constexpr int ROWS_PER_WARP = CHUNK / WARPS_PER_CTA;
  const int slot = lane >> 1;
  const int odd = lane & 1;
  const float inv_sqrt_dk = rsqrtf(static_cast<float>(DK));
#pragma unroll
  for (int step = 0; step < ROWS_PER_WARP; ++step) {
    const int r = warp + step * WARPS_PER_CTA;
    uint2 q_u2 = make_uint2(0u, 0u);
    uint2 k_u2 = make_uint2(0u, 0u);
    if (r < valid_len) {
      const __half *row_ptr = mixed_qkv + (seq_base + t0 + r) * conv_dim;
      const uint2 qr = __ldg(reinterpret_cast<const uint2 *>(row_ptr + static_cast<size_t>(hk) * DK + lane * 4));
      const uint2 kr =
          __ldg(reinterpret_cast<const uint2 *>(row_ptr + key_dim + static_cast<size_t>(hk) * DK + lane * 4));
      const __half2 *qh2 = reinterpret_cast<const __half2 *>(&qr);
      const __half2 *kh2 = reinterpret_cast<const __half2 *>(&kr);
      const float2 q01 = __half22float2(qh2[0]);
      const float2 q23 = __half22float2(qh2[1]);
      const float2 k01 = __half22float2(kh2[0]);
      const float2 k23 = __half22float2(kh2[1]);
      float q_sum = q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y;
      float k_sum = k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y;
#pragma unroll
      for (int off = WARP / 2; off > 0; off >>= 1) {
        q_sum += __shfl_xor_sync(FULL_MASK, q_sum, off);
        k_sum += __shfl_xor_sync(FULL_MASK, k_sum, off);
      }
      const float q_mul = rsqrtf(q_sum + 1.0e-6f) * inv_sqrt_dk;
      const float k_mul = rsqrtf(k_sum + 1.0e-6f);
      __half2 *q_out2 = reinterpret_cast<__half2 *>(&q_u2);
      __half2 *k_out2 = reinterpret_cast<__half2 *>(&k_u2);
      q_out2[0] = __floats2half2_rn(q01.x * q_mul, q01.y * q_mul);
      q_out2[1] = __floats2half2_rn(q23.x * q_mul, q23.y * q_mul);
      k_out2[0] = __floats2half2_rn(k01.x * k_mul, k01.y * k_mul);
      k_out2[1] = __floats2half2_rn(k23.x * k_mul, k23.y * k_mul);
    }
    const uint32_t pq0 = __shfl_xor_sync(FULL_MASK, q_u2.x, 1);
    const uint32_t pq1 = __shfl_xor_sync(FULL_MASK, q_u2.y, 1);
    const uint32_t pk0 = __shfl_xor_sync(FULL_MASK, k_u2.x, 1);
    const uint32_t pk1 = __shfl_xor_sync(FULL_MASK, k_u2.y, 1);
    const int swz = swz_slot(r, slot) * HALVES_PER_U4;
    const size_t out_off = (prow + r) * DK + slot * HALVES_PER_U4;
    if (odd == 0) {
      const uint4 qv = make_uint4(q_u2.x, q_u2.y, pq0, pq1);
      *reinterpret_cast<uint4 *>(&smem.qk.s_q[r][swz]) = qv;
      *reinterpret_cast<uint4 *>(s.qh + out_off) = qv;
    } else {
      const uint4 kv = make_uint4(pk0, pk1, k_u2.x, k_u2.y);
      *reinterpret_cast<uint4 *>(&smem.qk.s_k[r][swz]) = kv;
      *reinterpret_cast<uint4 *>(s.kh + out_off) = kv;
    }
  }
  __syncthreads();
  gdn_solve_chunk_from_smem<DK>(smem, s_g, s_b, s, prow, valid_len);
}

template <int DK>
struct GdnRecurrentSmem {
  __half s_k[CHUNK][DK + K_PAD];
  __half s_q[CHUNK][DK + K_PAD];
  __half s_ap[CHUNK][AP_STRIDE];
  __half s_h[DK][HV_STRIDE];
  __half s_v[CHUNK][HV_STRIDE];
  __half s_vd[CHUNK][HV_STRIDE];
  float s_gexp[CHUNK];
  float s_grev[CHUNK];
};

template <int DK, int DV, int REC_MODE, bool V_FROM_CONVOLVED_F16 = false>
__global__ void __launch_bounds__(BLOCK_THREADS, REC_MIN_BLOCKS)
    gdn_recurrent_kernel(const void *__restrict__ v, float *__restrict__ state, Scratch s,
                         __half *__restrict__ out, int seq_len, int chunks,
                         const int32_t *__restrict__ slot_indices, int num_heads, int v_tile, int conv_dim,
                         int v_head_base) {
  extern __shared__ __align__(16) char raw_smem[];
  GdnRecurrentSmem<DK> &smem = *reinterpret_cast<GdnRecurrentSmem<DK> *>(raw_smem);

  int bidx = 0;
  int head = 0;
  int bh_idx = 0;
  int col_start = 0;
  int bv = NARROW_SLICE;

  // Non-uniform 80-CTA partitions across 12 heads (8x7 + 4x6) or 6 heads (2x14 + 4x13) saturate all 80 V100 SMs.
  if constexpr (REC_MODE == REC_MODE_80CTA_H12) {
    const int cta_id = blockIdx.x;
    bidx = blockIdx.y;
    if (cta_id < SPLIT7_TOTAL_CTAS) {
      head = cta_id / SPLIT7_CTAS;
      const int sl = cta_id % SPLIT7_CTAS;
      if (sl < 2) {
        col_start = sl * WIDE_SLICE;
        bv = WIDE_SLICE;
      } else {
        col_start = 2 * WIDE_SLICE + (sl - 2) * NARROW_SLICE;
        bv = NARROW_SLICE;
      }
    } else {
      const int rem = cta_id - SPLIT7_TOTAL_CTAS;
      head = SPLIT7_HEADS + rem / SPLIT6_CTAS;
      const int sl = rem % SPLIT6_CTAS;
      if (sl < 4) {
        col_start = sl * WIDE_SLICE;
        bv = WIDE_SLICE;
      } else {
        col_start = 4 * WIDE_SLICE + (sl - 4) * NARROW_SLICE;
        bv = NARROW_SLICE;
      }
    }
    bh_idx = bidx * QWEN_HEADS + head;
  } else if constexpr (REC_MODE == REC_MODE_80CTA_H6) {
    const int cta_id = blockIdx.x;
    bidx = blockIdx.y;
    if (cta_id < SPLIT14_TOTAL_CTAS) {
      head = cta_id / SPLIT14_CTAS;
      const int sl = cta_id % SPLIT14_CTAS;
      if (sl < 2) {
        col_start = sl * NARROW_SLICE;
        bv = NARROW_SLICE;
      } else {
        col_start = 2 * NARROW_SLICE + (sl - 2) * THIN_SLICE;
        bv = THIN_SLICE;
      }
    } else {
      const int rem = cta_id - SPLIT14_TOTAL_CTAS;
      head = SPLIT14_HEADS + rem / SPLIT13_CTAS;
      const int sl = rem % SPLIT13_CTAS;
      if (sl < 3) {
        col_start = sl * NARROW_SLICE;
        bv = NARROW_SLICE;
      } else {
        col_start = 3 * NARROW_SLICE + (sl - 3) * THIN_SLICE;
        bv = THIN_SLICE;
      }
    }
    bh_idx = bidx * QWEN_TP8_HEADS + head;
  } else if constexpr (REC_MODE == REC_MODE_80CTA_H8) {
    const int cta_id = blockIdx.x;
    bidx = blockIdx.y;
    head = cta_id / SPLIT10_CTAS;
    const int sl = cta_id % SPLIT10_CTAS;
    if (sl < SPLIT10_NARROW_SLICES) {
      col_start = sl * NARROW_SLICE;
      bv = NARROW_SLICE;
    } else {
      col_start = SPLIT10_NARROW_SLICES * NARROW_SLICE + (sl - SPLIT10_NARROW_SLICES) * THIN_SLICE;
      bv = THIN_SLICE;
    }
    bh_idx = bidx * QWEN4_HEADS + head;
  } else if constexpr (REC_MODE == REC_MODE_80CTA_H4) {
    const int cta_id = blockIdx.x;
    bidx = blockIdx.y;
    head = cta_id / SPLIT20_CTAS;
    const int sl = cta_id % SPLIT20_CTAS;
    if (sl < SPLIT20_THIN_SLICES) {
      col_start = sl * THIN_SLICE;
      bv = THIN_SLICE;
    } else {
      col_start = SPLIT20_THIN_SLICES * THIN_SLICE + (sl - SPLIT20_THIN_SLICES) * MICRO_SLICE;
      bv = MICRO_SLICE;
    }
    bh_idx = bidx * QWEN4_TP8_HEADS + head;
  } else if constexpr (REC_MODE == REC_MODE_80CTA_H16) {
    const int cta_id = blockIdx.x;
    bidx = blockIdx.y;
    head = cta_id / SPLIT5_CTAS;
    const int sl = cta_id % SPLIT5_CTAS;
    if (sl < SPLIT5_FULL_SLICES) {
      col_start = sl * FULL_SLICE;
      bv = FULL_SLICE;
    } else {
      col_start = SPLIT5_FULL_SLICES * FULL_SLICE + (sl - SPLIT5_FULL_SLICES) * WIDE_SLICE;
      bv = WIDE_SLICE;
    }
    bh_idx = bidx * QWEN4_TP2_HEADS + head;
  } else {
    bh_idx = blockIdx.y;
    bidx = bh_idx / num_heads;
    head = bh_idx % num_heads;
    col_start = blockIdx.x * v_tile;
    bv = min(v_tile, DV - col_start);
  }

  const int tx = threadIdx.x;
  const size_t out_row_span = static_cast<size_t>(num_heads) * DV;
  __half *out_base = out + (static_cast<size_t>(bidx) * seq_len * num_heads + head) * DV + col_start;

  if (padding_row(slot_indices, bidx)) {
    const __half2 zero = __float2half2_rn(0.0f);
    const int pairs = bv / 2;
    for (int i = tx; i < seq_len * pairs; i += BLOCK_THREADS) {
      const int r = i / pairs;
      const int col = (i % pairs) * 2;
      *reinterpret_cast<__half2 *>(out_base + static_cast<size_t>(r) * out_row_span + col) = zero;
    }
    return;
  }

  if (chunks <= 0) {
    return;
  }

  const int lane = tx & 31;
  const int warp = tx >> 5;
  const int quad = (lane >> 2) & 3;
  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int r_off = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int c_b = quad * 8 + (((lane >> 1) & 1) << 1);
  const int vn_col = quad * 8 + ((lane & 16) ? 4 : 0);
  const int vk = lane & 3;

  constexpr int K_BLOCKS = DK / CHUNK;
  constexpr int WARP_K_ROWS = DK / 8;
  float h_reg[K_BLOCKS][8] = {};

  float *st_ptr = state + state_row(slot_indices, bh_idx, num_heads) * (DK * DV);
#pragma unroll
  for (int b = 0; b < K_BLOCKS; ++b) {
    const int kb = warp * WARP_K_ROWS + b * 8;
    const int kr0 = kb + r_off;
    const int kr2 = kr0 + 2;
    auto rd = [&](int kr, int vc) -> float {
      return (vc < bv) ? __ldg(st_ptr + kr * DV + col_start + vc) : 0.0f;
    };
    h_reg[b][0] = rd(kr0, c_b);
    h_reg[b][1] = rd(kr0, c_b + 1);
    h_reg[b][2] = rd(kr2, c_b);
    h_reg[b][3] = rd(kr2, c_b + 1);
    h_reg[b][4] = rd(kr0, c_b + 4);
    h_reg[b][5] = rd(kr0, c_b + 5);
    h_reg[b][6] = rd(kr2, c_b + 4);
    h_reg[b][7] = rd(kr2, c_b + 5);
  }

  constexpr int U4_PER_ROW = DK / HALVES_PER_U4;
  constexpr int K_ITERS = (CHUNK * U4_PER_ROW) / BLOCK_THREADS;
  uint4 kv_pre[K_ITERS];
  uint4 qv_pre[K_ITERS];
  uint4 av_pre[2];
  uint4 vv_pre = make_uint4(0u, 0u, 0u, 0u);
  float g0_pre = 0.0f;
  float g1_pre = 0.0f;

  auto prefetch_chunk = [&](int chunk_idx) {
    const int left = chunk_idx * CHUNK;
    const int chunk_valid = min(CHUNK, seq_len - left);
    const size_t crow = (static_cast<size_t>(bh_idx) * chunks + chunk_idx) * CHUNK;
    if (warp == 0) {
      g0_pre = __ldg(s.g + crow + lane);
      g1_pre = __ldg(s.g + crow + lane + WARP);
    }
#pragma unroll
    for (int i = 0; i < K_ITERS; ++i) {
      const int idx = tx + i * BLOCK_THREADS;
      const int r = idx / U4_PER_ROW;
      const int c8 = (idx % U4_PER_ROW) * HALVES_PER_U4;
      kv_pre[i] = __ldg(reinterpret_cast<const uint4 *>(s.kh + (crow + r) * DK + c8));
      qv_pre[i] = __ldg(reinterpret_cast<const uint4 *>(s.qh + (crow + r) * DK + c8));
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tx + i * BLOCK_THREADS;
      const int r = idx >> 3;
      const int c8 = (idx & 7) * HALVES_PER_U4;
      av_pre[i] = __ldg(reinterpret_cast<const uint4 *>(s.a_bar + (crow + r) * CHUNK + c8));
    }
    const int vr = tx >> 2;
    const int vc8 = (tx & 3) * HALVES_PER_U4;
    vv_pre = make_uint4(0u, 0u, 0u, 0u);
    if (vr < chunk_valid && vc8 < bv) {
      if constexpr (V_FROM_CONVOLVED_F16) {
        const __half *mqkv = static_cast<const __half *>(v);
        const size_t v_off = (static_cast<size_t>(bidx) * seq_len + left + vr) * static_cast<size_t>(conv_dim) +
                             static_cast<size_t>(v_head_base + head * DV + col_start + vc8);
        if constexpr (REC_MODE == REC_MODE_80CTA_H4) {
          if (vc8 + HALVES_PER_U4 <= bv) {
            vv_pre = __ldg(reinterpret_cast<const uint4 *>(mqkv + v_off));
          } else {
            const uint2 lo = __ldg(reinterpret_cast<const uint2 *>(mqkv + v_off));
            vv_pre = make_uint4(lo.x, lo.y, 0u, 0u);
          }
        } else {
          vv_pre = __ldg(reinterpret_cast<const uint4 *>(mqkv + v_off));
        }
      } else {
        const float *vp = static_cast<const float *>(v) +
                          (static_cast<size_t>(bh_idx) * seq_len + left + vr) * DV + col_start + vc8;
        if constexpr (REC_MODE == REC_MODE_80CTA_H4) {
          if (vc8 + HALVES_PER_U4 <= bv) {
            vv_pre = pack_f32x8_to_h8(vp);
          } else {
            const float4 f0 = *reinterpret_cast<const float4 *>(vp);
            uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
            __half2 *h = reinterpret_cast<__half2 *>(&out_v);
            h[0] = __floats2half2_rn(f0.x, f0.y);
            h[1] = __floats2half2_rn(f0.z, f0.w);
            vv_pre = out_v;
          }
        } else {
          vv_pre = pack_f32x8_to_h8(vp);
        }
      }
    }
  };

  prefetch_chunk(0);

  for (int c = 0; c < chunks; ++c) {
    const int left = c * CHUNK;
    const int valid_len = min(CHUNK, seq_len - left);
    const size_t crow = (static_cast<size_t>(bh_idx) * chunks + c) * CHUNK;

    if (warp == 0) {
      const int r0 = lane;
      const int r1 = lane + WARP;
      const float g_last = __shfl_sync(FULL_MASK, g1_pre, WARP - 1);
      smem.s_gexp[r0] = exp2f(g0_pre * LOG2E);
      smem.s_gexp[r1] = exp2f(g1_pre * LOG2E);
      smem.s_grev[r0] = (r0 < valid_len) ? exp2f((g_last - g0_pre) * LOG2E) : 0.0f;
      smem.s_grev[r1] = (r1 < valid_len) ? exp2f((g_last - g1_pre) * LOG2E) : 0.0f;
    }

#pragma unroll
    for (int i = 0; i < K_ITERS; ++i) {
      const int idx = tx + i * BLOCK_THREADS;
      const int r = idx / U4_PER_ROW;
      const int c8 = (idx % U4_PER_ROW) * HALVES_PER_U4;
      *reinterpret_cast<uint4 *>(&smem.s_k[r][c8]) = kv_pre[i];
      *reinterpret_cast<uint4 *>(&smem.s_q[r][c8]) = qv_pre[i];
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tx + i * BLOCK_THREADS;
      const int r = idx >> 3;
      const int c8 = (idx & 7) * HALVES_PER_U4;
      *reinterpret_cast<uint4 *>(&smem.s_ap[r][c8]) = av_pre[i];
    }

    {
      const int vr = tx >> 2;
      const int vc8 = (tx & 3) * HALVES_PER_U4;
      const uint2 *vu2 = reinterpret_cast<const uint2 *>(&vv_pre);
      *reinterpret_cast<uint2 *>(&smem.s_v[vr][vc8]) = vu2[0];
      *reinterpret_cast<uint2 *>(&smem.s_v[vr][vc8 + 4]) = vu2[1];
    }

#pragma unroll
    for (int b = 0; b < K_BLOCKS; ++b) {
      const int kb = warp * WARP_K_ROWS + b * 8;
      const int kr0 = kb + r_off;
      const int kr2 = kr0 + 2;
      *reinterpret_cast<__half2 *>(&smem.s_h[kr0][c_b]) = __floats2half2_rn(h_reg[b][0], h_reg[b][1]);
      *reinterpret_cast<__half2 *>(&smem.s_h[kr2][c_b]) = __floats2half2_rn(h_reg[b][2], h_reg[b][3]);
      *reinterpret_cast<__half2 *>(&smem.s_h[kr0][c_b + 4]) = __floats2half2_rn(h_reg[b][4], h_reg[b][5]);
      *reinterpret_cast<__half2 *>(&smem.s_h[kr2][c_b + 4]) = __floats2half2_rn(h_reg[b][6], h_reg[b][7]);
    }
    __syncthreads();

    uint4 p_pre0;
    uint4 p_pre1;
    {
      const int idx0 = tx;
      const int idx1 = tx + BLOCK_THREADS;
      p_pre0 = __ldg(reinterpret_cast<const uint4 *>(s.p + (crow + (idx0 >> 3)) * CHUNK + (idx0 & 7) * HALVES_PER_U4));
      p_pre1 = __ldg(reinterpret_cast<const uint4 *>(s.p + (crow + (idx1 >> 3)) * CHUNK + (idx1 & 7) * HALVES_PER_U4));
    }

    const int sb = warp * 8;
    const int sr0 = sb + r_off;
    const int sr2 = sr0 + 2;
    float u_acc[8] = {};
#pragma unroll
    for (int k_off = 0; k_off < DK; k_off += HALVES_PER_U4) {
      const uint4 ka = *reinterpret_cast<const uint4 *>(&smem.s_k[sb + mma_row][k_off]);
      const uint2 hb0 = *reinterpret_cast<const uint2 *>(&smem.s_h[k_off + vk][vn_col]);
      const uint2 hb1 = *reinterpret_cast<const uint2 *>(&smem.s_h[k_off + 4 + vk][vn_col]);
      mma_m8n8k4_rr(u_acc, ka.x, ka.y, hb0.x, hb0.y);
      mma_m8n8k4_rr(u_acc, ka.z, ka.w, hb1.x, hb1.y);
    }
    {
      const float ge0 = smem.s_gexp[sr0];
      const float ge2 = smem.s_gexp[sr2];
      const __half2 v01 = *reinterpret_cast<const __half2 *>(&smem.s_v[sr0][c_b]);
      const __half2 v23 = *reinterpret_cast<const __half2 *>(&smem.s_v[sr2][c_b]);
      const __half2 v45 = *reinterpret_cast<const __half2 *>(&smem.s_v[sr0][c_b + 4]);
      const __half2 v67 = *reinterpret_cast<const __half2 *>(&smem.s_v[sr2][c_b + 4]);
      *reinterpret_cast<__half2 *>(&smem.s_v[sr0][c_b]) =
          __floats2half2_rn(__half2float(v01.x) - ge0 * u_acc[0], __half2float(v01.y) - ge0 * u_acc[1]);
      *reinterpret_cast<__half2 *>(&smem.s_v[sr2][c_b]) =
          __floats2half2_rn(__half2float(v23.x) - ge2 * u_acc[2], __half2float(v23.y) - ge2 * u_acc[3]);
      *reinterpret_cast<__half2 *>(&smem.s_v[sr0][c_b + 4]) =
          __floats2half2_rn(__half2float(v45.x) - ge0 * u_acc[4], __half2float(v45.y) - ge0 * u_acc[5]);
      *reinterpret_cast<__half2 *>(&smem.s_v[sr2][c_b + 4]) =
          __floats2half2_rn(__half2float(v67.x) - ge2 * u_acc[6], __half2float(v67.y) - ge2 * u_acc[7]);
    }
    __syncthreads();

    float vd_acc[8] = {};
#pragma unroll
    for (int k_off = 0; k_off < CHUNK; k_off += HALVES_PER_U4) {
      const uint4 aa = *reinterpret_cast<const uint4 *>(&smem.s_ap[sb + mma_row][k_off]);
      const uint2 ub0 = *reinterpret_cast<const uint2 *>(&smem.s_v[k_off + vk][vn_col]);
      const uint2 ub1 = *reinterpret_cast<const uint2 *>(&smem.s_v[k_off + 4 + vk][vn_col]);
      mma_m8n8k4_rr(vd_acc, aa.x, aa.y, ub0.x, ub0.y);
      mma_m8n8k4_rr(vd_acc, aa.z, aa.w, ub1.x, ub1.y);
    }
    __syncthreads();
    {
      const float grv0 = smem.s_grev[sr0];
      const float grv2 = smem.s_grev[sr2];
      *reinterpret_cast<__half2 *>(&smem.s_vd[sr0][c_b]) = __floats2half2_rn(vd_acc[0], vd_acc[1]);
      *reinterpret_cast<__half2 *>(&smem.s_vd[sr2][c_b]) = __floats2half2_rn(vd_acc[2], vd_acc[3]);
      *reinterpret_cast<__half2 *>(&smem.s_vd[sr0][c_b + 4]) = __floats2half2_rn(vd_acc[4], vd_acc[5]);
      *reinterpret_cast<__half2 *>(&smem.s_vd[sr2][c_b + 4]) = __floats2half2_rn(vd_acc[6], vd_acc[7]);

      *reinterpret_cast<__half2 *>(&smem.s_v[sr0][c_b]) = __floats2half2_rn(vd_acc[0] * grv0, vd_acc[1] * grv0);
      *reinterpret_cast<__half2 *>(&smem.s_v[sr2][c_b]) = __floats2half2_rn(vd_acc[2] * grv2, vd_acc[3] * grv2);
      *reinterpret_cast<__half2 *>(&smem.s_v[sr0][c_b + 4]) = __floats2half2_rn(vd_acc[4] * grv0, vd_acc[5] * grv0);
      *reinterpret_cast<__half2 *>(&smem.s_v[sr2][c_b + 4]) = __floats2half2_rn(vd_acc[6] * grv2, vd_acc[7] * grv2);

      const int idx0 = tx;
      const int idx1 = tx + BLOCK_THREADS;
      *reinterpret_cast<uint4 *>(&smem.s_ap[idx0 >> 3][(idx0 & 7) * HALVES_PER_U4]) = p_pre0;
      *reinterpret_cast<uint4 *>(&smem.s_ap[idx1 >> 3][(idx1 & 7) * HALVES_PER_U4]) = p_pre1;
    }
    __syncthreads();

    // Overlaps next chunk's global fetches with the 80 HMMA instructions of output and state update.
    if (c + 1 < chunks) {
      prefetch_chunk(c + 1);
    }

    float o_acc[8] = {};
#pragma unroll
    for (int k_off = 0; k_off < DK; k_off += HALVES_PER_U4) {
      const uint4 qa = *reinterpret_cast<const uint4 *>(&smem.s_q[sb + mma_row][k_off]);
      const uint2 hb0 = *reinterpret_cast<const uint2 *>(&smem.s_h[k_off + vk][vn_col]);
      const uint2 hb1 = *reinterpret_cast<const uint2 *>(&smem.s_h[k_off + 4 + vk][vn_col]);
      mma_m8n8k4_rr(o_acc, qa.x, qa.y, hb0.x, hb0.y);
      mma_m8n8k4_rr(o_acc, qa.z, qa.w, hb1.x, hb1.y);
    }
    {
      const float ge0 = smem.s_gexp[sr0];
      const float ge2 = smem.s_gexp[sr2];
      o_acc[0] *= ge0;
      o_acc[1] *= ge0;
      o_acc[4] *= ge0;
      o_acc[5] *= ge0;
      o_acc[2] *= ge2;
      o_acc[3] *= ge2;
      o_acc[6] *= ge2;
      o_acc[7] *= ge2;
    }
#pragma unroll
    for (int k_off = 0; k_off < CHUNK; k_off += HALVES_PER_U4) {
      const uint4 pa = *reinterpret_cast<const uint4 *>(&smem.s_ap[sb + mma_row][k_off]);
      const uint2 vdb0 = *reinterpret_cast<const uint2 *>(&smem.s_vd[k_off + vk][vn_col]);
      const uint2 vdb1 = *reinterpret_cast<const uint2 *>(&smem.s_vd[k_off + 4 + vk][vn_col]);
      mma_m8n8k4_rr(o_acc, pa.x, pa.y, vdb0.x, vdb0.y);
      mma_m8n8k4_rr(o_acc, pa.z, pa.w, vdb1.x, vdb1.y);
    }

    auto emit_o2 = [&](int sr, int cb_off, float v0, float v1) {
      if (sr < valid_len && cb_off < bv) {
        *reinterpret_cast<__half2 *>(out_base + static_cast<size_t>(left + sr) * out_row_span + cb_off) =
            __floats2half2_rn(v0, v1);
      }
    };
    emit_o2(sr0, c_b, o_acc[0], o_acc[1]);
    emit_o2(sr2, c_b, o_acc[2], o_acc[3]);
    emit_o2(sr0, c_b + 4, o_acc[4], o_acc[5]);
    emit_o2(sr2, c_b + 4, o_acc[6], o_acc[7]);

    {
      const float g_last = smem.s_gexp[CHUNK - 1];
#pragma unroll
      for (int b = 0; b < K_BLOCKS; ++b) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          h_reg[b][e] *= g_last;
        }
      }
      const int am = (lane & 16) ? 4 : 0;
#pragma unroll
      for (int k_off = 0; k_off < CHUNK; k_off += 4) {
        const uint2 vnb = *reinterpret_cast<const uint2 *>(&smem.s_v[k_off + vk][vn_col]);
#pragma unroll
        for (int b = 0; b < K_BLOCKS; ++b) {
          const int kb = warp * WARP_K_ROWS + b * 8 + am;
          const uint2 ka = *reinterpret_cast<const uint2 *>(&smem.s_k[k_off + vk][kb]);
          mma_m8n8k4_cr(h_reg[b], ka.x, ka.y, vnb.x, vnb.y);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int b = 0; b < K_BLOCKS; ++b) {
    const int kb = warp * WARP_K_ROWS + b * 8;
    const int kr0 = kb + r_off;
    const int kr2 = kr0 + 2;
    auto wr = [&](int kr, int vc, float val) {
      if (vc < bv) {
        st_ptr[kr * DV + col_start + vc] = val;
      }
    };
    wr(kr0, c_b, h_reg[b][0]);
    wr(kr0, c_b + 1, h_reg[b][1]);
    wr(kr2, c_b, h_reg[b][2]);
    wr(kr2, c_b + 1, h_reg[b][3]);
    wr(kr0, c_b + 4, h_reg[b][4]);
    wr(kr0, c_b + 5, h_reg[b][5]);
    wr(kr2, c_b + 4, h_reg[b][6]);
    wr(kr2, c_b + 5, h_reg[b][7]);
  }
}

template <int DK, int DV>
cudaError_t launch_gdn_prefill(const float *q, const float *k, const float *v, const float *g,
                               const float *beta, float *state, __half *out, const Scratch &s,
                               int bh, int seq_len, const int32_t *slot_indices, int num_heads,
                               cudaStream_t st) {
  if (seq_len <= 0 || bh <= 0 || num_heads <= 0 || bh % num_heads != 0) {
    return cudaErrorInvalidValue;
  }
  const int chunks = (seq_len + CHUNK - 1) / CHUNK;
  constexpr size_t REC_SMEM = sizeof(GdnRecurrentSmem<DK>);

  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) {
    return err;
  }
  static uint32_t configured_prep_mask = 0u;
  const uint32_t dev_bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if ((configured_prep_mask & dev_bit) == 0u) {
    err = cudaFuncSetAttribute(
        gdn_cumsum_kkt_prep_ap_kernel<DK>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) {
      return err;
    }
    configured_prep_mask |= dev_bit;
  }

  gdn_cumsum_kkt_prep_ap_kernel<DK><<<dim3(chunks, bh), BLOCK_THREADS, 0, st>>>(
      q, k, g, beta, s, seq_len, chunks, slot_indices, num_heads);

  if constexpr (DK == QWEN_DK && DV == QWEN_DV) {
    if (num_heads == QWEN_HEADS) {
      static uint32_t configured_rec80_mask = 0u;
      if ((configured_rec80_mask & dev_bit) == 0u) {
        err = cudaFuncSetAttribute(
            gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H12, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(REC_SMEM));
        if (err != cudaSuccess) {
          return err;
        }
        configured_rec80_mask |= dev_bit;
      }
      const int batch = bh / QWEN_HEADS;
      gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H12, false><<<dim3(V100_SMS, batch), BLOCK_THREADS, REC_SMEM, st>>>(
          v, state, s, out, seq_len, chunks, slot_indices, num_heads, 0, 0, 0);
      return cudaGetLastError();
    }
    if (num_heads == QWEN_TP8_HEADS && bh == QWEN_TP8_HEADS) {
      static uint32_t configured_rec80_h6_mask = 0u;
      if ((configured_rec80_h6_mask & dev_bit) == 0u) {
        err = cudaFuncSetAttribute(
            gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H6, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(REC_SMEM));
        if (err != cudaSuccess) {
          return err;
        }
        configured_rec80_h6_mask |= dev_bit;
      }
      gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H6, false><<<dim3(V100_SMS, 1), BLOCK_THREADS, REC_SMEM, st>>>(
          v, state, s, out, seq_len, chunks, slot_indices, num_heads, 0, 0, 0);
      return cudaGetLastError();
    }
    if (num_heads == QWEN4_HEADS && bh == QWEN4_HEADS) {
      static uint32_t configured_rec80_h8_mask = 0u;
      if ((configured_rec80_h8_mask & dev_bit) == 0u) {
        err = cudaFuncSetAttribute(
            gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H8, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(REC_SMEM));
        if (err != cudaSuccess) {
          return err;
        }
        configured_rec80_h8_mask |= dev_bit;
      }
      gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H8, false><<<dim3(V100_SMS, 1), BLOCK_THREADS, REC_SMEM, st>>>(
          v, state, s, out, seq_len, chunks, slot_indices, num_heads, 0, 0, 0);
      return cudaGetLastError();
    }
    if (num_heads == QWEN4_TP8_HEADS && bh == QWEN4_TP8_HEADS) {
      static uint32_t configured_rec80_h4_mask = 0u;
      if ((configured_rec80_h4_mask & dev_bit) == 0u) {
        err = cudaFuncSetAttribute(
            gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H4, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(REC_SMEM));
        if (err != cudaSuccess) {
          return err;
        }
        configured_rec80_h4_mask |= dev_bit;
      }
      gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H4, false><<<dim3(V100_SMS, 1), BLOCK_THREADS, REC_SMEM, st>>>(
          v, state, s, out, seq_len, chunks, slot_indices, num_heads, 0, 0, 0);
      return cudaGetLastError();
    }
    if (num_heads == QWEN4_TP2_HEADS) {
      static uint32_t configured_rec80_h16_mask = 0u;
      if ((configured_rec80_h16_mask & dev_bit) == 0u) {
        err = cudaFuncSetAttribute(
            gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H16, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(REC_SMEM));
        if (err != cudaSuccess) {
          return err;
        }
        configured_rec80_h16_mask |= dev_bit;
      }
      const int batch = bh / QWEN4_TP2_HEADS;
      gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H16, false>
          <<<dim3(V100_SMS, batch), BLOCK_THREADS, REC_SMEM, st>>>(
              v, state, s, out, seq_len, chunks, slot_indices, num_heads, 0, 0, 0);
      return cudaGetLastError();
    }
  }

  static uint32_t configured_rec_gen_mask = 0u;
  if ((configured_rec_gen_mask & dev_bit) == 0u) {
    err = cudaFuncSetAttribute(
        gdn_recurrent_kernel<DK, DV, REC_MODE_GENERIC, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(REC_SMEM));
    if (err != cudaSuccess) {
      return err;
    }
    configured_rec_gen_mask |= dev_bit;
  }
  const int v_tile =
      (DV % FULL_SLICE == 0 && bh * (DV / NARROW_SLICE) > V100_SMS && bh * (DV / FULL_SLICE) <= V100_SMS)
          ? FULL_SLICE
          : NARROW_SLICE;
  const int v_slices = (DV + v_tile - 1) / v_tile;
  gdn_recurrent_kernel<DK, DV, REC_MODE_GENERIC, false><<<dim3(v_slices, bh), BLOCK_THREADS, REC_SMEM, st>>>(
      v, state, s, out, seq_len, chunks, slot_indices, num_heads, v_tile, 0, 0);
  return cudaGetLastError();
}

template <int DK, int DV>
cudaError_t launch_gdn_prefill_convolved_f16(const __half *mixed_qkv, const __half *b, const __half *a,
                                             const float *a_log, const float *dt_bias, float *state, __half *out,
                                             const Scratch &s, int bh, int seq_len, const int32_t *slot_indices,
                                             int num_k_heads, int num_heads, int tiled_v_heads, cudaStream_t st) {
  if (seq_len <= 0 || bh <= 0 || num_heads <= 0 || num_k_heads <= 0 || bh % num_heads != 0 ||
      num_heads % num_k_heads != 0 || reinterpret_cast<uintptr_t>(mixed_qkv) % 16 != 0) {
    return cudaErrorInvalidValue;
  }
  const int chunks = (seq_len + CHUNK - 1) / CHUNK;
  constexpr size_t REC_SMEM = sizeof(GdnRecurrentSmem<DK>);

  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) {
    return err;
  }
  static uint32_t configured_prep_f16_mask = 0u;
  const uint32_t dev_bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if ((configured_prep_f16_mask & dev_bit) == 0u) {
    err = cudaFuncSetAttribute(
        gdn_cumsum_kkt_prep_ap_f16_kernel<DK, DV>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) {
      return err;
    }
    configured_prep_f16_mask |= dev_bit;
  }

  gdn_cumsum_kkt_prep_ap_f16_kernel<DK, DV><<<dim3(chunks, bh), BLOCK_THREADS, 0, st>>>(
      mixed_qkv, b, a, a_log, dt_bias, s, seq_len, chunks, slot_indices, num_k_heads, num_heads, tiled_v_heads);

  const int v_head_base = 2 * num_k_heads * DK;
  const int conv_dim = v_head_base + num_heads * DV;
  if constexpr (DK == QWEN_DK && DV == QWEN_DV) {
    if (num_heads == QWEN_HEADS) {
      static uint32_t configured_rec80_f16_mask = 0u;
      if ((configured_rec80_f16_mask & dev_bit) == 0u) {
        err = cudaFuncSetAttribute(
            gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H12, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(REC_SMEM));
        if (err != cudaSuccess) {
          return err;
        }
        configured_rec80_f16_mask |= dev_bit;
      }
      const int batch = bh / QWEN_HEADS;
      gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H12, true><<<dim3(V100_SMS, batch), BLOCK_THREADS, REC_SMEM, st>>>(
          mixed_qkv, state, s, out, seq_len, chunks, slot_indices, num_heads, 0, conv_dim, v_head_base);
      return cudaGetLastError();
    }
    if (num_heads == QWEN_TP8_HEADS) {
      static uint32_t configured_rec80_h6_f16_mask = 0u;
      if ((configured_rec80_h6_f16_mask & dev_bit) == 0u) {
        err = cudaFuncSetAttribute(
            gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H6, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(REC_SMEM));
        if (err != cudaSuccess) {
          return err;
        }
        configured_rec80_h6_f16_mask |= dev_bit;
      }
      const int batch = bh / QWEN_TP8_HEADS;
      gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H6, true><<<dim3(V100_SMS, batch), BLOCK_THREADS, REC_SMEM, st>>>(
          mixed_qkv, state, s, out, seq_len, chunks, slot_indices, num_heads, 0, conv_dim, v_head_base);
      return cudaGetLastError();
    }
    if (num_heads == QWEN4_HEADS && bh == QWEN4_HEADS) {
      static uint32_t configured_rec80_h8_f16_mask = 0u;
      if ((configured_rec80_h8_f16_mask & dev_bit) == 0u) {
        err = cudaFuncSetAttribute(
            gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H8, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(REC_SMEM));
        if (err != cudaSuccess) {
          return err;
        }
        configured_rec80_h8_f16_mask |= dev_bit;
      }
      gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H8, true><<<dim3(V100_SMS, 1), BLOCK_THREADS, REC_SMEM, st>>>(
          mixed_qkv, state, s, out, seq_len, chunks, slot_indices, num_heads, 0, conv_dim, v_head_base);
      return cudaGetLastError();
    }
    if (num_heads == QWEN4_TP8_HEADS && bh == QWEN4_TP8_HEADS) {
      static uint32_t configured_rec80_h4_f16_mask = 0u;
      if ((configured_rec80_h4_f16_mask & dev_bit) == 0u) {
        err = cudaFuncSetAttribute(
            gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H4, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(REC_SMEM));
        if (err != cudaSuccess) {
          return err;
        }
        configured_rec80_h4_f16_mask |= dev_bit;
      }
      gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H4, true><<<dim3(V100_SMS, 1), BLOCK_THREADS, REC_SMEM, st>>>(
          mixed_qkv, state, s, out, seq_len, chunks, slot_indices, num_heads, 0, conv_dim, v_head_base);
      return cudaGetLastError();
    }
    if (num_heads == QWEN4_TP2_HEADS) {
      static uint32_t configured_rec80_h16_f16_mask = 0u;
      if ((configured_rec80_h16_f16_mask & dev_bit) == 0u) {
        err = cudaFuncSetAttribute(
            gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H16, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(REC_SMEM));
        if (err != cudaSuccess) {
          return err;
        }
        configured_rec80_h16_f16_mask |= dev_bit;
      }
      const int batch = bh / QWEN4_TP2_HEADS;
      gdn_recurrent_kernel<DK, DV, REC_MODE_80CTA_H16, true>
          <<<dim3(V100_SMS, batch), BLOCK_THREADS, REC_SMEM, st>>>(
              mixed_qkv, state, s, out, seq_len, chunks, slot_indices, num_heads, 0, conv_dim,
              v_head_base);
      return cudaGetLastError();
    }
  }

  static uint32_t configured_rec_gen_f16_mask = 0u;
  if ((configured_rec_gen_f16_mask & dev_bit) == 0u) {
    err = cudaFuncSetAttribute(
        gdn_recurrent_kernel<DK, DV, REC_MODE_GENERIC, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(REC_SMEM));
    if (err != cudaSuccess) {
      return err;
    }
    configured_rec_gen_f16_mask |= dev_bit;
  }
  const int v_tile =
      (DV % FULL_SLICE == 0 && bh * (DV / NARROW_SLICE) > V100_SMS && bh * (DV / FULL_SLICE) <= V100_SMS)
          ? FULL_SLICE
          : NARROW_SLICE;
  const int v_slices = (DV + v_tile - 1) / v_tile;
  gdn_recurrent_kernel<DK, DV, REC_MODE_GENERIC, true><<<dim3(v_slices, bh), BLOCK_THREADS, REC_SMEM, st>>>(
      mixed_qkv, state, s, out, seq_len, chunks, slot_indices, num_heads, v_tile, conv_dim, v_head_base);
  return cudaGetLastError();
}

}  // namespace

extern "C" int32_t mistralrs_v100_gdn_chunk_size() { return CHUNK; }

extern "C" int32_t mistralrs_v100_gdn_chunk_prefill_convolved_f16(
    const __half *mixed_qkv, const __half *b, const __half *a, const float *a_log, const float *dt_bias,
    float *state, __half *out, const Scratch *scratch, int bh, int seq_len, const int32_t *slot_indices,
    int num_k_heads, int num_heads, int tiled_v_heads, int64_t stream) {
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  return launch_gdn_prefill_convolved_f16<QWEN_DK, QWEN_DV>(
      mixed_qkv, b, a, a_log, dt_bias, state, out, *scratch, bh, seq_len, slot_indices, num_k_heads, num_heads,
      tiled_v_heads, st);
}

extern "C" int32_t mistralrs_v100_gdn_chunk_prefill_dims(
    const float *q, const float *k, const float *v, const float *g, const float *beta,
    float *state, __half *out, const Scratch *scratch, int bh, int seq_len,
    const int32_t *slot_indices, int num_heads, int dk, int dv, int64_t stream) {
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const Scratch s = *scratch;
  if (dk == 128 && dv == 128) {
    return launch_gdn_prefill<128, 128>(q, k, v, g, beta, state, out, s, bh, seq_len, slot_indices, num_heads, st);
  }
  if (dk == 64 && dv == 64) {
    return launch_gdn_prefill<64, 64>(q, k, v, g, beta, state, out, s, bh, seq_len, slot_indices, num_heads, st);
  }
  if (dk == 128 && dv == 64) {
    return launch_gdn_prefill<128, 64>(q, k, v, g, beta, state, out, s, bh, seq_len, slot_indices, num_heads, st);
  }
  if (dk == 64 && dv == 128) {
    return launch_gdn_prefill<64, 128>(q, k, v, g, beta, state, out, s, bh, seq_len, slot_indices, num_heads, st);
  }
  return cudaErrorInvalidValue;
}

extern "C" int32_t mistralrs_v100_gdn_chunk_prefill(
    const float *q, const float *k, const float *v, const float *g, const float *beta,
    float *state, __half *out, const Scratch *scratch, int bh, int seq_len,
    const int32_t *slot_indices, int num_heads, int64_t stream) {
  return mistralrs_v100_gdn_chunk_prefill_dims(
      q, k, v, g, beta, state, out, scratch, bh, seq_len, slot_indices, num_heads, QWEN_DK, QWEN_DV, stream);
}
