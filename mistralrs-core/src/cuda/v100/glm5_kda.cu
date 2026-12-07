// GLM-5.3-Flash KDA (gated delta rule, per-channel decay) V100 kernels. Projection rows are
// [q | k | v | b | f_a | g_a] over the local heads, conv states [B][LC][3] f32, recurrent states [B][H][V][K] f32.
// Per head and token: g = lb * sigmoid(exp(A) * (f_b(f_a) + dt_bias)), S = S * exp(g)[k], d = beta * (v - S k),
// S += d k^T, o = S q, y = rmsnorm(o) * w * sigmoid(g_b(g_a)); q, k l2-normed, q scaled by K^-0.5.
// Prefill takes 64-token chunks in the WY form, with G the in-chunk cumulative log decay per key and S0 the state
// entering a chunk: U = T (beta v) - T (beta k exp(G)) S0^T, O = (q exp(G)) S0^T + P U,
// S1 = S0 diag(exp(G_last)) + U^T (k exp(G_last - G)), with T = (I + A)^-1 and A, P the decayed in-chunk grams.
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include "v100_sm70_mma.cuh"

namespace {

constexpr int MAX_DEVICES = 16;

constexpr int HEAD_DIM = 128;
constexpr int CONV_TAPS = 4;
constexpr int CONV_HIST = CONV_TAPS - 1;
constexpr int QKV = 3;
constexpr int WARP = 32;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr float L2_EPS = 1e-6f;
constexpr float FP16_FINITE_MAX = 65504.0f;
constexpr float SILU_NEG_INF_CUTOFF = -80.0f;
constexpr int F4 = 4;
constexpr int HALVES_PER_U4 = 8;
static_assert(HEAD_DIM == WARP * F4, "a warp holds one head row as float4");

// Decode: one block per (value tile, head, row), 8 lanes per value row, 16 keys each. Every block forms its head's
// decays from f_b (L2-resident after the first block) and its own rows' output gates; the block that finishes a
// head last applies the RMSNorm and rolls the q / k conv states.
constexpr int DR_THREADS = HEAD_DIM;
constexpr int DR_WARPS = DR_THREADS / WARP;
constexpr int DR_ROW_LANES = 8;
constexpr int DR_VB = DR_THREADS / DR_ROW_LANES;
constexpr int DR_VTILES = HEAD_DIM / DR_VB;
constexpr int DR_KVECS = HEAD_DIM / (DR_ROW_LANES * F4);
// f_b / g_b rows are 256 bytes, 4 lanes each.
constexpr int LR_ROW_LANES = 4;
constexpr int LR_ROWS_PER_PASS = DR_THREADS / LR_ROW_LANES;
constexpr int LR_PASSES = HEAD_DIM / LR_ROWS_PER_PASS;
constexpr int LR_VECS = HEAD_DIM / (LR_ROW_LANES * HALVES_PER_U4);
constexpr int GATE_THREADS = DR_VB * LR_ROW_LANES;
static_assert(GATE_THREADS % WARP == 0, "gate rows fill whole warps");
// Rows per decode launch; the per-head completion counters are sized for it.
constexpr int DECODE_MAX_ROWS = 64;
// Decode scratch per row: the recurrent output and its gated, weighted copy, LC floats each.
constexpr int DECODE_SCRATCH_ROWS = 2;

// Fused prefill prep folds 2 * PREP_TOK Q/K L2 norms in one warp pass; two 128-thread halves cover CHUNK=64 rows.
constexpr int PREP_TOK = WARP / 2;

// Chunked prefill (WY form) on WMMA: f16 operands, f32 accumulation, 64-token chunks.
constexpr int CHUNK = 64;
constexpr int WMMA_DIM = 16;
constexpr int CK_THREADS = 256;
constexpr int CK_WARPS = CK_THREADS / WARP;
constexpr int PREP_HALVES = CK_THREADS / HEAD_DIM;
constexpr int PREP_HALF_WARPS = CK_WARPS / PREP_HALVES;
// Padding keeps WMMA leading dimensions legal and staggers banks.
constexpr int PAD_H = 8;
constexpr int PAD_F = 4;
constexpr int LD_KH = HEAD_DIM + PAD_H;
constexpr int LD_KF = HEAD_DIM + PAD_F;
constexpr int LD_CF = CHUNK + PAD_F;
constexpr int LD_CH = CHUNK + PAD_H;
constexpr int ROW_VECS = HEAD_DIM / F4;
constexpr int ROW_HVECS = HEAD_DIM / HALVES_PER_U4;
constexpr int CHUNK_TILES = CHUNK / WMMA_DIM;
constexpr int DK_TILES = HEAD_DIM / WMMA_DIM;
// float4s per thread of an f32 [CHUNK][128] tile; thread tid holds rows tid / ROW_VECS + n * ROWS_PER_PASS.
constexpr int TILE_F4 = CHUNK * ROW_VECS / CK_THREADS;
constexpr int ROWS_PER_PASS = CK_THREADS / ROW_VECS;
// uint4s per thread of an f16 [CHUNK][128] tile.
constexpr int TILE_U4 = CHUNK * ROW_HVECS / CK_THREADS;
// A and P go in SUB-row blocks so exp(G_i - G_ref) stays within f32 (16 steps of at most -5).
constexpr int SUB = 16;
constexpr int SUB_BLOCKS = CHUNK / SUB;
constexpr int SUB_F4 = TILE_F4 / SUB_BLOCKS;
static_assert(SUB * SUB == CK_THREADS, "one A / P entry per thread per block pair");
static_assert(SUB_F4 * ROWS_PER_PASS == SUB, "a thread's tile rows split evenly over the blocks");
// T is solved in SOLVE x SOLVE blocks: diagonal blocks by one warp each, the rest by the whole block.
constexpr int SOLVE = 16;
constexpr int SOLVE_BLOCKS = CHUNK / SOLVE;
static_assert(SOLVE * SOLVE == CK_THREADS, "one thread per element of a solve block");
static_assert(SOLVE_BLOCKS <= CK_WARPS, "one warp per diagonal block");
// Prepare: cumulative G (f32) first, then A / T (f32) alongside f16 WMMA A / P tiles, then f16 T + operand + f32 stage.
constexpr size_t G_BYTES = CHUNK * LD_KF * sizeof(float);
constexpr size_t A_BYTES = CHUNK * LD_CF * sizeof(float);
constexpr size_t TILE_H_BYTES = CHUNK * LD_KH * sizeof(__half);
constexpr size_t TS_BYTES = CHUNK * LD_CH * sizeof(__half);
constexpr size_t STAGE_BYTES = CHUNK * LD_CF * sizeof(float);
constexpr size_t SUB_H_BYTES = SUB * LD_KH * sizeof(__half);
constexpr size_t AP_STAGE_FLOATS = CK_WARPS * WMMA_DIM * WMMA_DIM;
constexpr size_t AP_STAGE_BYTES = AP_STAGE_FLOATS * sizeof(float);
constexpr size_t DIAG_OPERAND_BYTES = 3 * SUB * LD_KF * sizeof(float);
constexpr size_t SEP_REF_ROWS = SUB_BLOCKS - 1;
constexpr size_t SEP_REF_BYTES = SEP_REF_ROWS * HEAD_DIM * sizeof(float);
constexpr size_t QK_SMEM_BYTES = 2 * CHUNK * HEAD_DIM * sizeof(__half);
constexpr size_t PREPARE_TRI_BYTES = TILE_H_BYTES + TS_BYTES + STAGE_BYTES;
static_assert(G_BYTES + SEP_REF_BYTES <= PREPARE_TRI_BYTES, "cumulative G and separator refs fit prepare smem");
static_assert(A_BYTES + 3 * SUB_H_BYTES + AP_STAGE_BYTES + SEP_REF_BYTES <= PREPARE_TRI_BYTES,
              "WMMA A / P tiles fit prepare smem");
static_assert(A_BYTES + DIAG_OPERAND_BYTES + HEAD_DIM * sizeof(float) <= PREPARE_TRI_BYTES,
              "diagonal f32 A / P operands and ref fit prepare smem");
static_assert((CK_WARPS * WARP + PREP_HALVES * WARP) * sizeof(float) <= PREPARE_TRI_BYTES,
              "fused Q/K norm reduction fits prepare work smem");
constexpr size_t PREPARE_SMEM_BYTES = PREPARE_TRI_BYTES;
static_assert(PREPARE_SMEM_BYTES + CHUNK * sizeof(float) <= 48 * 1024,
              "prepare smem stays within 48 KB for 2 CTAs/SM on SM70");
// PTX prepare keeps k_sm and q_sm in SMEM (zero HBM staging), register-resident G cumsum, and 2 CTAs/SM <= 48 KiB.
constexpr int BAND_ROWS = 8;
constexpr int BAND_COUNT = CHUNK / BAND_ROWS;
constexpr int DIAG_REF_ROW = 3;
constexpr int AS_LD = SOLVE + 1;
constexpr int AS_BLK_FLOATS = SOLVE * AS_LD;
constexpr int AS_TRI_BLOCKS = SOLVE_BLOCKS * (SOLVE_BLOCKS + 1) / 2;
constexpr int AS_OFF_BLOCKS = SOLVE_BLOCKS * (SOLVE_BLOCKS - 1) / 2;
constexpr int X_TMP_BLOCKS = SOLVE_BLOCKS - 1;
constexpr int DIAG_BLOCK_SUB = SOLVE / 2;
constexpr int DIAG_SUB_LD = DIAG_BLOCK_SUB + 1;
constexpr int FOLD16 = WARP / 2;
constexpr int PTX_PREP_BATCH = CHUNK / (PREP_HALVES * 2);
constexpr int PTX_PREP_BATCHES = (CHUNK / PREP_HALVES) / PTX_PREP_BATCH;
constexpr size_t QK_ONE_BYTES = CHUNK * HEAD_DIM * sizeof(__half);
constexpr size_t PTX_META_BYTES = (SEP_REF_ROWS * HEAD_DIM + CHUNK) * sizeof(float);
constexpr size_t PTX_WORK_OFFSET = QK_ONE_BYTES + PTX_META_BYTES;
constexpr size_t AS_TRI_BYTES = AS_TRI_BLOCKS * AS_BLK_FLOATS * sizeof(float);
constexpr size_t T_OFF_BYTES = AS_OFF_BLOCKS * AS_BLK_FLOATS * sizeof(float);
constexpr size_t X_TMP_BYTES = X_TMP_BLOCKS * AS_BLK_FLOATS * sizeof(float);
constexpr size_t DIAG_SEP_BYTES = SUB_BLOCKS * HEAD_DIM * sizeof(float);
constexpr size_t G_BLK_BYTES = CK_WARPS * HEAD_DIM * sizeof(float);
constexpr size_t NORM_RED_BYTES = (PTX_PREP_BATCHES * CK_WARPS * PTX_PREP_BATCH +
                                   PTX_PREP_BATCHES * PREP_HALVES * PTX_PREP_BATCH) *
                                  sizeof(float);
constexpr size_t PTX_PHASE2_BYTES = AS_TRI_BYTES + TILE_H_BYTES + DIAG_SEP_BYTES;
constexpr size_t PTX_PHASE3_BYTES = AS_TRI_BYTES + T_OFF_BYTES + X_TMP_BYTES + TS_BYTES;
constexpr size_t PTX_PHASE4_BYTES = QK_ONE_BYTES + 3 * SUB_H_BYTES;
constexpr size_t PTX_WORK_BYTES = PTX_PHASE2_BYTES;
constexpr size_t PREPARE_PTX_SMEM_BYTES = PTX_WORK_OFFSET + PTX_WORK_BYTES;
static_assert(BAND_ROWS == TILE_F4, "each warp holds one 8-row band in gr");
static_assert(BAND_COUNT == CK_WARPS, "one 8-row band per warp");
static_assert(AS_TRI_BYTES + T_OFF_BYTES == TILE_H_BYTES, "as_tri + t_off aliases xy exactly");
static_assert(PTX_PHASE3_BYTES <= PTX_WORK_BYTES, "solve + ts fits prepare ptx work smem");
static_assert(PTX_PHASE4_BYTES <= PTX_WORK_BYTES, "q_sm + P tiles fit prepare ptx work smem");
static_assert(QK_ONE_BYTES + 2 * SUB_H_BYTES + DIAG_SEP_BYTES <= PTX_WORK_BYTES,
              "q_sm + diag P tiles and separators fit prepare ptx work smem");
static_assert(NORM_RED_BYTES + G_BLK_BYTES <= PTX_WORK_BYTES, "norm reduction and g_blk fit disjointly");
static_assert(QK_ONE_BYTES + NORM_RED_BYTES <= PTX_WORK_BYTES, "q_sm + norm reduction fits");
static_assert(SUB_BLOCKS * DIAG_BLOCK_SUB * DIAG_SUB_LD * sizeof(float) <= X_TMP_BYTES,
              "diagonal schur scratch fits x_tmp");
static_assert(PREPARE_PTX_SMEM_BYTES <= 48 * 1024,
              "prepare ptx smem stays within 48 KiB for 2 CTAs/SM on SM70");
static_assert(PTX_WORK_OFFSET % 32 == 0 && AS_TRI_BYTES % 32 == 0 && T_OFF_BYTES % 32 == 0 && X_TMP_BYTES % 32 == 0 &&
                  (PTX_WORK_BYTES - DIAG_SEP_BYTES) % 32 == 0,
              "prepare ptx smem regions stay 32-byte aligned");
// State walk: PTX mma.m8n8k4 register-resident FP32 state with Diophantine 80-CTA V-tiling across V100's 80 SMs.
constexpr int V100_SMS = 80;
constexpr int STATE_V_MAX = 32;
constexpr int STATE_V_LD = STATE_V_MAX + PAD_F;
constexpr int STATE_BH8 = 8;
constexpr int STATE_BH8_CTAS = 10;
constexpr int STATE_BH8_WIDE_SLOTS = 6;
constexpr int STATE_BH8_WIDE = 16;
constexpr int STATE_BH8_NARROW = 8;
constexpr int STATE_BH16 = 16;
constexpr int STATE_BH32 = 32;
constexpr int STATE_BH16_CTAS = 5;
constexpr int STATE_BH16_WIDE = 32;
constexpr int STATE_BH16_NARROW = 24;
constexpr int STATE_GENERIC_WIDE = 32;
constexpr int STATE_GENERIC_NARROW = 16;
constexpr int STATE_K_BLOCKS = HEAD_DIM / (CK_WARPS * 8);
constexpr int STATE_WARP_K_ROWS = HEAD_DIM / CK_WARPS;
constexpr int HALVES_PER_U2 = 4;
constexpr int STATE_U2_PER_ROW = STATE_V_MAX / HALVES_PER_U2;
constexpr int STATE_U_U2 = CHUNK * STATE_U2_PER_ROW / CK_THREADS;
constexpr int STATE_MIN_BLOCKS = 1;
static_assert(STATE_U_U2 * CK_THREADS == CHUNK * STATE_U2_PER_ROW, "chunk u2 tiles split evenly");
static_assert(STATE_K_BLOCKS * CK_WARPS * 8 == HEAD_DIM, "warps partition K rows evenly");
struct KdaStateSmem {
  __align__(16) __half wk_sm[CHUNK][LD_KH];
  __align__(16) __half s_h[HEAD_DIM][STATE_V_LD];
  __align__(16) __half s_u[CHUNK][STATE_V_LD];
  __align__(16) float s_gl[HEAD_DIM];
};
constexpr size_t STATE_SMEM_BYTES = sizeof(KdaStateSmem);
static_assert(STATE_SMEM_BYTES <= 48 * 1024, "PTX state kernel stays under 48 KB for 2 CTAs/SM");
// Output reuses SMEM in 3 phases: (P, D), two K=64 halves of (qg, S_entering), then two 32-row f32 output halves.
constexpr int OUT_K_HALF = HEAD_DIM / 2;
constexpr int OUT_HALF_HVECS = OUT_K_HALF / HALVES_PER_U4;
constexpr int OUT_QH_U4 = CHUNK * OUT_HALF_HVECS / CK_THREADS;
constexpr int OUT_SH_U4 = OUT_K_HALF * ROW_HVECS / CK_THREADS;
constexpr size_t OUT_PHASE_BYTES = CHUNK * LD_CH * sizeof(__half) + CHUNK * LD_KH * sizeof(__half);
constexpr size_t OUT_STAGE_HALF_BYTES = (CHUNK / 2) * LD_KF * sizeof(float);
static_assert(OUT_QH_U4 * CK_THREADS == CHUNK * OUT_HALF_HVECS, "qg K-half splits evenly");
static_assert(OUT_SH_U4 * CK_THREADS == OUT_K_HALF * ROW_HVECS, "state K-half splits evenly");
static_assert(OUT_STAGE_HALF_BYTES <= OUT_PHASE_BYTES, "half output tile fits over phase operands");
constexpr size_t OUTPUT_SMEM_BYTES = OUT_PHASE_BYTES;
static_assert(OUTPUT_SMEM_BYTES * 3 <= 96 * 1024, "2-phase output kernel fits 3 CTAs/SM in 96 KiB SMEM");
constexpr int OUT_TILES_PER_WARP = CHUNK_TILES * DK_TILES / CK_WARPS;
constexpr int OUT_MIN_BLOCKS = 2;
constexpr int P_U4 = CHUNK * CHUNK / HALVES_PER_U4 / CK_THREADS;
// Scratch arrays start on 256-byte boundaries.
constexpr size_t SCRATCH_ALIGN_FLOATS = 64;

struct RaggedKdaRow {
  float *conv_state[QKV];
  float *state;
};

struct KdaArgs {
  const __half *proj;
  const __half *f_b_out;
  const __half *g_b_out;
  const float *conv_w[QKV];
  const __half *f_b;
  const __half *g_b;
  const float *dt_bias;
  const float *exp_a;
  const float *norm_w;
  float *conv_state[QKV];
  float *state;
  const RaggedKdaRow *ragged;
  float *scratch;
  int32_t *counters;
  __half *out;
  int32_t batch;
  int32_t seqlen;
  int32_t heads;
  int32_t proj_ld;
  float lower_bound;
  float rms_eps;
};

struct ProjLayout {
  int lc;
  int beta;
  int fa;
  int ga;
};

__device__ __forceinline__ ProjLayout proj_layout(int heads) {
  const int lc = heads * HEAD_DIM;
  return {lc, QKV * lc, QKV * lc + heads, QKV * lc + heads + HEAD_DIM};
}

__device__ __forceinline__ const float *conv_weight(const KdaArgs &a, int sec) {
  return sec == 0 ? a.conv_w[0] : (sec == 1 ? a.conv_w[1] : a.conv_w[2]);
}

__device__ __forceinline__ float *conv_state(const KdaArgs &a, int sec) {
  return sec == 0 ? a.conv_state[0] : (sec == 1 ? a.conv_state[1] : a.conv_state[2]);
}

__device__ __forceinline__ float saturate_f16(float x) {
  return fminf(fmaxf(x, -FP16_FINITE_MAX), FP16_FINITE_MAX);
}

__device__ __forceinline__ __half2 saturate_f16_pair(float a, float b) {
  return __floats2half2_rn(saturate_f16(a), saturate_f16(b));
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float silu_f(float x) {
  return x <= SILU_NEG_INF_CUTOFF ? 0.0f : x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float round_half(float x) { return __half2float(__float2half_rn(saturate_f16(x))); }

__device__ __forceinline__ float kda_log_decay(float g_raw, float bias, float exp_a, float lower_bound) {
  return lower_bound * sigmoid_f(exp_a * (g_raw + bias));
}

template <int N>
__device__ __forceinline__ float group_sum(float v) {
#pragma unroll
  for (int off = N / 2; off > 0; off >>= 1) {
    v += __shfl_xor_sync(FULL_MASK, v, off);
  }
  return v;
}

// After the fold, lane i holds the warp sum of v[i] (v has WARP entries).
template <int N>
__device__ __forceinline__ void fold_sums(float (&v)[WARP], int lane) {
  constexpr int HALF = N / 2;
  const bool upper = lane & HALF;
#pragma unroll
  for (int i = 0; i < HALF; ++i) {
    const float send = upper ? v[i] : v[i + HALF];
    const float keep = upper ? v[i + HALF] : v[i];
    v[i] = keep + __shfl_xor_sync(FULL_MASK, send, HALF);
  }
  if constexpr (HALF > 1) {
    fold_sums<HALF>(v, lane);
  }
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float4 mul4(float4 a, float4 b) {
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__device__ __forceinline__ float4 scale4(float s, float4 a) {
  return make_float4(s * a.x, s * a.y, s * a.z, s * a.w);
}

__device__ __forceinline__ float4 fma4(float s, float4 a, float4 b) {
  return make_float4(fmaf(s, a.x, b.x), fmaf(s, a.y, b.y), fmaf(s, a.z, b.z), fmaf(s, a.w, b.w));
}

__device__ __forceinline__ float4 sub4(float4 a, float4 b) {
  return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}

__device__ __forceinline__ float4 exp4(float4 x) {
  return make_float4(__expf(x.x), __expf(x.y), __expf(x.z), __expf(x.w));
}

__device__ __forceinline__ float4 ld4(const float *p) { return *reinterpret_cast<const float4 *>(p); }

__device__ __forceinline__ void st4(float *p, float4 x) { *reinterpret_cast<float4 *>(p) = x; }

__device__ __forceinline__ void store_half4(__half *dst, float4 x) {
  __half2 *o = reinterpret_cast<__half2 *>(dst);
  o[0] = saturate_f16_pair(x.x, x.y);
  o[1] = saturate_f16_pair(x.z, x.w);
}

__device__ __forceinline__ float dot8_hh(uint4 w, uint4 x) {
  const __half2 *wh = reinterpret_cast<const __half2 *>(&w);
  const __half2 *xh = reinterpret_cast<const __half2 *>(&x);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < HALVES_PER_U4 / 2; ++i) {
    const float2 p = __half22float2(wh[i]);
    const float2 q = __half22float2(xh[i]);
    acc = fmaf(p.x, q.x, acc);
    acc = fmaf(p.y, q.y, acc);
  }
  return acc;
}

using namespace nvcuda::wmma;
using FragA = fragment<matrix_a, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, row_major>;
using FragAT = fragment<matrix_a, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, col_major>;
using FragB = fragment<matrix_b, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, row_major>;
using FragBT = fragment<matrix_b, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, col_major>;
using FragC = fragment<accumulator, WMMA_DIM, WMMA_DIM, WMMA_DIM, float>;

struct ConvTap {
  float s1;
  float s2;
  float x;
  float y;
};

__device__ __forceinline__ float *decode_conv_state(const KdaArgs &a, int sec, int m, int c, size_t state_row) {
  if (a.ragged != nullptr) {
    const RaggedKdaRow &r = a.ragged[m];
    float *base = sec == 0 ? r.conv_state[0] : (sec == 1 ? r.conv_state[1] : r.conv_state[2]);
    return base + (size_t)c * CONV_HIST;
  }
  return conv_state(a, sec) + state_row * CONV_HIST;
}

__device__ __forceinline__ ConvTap conv_silu(const KdaArgs &a, int sec, int m, size_t state_row, int c, float x) {
  const float *cw = conv_weight(a, sec) + (size_t)c * CONV_TAPS;
  const float *cs = decode_conv_state(a, sec, m, c, state_row);
  const float s0 = cs[0];
  const float s1 = cs[1];
  const float s2 = cs[2];
  return {s1, s2, x, silu_f(cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * x)};
}

__device__ __forceinline__ void conv_roll(const KdaArgs &a, int sec, int m, int c, size_t state_row, const ConvTap &tap) {
  float *cs = decode_conv_state(a, sec, m, c, state_row);
  cs[0] = tap.s1;
  cs[1] = tap.s2;
  cs[2] = tap.x;
}

// grid (DR_VTILES, H, rows), DR_THREADS threads; counters zero on entry and on exit.
__global__ void __launch_bounds__(DR_THREADS) kda_decode_kernel(const KdaArgs a) {
  const int vt = blockIdx.x;
  const int h = blockIdx.y;
  const int m = blockIdx.z;
  const int t = threadIdx.x;
  const int lane = t % WARP;
  const int warp = t / WARP;
  const int heads = a.heads;
  const ProjLayout pl = proj_layout(heads);
  const __half *row = a.proj + (size_t)m * a.proj_ld;
  const size_t mh = (size_t)m * heads + h;
  const int c = h * HEAD_DIM + t;
  const size_t state_row = (size_t)m * pl.lc + c;
  float *o_buf = a.scratch;
  float *z_buf = a.scratch + (size_t)a.batch * pl.lc;

  __shared__ __align__(16) float s_q[HEAD_DIM];
  __shared__ __align__(16) float s_k[HEAD_DIM];
  __shared__ __align__(16) float s_d[HEAD_DIM];
  __shared__ float s_v[DR_VB];
  __shared__ float s_gate[DR_VB];
  __shared__ float s_scalar[3];
  __shared__ float s_red[DR_WARPS];
  __shared__ bool s_last;

  const int row_local = t / DR_ROW_LANES;
  const int part = t % DR_ROW_LANES;
  float *state_base = a.ragged != nullptr ? a.ragged[m].state + (size_t)h * HEAD_DIM * HEAD_DIM
                                          : a.state + mh * HEAD_DIM * HEAD_DIM;
  float4 *srow = reinterpret_cast<float4 *>(state_base + (size_t)(vt * DR_VB + row_local) * HEAD_DIM);
  float4 hs[DR_KVECS];
#pragma unroll
  for (int j = 0; j < DR_KVECS; ++j) {
    hs[j] = srow[j * DR_ROW_LANES + part];
  }
  const int lr_sub = t / LR_ROW_LANES;
  const int lr_part = t % LR_ROW_LANES;
  const uint4 *fa = reinterpret_cast<const uint4 *>(row + pl.fa);
  const uint4 *ga = reinterpret_cast<const uint4 *>(row + pl.ga);
  uint4 xa[LR_VECS];
  uint4 wf[LR_PASSES][LR_VECS];
  float bias[LR_PASSES];
#pragma unroll
  for (int v = 0; v < LR_VECS; ++v) {
    xa[v] = fa[v * LR_ROW_LANES + lr_part];
  }
#pragma unroll
  for (int p = 0; p < LR_PASSES; ++p) {
    const int r = h * HEAD_DIM + p * LR_ROWS_PER_PASS + lr_sub;
    const uint4 *wrow = reinterpret_cast<const uint4 *>(a.f_b + (size_t)r * HEAD_DIM);
#pragma unroll
    for (int v = 0; v < LR_VECS; ++v) {
      wf[p][v] = wrow[v * LR_ROW_LANES + lr_part];
    }
    bias[p] = a.dt_bias[r];
  }
  uint4 xg[LR_VECS];
  uint4 wg[LR_VECS];
  if (t < GATE_THREADS) {
    const uint4 *wrow =
        reinterpret_cast<const uint4 *>(a.g_b + (size_t)(h * HEAD_DIM + vt * DR_VB + lr_sub) * HEAD_DIM);
#pragma unroll
    for (int v = 0; v < LR_VECS; ++v) {
      xg[v] = ga[v * LR_ROW_LANES + lr_part];
      wg[v] = wrow[v * LR_ROW_LANES + lr_part];
    }
  }

  const ConvTap tq = conv_silu(a, 0, m, state_row, c, __half2float(row[c]));
  const ConvTap tk = conv_silu(a, 1, m, state_row, c, __half2float(row[pl.lc + c]));
  s_q[t] = tq.y;
  s_k[t] = tk.y;
  if (t < DR_VB) {
    // Only this block reads these value channels, so their conv states roll right away.
    const int cv = h * HEAD_DIM + vt * DR_VB + t;
    const size_t vrow = (size_t)m * pl.lc + cv;
    const ConvTap tv = conv_silu(a, 2, m, vrow, cv, __half2float(row[2 * pl.lc + cv]));
    s_v[t] = tv.y;
    conv_roll(a, 2, m, cv, vrow, tv);
  } else if (t == DR_VB) {
    s_scalar[2] = sigmoid_f(__half2float(row[pl.beta + h]));
  }
  const float exp_a = a.exp_a[h];
#pragma unroll
  for (int p = 0; p < LR_PASSES; ++p) {
    float acc = 0.0f;
#pragma unroll
    for (int v = 0; v < LR_VECS; ++v) {
      acc += dot8_hh(wf[p][v], xa[v]);
    }
    acc = group_sum<LR_ROW_LANES>(acc);
    if (lr_part == 0) {
      // f_b / g_b land in f16 in the reference and in 1Cat's fused op.
      s_d[p * LR_ROWS_PER_PASS + lr_sub] = __expf(kda_log_decay(round_half(acc), bias[p], exp_a, a.lower_bound));
    }
  }
  if (t < GATE_THREADS) {
    float acc = 0.0f;
#pragma unroll
    for (int v = 0; v < LR_VECS; ++v) {
      acc += dot8_hh(wg[v], xg[v]);
    }
    acc = group_sum<LR_ROW_LANES>(acc);
    if (lr_part == 0) {
      s_gate[lr_sub] = sigmoid_f(round_half(acc));
    }
  }
  __syncthreads();
  if (warp < 2) {
    const float4 v = reinterpret_cast<const float4 *>(warp == 0 ? s_q : s_k)[lane];
    const float ss = group_sum<WARP>(dot4(v, v));
    if (lane == 0) {
      s_scalar[warp] = rsqrtf(ss + L2_EPS) * (warp == 0 ? rsqrtf((float)HEAD_DIM) : 1.0f);
    }
  }
  __syncthreads();

  const float q_mul = s_scalar[0];
  const float k_mul = s_scalar[1];
  float4 k4[DR_KVECS];
  float dk_even = 0.0f;
  float dk_odd = 0.0f;
#pragma unroll
  for (int j = 0; j < DR_KVECS; ++j) {
    const int kb = (j * DR_ROW_LANES + part) * F4;
    k4[j] = ld4(&s_k[kb]);
    hs[j] = mul4(hs[j], ld4(&s_d[kb]));
    (j % 2 == 0 ? dk_even : dk_odd) += dot4(hs[j], k4[j]);
  }
  const float dk = group_sum<DR_ROW_LANES>(dk_even + dk_odd) * k_mul;
  const float delta_k = (s_v[row_local] - dk) * s_scalar[2] * k_mul;
  float dq_even = 0.0f;
  float dq_odd = 0.0f;
#pragma unroll
  for (int j = 0; j < DR_KVECS; ++j) {
    const int kb = (j * DR_ROW_LANES + part) * F4;
    hs[j] = fma4(delta_k, k4[j], hs[j]);
    (j % 2 == 0 ? dq_even : dq_odd) += dot4(hs[j], ld4(&s_q[kb]));
    srow[j * DR_ROW_LANES + part] = hs[j];
  }
  const float dq = group_sum<DR_ROW_LANES>(dq_even + dq_odd) * q_mul;
  if (part == 0) {
    const int v = vt * DR_VB + row_local;
    o_buf[mh * HEAD_DIM + v] = dq;
    z_buf[mh * HEAD_DIM + v] = dq * a.norm_w[v] * s_gate[row_local];
  }
  __threadfence();
  __syncthreads();
  if (t == 0) {
    s_last = atomicAdd(&a.counters[mh], 1) == DR_VTILES - 1;
  }
  __syncthreads();
  if (!s_last) {
    return;
  }
  __threadfence();
  const float o = __ldcg(&o_buf[mh * HEAD_DIM + t]);
  const float ss = group_sum<WARP>(o * o);
  if (lane == 0) {
    s_red[warp] = ss;
  }
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < DR_WARPS; ++w) {
    total += s_red[w];
  }
  a.out[state_row] = __float2half_rn(saturate_f16(__ldcg(&z_buf[mh * HEAD_DIM + t]) * rsqrtf(total / HEAD_DIM + a.rms_eps)));
  // Every other block of this head has read the q / k conv states by now.
  conv_roll(a, 0, m, c, state_row, tq);
  conv_roll(a, 1, m, c, state_row, tk);
  if (t == 0) {
    a.counters[mh] = 0;
  }
}

// Prefill scratch carved from one f32 buffer: per (B, H, chunk) the WY factors W, U' (= T beta V), decayed keys kd,
// q * Gamma, intra-chunk scores P, entering chunk state, D = U' - W S (all f16), and exp(G_last) (f32).
// Q, K, V conv/norm, log decay g, and beta stay fused in kda_chunk_prepare_kernel SMEM/registers.
struct ChunkScratch {
  __half *w;
  __half *u;
  __half *kd;
  __half *qg;
  __half *p;
  __half *states;
  __half *d;
  float *gl;
  int chunks;
};

__host__ __device__ __forceinline__ size_t align_floats(size_t n) {
  return (n + SCRATCH_ALIGN_FLOATS - 1) / SCRATCH_ALIGN_FLOATS * SCRATCH_ALIGN_FLOATS;
}

// Returns the floats the scratch takes; with `base`, also carves it.
__host__ __device__ __forceinline__ size_t chunk_scratch(int batch, int seqlen, int heads, float *base,
                                                         ChunkScratch *s) {
  const int chunks = (seqlen + CHUNK - 1) / CHUNK;
  const size_t nc = (size_t)batch * heads * chunks;
  const size_t rows = nc * CHUNK;
  const size_t sizes[] = {rows * HEAD_DIM / 2,
                          rows * HEAD_DIM / 2,
                          rows * HEAD_DIM / 2,
                          rows * HEAD_DIM / 2,
                          nc * CHUNK * CHUNK / 2,
                          nc * HEAD_DIM * HEAD_DIM / 2,
                          rows * HEAD_DIM / 2,
                          nc * HEAD_DIM};
  constexpr int PARTS = sizeof(sizes) / sizeof(sizes[0]);
  float *parts[PARTS];
  size_t off = 0;
  for (int i = 0; i < PARTS; ++i) {
    parts[i] = base ? base + off : nullptr;
    off += align_floats(sizes[i]);
  }
  if (s) {
    *s = {reinterpret_cast<__half *>(parts[0]),
          reinterpret_cast<__half *>(parts[1]),
          reinterpret_cast<__half *>(parts[2]),
          reinterpret_cast<__half *>(parts[3]),
          reinterpret_cast<__half *>(parts[4]),
          reinterpret_cast<__half *>(parts[5]),
          reinterpret_cast<__half *>(parts[6]),
          parts[7],
          chunks};
  }
  return off;
}

__device__ __forceinline__ ChunkScratch chunk_scratch(const KdaArgs &a) {
  ChunkScratch s;
  chunk_scratch(a.batch, a.seqlen, a.heads, a.scratch, &s);
  return s;
}

// dst rows of an f16 [64, 128] matrix = t[64][LD_CH] * x[64][LD_KH] directly via SM70 PTX mma.m8n8k4.rr.
__device__ __forceinline__ void tri_product(__half *dst, const __half *t, const __half *x, int warp, int lane) {
  const int quad = (lane >> 2) & 3;
  const int mma_row = v100_sm70::mma884_a_row(lane);
  const int r_off = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int sb = warp * 8;
  const int sr0 = sb + r_off;
  const int sr2 = sr0 + 2;
  const int c_b = quad * 8 + (((lane >> 1) & 1) << 1);
  const int vn_col = quad * 8 + ((lane & 16) ? 4 : 0);
  const int vk = lane & 3;
#pragma unroll
  for (int col_blk = 0; col_blk < HEAD_DIM; col_blk += STATE_V_MAX) {
    float acc[8] = {};
#pragma unroll
    for (int kk = 0; kk < CHUNK; kk += HALVES_PER_U4) {
      const uint4 ta = *reinterpret_cast<const uint4 *>(t + (sb + mma_row) * LD_CH + kk);
      const uint2 xb0 = *reinterpret_cast<const uint2 *>(x + (kk + vk) * LD_KH + col_blk + vn_col);
      const uint2 xb1 = *reinterpret_cast<const uint2 *>(x + (kk + 4 + vk) * LD_KH + col_blk + vn_col);
      v100_sm70::mma_m8n8k4_rr(acc, ta.x, ta.y, xb0.x, xb0.y);
      v100_sm70::mma_m8n8k4_rr(acc, ta.z, ta.w, xb1.x, xb1.y);
    }
    *reinterpret_cast<__half2 *>(dst + (size_t)sr0 * HEAD_DIM + col_blk + c_b) = saturate_f16_pair(acc[0], acc[1]);
    *reinterpret_cast<__half2 *>(dst + (size_t)sr2 * HEAD_DIM + col_blk + c_b) = saturate_f16_pair(acc[2], acc[3]);
    *reinterpret_cast<__half2 *>(dst + (size_t)sr0 * HEAD_DIM + col_blk + c_b + 4) = saturate_f16_pair(acc[4], acc[5]);
    *reinterpret_cast<__half2 *>(dst + (size_t)sr2 * HEAD_DIM + col_blk + c_b + 4) = saturate_f16_pair(acc[6], acc[7]);
  }
}

// Inverts diagonal block b of the unit lower triangular I + L held (strictly lower part) in a, in place; lane j < SOLVE
// carries column j: T[i][j] = -(L[i][j] + sum_{j < m < i} L[i][m] T[m][j]).
__device__ __forceinline__ void invert_diag_block(float *a, int b, int lane) {
  float *blk = a + b * SOLVE * LD_CF + b * SOLVE;
  const int j = lane;
  float t[SOLVE];
#pragma unroll
  for (int i = 0; i < SOLVE; ++i) {
    float acc = j < i ? blk[i * LD_CF + j] : 0.0f;
#pragma unroll
    for (int m = 0; m < SOLVE; ++m) {
      if (m > j && m < i) {
        acc = fmaf(blk[i * LD_CF + m], t[m], acc);
      }
    }
    t[i] = j < i ? -acc : (j == i ? 1.0f : 0.0f);
  }
  __syncwarp();
  if (j < SOLVE) {
#pragma unroll
    for (int i = 0; i < SOLVE; ++i) {
      blk[i * LD_CF + j] = t[i];
    }
  }
}

// T = (I + L)^-1 over the strictly lower L in a, in place: diagonal blocks first, then each off-diagonal block
// T[bi][bj] = -T[bi][bi] sum_{bj <= m < bi} L[bi][m] T[m][bj], rows of blocks in order and columns ascending so the
// L blocks a step reads are not yet overwritten.
__device__ __forceinline__ void solve_unit_lower(float *a, float *x, int tid) {
  const int warp = tid / WARP;
  if (warp < SOLVE_BLOCKS) {
    invert_diag_block(a, warp, tid % WARP);
  }
  __syncthreads();
  const int r = tid / SOLVE;
  const int c = tid % SOLVE;
  for (int bi = 1; bi < SOLVE_BLOCKS; ++bi) {
    const float *lrow = a + (bi * SOLVE + r) * LD_CF;
    for (int bj = 0; bj < bi; ++bj) {
      float acc = 0.0f;
      for (int mb = bj; mb < bi; ++mb) {
#pragma unroll
        for (int q = 0; q < SOLVE; ++q) {
          acc = fmaf(lrow[mb * SOLVE + q], a[(mb * SOLVE + q) * LD_CF + bj * SOLVE + c], acc);
        }
      }
      x[r * SOLVE + c] = acc;
      __syncthreads();
      float y = 0.0f;
#pragma unroll
      for (int q = 0; q < SOLVE; ++q) {
        y = fmaf(lrow[bi * SOLVE + q], x[q * SOLVE + c], y);
      }
      a[(bi * SOLVE + r) * LD_CF + bj * SOLVE + c] = -y;
      __syncthreads();
    }
  }
}

// A thread's TILE_F4 float4s of rows [t0, t0 + CHUNK) of an f32 [*, 128] matrix; rows past seqlen are zero.
__device__ __forceinline__ float4 ld4(const __half *p) {
  const uint2 raw = *reinterpret_cast<const uint2 *>(p);
  const __half2 *h = reinterpret_cast<const __half2 *>(&raw);
  const float2 lo = __half22float2(h[0]);
  const float2 hi = __half22float2(h[1]);
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

// Keeps gr[TILE_F4] in registers instead of forcing local stack allocation on dynamic sub-block index b.
__device__ __forceinline__ float4 select_gr(const float4 (&gr)[TILE_F4], int b, int j) {
  const int idx = b * SUB_F4 + j;
  float4 out = gr[0];
  if (idx == 1) {
    out = gr[1];
  } else if (idx == 2) {
    out = gr[2];
  } else if (idx == 3) {
    out = gr[3];
  } else if (idx == 4) {
    out = gr[4];
  } else if (idx == 5) {
    out = gr[5];
  } else if (idx == 6) {
    out = gr[6];
  } else if (idx == 7) {
    out = gr[7];
  }
  return out;
}

// Rows [b * SUB, (b + 1) * SUB) of chunk-local f16 src times exp(sign * (G[row] - ref)) into f16 [SUB][LD_KH].
__device__ __forceinline__ void decayed_rows_h(__half *dst, const __half *src, const float4 (&gr)[TILE_F4], int b,
                                               const float *ref, float sign, int tid) {
  const int col = (tid % ROW_VECS) * F4;
  const float4 r4 = ld4(ref + col);
#pragma unroll
  for (int j = 0; j < SUB_F4; ++j) {
    const int r = tid / ROW_VECS + j * ROWS_PER_PASS;
    const float4 x = ld4(src + (b * SUB + r) * HEAD_DIM + col);
    const float4 e = scale4(sign, sub4(select_gr(gr, b, j), r4));
    store_half4(dst + r * LD_KH + col, mul4(x, exp4(e)));
  }
}

// Rows [b * SUB, (b + 1) * SUB) of chunk-local f16 src times exp(sign * (G[row] - ref)) into f32 [SUB][LD_KF].
__device__ __forceinline__ void decayed_rows_f(float *dst, const __half *src, const float4 (&gr)[TILE_F4], int b,
                                               const float *ref, float sign, int tid) {
  const int col = (tid % ROW_VECS) * F4;
  const float4 r4 = ld4(ref + col);
#pragma unroll
  for (int j = 0; j < SUB_F4; ++j) {
    const int r = tid / ROW_VECS + j * ROWS_PER_PASS;
    const float4 x = ld4(src + (b * SUB + r) * HEAD_DIM + col);
    const float4 e = scale4(sign, sub4(select_gr(gr, b, j), r4));
    st4(dst + r * LD_KF + col, mul4(x, exp4(e)));
  }
}

// (a . b, q . b) over one head row.
__device__ __forceinline__ float2 dual_dot(const float *a, const float *q, const float *b) {
  float av = 0.0f;
  float qv = 0.0f;
#pragma unroll 4
  for (int col = 0; col < HEAD_DIM; col += F4) {
    const float4 b4 = ld4(b + col);
    av += dot4(ld4(a + col), b4);
    qv += dot4(ld4(q + col), b4);
  }
  return make_float2(av, qv);
}

// Strict-lower A / P blocks use separator G[bj * SUB + SUB - 1] so every f16 WMMA exponent is <= 0; diagonal blocks stay f32.
__global__ void __launch_bounds__(CK_THREADS, 2) kda_chunk_prepare_kernel(const KdaArgs a) {
  extern __shared__ __align__(32) unsigned char work[];
  float *s_part = reinterpret_cast<float *>(work);
  float *s_mul = s_part + CK_WARPS * WARP;
  float *gs = reinterpret_cast<float *>(work);
  float *s_ref = reinterpret_cast<float *>(work + PREPARE_TRI_BYTES - SEP_REF_BYTES);
  float *as = reinterpret_cast<float *>(work);
  __half *lh = reinterpret_cast<__half *>(work + A_BYTES);
  __half *qlh = lh + SUB * LD_KH;
  __half *rh = qlh + SUB * LD_KH;
  float *ap_stage = reinterpret_cast<float *>(rh + SUB * LD_KH);
  float *lf = reinterpret_cast<float *>(work + A_BYTES);
  float *qlf = lf + SUB * LD_KF;
  float *rf = qlf + SUB * LD_KF;
  float *diag_ref = reinterpret_cast<float *>(work + A_BYTES + DIAG_OPERAND_BYTES);
  float *xs_smem = reinterpret_cast<float *>(work + A_BYTES);
  __half *xy = reinterpret_cast<__half *>(work);
  __half *ts = reinterpret_cast<__half *>(work + TILE_H_BYTES);
  __shared__ float bs[CHUNK];

  const int c = blockIdx.x;
  const int bh = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int heads = a.heads;
  const int seqlen = a.seqlen;
  const int b = bh / heads;
  const int h = bh % heads;
  const ProjLayout pl = proj_layout(heads);
  const ChunkScratch s = chunk_scratch(a);
  const int t0 = c * CHUNK;
  const size_t row0 = (size_t)b * seqlen;
  const __half *proj_rows = a.proj + row0 * a.proj_ld;
  const size_t ch = (size_t)bh * s.chunks + c;
  const size_t prow = ch * CHUNK;
  const int col = (tid % ROW_VECS) * F4;
  // Stage Q/K in dead scratch slots (s.d until state_kernel, s.w until tri_product) to fit 2 CTAs/SM in L2.
  __half *q_sm = s.d + prow * HEAD_DIM;
  __half *k_sm = s.w + prow * HEAD_DIM;

  // Fused short conv + SiLU + L2 norm for Q and K directly into SMEM.
  {
    const int half_id = tid / HEAD_DIM;
    const int d = tid % HEAD_DIM;
    const int c_chan = h * HEAD_DIM + d;
    const int t_half = t0 + half_id * (CHUNK / PREP_HALVES);
    const float *cwq = conv_weight(a, 0) + (size_t)c_chan * CONV_TAPS;
    const float *cwk = conv_weight(a, 1) + (size_t)c_chan * CONV_TAPS;
    const float wq0 = cwq[0];
    const float wq1 = cwq[1];
    const float wq2 = cwq[2];
    const float wq3 = cwq[3];
    const float wk0 = cwk[0];
    const float wk1 = cwk[1];
    const float wk2 = cwk[2];
    const float wk3 = cwk[3];
    const float *csq = conv_state(a, 0) + ((size_t)b * pl.lc + c_chan) * CONV_HIST;
    const float *csk = conv_state(a, 1) + ((size_t)b * pl.lc + c_chan) * CONV_HIST;
    float pq[CONV_HIST];
    float pk[CONV_HIST];
#pragma unroll
    for (int i = 0; i < CONV_HIST; ++i) {
      const int t = t_half - CONV_HIST + i;
      pq[i] = (t >= 0 && t < seqlen) ? __half2float(proj_rows[(size_t)t * a.proj_ld + c_chan])
                                     : (t < 0 ? csq[t + CONV_HIST] : 0.0f);
      pk[i] = (t >= 0 && t < seqlen) ? __half2float(proj_rows[(size_t)t * a.proj_ld + pl.lc + c_chan])
                                     : (t < 0 ? csk[t + CONV_HIST] : 0.0f);
    }
    constexpr int HALF_BATCHES = (CHUNK / PREP_HALVES) / PREP_TOK;
    for (int b16 = 0; b16 < HALF_BATCHES; ++b16) {
      const int r_base = half_id * (CHUNK / PREP_HALVES) + b16 * PREP_TOK;
      float yq[PREP_TOK];
      float yk[PREP_TOK];
      float sq[WARP];
#pragma unroll
      for (int tt = 0; tt < PREP_TOK; ++tt) {
        const int t = t0 + r_base + tt;
        const float xq = t < seqlen ? __half2float(proj_rows[(size_t)t * a.proj_ld + c_chan]) : 0.0f;
        const float xk = t < seqlen ? __half2float(proj_rows[(size_t)t * a.proj_ld + pl.lc + c_chan]) : 0.0f;
        yq[tt] = t < seqlen ? silu_f(wq0 * pq[0] + wq1 * pq[1] + wq2 * pq[2] + wq3 * xq) : 0.0f;
        yk[tt] = t < seqlen ? silu_f(wk0 * pk[0] + wk1 * pk[1] + wk2 * pk[2] + wk3 * xk) : 0.0f;
        pq[0] = pq[1];
        pq[1] = pq[2];
        pq[2] = xq;
        pk[0] = pk[1];
        pk[1] = pk[2];
        pk[2] = xk;
        sq[tt] = yq[tt] * yq[tt];
        sq[PREP_TOK + tt] = yk[tt] * yk[tt];
      }
      fold_sums<WARP>(sq, lane);
      s_part[warp * WARP + lane] = sq[0];
      __syncthreads();
      if (d < WARP) {
        float total = 0.0f;
        const int w0 = half_id * PREP_HALF_WARPS;
#pragma unroll
        for (int w = 0; w < PREP_HALF_WARPS; ++w) {
          total += s_part[(w0 + w) * WARP + d];
        }
        s_mul[half_id * WARP + d] = rsqrtf(total + L2_EPS) * (d < PREP_TOK ? rsqrtf((float)HEAD_DIM) : 1.0f);
      }
      __syncthreads();
#pragma unroll
      for (int tt = 0; tt < PREP_TOK; ++tt) {
        const int r = r_base + tt;
        const bool live = t0 + r < seqlen;
        q_sm[r * HEAD_DIM + d] =
            live ? __float2half_rn(saturate_f16(yq[tt] * s_mul[half_id * WARP + tt])) : __float2half_rn(0.0f);
        k_sm[r * HEAD_DIM + d] = live
                                     ? __float2half_rn(saturate_f16(yk[tt] * s_mul[half_id * WARP + PREP_TOK + tt]))
                                     : __float2half_rn(0.0f);
      }
      __syncthreads();
    }
  }

  float4 gr[TILE_F4];
  {
    const float4 bias4 = ld4(a.dt_bias + h * HEAD_DIM + col);
    const float exp_a = a.exp_a[h];
    const __half *fb_base = a.f_b_out + row0 * pl.lc + h * HEAD_DIM + col;
#pragma unroll
    for (int n = 0; n < TILE_F4; ++n) {
      const int r = tid / ROW_VECS + n * ROWS_PER_PASS;
      const int t = t0 + r;
      if (t < seqlen) {
        const float4 fb4 = ld4(fb_base + (size_t)t * pl.lc);
        gr[n] = make_float4(kda_log_decay(fb4.x, bias4.x, exp_a, a.lower_bound),
                            kda_log_decay(fb4.y, bias4.y, exp_a, a.lower_bound),
                            kda_log_decay(fb4.z, bias4.z, exp_a, a.lower_bound),
                            kda_log_decay(fb4.w, bias4.w, exp_a, a.lower_bound));
      } else {
        gr[n] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
      st4(gs + r * LD_KF + col, gr[n]);
    }
  }
  if (tid < CHUNK) {
    const int t = t0 + tid;
    bs[tid] = t < seqlen ? sigmoid_f(__half2float(proj_rows[(size_t)t * a.proj_ld + pl.beta + h])) : 0.0f;
  }
  __syncthreads();
  {
    const int gcol = tid % HEAD_DIM;
    const int r0 = (tid / HEAD_DIM) * (CHUNK / 2);
    float run = 0.0f;
#pragma unroll 8
    for (int r = 0; r < CHUNK / 2; ++r) {
      run += gs[(r0 + r) * LD_KF + gcol];
      gs[(r0 + r) * LD_KF + gcol] = run;
    }
    __syncthreads();
    if (r0 > 0) {
      const float before = gs[(r0 - 1) * LD_KF + gcol];
#pragma unroll 8
      for (int r = 0; r < CHUNK / 2; ++r) {
        gs[(r0 + r) * LD_KF + gcol] += before;
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int n = 0; n < TILE_F4; ++n) {
    gr[n] = ld4(gs + (tid / ROW_VECS + n * ROWS_PER_PASS) * LD_KF + col);
  }
  if (tid < HEAD_DIM) {
#pragma unroll
    for (int sb = 0; sb < (int)SEP_REF_ROWS; ++sb) {
      s_ref[sb * HEAD_DIM + tid] = gs[((sb + 1) * SUB - 1) * LD_KF + tid];
    }
    s.gl[ch * HEAD_DIM + tid] = __expf(gs[(CHUNK - 1) * LD_KF + tid]);
  }
  {
    const float4 gl4 = ld4(gs + (CHUNK - 1) * LD_KF + col);
#pragma unroll
    for (int n = 0; n < TILE_F4; ++n) {
      const int r = tid / ROW_VECS + n * ROWS_PER_PASS;
      const float4 qv = ld4(q_sm + r * HEAD_DIM + col);
      const float4 kv = ld4(k_sm + r * HEAD_DIM + col);
      const float4 eg = exp4(gr[n]);
      store_half4(s.qg + (prow + r) * HEAD_DIM + col, mul4(qv, eg));
      store_half4(s.kd + (prow + r) * HEAD_DIM + col, mul4(kv, exp4(sub4(gl4, gr[n]))));
      // Stage beta * k * exp(G) in s.u (unused until after s.w) so gr[TILE_F4] dies before solve_unit_lower.
      store_half4(s.u + (prow + r) * HEAD_DIM + col, scale4(bs[r], mul4(kv, eg)));
    }
  }
  __syncthreads();

  __half *p_out = s.p + ch * CHUNK * CHUNK;
  const int pt = tid / SUB;
  const int pj = tid % SUB;
#pragma unroll
  for (int bi = 0; bi < SUB_BLOCKS; ++bi) {
    const int row = bi * SUB + pt;
#pragma unroll
    for (int bj = bi + 1; bj < SUB_BLOCKS; ++bj) {
      const int pcol = bj * SUB + pj;
      as[row * LD_CF + pcol] = 0.0f;
      p_out[row * CHUNK + pcol] = __float2half_rn(0.0f);
    }
  }

  constexpr int AP_KSPLITS = CK_WARPS / 2;
  constexpr int AP_K_PER_SPLIT = HEAD_DIM / AP_KSPLITS;
  const int ap_mat = warp / AP_KSPLITS;
  const int ap_ks = warp % AP_KSPLITS;
#pragma unroll 1
  for (int bj = 0; bj < SUB_BLOCKS - 1; ++bj) {
    const float *ref = s_ref + bj * HEAD_DIM;
    decayed_rows_h(rh, k_sm, gr, bj, ref, -1.0f, tid);
    __syncthreads();
#pragma unroll 1
    for (int bi = bj + 1; bi < SUB_BLOCKS; ++bi) {
      decayed_rows_h(lh, k_sm, gr, bi, ref, 1.0f, tid);
      decayed_rows_h(qlh, q_sm, gr, bi, ref, 1.0f, tid);
      __syncthreads();
      const __half *lhs = ap_mat == 0 ? lh : qlh;
      FragC acc;
      fill_fragment(acc, 0.0f);
#pragma unroll
      for (int kk = ap_ks * AP_K_PER_SPLIT; kk < (ap_ks + 1) * AP_K_PER_SPLIT; kk += WMMA_DIM) {
        FragA fa;
        FragBT fb;
        load_matrix_sync(fa, lhs + kk, LD_KH);
        load_matrix_sync(fb, rh + kk, LD_KH);
        mma_sync(acc, fa, fb, acc);
      }
      store_matrix_sync(ap_stage + warp * (WMMA_DIM * WMMA_DIM), acc, WMMA_DIM, mem_row_major);
      __syncthreads();
      const float a_val = ap_stage[0 * 256 + tid] + ap_stage[1 * 256 + tid] + ap_stage[2 * 256 + tid] +
                          ap_stage[3 * 256 + tid];
      const float p_val = ap_stage[4 * 256 + tid] + ap_stage[5 * 256 + tid] + ap_stage[6 * 256 + tid] +
                          ap_stage[7 * 256 + tid];
      const int row = bi * SUB + pt;
      const int pcol = bj * SUB + pj;
      as[row * LD_CF + pcol] = bs[row] * a_val;
      p_out[row * CHUNK + pcol] = __float2half_rn(saturate_f16(p_val));
      __syncthreads();
    }
  }

#pragma unroll 1
  for (int b_sub = 0; b_sub < SUB_BLOCKS; ++b_sub) {
    if (tid < ROW_VECS) {
      st4(diag_ref + col, select_gr(gr, b_sub, 0));
    }
    __syncthreads();
    decayed_rows_f(lf, k_sm, gr, b_sub, diag_ref, 1.0f, tid);
    decayed_rows_f(qlf, q_sm, gr, b_sub, diag_ref, 1.0f, tid);
    decayed_rows_f(rf, k_sm, gr, b_sub, diag_ref, -1.0f, tid);
    __syncthreads();
    const int row = b_sub * SUB + pt;
    const int pcol = b_sub * SUB + pj;
    const float2 d = pj <= pt ? dual_dot(lf + pt * LD_KF, qlf + pt * LD_KF, rf + pj * LD_KF)
                              : make_float2(0.0f, 0.0f);
    as[row * LD_CF + pcol] = pcol < row ? bs[row] * d.x : 0.0f;
    p_out[row * CHUNK + pcol] = __float2half_rn(saturate_f16(d.y));
    __syncthreads();
  }

  solve_unit_lower(as, xs_smem, tid);
#pragma unroll 4
  for (int n = 0; n < CHUNK * CHUNK / CK_THREADS; ++n) {
    const int i = tid + n * CK_THREADS;
    const int r = i / CHUNK;
    const int cc = i % CHUNK;
    ts[r * LD_CH + cc] = __float2half_rn(saturate_f16(cc <= r ? as[r * LD_CF + cc] : 0.0f));
  }
  __syncthreads();
  {
#pragma unroll
    for (int n = 0; n < TILE_F4; ++n) {
      const int r = tid / ROW_VECS + n * ROWS_PER_PASS;
      *reinterpret_cast<uint2 *>(xy + r * LD_KH + col) =
          *reinterpret_cast<const uint2 *>(s.u + (prow + r) * HEAD_DIM + col);
    }
  }
  __syncthreads();
  tri_product(s.w + prow * HEAD_DIM, ts, xy, warp, lane);
  __syncthreads();
  // Fused V short conv + SiLU + beta scaling directly into xy SMEM (zero HBM scratch for v).
  {
    const int half_id = tid / HEAD_DIM;
    const int d = tid % HEAD_DIM;
    const int c_chan = h * HEAD_DIM + d;
    const int t_half = t0 + half_id * (CHUNK / PREP_HALVES);
    const float *cwv = conv_weight(a, 2) + (size_t)c_chan * CONV_TAPS;
    const float wv0 = cwv[0];
    const float wv1 = cwv[1];
    const float wv2 = cwv[2];
    const float wv3 = cwv[3];
    const float *csv = conv_state(a, 2) + ((size_t)b * pl.lc + c_chan) * CONV_HIST;
    float pv[CONV_HIST];
#pragma unroll
    for (int i = 0; i < CONV_HIST; ++i) {
      const int t = t_half - CONV_HIST + i;
      pv[i] = (t >= 0 && t < seqlen) ? __half2float(proj_rows[(size_t)t * a.proj_ld + 2 * pl.lc + c_chan])
                                     : (t < 0 ? csv[t + CONV_HIST] : 0.0f);
    }
#pragma unroll 4
    for (int tt = 0; tt < CHUNK / PREP_HALVES; ++tt) {
      const int r = half_id * (CHUNK / PREP_HALVES) + tt;
      const int t = t_half + tt;
      const float xv = t < seqlen ? __half2float(proj_rows[(size_t)t * a.proj_ld + 2 * pl.lc + c_chan]) : 0.0f;
      const float yv = t < seqlen ? silu_f(wv0 * pv[0] + wv1 * pv[1] + wv2 * pv[2] + wv3 * xv) : 0.0f;
      pv[0] = pv[1];
      pv[1] = pv[2];
      pv[2] = xv;
      xy[r * LD_KH + d] = __float2half_rn(saturate_f16(bs[r] * yv));
    }
  }
  __syncthreads();
  tri_product(s.u + prow * HEAD_DIM, ts, xy, warp, lane);
}

template <int N, int ARR>
__device__ __forceinline__ void fold_sums_n(float (&v)[ARR], int lane) {
  constexpr int HALF = N / 2;
  const bool upper = (lane & HALF) != 0;
#pragma unroll
  for (int i = 0; i < HALF; ++i) {
    const float send = upper ? v[i] : v[i + HALF];
    const float keep = upper ? v[i + HALF] : v[i];
    v[i] = keep + __shfl_xor_sync(FULL_MASK, send, HALF);
  }
  if constexpr (HALF > 1) {
    fold_sums_n<HALF, ARR>(v, lane);
  }
}

__device__ __forceinline__ float fold_sums_16(float (&v)[FOLD16], int lane) {
  fold_sums_n<FOLD16, FOLD16>(v, lane);
  return v[0] + __shfl_xor_sync(FULL_MASK, v[0], FOLD16);
}

__device__ __forceinline__ constexpr int tri_idx(int bi, int bj) { return bi * (bi + 1) / 2 + bj; }

__device__ __forceinline__ constexpr int off_idx(int bi, int bj) { return bi * (bi - 1) / 2 + bj; }

__device__ __forceinline__ void conv_norm_single_to_smem(
    const KdaArgs &a,
    const __half *proj_rows,
    const ProjLayout &pl,
    int sec,
    float norm_scale,
    int b,
    int h,
    int t0,
    int seqlen,
    __half *dst_sm,
    float *red_buf,
    int tid,
    int warp,
    int lane
) {
  float *s_part = red_buf;
  float *s_mul = s_part + PTX_PREP_BATCHES * CK_WARPS * PTX_PREP_BATCH;
  const int half_id = tid / HEAD_DIM;
  const int d = tid % HEAD_DIM;
  const int c_chan = h * HEAD_DIM + d;
  const int t_half = t0 + half_id * (CHUNK / PREP_HALVES);
  const float *cw = conv_weight(a, sec) + (size_t)c_chan * CONV_TAPS;
  const float w0 = cw[0];
  const float w1 = cw[1];
  const float w2 = cw[2];
  const float w3 = cw[3];
  const float *cs = conv_state(a, sec) + ((size_t)b * pl.lc + c_chan) * CONV_HIST;
  const size_t sec_off = (size_t)sec * pl.lc + c_chan;
  float p[CONV_HIST];
#pragma unroll
  for (int i = 0; i < CONV_HIST; ++i) {
    const int t = t_half - CONV_HIST + i;
    p[i] = (t >= 0 && t < seqlen) ? __half2float(proj_rows[(size_t)t * a.proj_ld + sec_off])
                                  : (t < 0 ? cs[t + CONV_HIST] : 0.0f);
  }
#pragma unroll
  for (int b16 = 0; b16 < PTX_PREP_BATCHES; ++b16) {
    const int r_base = half_id * (CHUNK / PREP_HALVES) + b16 * PTX_PREP_BATCH;
    float y[PTX_PREP_BATCH];
    float sq[PTX_PREP_BATCH];
#pragma unroll
    for (int tt = 0; tt < PTX_PREP_BATCH; ++tt) {
      const int t = t0 + r_base + tt;
      const float x = t < seqlen ? __half2float(proj_rows[(size_t)t * a.proj_ld + sec_off]) : 0.0f;
      y[tt] = t < seqlen ? silu_f(w0 * p[0] + w1 * p[1] + w2 * p[2] + w3 * x) : 0.0f;
      p[0] = p[1];
      p[1] = p[2];
      p[2] = x;
      sq[tt] = y[tt] * y[tt];
    }
    const float wsum = fold_sums_16(sq, lane);
    if (lane < PTX_PREP_BATCH) {
      s_part[(b16 * CK_WARPS + warp) * PTX_PREP_BATCH + lane] = wsum;
    }
    __syncthreads();
    if (d < PTX_PREP_BATCH) {
      float total = 0.0f;
      const int w0_idx = half_id * PREP_HALF_WARPS;
#pragma unroll
      for (int w = 0; w < PREP_HALF_WARPS; ++w) {
        total += s_part[(b16 * CK_WARPS + w0_idx + w) * PTX_PREP_BATCH + d];
      }
      s_mul[(b16 * PREP_HALVES + half_id) * PTX_PREP_BATCH + d] = rsqrtf(total + L2_EPS) * norm_scale;
    }
    __syncthreads();
#pragma unroll
    for (int tt = 0; tt < PTX_PREP_BATCH; ++tt) {
      const int r = r_base + tt;
      const bool live = t0 + r < seqlen;
      const float mul = s_mul[(b16 * PREP_HALVES + half_id) * PTX_PREP_BATCH + tt];
      dst_sm[r * HEAD_DIM + d] = live ? __float2half_rn(saturate_f16(y[tt] * mul)) : __float2half_rn(0.0f);
    }
  }
}

// 2-way in-warp K-split for [8, 128] @ [16, 128]^T; quads 0,1 hold cols 0..7 and 8..15 after xor-8 reduce.
__device__ __forceinline__ void mma_8x16_rc_block(
    float (&acc)[8],
    const __half *lhs_8,
    const __half *rhs_16,
    int lane
) {
  const int quad = (lane >> 2) & 3;
  const int k_half = quad >> 1;
  const int n_half = quad & 1;
  const int mma_row = v100_sm70::mma884_a_row(lane);
  const __half *a_ptr = lhs_8 + mma_row * LD_KH + k_half * (HEAD_DIM / 2);
  const __half *b_ptr = rhs_16 + (n_half * BAND_ROWS + mma_row) * LD_KH + k_half * (HEAD_DIM / 2);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] = 0.0f;
  }
#pragma unroll
  for (int kk = 0; kk < HEAD_DIM / 2; kk += HALVES_PER_U4) {
    const uint4 av = *reinterpret_cast<const uint4 *>(a_ptr + kk);
    const uint4 bv = *reinterpret_cast<const uint4 *>(b_ptr + kk);
    v100_sm70::mma_m8n8k4_rc(acc, av.x, av.y, bv.x, bv.y);
    v100_sm70::mma_m8n8k4_rc(acc, av.z, av.w, bv.z, bv.w);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(FULL_MASK, acc[i], 8);
  }
}

// 4-way in-warp K-split for [8, 128] @ [8, 128]^T; quad 0 holds the full sum after xor-4 + xor-8 reduce.
__device__ __forceinline__ void mma_8x8_rc_block(
    float (&acc)[8],
    const __half *lhs_8,
    const __half *rhs_8,
    int lane
) {
  const int quad = (lane >> 2) & 3;
  const int mma_row = v100_sm70::mma884_a_row(lane);
  const __half *a_ptr = lhs_8 + mma_row * LD_KH + quad * (HEAD_DIM / 4);
  const __half *b_ptr = rhs_8 + mma_row * LD_KH + quad * (HEAD_DIM / 4);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] = 0.0f;
  }
#pragma unroll
  for (int kk = 0; kk < HEAD_DIM / 4; kk += HALVES_PER_U4) {
    const uint4 av = *reinterpret_cast<const uint4 *>(a_ptr + kk);
    const uint4 bv = *reinterpret_cast<const uint4 *>(b_ptr + kk);
    v100_sm70::mma_m8n8k4_rc(acc, av.x, av.y, bv.x, bv.y);
    v100_sm70::mma_m8n8k4_rc(acc, av.z, av.w, bv.z, bv.w);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(FULL_MASK, acc[i], 4);
    acc[i] += __shfl_xor_sync(FULL_MASK, acc[i], 8);
  }
}

__device__ __forceinline__ void store_a_8x16_to_tri(
    float *as_blk,
    const float *bs,
    int bi,
    int r_half,
    const float (&acc)[8],
    int lane
) {
  const int quad = (lane >> 2) & 3;
  if ((quad >> 1) != 0) {
    return;
  }
  const int n_half = quad & 1;
  const int r_off = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int lr0 = r_half * BAND_ROWS + r_off;
  const int lr2 = lr0 + 2;
  const int lc0 = n_half * BAND_ROWS + (((lane >> 1) & 1) << 1);
  const float b0 = bs[bi * SUB + lr0];
  const float b2 = bs[bi * SUB + lr2];
  as_blk[lr0 * AS_LD + lc0 + 0] = b0 * acc[0];
  as_blk[lr0 * AS_LD + lc0 + 1] = b0 * acc[1];
  as_blk[lr2 * AS_LD + lc0 + 0] = b2 * acc[2];
  as_blk[lr2 * AS_LD + lc0 + 1] = b2 * acc[3];
  as_blk[lr0 * AS_LD + lc0 + 4] = b0 * acc[4];
  as_blk[lr0 * AS_LD + lc0 + 5] = b0 * acc[5];
  as_blk[lr2 * AS_LD + lc0 + 4] = b2 * acc[6];
  as_blk[lr2 * AS_LD + lc0 + 5] = b2 * acc[7];
}

__device__ __forceinline__ void store_a_8x8_ll_to_tri(
    float *as_blk,
    const float *bs,
    int b_sub,
    const float (&acc)[8],
    int lane
) {
  if (((lane >> 2) & 3) != 0) {
    return;
  }
  const int r_off = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int lr0 = BAND_ROWS + r_off;
  const int lr2 = lr0 + 2;
  const int lc0 = ((lane >> 1) & 1) << 1;
  const float b0 = bs[b_sub * SUB + lr0];
  const float b2 = bs[b_sub * SUB + lr2];
  as_blk[lr0 * AS_LD + lc0 + 0] = b0 * acc[0];
  as_blk[lr0 * AS_LD + lc0 + 1] = b0 * acc[1];
  as_blk[lr2 * AS_LD + lc0 + 0] = b2 * acc[2];
  as_blk[lr2 * AS_LD + lc0 + 1] = b2 * acc[3];
  as_blk[lr0 * AS_LD + lc0 + 4] = b0 * acc[4];
  as_blk[lr0 * AS_LD + lc0 + 5] = b0 * acc[5];
  as_blk[lr2 * AS_LD + lc0 + 4] = b2 * acc[6];
  as_blk[lr2 * AS_LD + lc0 + 5] = b2 * acc[7];
}

__device__ __forceinline__ void store_p_8x16_half2(
    __half *p_out,
    int row_base,
    int col_base,
    const float (&acc)[8],
    int lane
) {
  const int quad = (lane >> 2) & 3;
  if ((quad >> 1) != 0) {
    return;
  }
  const int n_half = quad & 1;
  const int r_off = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int r0 = row_base + r_off;
  const int r2 = r0 + 2;
  const int c0 = col_base + n_half * BAND_ROWS + (((lane >> 1) & 1) << 1);
  *reinterpret_cast<__half2 *>(p_out + r0 * CHUNK + c0) = saturate_f16_pair(acc[0], acc[1]);
  *reinterpret_cast<__half2 *>(p_out + r2 * CHUNK + c0) = saturate_f16_pair(acc[2], acc[3]);
  *reinterpret_cast<__half2 *>(p_out + r0 * CHUNK + c0 + 4) = saturate_f16_pair(acc[4], acc[5]);
  *reinterpret_cast<__half2 *>(p_out + r2 * CHUNK + c0 + 4) = saturate_f16_pair(acc[6], acc[7]);
}

__device__ __forceinline__ void store_p_8x8_half2(
    __half *p_out,
    int row_base,
    int col_base,
    const float (&acc)[8],
    int lane
) {
  if (((lane >> 2) & 3) != 0) {
    return;
  }
  const int r_off = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int r0 = row_base + r_off;
  const int r2 = r0 + 2;
  const int c0 = col_base + (((lane >> 1) & 1) << 1);
  *reinterpret_cast<__half2 *>(p_out + r0 * CHUNK + c0) = saturate_f16_pair(acc[0], acc[1]);
  *reinterpret_cast<__half2 *>(p_out + r2 * CHUNK + c0) = saturate_f16_pair(acc[2], acc[3]);
  *reinterpret_cast<__half2 *>(p_out + r0 * CHUNK + c0 + 4) = saturate_f16_pair(acc[4], acc[5]);
  *reinterpret_cast<__half2 *>(p_out + r2 * CHUNK + c0 + 4) = saturate_f16_pair(acc[6], acc[7]);
}

__device__ __forceinline__ void diag_8x8_a_warp(
    float *as_tri,
    const __half *k_sm,
    const float4 (&gr)[BAND_ROWS],
    const float *bs,
    int warp,
    int lane,
    int col
) {
  const int b_sub = warp >> 1;
  const int r_half = warp & 1;
  const int band_r0 = warp * BAND_ROWS;
  float *blk = as_tri + tri_idx(b_sub, b_sub) * AS_BLK_FLOATS;

  if (r_half == 0) {
#pragma unroll
    for (int idx = lane; idx < BAND_ROWS * SOLVE; idx += WARP) {
      const int lr = idx / SOLVE;
      const int lc = idx % SOLVE;
      if (lc >= lr) {
        blk[lr * AS_LD + lc] = 0.0f;
      }
    }
  } else {
#pragma unroll
    for (int idx = lane; idx < BAND_ROWS * BAND_ROWS; idx += WARP) {
      const int lr = idx / BAND_ROWS;
      const int lc = idx % BAND_ROWS;
      if (lc >= lr) {
        blk[(BAND_ROWS + lr) * AS_LD + (BAND_ROWS + lc)] = 0.0f;
      }
    }
  }

  // Mid-band separator bounds |G - ref| <= 4*|lower_bound|, avoiding f32 overflow on exp(ref - G).
  const float4 ref4 = gr[DIAG_REF_ROW];
  float4 rf[BAND_ROWS - 1];
#pragma unroll
  for (int j = 0; j < BAND_ROWS - 1; ++j) {
    rf[j] = mul4(ld4(k_sm + (band_r0 + j) * HEAD_DIM + col), exp4(sub4(ref4, gr[j])));
  }

  {
    float v[FOLD16];
#pragma unroll
    for (int i = 1; i <= 5; ++i) {
      const float4 lfi = mul4(ld4(k_sm + (band_r0 + i) * HEAD_DIM + col), exp4(sub4(gr[i], ref4)));
#pragma unroll
      for (int j = 0; j < i; ++j) {
        v[((i * (i - 1)) >> 1) + j] = dot4(lfi, rf[j]);
      }
    }
    v[15] = 0.0f;
    const float val = fold_sums_16(v, lane);
    if (lane < 15) {
      const int i0 = (lane >= 1) + (lane >= 3) + (lane >= 6) + (lane >= 10);
      const int j0 = lane - ((i0 * (i0 + 1)) >> 1);
      const int i = i0 + 1;
      blk[(r_half * BAND_ROWS + i) * AS_LD + (r_half * BAND_ROWS + j0)] = bs[band_r0 + i] * val;
    }
  }

  {
    float v[FOLD16];
#pragma unroll
    for (int i = 6; i < BAND_ROWS; ++i) {
      const float4 lfi = mul4(ld4(k_sm + (band_r0 + i) * HEAD_DIM + col), exp4(sub4(gr[i], ref4)));
#pragma unroll
      for (int j = 0; j < i; ++j) {
        v[(i - 6) * 6 + j] = dot4(lfi, rf[j]);
      }
    }
    v[13] = 0.0f;
    v[14] = 0.0f;
    v[15] = 0.0f;
    const float val = fold_sums_16(v, lane);
    if (lane < 13) {
      const int hi = lane >= 6;
      const int i = 6 + hi;
      const int j = lane - hi * 6;
      blk[(r_half * BAND_ROWS + i) * AS_LD + (r_half * BAND_ROWS + j)] = bs[band_r0 + i] * val;
    }
  }
}

__device__ __forceinline__ void diag_8x8_p_warp(
    __half *p_out,
    const __half *q_sm,
    const __half *k_sm,
    const float4 (&gr)[BAND_ROWS],
    int warp,
    int lane,
    int col
) {
  const int band_r0 = warp * BAND_ROWS;
  const float4 ref4 = gr[DIAG_REF_ROW];
  float4 rf[BAND_ROWS - 1];
#pragma unroll
  for (int j = 0; j < BAND_ROWS - 1; ++j) {
    rf[j] = mul4(ld4(k_sm + (band_r0 + j) * HEAD_DIM + col), exp4(sub4(ref4, gr[j])));
  }

  {
    float v[FOLD16];
#pragma unroll
    for (int i = 0; i <= 4; ++i) {
      const float4 qi = ld4(q_sm + (band_r0 + i) * HEAD_DIM + col);
      const float4 ki = ld4(k_sm + (band_r0 + i) * HEAD_DIM + col);
      const float4 qlfi = mul4(qi, exp4(sub4(gr[i], ref4)));
#pragma unroll
      for (int j = 0; j < i; ++j) {
        v[((i * (i + 1)) >> 1) + j] = dot4(qlfi, rf[j]);
      }
      v[((i * (i + 1)) >> 1) + i] = dot4(qi, ki);
    }
    v[15] = 0.0f;
    const float val = fold_sums_16(v, lane);
    if (lane < 15) {
      const int i = (lane >= 1) + (lane >= 3) + (lane >= 6) + (lane >= 10);
      const int j = lane - ((i * (i + 1)) >> 1);
      p_out[(band_r0 + i) * CHUNK + (band_r0 + j)] = __float2half_rn(saturate_f16(val));
    }
  }

  {
    float v[FOLD16];
#pragma unroll
    for (int i = 5; i <= 6; ++i) {
      const float4 qi = ld4(q_sm + (band_r0 + i) * HEAD_DIM + col);
      const float4 ki = ld4(k_sm + (band_r0 + i) * HEAD_DIM + col);
      const float4 qlfi = mul4(qi, exp4(sub4(gr[i], ref4)));
#pragma unroll
      for (int j = 0; j < i; ++j) {
        v[(i - 5) * 6 + j] = dot4(qlfi, rf[j]);
      }
      v[(i - 5) * 6 + i] = dot4(qi, ki);
    }
    v[13] = 0.0f;
    v[14] = 0.0f;
    v[15] = 0.0f;
    const float val = fold_sums_16(v, lane);
    if (lane < 13) {
      const int hi = lane >= 6;
      const int i = 5 + hi;
      const int j = lane - hi * 6;
      p_out[(band_r0 + i) * CHUNK + (band_r0 + j)] = __float2half_rn(saturate_f16(val));
    }
  }

  {
    float v[FOLD16];
    const float4 q7 = ld4(q_sm + (band_r0 + 7) * HEAD_DIM + col);
    const float4 k7 = ld4(k_sm + (band_r0 + 7) * HEAD_DIM + col);
    const float4 qlf7 = mul4(q7, exp4(sub4(gr[7], ref4)));
#pragma unroll
    for (int j = 0; j < BAND_ROWS - 1; ++j) {
      v[j] = dot4(qlf7, rf[j]);
    }
    v[7] = dot4(q7, k7);
#pragma unroll
    for (int j = BAND_ROWS; j < FOLD16; ++j) {
      v[j] = 0.0f;
    }
    const float val = fold_sums_16(v, lane);
    if (lane < BAND_ROWS) {
      p_out[(band_r0 + 7) * CHUNK + (band_r0 + lane)] = __float2half_rn(saturate_f16(val));
    }
  }
}

// Parallel 8-warp (I + L)^-1 on compact lower-triangular 16x16 blocks, emitting f16 ts directly.
__device__ __forceinline__ void solve_unit_lower_ptx(
    float *as_tri,
    float *t_off,
    float *x_tmp,
    __half *ts,
    int tid,
    int warp,
    int lane
) {
  {
    const int b = warp >> 1;
    const int h8 = warp & 1;
    float *blk = as_tri + tri_idx(b, b) * AS_BLK_FLOATS + h8 * DIAG_BLOCK_SUB * AS_LD + h8 * DIAG_BLOCK_SUB;
    float t[DIAG_BLOCK_SUB];
    if (lane < DIAG_BLOCK_SUB) {
      const int j = lane;
#pragma unroll
      for (int i = 0; i < DIAG_BLOCK_SUB; ++i) {
        float acc = j < i ? blk[i * AS_LD + j] : 0.0f;
#pragma unroll
        for (int m = 0; m < DIAG_BLOCK_SUB; ++m) {
          if (m > j && m < i) {
            acc = fmaf(blk[i * AS_LD + m], t[m], acc);
          }
        }
        t[i] = j < i ? -acc : (j == i ? 1.0f : 0.0f);
      }
    }
    __syncwarp();
    if (lane < DIAG_BLOCK_SUB) {
#pragma unroll
      for (int i = 0; i < DIAG_BLOCK_SUB; ++i) {
        blk[i * AS_LD + lane] = t[i];
      }
    }
  }
  __syncthreads();

  {
    const int b = tid / (DIAG_BLOCK_SUB * DIAG_BLOCK_SUB);
    const int rem = tid % (DIAG_BLOCK_SUB * DIAG_BLOCK_SUB);
    const int r = rem / DIAG_BLOCK_SUB;
    const int c = rem % DIAG_BLOCK_SUB;
    float *blk = as_tri + tri_idx(b, b) * AS_BLK_FLOATS;
    const float *t00 = blk;
    float *l10 = blk + DIAG_BLOCK_SUB * AS_LD;
    const float *t11 = blk + DIAG_BLOCK_SUB * AS_LD + DIAG_BLOCK_SUB;
    float acc = 0.0f;
    for (int q = c; q < DIAG_BLOCK_SUB; ++q) {
      acc = fmaf(l10[r * AS_LD + q], t00[q * AS_LD + c], acc);
    }
    x_tmp[b * DIAG_BLOCK_SUB * DIAG_SUB_LD + r * DIAG_SUB_LD + c] = acc;
    __syncthreads();
    float y = 0.0f;
    for (int q = 0; q <= r; ++q) {
      y = fmaf(t11[r * AS_LD + q], x_tmp[b * DIAG_BLOCK_SUB * DIAG_SUB_LD + q * DIAG_SUB_LD + c], y);
    }
    l10[r * AS_LD + c] = -y;
  }
  __syncthreads();

  const int r = tid / SOLVE;
  const int c = tid % SOLVE;

  // Level 1: T[1,0], T[2,1], T[3,2] in parallel.
#pragma unroll
  for (int m = 0; m < 3; ++m) {
    const int bi = m + 1;
    const int bj = m;
    const float *l_blk = as_tri + tri_idx(bi, bj) * AS_BLK_FLOATS;
    const float *t_diag = as_tri + tri_idx(bj, bj) * AS_BLK_FLOATS;
    float acc = 0.0f;
    for (int q = c; q < SOLVE; ++q) {
      acc = fmaf(l_blk[r * AS_LD + q], t_diag[q * AS_LD + c], acc);
    }
    x_tmp[m * AS_BLK_FLOATS + r * AS_LD + c] = acc;
  }
  __syncthreads();
#pragma unroll
  for (int m = 0; m < 3; ++m) {
    const int bi = m + 1;
    const int bj = m;
    const float *t_diag = as_tri + tri_idx(bi, bi) * AS_BLK_FLOATS;
    const float *xm = x_tmp + m * AS_BLK_FLOATS;
    float y = 0.0f;
    for (int q = 0; q <= r; ++q) {
      y = fmaf(t_diag[r * AS_LD + q], xm[q * AS_LD + c], y);
    }
    t_off[off_idx(bi, bj) * AS_BLK_FLOATS + r * AS_LD + c] = -y;
  }
  __syncthreads();

  // Level 2: T[2,0], T[3,1] in parallel.
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const int bi = m + 2;
    const int bj = m;
    const float *l0 = as_tri + tri_idx(bi, bj) * AS_BLK_FLOATS;
    const float *t0 = as_tri + tri_idx(bj, bj) * AS_BLK_FLOATS;
    const float *l1 = as_tri + tri_idx(bi, bj + 1) * AS_BLK_FLOATS;
    const float *t1 = t_off + off_idx(bj + 1, bj) * AS_BLK_FLOATS;
    float acc = 0.0f;
    for (int q = c; q < SOLVE; ++q) {
      acc = fmaf(l0[r * AS_LD + q], t0[q * AS_LD + c], acc);
    }
#pragma unroll
    for (int q = 0; q < SOLVE; ++q) {
      acc = fmaf(l1[r * AS_LD + q], t1[q * AS_LD + c], acc);
    }
    x_tmp[m * AS_BLK_FLOATS + r * AS_LD + c] = acc;
  }
  __syncthreads();
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const int bi = m + 2;
    const int bj = m;
    const float *t_diag = as_tri + tri_idx(bi, bi) * AS_BLK_FLOATS;
    const float *xm = x_tmp + m * AS_BLK_FLOATS;
    float y = 0.0f;
    for (int q = 0; q <= r; ++q) {
      y = fmaf(t_diag[r * AS_LD + q], xm[q * AS_LD + c], y);
    }
    t_off[off_idx(bi, bj) * AS_BLK_FLOATS + r * AS_LD + c] = -y;
  }
  __syncthreads();

  // Level 3: T[3,0] directly into ts alongside all other lower-triangular blocks.
  {
    const float *l0 = as_tri + tri_idx(3, 0) * AS_BLK_FLOATS;
    const float *t0 = as_tri + tri_idx(0, 0) * AS_BLK_FLOATS;
    const float *l1 = as_tri + tri_idx(3, 1) * AS_BLK_FLOATS;
    const float *t1 = t_off + off_idx(1, 0) * AS_BLK_FLOATS;
    const float *l2 = as_tri + tri_idx(3, 2) * AS_BLK_FLOATS;
    const float *t2 = t_off + off_idx(2, 0) * AS_BLK_FLOATS;
    float acc = 0.0f;
    for (int q = c; q < SOLVE; ++q) {
      acc = fmaf(l0[r * AS_LD + q], t0[q * AS_LD + c], acc);
    }
#pragma unroll
    for (int q = 0; q < SOLVE; ++q) {
      acc = fmaf(l1[r * AS_LD + q], t1[q * AS_LD + c], acc);
      acc = fmaf(l2[r * AS_LD + q], t2[q * AS_LD + c], acc);
    }
    x_tmp[r * AS_LD + c] = acc;
  }
  __syncthreads();

  {
    const float *t33 = as_tri + tri_idx(3, 3) * AS_BLK_FLOATS;
    float y = 0.0f;
    for (int q = 0; q <= r; ++q) {
      y = fmaf(t33[r * AS_LD + q], x_tmp[q * AS_LD + c], y);
    }
    ts[(3 * SOLVE + r) * LD_CH + c] = __float2half_rn(saturate_f16(-y));
  }
#pragma unroll
  for (int bi = 0; bi < SOLVE_BLOCKS; ++bi) {
#pragma unroll
    for (int bj = 0; bj < SOLVE_BLOCKS; ++bj) {
      if (bi == 3 && bj == 0) {
        continue;
      }
      float val = 0.0f;
      if (bi == bj) {
        val = (c <= r) ? as_tri[tri_idx(bi, bi) * AS_BLK_FLOATS + r * AS_LD + c] : 0.0f;
      } else if (bi > bj) {
        val = t_off[off_idx(bi, bj) * AS_BLK_FLOATS + r * AS_LD + c];
      }
      ts[(bi * SOLVE + r) * LD_CH + bj * SOLVE + c] = __float2half_rn(saturate_f16(val));
    }
  }
}

// PTX mma.m8n8k4 prepare kernel: SMEM-resident k_sm/q_sm (zero HBM staging), register G cumsum, parallel solve.
__global__ void __launch_bounds__(CK_THREADS, 2) kda_chunk_prepare_ptx_kernel(const KdaArgs a) {
  extern __shared__ __align__(32) unsigned char smem_raw[];
  __half *k_sm = reinterpret_cast<__half *>(smem_raw);
  float *s_ref = reinterpret_cast<float *>(smem_raw + QK_ONE_BYTES);
  float *bs = s_ref + SEP_REF_ROWS * HEAD_DIM;
  unsigned char *work = smem_raw + PTX_WORK_OFFSET;

  const int c = blockIdx.x;
  const int bh = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int heads = a.heads;
  const int seqlen = a.seqlen;
  const int b = bh / heads;
  const int h = bh % heads;
  const ProjLayout pl = proj_layout(heads);
  const ChunkScratch s = chunk_scratch(a);
  const int t0 = c * CHUNK;
  const size_t row0 = (size_t)b * seqlen;
  const __half *proj_rows = a.proj + row0 * a.proj_ld;
  const size_t ch = (size_t)bh * s.chunks + c;
  const size_t prow = ch * CHUNK;
  const int col = lane * F4;

  // Phase 0: K short conv + SiLU + L2 norm directly into k_sm (0 HBM staging).
  conv_norm_single_to_smem(a, proj_rows, pl, 1, 1.0f, b, h, t0, seqlen, k_sm, reinterpret_cast<float *>(work), tid,
                           warp, lane);

  // Phase 1: Register-resident 8-row-per-warp G cumsum; g_blk is disjoint from Phase 0 norm scratch.
  float4 gr[BAND_ROWS];
  float *g_blk = reinterpret_cast<float *>(work + NORM_RED_BYTES);
  {
    const float4 bias4 = ld4(a.dt_bias + h * HEAD_DIM + col);
    const float exp_a = a.exp_a[h];
    const __half *fb_base = a.f_b_out + row0 * pl.lc + h * HEAD_DIM + col;
#pragma unroll
    for (int n = 0; n < BAND_ROWS; ++n) {
      const int r = warp * BAND_ROWS + n;
      const int t = t0 + r;
      if (t < seqlen) {
        const float4 fb4 = ld4(fb_base + (size_t)t * pl.lc);
        gr[n] = make_float4(kda_log_decay(fb4.x, bias4.x, exp_a, a.lower_bound),
                            kda_log_decay(fb4.y, bias4.y, exp_a, a.lower_bound),
                            kda_log_decay(fb4.z, bias4.z, exp_a, a.lower_bound),
                            kda_log_decay(fb4.w, bias4.w, exp_a, a.lower_bound));
      } else {
        gr[n] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
      if (n > 0) {
        gr[n].x += gr[n - 1].x;
        gr[n].y += gr[n - 1].y;
        gr[n].z += gr[n - 1].z;
        gr[n].w += gr[n - 1].w;
      }
    }
    st4(g_blk + warp * HEAD_DIM + col, gr[BAND_ROWS - 1]);
    if (tid < CHUNK) {
      const int t = t0 + tid;
      bs[tid] = t < seqlen ? sigmoid_f(__half2float(proj_rows[(size_t)t * a.proj_ld + pl.beta + h])) : 0.0f;
    }
    __syncthreads();

    float4 run = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 prefix = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int pw = 0; pw < CK_WARPS; ++pw) {
      if (pw == warp) {
        prefix = run;
      }
      const float4 blk = ld4(g_blk + pw * HEAD_DIM + col);
      run.x += blk.x;
      run.y += blk.y;
      run.z += blk.z;
      run.w += blk.w;
      if (warp == 0 && (pw == 1 || pw == 3 || pw == 5)) {
        st4(s_ref + (pw >> 1) * HEAD_DIM + col, run);
      }
    }
    if (warp == 0) {
      st4(s.gl + ch * HEAD_DIM + col, exp4(run));
    }
#pragma unroll
    for (int n = 0; n < BAND_ROWS; ++n) {
      gr[n].x += prefix.x;
      gr[n].y += prefix.y;
      gr[n].z += prefix.z;
      gr[n].w += prefix.w;
      const int r = warp * BAND_ROWS + n;
      const float4 kv = ld4(k_sm + r * HEAD_DIM + col);
      store_half4(s.kd + (prow + r) * HEAD_DIM + col, mul4(kv, exp4(sub4(run, gr[n]))));
    }
  }
  __syncthreads();

  // Phase 2: A matrix via PTX mma.m8n8k4.row.col (off-diag 16x16 + diag lower-left 8x8) and warp-shuffle diag 8x8.
  float *as_tri = reinterpret_cast<float *>(work);
  __half *dec_k = reinterpret_cast<__half *>(work + AS_TRI_BYTES);
  float *diag_sep_a = reinterpret_cast<float *>(work + AS_TRI_BYTES + TILE_H_BYTES);
#pragma unroll
  for (int bj = 0; bj < SUB_BLOCKS - 1; ++bj) {
    if (warp >= 2 * bj) {
      const float sign = (warp < 2 * (bj + 1)) ? -1.0f : 1.0f;
      const float4 ref4 = ld4(s_ref + bj * HEAD_DIM + col);
#pragma unroll
      for (int n = 0; n < BAND_ROWS; ++n) {
        const int r = warp * BAND_ROWS + n;
        const float4 kv = ld4(k_sm + r * HEAD_DIM + col);
        store_half4(dec_k + r * LD_KH + col, mul4(kv, exp4(scale4(sign, sub4(gr[n], ref4)))));
      }
    }
    if (bj == SUB_BLOCKS - 2 && (warp & 1) == 0) {
      st4(diag_sep_a + (warp >> 1) * HEAD_DIM + col, gr[BAND_ROWS - 1]);
    }
    __syncthreads();
    const int n_rb = (SUB_BLOCKS - 1 - bj) * 2;
    if (warp < n_rb) {
      const int rb = (bj + 1) * 2 + warp;
      const int bi = rb >> 1;
      const int r_half = rb & 1;
      float acc[8];
      mma_8x16_rc_block(acc, dec_k + rb * BAND_ROWS * LD_KH, dec_k + bj * SUB * LD_KH, lane);
      store_a_8x16_to_tri(as_tri + tri_idx(bi, bj) * AS_BLK_FLOATS, bs, bi, r_half, acc, lane);
    }
    __syncthreads();
  }

  {
    const int b_sub = warp >> 1;
    const float sign = (warp & 1) == 0 ? -1.0f : 1.0f;
    const float4 ref4 = ld4(diag_sep_a + b_sub * HEAD_DIM + col);
#pragma unroll
    for (int n = 0; n < BAND_ROWS; ++n) {
      const int r = warp * BAND_ROWS + n;
      const float4 kv = ld4(k_sm + r * HEAD_DIM + col);
      store_half4(dec_k + r * LD_KH + col, mul4(kv, exp4(scale4(sign, sub4(gr[n], ref4)))));
    }
  }
  __syncthreads();
  if (warp < SUB_BLOCKS) {
    float acc[8];
    mma_8x8_rc_block(acc, dec_k + (warp * SUB + BAND_ROWS) * LD_KH, dec_k + warp * SUB * LD_KH, lane);
    store_a_8x8_ll_to_tri(as_tri + tri_idx(warp, warp) * AS_BLK_FLOATS, bs, warp, acc, lane);
  }
  diag_8x8_a_warp(as_tri, k_sm, gr, bs, warp, lane, col);
  __syncthreads();

  // Phase 3: Parallel solve_unit_lower -> ts, then s.w directly from k_sm + gr (zero s.u round-trip) and V conv -> s.u.
  float *t_off = reinterpret_cast<float *>(work + AS_TRI_BYTES);
  float *x_tmp = reinterpret_cast<float *>(work + AS_TRI_BYTES + T_OFF_BYTES);
  __half *ts = reinterpret_cast<__half *>(work + AS_TRI_BYTES + T_OFF_BYTES + X_TMP_BYTES);
  solve_unit_lower_ptx(as_tri, t_off, x_tmp, ts, tid, warp, lane);
  __syncthreads();

  __half *xy = reinterpret_cast<__half *>(work);
#pragma unroll
  for (int n = 0; n < BAND_ROWS; ++n) {
    const int r = warp * BAND_ROWS + n;
    const float4 kv = ld4(k_sm + r * HEAD_DIM + col);
    store_half4(xy + r * LD_KH + col, scale4(bs[r], mul4(kv, exp4(gr[n]))));
  }
  __syncthreads();
  tri_product(s.w + prow * HEAD_DIM, ts, xy, warp, lane);
  __syncthreads();

  {
    const int half_id = tid / HEAD_DIM;
    const int d = tid % HEAD_DIM;
    const int c_chan = h * HEAD_DIM + d;
    const int t_half = t0 + half_id * (CHUNK / PREP_HALVES);
    const float *cwv = conv_weight(a, 2) + (size_t)c_chan * CONV_TAPS;
    const float wv0 = cwv[0];
    const float wv1 = cwv[1];
    const float wv2 = cwv[2];
    const float wv3 = cwv[3];
    const float *csv = conv_state(a, 2) + ((size_t)b * pl.lc + c_chan) * CONV_HIST;
    float pv[CONV_HIST];
#pragma unroll
    for (int i = 0; i < CONV_HIST; ++i) {
      const int t = t_half - CONV_HIST + i;
      pv[i] = (t >= 0 && t < seqlen) ? __half2float(proj_rows[(size_t)t * a.proj_ld + 2 * pl.lc + c_chan])
                                     : (t < 0 ? csv[t + CONV_HIST] : 0.0f);
    }
#pragma unroll 4
    for (int tt = 0; tt < CHUNK / PREP_HALVES; ++tt) {
      const int r = half_id * (CHUNK / PREP_HALVES) + tt;
      const int t = t_half + tt;
      const float xv = t < seqlen ? __half2float(proj_rows[(size_t)t * a.proj_ld + 2 * pl.lc + c_chan]) : 0.0f;
      const float yv = t < seqlen ? silu_f(wv0 * pv[0] + wv1 * pv[1] + wv2 * pv[2] + wv3 * xv) : 0.0f;
      pv[0] = pv[1];
      pv[1] = pv[2];
      pv[2] = xv;
      xy[r * LD_KH + d] = __float2half_rn(saturate_f16(bs[r] * yv));
    }
  }
  __syncthreads();
  tri_product(s.u + prow * HEAD_DIM, ts, xy, warp, lane);
  __syncthreads();

  // Phase 4: Q conv + norm into q_sm (reusing work), write s.qg, and compute P via PTX mma.m8n8k4 + diag 8x8.
  __half *q_sm = reinterpret_cast<__half *>(work);
  float *q_red = reinterpret_cast<float *>(work + QK_ONE_BYTES);
  conv_norm_single_to_smem(a, proj_rows, pl, 0, rsqrtf((float)HEAD_DIM), b, h, t0, seqlen, q_sm, q_red, tid, warp,
                           lane);
  __syncthreads();

#pragma unroll
  for (int n = 0; n < BAND_ROWS; ++n) {
    const int r = warp * BAND_ROWS + n;
    const float4 qv = ld4(q_sm + r * HEAD_DIM + col);
    store_half4(s.qg + (prow + r) * HEAD_DIM + col, mul4(qv, exp4(gr[n])));
  }
  __half *p_out = s.p + ch * CHUNK * CHUNK;
#pragma unroll
  for (int i = tid; i < CHUNK * CHUNK; i += CK_THREADS) {
    const int pr = i / CHUNK;
    const int pc = i % CHUNK;
    if (pc > pr) {
      p_out[pr * CHUNK + pc] = __float2half_rn(0.0f);
    }
  }

  __half *dec_r = reinterpret_cast<__half *>(work + QK_ONE_BYTES);
  __half *dec_q = dec_r + SUB * LD_KH;
  float *diag_sep_p = reinterpret_cast<float *>(work + PTX_WORK_BYTES - DIAG_SEP_BYTES);

  // bj = 0, bi = 1, 2
  {
    const float4 ref4 = ld4(s_ref + 0 * HEAD_DIM + col);
    if (warp < 2) {
#pragma unroll
      for (int n = 0; n < BAND_ROWS; ++n) {
        const int r = warp * BAND_ROWS + n;
        const float4 kv = ld4(k_sm + r * HEAD_DIM + col);
        store_half4(dec_r + r * LD_KH + col, mul4(kv, exp4(scale4(-1.0f, sub4(gr[n], ref4)))));
      }
    } else if (warp < 6) {
#pragma unroll
      for (int n = 0; n < BAND_ROWS; ++n) {
        const int r = warp * BAND_ROWS + n;
        const float4 qv = ld4(q_sm + r * HEAD_DIM + col);
        store_half4(dec_q + ((warp - 2) * BAND_ROWS + n) * LD_KH + col, mul4(qv, exp4(sub4(gr[n], ref4))));
      }
    }
    __syncthreads();
    if (warp < 4) {
      float acc[8];
      mma_8x16_rc_block(acc, dec_q + warp * BAND_ROWS * LD_KH, dec_r, lane);
      store_p_8x16_half2(p_out, (2 + warp) * BAND_ROWS, 0, acc, lane);
    }
    __syncthreads();

    // bj = 0, bi = 3 (dec_r still holds decayed k_sm[0..15])
    if (warp >= 6) {
#pragma unroll
      for (int n = 0; n < BAND_ROWS; ++n) {
        const int r = warp * BAND_ROWS + n;
        const float4 qv = ld4(q_sm + r * HEAD_DIM + col);
        store_half4(dec_q + ((warp - 6) * BAND_ROWS + n) * LD_KH + col, mul4(qv, exp4(sub4(gr[n], ref4))));
      }
    }
    __syncthreads();
    if (warp < 2) {
      float acc[8];
      mma_8x16_rc_block(acc, dec_q + warp * BAND_ROWS * LD_KH, dec_r, lane);
      store_p_8x16_half2(p_out, (6 + warp) * BAND_ROWS, 0, acc, lane);
    }
    __syncthreads();
  }

  // bj = 1, bi = 2, 3
  {
    const float4 ref4 = ld4(s_ref + 1 * HEAD_DIM + col);
    if (warp >= 2 && warp < 4) {
#pragma unroll
      for (int n = 0; n < BAND_ROWS; ++n) {
        const int r = warp * BAND_ROWS + n;
        const float4 kv = ld4(k_sm + r * HEAD_DIM + col);
        store_half4(dec_r + ((warp - 2) * BAND_ROWS + n) * LD_KH + col,
                    mul4(kv, exp4(scale4(-1.0f, sub4(gr[n], ref4)))));
      }
    } else if (warp >= 4) {
#pragma unroll
      for (int n = 0; n < BAND_ROWS; ++n) {
        const int r = warp * BAND_ROWS + n;
        const float4 qv = ld4(q_sm + r * HEAD_DIM + col);
        store_half4(dec_q + ((warp - 4) * BAND_ROWS + n) * LD_KH + col, mul4(qv, exp4(sub4(gr[n], ref4))));
      }
    }
    __syncthreads();
    if (warp < 4) {
      float acc[8];
      mma_8x16_rc_block(acc, dec_q + warp * BAND_ROWS * LD_KH, dec_r, lane);
      store_p_8x16_half2(p_out, (4 + warp) * BAND_ROWS, SUB, acc, lane);
    }
    __syncthreads();
  }

  // bj = 2, bi = 3 (only 16 rows of dec_q used, leaving diag_sep_p disjoint at the top of work)
  {
    const float4 ref4 = ld4(s_ref + 2 * HEAD_DIM + col);
    if (warp >= 4 && warp < 6) {
#pragma unroll
      for (int n = 0; n < BAND_ROWS; ++n) {
        const int r = warp * BAND_ROWS + n;
        const float4 kv = ld4(k_sm + r * HEAD_DIM + col);
        store_half4(dec_r + ((warp - 4) * BAND_ROWS + n) * LD_KH + col,
                    mul4(kv, exp4(scale4(-1.0f, sub4(gr[n], ref4)))));
      }
    } else if (warp >= 6) {
#pragma unroll
      for (int n = 0; n < BAND_ROWS; ++n) {
        const int r = warp * BAND_ROWS + n;
        const float4 qv = ld4(q_sm + r * HEAD_DIM + col);
        store_half4(dec_q + ((warp - 6) * BAND_ROWS + n) * LD_KH + col, mul4(qv, exp4(sub4(gr[n], ref4))));
      }
    }
    if ((warp & 1) == 0) {
      st4(diag_sep_p + (warp >> 1) * HEAD_DIM + col, gr[BAND_ROWS - 1]);
    }
    __syncthreads();
    if (warp < 2) {
      float acc[8];
      mma_8x16_rc_block(acc, dec_q + warp * BAND_ROWS * LD_KH, dec_r, lane);
      store_p_8x16_half2(p_out, (6 + warp) * BAND_ROWS, 2 * SUB, acc, lane);
    }
    __syncthreads();
  }

  // Lower-left 8x8 blocks of the 4 diagonal 16x16 blocks of P in two pairs (0,1) and (2,3).
#pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    const int w_base = pair * 4;
    if (warp >= w_base && warp < w_base + 4) {
      const int local_sub = (warp - w_base) >> 1;
      const int b_sub = pair * 2 + local_sub;
      const float4 ref4 = ld4(diag_sep_p + b_sub * HEAD_DIM + col);
      if ((warp & 1) == 0) {
#pragma unroll
        for (int n = 0; n < BAND_ROWS; ++n) {
          const int r = warp * BAND_ROWS + n;
          const float4 kv = ld4(k_sm + r * HEAD_DIM + col);
          store_half4(dec_r + (local_sub * BAND_ROWS + n) * LD_KH + col,
                      mul4(kv, exp4(scale4(-1.0f, sub4(gr[n], ref4)))));
        }
      } else {
#pragma unroll
        for (int n = 0; n < BAND_ROWS; ++n) {
          const int r = warp * BAND_ROWS + n;
          const float4 qv = ld4(q_sm + r * HEAD_DIM + col);
          store_half4(dec_q + (local_sub * BAND_ROWS + n) * LD_KH + col, mul4(qv, exp4(sub4(gr[n], ref4))));
        }
      }
    }
    __syncthreads();
    if (warp < 2) {
      const int b_sub = pair * 2 + warp;
      float acc[8];
      mma_8x8_rc_block(acc, dec_q + warp * BAND_ROWS * LD_KH, dec_r + warp * BAND_ROWS * LD_KH, lane);
      store_p_8x8_half2(p_out, b_sub * SUB + BAND_ROWS, b_sub * SUB, acc, lane);
    }
    if (pair == 0) {
      __syncthreads();
    }
  }

  diag_8x8_p_warp(p_out, q_sm, k_sm, gr, warp, lane, col);
}

// MODE 0: bh==8 -> 80 CTAs (10/head: 6*16 + 4*8); MODE 1: bh==16/32 -> 80/160 CTAs (5/head: 1*32 + 4*24); MODE 2: generic.
template <int MODE>
__global__ void __launch_bounds__(CK_THREADS, STATE_MIN_BLOCKS)
    kda_chunk_state_kernel(const KdaArgs a, int v_tile) {
  extern __shared__ __align__(32) unsigned char smem_raw[];
  KdaStateSmem &sm = *reinterpret_cast<KdaStateSmem *>(smem_raw);

  int bh = 0;
  int v0 = 0;
  int bv = STATE_V_MAX;
  if constexpr (MODE == 0) {
    const int cta = static_cast<int>(blockIdx.x);
    bh = cta / STATE_BH8_CTAS;
    const int sl = cta % STATE_BH8_CTAS;
    if (sl < STATE_BH8_WIDE_SLOTS) {
      v0 = sl * STATE_BH8_WIDE;
      bv = STATE_BH8_WIDE;
    } else {
      v0 = STATE_BH8_WIDE_SLOTS * STATE_BH8_WIDE + (sl - STATE_BH8_WIDE_SLOTS) * STATE_BH8_NARROW;
      bv = STATE_BH8_NARROW;
    }
  } else if constexpr (MODE == 1) {
    const int sl = static_cast<int>(blockIdx.x);
    bh = static_cast<int>(blockIdx.y);
    if (sl == 0) {
      v0 = 0;
      bv = STATE_BH16_WIDE;
    } else {
      v0 = STATE_BH16_WIDE + (sl - 1) * STATE_BH16_NARROW;
      bv = STATE_BH16_NARROW;
    }
  } else {
    bh = static_cast<int>(blockIdx.y);
    v0 = static_cast<int>(blockIdx.x) * v_tile;
    bv = min(v_tile, HEAD_DIM - v0);
  }

  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int quad = (lane >> 2) & 3;
  const int mma_row = v100_sm70::mma884_a_row(lane);
  const int r_off = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int c_b = quad * 8 + (((lane >> 1) & 1) << 1);
  const int vn_col = quad * 8 + ((lane & 16) ? 4 : 0);
  const int vk = lane & 3;
  const int am = (lane & 16) ? 4 : 0;

  const ChunkScratch s = chunk_scratch(a);
  const int chunks = s.chunks;
  const int seqlen = a.seqlen;

  if (v0 == 0 && tid < HEAD_DIM) {
    const ProjLayout pl = proj_layout(a.heads);
    const int b = bh / a.heads;
    const int cc = (bh % a.heads) * HEAD_DIM + tid;
    const size_t row0 = (size_t)b * seqlen;
#pragma unroll
    for (int sec = 0; sec < QKV; ++sec) {
      float *cs = conv_state(a, sec) + ((size_t)b * pl.lc + cc) * CONV_HIST;
      float next[CONV_HIST];
#pragma unroll
      for (int i = 0; i < CONV_HIST; ++i) {
        const int pos = seqlen + i;
        next[i] = pos >= CONV_HIST ? __half2float(a.proj[(row0 + pos - CONV_HIST) * a.proj_ld + sec * pl.lc + cc])
                                   : cs[pos];
      }
#pragma unroll
      for (int i = 0; i < CONV_HIST; ++i) {
        cs[i] = next[i];
      }
    }
  }

  // Recurrent state in global memory is value-major [V][K]; hold [128][bv] key-major in registers across all chunks.
  float *st = a.state + (size_t)bh * HEAD_DIM * HEAD_DIM;
  float h_reg[STATE_K_BLOCKS][8];
#pragma unroll
  for (int b = 0; b < STATE_K_BLOCKS; ++b) {
    const int kb = warp * STATE_WARP_K_ROWS + b * 8;
    const int kr0 = kb + r_off;
    const int kr2 = kr0 + 2;
    auto rd = [&](int kr, int vc) -> float {
      return vc < bv ? __ldg(st + (size_t)(v0 + vc) * HEAD_DIM + kr) : 0.0f;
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

  uint4 wr[TILE_U4];
  uint4 kr[TILE_U4];
  uint2 ur[STATE_U_U2];
  float glr = 0.0f;
  auto load_chunk = [&](int c) {
    const size_t row = ((size_t)bh * chunks + c) * CHUNK;
    const uint4 *wg = reinterpret_cast<const uint4 *>(s.w + row * HEAD_DIM);
    const uint4 *kg = reinterpret_cast<const uint4 *>(s.kd + row * HEAD_DIM);
#pragma unroll
    for (int i = 0; i < TILE_U4; ++i) {
      wr[i] = __ldg(wg + tid + i * CK_THREADS);
      kr[i] = __ldg(kg + tid + i * CK_THREADS);
    }
#pragma unroll
    for (int i = 0; i < STATE_U_U2; ++i) {
      const int v = tid + i * CK_THREADS;
      const int r = v / STATE_U2_PER_ROW;
      const int c4 = (v % STATE_U2_PER_ROW) * HALVES_PER_U2;
      ur[i] = c4 < bv ? __ldg(reinterpret_cast<const uint2 *>(s.u + (row + r) * HEAD_DIM + v0 + c4))
                      : make_uint2(0u, 0u);
    }
    if (tid < HEAD_DIM) {
      glr = __ldg(s.gl + ((size_t)bh * chunks + c) * HEAD_DIM + tid);
    }
  };
  auto store_w_u_gl = [&]() {
#pragma unroll
    for (int i = 0; i < TILE_U4; ++i) {
      const int v = tid + i * CK_THREADS;
      *reinterpret_cast<uint4 *>(&sm.wk_sm[v / ROW_HVECS][(v % ROW_HVECS) * HALVES_PER_U4]) = wr[i];
    }
#pragma unroll
    for (int i = 0; i < STATE_U_U2; ++i) {
      const int v = tid + i * CK_THREADS;
      *reinterpret_cast<uint2 *>(&sm.s_u[v / STATE_U2_PER_ROW][(v % STATE_U2_PER_ROW) * HALVES_PER_U2]) = ur[i];
    }
    if (tid < HEAD_DIM) {
      sm.s_gl[tid] = glr;
    }
  };

  load_chunk(0);
  const int sb = warp * 8;
  const int sr0 = sb + r_off;
  const int sr2 = sr0 + 2;
  for (int c = 0; c < chunks; ++c) {
    const size_t chunk_row = ((size_t)bh * chunks + c) * CHUNK;
    __half *entering = s.states + ((size_t)bh * chunks + c) * HEAD_DIM * HEAD_DIM;
    store_w_u_gl();
#pragma unroll
    for (int b = 0; b < STATE_K_BLOCKS; ++b) {
      const int kb = warp * STATE_WARP_K_ROWS + b * 8;
      const int kr0 = kb + r_off;
      const int kr2 = kr0 + 2;
      const __half2 h01 = saturate_f16_pair(h_reg[b][0], h_reg[b][1]);
      const __half2 h23 = saturate_f16_pair(h_reg[b][2], h_reg[b][3]);
      const __half2 h45 = saturate_f16_pair(h_reg[b][4], h_reg[b][5]);
      const __half2 h67 = saturate_f16_pair(h_reg[b][6], h_reg[b][7]);
      *reinterpret_cast<__half2 *>(&sm.s_h[kr0][c_b]) = h01;
      *reinterpret_cast<__half2 *>(&sm.s_h[kr2][c_b]) = h23;
      *reinterpret_cast<__half2 *>(&sm.s_h[kr0][c_b + 4]) = h45;
      *reinterpret_cast<__half2 *>(&sm.s_h[kr2][c_b + 4]) = h67;
      if (c_b < bv) {
        *reinterpret_cast<__half2 *>(entering + (size_t)kr0 * HEAD_DIM + v0 + c_b) = h01;
        *reinterpret_cast<__half2 *>(entering + (size_t)kr2 * HEAD_DIM + v0 + c_b) = h23;
      }
      if (c_b + 4 < bv) {
        *reinterpret_cast<__half2 *>(entering + (size_t)kr0 * HEAD_DIM + v0 + c_b + 4) = h45;
        *reinterpret_cast<__half2 *>(entering + (size_t)kr2 * HEAD_DIM + v0 + c_b + 4) = h67;
      }
    }
    __syncthreads();

    float ws[8] = {};
#pragma unroll
    for (int k_off = 0; k_off < HEAD_DIM; k_off += HALVES_PER_U4) {
      const uint4 wa = *reinterpret_cast<const uint4 *>(&sm.wk_sm[sb + mma_row][k_off]);
      const uint2 hb0 = *reinterpret_cast<const uint2 *>(&sm.s_h[k_off + vk][vn_col]);
      const uint2 hb1 = *reinterpret_cast<const uint2 *>(&sm.s_h[k_off + 4 + vk][vn_col]);
      v100_sm70::mma_m8n8k4_rr(ws, wa.x, wa.y, hb0.x, hb0.y);
      v100_sm70::mma_m8n8k4_rr(ws, wa.z, wa.w, hb1.x, hb1.y);
    }

    __half *dc = s.d + chunk_row * HEAD_DIM;
    {
      const __half2 u01 = *reinterpret_cast<const __half2 *>(&sm.s_u[sr0][c_b]);
      const __half2 u23 = *reinterpret_cast<const __half2 *>(&sm.s_u[sr2][c_b]);
      const __half2 u45 = *reinterpret_cast<const __half2 *>(&sm.s_u[sr0][c_b + 4]);
      const __half2 u67 = *reinterpret_cast<const __half2 *>(&sm.s_u[sr2][c_b + 4]);
      const __half2 d01 = saturate_f16_pair(__half2float(u01.x) - ws[0], __half2float(u01.y) - ws[1]);
      const __half2 d23 = saturate_f16_pair(__half2float(u23.x) - ws[2], __half2float(u23.y) - ws[3]);
      const __half2 d45 = saturate_f16_pair(__half2float(u45.x) - ws[4], __half2float(u45.y) - ws[5]);
      const __half2 d67 = saturate_f16_pair(__half2float(u67.x) - ws[6], __half2float(u67.y) - ws[7]);
      *reinterpret_cast<__half2 *>(&sm.s_u[sr0][c_b]) = d01;
      *reinterpret_cast<__half2 *>(&sm.s_u[sr2][c_b]) = d23;
      *reinterpret_cast<__half2 *>(&sm.s_u[sr0][c_b + 4]) = d45;
      *reinterpret_cast<__half2 *>(&sm.s_u[sr2][c_b + 4]) = d67;
      if (c_b < bv) {
        *reinterpret_cast<__half2 *>(dc + (size_t)sr0 * HEAD_DIM + v0 + c_b) = d01;
        *reinterpret_cast<__half2 *>(dc + (size_t)sr2 * HEAD_DIM + v0 + c_b) = d23;
      }
      if (c_b + 4 < bv) {
        *reinterpret_cast<__half2 *>(dc + (size_t)sr0 * HEAD_DIM + v0 + c_b + 4) = d45;
        *reinterpret_cast<__half2 *>(dc + (size_t)sr2 * HEAD_DIM + v0 + c_b + 4) = d67;
      }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < TILE_U4; ++i) {
      const int v = tid + i * CK_THREADS;
      *reinterpret_cast<uint4 *>(&sm.wk_sm[v / ROW_HVECS][(v % ROW_HVECS) * HALVES_PER_U4]) = kr[i];
    }
    if (c + 1 < chunks) {
      load_chunk(c + 1);
    }
#pragma unroll
    for (int b = 0; b < STATE_K_BLOCKS; ++b) {
      const int kb = warp * STATE_WARP_K_ROWS + b * 8;
      const float g0 = sm.s_gl[kb + r_off];
      const float g2 = sm.s_gl[kb + r_off + 2];
      h_reg[b][0] *= g0;
      h_reg[b][1] *= g0;
      h_reg[b][4] *= g0;
      h_reg[b][5] *= g0;
      h_reg[b][2] *= g2;
      h_reg[b][3] *= g2;
      h_reg[b][6] *= g2;
      h_reg[b][7] *= g2;
    }
    __syncthreads();

#pragma unroll
    for (int t_off = 0; t_off < CHUNK; t_off += 4) {
      const uint2 db = *reinterpret_cast<const uint2 *>(&sm.s_u[t_off + vk][vn_col]);
#pragma unroll
      for (int b = 0; b < STATE_K_BLOCKS; ++b) {
        const int kb = warp * STATE_WARP_K_ROWS + b * 8 + am;
        const uint2 ka = *reinterpret_cast<const uint2 *>(&sm.wk_sm[t_off + vk][kb]);
        v100_sm70::mma_m8n8k4_cr(h_reg[b], ka.x, ka.y, db.x, db.y);
      }
    }
    if (c + 1 < chunks) {
      __syncthreads();
    }
  }

#pragma unroll
  for (int b = 0; b < STATE_K_BLOCKS; ++b) {
    const int kb = warp * STATE_WARP_K_ROWS + b * 8;
    const int kr0 = kb + r_off;
    const int kr2 = kr0 + 2;
    auto wr_st = [&](int kr_i, int vc, float val) {
      if (vc < bv) {
        st[(size_t)(v0 + vc) * HEAD_DIM + kr_i] = val;
      }
    };
    wr_st(kr0, c_b, h_reg[b][0]);
    wr_st(kr0, c_b + 1, h_reg[b][1]);
    wr_st(kr2, c_b, h_reg[b][2]);
    wr_st(kr2, c_b + 1, h_reg[b][3]);
    wr_st(kr0, c_b + 4, h_reg[b][4]);
    wr_st(kr0, c_b + 5, h_reg[b][5]);
    wr_st(kr2, c_b + 4, h_reg[b][6]);
    wr_st(kr2, c_b + 5, h_reg[b][7]);
  }
}

// grid (chunks, B * H), CK_THREADS threads, OUTPUT_SMEM_BYTES dynamic shared memory: O = P D + qg S_entering in
// 2-phase SMEM reuse (26 KiB -> 3 CTAs/SM), then 2-half gated RMSNorm straight into f16 output.
__global__ void __launch_bounds__(CK_THREADS, OUT_MIN_BLOCKS) kda_chunk_output_kernel(const KdaArgs a) {
  extern __shared__ __align__(32) unsigned char smem[];
  __half *sm_a = reinterpret_cast<__half *>(smem);
  __half *sm_b = sm_a + CHUNK * LD_CH;
  float *stage = reinterpret_cast<float *>(smem);
  const int c = blockIdx.x;
  const int bh = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const ChunkScratch s = chunk_scratch(a);
  const int seqlen = a.seqlen;
  const int t0 = c * CHUNK;
  const int rows = min(CHUNK, seqlen - t0);
  const size_t ch = (size_t)bh * s.chunks + c;
  const size_t prow = ch * CHUNK;

  // Phase 1: load P [64, 64] into sm_a and D [64, 128] into sm_b, accumulate P @ D.
  {
    const uint4 *pg = reinterpret_cast<const uint4 *>(s.p + ch * CHUNK * CHUNK);
    const uint4 *dg = reinterpret_cast<const uint4 *>(s.d + prow * HEAD_DIM);
    uint4 pv[P_U4];
    uint4 dv[TILE_U4];
#pragma unroll
    for (int n = 0; n < P_U4; ++n) {
      pv[n] = pg[tid + n * CK_THREADS];
    }
#pragma unroll
    for (int n = 0; n < TILE_U4; ++n) {
      dv[n] = dg[tid + n * CK_THREADS];
    }
    constexpr int ROW_PV = CHUNK / HALVES_PER_U4;
#pragma unroll
    for (int n = 0; n < P_U4; ++n) {
      const int i = tid + n * CK_THREADS;
      *reinterpret_cast<uint4 *>(sm_a + (i / ROW_PV) * LD_CH + (i % ROW_PV) * HALVES_PER_U4) = pv[n];
    }
#pragma unroll
    for (int n = 0; n < TILE_U4; ++n) {
      const int i = tid + n * CK_THREADS;
      *reinterpret_cast<uint4 *>(sm_b + (i / ROW_HVECS) * LD_KH + (i % ROW_HVECS) * HALVES_PER_U4) = dv[n];
    }
  }
  __syncthreads();

  FragC acc[OUT_TILES_PER_WARP];
#pragma unroll
  for (int n = 0; n < OUT_TILES_PER_WARP; ++n) {
    const int id = warp + n * CK_WARPS;
    const int ti = id / DK_TILES;
    const int tj = id % DK_TILES;
    fill_fragment(acc[n], 0.0f);
#pragma unroll
    for (int kk = 0; kk < CHUNK; kk += WMMA_DIM) {
      FragA fa;
      FragB fb;
      load_matrix_sync(fa, sm_a + ti * WMMA_DIM * LD_CH + kk, LD_CH);
      load_matrix_sync(fb, sm_b + kk * LD_KH + tj * WMMA_DIM, LD_KH);
      mma_sync(acc[n], fa, fb, acc[n]);
    }
  }
  __syncthreads();

  // Phase 2: stream qg [64, 128] and S_entering [128, 128] in two K=64 halves over the same 26 KiB SMEM.
  const uint4 *qg = reinterpret_cast<const uint4 *>(s.qg + prow * HEAD_DIM);
  const uint4 *sg = reinterpret_cast<const uint4 *>(s.states + ch * HEAD_DIM * HEAD_DIM);
#pragma unroll
  for (int kh = 0; kh < 2; ++kh) {
    const uint4 *sg_half = sg + (size_t)kh * OUT_K_HALF * ROW_HVECS;
    uint4 qv[OUT_QH_U4];
    uint4 sv[OUT_SH_U4];
#pragma unroll
    for (int n = 0; n < OUT_QH_U4; ++n) {
      const int i = tid + n * CK_THREADS;
      const int r = i / OUT_HALF_HVECS;
      const int v = i % OUT_HALF_HVECS;
      qv[n] = qg[r * ROW_HVECS + kh * OUT_HALF_HVECS + v];
    }
#pragma unroll
    for (int n = 0; n < OUT_SH_U4; ++n) {
      sv[n] = sg_half[tid + n * CK_THREADS];
    }
#pragma unroll
    for (int n = 0; n < OUT_QH_U4; ++n) {
      const int i = tid + n * CK_THREADS;
      *reinterpret_cast<uint4 *>(sm_a + (i / OUT_HALF_HVECS) * LD_CH + (i % OUT_HALF_HVECS) * HALVES_PER_U4) = qv[n];
    }
#pragma unroll
    for (int n = 0; n < OUT_SH_U4; ++n) {
      const int i = tid + n * CK_THREADS;
      *reinterpret_cast<uint4 *>(sm_b + (i / ROW_HVECS) * LD_KH + (i % ROW_HVECS) * HALVES_PER_U4) = sv[n];
    }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < OUT_TILES_PER_WARP; ++n) {
      const int id = warp + n * CK_WARPS;
      const int ti = id / DK_TILES;
      const int tj = id % DK_TILES;
#pragma unroll
      for (int kk = 0; kk < OUT_K_HALF; kk += WMMA_DIM) {
        FragA fa;
        FragB fb;
        load_matrix_sync(fa, sm_a + ti * WMMA_DIM * LD_CH + kk, LD_CH);
        load_matrix_sync(fb, sm_b + kk * LD_KH + tj * WMMA_DIM, LD_KH);
        mma_sync(acc[n], fa, fb, acc[n]);
      }
    }
    __syncthreads();
  }

  const int heads = a.heads;
  const int b = bh / heads;
  const int h = bh % heads;
  const size_t lc = (size_t)heads * HEAD_DIM;
  const float4 w4 = reinterpret_cast<const float4 *>(a.norm_w)[lane];
  // Two 32-row epilogue passes keep stage at 16.5 KiB <= 26 KiB so peak SMEM stays at 26 KiB.
  for (int half = 0; half < 2; ++half) {
    const int r_base = half * (CHUNK / 2);
    const int n0 = half * (OUT_TILES_PER_WARP / 2);
#pragma unroll
    for (int dn = 0; dn < OUT_TILES_PER_WARP / 2; ++dn) {
      const int n = n0 + dn;
      const int id = warp + n * CK_WARPS;
      store_matrix_sync(stage + dn * WMMA_DIM * LD_KF + (id % DK_TILES) * WMMA_DIM, acc[n], LD_KF, mem_row_major);
    }
    __syncthreads();
    const int half_rows = min(CHUNK / 2, max(0, rows - r_base));
    for (int lr = warp; lr < half_rows; lr += CK_WARPS) {
      const int r = r_base + lr;
      const float4 o4 = ld4(stage + lr * LD_KF + lane * F4);
      const float rstd = rsqrtf(group_sum<WARP>(dot4(o4, o4)) / HEAD_DIM + a.rms_eps);
      const size_t base = ((size_t)b * seqlen + t0 + r) * lc + h * HEAD_DIM + lane * F4;
      const uint2 graw = *reinterpret_cast<const uint2 *>(a.g_b_out + base);
      const __half2 *g2 = reinterpret_cast<const __half2 *>(&graw);
      const float2 ga = __half22float2(g2[0]);
      const float2 gb = __half22float2(g2[1]);
      uint2 packed;
      __half2 *y2 = reinterpret_cast<__half2 *>(&packed);
      y2[0] = saturate_f16_pair(o4.x * rstd * w4.x * sigmoid_f(ga.x), o4.y * rstd * w4.y * sigmoid_f(ga.y));
      y2[1] = saturate_f16_pair(o4.z * rstd * w4.z * sigmoid_f(gb.x), o4.w * rstd * w4.w * sigmoid_f(gb.y));
      *reinterpret_cast<uint2 *>(a.out + base) = packed;
    }
    if (half == 0) {
      __syncthreads();
    }
  }
}

bool kda_prepare_ptx_enabled() {
  static const bool enabled = []() {
    const char *v = std::getenv("GLM5_KDA_PREPARE_PTX");
    if (v == nullptr || v[0] == '\0') {
      return true;
    }
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0 ||
             std::strcmp(v, "OFF") == 0 || std::strcmp(v, "FALSE") == 0);
  }();
  return enabled;
}

int32_t launch_kda_prefill(const KdaArgs *a, bool use_ptx, cudaStream_t stream) {
  static std::atomic<bool> kda_smem_ready[MAX_DEVICES]{};
  if (a->batch < 1 || a->heads < 1 || a->seqlen < 1) {
    return cudaErrorInvalidValue;
  }
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) {
    return err;
  }
  if (dev < 0 || dev >= MAX_DEVICES || !kda_smem_ready[dev].load(std::memory_order_acquire)) {
    if ((err = cudaFuncSetAttribute(kda_chunk_prepare_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)PREPARE_SMEM_BYTES)) != cudaSuccess ||
        (err = cudaFuncSetAttribute(kda_chunk_prepare_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared)) != cudaSuccess ||
        (err = cudaFuncSetAttribute(kda_chunk_prepare_ptx_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)PREPARE_PTX_SMEM_BYTES)) != cudaSuccess ||
        (err = cudaFuncSetAttribute(kda_chunk_prepare_ptx_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared)) != cudaSuccess ||
        (err = cudaFuncSetAttribute(kda_chunk_state_kernel<0>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared)) != cudaSuccess ||
        (err = cudaFuncSetAttribute(kda_chunk_state_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared)) != cudaSuccess ||
        (err = cudaFuncSetAttribute(kda_chunk_state_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared)) != cudaSuccess ||
        (err = cudaFuncSetAttribute(kda_chunk_output_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)OUTPUT_SMEM_BYTES)) != cudaSuccess ||
        (err = cudaFuncSetAttribute(kda_chunk_output_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared)) != cudaSuccess) {
      return err;
    }
    if (dev >= 0 && dev < MAX_DEVICES) {
      kda_smem_ready[dev].store(true, std::memory_order_release);
    }
  }
  const int chunks = (a->seqlen + CHUNK - 1) / CHUNK;
  const int bh = a->batch * a->heads;
  if (use_ptx) {
    kda_chunk_prepare_ptx_kernel<<<dim3(chunks, bh), CK_THREADS, PREPARE_PTX_SMEM_BYTES, stream>>>(*a);
  } else {
    kda_chunk_prepare_kernel<<<dim3(chunks, bh), CK_THREADS, PREPARE_SMEM_BYTES, stream>>>(*a);
  }
  if (bh == STATE_BH8) {
    kda_chunk_state_kernel<0><<<dim3(V100_SMS, 1), CK_THREADS, STATE_SMEM_BYTES, stream>>>(*a, 0);
  } else if (bh == STATE_BH16 || bh == STATE_BH32) {
    kda_chunk_state_kernel<1><<<dim3(STATE_BH16_CTAS, bh), CK_THREADS, STATE_SMEM_BYTES, stream>>>(*a, 0);
  } else {
    const int v_tile = (bh * (HEAD_DIM / STATE_GENERIC_WIDE) >= V100_SMS) ? STATE_GENERIC_WIDE : STATE_GENERIC_NARROW;
    kda_chunk_state_kernel<2><<<dim3(HEAD_DIM / v_tile, bh), CK_THREADS, STATE_SMEM_BYTES, stream>>>(*a, v_tile);
  }
  kda_chunk_output_kernel<<<dim3(chunks, bh), CK_THREADS, OUTPUT_SMEM_BYTES, stream>>>(*a);
  return cudaGetLastError();
}

}  // namespace

extern "C" size_t mistralrs_glm5_kda_prefill_scratch_floats(int32_t batch, int32_t seqlen, int32_t heads) {
  return chunk_scratch(batch, seqlen, heads, nullptr, nullptr);
}

extern "C" size_t mistralrs_glm5_kda_decode_scratch_floats(int32_t batch, int32_t heads) {
  return DECODE_SCRATCH_ROWS * (size_t)batch * heads * HEAD_DIM;
}

extern "C" int32_t mistralrs_glm5_kda_decode_counters(int32_t heads) { return DECODE_MAX_ROWS * heads; }

// The counters must start zeroed; every launch leaves them zeroed again.
extern "C" int32_t mistralrs_glm5_kda_decode(const KdaArgs *a, cudaStream_t stream) {
  if (a->batch < 1 || a->heads < 1) {
    return cudaErrorInvalidValue;
  }
  const size_t lc = (size_t)a->heads * HEAD_DIM;
  for (int r0 = 0; r0 < a->batch; r0 += DECODE_MAX_ROWS) {
    KdaArgs c = *a;
    c.batch = min(DECODE_MAX_ROWS, a->batch - r0);
    c.proj += (size_t)r0 * a->proj_ld;
    if (a->ragged != nullptr) {
      c.ragged = a->ragged + r0;
    } else {
      for (int i = 0; i < QKV; ++i) {
        c.conv_state[i] += (size_t)r0 * lc * CONV_HIST;
      }
      c.state += (size_t)r0 * lc * HEAD_DIM;
    }
    c.scratch += (size_t)r0 * DECODE_SCRATCH_ROWS * lc;
    c.out += (size_t)r0 * lc;
    kda_decode_kernel<<<dim3(DR_VTILES, a->heads, c.batch), DR_THREADS, 0, stream>>>(c);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_prefill(const KdaArgs *a, cudaStream_t stream) {
  return launch_kda_prefill(a, kda_prepare_ptx_enabled(), stream);
}

extern "C" int32_t mistralrs_glm5_kda_prefill_prepare_mode(const KdaArgs *a, int32_t use_ptx, cudaStream_t stream) {
  return launch_kda_prefill(a, use_ptx != 0, stream);
}
