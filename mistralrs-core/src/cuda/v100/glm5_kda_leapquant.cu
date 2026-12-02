#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "leapquant_common.cuh"

namespace {

constexpr int HEAD_DIM = 128;
constexpr int CONV_TAPS = 4;
constexpr int CONV_HIST = CONV_TAPS - 1;
constexpr int QKV = 3;
constexpr int WARP = 32;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr float L2_EPS = 1e-6f;
constexpr float MGS_NORM2_MIN = 1e-24f;
constexpr float FP16_FINITE_MAX = 65504.0f;
constexpr float H2_RES_SCALE = 2048.0f;
constexpr float H2_RES_INV_SCALE = 1.0f / 2048.0f;
constexpr int SUBSPACE_ITERS = 2;

constexpr int F4 = 4;
constexpr int HALVES_PER_U4 = 8;
constexpr int DR_THREADS = HEAD_DIM;
constexpr int DR_WARPS = DR_THREADS / WARP;
constexpr int DR_ROW_LANES = 8;
constexpr int DR_VB = DR_THREADS / DR_ROW_LANES;
constexpr int DR_VTILES = HEAD_DIM / DR_VB;
constexpr int SQ_H2_PER_LANE = HEAD_DIM / (DR_ROW_LANES * 2);

constexpr int LR_ROW_LANES = 4;
constexpr int LR_ROWS_PER_PASS = DR_THREADS / LR_ROW_LANES;
constexpr int LR_PASSES = HEAD_DIM / LR_ROWS_PER_PASS;
constexpr int LR_VECS = HEAD_DIM / (LR_ROW_LANES * HALVES_PER_U4);
constexpr int GATE_THREADS = DR_VB * LR_ROW_LANES;
constexpr int VERIFY_MAX_ROWS = 16;
constexpr int DECODE_MAX_ROWS = 64;
constexpr int LEAPQUANT_MAX_MULTI_SLOTS = 8;

constexpr int QUANT_THREADS = 256;
constexpr int QUANT_WARPS = QUANT_THREADS / WARP;
constexpr int QUANT_COLS_PER_THREAD = HEAD_DIM / 2;
constexpr int QUANT_I8X4_PER_THREAD = QUANT_COLS_PER_THREAD / 4;

constexpr size_t LQ_SQ_OFFSET = 0;
constexpr size_t LQ_SK_OFFSET = HEAD_DIM * HEAD_DIM;
constexpr size_t LQ_SV_OFFSET = LQ_SK_OFFSET + HEAD_DIM * sizeof(float);
constexpr size_t LQ_UQ_OFFSET = LQ_SV_OFFSET + HEAD_DIM * sizeof(float);
constexpr size_t LQ_HEAD_BYTES = LQ_UQ_OFFSET + LEAPQUANT_RANK * (2 * HEAD_DIM) * sizeof(__half);
constexpr size_t STATE_HEAD_F32_BYTES = (size_t)HEAD_DIM * HEAD_DIM * sizeof(float);
constexpr int PACK_COPY_U4_PER_HEAD = static_cast<int>(LQ_HEAD_BYTES / sizeof(uint4));
static_assert(LQ_HEAD_BYTES == 19456, "packed head checkpoint must be 19456 bytes");
static_assert(LQ_HEAD_BYTES % sizeof(uint4) == 0, "packed head bytes must be 16-byte aligned");

struct LeapQuantKdaArgs {
  const __half *proj;
  const float *conv_w[QKV];
  const __half *f_b;
  const __half *g_b;
  const float *dt_bias;
  const float *exp_a;
  const float *norm_w;
  float *conv_state[QKV];
  void *state;
  float *scratch;
  int32_t *counters;
  __half *out;
  float *k_buf;
  float *u_buf;
  float *g_buf;
  __half *x_log;
  int32_t *hcnt_dev;
  const int32_t *accepted;
  const int32_t *path;
  int32_t rows;
  int32_t heads;
  int32_t proj_ld;
  int32_t fork_parent;
  int32_t branch_start;
  int32_t commit_inline;
  int32_t h_start_arg;
  int32_t new_hcnt_arg;
  int32_t use_host_hcnt;
  float lower_bound;
  float rms_eps;
};

struct LeapQuantVerifySlotDesc {
  float *conv_state[QKV];
  void *state;
  float *scratch;
  float *k_buf;
  float *u_buf;
  float *g_buf;
  __half *x_log;
  int32_t *hcnt_dev;
  int32_t row_offset;
  int32_t rows;
};

struct LeapQuantVerifyMultiArgs {
  const __half *proj;
  const float *conv_w[QKV];
  const __half *f_b;
  const __half *g_b;
  const float *dt_bias;
  const float *exp_a;
  const float *norm_w;
  int32_t *counters;
  __half *out;
  int32_t n_slots;
  int32_t heads;
  int32_t proj_ld;
  float lower_bound;
  float rms_eps;
  LeapQuantVerifySlotDesc slots[LEAPQUANT_MAX_MULTI_SLOTS];
};

struct RaggedLeapQuantKdaRow {
  float *conv_state[QKV];
  void *state;
  float *k_buf;
  float *u_buf;
  float *g_buf;
  int32_t *hcnt_dev;
};
static_assert(sizeof(RaggedLeapQuantKdaRow) == 64, "ragged leapquant row must be 64 bytes");

struct LeapQuantRaggedArgs {
  const __half *proj;
  const float *conv_w[QKV];
  const __half *f_b;
  const __half *g_b;
  const float *dt_bias;
  const float *exp_a;
  const float *norm_w;
  const RaggedLeapQuantKdaRow *ragged;
  float *scratch;
  int32_t *counters;
  __half *out;
  int32_t batch;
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

__device__ __forceinline__ float *conv_state_ptr(const LeapQuantKdaArgs &a, int sec) {
  return sec == 0 ? a.conv_state[0] : (sec == 1 ? a.conv_state[1] : a.conv_state[2]);
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }

__device__ __forceinline__ float round_half(float x) { return __half2float(__float2half_rn(x)); }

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

__device__ __forceinline__ float dot4(float4 a, float4 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float4 ld4(const float *p) { return *reinterpret_cast<const float4 *>(p); }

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

struct ConvLane {
  float w[CONV_TAPS];
  float s[CONV_HIST];
};

__device__ __forceinline__ ConvLane conv_lane(const LeapQuantKdaArgs &a, int sec, int c) {
  const float *cw = (sec == 0 ? a.conv_w[0] : (sec == 1 ? a.conv_w[1] : a.conv_w[2])) + (size_t)c * CONV_TAPS;
  const float *cs = conv_state_ptr(a, sec) + (size_t)c * CONV_HIST;
  return {{cw[0], cw[1], cw[2], cw[3]}, {cs[0], cs[1], cs[2]}};
}

__device__ __forceinline__ float conv_step(ConvLane &l, float x) {
  const float y = silu_f(l.w[0] * l.s[0] + l.w[1] * l.s[1] + l.w[2] * l.s[2] + l.w[3] * x);
  l.s[0] = l.s[1];
  l.s[1] = l.s[2];
  l.s[2] = x;
  return y;
}

__device__ __forceinline__ void conv_store(const LeapQuantKdaArgs &a, int sec, int c, const ConvLane &l) {
  float *cs = conv_state_ptr(a, sec) + (size_t)c * CONV_HIST;
  cs[0] = l.s[0];
  cs[1] = l.s[1];
  cs[2] = l.s[2];
}

// Pairwise half2 FMA with scaled residual preserves >21-bit operand precision without SM70 cvt bottlenecks.
__device__ __forceinline__ float dot_sq16_h2(
    const __half2 q[SQ_H2_PER_LANE],
    const __half2 *k_hi,
    const __half2 *k_lo
) {
  const float2 h0 = __half22float2(__hfma2(q[1], k_hi[1], __hmul2(q[0], k_hi[0])));
  const float2 h1 = __half22float2(__hfma2(q[3], k_hi[3], __hmul2(q[2], k_hi[2])));
  const float2 h2 = __half22float2(__hfma2(q[5], k_hi[5], __hmul2(q[4], k_hi[4])));
  const float2 h3 = __half22float2(__hfma2(q[7], k_hi[7], __hmul2(q[6], k_hi[6])));
  const __half2 l01 = __hfma2(q[1], k_lo[1], __hmul2(q[0], k_lo[0]));
  const __half2 l23 = __hfma2(q[3], k_lo[3], __hmul2(q[2], k_lo[2]));
  const __half2 l45 = __hfma2(q[5], k_lo[5], __hmul2(q[4], k_lo[4]));
  const __half2 l67 = __hfma2(q[7], k_lo[7], __hmul2(q[6], k_lo[6]));
  const float2 l0 = __half22float2(__hadd2(l01, l23));
  const float2 l1 = __half22float2(__hadd2(l45, l67));
  const float hi = (h0.x + h0.y) + (h1.x + h1.y) + (h2.x + h2.y) + (h3.x + h3.y);
  const float lo = (l0.x + l0.y + l1.x + l1.y) * H2_RES_INV_SCALE;
  return hi + lo;
}

__device__ __forceinline__ void pack_scaled_h2_pair(
    float x0,
    float x1,
    float inv_max,
    __half2 &out_hi,
    __half2 &out_lo
) {
  const float s0 = x0 * inv_max;
  const float s1 = x1 * inv_max;
  const __half2 hi = __floats2half2_rn(s0, s1);
  const float2 hif = __half22float2(hi);
  out_hi = hi;
  out_lo = __floats2half2_rn((s0 - hif.x) * H2_RES_SCALE, (s1 - hif.y) * H2_RES_SCALE);
}

__global__ void leapquant_set_hcnt_kernel(int32_t *hcnt_dev, int32_t val) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *hcnt_dev = val;
  }
}

__global__ void leapquant_inc_hcnt_kernel(int32_t *hcnt_dev, int32_t delta) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *hcnt_dev += delta;
  }
}

__device__ __forceinline__ void leapquant_verify_body(const LeapQuantKdaArgs &a) {
  const int vt = blockIdx.x;
  const int h = blockIdx.y;
  const int t = threadIdx.x;
  const int lane = t % WARP;
  const int warp = t / WARP;
  const ProjLayout pl = proj_layout(a.heads);
  const int c = h * HEAD_DIM + t;
  const int rows = a.rows;
  float *o_buf = a.scratch;
  float *z_buf = a.scratch + (size_t)rows * pl.lc;

  __shared__ __align__(16) float s_q[HEAD_DIM];
  __shared__ __align__(16) float s_k[HEAD_DIM];
  __shared__ __align__(16) float s_kn[HEAD_DIM];
  __shared__ __align__(16) float s_qn[HEAD_DIM];
  __shared__ __align__(16) float s_gcum[HEAD_DIM];
  __shared__ __align__(16) float s_kf[HEAD_DIM];
  __shared__ __align__(16) float s_qf[HEAD_DIM];
  __shared__ __align__(16) __half2 s_kf_h2[HEAD_DIM / 2];
  __shared__ __align__(16) __half2 s_kf_lo_h2[HEAD_DIM / 2];
  __shared__ __align__(16) __half2 s_qf_h2[HEAD_DIM / 2];
  __shared__ __align__(16) __half2 s_qf_lo_h2[HEAD_DIM / 2];
  __shared__ float s_v[DR_VB];
  __shared__ float s_gate[DR_VB];
  __shared__ float s_scalar[6];
  __shared__ float s_red[DR_WARPS];
  __shared__ float s_red2[DR_WARPS];
  __shared__ float s_uk_w[LEAPQUANT_RANK][DR_WARPS];
  __shared__ float s_uq_w[LEAPQUANT_RANK][DR_WARPS];
  __shared__ float s_uk[LEAPQUANT_RANK];
  __shared__ float s_uq[LEAPQUANT_RANK];
  __shared__ float s_dk[LEAPQUANT_RING_CAP];
  __shared__ float s_dq[LEAPQUANT_RING_CAP];
  __shared__ __align__(16) float s_G_entry[LEAPQUANT_RING_CAP][HEAD_DIM];
  __shared__ __align__(16) float s_k_win[LEAPQUANT_RING_CAP][HEAD_DIM];
  __shared__ float s_u_win[LEAPQUANT_RING_CAP][DR_VB];
  __shared__ float s_fork_G[HEAD_DIM];
  __shared__ float s_fork_qk[DR_THREADS][2 * CONV_HIST];
  __shared__ float s_fork_v[DR_VB][CONV_HIST];
  __shared__ bool s_last;

  const uint8_t *head_base = static_cast<const uint8_t *>(a.state) + (size_t)h * LQ_HEAD_BYTES;
  const uint4 *head_sq_u4 = reinterpret_cast<const uint4 *>(head_base + LQ_SQ_OFFSET);
  const float *head_sk = reinterpret_cast<const float *>(head_base + LQ_SK_OFFSET);
  const float *head_sv = reinterpret_cast<const float *>(head_base + LQ_SV_OFFSET);
  const __half *head_uq = reinterpret_cast<const __half *>(head_base + LQ_UQ_OFFSET);

  const int row_local = t / DR_ROW_LANES;
  const int part = t % DR_ROW_LANES;
  const int vrow = vt * DR_VB + row_local;

  const uint4 sq_packed = head_sq_u4[vrow * DR_ROW_LANES + part];
  __half2 q_h2[SQ_H2_PER_LANE];
  leapquant_i8x4_to_half2x2(sq_packed.x, q_h2[0], q_h2[1]);
  leapquant_i8x4_to_half2x2(sq_packed.y, q_h2[2], q_h2[3]);
  leapquant_i8x4_to_half2x2(sq_packed.z, q_h2[4], q_h2[5]);
  leapquant_i8x4_to_half2x2(sq_packed.w, q_h2[6], q_h2[7]);

  const float sv_scale = head_sv[vrow] * LEAPQUANT_INV_QMAX;
  const float sk_reg = head_sk[t];
  float ut_reg[LEAPQUANT_RANK];
  float qt_reg[LEAPQUANT_RANK];
#pragma unroll
  for (int r = 0; r < LEAPQUANT_RANK; ++r) {
    const __half *uq_row = head_uq + r * (2 * HEAD_DIM);
    ut_reg[r] = __half2float(uq_row[t]);
    qt_reg[r] = __half2float(uq_row[HEAD_DIM + vrow]);
  }

  const int raw_h_start = a.use_host_hcnt ? a.h_start_arg : *a.hcnt_dev;
  const int h_start = min(max(raw_h_start, 0), LEAPQUANT_RING_CAP - rows);
  float G_cum_t = 0.0f;
  for (int j = 0; j < h_start; ++j) {
    const size_t woff = ((size_t)h * LEAPQUANT_RING_CAP + j) * HEAD_DIM;
    G_cum_t += a.g_buf[woff + t];
    s_G_entry[j][t] = G_cum_t;
    s_k_win[j][t] = a.k_buf[woff + t];
    if (t < DR_VB) {
      s_u_win[j][t] = a.u_buf[woff + vt * DR_VB + t];
    }
  }
  __syncthreads();

  const int lr_sub = t / LR_ROW_LANES;
  const int lr_part = t % LR_ROW_LANES;
  const int cv = h * HEAD_DIM + vt * DR_VB + t;
  ConvLane lq = conv_lane(a, 0, c);
  ConvLane lk = conv_lane(a, 1, c);
  ConvLane lv = conv_lane(a, 2, t < DR_VB ? cv : c);

#pragma unroll 1
  for (int m = 0; m < rows; ++m) {
    if (m == a.branch_start && a.fork_parent >= 0) {
      G_cum_t = s_fork_G[t];
#pragma unroll
      for (int k = 0; k < CONV_HIST; ++k) {
        lq.s[k] = s_fork_qk[t][k];
        lk.s[k] = s_fork_qk[t][CONV_HIST + k];
        if (t < DR_VB) {
          lv.s[k] = s_fork_v[t][k];
        }
      }
    }

    const int idx = h_start + m;
    const __half *row = a.proj + (size_t)m * a.proj_ld;
    const size_t log_row = (size_t)m * pl.lc;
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

    const __half xq = row[c];
    const __half xk = row[pl.lc + c];
    s_q[t] = conv_step(lq, __half2float(xq));
    s_k[t] = conv_step(lk, __half2float(xk));
    if (t < DR_VB) {
      const __half xv = row[2 * pl.lc + cv];
      s_v[t] = conv_step(lv, __half2float(xv));
      if (a.commit_inline) {
        conv_store(a, 2, cv, lv);
      } else if (a.x_log != nullptr) {
        a.x_log[log_row * QKV + 2 * pl.lc + cv] = xv;
      }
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
        s_gcum[p * LR_ROWS_PER_PASS + lr_sub] =
            kda_log_decay(round_half(acc), bias[p], exp_a, a.lower_bound);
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
      const float4 v4 = reinterpret_cast<const float4 *>(warp == 0 ? s_q : s_k)[lane];
      const float ss = group_sum<WARP>(dot4(v4, v4));
      if (lane == 0) {
        s_scalar[warp] = rsqrtf(ss + L2_EPS) * (warp == 0 ? rsqrtf((float)HEAD_DIM) : 1.0f);
      }
    }
    __syncthreads();

    const float g_step_t = s_gcum[t];
    G_cum_t += g_step_t;
    const float pc_t = __expf(G_cum_t);
    const float qn_t = s_q[t] * s_scalar[0];
    const float kn_t = s_k[t] * s_scalar[1];
    s_qn[t] = qn_t;
    s_kn[t] = kn_t;
    s_gcum[t] = G_cum_t;

    const float kf_t = kn_t * sk_reg * pc_t;
    const float qf_t = qn_t * sk_reg * pc_t;
    s_kf[t] = kf_t;
    s_qf[t] = qf_t;

    const float w_kf_max = leapquant_warp_max(fabsf(kf_t));
    const float w_qf_max = leapquant_warp_max(fabsf(qf_t));
    if (lane == 0) {
      s_red[warp] = w_kf_max;
      s_red2[warp] = w_qf_max;
    }
    __syncthreads();

    const float kf_max = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    const float qf_max = fmaxf(fmaxf(s_red2[0], s_red2[1]), fmaxf(s_red2[2], s_red2[3]));
    const float rkf = kf_max > 0.0f ? (1.0f / kf_max) : 0.0f;
    const float rqf = qf_max > 0.0f ? (1.0f / qf_max) : 0.0f;
    if (t < HEAD_DIM / 2) {
      pack_scaled_h2_pair(s_kf[2 * t], s_kf[2 * t + 1], rkf, s_kf_h2[t], s_kf_lo_h2[t]);
      pack_scaled_h2_pair(s_qf[2 * t], s_qf[2 * t + 1], rqf, s_qf_h2[t], s_qf_lo_h2[t]);
    }
    if (warp == 0) {
      const float4 kn4 = ld4(&s_kn[lane * F4]);
      const float4 qn4 = ld4(&s_qn[lane * F4]);
      const float kq_sum = leapquant_warp_sum(dot4(kn4, qn4));
      if (lane == 0) {
        s_scalar[3] = kq_sum;
        s_scalar[4] = kf_max;
        s_scalar[5] = qf_max;
      }
    }

    const float pck = pc_t * kn_t;
    const float pcq = pc_t * qn_t;
#pragma unroll
    for (int r = 0; r < LEAPQUANT_RANK; ++r) {
      const float uk_w = leapquant_warp_sum(ut_reg[r] * pck);
      const float uq_w = leapquant_warp_sum(ut_reg[r] * pcq);
      if (lane == 0) {
        s_uk_w[r][warp] = uk_w;
        s_uq_w[r][warp] = uq_w;
      }
    }
    __syncthreads();
    if (t < LEAPQUANT_RANK) {
      s_uk[t] = s_uk_w[t][0] + s_uk_w[t][1] + s_uk_w[t][2] + s_uk_w[t][3];
      s_uq[t] = s_uq_w[t][0] + s_uq_w[t][1] + s_uq_w[t][2] + s_uq_w[t][3];
    }

    const bool on_branch2 = (a.fork_parent >= 0 && m >= a.branch_start);
    const int fork_idx = h_start + a.fork_parent;
    const int branch_idx = h_start + a.branch_start;
    const float4 kn4 = ld4(&s_kn[lane * F4]);
    const float4 qn4 = ld4(&s_qn[lane * F4]);
    const float4 gc4 = ld4(&s_gcum[lane * F4]);
    for (int j = warp; j < idx; j += DR_WARPS) {
      if (on_branch2 && j > fork_idx && j < branch_idx) {
        if (lane == 0) {
          s_dk[j] = 0.0f;
          s_dq[j] = 0.0f;
        }
        continue;
      }
      const float4 ge4 = ld4(&s_G_entry[j][lane * F4]);
      const float4 kw4 = ld4(&s_k_win[j][lane * F4]);
      const float d0 = __expf(gc4.x - ge4.x) * kw4.x;
      const float d1 = __expf(gc4.y - ge4.y) * kw4.y;
      const float d2 = __expf(gc4.z - ge4.z) * kw4.z;
      const float d3 = __expf(gc4.w - ge4.w) * kw4.w;
      const float pk = d0 * kn4.x + d1 * kn4.y + d2 * kn4.z + d3 * kn4.w;
      const float pq = d0 * qn4.x + d1 * qn4.y + d2 * qn4.z + d3 * qn4.w;
      const float dk_j = leapquant_warp_sum(pk);
      const float dq_j = leapquant_warp_sum(pq);
      if (lane == 0) {
        s_dk[j] = dk_j;
        s_dq[j] = dq_j;
      }
    }
    __syncthreads();

    const int h2_off = part * SQ_H2_PER_LANE;
    const float sq_k_part = dot_sq16_h2(q_h2, &s_kf_h2[h2_off], &s_kf_lo_h2[h2_off]);
    const float sq_q_part = dot_sq16_h2(q_h2, &s_qf_h2[h2_off], &s_qf_lo_h2[h2_off]);

    float win_k_part = 0.0f;
    float win_q_part = 0.0f;
    for (int j = part; j < idx; j += DR_ROW_LANES) {
      const float uj = s_u_win[j][row_local];
      win_k_part = fmaf(uj, s_dk[j], win_k_part);
      win_q_part = fmaf(uj, s_dq[j], win_q_part);
    }

    const float mq_sq = group_sum<DR_ROW_LANES>(sq_k_part) * (s_scalar[4] * sv_scale);
    const float yq_sq = group_sum<DR_ROW_LANES>(sq_q_part) * (s_scalar[5] * sv_scale);
    const float mq_win = group_sum<DR_ROW_LANES>(win_k_part);
    const float yq_win = group_sum<DR_ROW_LANES>(win_q_part);

    float mq_r4 = 0.0f;
    float yq_r4 = 0.0f;
#pragma unroll
    for (int r = 0; r < LEAPQUANT_RANK; ++r) {
      mq_r4 = fmaf(qt_reg[r], s_uk[r], mq_r4);
      yq_r4 = fmaf(qt_reg[r], s_uq[r], yq_r4);
    }

    const float mq = mq_sq + mq_r4 + mq_win;
    const float yq = yq_sq + yq_r4 + yq_win;
    const float u_val = s_scalar[2] * (s_v[row_local] - mq);
    const float dq = fmaf(s_scalar[3], u_val, yq);

    const size_t woff_cur = ((size_t)h * LEAPQUANT_RING_CAP + idx) * HEAD_DIM;
    if (part == 0) {
      s_u_win[idx][row_local] = u_val;
      a.u_buf[woff_cur + vrow] = u_val;
      const size_t o = log_row + h * HEAD_DIM + vrow;
      o_buf[o] = dq;
      z_buf[o] = dq * a.norm_w[vrow] * s_gate[row_local];
    }
    s_G_entry[idx][t] = G_cum_t;
    s_k_win[idx][t] = kn_t;
    if (vt == 0) {
      a.k_buf[woff_cur + t] = kn_t;
      a.g_buf[woff_cur + t] = g_step_t;
      if (!a.commit_inline && a.x_log != nullptr) {
        __half *lx = a.x_log + log_row * QKV;
        lx[c] = xq;
        lx[pl.lc + c] = xk;
      }
    }

    if (m == a.fork_parent && a.branch_start > m) {
      s_fork_G[t] = G_cum_t;
#pragma unroll
      for (int k = 0; k < CONV_HIST; ++k) {
        s_fork_qk[t][k] = lq.s[k];
        s_fork_qk[t][CONV_HIST + k] = lk.s[k];
        if (t < DR_VB) {
          s_fork_v[t][k] = lv.s[k];
        }
      }
    }
    __syncthreads();
  }

  __threadfence();
  __syncthreads();
  if (t == 0) {
    s_last = atomicAdd(&a.counters[h], 1) == DR_VTILES - 1;
  }
  __syncthreads();
  if (!s_last) {
    return;
  }
  __threadfence();
#pragma unroll 1
  for (int m = 0; m < rows; ++m) {
    const size_t idx_out = (size_t)m * pl.lc + c;
    const float o = __ldcg(&o_buf[idx_out]);
    const float ss = group_sum<WARP>(o * o);
    if (lane == 0) {
      s_red[warp] = ss;
    }
    __syncthreads();
    const float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    a.out[idx_out] = __float2half_rn(__ldcg(&z_buf[idx_out]) * rsqrtf(total / HEAD_DIM + a.rms_eps));
    __syncthreads();
  }
  if (a.commit_inline) {
    conv_store(a, 0, c, lq);
    conv_store(a, 1, c, lk);
  }
  if (t == 0) {
    a.counters[h] = 0;
  }
}

__global__ void __launch_bounds__(DR_THREADS) leapquant_verify_kernel(const LeapQuantKdaArgs a) {
  leapquant_verify_body(a);
}

__global__ void __launch_bounds__(DR_THREADS) leapquant_verify_multi_kernel(const LeapQuantVerifyMultiArgs a) {
  const int slot = blockIdx.z;
  const LeapQuantVerifySlotDesc &sl = a.slots[slot];
  if (sl.rows <= 0) {
    return;
  }
  const ProjLayout pl = proj_layout(a.heads);
  LeapQuantKdaArgs sa{};
  sa.proj = a.proj + static_cast<size_t>(sl.row_offset) * a.proj_ld;
  sa.conv_w[0] = a.conv_w[0];
  sa.conv_w[1] = a.conv_w[1];
  sa.conv_w[2] = a.conv_w[2];
  sa.f_b = a.f_b;
  sa.g_b = a.g_b;
  sa.dt_bias = a.dt_bias;
  sa.exp_a = a.exp_a;
  sa.norm_w = a.norm_w;
  sa.conv_state[0] = sl.conv_state[0];
  sa.conv_state[1] = sl.conv_state[1];
  sa.conv_state[2] = sl.conv_state[2];
  sa.state = sl.state;
  sa.scratch = sl.scratch;
  sa.counters = a.counters + static_cast<size_t>(slot) * a.heads;
  sa.out = a.out + static_cast<size_t>(sl.row_offset) * pl.lc;
  sa.k_buf = sl.k_buf;
  sa.u_buf = sl.u_buf;
  sa.g_buf = sl.g_buf;
  sa.x_log = sl.x_log;
  sa.hcnt_dev = sl.hcnt_dev;
  sa.rows = sl.rows;
  sa.heads = a.heads;
  sa.proj_ld = a.proj_ld;
  sa.fork_parent = -1;
  sa.branch_start = 0;
  sa.commit_inline = 0;
  sa.h_start_arg = 0;
  sa.new_hcnt_arg = 0;
  sa.use_host_hcnt = 0;
  sa.lower_bound = a.lower_bound;
  sa.rms_eps = a.rms_eps;
  leapquant_verify_body(sa);
}

__global__ void __launch_bounds__(DR_THREADS) leapquant_commit_conv_kernel(const LeapQuantKdaArgs a) {
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int n = a.accepted ? min(max(*a.accepted, 0), a.rows) : a.rows;
  const size_t lc = (size_t)a.heads * HEAD_DIM;

  if (n > 0) {
    for (int sec = 0; sec < QKV; ++sec) {
      const size_t ch = (size_t)h * HEAD_DIM + tid;
      float *cs = conv_state_ptr(a, sec) + ch * CONV_HIST;
      float next[CONV_HIST];
#pragma unroll
      for (int k = 0; k < CONV_HIST; ++k) {
        const int pos = n + k;
        const int row_p = pos >= CONV_HIST ? (a.path ? a.path[pos - CONV_HIST] : (pos - CONV_HIST)) : 0;
        next[k] = pos < CONV_HIST ? cs[pos] : __half2float(a.x_log[((size_t)row_p * QKV + sec) * lc + ch]);
      }
#pragma unroll
      for (int k = 0; k < CONV_HIST; ++k) {
        cs[k] = next[k];
      }
    }

    // Tree verify can accept a non-contiguous path; compact window slots so [h_start .. h_start + n) is contiguous.
    if (a.path != nullptr) {
      const int h_start = a.h_start_arg;
      float k_tmp[VERIFY_MAX_ROWS];
      float u_tmp[VERIFY_MAX_ROWS];
      float g_tmp[VERIFY_MAX_ROWS];
      for (int m = 0; m < n; ++m) {
        const int src_slot = h_start + a.path[m];
        const size_t woff = ((size_t)h * LEAPQUANT_RING_CAP + src_slot) * HEAD_DIM + tid;
        k_tmp[m] = a.k_buf[woff];
        u_tmp[m] = a.u_buf[woff];
        g_tmp[m] = a.g_buf[woff];
      }
      __syncthreads();
      for (int m = 0; m < n; ++m) {
        const int dst_slot = h_start + m;
        const size_t woff = ((size_t)h * LEAPQUANT_RING_CAP + dst_slot) * HEAD_DIM + tid;
        a.k_buf[woff] = k_tmp[m];
        a.u_buf[woff] = u_tmp[m];
        a.g_buf[woff] = g_tmp[m];
      }
    }
  }

  if (a.use_host_hcnt && h == 0 && tid == 0) {
    *a.hcnt_dev = a.new_hcnt_arg;
  }
}

struct SmemReplay {
  float sk[HEAD_DIM];
  __half uq[LEAPQUANT_RANK][2 * HEAD_DIM];
  float tot_decay[HEAD_DIM];
  float kdec[LEAPQUANT_RING_CAP][HEAD_DIM];
};

struct SmemQuant {
  float Q[LEAPQUANT_RANK][HEAD_DIM];
  float P[LEAPQUANT_RANK][HEAD_DIM];
  float wred[QUANT_WARPS][HEAD_DIM];
  float mgs_red[4];
};

union SmemFlush {
  SmemReplay replay;
  SmemQuant quant;
};

__device__ __forceinline__ void leapquant_load_and_replay_cta(
    const uint8_t *src_head,
    const float *k_buf,
    const float *u_buf,
    const float *g_buf,
    int h,
    int h_count,
    float (&s)[QUANT_COLS_PER_THREAD],
    SmemReplay &sr
) {
  const int tid = threadIdx.x;
  const int v = tid >> 1;
  const int half_col = tid & 1;
  const int k_base = half_col * QUANT_COLS_PER_THREAD;

  const uint32_t *sq_u32 = reinterpret_cast<const uint32_t *>(src_head + LQ_SQ_OFFSET);
  const float *head_sk = reinterpret_cast<const float *>(src_head + LQ_SK_OFFSET);
  const float *head_sv = reinterpret_cast<const float *>(src_head + LQ_SV_OFFSET);
  const __half *head_uq = reinterpret_cast<const __half *>(src_head + LQ_UQ_OFFSET);

  if (tid < HEAD_DIM) {
    sr.sk[tid] = head_sk[tid];
  }
  for (int idx = tid; idx < LEAPQUANT_RANK * (2 * HEAD_DIM); idx += QUANT_THREADS) {
    sr.uq[idx / (2 * HEAD_DIM)][idx % (2 * HEAD_DIM)] = head_uq[idx];
  }
  __syncthreads();

  const float sv_div = head_sv[v] * LEAPQUANT_INV_QMAX;
  float qt[LEAPQUANT_RANK];
#pragma unroll
  for (int r = 0; r < LEAPQUANT_RANK; ++r) {
    qt[r] = __half2float(sr.uq[r][HEAD_DIM + v]);
  }
  const uint32_t *sq_row = sq_u32 + v * (HEAD_DIM / 4) + half_col * QUANT_I8X4_PER_THREAD;
#pragma unroll
  for (int g = 0; g < QUANT_I8X4_PER_THREAD; ++g) {
    const uint32_t xored = sq_row[g] ^ LEAPQUANT_MAGIC_XOR;
    const int k0 = k_base + 4 * g;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int k = k0 + b;
      const float sq_f = leapquant_xored_byte_to_f32(xored, b);
      float r4 = 0.0f;
#pragma unroll
      for (int r = 0; r < LEAPQUANT_RANK; ++r) {
        r4 = fmaf(qt[r], __half2float(sr.uq[r][k]), r4);
      }
      s[4 * g + b] = fmaf(sq_f, sr.sk[k] * sv_div, r4);
    }
  }
  __syncthreads();

  if (h_count <= 0) {
    return;
  }

  if (tid < HEAD_DIM) {
    float g_acc = 0.0f;
    for (int j = 0; j < h_count; ++j) {
      const size_t woff = ((size_t)h * LEAPQUANT_RING_CAP + j) * HEAD_DIM + tid;
      g_acc += g_buf[woff];
      sr.kdec[j][tid] = g_acc;
    }
    const float g_tot = g_acc;
    sr.tot_decay[tid] = __expf(g_tot);
    for (int j = 0; j < h_count; ++j) {
      const size_t woff = ((size_t)h * LEAPQUANT_RING_CAP + j) * HEAD_DIM + tid;
      const float g_entry = sr.kdec[j][tid];
      sr.kdec[j][tid] = k_buf[woff] * __expf(g_tot - g_entry);
    }
  }
  __syncthreads();

#pragma unroll 8
  for (int c = 0; c < QUANT_COLS_PER_THREAD; ++c) {
    s[c] *= sr.tot_decay[k_base + c];
  }
  for (int j = 0; j < h_count; ++j) {
    const float uj = u_buf[((size_t)h * LEAPQUANT_RING_CAP + j) * HEAD_DIM + v];
#pragma unroll 8
    for (int c = 0; c < QUANT_COLS_PER_THREAD; ++c) {
      s[c] = fmaf(uj, sr.kdec[j][k_base + c], s[c]);
    }
  }
  __syncthreads();
}

__device__ __forceinline__ float warp_even_odd_sum(float val) {
#pragma unroll
  for (int off = 16; off >= 2; off >>= 1) {
    val += __shfl_xor_sync(FULL_MASK, val, off);
  }
  return val;
}

__device__ __forceinline__ void mgs_ortho_4x128(float mat[LEAPQUANT_RANK][HEAD_DIM], float red[4], int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  for (int j = 0; j < LEAPQUANT_RANK; ++j) {
    for (int c = 0; c < j; ++c) {
      float prod = tid < HEAD_DIM ? (mat[c][tid] * mat[j][tid]) : 0.0f;
      prod = leapquant_warp_sum(prod);
      if (warp < 4 && lane == 0) {
        red[warp] = prod;
      }
      __syncthreads();
      const float dot = red[0] + red[1] + red[2] + red[3];
      if (tid < HEAD_DIM) {
        mat[j][tid] -= dot * mat[c][tid];
      }
      __syncthreads();
    }
    float sq = 0.0f;
    if (tid < HEAD_DIM) {
      const float val = mat[j][tid];
      sq = val * val;
    }
    sq = leapquant_warp_sum(sq);
    if (warp < 4 && lane == 0) {
      red[warp] = sq;
    }
    __syncthreads();
    const float norm2 = red[0] + red[1] + red[2] + red[3];
    const float inv = norm2 > MGS_NORM2_MIN ? rsqrtf(norm2) : 0.0f;
    if (tid < HEAD_DIM) {
      mat[j][tid] *= inv;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void mat_t_vec4_cta(
    const float (&s)[QUANT_COLS_PER_THREAD],
    const float src_v[LEAPQUANT_RANK][HEAD_DIM],
    float dst_k[LEAPQUANT_RANK][HEAD_DIM],
    float wred[QUANT_WARPS][HEAD_DIM]
) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int v = tid >> 1;
  const int half_col = tid & 1;
  const int k_base = half_col * QUANT_COLS_PER_THREAD;

  for (int r = 0; r < LEAPQUANT_RANK; ++r) {
    const float qv = src_v[r][v];
    for (int c = 0; c < QUANT_COLS_PER_THREAD; ++c) {
      const float ws = warp_even_odd_sum(s[c] * qv);
      if (lane < 2) {
        wred[warp][k_base + c] = ws;
      }
    }
    __syncthreads();
    if (tid < HEAD_DIM) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < QUANT_WARPS; ++w) {
        sum += wred[w][tid];
      }
      dst_k[r][tid] = sum;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void leapquant_quantize_matrix_cta(
    float (&s)[QUANT_COLS_PER_THREAD],
    uint8_t *dst_head,
    SmemQuant &sq
) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int v = tid >> 1;
  const int half_col = tid & 1;
  const int k_base = half_col * QUANT_COLS_PER_THREAD;

  if (tid < HEAD_DIM) {
#pragma unroll
    for (int r = 0; r < LEAPQUANT_RANK; ++r) {
      sq.Q[r][tid] = leapquant_q0_elem(tid, r);
    }
  }
  __syncthreads();

  for (int iter = 0; iter < SUBSPACE_ITERS; ++iter) {
    mat_t_vec4_cta(s, sq.Q, sq.P, sq.wred);
    mgs_ortho_4x128(sq.P, sq.mgs_red, tid);

#pragma unroll
    for (int r = 0; r < LEAPQUANT_RANK; ++r) {
      float acc = 0.0f;
#pragma unroll 8
      for (int c = 0; c < QUANT_COLS_PER_THREAD; ++c) {
        acc = fmaf(s[c], sq.P[r][k_base + c], acc);
      }
      acc += __shfl_xor_sync(FULL_MASK, acc, 1);
      if (half_col == 0) {
        sq.Q[r][v] = acc;
      }
    }
    __syncthreads();
    mgs_ortho_4x128(sq.Q, sq.mgs_red, tid);
  }

  mat_t_vec4_cta(s, sq.Q, sq.P, sq.wred);

  __half *dst_uq = reinterpret_cast<__half *>(dst_head + LQ_UQ_OFFSET);
  if (tid < HEAD_DIM) {
#pragma unroll
    for (int r = 0; r < LEAPQUANT_RANK; ++r) {
      const __half uh = __float2half_rn(fminf(fmaxf(sq.P[r][tid], -FP16_FINITE_MAX), FP16_FINITE_MAX));
      const __half qh = __float2half_rn(fminf(fmaxf(sq.Q[r][tid], -FP16_FINITE_MAX), FP16_FINITE_MAX));
      dst_uq[r * (2 * HEAD_DIM) + tid] = uh;
      dst_uq[r * (2 * HEAD_DIM) + HEAD_DIM + tid] = qh;
      sq.P[r][tid] = __half2float(uh);
      sq.Q[r][tid] = __half2float(qh);
    }
  }
  __syncthreads();

  float qv[LEAPQUANT_RANK];
#pragma unroll
  for (int r = 0; r < LEAPQUANT_RANK; ++r) {
    qv[r] = sq.Q[r][v];
  }
  for (int c = 0; c < QUANT_COLS_PER_THREAD; ++c) {
    const int k = k_base + c;
    float lowrank = 0.0f;
#pragma unroll
    for (int r = 0; r < LEAPQUANT_RANK; ++r) {
      lowrank = fmaf(qv[r], sq.P[r][k], lowrank);
    }
    const float res = s[c] - lowrank;
    s[c] = res;
    const float ws = warp_even_odd_sum(fabsf(res));
    if (lane < 2) {
      sq.wred[warp][k] = ws;
    }
  }
  __syncthreads();

  float *dst_sk = reinterpret_cast<float *>(dst_head + LQ_SK_OFFSET);
  float *dst_sv = reinterpret_cast<float *>(dst_head + LQ_SV_OFFSET);
  if (tid < HEAD_DIM) {
    float col_abs_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < QUANT_WARPS; ++w) {
      col_abs_sum += sq.wred[w][tid];
    }
    const float sk = fmaxf(sqrtf(col_abs_sum * (1.0f / (float)HEAD_DIM)), LEAPQUANT_EPS);
    dst_sk[tid] = sk;
    sq.P[0][tid] = 1.0f / sk;
  }
  __syncthreads();

  float rmax = 0.0f;
#pragma unroll 8
  for (int c = 0; c < QUANT_COLS_PER_THREAD; ++c) {
    const float scaled = s[c] * sq.P[0][k_base + c];
    s[c] = scaled;
    rmax = fmaxf(rmax, fabsf(scaled));
  }
  rmax = fmaxf(rmax, __shfl_xor_sync(FULL_MASK, rmax, 1));
  const float sv = fmaxf(rmax, LEAPQUANT_EPS);
  if (half_col == 0) {
    dst_sv[v] = sv;
  }
  const float row_qscale = LEAPQUANT_QMAX / sv;

  uint32_t *dst_sq = reinterpret_cast<uint32_t *>(dst_head + LQ_SQ_OFFSET) +
                     v * (HEAD_DIM / 4) + half_col * QUANT_I8X4_PER_THREAD;
#pragma unroll
  for (int g = 0; g < QUANT_I8X4_PER_THREAD; ++g) {
    dst_sq[g] = leapquant_f32x4_to_i8x4(
        s[4 * g + 0] * row_qscale,
        s[4 * g + 1] * row_qscale,
        s[4 * g + 2] * row_qscale,
        s[4 * g + 3] * row_qscale
    );
  }
}

__global__ void __launch_bounds__(QUANT_THREADS) leapquant_flush_kernel(const LeapQuantKdaArgs a) {
  const int h = blockIdx.x;
  const int h_new = a.use_host_hcnt
                        ? a.new_hcnt_arg
                        : (*a.hcnt_dev + (a.accepted ? min(max(*a.accepted, 0), a.rows) : a.rows));
  if (h_new <= 0) {
    return;
  }
  const int clamped = min(h_new, LEAPQUANT_RING_CAP);
  __shared__ SmemFlush sm;
  uint8_t *head_ptr = static_cast<uint8_t *>(a.state) + (size_t)h * LQ_HEAD_BYTES;
  float s[QUANT_COLS_PER_THREAD];
  leapquant_load_and_replay_cta(head_ptr, a.k_buf, a.u_buf, a.g_buf, h, clamped, s, sm.replay);
  leapquant_quantize_matrix_cta(s, head_ptr, sm.quant);
}

__global__ void __launch_bounds__(QUANT_THREADS) leapquant_pack_ckpt_kernel(
    const float *src_f32,
    uint8_t *dst_u8
) {
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int v = tid >> 1;
  const int half_col = tid & 1;
  const int k_base = half_col * QUANT_COLS_PER_THREAD;
  const float *src_row = src_f32 + ((size_t)h * HEAD_DIM + v) * HEAD_DIM + k_base;

  float s[QUANT_COLS_PER_THREAD];
#pragma unroll 8
  for (int c = 0; c < QUANT_COLS_PER_THREAD; c += 4) {
    const float4 v4 = ld4(src_row + c);
    s[c + 0] = v4.x;
    s[c + 1] = v4.y;
    s[c + 2] = v4.z;
    s[c + 3] = v4.w;
  }

  __shared__ SmemQuant sq;
  leapquant_quantize_matrix_cta(s, dst_u8 + (size_t)h * LQ_HEAD_BYTES, sq);
}

__global__ void __launch_bounds__(QUANT_THREADS) leapquant_dequantize_kernel(
    const uint8_t *src_u8,
    float *dst_f32,
    const float *k_buf,
    const float *u_buf,
    const float *g_buf,
    const int32_t *hcnt_dev
) {
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int v = tid >> 1;
  const int half_col = tid & 1;
  const int k_base = half_col * QUANT_COLS_PER_THREAD;
  const int h_cnt = hcnt_dev != nullptr ? min(max(*hcnt_dev, 0), LEAPQUANT_RING_CAP) : 0;

  __shared__ SmemReplay sr;
  float s[QUANT_COLS_PER_THREAD];
  leapquant_load_and_replay_cta(
      src_u8 + (size_t)h * LQ_HEAD_BYTES, k_buf, u_buf, g_buf, h, h_cnt, s, sr
  );

  float *dst_row = dst_f32 + ((size_t)h * HEAD_DIM + v) * HEAD_DIM + k_base;
#pragma unroll 8
  for (int c = 0; c < QUANT_COLS_PER_THREAD; c += 4) {
    *reinterpret_cast<float4 *>(dst_row + c) = make_float4(s[c], s[c + 1], s[c + 2], s[c + 3]);
  }
}

constexpr int COMMIT_BATCH_MAX = 64;

struct LeapQuantCommitItem {
  float *conv0;
  float *conv1;
  float *conv2;
  const __half *x_log;
  int32_t *hcnt_dev;
  int32_t rows;
  int32_t new_hcnt;
};

struct LeapQuantCommitBatch {
  LeapQuantCommitItem items[COMMIT_BATCH_MAX];
  int32_t count;
  int32_t heads;
};

struct LeapQuantFlushItem {
  uint8_t *state;
  const float *k_buf;
  const float *u_buf;
  const float *g_buf;
  int32_t new_hcnt;
  int32_t pad;
};

struct LeapQuantFlushBatch {
  LeapQuantFlushItem items[COMMIT_BATCH_MAX];
  int32_t count;
  int32_t heads;
};

__global__ void __launch_bounds__(DR_THREADS) leapquant_commit_conv_batch_kernel(const LeapQuantCommitBatch b) {
  const int idx = blockIdx.x;
  if (idx >= b.count) {
    return;
  }
  const LeapQuantCommitItem it = b.items[idx];
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int n = it.rows;
  const size_t lc = (size_t)b.heads * HEAD_DIM;

  if (n > 0) {
    float *convs[QKV] = {it.conv0, it.conv1, it.conv2};
    for (int sec = 0; sec < QKV; ++sec) {
      const size_t ch = (size_t)h * HEAD_DIM + tid;
      float *cs = convs[sec] + ch * CONV_HIST;
      float next[CONV_HIST];
#pragma unroll
      for (int k = 0; k < CONV_HIST; ++k) {
        const int pos = n + k;
        next[k] = pos < CONV_HIST
                      ? cs[pos]
                      : __half2float(it.x_log[((size_t)(pos - CONV_HIST) * QKV + sec) * lc + ch]);
      }
#pragma unroll
      for (int k = 0; k < CONV_HIST; ++k) {
        cs[k] = next[k];
      }
    }
  }

  if (h == 0 && tid == 0) {
    *it.hcnt_dev = it.new_hcnt;
  }
}

__global__ void __launch_bounds__(QUANT_THREADS) leapquant_flush_batch_kernel(const LeapQuantFlushBatch b) {
  const int h = blockIdx.x;
  const int idx = blockIdx.y;
  if (idx >= b.count) {
    return;
  }
  const LeapQuantFlushItem it = b.items[idx];
  if (it.new_hcnt <= 0) {
    return;
  }
  const int clamped = min(it.new_hcnt, LEAPQUANT_RING_CAP);
  __shared__ SmemFlush sm;
  uint8_t *head_ptr = it.state + (size_t)h * LQ_HEAD_BYTES;
  float s[QUANT_COLS_PER_THREAD];
  leapquant_load_and_replay_cta(head_ptr, it.k_buf, it.u_buf, it.g_buf, h, clamped, s, sm.replay);
  leapquant_quantize_matrix_cta(s, head_ptr, sm.quant);
}

__global__ void __launch_bounds__(DR_THREADS) leapquant_decode_batched_kernel(const LeapQuantKdaArgs a) {
  const int m = blockIdx.z;
  const ProjLayout pl = proj_layout(a.heads);
  const size_t lc = static_cast<size_t>(pl.lc);
  const size_t state_stride_bytes = static_cast<size_t>(a.heads) * STATE_HEAD_F32_BYTES;
  const size_t win_stride_floats = static_cast<size_t>(a.heads) * LEAPQUANT_RING_CAP * HEAD_DIM;

  LeapQuantKdaArgs sa = a;
  sa.proj = a.proj + static_cast<size_t>(m) * a.proj_ld;
  sa.conv_state[0] = a.conv_state[0] + static_cast<size_t>(m) * lc * CONV_HIST;
  sa.conv_state[1] = a.conv_state[1] + static_cast<size_t>(m) * lc * CONV_HIST;
  sa.conv_state[2] = a.conv_state[2] + static_cast<size_t>(m) * lc * CONV_HIST;
  sa.state = static_cast<uint8_t *>(a.state) + static_cast<size_t>(m) * state_stride_bytes;
  sa.scratch = a.scratch + static_cast<size_t>(m) * 2 * lc;
  sa.counters = a.counters + static_cast<size_t>(m) * a.heads;
  sa.out = a.out + static_cast<size_t>(m) * lc;
  sa.k_buf = a.k_buf + static_cast<size_t>(m) * win_stride_floats;
  sa.u_buf = a.u_buf + static_cast<size_t>(m) * win_stride_floats;
  sa.g_buf = a.g_buf + static_cast<size_t>(m) * win_stride_floats;
  sa.x_log = nullptr;
  sa.rows = 1;
  sa.fork_parent = -1;
  sa.branch_start = 0;
  sa.commit_inline = 1;
  sa.use_host_hcnt = 0;
  leapquant_verify_body(sa);
}

__global__ void __launch_bounds__(DR_THREADS) leapquant_decode_ragged_kernel(const LeapQuantRaggedArgs a) {
  const int m = blockIdx.z;
  const RaggedLeapQuantKdaRow r = a.ragged[m];
  const ProjLayout pl = proj_layout(a.heads);
  const size_t lc = static_cast<size_t>(pl.lc);

  LeapQuantKdaArgs sa{};
  sa.proj = a.proj + static_cast<size_t>(m) * a.proj_ld;
  sa.conv_w[0] = a.conv_w[0];
  sa.conv_w[1] = a.conv_w[1];
  sa.conv_w[2] = a.conv_w[2];
  sa.f_b = a.f_b;
  sa.g_b = a.g_b;
  sa.dt_bias = a.dt_bias;
  sa.exp_a = a.exp_a;
  sa.norm_w = a.norm_w;
  sa.conv_state[0] = r.conv_state[0];
  sa.conv_state[1] = r.conv_state[1];
  sa.conv_state[2] = r.conv_state[2];
  sa.state = r.state;
  sa.scratch = a.scratch + static_cast<size_t>(m) * 2 * lc;
  sa.counters = a.counters + static_cast<size_t>(m) * a.heads;
  sa.out = a.out + static_cast<size_t>(m) * lc;
  sa.k_buf = r.k_buf;
  sa.u_buf = r.u_buf;
  sa.g_buf = r.g_buf;
  sa.x_log = nullptr;
  sa.hcnt_dev = r.hcnt_dev;
  sa.rows = 1;
  sa.heads = a.heads;
  sa.proj_ld = a.proj_ld;
  sa.fork_parent = -1;
  sa.branch_start = 0;
  sa.commit_inline = 1;
  sa.use_host_hcnt = 0;
  sa.lower_bound = a.lower_bound;
  sa.rms_eps = a.rms_eps;
  leapquant_verify_body(sa);
}

__global__ void leapquant_inc_hcnt_ragged_kernel(
    const RaggedLeapQuantKdaRow *ragged,
    int32_t batch,
    int32_t delta
) {
  for (int m = blockIdx.x * blockDim.x + threadIdx.x; m < batch; m += blockDim.x * gridDim.x) {
    if (ragged[m].hcnt_dev != nullptr) {
      *(ragged[m].hcnt_dev) += delta;
    }
  }
}

__global__ void __launch_bounds__(QUANT_THREADS) leapquant_flush_batched_kernel(const LeapQuantKdaArgs a) {
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  const int h_new = a.use_host_hcnt
                        ? a.new_hcnt_arg
                        : (*a.hcnt_dev + (a.accepted ? min(max(*a.accepted, 0), a.rows) : a.rows));
  if (h_new <= 0) {
    return;
  }
  const int clamped = min(h_new, LEAPQUANT_RING_CAP);
  __shared__ SmemFlush sm;
  const size_t state_stride_bytes = static_cast<size_t>(a.heads) * STATE_HEAD_F32_BYTES;
  const size_t win_stride_floats = static_cast<size_t>(a.heads) * LEAPQUANT_RING_CAP * HEAD_DIM;
  uint8_t *head_ptr =
      static_cast<uint8_t *>(a.state) + static_cast<size_t>(m) * state_stride_bytes + (size_t)h * LQ_HEAD_BYTES;
  const float *k_buf = a.k_buf + static_cast<size_t>(m) * win_stride_floats;
  const float *u_buf = a.u_buf + static_cast<size_t>(m) * win_stride_floats;
  const float *g_buf = a.g_buf + static_cast<size_t>(m) * win_stride_floats;
  float s[QUANT_COLS_PER_THREAD];
  leapquant_load_and_replay_cta(head_ptr, k_buf, u_buf, g_buf, h, clamped, s, sm.replay);
  leapquant_quantize_matrix_cta(s, head_ptr, sm.quant);
}

__global__ void __launch_bounds__(QUANT_THREADS) leapquant_pack_batched_kernel(
    const float *src_f32,
    uint8_t *dst_u8,
    int32_t heads
) {
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int v = tid >> 1;
  const int half_col = tid & 1;
  const int k_base = half_col * QUANT_COLS_PER_THREAD;
  const size_t mh = static_cast<size_t>(m) * heads + h;
  const float *src_row = src_f32 + (mh * HEAD_DIM + v) * HEAD_DIM + k_base;

  float s[QUANT_COLS_PER_THREAD];
#pragma unroll 8
  for (int c = 0; c < QUANT_COLS_PER_THREAD; c += 4) {
    const float4 v4 = ld4(src_row + c);
    s[c + 0] = v4.x;
    s[c + 1] = v4.y;
    s[c + 2] = v4.z;
    s[c + 3] = v4.w;
  }

  __shared__ SmemQuant sq;
  leapquant_quantize_matrix_cta(s, dst_u8 + mh * LQ_HEAD_BYTES, sq);
}

__global__ void __launch_bounds__(QUANT_THREADS) leapquant_copy_packed_to_state_kernel(
    const uint8_t *src_stage,
    uint8_t *dst_state,
    int32_t heads
) {
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  const size_t mh = static_cast<size_t>(m) * heads + h;
  const size_t state_stride_bytes = static_cast<size_t>(heads) * STATE_HEAD_F32_BYTES;
  const uint4 *src = reinterpret_cast<const uint4 *>(src_stage + mh * LQ_HEAD_BYTES);
  uint4 *dst =
      reinterpret_cast<uint4 *>(dst_state + static_cast<size_t>(m) * state_stride_bytes + (size_t)h * LQ_HEAD_BYTES);
  for (int i = threadIdx.x; i < PACK_COPY_U4_PER_HEAD; i += QUANT_THREADS) {
    dst[i] = src[i];
  }
}

__global__ void __launch_bounds__(QUANT_THREADS) leapquant_copy_state_to_packed_kernel(
    const uint8_t *src_state,
    uint8_t *dst_stage,
    int32_t heads
) {
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  const size_t mh = static_cast<size_t>(m) * heads + h;
  const size_t state_stride_bytes = static_cast<size_t>(heads) * STATE_HEAD_F32_BYTES;
  const uint4 *src = reinterpret_cast<const uint4 *>(
      src_state + static_cast<size_t>(m) * state_stride_bytes + (size_t)h * LQ_HEAD_BYTES
  );
  uint4 *dst = reinterpret_cast<uint4 *>(dst_stage + mh * LQ_HEAD_BYTES);
  for (int i = threadIdx.x; i < PACK_COPY_U4_PER_HEAD; i += QUANT_THREADS) {
    dst[i] = src[i];
  }
}

__global__ void __launch_bounds__(QUANT_THREADS) leapquant_dequantize_batched_kernel(
    const uint8_t *src_stage,
    float *dst_f32,
    const float *k_buf,
    const float *u_buf,
    const float *g_buf,
    const int32_t *hcnt_dev,
    int32_t heads
) {
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int v = tid >> 1;
  const int half_col = tid & 1;
  const int k_base = half_col * QUANT_COLS_PER_THREAD;
  const int h_cnt = hcnt_dev != nullptr ? min(max(*hcnt_dev, 0), LEAPQUANT_RING_CAP) : 0;
  const size_t mh = static_cast<size_t>(m) * heads + h;
  const size_t win_stride_floats = static_cast<size_t>(heads) * LEAPQUANT_RING_CAP * HEAD_DIM;

  __shared__ SmemReplay sr;
  float s[QUANT_COLS_PER_THREAD];
  leapquant_load_and_replay_cta(
      src_stage + mh * LQ_HEAD_BYTES,
      k_buf + static_cast<size_t>(m) * win_stride_floats,
      u_buf + static_cast<size_t>(m) * win_stride_floats,
      g_buf + static_cast<size_t>(m) * win_stride_floats,
      h,
      h_cnt,
      s,
      sr
  );

  float *dst_row = dst_f32 + (mh * HEAD_DIM + v) * HEAD_DIM + k_base;
#pragma unroll 8
  for (int c = 0; c < QUANT_COLS_PER_THREAD; c += 4) {
    *reinterpret_cast<float4 *>(dst_row + c) = make_float4(s[c], s[c + 1], s[c + 2], s[c + 3]);
  }
}

}  // namespace

extern "C" int32_t mistralrs_glm5_kda_leapquant_verify(const LeapQuantKdaArgs *a, cudaStream_t stream) {
  if (a->rows < 1 || a->rows > VERIFY_MAX_ROWS || a->heads < 1) {
    return cudaErrorInvalidValue;
  }
  leapquant_verify_kernel<<<dim3(DR_VTILES, a->heads), DR_THREADS, 0, stream>>>(*a);
  if (a->commit_inline && !a->use_host_hcnt && a->hcnt_dev != nullptr) {
    leapquant_inc_hcnt_kernel<<<1, 1, 0, stream>>>(a->hcnt_dev, a->rows);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_leapquant_verify_multi(const LeapQuantVerifyMultiArgs *a, cudaStream_t stream) {
  if (a->n_slots < 1 || a->n_slots > LEAPQUANT_MAX_MULTI_SLOTS || a->heads < 1) {
    return cudaErrorInvalidValue;
  }
  for (int i = 0; i < a->n_slots; ++i) {
    if (a->slots[i].rows < 1 || a->slots[i].rows > VERIFY_MAX_ROWS) {
      return cudaErrorInvalidValue;
    }
  }
  leapquant_verify_multi_kernel<<<dim3(DR_VTILES, a->heads, a->n_slots), DR_THREADS, 0, stream>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_leapquant_commit_conv(const LeapQuantKdaArgs *a, cudaStream_t stream) {
  if (a->rows < 0 || a->rows > VERIFY_MAX_ROWS || a->heads < 1) {
    return cudaErrorInvalidValue;
  }
  leapquant_commit_conv_kernel<<<dim3(1, a->heads), DR_THREADS, 0, stream>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_leapquant_commit_conv_batch(
    const LeapQuantCommitBatch *b,
    cudaStream_t stream
) {
  if (b->count < 1 || b->count > COMMIT_BATCH_MAX || b->heads < 1) {
    return cudaErrorInvalidValue;
  }
  leapquant_commit_conv_batch_kernel<<<dim3(b->count, b->heads), DR_THREADS, 0, stream>>>(*b);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_leapquant_flush(const LeapQuantKdaArgs *a, cudaStream_t stream) {
  if (a->heads < 1) {
    return cudaErrorInvalidValue;
  }
  leapquant_flush_kernel<<<dim3(a->heads, 1), QUANT_THREADS, 0, stream>>>(*a);
  if (!a->use_host_hcnt && a->hcnt_dev != nullptr) {
    leapquant_set_hcnt_kernel<<<1, 1, 0, stream>>>(a->hcnt_dev, 0);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_leapquant_flush_batch(
    const LeapQuantFlushBatch *b,
    cudaStream_t stream
) {
  if (b->count < 1 || b->count > COMMIT_BATCH_MAX || b->heads < 1) {
    return cudaErrorInvalidValue;
  }
  leapquant_flush_batch_kernel<<<dim3(b->heads, b->count), QUANT_THREADS, 0, stream>>>(*b);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_leapquant_quantize_from_f32(
    const LeapQuantKdaArgs *a,
    cudaStream_t stream
) {
  if (a->heads < 1 || a->scratch == nullptr || a->state == nullptr) {
    return cudaErrorInvalidValue;
  }
  const size_t packed_bytes = (size_t)a->heads * LQ_HEAD_BYTES;
  uint8_t *stage = reinterpret_cast<uint8_t *>(a->scratch);
  leapquant_pack_ckpt_kernel<<<dim3(a->heads, 1), QUANT_THREADS, 0, stream>>>(
      static_cast<const float *>(a->state), stage
  );
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return err;
  }
  err = cudaMemcpyAsync(a->state, stage, packed_bytes, cudaMemcpyDeviceToDevice, stream);
  if (err != cudaSuccess) {
    return err;
  }
  if (a->hcnt_dev != nullptr) {
    leapquant_set_hcnt_kernel<<<1, 1, 0, stream>>>(a->hcnt_dev, 0);
    return cudaGetLastError();
  }
  return cudaSuccess;
}

extern "C" int32_t mistralrs_glm5_kda_leapquant_dequantize_to_f32(
    const LeapQuantKdaArgs *a,
    cudaStream_t stream
) {
  if (a->heads < 1 || a->scratch == nullptr || a->state == nullptr) {
    return cudaErrorInvalidValue;
  }
  const size_t packed_bytes = (size_t)a->heads * LQ_HEAD_BYTES;
  uint8_t *stage = reinterpret_cast<uint8_t *>(a->scratch);
  cudaError_t err = cudaMemcpyAsync(stage, a->state, packed_bytes, cudaMemcpyDeviceToDevice, stream);
  if (err != cudaSuccess) {
    return err;
  }
  leapquant_dequantize_kernel<<<dim3(a->heads, 1), QUANT_THREADS, 0, stream>>>(
      stage,
      static_cast<float *>(a->state),
      a->k_buf,
      a->u_buf,
      a->g_buf,
      a->hcnt_dev
  );
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    return err;
  }
  if (a->hcnt_dev != nullptr) {
    leapquant_set_hcnt_kernel<<<1, 1, 0, stream>>>(a->hcnt_dev, 0);
    return cudaGetLastError();
  }
  return cudaSuccess;
}

extern "C" int32_t mistralrs_glm5_kda_leapquant_pack_ckpt(
    const float *src_f32,
    uint8_t *dst_u8,
    int32_t heads,
    cudaStream_t stream
) {
  if (heads < 1 || src_f32 == nullptr || dst_u8 == nullptr) {
    return cudaErrorInvalidValue;
  }
  leapquant_pack_ckpt_kernel<<<dim3(heads, 1), QUANT_THREADS, 0, stream>>>(src_f32, dst_u8);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_leapquant_unpack_ckpt(
    const uint8_t *src_u8,
    float *dst_f32,
    int32_t heads,
    cudaStream_t stream
) {
  if (heads < 1 || src_u8 == nullptr || dst_f32 == nullptr) {
    return cudaErrorInvalidValue;
  }
  leapquant_dequantize_kernel<<<dim3(heads, 1), QUANT_THREADS, 0, stream>>>(
      src_u8, dst_f32, nullptr, nullptr, nullptr, nullptr
  );
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_leapquant_decode_batched(
    const LeapQuantKdaArgs *a,
    int32_t batch,
    cudaStream_t stream
) {
  if (batch < 1 || a->heads < 1) {
    return cudaErrorInvalidValue;
  }
  const size_t lc = static_cast<size_t>(a->heads) * HEAD_DIM;
  const size_t state_stride_bytes = static_cast<size_t>(a->heads) * STATE_HEAD_F32_BYTES;
  const size_t win_stride_floats = static_cast<size_t>(a->heads) * LEAPQUANT_RING_CAP * HEAD_DIM;
  for (int r0 = 0; r0 < batch; r0 += DECODE_MAX_ROWS) {
    const int c_batch = min(DECODE_MAX_ROWS, batch - r0);
    LeapQuantKdaArgs c = *a;
    c.proj += static_cast<size_t>(r0) * a->proj_ld;
    for (int s = 0; s < QKV; ++s) {
      c.conv_state[s] += static_cast<size_t>(r0) * lc * CONV_HIST;
    }
    c.state = static_cast<uint8_t *>(a->state) + static_cast<size_t>(r0) * state_stride_bytes;
    c.scratch += static_cast<size_t>(r0) * 2 * lc;
    c.out += static_cast<size_t>(r0) * lc;
    c.k_buf += static_cast<size_t>(r0) * win_stride_floats;
    c.u_buf += static_cast<size_t>(r0) * win_stride_floats;
    c.g_buf += static_cast<size_t>(r0) * win_stride_floats;
    leapquant_decode_batched_kernel<<<dim3(DR_VTILES, a->heads, c_batch), DR_THREADS, 0, stream>>>(c);
  }
  if (!a->use_host_hcnt && a->hcnt_dev != nullptr) {
    leapquant_inc_hcnt_kernel<<<1, 1, 0, stream>>>(a->hcnt_dev, 1);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_leapquant_decode_ragged(
    const LeapQuantRaggedArgs *a,
    cudaStream_t stream
) {
  if (a->batch < 1 || a->heads < 1 || a->ragged == nullptr) {
    return cudaErrorInvalidValue;
  }
  const size_t lc = static_cast<size_t>(a->heads) * HEAD_DIM;
  for (int r0 = 0; r0 < a->batch; r0 += DECODE_MAX_ROWS) {
    LeapQuantRaggedArgs c = *a;
    c.batch = min(DECODE_MAX_ROWS, a->batch - r0);
    c.proj += static_cast<size_t>(r0) * a->proj_ld;
    c.ragged = a->ragged + r0;
    c.scratch += static_cast<size_t>(r0) * 2 * lc;
    c.out += static_cast<size_t>(r0) * lc;
    leapquant_decode_ragged_kernel<<<dim3(DR_VTILES, a->heads, c.batch), DR_THREADS, 0, stream>>>(c);
  }
  const int threads = min(a->batch, QUANT_THREADS);
  leapquant_inc_hcnt_ragged_kernel<<<1, threads, 0, stream>>>(a->ragged, a->batch, 1);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_leapquant_flush_batched(
    const LeapQuantKdaArgs *a,
    int32_t batch,
    cudaStream_t stream
) {
  if (batch < 1 || a->heads < 1) {
    return cudaErrorInvalidValue;
  }
  leapquant_flush_batched_kernel<<<dim3(a->heads, batch), QUANT_THREADS, 0, stream>>>(*a);
  if (!a->use_host_hcnt && a->hcnt_dev != nullptr) {
    leapquant_set_hcnt_kernel<<<1, 1, 0, stream>>>(a->hcnt_dev, 0);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_leapquant_quantize_from_f32_batched(
    const LeapQuantKdaArgs *a,
    int32_t batch,
    cudaStream_t stream
) {
  if (batch < 1 || a->heads < 1 || a->scratch == nullptr || a->state == nullptr) {
    return cudaErrorInvalidValue;
  }
  uint8_t *stage = reinterpret_cast<uint8_t *>(a->scratch);
  leapquant_pack_batched_kernel<<<dim3(a->heads, batch), QUANT_THREADS, 0, stream>>>(
      static_cast<const float *>(a->state), stage, a->heads
  );
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return err;
  }
  leapquant_copy_packed_to_state_kernel<<<dim3(a->heads, batch), QUANT_THREADS, 0, stream>>>(
      stage, static_cast<uint8_t *>(a->state), a->heads
  );
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    return err;
  }
  if (a->hcnt_dev != nullptr) {
    leapquant_set_hcnt_kernel<<<1, 1, 0, stream>>>(a->hcnt_dev, 0);
    return cudaGetLastError();
  }
  return cudaSuccess;
}

extern "C" int32_t mistralrs_glm5_kda_leapquant_dequantize_to_f32_batched(
    const LeapQuantKdaArgs *a,
    int32_t batch,
    cudaStream_t stream
) {
  if (batch < 1 || a->heads < 1 || a->scratch == nullptr || a->state == nullptr) {
    return cudaErrorInvalidValue;
  }
  uint8_t *stage = reinterpret_cast<uint8_t *>(a->scratch);
  leapquant_copy_state_to_packed_kernel<<<dim3(a->heads, batch), QUANT_THREADS, 0, stream>>>(
      static_cast<const uint8_t *>(a->state), stage, a->heads
  );
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return err;
  }
  leapquant_dequantize_batched_kernel<<<dim3(a->heads, batch), QUANT_THREADS, 0, stream>>>(
      stage,
      static_cast<float *>(a->state),
      a->k_buf,
      a->u_buf,
      a->g_buf,
      a->hcnt_dev,
      a->heads
  );
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    return err;
  }
  if (a->hcnt_dev != nullptr) {
    leapquant_set_hcnt_kernel<<<1, 1, 0, stream>>>(a->hcnt_dev, 0);
    return cudaGetLastError();
  }
  return cudaSuccess;
}
