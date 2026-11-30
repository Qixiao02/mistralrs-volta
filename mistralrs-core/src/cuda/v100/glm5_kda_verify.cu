// GLM-5.3-Flash KDA verify: R consecutive tokens of one sequence on one conv + recurrent state, with per token the
// arithmetic of kda_decode_kernel in glm5_kda.cu (so rows and states are bit-equal to R decode launches). The pass
// leaves the live state untouched and logs per row the key decays, the raw keys, the scaled deltas and the raw q / k / v
// conv inputs; commit replays the first n rank-1 updates (S = S * d; S += delta k^T) in one state pass.
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int HEAD_DIM = 128;
constexpr int CONV_TAPS = 4;
constexpr int CONV_HIST = CONV_TAPS - 1;
constexpr int QKV = 3;
constexpr int WARP = 32;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr float L2_EPS = 1e-6f;
constexpr int F4 = 4;
constexpr int HALVES_PER_U4 = 8;
static_assert(HEAD_DIM == WARP * F4, "a warp holds one head row as float4");

// The decode kernel's tiling, kept identical so every per-token reduction runs in the same order.
constexpr int DR_THREADS = HEAD_DIM;
constexpr int DR_WARPS = DR_THREADS / WARP;
constexpr int DR_ROW_LANES = 8;
constexpr int DR_VB = DR_THREADS / DR_ROW_LANES;
constexpr int DR_VTILES = HEAD_DIM / DR_VB;
constexpr int DR_KVECS = HEAD_DIM / (DR_ROW_LANES * F4);
constexpr int LR_ROW_LANES = 4;
constexpr int LR_ROWS_PER_PASS = DR_THREADS / LR_ROW_LANES;
constexpr int LR_PASSES = HEAD_DIM / LR_ROWS_PER_PASS;
constexpr int LR_VECS = HEAD_DIM / (LR_ROW_LANES * HALVES_PER_U4);
constexpr int GATE_THREADS = DR_VB * LR_ROW_LANES;
static_assert(GATE_THREADS % WARP == 0, "gate rows fill whole warps");
constexpr int VERIFY_MAX_ROWS = 16;
constexpr int MAX_MULTI_SLOTS = 8;

constexpr int CM_THREADS = 256;
constexpr int KEY_F4 = HEAD_DIM / F4;
constexpr int CM_BLOCKS = HEAD_DIM * KEY_F4 / CM_THREADS;
static_assert(CM_BLOCKS * CM_THREADS == HEAD_DIM * KEY_F4, "commit blocks tile a head");

struct VerifyArgs {
  const __half *proj;
  const float *conv_w[QKV];
  const __half *f_b;
  const __half *g_b;
  const float *dt_bias;
  const float *exp_a;
  const float *norm_w;
  float *conv_state[QKV];
  float *state;
  float *scratch;
  int32_t *counters;
  __half *out;
  float *log_decay;
  float *log_key;
  float *log_delta;
  __half *log_x;
  const int32_t *accepted;
  const int32_t *path;
  const int32_t *fork_dev;
  int32_t rows;
  int32_t heads;
  int32_t proj_ld;
  int32_t fork_parent;
  int32_t branch_start;
  float lower_bound;
  float rms_eps;
};

struct VerifySlotDesc {
  float *conv_state[QKV];
  float *state;
  float *scratch;
  float *log_decay;
  float *log_key;
  float *log_delta;
  __half *log_x;
  int32_t row_offset;
  int32_t rows;
};

struct VerifyMultiArgs {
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
  VerifySlotDesc slots[MAX_MULTI_SLOTS];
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

__device__ __forceinline__ float *conv_state(const VerifyArgs &a, int sec) {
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

__device__ __forceinline__ float4 mul4(float4 a, float4 b) {
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__device__ __forceinline__ float4 fma4(float s, float4 a, float4 b) {
  return make_float4(fmaf(s, a.x, b.x), fmaf(s, a.y, b.y), fmaf(s, a.z, b.z), fmaf(s, a.w, b.w));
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

// One channel's short conv: weights, the three newest inputs before this token.
struct ConvLane {
  float w[CONV_TAPS];
  float s[CONV_HIST];
};

__device__ __forceinline__ ConvLane conv_lane(const VerifyArgs &a, int sec, int c) {
  const float *cw = (sec == 0 ? a.conv_w[0] : (sec == 1 ? a.conv_w[1] : a.conv_w[2])) + (size_t)c * CONV_TAPS;
  const float *cs = conv_state(a, sec) + (size_t)c * CONV_HIST;
  return {{cw[0], cw[1], cw[2], cw[3]}, {cs[0], cs[1], cs[2]}};
}

__device__ __forceinline__ float conv_step(ConvLane &l, float x) {
  const float y = silu_f(l.w[0] * l.s[0] + l.w[1] * l.s[1] + l.w[2] * l.s[2] + l.w[3] * x);
  l.s[0] = l.s[1];
  l.s[1] = l.s[2];
  l.s[2] = x;
  return y;
}

// grid (DR_VTILES, H), DR_THREADS threads; counters[h] zero on entry and on exit. Scratch is o then z, [R][LC] each.
__global__ void __launch_bounds__(DR_THREADS) kda_verify_kernel(const VerifyArgs a) {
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
  __shared__ __align__(16) float s_d[HEAD_DIM];
  __shared__ float s_v[DR_VB];
  __shared__ float s_gate[DR_VB];
  __shared__ float s_scalar[3];
  __shared__ float s_red[DR_WARPS];
  __shared__ bool s_last;
  __shared__ float4 s_fork_h[DR_THREADS][DR_KVECS];
  __shared__ float s_fork_qk[DR_THREADS][2 * CONV_HIST];
  __shared__ float s_fork_v[DR_VB][CONV_HIST];

  const int row_local = t / DR_ROW_LANES;
  const int part = t % DR_ROW_LANES;
  const int vrow = vt * DR_VB + row_local;
  const float4 *srow = reinterpret_cast<const float4 *>(a.state + ((size_t)h * HEAD_DIM + vrow) * HEAD_DIM);
  float4 hs[DR_KVECS];
#pragma unroll
  for (int j = 0; j < DR_KVECS; ++j) {
    hs[j] = srow[j * DR_ROW_LANES + part];
  }
  const int lr_sub = t / LR_ROW_LANES;
  const int lr_part = t % LR_ROW_LANES;
  const int cv = h * HEAD_DIM + vt * DR_VB + t;
  ConvLane lq = conv_lane(a, 0, c);
  ConvLane lk = conv_lane(a, 1, c);
  ConvLane lv = conv_lane(a, 2, t < DR_VB ? cv : c);

  const int32_t fork_parent = a.fork_dev != nullptr ? a.fork_dev[0] : a.fork_parent;
  const int32_t branch_start = a.fork_dev != nullptr ? a.fork_dev[1] : a.branch_start;

  // The body follows kda_decode_kernel statement by statement so nvcc forms the same reductions.
#pragma unroll 1
  for (int m = 0; m < rows; ++m) {
    if (m == branch_start && fork_parent >= 0) {
      for (int j = 0; j < DR_KVECS; ++j) {
        hs[j] = s_fork_h[t][j];
      }
      for (int k = 0; k < CONV_HIST; ++k) {
        lq.s[k] = s_fork_qk[t][k];
        lk.s[k] = s_fork_qk[t][CONV_HIST + k];
        if (t < DR_VB) {
          lv.s[k] = s_fork_v[t][k];
        }
      }
    }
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
      a.log_x[log_row * QKV + 2 * pl.lc + cv] = xv;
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
    }
    const float dq = group_sum<DR_ROW_LANES>(dq_even + dq_odd) * q_mul;
    if (part == 0) {
      const int v = vt * DR_VB + row_local;
      const size_t o = log_row + h * HEAD_DIM + v;
      o_buf[o] = dq;
      z_buf[o] = dq * a.norm_w[v] * s_gate[row_local];
      a.log_delta[o] = delta_k;
    }
    if (vt == 0) {
      __half *lx = a.log_x + log_row * QKV;
      lx[c] = xq;
      lx[pl.lc + c] = xk;
      a.log_decay[log_row + c] = s_d[t];
      a.log_key[log_row + c] = s_k[t];
    }
    if (m == fork_parent && branch_start > m) {
      for (int j = 0; j < DR_KVECS; ++j) {
        s_fork_h[t][j] = hs[j];
      }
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
    const size_t idx = (size_t)m * pl.lc + c;
    const float o = __ldcg(&o_buf[idx]);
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
    a.out[idx] = __float2half_rn(__ldcg(&z_buf[idx]) * rsqrtf(total / HEAD_DIM + a.rms_eps));
    __syncthreads();
  }
  if (t == 0) {
    a.counters[h] = 0;
  }
}

__global__ void __launch_bounds__(DR_THREADS) kda_verify_multi_kernel(const VerifyMultiArgs a) {
  const int vt = blockIdx.x;
  const int h = blockIdx.y;
  const int slot = blockIdx.z;
  const int t = threadIdx.x;
  const int lane = t % WARP;
  const int warp = t / WARP;
  const ProjLayout pl = proj_layout(a.heads);
  const VerifySlotDesc &sl = a.slots[slot];
  const int rows = sl.rows;
  if (rows <= 0) {
    return;
  }
  const int c = h * HEAD_DIM + t;
  float *o_buf = sl.scratch;
  float *z_buf = sl.scratch + (size_t)rows * pl.lc;
  int32_t *counter = a.counters + (size_t)slot * a.heads + h;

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
  const int vrow = vt * DR_VB + row_local;
  const float4 *srow = reinterpret_cast<const float4 *>(sl.state + ((size_t)h * HEAD_DIM + vrow) * HEAD_DIM);
  float4 hs[DR_KVECS];
#pragma unroll
  for (int j = 0; j < DR_KVECS; ++j) {
    hs[j] = srow[j * DR_ROW_LANES + part];
  }
  const int lr_sub = t / LR_ROW_LANES;
  const int lr_part = t % LR_ROW_LANES;
  const int cv = h * HEAD_DIM + vt * DR_VB + t;
  const int cv_sel = t < DR_VB ? cv : c;
  const float *cw0 = a.conv_w[0] + (size_t)c * CONV_TAPS;
  const float *cw1 = a.conv_w[1] + (size_t)c * CONV_TAPS;
  const float *cw2 = a.conv_w[2] + (size_t)cv_sel * CONV_TAPS;
  const float *cs0 = sl.conv_state[0] + (size_t)c * CONV_HIST;
  const float *cs1 = sl.conv_state[1] + (size_t)c * CONV_HIST;
  const float *cs2 = sl.conv_state[2] + (size_t)cv_sel * CONV_HIST;
  ConvLane lq = {{cw0[0], cw0[1], cw0[2], cw0[3]}, {cs0[0], cs0[1], cs0[2]}};
  ConvLane lk = {{cw1[0], cw1[1], cw1[2], cw1[3]}, {cs1[0], cs1[1], cs1[2]}};
  ConvLane lv = {{cw2[0], cw2[1], cw2[2], cw2[3]}, {cs2[0], cs2[1], cs2[2]}};

#pragma unroll 1
  for (int m = 0; m < rows; ++m) {
    const __half *row = a.proj + (size_t)(sl.row_offset + m) * a.proj_ld;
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
      sl.log_x[log_row * QKV + 2 * pl.lc + cv] = xv;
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
    }
    const float dq = group_sum<DR_ROW_LANES>(dq_even + dq_odd) * q_mul;
    if (part == 0) {
      const int v = vt * DR_VB + row_local;
      const size_t o = log_row + h * HEAD_DIM + v;
      o_buf[o] = dq;
      z_buf[o] = dq * a.norm_w[v] * s_gate[row_local];
      sl.log_delta[o] = delta_k;
    }
    if (vt == 0) {
      __half *lx = sl.log_x + log_row * QKV;
      lx[c] = xq;
      lx[pl.lc + c] = xk;
      sl.log_decay[log_row + c] = s_d[t];
      sl.log_key[log_row + c] = s_k[t];
    }
    __syncthreads();
  }

  __threadfence();
  __syncthreads();
  if (t == 0) {
    s_last = atomicAdd(counter, 1) == DR_VTILES - 1;
  }
  __syncthreads();
  if (!s_last) {
    return;
  }
  __threadfence();
#pragma unroll 1
  for (int m = 0; m < rows; ++m) {
    const size_t idx = (size_t)m * pl.lc + c;
    const size_t out_idx = (size_t)(sl.row_offset + m) * pl.lc + c;
    const float o = __ldcg(&o_buf[idx]);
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
    a.out[out_idx] = __float2half_rn(__ldcg(&z_buf[idx]) * rsqrtf(total / HEAD_DIM + a.rms_eps));
    __syncthreads();
  }
  if (t == 0) {
    *counter = 0;
  }
}

// grid (CM_BLOCKS, H), CM_THREADS threads: the first n logged updates on the live state, and the conv states rolled
// past the first n inputs. n is *accepted when given, else rows.
__global__ void __launch_bounds__(CM_THREADS) kda_verify_commit_kernel(const VerifyArgs a) {
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int i = blockIdx.x * CM_THREADS + tid;
  const int v = i / KEY_F4;
  const int kb = (i % KEY_F4) * F4;
  const int n = a.accepted ? min(max(*a.accepted, 0), a.rows) : a.rows;
  const size_t lc = (size_t)a.heads * HEAD_DIM;
  float4 *p = reinterpret_cast<float4 *>(a.state + ((size_t)h * HEAD_DIM + v) * HEAD_DIM + kb);
  float4 s = *p;
#pragma unroll 1
  for (int m = 0; m < n; ++m) {
    const int row_m = a.path ? a.path[m] : m;
    const size_t base = (size_t)row_m * lc + h * HEAD_DIM;
    s = mul4(s, ld4(a.log_decay + base + kb));
    s = fma4(a.log_delta[base + v], ld4(a.log_key + base + kb), s);
  }
  *p = s;
  if (blockIdx.x != 0) {
    return;
  }
  for (int j = tid; j < QKV * HEAD_DIM; j += CM_THREADS) {
    const int sec = j / HEAD_DIM;
    const size_t ch = (size_t)h * HEAD_DIM + j % HEAD_DIM;
    float *cs = conv_state(a, sec) + ch * CONV_HIST;
    float next[CONV_HIST];
#pragma unroll
    for (int k = 0; k < CONV_HIST; ++k) {
      const int pos = n + k;
      const int row_p = pos >= CONV_HIST ? (a.path ? a.path[pos - CONV_HIST] : (pos - CONV_HIST)) : 0;
      next[k] = pos < CONV_HIST ? cs[pos] : __half2float(a.log_x[((size_t)row_p * QKV + sec) * lc + ch]);
    }
#pragma unroll
    for (int k = 0; k < CONV_HIST; ++k) {
      cs[k] = next[k];
    }
  }
}

}  // namespace

// The counters must start zeroed; every launch leaves them zeroed again.
extern "C" int32_t mistralrs_glm5_kda_verify(const VerifyArgs *a, cudaStream_t stream) {
  if (a->rows < 1 || a->rows > VERIFY_MAX_ROWS || a->heads < 1) {
    return cudaErrorInvalidValue;
  }
  kda_verify_kernel<<<dim3(DR_VTILES, a->heads), DR_THREADS, 0, stream>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_verify_commit(const VerifyArgs *a, cudaStream_t stream) {
  if (a->rows < 0 || a->rows > VERIFY_MAX_ROWS || a->heads < 1) {
    return cudaErrorInvalidValue;
  }
  kda_verify_commit_kernel<<<dim3(CM_BLOCKS, a->heads), CM_THREADS, 0, stream>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_verify_multi(const VerifyMultiArgs *a, cudaStream_t stream) {
  if (a->n_slots < 1 || a->n_slots > MAX_MULTI_SLOTS || a->heads < 1) {
    return cudaErrorInvalidValue;
  }
  for (int i = 0; i < a->n_slots; ++i) {
    if (a->slots[i].rows < 1 || a->slots[i].rows > VERIFY_MAX_ROWS) {
      return cudaErrorInvalidValue;
    }
  }
  kda_verify_multi_kernel<<<dim3(DR_VTILES, a->heads, a->n_slots), DR_THREADS, 0, stream>>>(*a);
  return cudaGetLastError();
}
