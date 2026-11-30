// GLM-5.3 row-exact multi-row kernels on SM70. The KDA recurrence of glm5_kda.cu with every multi-term expression in
// IEEE round-to-nearest intrinsics, which nvcc neither contracts nor reorders in a fast-math build: a token computes
// the same bits in the in-place step of independent sequences and in the logged verify pass of one sequence, for any
// row count. Tiling, projection row layout, log layout and commit follow glm5_kda.cu and glm5_kda_verify.cu.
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
// HEAD_DIM^-0.5, the query scale.
constexpr float Q_SCALE = 0.08838834764831845f;
constexpr int F4 = 4;
constexpr int HALVES_PER_U4 = 8;
static_assert(HEAD_DIM == WARP * F4, "a warp holds one head row as float4");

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
static_assert(DR_KVECS == 4, "pair_sum adds four key vectors");
// Sequences per in-place launch; the per-head completion counters of glm5_kda.cu are sized for the same count.
constexpr int STEP_MAX_ROWS = 64;
constexpr int VERIFY_MAX_ROWS = 16;
constexpr int MAX_MULTI_SLOTS = 8;
constexpr int DR_MIN_BLOCKS = 4;
// Scratch per row: the recurrent output and its gated, weighted copy, LC floats each.
constexpr int SCRATCH_PARTS = 2;

constexpr int CM_THREADS = 256;
constexpr int KEY_F4 = HEAD_DIM / F4;
constexpr int CM_BLOCKS = HEAD_DIM * KEY_F4 / CM_THREADS;
static_assert(CM_BLOCKS * CM_THREADS == HEAD_DIM * KEY_F4, "commit blocks tile a head");
constexpr int COMMIT_BATCH_MAX = 48;

constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2_HI = 0.693145751953125f;
constexpr float LN2_LO = 1.428606765330187e-06f;
constexpr float EXP_MIN_ARG = -87.0f;
constexpr float EXP_MAX_ARG = 88.0f;
constexpr int F32_MANTISSA_BITS = 23;

// One sequence's states when the sequences of a step live apart; mirrored by KdaRowState in v100/glm5_verify_rows.rs.
struct KdaRowState {
  float *conv_state[QKV];
  float *state;
};

// Mirrored by KdaRowsArgs in v100/glm5_verify_rows.rs.
struct KdaRowsArgs {
  const __half *proj;
  const float *conv_w[QKV];
  const __half *f_b;
  const __half *g_b;
  const float *dt_bias;
  const float *exp_a;
  const float *norm_w;
  float *conv_state[QKV];
  float *state;
  const KdaRowState *ragged;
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
  int32_t batch;
  int32_t rows;
  int32_t heads;
  int32_t proj_ld;
  int32_t fork_parent;
  int32_t branch_start;
  float lower_bound;
  float rms_eps;
};

struct KdaRowsSlotDesc {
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

struct KdaRowsMultiArgs {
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
  KdaRowsSlotDesc slots[MAX_MULTI_SLOTS];
};

struct KdaRowsCommitItem {
  float *conv_state[QKV];
  float *state;
  const float *log_decay;
  const float *log_key;
  const float *log_delta;
  const __half *log_x;
  int32_t rows;
  int32_t pad;
};

struct KdaRowsCommitBatchArgs {
  KdaRowsCommitItem items[COMMIT_BATCH_MAX];
  int32_t count;
  int32_t heads;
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

__device__ __forceinline__ float fmul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float fadd(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float fsub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float ffma(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ float fdiv(float a, float b) { return __fdiv_rn(a, b); }
__device__ __forceinline__ float rsqrt_ieee(float v) { return __fdiv_rn(1.0f, __fsqrt_rn(v)); }

__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// exp with the range reduction spelled out, so its bits do not depend on how nvcc folds the fast-math expf.
__device__ __forceinline__ float exp_f32(float x) {
  x = fminf(fmaxf(x, EXP_MIN_ARG), EXP_MAX_ARG);
  const float n = rintf(fmul(x, LOG2E));
  float f = ffma(n, -LN2_HI, x);
  f = ffma(n, -LN2_LO, f);
  const float p = ex2_approx(fmul(f, LOG2E));
  return __int_as_float(__float_as_int(p) + static_cast<int>(n) * (1 << F32_MANTISSA_BITS));
}

__device__ __forceinline__ float sigmoid_f32(float z) { return fdiv(1.0f, fadd(1.0f, exp_f32(-z))); }

__device__ __forceinline__ float silu_f32(float x) { return fdiv(x, fadd(1.0f, exp_f32(-x))); }

__device__ __forceinline__ float round_half(float x) { return __half2float(__float2half_rn(x)); }

__device__ __forceinline__ float log_decay(float g_raw, float bias, float exp_a, float lower_bound) {
  return fmul(lower_bound, sigmoid_f32(fmul(exp_a, fadd(g_raw, bias))));
}

template <int N>
__device__ __forceinline__ float group_sum(float v) {
#pragma unroll
  for (int off = N / 2; off > 0; off >>= 1) {
    v = fadd(v, __shfl_xor_sync(FULL_MASK, v, off));
  }
  return v;
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
  return ffma(a.w, b.w, ffma(a.z, b.z, ffma(a.y, b.y, fmul(a.x, b.x))));
}

__device__ __forceinline__ float4 mul4(float4 a, float4 b) {
  return make_float4(fmul(a.x, b.x), fmul(a.y, b.y), fmul(a.z, b.z), fmul(a.w, b.w));
}

__device__ __forceinline__ float4 fma4(float s, float4 a, float4 b) {
  return make_float4(ffma(s, a.x, b.x), ffma(s, a.y, b.y), ffma(s, a.z, b.z), ffma(s, a.w, b.w));
}

__device__ __forceinline__ float pair_sum(const float (&d)[DR_KVECS]) {
  return fadd(fadd(d[0], d[2]), fadd(d[1], d[3]));
}

__device__ __forceinline__ float4 ld4(const float *p) { return *reinterpret_cast<const float4 *>(p); }

__device__ __forceinline__ float dot8_hh(uint4 w, uint4 x) {
  const __half2 *wh = reinterpret_cast<const __half2 *>(&w);
  const __half2 *xh = reinterpret_cast<const __half2 *>(&x);
  const float2 p0 = __half22float2(wh[0]);
  const float2 q0 = __half22float2(xh[0]);
  float acc = ffma(p0.y, q0.y, fmul(p0.x, q0.x));
#pragma unroll
  for (int i = 1; i < HALVES_PER_U4 / 2; ++i) {
    const float2 p = __half22float2(wh[i]);
    const float2 q = __half22float2(xh[i]);
    acc = ffma(p.x, q.x, acc);
    acc = ffma(p.y, q.y, acc);
  }
  return acc;
}

// One channel's short conv: weights, and the three newest inputs before the next token.
struct ConvLane {
  float w[CONV_TAPS];
  float s[CONV_HIST];
};

__device__ __forceinline__ ConvLane conv_lane(const float *cw, const float *cs) {
  return {{cw[0], cw[1], cw[2], cw[3]}, {cs[0], cs[1], cs[2]}};
}

__device__ __forceinline__ float conv_step(ConvLane &l, float x) {
  const float y = silu_f32(ffma(l.w[3], x, ffma(l.w[2], l.s[2], ffma(l.w[1], l.s[1], fmul(l.w[0], l.s[0])))));
  l.s[0] = l.s[1];
  l.s[1] = l.s[2];
  l.s[2] = x;
  return y;
}

__device__ __forceinline__ void conv_store(float *cs, const ConvLane &l) {
  cs[0] = l.s[0];
  cs[1] = l.s[1];
  cs[2] = l.s[2];
}

struct SeqState {
  float *conv_q;
  float *conv_k;
  float *conv_v;
  float *state;
};

__device__ __forceinline__ SeqState seq_state(const KdaRowsArgs &a, int seq, size_t lc) {
  if (a.ragged != nullptr) {
    const KdaRowState *r = a.ragged + seq;
    return {r->conv_state[0], r->conv_state[1], r->conv_state[2], r->state};
  }
  const size_t conv_off = (size_t)seq * lc * CONV_HIST;
  return {a.conv_state[0] + conv_off, a.conv_state[1] + conv_off, a.conv_state[2] + conv_off,
          a.state + (size_t)seq * lc * HEAD_DIM};
}

// One block per (value tile, head, sequence), 8 lanes per value row, 16 keys each, as kda_decode_kernel.
// LOGGED = false: grid (DR_VTILES, H, batch), one token per sequence, states updated in place.
// LOGGED = true: grid (DR_VTILES, H, 1), `rows` consecutive tokens of one sequence with the recurrent and conv states
// in registers; the live states stay untouched and every row's decays, raw keys, scaled deltas and raw conv inputs are
// logged for kda_rows_commit_kernel. counters[seq * H + h] is zero on entry and on exit.
template <bool LOGGED> struct ForkSmem {
  char unused;
};

template <> struct ForkSmem<true> {
  float4 h[DR_THREADS][DR_KVECS];
  float qk[DR_THREADS][2 * CONV_HIST];
  float v[DR_VB][CONV_HIST];
};

template <bool LOGGED, bool FORK>
__global__ void __launch_bounds__(DR_THREADS, DR_MIN_BLOCKS) kda_rows_kernel(const KdaRowsArgs a) {
  const int vt = blockIdx.x;
  const int h = blockIdx.y;
  const int seq = blockIdx.z;
  const int t = threadIdx.x;
  const int lane = t % WARP;
  const int warp = t / WARP;
  const int heads = a.heads;
  const ProjLayout pl = proj_layout(heads);
  const int c = h * HEAD_DIM + t;
  const int rows = LOGGED ? a.rows : 1;
  const int scratch_rows = LOGGED ? a.rows : a.batch;
  float *o_buf = a.scratch;
  float *z_buf = a.scratch + (size_t)scratch_rows * pl.lc;
  int32_t *counter = a.counters + (size_t)seq * heads + h;

  __shared__ __align__(16) float s_q[HEAD_DIM];
  __shared__ __align__(16) float s_k[HEAD_DIM];
  __shared__ __align__(16) float s_d[HEAD_DIM];
  __shared__ __align__(16) __half s_fa[HEAD_DIM];
  __shared__ __align__(16) __half s_ga[HEAD_DIM];
  __shared__ float s_v[DR_VB];
  __shared__ float s_gate[DR_VB];
  __shared__ float s_scalar[3];
  __shared__ float s_red[DR_WARPS];
  __shared__ bool s_last;
  __shared__ ForkSmem<FORK> s_fork;

  const SeqState st = seq_state(a, seq, pl.lc);
  const int row_local = t / DR_ROW_LANES;
  const int part = t % DR_ROW_LANES;
  float4 *srow =
      reinterpret_cast<float4 *>(st.state + ((size_t)h * HEAD_DIM + vt * DR_VB + row_local) * HEAD_DIM);
  float4 hs[DR_KVECS];
#pragma unroll
  for (int j = 0; j < DR_KVECS; ++j) {
    hs[j] = srow[j * DR_ROW_LANES + part];
  }
  const int lr_sub = t / LR_ROW_LANES;
  const int lr_part = t % LR_ROW_LANES;
  const int cv = h * HEAD_DIM + vt * DR_VB + t;
  ConvLane lq = conv_lane(a.conv_w[0] + (size_t)c * CONV_TAPS, st.conv_q + (size_t)c * CONV_HIST);
  ConvLane lk = conv_lane(a.conv_w[1] + (size_t)c * CONV_TAPS, st.conv_k + (size_t)c * CONV_HIST);
  ConvLane lv = {};
  if (t < DR_VB) {
    lv = conv_lane(a.conv_w[2] + (size_t)cv * CONV_TAPS, st.conv_v + (size_t)cv * CONV_HIST);
  }

  const int32_t fork_parent = (FORK && a.fork_dev != nullptr) ? a.fork_dev[0] : a.fork_parent;
  const int32_t branch_start = (FORK && a.fork_dev != nullptr) ? a.fork_dev[1] : a.branch_start;
  float bias[LR_PASSES];
#pragma unroll
  for (int p = 0; p < LR_PASSES; ++p) {
    bias[p] = __ldg(a.dt_bias + h * HEAD_DIM + p * LR_ROWS_PER_PASS + lr_sub);
  }
  const float exp_a = __ldg(a.exp_a + h);
  const uint4 *s_fa4 = reinterpret_cast<const uint4 *>(s_fa);
  const uint4 *s_ga4 = reinterpret_cast<const uint4 *>(s_ga);

#pragma unroll 1
  for (int r = 0; r < rows; ++r) {
    if constexpr (FORK) {
      if (r == branch_start && fork_parent >= 0) {
        for (int j = 0; j < DR_KVECS; ++j) {
          hs[j] = s_fork.h[t][j];
        }
        for (int k = 0; k < CONV_HIST; ++k) {
          lq.s[k] = s_fork.qk[t][k];
          lk.s[k] = s_fork.qk[t][CONV_HIST + k];
          if (t < DR_VB) {
            lv.s[k] = s_fork.v[t][k];
          }
        }
      }
    }
    const int rr = LOGGED ? r : seq;
    const __half *row = a.proj + (size_t)rr * a.proj_ld;
    const size_t out_row = (size_t)rr * pl.lc;
    if (t < HEAD_DIM / HALVES_PER_U4) {
      reinterpret_cast<uint4 *>(s_fa)[t] = __ldg(reinterpret_cast<const uint4 *>(row + pl.fa) + t);
      reinterpret_cast<uint4 *>(s_ga)[t] = __ldg(reinterpret_cast<const uint4 *>(row + pl.ga) + t);
    }

    const __half xq = row[c];
    const __half xk = row[pl.lc + c];
    s_q[t] = conv_step(lq, __half2float(xq));
    s_k[t] = conv_step(lk, __half2float(xk));
    if (t < DR_VB) {
      const __half xv = row[2 * pl.lc + cv];
      s_v[t] = conv_step(lv, __half2float(xv));
      if constexpr (LOGGED) {
        a.log_x[out_row * QKV + 2 * pl.lc + cv] = xv;
      }
    } else if (t == DR_VB) {
      s_scalar[2] = sigmoid_f32(__half2float(row[pl.beta + h]));
    }
    __syncthreads();
    if (warp < 2) {
      const float4 v = reinterpret_cast<const float4 *>(warp == 0 ? s_q : s_k)[lane];
      const float ss = group_sum<WARP>(dot4(v, v));
      if (lane == 0) {
        const float inv = rsqrt_ieee(fadd(ss, L2_EPS));
        s_scalar[warp] = warp == 0 ? fmul(inv, Q_SCALE) : inv;
      }
    }
#pragma unroll
    for (int p = 0; p < LR_PASSES; ++p) {
      const int fr = h * HEAD_DIM + p * LR_ROWS_PER_PASS + lr_sub;
      const uint4 *wrow = reinterpret_cast<const uint4 *>(a.f_b + (size_t)fr * HEAD_DIM);
      float acc = dot8_hh(__ldg(wrow + lr_part), s_fa4[lr_part]);
#pragma unroll
      for (int v = 1; v < LR_VECS; ++v) {
        const int idx = v * LR_ROW_LANES + lr_part;
        acc = fadd(acc, dot8_hh(__ldg(wrow + idx), s_fa4[idx]));
      }
      acc = group_sum<LR_ROW_LANES>(acc);
      if (lr_part == 0) {
        // f_b / g_b land in f16 in the reference.
        s_d[p * LR_ROWS_PER_PASS + lr_sub] = exp_f32(log_decay(round_half(acc), bias[p], exp_a, a.lower_bound));
      }
    }
    if (t < GATE_THREADS) {
      const uint4 *wrow =
          reinterpret_cast<const uint4 *>(a.g_b + (size_t)(h * HEAD_DIM + vt * DR_VB + lr_sub) * HEAD_DIM);
      float acc = dot8_hh(__ldg(wrow + lr_part), s_ga4[lr_part]);
#pragma unroll
      for (int v = 1; v < LR_VECS; ++v) {
        const int idx = v * LR_ROW_LANES + lr_part;
        acc = fadd(acc, dot8_hh(__ldg(wrow + idx), s_ga4[idx]));
      }
      acc = group_sum<LR_ROW_LANES>(acc);
      if (lr_part == 0) {
        s_gate[lr_sub] = sigmoid_f32(round_half(acc));
      }
    }
    __syncthreads();

    const float q_mul = s_scalar[0];
    const float k_mul = s_scalar[1];
    float4 k4[DR_KVECS];
    float dk[DR_KVECS];
#pragma unroll
    for (int j = 0; j < DR_KVECS; ++j) {
      const int kb = (j * DR_ROW_LANES + part) * F4;
      k4[j] = ld4(&s_k[kb]);
      hs[j] = mul4(hs[j], ld4(&s_d[kb]));
      dk[j] = dot4(hs[j], k4[j]);
    }
    const float dk_sum = fmul(group_sum<DR_ROW_LANES>(pair_sum(dk)), k_mul);
    const float delta_k = fmul(fmul(fsub(s_v[row_local], dk_sum), s_scalar[2]), k_mul);
    float dq[DR_KVECS];
#pragma unroll
    for (int j = 0; j < DR_KVECS; ++j) {
      const int kb = (j * DR_ROW_LANES + part) * F4;
      hs[j] = fma4(delta_k, k4[j], hs[j]);
      dq[j] = dot4(hs[j], ld4(&s_q[kb]));
      if constexpr (!LOGGED) {
        srow[j * DR_ROW_LANES + part] = hs[j];
      }
    }
    const float dq_sum = fmul(group_sum<DR_ROW_LANES>(pair_sum(dq)), q_mul);
    if (part == 0) {
      const int v = vt * DR_VB + row_local;
      const size_t o = out_row + h * HEAD_DIM + v;
      o_buf[o] = dq_sum;
      z_buf[o] = fmul(fmul(dq_sum, a.norm_w[v]), s_gate[row_local]);
      if constexpr (LOGGED) {
        a.log_delta[o] = delta_k;
      }
    }
    if constexpr (LOGGED) {
      if (vt == 0) {
        __half *lx = a.log_x + out_row * QKV;
        lx[c] = xq;
        lx[pl.lc + c] = xk;
        a.log_decay[out_row + c] = s_d[t];
        a.log_key[out_row + c] = s_k[t];
      }
      if constexpr (FORK) {
        if (r == fork_parent && branch_start > r) {
          for (int j = 0; j < DR_KVECS; ++j) {
            s_fork.h[t][j] = hs[j];
          }
          for (int k = 0; k < CONV_HIST; ++k) {
            s_fork.qk[t][k] = lq.s[k];
            s_fork.qk[t][CONV_HIST + k] = lk.s[k];
            if (t < DR_VB) {
              s_fork.v[t][k] = lv.s[k];
            }
          }
        }
      }
      __syncthreads();
    }
  }

  if constexpr (!LOGGED) {
    // Only this block reads these value channels, so their conv states roll right away.
    if (t < DR_VB) {
      conv_store(st.conv_v + (size_t)cv * CONV_HIST, lv);
    }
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
  for (int r = 0; r < rows; ++r) {
    const size_t idx = (size_t)(LOGGED ? r : seq) * pl.lc + c;
    const float o = __ldcg(&o_buf[idx]);
    const float ss = group_sum<WARP>(fmul(o, o));
    if (lane == 0) {
      s_red[warp] = ss;
    }
    __syncthreads();
    float total = s_red[0];
#pragma unroll
    for (int w = 1; w < DR_WARPS; ++w) {
      total = fadd(total, s_red[w]);
    }
    const float rstd = rsqrt_ieee(fadd(fdiv(total, (float)HEAD_DIM), a.rms_eps));
    a.out[idx] = __float2half_rn(fmul(__ldcg(&z_buf[idx]), rstd));
    __syncthreads();
  }
  if constexpr (!LOGGED) {
    // Every other block of this head has read the q / k conv states by now.
    conv_store(st.conv_q + (size_t)c * CONV_HIST, lq);
    conv_store(st.conv_k + (size_t)c * CONV_HIST, lk);
  }
  if (t == 0) {
    *counter = 0;
  }
}

// grid (CM_BLOCKS, H), CM_THREADS threads: the first n logged updates on the live batch-1 state with the arithmetic of
// kda_rows_kernel, and the conv states rolled past the first n inputs. n is *accepted when given, else rows.
__global__ void __launch_bounds__(CM_THREADS) kda_rows_commit_kernel(const KdaRowsArgs a) {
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
    float *cs = (sec == 0 ? a.conv_state[0] : (sec == 1 ? a.conv_state[1] : a.conv_state[2])) + ch * CONV_HIST;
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

__global__ void __launch_bounds__(CM_THREADS) kda_rows_commit_batch_kernel(const KdaRowsCommitBatchArgs a) {
  const int idx = blockIdx.z;
  if (idx >= a.count) {
    return;
  }
  const KdaRowsCommitItem &it = a.items[idx];
  const int n = it.rows;
  if (n <= 0) {
    return;
  }
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int i = blockIdx.x * CM_THREADS + tid;
  const int v = i / KEY_F4;
  const int kb = (i % KEY_F4) * F4;
  const size_t lc = (size_t)a.heads * HEAD_DIM;
  float4 *p = reinterpret_cast<float4 *>(it.state + ((size_t)h * HEAD_DIM + v) * HEAD_DIM + kb);
  float4 s = *p;
#pragma unroll 1
  for (int m = 0; m < n; ++m) {
    const size_t base = (size_t)m * lc + h * HEAD_DIM;
    s = mul4(s, ld4(it.log_decay + base + kb));
    s = fma4(it.log_delta[base + v], ld4(it.log_key + base + kb), s);
  }
  *p = s;
  if (blockIdx.x != 0) {
    return;
  }
  for (int j = tid; j < QKV * HEAD_DIM; j += CM_THREADS) {
    const int sec = j / HEAD_DIM;
    const size_t ch = (size_t)h * HEAD_DIM + j % HEAD_DIM;
    float *cs = it.conv_state[sec] + ch * CONV_HIST;
    float next[CONV_HIST];
#pragma unroll
    for (int k = 0; k < CONV_HIST; ++k) {
      const int pos = n + k;
      next[k] = pos < CONV_HIST ? cs[pos] : __half2float(it.log_x[((size_t)(pos - CONV_HIST) * QKV + sec) * lc + ch]);
    }
#pragma unroll
    for (int k = 0; k < CONV_HIST; ++k) {
      cs[k] = next[k];
    }
  }
}

__global__ void __launch_bounds__(DR_THREADS, DR_MIN_BLOCKS) kda_rows_multi_kernel(const KdaRowsMultiArgs a) {
  const int vt = blockIdx.x;
  const int h = blockIdx.y;
  const int slot = blockIdx.z;
  const int t = threadIdx.x;
  const int lane = t % WARP;
  const int warp = t / WARP;
  const int heads = a.heads;
  const ProjLayout pl = proj_layout(heads);
  const KdaRowsSlotDesc &sl = a.slots[slot];
  const int rows = sl.rows;
  if (rows <= 0) {
    return;
  }
  const int c = h * HEAD_DIM + t;
  float *o_buf = sl.scratch;
  float *z_buf = sl.scratch + (size_t)rows * pl.lc;
  int32_t *counter = a.counters + (size_t)slot * heads + h;

  __shared__ __align__(16) float s_q[HEAD_DIM];
  __shared__ __align__(16) float s_k[HEAD_DIM];
  __shared__ __align__(16) float s_d[HEAD_DIM];
  __shared__ __align__(16) __half s_fa[HEAD_DIM];
  __shared__ __align__(16) __half s_ga[HEAD_DIM];
  __shared__ float s_v[DR_VB];
  __shared__ float s_gate[DR_VB];
  __shared__ float s_scalar[3];
  __shared__ float s_red[DR_WARPS];
  __shared__ bool s_last;

  const int row_local = t / DR_ROW_LANES;
  const int part = t % DR_ROW_LANES;
  float4 *srow =
      reinterpret_cast<float4 *>(sl.state + ((size_t)h * HEAD_DIM + vt * DR_VB + row_local) * HEAD_DIM);
  float4 hs[DR_KVECS];
#pragma unroll
  for (int j = 0; j < DR_KVECS; ++j) {
    hs[j] = srow[j * DR_ROW_LANES + part];
  }
  const int lr_sub = t / LR_ROW_LANES;
  const int lr_part = t % LR_ROW_LANES;
  const int cv = h * HEAD_DIM + vt * DR_VB + t;
  ConvLane lq = conv_lane(a.conv_w[0] + (size_t)c * CONV_TAPS, sl.conv_state[0] + (size_t)c * CONV_HIST);
  ConvLane lk = conv_lane(a.conv_w[1] + (size_t)c * CONV_TAPS, sl.conv_state[1] + (size_t)c * CONV_HIST);
  ConvLane lv = {};
  if (t < DR_VB) {
    lv = conv_lane(a.conv_w[2] + (size_t)cv * CONV_TAPS, sl.conv_state[2] + (size_t)cv * CONV_HIST);
  }

  float bias[LR_PASSES];
#pragma unroll
  for (int p = 0; p < LR_PASSES; ++p) {
    bias[p] = __ldg(a.dt_bias + h * HEAD_DIM + p * LR_ROWS_PER_PASS + lr_sub);
  }
  const float exp_a = __ldg(a.exp_a + h);
  const uint4 *s_fa4 = reinterpret_cast<const uint4 *>(s_fa);
  const uint4 *s_ga4 = reinterpret_cast<const uint4 *>(s_ga);

#pragma unroll 1
  for (int r = 0; r < rows; ++r) {
    const __half *row = a.proj + (size_t)(sl.row_offset + r) * a.proj_ld;
    const size_t log_row = (size_t)r * pl.lc;
    if (t < HEAD_DIM / HALVES_PER_U4) {
      reinterpret_cast<uint4 *>(s_fa)[t] = __ldg(reinterpret_cast<const uint4 *>(row + pl.fa) + t);
      reinterpret_cast<uint4 *>(s_ga)[t] = __ldg(reinterpret_cast<const uint4 *>(row + pl.ga) + t);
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
      s_scalar[2] = sigmoid_f32(__half2float(row[pl.beta + h]));
    }
    __syncthreads();
    if (warp < 2) {
      const float4 v = reinterpret_cast<const float4 *>(warp == 0 ? s_q : s_k)[lane];
      const float ss = group_sum<WARP>(dot4(v, v));
      if (lane == 0) {
        const float inv = rsqrt_ieee(fadd(ss, L2_EPS));
        s_scalar[warp] = warp == 0 ? fmul(inv, Q_SCALE) : inv;
      }
    }
#pragma unroll
    for (int p = 0; p < LR_PASSES; ++p) {
      const int fr = h * HEAD_DIM + p * LR_ROWS_PER_PASS + lr_sub;
      const uint4 *wrow = reinterpret_cast<const uint4 *>(a.f_b + (size_t)fr * HEAD_DIM);
      float acc = dot8_hh(__ldg(wrow + lr_part), s_fa4[lr_part]);
#pragma unroll
      for (int v = 1; v < LR_VECS; ++v) {
        const int idx = v * LR_ROW_LANES + lr_part;
        acc = fadd(acc, dot8_hh(__ldg(wrow + idx), s_fa4[idx]));
      }
      acc = group_sum<LR_ROW_LANES>(acc);
      if (lr_part == 0) {
        s_d[p * LR_ROWS_PER_PASS + lr_sub] = exp_f32(log_decay(round_half(acc), bias[p], exp_a, a.lower_bound));
      }
    }
    if (t < GATE_THREADS) {
      const uint4 *wrow =
          reinterpret_cast<const uint4 *>(a.g_b + (size_t)(h * HEAD_DIM + vt * DR_VB + lr_sub) * HEAD_DIM);
      float acc = dot8_hh(__ldg(wrow + lr_part), s_ga4[lr_part]);
#pragma unroll
      for (int v = 1; v < LR_VECS; ++v) {
        const int idx = v * LR_ROW_LANES + lr_part;
        acc = fadd(acc, dot8_hh(__ldg(wrow + idx), s_ga4[idx]));
      }
      acc = group_sum<LR_ROW_LANES>(acc);
      if (lr_part == 0) {
        s_gate[lr_sub] = sigmoid_f32(round_half(acc));
      }
    }
    __syncthreads();

    const float q_mul = s_scalar[0];
    const float k_mul = s_scalar[1];
    float4 k4[DR_KVECS];
    float dk[DR_KVECS];
#pragma unroll
    for (int j = 0; j < DR_KVECS; ++j) {
      const int kb = (j * DR_ROW_LANES + part) * F4;
      k4[j] = ld4(&s_k[kb]);
      hs[j] = mul4(hs[j], ld4(&s_d[kb]));
      dk[j] = dot4(hs[j], k4[j]);
    }
    const float dk_sum = fmul(group_sum<DR_ROW_LANES>(pair_sum(dk)), k_mul);
    const float delta_k = fmul(fmul(fsub(s_v[row_local], dk_sum), s_scalar[2]), k_mul);
    float dq[DR_KVECS];
#pragma unroll
    for (int j = 0; j < DR_KVECS; ++j) {
      const int kb = (j * DR_ROW_LANES + part) * F4;
      hs[j] = fma4(delta_k, k4[j], hs[j]);
      dq[j] = dot4(hs[j], ld4(&s_q[kb]));
    }
    const float dq_sum = fmul(group_sum<DR_ROW_LANES>(pair_sum(dq)), q_mul);
    if (part == 0) {
      const int v = vt * DR_VB + row_local;
      const size_t o = log_row + h * HEAD_DIM + v;
      o_buf[o] = dq_sum;
      z_buf[o] = fmul(fmul(dq_sum, a.norm_w[v]), s_gate[row_local]);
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
  for (int r = 0; r < rows; ++r) {
    const size_t idx = (size_t)r * pl.lc + c;
    const size_t out_idx = (size_t)(sl.row_offset + r) * pl.lc + c;
    const float o = __ldcg(&o_buf[idx]);
    const float ss = group_sum<WARP>(fmul(o, o));
    if (lane == 0) {
      s_red[warp] = ss;
    }
    __syncthreads();
    float total = s_red[0];
#pragma unroll
    for (int w = 1; w < DR_WARPS; ++w) {
      total = fadd(total, s_red[w]);
    }
    const float rstd = rsqrt_ieee(fadd(fdiv(total, (float)HEAD_DIM), a.rms_eps));
    a.out[out_idx] = __float2half_rn(fmul(__ldcg(&z_buf[idx]), rstd));
    __syncthreads();
  }
  if (t == 0) {
    *counter = 0;
  }
}

}  // namespace

// One token of each of `batch` sequences, states updated in place. The counters must start zeroed; every launch leaves
// them zeroed again.
extern "C" int32_t mistralrs_glm5_kda_rows_step(const KdaRowsArgs *a, cudaStream_t stream) {
  if (a->batch < 1 || a->heads < 1) {
    return cudaErrorInvalidValue;
  }
  const size_t lc = (size_t)a->heads * HEAD_DIM;
  for (int r0 = 0; r0 < a->batch; r0 += STEP_MAX_ROWS) {
    KdaRowsArgs c = *a;
    c.batch = min(STEP_MAX_ROWS, a->batch - r0);
    c.proj += (size_t)r0 * a->proj_ld;
    if (a->ragged != nullptr) {
      c.ragged = a->ragged + r0;
    } else {
      for (int i = 0; i < QKV; ++i) {
        c.conv_state[i] += (size_t)r0 * lc * CONV_HIST;
      }
      c.state += (size_t)r0 * lc * HEAD_DIM;
    }
    c.scratch += (size_t)r0 * SCRATCH_PARTS * lc;
    c.out += (size_t)r0 * lc;
    kda_rows_kernel<false, false><<<dim3(DR_VTILES, a->heads, c.batch), DR_THREADS, 0, stream>>>(c);
  }
  return cudaGetLastError();
}

// `rows` consecutive tokens of one sequence against its batch-1 states, which stay untouched until the commit.
extern "C" int32_t mistralrs_glm5_kda_rows_verify(const KdaRowsArgs *a, cudaStream_t stream) {
  if (a->rows < 1 || a->rows > VERIFY_MAX_ROWS || a->heads < 1 || a->ragged != nullptr) {
    return cudaErrorInvalidValue;
  }
  if (a->fork_dev != nullptr || a->fork_parent >= 0) {
    kda_rows_kernel<true, true><<<dim3(DR_VTILES, a->heads, 1), DR_THREADS, 0, stream>>>(*a);
  } else {
    kda_rows_kernel<true, false><<<dim3(DR_VTILES, a->heads, 1), DR_THREADS, 0, stream>>>(*a);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_rows_commit(const KdaRowsArgs *a, cudaStream_t stream) {
  if (a->rows < 0 || a->rows > VERIFY_MAX_ROWS || a->heads < 1) {
    return cudaErrorInvalidValue;
  }
  kda_rows_commit_kernel<<<dim3(CM_BLOCKS, a->heads), CM_THREADS, 0, stream>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_rows_commit_batch(const KdaRowsCommitBatchArgs *a, cudaStream_t stream) {
  if (a->count < 1 || a->count > COMMIT_BATCH_MAX || a->heads < 1) {
    return cudaErrorInvalidValue;
  }
  for (int i = 0; i < a->count; ++i) {
    if (a->items[i].rows < 0 || a->items[i].rows > VERIFY_MAX_ROWS) {
      return cudaErrorInvalidValue;
    }
  }
  kda_rows_commit_batch_kernel<<<dim3(CM_BLOCKS, a->heads, a->count), CM_THREADS, 0, stream>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_glm5_kda_rows_verify_multi(const KdaRowsMultiArgs *a, cudaStream_t stream) {
  if (a->n_slots < 1 || a->n_slots > MAX_MULTI_SLOTS || a->heads < 1) {
    return cudaErrorInvalidValue;
  }
  for (int i = 0; i < a->n_slots; ++i) {
    if (a->slots[i].rows < 1 || a->slots[i].rows > VERIFY_MAX_ROWS) {
      return cudaErrorInvalidValue;
    }
  }
  kda_rows_multi_kernel<<<dim3(DR_VTILES, a->heads, a->n_slots), DR_THREADS, 0, stream>>>(*a);
  return cudaGetLastError();
}
