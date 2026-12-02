#include "leapquant_common.cuh"
#include <cmath>
#include <cuda_bf16.h>

static constexpr int LQ_K = 128;
static constexpr int LQ_V = 128;
static constexpr int LQ_ITERS = 2;
static constexpr int LQ_FAST_VERIFY_ROWS = 8;
static constexpr int LQ_MAX_VERIFY_ROWS = 16;
static constexpr int LQ_MAX_CONV_WIDTH = 4;
static constexpr int LQ_THREADS = 256;
static constexpr int LQ_WARPS = LQ_THREADS / 32;
static constexpr int LQ_RING_TILE = 8;
static constexpr int LQ_HEAD_STRIDE_F32 = 16384;
static constexpr int LQ_SK_OFFSET_BYTES = 16384;
static constexpr int LQ_SV_OFFSET_BYTES = 16896;
static constexpr int LQ_UQ_OFFSET_BYTES = 17408;
static constexpr float LQ_L2_EPS = 1.0e-6f;
static constexpr float LQ_MGS_EPS = 1.0e-24f;
static constexpr float LQ_INV_SQRT_K = 0.08838834764831845f;
static constexpr float LQ_INV_V = 1.0f / 128.0f;
static constexpr float LQ_SOFTPLUS_THRESHOLD = 20.0f;
static constexpr int LQ_DTYPE_F16 = 0;

template <typename T>
__device__ __forceinline__ float lq_to_f32(T x);

template <>
__device__ __forceinline__ float lq_to_f32<__half>(__half x) {
    return __half2float(x);
}

template <>
__device__ __forceinline__ float lq_to_f32<__nv_bfloat16>(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

template <typename T>
__device__ __forceinline__ T lq_from_f32(float x);

template <>
__device__ __forceinline__ __half lq_from_f32<__half>(float x) {
    return __float2half_rn(x);
}

template <>
__device__ __forceinline__ __nv_bfloat16 lq_from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float lq_silu(float x) {
    if (x >= 0.0f) {
        return x / (1.0f + expf(-x));
    }
    const float ex = expf(x);
    return (x * ex) / (1.0f + ex);
}

__device__ __forceinline__ float lq_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    const float ex = expf(x);
    return ex / (1.0f + ex);
}

__device__ __forceinline__ float lq_softplus(float x) {
    if (x > LQ_SOFTPLUS_THRESHOLD) {
        return x;
    }
    if (x > 0.0f) {
        return x + log1pf(expf(-x));
    }
    return log1pf(expf(x));
}

__device__ __forceinline__ float lq_gate_act(float z, int sigmoid_gate) {
    return sigmoid_gate != 0 ? lq_sigmoid(z) : lq_silu(z);
}

__device__ __forceinline__ float lq_row8_sum(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    return val;
}

__device__ __forceinline__ float lq_row8_max(float val) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 4));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 2));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 1));
    return val;
}

__device__ __forceinline__ bool lq_is_duplicate_slot(
    const int32_t *__restrict__ slot_indices,
    int idx,
    int32_t slot
) {
    for (int prev = 0; prev < idx; ++prev) {
        if (slot_indices[prev] == slot) {
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ uint8_t *lq_head_base(
    float *recurrent_state,
    int32_t slot,
    int hv,
    int num_v_heads
) {
    const size_t head_idx =
        static_cast<size_t>(slot) * static_cast<size_t>(num_v_heads) + static_cast<size_t>(hv);
    return reinterpret_cast<uint8_t *>(recurrent_state) +
           head_idx * (static_cast<size_t>(LQ_HEAD_STRIDE_F32) * sizeof(float));
}

__device__ __forceinline__ const uint8_t *lq_head_base_const(
    const float *recurrent_state,
    int32_t slot,
    int hv,
    int num_v_heads
) {
    const size_t head_idx =
        static_cast<size_t>(slot) * static_cast<size_t>(num_v_heads) + static_cast<size_t>(hv);
    return reinterpret_cast<const uint8_t *>(recurrent_state) +
           head_idx * (static_cast<size_t>(LQ_HEAD_STRIDE_F32) * sizeof(float));
}

__device__ __forceinline__ void lq_unpack_i8x16_to_f32(uint4 packed, float out[16]) {
    half2 lo;
    half2 hi;

    leapquant_i8x4_to_half2x2(packed.x, lo, hi);
    float2 f0 = __half22float2(lo);
    float2 f1 = __half22float2(hi);
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;

    leapquant_i8x4_to_half2x2(packed.y, lo, hi);
    f0 = __half22float2(lo);
    f1 = __half22float2(hi);
    out[4] = f0.x;
    out[5] = f0.y;
    out[6] = f1.x;
    out[7] = f1.y;

    leapquant_i8x4_to_half2x2(packed.z, lo, hi);
    f0 = __half22float2(lo);
    f1 = __half22float2(hi);
    out[8] = f0.x;
    out[9] = f0.y;
    out[10] = f1.x;
    out[11] = f1.y;

    leapquant_i8x4_to_half2x2(packed.w, lo, hi);
    f0 = __half22float2(lo);
    f1 = __half22float2(hi);
    out[12] = f0.x;
    out[13] = f0.y;
    out[14] = f1.x;
    out[15] = f1.y;
}

template <typename T>
__global__ void lq_conv_verify_kernel(
    const T *__restrict__ x,
    const T *__restrict__ weight,
    const T *__restrict__ conv_state,
    T *__restrict__ conv_x_log,
    T *__restrict__ convolved_out,
    const int32_t *__restrict__ slot_indices,
    int batch_size,
    int rows,
    int conv_dim,
    int conv_width,
    int64_t x_stride_b,
    int64_t x_stride_s
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (ch >= conv_dim || b >= batch_size) {
        return;
    }

    const int32_t slot = slot_indices[b];
    if (slot < 0) {
        for (int t = 0; t < rows; ++t) {
            convolved_out[(static_cast<size_t>(b) * rows + t) * conv_dim + ch] = lq_from_f32<T>(0.0f);
        }
        return;
    }

    float w[LQ_MAX_CONV_WIDTH] = {0.0f, 0.0f, 0.0f, 0.0f};
    float taps[LQ_MAX_CONV_WIDTH] = {0.0f, 0.0f, 0.0f, 0.0f};
    const T *state_ch =
        conv_state + (static_cast<size_t>(slot) * conv_dim + ch) * static_cast<size_t>(conv_width);
    const T *weight_ch = weight + static_cast<size_t>(ch) * static_cast<size_t>(conv_width);
    for (int i = 0; i < conv_width; ++i) {
        w[i] = lq_to_f32(weight_ch[i]);
        taps[i] = lq_to_f32(state_ch[i]);
    }

    const bool write_log = !lq_is_duplicate_slot(slot_indices, b, slot);
    for (int t = 0; t < rows; ++t) {
        const T x_raw = x[static_cast<size_t>(b) * x_stride_b + static_cast<size_t>(t) * x_stride_s + ch];
        if (write_log) {
            conv_x_log[(static_cast<size_t>(slot) * LQ_MAX_VERIFY_ROWS + t) * conv_dim + ch] = x_raw;
        }
        for (int i = 0; i + 1 < conv_width; ++i) {
            taps[i] = taps[i + 1];
        }
        taps[conv_width - 1] = lq_to_f32(x_raw);

        float acc = 0.0f;
        for (int i = 0; i < conv_width; ++i) {
            acc = fmaf(taps[i], w[i], acc);
        }
        convolved_out[(static_cast<size_t>(b) * rows + t) * conv_dim + ch] =
            lq_from_f32<T>(lq_silu(acc));
    }
}

template <typename T>
__global__ void lq_conv_decode_kernel(
    const T *__restrict__ x,
    const T *__restrict__ weight,
    T *__restrict__ conv_state,
    T *__restrict__ convolved_out,
    const int32_t *__restrict__ slot_indices,
    int batch_size,
    int conv_dim,
    int conv_width,
    int64_t x_stride_b
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (ch >= conv_dim || b >= batch_size) {
        return;
    }

    const int32_t slot = slot_indices[b];
    if (slot < 0) {
        convolved_out[static_cast<size_t>(b) * conv_dim + ch] = lq_from_f32<T>(0.0f);
        return;
    }

    T *state_ch =
        conv_state + (static_cast<size_t>(slot) * conv_dim + ch) * static_cast<size_t>(conv_width);
    const T *weight_ch = weight + static_cast<size_t>(ch) * static_cast<size_t>(conv_width);
    const T x_raw = x[static_cast<size_t>(b) * x_stride_b + ch];

    float acc = 0.0f;
    T next_state[LQ_MAX_CONV_WIDTH];
    for (int i = 0; i + 1 < conv_width; ++i) {
        const T s_val = state_ch[i + 1];
        next_state[i] = s_val;
        acc = fmaf(lq_to_f32(s_val), lq_to_f32(weight_ch[i]), acc);
    }
    next_state[conv_width - 1] = x_raw;
    acc = fmaf(lq_to_f32(x_raw), lq_to_f32(weight_ch[conv_width - 1]), acc);

    if (!lq_is_duplicate_slot(slot_indices, b, slot)) {
        for (int i = 0; i < conv_width; ++i) {
            state_ch[i] = next_state[i];
        }
    }
    convolved_out[static_cast<size_t>(b) * conv_dim + ch] = lq_from_f32<T>(lq_silu(acc));
}

template <typename T, int MAX_ROWS>
__global__ void __launch_bounds__(LQ_THREADS) lq_recurrence_step_kernel(
    const T *__restrict__ convolved_qkv,
    const T *__restrict__ b_gate,
    const T *__restrict__ a_gate,
    const float *__restrict__ a_log,
    const float *__restrict__ dt_bias,
    const T *__restrict__ z_gate,
    const T *__restrict__ norm_weight,
    const float *__restrict__ recurrent_state,
    __half *__restrict__ k_buf,
    float *__restrict__ u_buf,
    float *__restrict__ g_buf,
    const int32_t *__restrict__ hcnt,
    const int32_t *__restrict__ slot_indices,
    T *__restrict__ out,
    int batch_size,
    int rows,
    int num_k_heads,
    int num_v_heads,
    int tiled_v_heads,
    int sigmoid_gate,
    float rms_eps,
    int64_t b_stride_b,
    int64_t b_stride_s,
    int64_t a_stride_b,
    int64_t a_stride_s,
    int64_t z_stride_b,
    int64_t z_stride_s
) {
    const int hv = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    if (hv >= num_v_heads || b >= batch_size) {
        return;
    }

    const int key_dim = num_k_heads * LQ_K;
    const int value_dim = num_v_heads * LQ_V;
    const int conv_dim = 2 * key_dim + value_dim;
    const int32_t slot = slot_indices[b];
    if (slot < 0) {
        if (tid < LQ_V) {
            for (int t = 0; t < rows; ++t) {
                out[(static_cast<size_t>(b) * rows + t) * value_dim + hv * LQ_V + tid] =
                    lq_from_f32<T>(0.0f);
            }
        }
        return;
    }

    __shared__ float sh_q[MAX_ROWS][LQ_K];
    __shared__ float sh_k_new[MAX_ROWS][LQ_K];
    __shared__ float sh_s0_k[MAX_ROWS][LQ_V];
    __shared__ float sh_s0_q[MAX_ROWS][LQ_V];
    __shared__ float sh_U[LEAPQUANT_RANK][LQ_K];
    __shared__ float sh_Q[LEAPQUANT_RANK][LQ_V];
    __shared__ float sh_sk[LQ_K];
    __shared__ float sh_sv[LQ_V];
    __shared__ float sh_uk[MAX_ROWS][LEAPQUANT_RANK];
    __shared__ float sh_uq[MAX_ROWS][LEAPQUANT_RANK];
    __shared__ float sh_c_hist[MAX_ROWS][LEAPQUANT_RING_CAP];
    __shared__ float sh_d_hist[MAX_ROWS][LEAPQUANT_RING_CAP];
    __shared__ float sh_c_new[MAX_ROWS][MAX_ROWS];
    __shared__ float sh_d_new[MAX_ROWS][MAX_ROWS];
    __shared__ float sh_g_hist[LEAPQUANT_RING_CAP];
    __shared__ float sh_g_new[MAX_ROWS];
    __shared__ float sh_beta[MAX_ROWS];
    __shared__ float sh_base_decay[MAX_ROWS];
    __shared__ float sh_rms[MAX_ROWS][4];
    static_assert(
        sizeof(sh_q) + sizeof(sh_k_new) + sizeof(sh_s0_k) + sizeof(sh_s0_q) +
            sizeof(sh_U) + sizeof(sh_Q) + sizeof(sh_sk) + sizeof(sh_sv) +
            sizeof(sh_uk) + sizeof(sh_uq) + sizeof(sh_c_hist) + sizeof(sh_d_hist) +
            sizeof(sh_c_new) + sizeof(sh_d_new) + sizeof(sh_g_hist) + sizeof(sh_g_new) +
            sizeof(sh_beta) + sizeof(sh_base_decay) + sizeof(sh_rms) <= 48 * 1024,
        "lq_recurrence_step_kernel shared memory exceeds SM70 48 KiB static limit"
    );

    int h = hcnt[slot];
    if (h < 0) {
        h = 0;
    }
    if (h + rows > LEAPQUANT_RING_CAP) {
        h = LEAPQUANT_RING_CAP - rows;
    }

    const int v_per_k = num_v_heads / num_k_heads;
    const int hk = tiled_v_heads != 0 ? (hv % num_k_heads) : (hv / v_per_k);
    const bool is_hk_owner =
        tiled_v_heads != 0 ? (hv < num_k_heads) : ((hv % v_per_k) == 0);
    const bool write_ring = !lq_is_duplicate_slot(slot_indices, b, slot);

    const uint8_t *base = lq_head_base_const(recurrent_state, slot, hv, num_v_heads);
    const int8_t *sq_ptr = reinterpret_cast<const int8_t *>(base);
    const float *sk_ptr = reinterpret_cast<const float *>(base + LQ_SK_OFFSET_BYTES);
    const float *sv_ptr = reinterpret_cast<const float *>(base + LQ_SV_OFFSET_BYTES);
    const __half *uq_ptr = reinterpret_cast<const __half *>(base + LQ_UQ_OFFSET_BYTES);

    __half *k_buf_hk = k_buf +
        (static_cast<size_t>(slot) * num_k_heads + hk) * (LEAPQUANT_RING_CAP * LQ_K);
    float *u_buf_hv = u_buf +
        (static_cast<size_t>(slot) * num_v_heads + hv) * (LEAPQUANT_RING_CAP * LQ_V);
    float *g_buf_hv = g_buf +
        (static_cast<size_t>(slot) * num_v_heads + hv) * LEAPQUANT_RING_CAP;

    if (tid < LQ_K) {
        sh_sk[tid] = sk_ptr[tid];
        sh_sv[tid] = sv_ptr[tid];
    }
    for (int idx = tid; idx < LEAPQUANT_RANK * 256; idx += LQ_THREADS) {
        const int r = idx >> 8;
        const int col = idx & 255;
        const float val = __half2float(uq_ptr[idx]);
        if (col < LQ_K) {
            sh_U[r][col] = val;
        } else {
            sh_Q[r][col - LQ_K] = val;
        }
    }
    if (tid < h) {
        sh_g_hist[tid] = g_buf_hv[tid];
    }
    if (tid < rows) {
        const float a_val =
            lq_to_f32(a_gate[static_cast<size_t>(b) * a_stride_b + static_cast<size_t>(tid) * a_stride_s + hv]) +
            dt_bias[hv];
        const float b_val =
            lq_to_f32(b_gate[static_cast<size_t>(b) * b_stride_b + static_cast<size_t>(tid) * b_stride_s + hv]);
        const float g_val = -expf(a_log[hv]) * lq_softplus(a_val);
        sh_g_new[tid] = g_val;
        sh_beta[tid] = lq_sigmoid(b_val);
        if (write_ring) {
            g_buf_hv[h + tid] = g_val;
        }
    }

    float q_raw_reg[MAX_ROWS];
    float k_raw_reg[MAX_ROWS];
    if (tid < LQ_K) {
        const int lane = tid & 31;
        const int warp_id = tid >> 5;
        for (int t = 0; t < rows; ++t) {
            const T *row_ptr = convolved_qkv + (static_cast<size_t>(b) * rows + t) * conv_dim;
            const float qr = lq_to_f32(row_ptr[hk * LQ_K + tid]);
            const float kr = lq_to_f32(row_ptr[key_dim + hk * LQ_K + tid]);
            q_raw_reg[t] = qr;
            k_raw_reg[t] = kr;
            const float q_wsum = leapquant_warp_sum(qr * qr);
            const float k_wsum = leapquant_warp_sum(kr * kr);
            if (lane == 0) {
                sh_s0_q[t][warp_id] = q_wsum;
                sh_s0_k[t][warp_id] = k_wsum;
            }
        }
    }
    __syncthreads();

    if (tid < LQ_K) {
        for (int t = 0; t < rows; ++t) {
            const float q_sum =
                sh_s0_q[t][0] + sh_s0_q[t][1] + sh_s0_q[t][2] + sh_s0_q[t][3];
            const float k_sum =
                sh_s0_k[t][0] + sh_s0_k[t][1] + sh_s0_k[t][2] + sh_s0_k[t][3];
            const float q_hat = q_raw_reg[t] * rsqrtf(q_sum + LQ_L2_EPS) * LQ_INV_SQRT_K;
            const __half k_half = __float2half_rn(k_raw_reg[t] * rsqrtf(k_sum + LQ_L2_EPS));
            sh_q[t][tid] = q_hat;
            sh_k_new[t][tid] = __half2float(k_half);
            if (write_ring && is_hk_owner) {
                k_buf_hk[(h + t) * LQ_K + tid] = k_half;
            }
        }
    }
    if (tid == 0) {
        float hist_total = 0.0f;
        for (int j = 0; j < h; ++j) {
            hist_total += sh_g_hist[j];
        }
        float new_prefix = 0.0f;
        for (int t = 0; t < rows; ++t) {
            new_prefix += sh_g_new[t];
            sh_base_decay[t] = expf(hist_total + new_prefix);
        }
    }
    __syncthreads();

    // Stream packed S0 once across all t = 0..rows-1.
    const int k_grp = tid & 7;
    const int v_grp = tid >> 3;
    const int k_base = k_grp * 16;

    float sk_reg[16];
    #pragma unroll
    for (int dk = 0; dk < 16; ++dk) {
        sk_reg[dk] = sh_sk[k_base + dk];
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int v = v_grp + m * 32;
        const uint4 packed = *reinterpret_cast<const uint4 *>(sq_ptr + v * LQ_K + k_base);
        float sq_scaled[16];
        lq_unpack_i8x16_to_f32(packed, sq_scaled);
        #pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            sq_scaled[dk] *= sk_reg[dk];
        }

        const float sv_v = sh_sv[v];
        for (int t = 0; t < rows; ++t) {
            float acc_k = 0.0f;
            float acc_q = 0.0f;
            #pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                const int k_idx = k_base + dk;
                acc_k = fmaf(sq_scaled[dk], sh_k_new[t][k_idx], acc_k);
                acc_q = fmaf(sq_scaled[dk], sh_q[t][k_idx], acc_q);
            }
            acc_k = lq_row8_sum(acc_k);
            acc_q = lq_row8_sum(acc_q);
            if (k_grp == 0) {
                sh_s0_k[t][v] = sv_v * acc_k;
                sh_s0_q[t][v] = sv_v * acc_q;
            }
        }
    }

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    for (int t = warp_id; t < rows; t += LQ_WARPS) {
        #pragma unroll
        for (int r = 0; r < LEAPQUANT_RANK; ++r) {
            float acc_uk = 0.0f;
            float acc_uq = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int k_idx = lane + c * 32;
                const float u_val = sh_U[r][k_idx];
                acc_uk = fmaf(u_val, sh_k_new[t][k_idx], acc_uk);
                acc_uq = fmaf(u_val, sh_q[t][k_idx], acc_uq);
            }
            acc_uk = leapquant_warp_sum(acc_uk);
            acc_uq = leapquant_warp_sum(acc_uq);
            if (lane == 0) {
                sh_uk[t][r] = acc_uk;
                sh_uq[t][r] = acc_uq;
            }
        }
    }

    for (int j = warp_id; j < h; j += LQ_WARPS) {
        float kj_reg[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            kj_reg[c] = __half2float(k_buf_hk[j * LQ_K + lane + c * 32]);
        }
        float suffix_hist = 0.0f;
        for (int m = j + 1; m < h; ++m) {
            suffix_hist += sh_g_hist[m];
        }
        float new_prefix = 0.0f;
        for (int t = 0; t < rows; ++t) {
            new_prefix += sh_g_new[t];
            const float decay_jt = expf(suffix_hist + new_prefix);
            float dot_kk = 0.0f;
            float dot_kq = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int k_idx = lane + c * 32;
                dot_kk = fmaf(kj_reg[c], sh_k_new[t][k_idx], dot_kk);
                dot_kq = fmaf(kj_reg[c], sh_q[t][k_idx], dot_kq);
            }
            dot_kk = leapquant_warp_sum(dot_kk);
            dot_kq = leapquant_warp_sum(dot_kq);
            if (lane == 0) {
                sh_c_hist[t][j] = decay_jt * dot_kk;
                sh_d_hist[t][j] = decay_jt * dot_kq;
            }
        }
    }

    for (int t = warp_id; t < rows; t += LQ_WARPS) {
        for (int tau = 0; tau <= t; ++tau) {
            float seg_g = 0.0f;
            for (int s = tau + 1; s <= t; ++s) {
                seg_g += sh_g_new[s];
            }
            const float decay_tt = expf(seg_g);
            float dot_kk = 0.0f;
            float dot_kq = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int k_idx = lane + c * 32;
                const float k_tau = sh_k_new[tau][k_idx];
                dot_kk = fmaf(k_tau, sh_k_new[t][k_idx], dot_kk);
                dot_kq = fmaf(k_tau, sh_q[t][k_idx], dot_kq);
            }
            dot_kk = leapquant_warp_sum(dot_kk);
            dot_kq = leapquant_warp_sum(dot_kq);
            if (lane == 0) {
                sh_c_new[t][tau] = decay_tt * dot_kk;
                sh_d_new[t][tau] = decay_tt * dot_kq;
            }
        }
    }
    __syncthreads();

    float o_reg[MAX_ROWS];
    if (tid < LQ_V) {
        float hist_k[MAX_ROWS];
        float hist_q[MAX_ROWS];
        for (int t = 0; t < rows; ++t) {
            hist_k[t] = 0.0f;
            hist_q[t] = 0.0f;
        }
        for (int j = 0; j < h; ++j) {
            const float uj = u_buf_hv[j * LQ_V + tid];
            for (int t = 0; t < rows; ++t) {
                hist_k[t] = fmaf(sh_c_hist[t][j], uj, hist_k[t]);
                hist_q[t] = fmaf(sh_d_hist[t][j], uj, hist_q[t]);
            }
        }

        const float q0 = sh_Q[0][tid];
        const float q1 = sh_Q[1][tid];
        const float q2 = sh_Q[2][tid];
        const float q3 = sh_Q[3][tid];

        float u_new[MAX_ROWS];
        for (int t = 0; t < rows; ++t) {
            const float comp_k =
                q0 * sh_uk[t][0] + q1 * sh_uk[t][1] + q2 * sh_uk[t][2] + q3 * sh_uk[t][3];
            const float comp_q =
                q0 * sh_uq[t][0] + q1 * sh_uq[t][1] + q2 * sh_uq[t][2] + q3 * sh_uq[t][3];
            const float bdecay = sh_base_decay[t];

            float m_v = fmaf(bdecay, sh_s0_k[t][tid] + comp_k, hist_k[t]);
            for (int tau = 0; tau < t; ++tau) {
                m_v = fmaf(sh_c_new[t][tau], u_new[tau], m_v);
            }

            const float v_val = lq_to_f32(
                convolved_qkv[(static_cast<size_t>(b) * rows + t) * conv_dim + 2 * key_dim + hv * LQ_V + tid]
            );
            const float u_tv = sh_beta[t] * (v_val - m_v);
            u_new[t] = u_tv;
            if (write_ring) {
                u_buf_hv[(h + t) * LQ_V + tid] = u_tv;
            }

            float o_v = fmaf(bdecay, sh_s0_q[t][tid] + comp_q, hist_q[t]);
            for (int tau = 0; tau <= t; ++tau) {
                o_v = fmaf(sh_d_new[t][tau], u_new[tau], o_v);
            }
            o_reg[t] = o_v;

            const float sq_wsum = leapquant_warp_sum(o_v * o_v);
            if (lane == 0) {
                sh_rms[t][warp_id] = sq_wsum;
            }
        }
    }
    __syncthreads();

    if (tid < LQ_V) {
        const float w_val = lq_to_f32(norm_weight[tid]);
        for (int t = 0; t < rows; ++t) {
            const float rms_sum =
                sh_rms[t][0] + sh_rms[t][1] + sh_rms[t][2] + sh_rms[t][3];
            const float inv_rms = rsqrtf(rms_sum * LQ_INV_V + rms_eps);
            const float z_val = lq_to_f32(
                z_gate[static_cast<size_t>(b) * z_stride_b + static_cast<size_t>(t) * z_stride_s + hv * LQ_V + tid]
            );
            const float y_val = o_reg[t] * inv_rms * w_val * lq_gate_act(z_val, sigmoid_gate);
            out[(static_cast<size_t>(b) * rows + t) * value_dim + hv * LQ_V + tid] =
                lq_from_f32<T>(y_val);
        }
    }
}

struct LqQuantWorkspace {
    union {
        float warp_col[LQ_WARPS][LEAPQUANT_RANK][LQ_K];
        float tile[32][LQ_K + 1];
        struct {
            float k_tile[LQ_RING_TILE][LQ_K];
            float u_tile[LQ_RING_TILE][LQ_V];
        } ring;
    } u;
    float Q[LEAPQUANT_RANK][LQ_V];
    float V[LEAPQUANT_RANK][LQ_K];
    float vec[LQ_K];
    float ring_decay[LEAPQUANT_RING_CAP];
    float red[LQ_WARPS];
    float base_decay;
};

__device__ __forceinline__ float lq_block_dot128(
    int tid,
    const float *a,
    const float *b,
    float *sh_red
) {
    if (tid < LQ_K) {
        const float prod = a[tid] * b[tid];
        const float wsum = leapquant_warp_sum(prod);
        if ((tid & 31) == 0) {
            sh_red[tid >> 5] = wsum;
        }
    }
    __syncthreads();
    const float total = sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3];
    __syncthreads();
    return total;
}

__device__ __forceinline__ void lq_mgs_orthonormalize4x128(
    int tid,
    float mat[LEAPQUANT_RANK][LQ_K],
    float *sh_red
) {
    for (int r = 0; r < LEAPQUANT_RANK; ++r) {
        for (int j = 0; j < r; ++j) {
            const float dot = lq_block_dot128(tid, mat[j], mat[r], sh_red);
            if (tid < LQ_K) {
                mat[r][tid] -= dot * mat[j][tid];
            }
            __syncthreads();
        }
        const float n2 = lq_block_dot128(tid, mat[r], mat[r], sh_red);
        const float inv_n = rsqrtf(n2 + LQ_MGS_EPS);
        if (tid < LQ_K) {
            mat[r][tid] *= inv_n;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void lq_project_st_q(
    int tid,
    const float s[4][16],
    const float sh_Q[LEAPQUANT_RANK][LQ_V],
    float sh_out_V[LEAPQUANT_RANK][LQ_K],
    float sh_warp_col[LQ_WARPS][LEAPQUANT_RANK][LQ_K]
) {
    const int k_grp = tid & 7;
    const int v_grp = tid >> 3;
    const int k_base = k_grp * 16;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float q_reg[LEAPQUANT_RANK][4];
    #pragma unroll
    for (int r = 0; r < LEAPQUANT_RANK; ++r) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            q_reg[r][m] = sh_Q[r][v_grp + m * 32];
        }
    }

    #pragma unroll
    for (int dk = 0; dk < 16; ++dk) {
        const int k_idx = k_base + dk;
        #pragma unroll
        for (int r = 0; r < LEAPQUANT_RANK; ++r) {
            float acc =
                s[0][dk] * q_reg[r][0] +
                s[1][dk] * q_reg[r][1] +
                s[2][dk] * q_reg[r][2] +
                s[3][dk] * q_reg[r][3];
            acc += __shfl_xor_sync(0xffffffffu, acc, 16);
            acc += __shfl_xor_sync(0xffffffffu, acc, 8);
            if (lane < 8) {
                sh_warp_col[warp_id][r][k_idx] = acc;
            }
        }
    }
    __syncthreads();

    if (tid < LQ_K) {
        #pragma unroll
        for (int r = 0; r < LEAPQUANT_RANK; ++r) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < LQ_WARPS; ++w) {
                sum += sh_warp_col[w][r][tid];
            }
            sh_out_V[r][tid] = sum;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void lq_project_s_v(
    int tid,
    const float s[4][16],
    const float sh_V[LEAPQUANT_RANK][LQ_K],
    float sh_out_Q[LEAPQUANT_RANK][LQ_V]
) {
    const int k_grp = tid & 7;
    const int v_grp = tid >> 3;
    const int k_base = k_grp * 16;

    float v_reg[LEAPQUANT_RANK][16];
    #pragma unroll
    for (int r = 0; r < LEAPQUANT_RANK; ++r) {
        #pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            v_reg[r][dk] = sh_V[r][k_base + dk];
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int v = v_grp + m * 32;
        #pragma unroll
        for (int r = 0; r < LEAPQUANT_RANK; ++r) {
            float acc = 0.0f;
            #pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                acc = fmaf(s[m][dk], v_reg[r][dk], acc);
            }
            acc = lq_row8_sum(acc);
            if (k_grp == 0) {
                sh_out_Q[r][v] = acc;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void lq_reconstruct_to_regs(
    int tid,
    const uint8_t *base,
    const __half *k_buf_hk,
    const float *u_buf_hv,
    const float *g_buf_hv,
    int h,
    float s[4][16],
    LqQuantWorkspace &ws
) {
    const int8_t *sq_ptr = reinterpret_cast<const int8_t *>(base);
    const float *sk_ptr = reinterpret_cast<const float *>(base + LQ_SK_OFFSET_BYTES);
    const float *sv_ptr = reinterpret_cast<const float *>(base + LQ_SV_OFFSET_BYTES);
    const __half *uq_ptr = reinterpret_cast<const __half *>(base + LQ_UQ_OFFSET_BYTES);

    if (tid < LQ_K) {
        ws.vec[tid] = sk_ptr[tid];
    }
    for (int idx = tid; idx < LEAPQUANT_RANK * 256; idx += LQ_THREADS) {
        const int r = idx >> 8;
        const int col = idx & 255;
        const float val = __half2float(uq_ptr[idx]);
        if (col < LQ_K) {
            ws.V[r][col] = val;
        } else {
            ws.Q[r][col - LQ_K] = val;
        }
    }
    if (tid == 0) {
        float suffix = 0.0f;
        for (int j = h - 1; j >= 0; j -= 1) {
            ws.ring_decay[j] = expf(suffix);
            suffix += g_buf_hv[j];
        }
        ws.base_decay = expf(suffix);
    }
    __syncthreads();

    const int k_grp = tid & 7;
    const int v_grp = tid >> 3;
    const int k_base = k_grp * 16;
    const float bdecay = ws.base_decay;

    float sk_reg[16];
    #pragma unroll
    for (int dk = 0; dk < 16; ++dk) {
        sk_reg[dk] = ws.vec[k_base + dk];
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int v = v_grp + m * 32;
        const float sv_scaled = sv_ptr[v] * bdecay;
        const float q0 = ws.Q[0][v] * bdecay;
        const float q1 = ws.Q[1][v] * bdecay;
        const float q2 = ws.Q[2][v] * bdecay;
        const float q3 = ws.Q[3][v] * bdecay;

        const uint4 packed = *reinterpret_cast<const uint4 *>(sq_ptr + v * LQ_K + k_base);
        const uint32_t x0 = packed.x ^ LEAPQUANT_MAGIC_XOR;
        const uint32_t x1 = packed.y ^ LEAPQUANT_MAGIC_XOR;
        const uint32_t x2 = packed.z ^ LEAPQUANT_MAGIC_XOR;
        const uint32_t x3 = packed.w ^ LEAPQUANT_MAGIC_XOR;

        #pragma unroll
        for (int b_idx = 0; b_idx < 4; ++b_idx) {
            s[m][0 + b_idx] = leapquant_xored_byte_to_f32(x0, b_idx) * sv_scaled * sk_reg[0 + b_idx];
            s[m][4 + b_idx] = leapquant_xored_byte_to_f32(x1, b_idx) * sv_scaled * sk_reg[4 + b_idx];
            s[m][8 + b_idx] = leapquant_xored_byte_to_f32(x2, b_idx) * sv_scaled * sk_reg[8 + b_idx];
            s[m][12 + b_idx] = leapquant_xored_byte_to_f32(x3, b_idx) * sv_scaled * sk_reg[12 + b_idx];
        }

        #pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            const int k_idx = k_base + dk;
            s[m][dk] +=
                q0 * ws.V[0][k_idx] +
                q1 * ws.V[1][k_idx] +
                q2 * ws.V[2][k_idx] +
                q3 * ws.V[3][k_idx];
        }
    }
    __syncthreads();

    for (int tile_base = 0; tile_base < h; tile_base += LQ_RING_TILE) {
        const int tile_len = (h - tile_base < LQ_RING_TILE) ? (h - tile_base) : LQ_RING_TILE;
        for (int idx = tid; idx < tile_len * LQ_K; idx += LQ_THREADS) {
            const int t_local = idx >> 7;
            const int d = idx & 127;
            const int j = tile_base + t_local;
            ws.u.ring.k_tile[t_local][d] = __half2float(k_buf_hk[j * LQ_K + d]);
            ws.u.ring.u_tile[t_local][d] = ws.ring_decay[j] * u_buf_hv[j * LQ_V + d];
        }
        __syncthreads();

        for (int t_local = 0; t_local < tile_len; ++t_local) {
            float kj_reg[16];
            #pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                kj_reg[dk] = ws.u.ring.k_tile[t_local][k_base + dk];
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float uj = ws.u.ring.u_tile[t_local][v_grp + m * 32];
                #pragma unroll
                for (int dk = 0; dk < 16; ++dk) {
                    s[m][dk] = fmaf(uj, kj_reg[dk], s[m][dk]);
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void lq_quantize_from_regs(
    int tid,
    uint8_t *base,
    float s[4][16],
    LqQuantWorkspace &ws
) {
    int8_t *sq_ptr = reinterpret_cast<int8_t *>(base);
    float *sk_ptr = reinterpret_cast<float *>(base + LQ_SK_OFFSET_BYTES);
    float *sv_ptr = reinterpret_cast<float *>(base + LQ_SV_OFFSET_BYTES);
    __half *uq_ptr = reinterpret_cast<__half *>(base + LQ_UQ_OFFSET_BYTES);

    if (tid < LQ_V) {
        #pragma unroll
        for (int r = 0; r < LEAPQUANT_RANK; ++r) {
            ws.Q[r][tid] = leapquant_q0_elem(tid, r);
        }
    }
    __syncthreads();
    lq_mgs_orthonormalize4x128(tid, ws.Q, ws.red);

    for (int it = 0; it < LQ_ITERS; ++it) {
        lq_project_st_q(tid, s, ws.Q, ws.V, ws.u.warp_col);
        lq_mgs_orthonormalize4x128(tid, ws.V, ws.red);
        lq_project_s_v(tid, s, ws.V, ws.Q);
        lq_mgs_orthonormalize4x128(tid, ws.Q, ws.red);
    }

    lq_project_st_q(tid, s, ws.Q, ws.V, ws.u.warp_col);

    // Round compensator factors through FP16 before residual subtraction so Sq absorbs FP16 error.
    if (tid < LQ_K) {
        #pragma unroll
        for (int r = 0; r < LEAPQUANT_RANK; ++r) {
            const __half uh = __float2half_rn(ws.V[r][tid]);
            const __half qh = __float2half_rn(ws.Q[r][tid]);
            uq_ptr[r * 256 + tid] = uh;
            uq_ptr[r * 256 + LQ_K + tid] = qh;
            ws.V[r][tid] = __half2float(uh);
            ws.Q[r][tid] = __half2float(qh);
        }
    }
    __syncthreads();

    const int k_grp = tid & 7;
    const int v_grp = tid >> 3;
    const int k_base = k_grp * 16;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float u_reg[LEAPQUANT_RANK][16];
    #pragma unroll
    for (int r = 0; r < LEAPQUANT_RANK; ++r) {
        #pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            u_reg[r][dk] = ws.V[r][k_base + dk];
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int v = v_grp + m * 32;
        const float q0 = ws.Q[0][v];
        const float q1 = ws.Q[1][v];
        const float q2 = ws.Q[2][v];
        const float q3 = ws.Q[3][v];
        #pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            s[m][dk] -= (
                q0 * u_reg[0][dk] +
                q1 * u_reg[1][dk] +
                q2 * u_reg[2][dk] +
                q3 * u_reg[3][dk]
            );
        }
    }

    #pragma unroll
    for (int dk = 0; dk < 16; ++dk) {
        float cmax = fmaxf(
            fmaxf(fabsf(s[0][dk]), fabsf(s[1][dk])),
            fmaxf(fabsf(s[2][dk]), fabsf(s[3][dk]))
        );
        cmax = fmaxf(cmax, __shfl_xor_sync(0xffffffffu, cmax, 16));
        cmax = fmaxf(cmax, __shfl_xor_sync(0xffffffffu, cmax, 8));
        if (lane < 8) {
            ws.u.warp_col[warp_id][0][k_base + dk] = cmax;
        }
    }
    __syncthreads();

    if (tid < LQ_K) {
        float cmax = 0.0f;
        #pragma unroll
        for (int w = 0; w < LQ_WARPS; ++w) {
            cmax = fmaxf(cmax, ws.u.warp_col[w][0][tid]);
        }
        const float sk = (cmax > 0.0f) ? sqrtf(cmax + LEAPQUANT_EPS) : 0.0f;
        const float inv_sk = (cmax > 0.0f) ? rsqrtf(cmax + LEAPQUANT_EPS) : 0.0f;
        sk_ptr[tid] = sk;
        ws.vec[tid] = inv_sk;
    }
    __syncthreads();

    float inv_sk_reg[16];
    #pragma unroll
    for (int dk = 0; dk < 16; ++dk) {
        inv_sk_reg[dk] = ws.vec[k_base + dk];
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int v = v_grp + m * 32;
        float rmax = 0.0f;
        #pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            s[m][dk] *= inv_sk_reg[dk];
            rmax = fmaxf(rmax, fabsf(s[m][dk]));
        }
        rmax = lq_row8_max(rmax);
        const float sv = (rmax > LEAPQUANT_EPS) ? (rmax * LEAPQUANT_INV_QMAX) : 0.0f;
        const float inv_sv = (rmax > LEAPQUANT_EPS) ? (LEAPQUANT_QMAX / rmax) : 0.0f;
        if (k_grp == 0) {
            sv_ptr[v] = sv;
        }

        uint4 packed;
        packed.x = leapquant_f32x4_to_i8x4(
            s[m][0] * inv_sv, s[m][1] * inv_sv, s[m][2] * inv_sv, s[m][3] * inv_sv
        );
        packed.y = leapquant_f32x4_to_i8x4(
            s[m][4] * inv_sv, s[m][5] * inv_sv, s[m][6] * inv_sv, s[m][7] * inv_sv
        );
        packed.z = leapquant_f32x4_to_i8x4(
            s[m][8] * inv_sv, s[m][9] * inv_sv, s[m][10] * inv_sv, s[m][11] * inv_sv
        );
        packed.w = leapquant_f32x4_to_i8x4(
            s[m][12] * inv_sv, s[m][13] * inv_sv, s[m][14] * inv_sv, s[m][15] * inv_sv
        );
        *reinterpret_cast<uint4 *>(sq_ptr + v * LQ_K + k_base) = packed;
    }
}

__global__ void lq_advance_decode_hcnt_kernel(
    int32_t *__restrict__ hcnt,
    const int32_t *__restrict__ slot_indices,
    int batch_size
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) {
        return;
    }
    const int32_t slot = slot_indices[b];
    if (slot < 0 || lq_is_duplicate_slot(slot_indices, b, slot)) {
        return;
    }
    hcnt[slot] += 1;
}

template <typename T>
__global__ void lq_commit_conv_and_hcnt_kernel(
    T *__restrict__ conv_state,
    const T *__restrict__ conv_x_log,
    int32_t *__restrict__ hcnt,
    const int32_t *__restrict__ slot_indices,
    const int32_t *__restrict__ keep_rows,
    int batch_size,
    int conv_dim,
    int conv_width
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= batch_size) {
        return;
    }
    const int32_t slot = slot_indices[b];
    if (slot < 0 || lq_is_duplicate_slot(slot_indices, b, slot)) {
        return;
    }
    int keep = keep_rows[b];
    if (keep <= 0) {
        return;
    }
    if (keep > LQ_MAX_VERIFY_ROWS) {
        keep = LQ_MAX_VERIFY_ROWS;
    }

    if (ch < conv_dim) {
        T *state_ch =
            conv_state + (static_cast<size_t>(slot) * conv_dim + ch) * static_cast<size_t>(conv_width);
        T next_state[LQ_MAX_CONV_WIDTH];
        for (int i = 0; i < conv_width; ++i) {
            const int src_hist = i + keep;
            if (src_hist < conv_width) {
                next_state[i] = state_ch[src_hist];
            } else {
                const int log_t = src_hist - conv_width;
                next_state[i] =
                    conv_x_log[(static_cast<size_t>(slot) * LQ_MAX_VERIFY_ROWS + log_t) * conv_dim + ch];
            }
        }
        for (int i = 0; i < conv_width; ++i) {
            state_ch[i] = next_state[i];
        }
    }

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        hcnt[slot] += keep;
    }
}

__global__ void __launch_bounds__(LQ_THREADS) lq_flush_heads_kernel(
    float *__restrict__ recurrent_state,
    const __half *__restrict__ k_buf,
    const float *__restrict__ u_buf,
    const float *__restrict__ g_buf,
    const int32_t *__restrict__ hcnt,
    const int32_t *__restrict__ slot_indices,
    int num_slots,
    int num_k_heads,
    int num_v_heads,
    int tiled_v_heads,
    int min_flush_window
) {
    const int hv = blockIdx.x;
    const int s_idx = blockIdx.y;
    const int tid = threadIdx.x;
    if (hv >= num_v_heads || s_idx >= num_slots) {
        return;
    }
    const int32_t slot = slot_indices[s_idx];
    if (slot < 0 || lq_is_duplicate_slot(slot_indices, s_idx, slot)) {
        return;
    }
    int h = hcnt[slot];
    if (h < min_flush_window || h <= 0) {
        return;
    }
    if (h > LEAPQUANT_RING_CAP) {
        h = LEAPQUANT_RING_CAP;
    }

    __shared__ LqQuantWorkspace ws;
    const int v_per_k = num_v_heads / num_k_heads;
    const int hk = tiled_v_heads != 0 ? (hv % num_k_heads) : (hv / v_per_k);

    uint8_t *base = lq_head_base(recurrent_state, slot, hv, num_v_heads);
    const __half *k_buf_hk = k_buf +
        (static_cast<size_t>(slot) * num_k_heads + hk) * (LEAPQUANT_RING_CAP * LQ_K);
    const float *u_buf_hv = u_buf +
        (static_cast<size_t>(slot) * num_v_heads + hv) * (LEAPQUANT_RING_CAP * LQ_V);
    const float *g_buf_hv = g_buf +
        (static_cast<size_t>(slot) * num_v_heads + hv) * LEAPQUANT_RING_CAP;

    float s[4][16];
    lq_reconstruct_to_regs(tid, base, k_buf_hk, u_buf_hv, g_buf_hv, h, s, ws);
    lq_quantize_from_regs(tid, base, s, ws);
}

__global__ void lq_clear_flushed_hcnt_kernel(
    int32_t *__restrict__ hcnt,
    const int32_t *__restrict__ slot_indices,
    int num_slots,
    int min_flush_window
) {
    const int s_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (s_idx >= num_slots) {
        return;
    }
    const int32_t slot = slot_indices[s_idx];
    if (slot < 0 || lq_is_duplicate_slot(slot_indices, s_idx, slot)) {
        return;
    }
    if (hcnt[slot] >= min_flush_window) {
        hcnt[slot] = 0;
    }
}

__global__ void __launch_bounds__(LQ_THREADS) lq_dequantize_to_f32_kernel(
    float *__restrict__ recurrent_state,
    const __half *__restrict__ k_buf,
    const float *__restrict__ u_buf,
    const float *__restrict__ g_buf,
    const int32_t *__restrict__ hcnt,
    const int32_t *__restrict__ slot_indices,
    int num_slots,
    int num_k_heads,
    int num_v_heads,
    int tiled_v_heads
) {
    const int hv = blockIdx.x;
    const int s_idx = blockIdx.y;
    const int tid = threadIdx.x;
    if (hv >= num_v_heads || s_idx >= num_slots) {
        return;
    }
    const int32_t slot = slot_indices[s_idx];
    if (slot < 0 || lq_is_duplicate_slot(slot_indices, s_idx, slot)) {
        return;
    }

    int h = hcnt[slot];
    if (h < 0) {
        h = 0;
    }
    if (h > LEAPQUANT_RING_CAP) {
        h = LEAPQUANT_RING_CAP;
    }

    __shared__ LqQuantWorkspace ws;
    const int v_per_k = num_v_heads / num_k_heads;
    const int hk = tiled_v_heads != 0 ? (hv % num_k_heads) : (hv / v_per_k);

    uint8_t *base = lq_head_base(recurrent_state, slot, hv, num_v_heads);
    const __half *k_buf_hk = k_buf +
        (static_cast<size_t>(slot) * num_k_heads + hk) * (LEAPQUANT_RING_CAP * LQ_K);
    const float *u_buf_hv = u_buf +
        (static_cast<size_t>(slot) * num_v_heads + hv) * (LEAPQUANT_RING_CAP * LQ_V);
    const float *g_buf_hv = g_buf +
        (static_cast<size_t>(slot) * num_v_heads + hv) * LEAPQUANT_RING_CAP;

    float s[4][16];
    lq_reconstruct_to_regs(tid, base, k_buf_hk, u_buf_hv, g_buf_hv, h, s, ws);

    // Transpose [V=128, K=128] in registers to GdnKeyMajor [K=128, V=128] F32 in-place.
    float *state_f32 = reinterpret_cast<float *>(base);
    const int k_grp = tid & 7;
    const int v_grp = tid >> 3;
    const int k_base = k_grp * 16;
    const int write_dv = tid & 31;
    const int write_k_grp = tid >> 5;

    for (int m = 0; m < 4; ++m) {
        #pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            ws.u.tile[v_grp][k_base + dk] = s[m][dk];
        }
        __syncthreads();

        #pragma unroll
        for (int step = 0; step < 16; ++step) {
            const int k_idx = write_k_grp + step * LQ_WARPS;
            state_f32[k_idx * LQ_V + m * 32 + write_dv] = ws.u.tile[write_dv][k_idx];
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(LQ_THREADS) lq_quantize_from_f32_kernel(
    float *__restrict__ recurrent_state,
    const int32_t *__restrict__ slot_indices,
    int num_slots,
    int num_v_heads
) {
    const int hv = blockIdx.x;
    const int s_idx = blockIdx.y;
    const int tid = threadIdx.x;
    if (hv >= num_v_heads || s_idx >= num_slots) {
        return;
    }
    const int32_t slot = slot_indices[s_idx];
    if (slot < 0 || lq_is_duplicate_slot(slot_indices, s_idx, slot)) {
        return;
    }

    __shared__ LqQuantWorkspace ws;
    uint8_t *base = lq_head_base(recurrent_state, slot, hv, num_v_heads);
    const float *state_f32 = reinterpret_cast<const float *>(base);

    const int k_grp = tid & 7;
    const int v_grp = tid >> 3;
    const int k_base = k_grp * 16;
    const int read_dv = tid & 31;
    const int read_k_grp = tid >> 5;

    float s[4][16];
    for (int m = 0; m < 4; ++m) {
        #pragma unroll
        for (int step = 0; step < 16; ++step) {
            const int k_idx = read_k_grp + step * LQ_WARPS;
            ws.u.tile[read_dv][k_idx] = state_f32[k_idx * LQ_V + m * 32 + read_dv];
        }
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            s[m][dk] = ws.u.tile[v_grp][k_base + dk];
        }
        __syncthreads();
    }

    lq_quantize_from_regs(tid, base, s, ws);
}

template <typename T>
static void launch_lq_verify(
    const void *mixed_qkv,
    const void *conv_weight,
    const void *conv_state,
    void *conv_x_log,
    void *convolved_out,
    const void *b_gate,
    const void *a_gate,
    const float *a_log,
    const float *dt_bias,
    const void *z_gate,
    const void *norm_weight,
    const float *recurrent_state,
    void *k_buf,
    float *u_buf,
    float *g_buf,
    const int32_t *hcnt,
    const int32_t *slot_indices,
    void *out,
    int batch_size,
    int rows,
    int conv_dim,
    int conv_width,
    int num_k_heads,
    int num_v_heads,
    int tiled_v_heads,
    int sigmoid_gate,
    float rms_eps,
    int64_t qkv_stride_b,
    int64_t qkv_stride_s,
    int64_t b_stride_b,
    int64_t b_stride_s,
    int64_t a_stride_b,
    int64_t a_stride_s,
    int64_t z_stride_b,
    int64_t z_stride_s,
    dim3 conv_grid,
    dim3 rec_grid,
    cudaStream_t custream
) {
    lq_conv_verify_kernel<T><<<conv_grid, LQ_THREADS, 0, custream>>>(
        static_cast<const T *>(mixed_qkv),
        static_cast<const T *>(conv_weight),
        static_cast<const T *>(conv_state),
        static_cast<T *>(conv_x_log),
        static_cast<T *>(convolved_out),
        slot_indices,
        batch_size,
        rows,
        conv_dim,
        conv_width,
        qkv_stride_b,
        qkv_stride_s
    );
    // Keep rows <= 8 on the 24 KiB SMEM specialization (2 CTAs/SM); rows 9..16 use 44 KiB static SMEM.
    if (rows <= LQ_FAST_VERIFY_ROWS) {
        lq_recurrence_step_kernel<T, LQ_FAST_VERIFY_ROWS><<<rec_grid, LQ_THREADS, 0, custream>>>(
            static_cast<const T *>(convolved_out),
            static_cast<const T *>(b_gate),
            static_cast<const T *>(a_gate),
            a_log,
            dt_bias,
            static_cast<const T *>(z_gate),
            static_cast<const T *>(norm_weight),
            recurrent_state,
            static_cast<__half *>(k_buf),
            u_buf,
            g_buf,
            hcnt,
            slot_indices,
            static_cast<T *>(out),
            batch_size,
            rows,
            num_k_heads,
            num_v_heads,
            tiled_v_heads,
            sigmoid_gate,
            rms_eps,
            b_stride_b,
            b_stride_s,
            a_stride_b,
            a_stride_s,
            z_stride_b,
            z_stride_s
        );
    } else {
        lq_recurrence_step_kernel<T, LQ_MAX_VERIFY_ROWS><<<rec_grid, LQ_THREADS, 0, custream>>>(
            static_cast<const T *>(convolved_out),
            static_cast<const T *>(b_gate),
            static_cast<const T *>(a_gate),
            a_log,
            dt_bias,
            static_cast<const T *>(z_gate),
            static_cast<const T *>(norm_weight),
            recurrent_state,
            static_cast<__half *>(k_buf),
            u_buf,
            g_buf,
            hcnt,
            slot_indices,
            static_cast<T *>(out),
            batch_size,
            rows,
            num_k_heads,
            num_v_heads,
            tiled_v_heads,
            sigmoid_gate,
            rms_eps,
            b_stride_b,
            b_stride_s,
            a_stride_b,
            a_stride_s,
            z_stride_b,
            z_stride_s
        );
    }
}

extern "C" void mistralrs_gdn_leapquant_verify(
    const void *mixed_qkv,
    const void *conv_weight,
    const void *conv_state,
    void *conv_x_log,
    void *convolved_out,
    const void *b_gate,
    const void *a_gate,
    const float *a_log,
    const float *dt_bias,
    const void *z_gate,
    const void *norm_weight,
    const float *recurrent_state,
    void *k_buf,
    float *u_buf,
    float *g_buf,
    const int32_t *hcnt,
    const int32_t *slot_indices,
    void *out,
    int batch_size,
    int rows,
    int conv_dim,
    int conv_width,
    int num_k_heads,
    int num_v_heads,
    int tiled_v_heads,
    int sigmoid_gate,
    float rms_eps,
    int64_t qkv_stride_b,
    int64_t qkv_stride_s,
    int64_t b_stride_b,
    int64_t b_stride_s,
    int64_t a_stride_b,
    int64_t a_stride_s,
    int64_t z_stride_b,
    int64_t z_stride_s,
    int dtype,
    int64_t stream
) {
    if (batch_size <= 0 || rows <= 0 || rows > LQ_MAX_VERIFY_ROWS) {
        return;
    }
    const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
    const dim3 conv_grid((conv_dim + LQ_THREADS - 1) / LQ_THREADS, batch_size);
    const dim3 rec_grid(num_v_heads, batch_size);

    if (dtype == LQ_DTYPE_F16) {
        launch_lq_verify<__half>(
            mixed_qkv,
            conv_weight,
            conv_state,
            conv_x_log,
            convolved_out,
            b_gate,
            a_gate,
            a_log,
            dt_bias,
            z_gate,
            norm_weight,
            recurrent_state,
            k_buf,
            u_buf,
            g_buf,
            hcnt,
            slot_indices,
            out,
            batch_size,
            rows,
            conv_dim,
            conv_width,
            num_k_heads,
            num_v_heads,
            tiled_v_heads,
            sigmoid_gate,
            rms_eps,
            qkv_stride_b,
            qkv_stride_s,
            b_stride_b,
            b_stride_s,
            a_stride_b,
            a_stride_s,
            z_stride_b,
            z_stride_s,
            conv_grid,
            rec_grid,
            custream
        );
    } else {
        launch_lq_verify<__nv_bfloat16>(
            mixed_qkv,
            conv_weight,
            conv_state,
            conv_x_log,
            convolved_out,
            b_gate,
            a_gate,
            a_log,
            dt_bias,
            z_gate,
            norm_weight,
            recurrent_state,
            k_buf,
            u_buf,
            g_buf,
            hcnt,
            slot_indices,
            out,
            batch_size,
            rows,
            conv_dim,
            conv_width,
            num_k_heads,
            num_v_heads,
            tiled_v_heads,
            sigmoid_gate,
            rms_eps,
            qkv_stride_b,
            qkv_stride_s,
            b_stride_b,
            b_stride_s,
            a_stride_b,
            a_stride_s,
            z_stride_b,
            z_stride_s,
            conv_grid,
            rec_grid,
            custream
        );
    }
}

extern "C" void mistralrs_gdn_leapquant_decode(
    const void *mixed_qkv,
    const void *conv_weight,
    void *conv_state,
    void *convolved_out,
    const void *b_gate,
    const void *a_gate,
    const float *a_log,
    const float *dt_bias,
    const void *z_gate,
    const void *norm_weight,
    float *recurrent_state,
    void *k_buf,
    float *u_buf,
    float *g_buf,
    int32_t *hcnt,
    const int32_t *slot_indices,
    void *out,
    int batch_size,
    int conv_dim,
    int conv_width,
    int num_k_heads,
    int num_v_heads,
    int tiled_v_heads,
    int sigmoid_gate,
    float rms_eps,
    int64_t qkv_stride_b,
    int64_t b_stride_b,
    int64_t a_stride_b,
    int64_t z_stride_b,
    int dtype,
    int64_t stream
) {
    if (batch_size <= 0) {
        return;
    }
    const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
    const dim3 conv_grid((conv_dim + LQ_THREADS - 1) / LQ_THREADS, batch_size);
    const dim3 rec_grid(num_v_heads, batch_size);
    const dim3 slot_grid((batch_size + LQ_THREADS - 1) / LQ_THREADS);

    if (dtype == LQ_DTYPE_F16) {
        lq_conv_decode_kernel<__half><<<conv_grid, LQ_THREADS, 0, custream>>>(
            static_cast<const __half *>(mixed_qkv),
            static_cast<const __half *>(conv_weight),
            static_cast<__half *>(conv_state),
            static_cast<__half *>(convolved_out),
            slot_indices,
            batch_size,
            conv_dim,
            conv_width,
            qkv_stride_b
        );
        lq_recurrence_step_kernel<__half, 1><<<rec_grid, LQ_THREADS, 0, custream>>>(
            static_cast<const __half *>(convolved_out),
            static_cast<const __half *>(b_gate),
            static_cast<const __half *>(a_gate),
            a_log,
            dt_bias,
            static_cast<const __half *>(z_gate),
            static_cast<const __half *>(norm_weight),
            recurrent_state,
            static_cast<__half *>(k_buf),
            u_buf,
            g_buf,
            hcnt,
            slot_indices,
            static_cast<__half *>(out),
            batch_size,
            1,
            num_k_heads,
            num_v_heads,
            tiled_v_heads,
            sigmoid_gate,
            rms_eps,
            b_stride_b,
            0,
            a_stride_b,
            0,
            z_stride_b,
            0
        );
    } else {
        lq_conv_decode_kernel<__nv_bfloat16><<<conv_grid, LQ_THREADS, 0, custream>>>(
            static_cast<const __nv_bfloat16 *>(mixed_qkv),
            static_cast<const __nv_bfloat16 *>(conv_weight),
            static_cast<__nv_bfloat16 *>(conv_state),
            static_cast<__nv_bfloat16 *>(convolved_out),
            slot_indices,
            batch_size,
            conv_dim,
            conv_width,
            qkv_stride_b
        );
        lq_recurrence_step_kernel<__nv_bfloat16, 1><<<rec_grid, LQ_THREADS, 0, custream>>>(
            static_cast<const __nv_bfloat16 *>(convolved_out),
            static_cast<const __nv_bfloat16 *>(b_gate),
            static_cast<const __nv_bfloat16 *>(a_gate),
            a_log,
            dt_bias,
            static_cast<const __nv_bfloat16 *>(z_gate),
            static_cast<const __nv_bfloat16 *>(norm_weight),
            recurrent_state,
            static_cast<__half *>(k_buf),
            u_buf,
            g_buf,
            hcnt,
            slot_indices,
            static_cast<__nv_bfloat16 *>(out),
            batch_size,
            1,
            num_k_heads,
            num_v_heads,
            tiled_v_heads,
            sigmoid_gate,
            rms_eps,
            b_stride_b,
            0,
            a_stride_b,
            0,
            z_stride_b,
            0
        );
    }

    lq_advance_decode_hcnt_kernel<<<slot_grid, LQ_THREADS, 0, custream>>>(
        hcnt,
        slot_indices,
        batch_size
    );
    lq_flush_heads_kernel<<<rec_grid, LQ_THREADS, 0, custream>>>(
        recurrent_state,
        static_cast<const __half *>(k_buf),
        u_buf,
        g_buf,
        hcnt,
        slot_indices,
        batch_size,
        num_k_heads,
        num_v_heads,
        tiled_v_heads,
        LEAPQUANT_FLUSH_WIN
    );
    lq_clear_flushed_hcnt_kernel<<<slot_grid, LQ_THREADS, 0, custream>>>(
        hcnt,
        slot_indices,
        batch_size,
        LEAPQUANT_FLUSH_WIN
    );
}

extern "C" void mistralrs_gdn_leapquant_commit(
    void *conv_state,
    const void *conv_x_log,
    int32_t *hcnt,
    const int32_t *slot_indices,
    const int32_t *keep_rows,
    int batch_size,
    int conv_dim,
    int conv_width,
    int dtype,
    int64_t stream
) {
    if (batch_size <= 0) {
        return;
    }
    const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid((conv_dim + LQ_THREADS - 1) / LQ_THREADS, batch_size);

    if (dtype == LQ_DTYPE_F16) {
        lq_commit_conv_and_hcnt_kernel<__half><<<grid, LQ_THREADS, 0, custream>>>(
            static_cast<__half *>(conv_state),
            static_cast<const __half *>(conv_x_log),
            hcnt,
            slot_indices,
            keep_rows,
            batch_size,
            conv_dim,
            conv_width
        );
    } else {
        lq_commit_conv_and_hcnt_kernel<__nv_bfloat16><<<grid, LQ_THREADS, 0, custream>>>(
            static_cast<__nv_bfloat16 *>(conv_state),
            static_cast<const __nv_bfloat16 *>(conv_x_log),
            hcnt,
            slot_indices,
            keep_rows,
            batch_size,
            conv_dim,
            conv_width
        );
    }
}

extern "C" void mistralrs_gdn_leapquant_flush(
    float *recurrent_state,
    const void *k_buf,
    const float *u_buf,
    const float *g_buf,
    int32_t *hcnt,
    const int32_t *slot_indices,
    int num_slots,
    int num_k_heads,
    int num_v_heads,
    int tiled_v_heads,
    int min_flush_window,
    int64_t stream
) {
    if (num_slots <= 0) {
        return;
    }
    const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
    const dim3 head_grid(num_v_heads, num_slots);
    const dim3 slot_grid((num_slots + LQ_THREADS - 1) / LQ_THREADS);

    lq_flush_heads_kernel<<<head_grid, LQ_THREADS, 0, custream>>>(
        recurrent_state,
        static_cast<const __half *>(k_buf),
        u_buf,
        g_buf,
        hcnt,
        slot_indices,
        num_slots,
        num_k_heads,
        num_v_heads,
        tiled_v_heads,
        min_flush_window
    );
    lq_clear_flushed_hcnt_kernel<<<slot_grid, LQ_THREADS, 0, custream>>>(
        hcnt,
        slot_indices,
        num_slots,
        min_flush_window
    );
}

extern "C" void mistralrs_gdn_leapquant_dequantize_to_f32(
    float *recurrent_state,
    const void *k_buf,
    const float *u_buf,
    const float *g_buf,
    int32_t *hcnt,
    const int32_t *slot_indices,
    int num_slots,
    int num_k_heads,
    int num_v_heads,
    int tiled_v_heads,
    int64_t stream
) {
    if (num_slots <= 0) {
        return;
    }
    const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
    const dim3 head_grid(num_v_heads, num_slots);
    const dim3 slot_grid((num_slots + LQ_THREADS - 1) / LQ_THREADS);

    lq_dequantize_to_f32_kernel<<<head_grid, LQ_THREADS, 0, custream>>>(
        recurrent_state,
        static_cast<const __half *>(k_buf),
        u_buf,
        g_buf,
        hcnt,
        slot_indices,
        num_slots,
        num_k_heads,
        num_v_heads,
        tiled_v_heads
    );
    lq_clear_flushed_hcnt_kernel<<<slot_grid, LQ_THREADS, 0, custream>>>(
        hcnt,
        slot_indices,
        num_slots,
        0
    );
}

extern "C" void mistralrs_gdn_leapquant_quantize_from_f32(
    float *recurrent_state,
    int32_t *hcnt,
    const int32_t *slot_indices,
    int num_slots,
    int num_v_heads,
    int64_t stream
) {
    if (num_slots <= 0) {
        return;
    }
    const cudaStream_t custream = reinterpret_cast<cudaStream_t>(stream);
    const dim3 head_grid(num_v_heads, num_slots);
    const dim3 slot_grid((num_slots + LQ_THREADS - 1) / LQ_THREADS);

    lq_quantize_from_f32_kernel<<<head_grid, LQ_THREADS, 0, custream>>>(
        recurrent_state,
        slot_indices,
        num_slots,
        num_v_heads
    );
    lq_clear_flushed_hcnt_kernel<<<slot_grid, LQ_THREADS, 0, custream>>>(
        hcnt,
        slot_indices,
        num_slots,
        0
    );
}
