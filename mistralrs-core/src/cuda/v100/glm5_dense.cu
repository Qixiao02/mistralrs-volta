// GLM-5.3 SM70 dense decode kernels (1..=64 rows): SIMT dot8 GEMVs and mma.sync.m8n8k4 f16/W8A16 tensor-core GEMMs.

#include <cmath>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int HALVES_PER_VEC = 8;
constexpr int GEMV_WARPS = 4;
constexpr int GEMV_THREADS = GEMV_WARPS * WARP;
constexpr int VECS_IN_FLIGHT = 4;
constexpr int MAX_TOKENS = 64;
constexpr int SIMT_MAX_TOKENS = 8;
constexpr int MIN_VECS_PER_LANE = 2;
// Output rows one group of lanes carries in the tiled kernels; they share each converted activation vector.
constexpr int TILE_ROWS = 4;
constexpr int W8_PER_VEC = 16;
constexpr int W8_PARTS = W8_PER_VEC / HALVES_PER_VEC;
constexpr int W8_GROUP = 64;
constexpr int W8_VECS_PER_GROUP = W8_GROUP / W8_PER_VEC;
constexpr int W8_QMAX = 127;
// The smallest normal f16, so no stored scale is subnormal.
constexpr float W8_MIN_SCALE = 0x1p-14f;
constexpr int QUANT_WARPS = 8;
constexpr int QUANT_THREADS = QUANT_WARPS * WARP;
constexpr int QUANT_PER_LANE = W8_GROUP / WARP;
constexpr int DEQUANT_THREADS = 256;
constexpr size_t DEQUANT_MAX_BLOCKS = 4096;
constexpr int HALVES_PER_W8_GROUP = W8_GROUP / HALVES_PER_VEC;
constexpr int SWIGLU_THREADS = 256;
constexpr size_t SWIGLU_MAX_BLOCKS = 2048;
constexpr uintptr_t VEC_ALIGN_MASK = 15u;
constexpr uintptr_t W8_DEQUANT_ALIGN_MASK = sizeof(uint2) - 1;
constexpr int KERNEL_LANES = 0;
constexpr int KERNEL_TILED = 1;
constexpr int KERNEL_TC = 2;
constexpr int W8_KERNEL_GEMV = 0;
constexpr int W8_KERNEL_TC = 1;

constexpr int TC_MIN_TOKENS = 4;
constexpr int TC_WARPS = 4;
constexpr int TC_THREADS = TC_WARPS * WARP;
constexpr int TC_MIN_BLOCKS = 3;
constexpr int TC_WARP_N = 16;
constexpr int TC_MMA_N = 8;
constexpr int TC_SEGMENT = W8_GROUP;
constexpr int TC_HALF_SEGMENT = TC_SEGMENT / 2;
constexpr int TC_VECS_PER_SEG = TC_SEGMENT / HALVES_PER_VEC;
constexpr int TC_VECS_PER_HALF = TC_HALF_SEGMENT / HALVES_PER_VEC;
constexpr int TC_W8_VECS_PER_SEG = TC_SEGMENT / W8_PER_VEC;
// 144-byte pitch shifts each row by 4 shared-memory banks so quad-pair uint4 loads stay conflict-free.
constexpr int TC_STAGE_PITCH = TC_SEGMENT + HALVES_PER_VEC;
constexpr int TC_N_SMALL = 1280;
constexpr int TC_N_MEDIUM = 2560;
constexpr int TC_N_WIDE = 5120;
// Signed int8 ^ 0x80 maps [-128, 127] to [0, 255]; ORing with f16 exponent 2^10 (0x6400) yields q + 1152 exactly.
constexpr uint32_t W8_SIGN_FLIP = 0x80808080u;
constexpr uint32_t W8_FP16_EXP = 0x64006400u;
constexpr unsigned short W8_FP16_BIAS_HALF = 0x6480u;
constexpr uint32_t W8_PERM_LO = 0x5150u;
constexpr uint32_t W8_PERM_HI = 0x5352u;
constexpr float FP16_FINITE_MAX = 65504.0f;
constexpr float SILU_NEG_INF_CUTOFF = -80.0f;

__device__ __forceinline__ float saturate_f16(float x) {
  return fminf(fmaxf(x, -FP16_FINITE_MAX), FP16_FINITE_MAX);
}

// x: tokens rows `x_ld` halves apart; w: [n, k]; bias: [n] or null; y[t * y_ld + row].
struct DenseParams {
  const __half *x;
  const __half *w;
  const __half *bias;
  __half *y;
  int x_ld;
  int y_ld;
  int n;
  int k;
  int tokens;
};

// q: [n, k] int8; scales: [n, k / 64]; the rest as DenseParams.
struct W8Params {
  const __half *x;
  const signed char *q;
  const __half *scales;
  const __half *bias;
  __half *y;
  int x_ld;
  int y_ld;
  int n;
  int k;
  int tokens;
};

// Lanes per row of `vecs` 16-byte vectors, the rule of the single-row kernel.
int lanes_for(int vecs) {
  int lanes = 1;
  while (lanes < WARP && lanes * 2 * MIN_VECS_PER_LANE <= vecs) {
    lanes *= 2;
  }
  return lanes;
}

int launch_status() {
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? 0 : static_cast<int>(err);
}

__device__ __forceinline__ float dot8(const uint4 &a, const uint4 &b) {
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

// dot8 over operands already widened to f32: the same eight fused multiply-adds in the same order.
__device__ __forceinline__ float dot8f(const float (&a)[HALVES_PER_VEC], const float (&b)[HALVES_PER_VEC]) {
  float acc = 0.0f;
#pragma unroll
  for (int e = 0; e < HALVES_PER_VEC; ++e) {
    acc = fmaf(a[e], b[e], acc);
  }
  return acc;
}

__device__ __forceinline__ uint4 load_x(const __half *x, int x_ld, int t, int c) {
  return __ldg(reinterpret_cast<const uint4 *>(x + (size_t)t * x_ld) + c);
}

__device__ __forceinline__ void floats_of(const uint4 &v, float (&f)[HALVES_PER_VEC]) {
  const __half2 *h = reinterpret_cast<const __half2 *>(&v);
#pragma unroll
  for (int i = 0; i < HALVES_PER_VEC / 2; ++i) {
    const float2 pair = __half22float2(h[i]);
    f[2 * i] = pair.x;
    f[2 * i + 1] = pair.y;
  }
}

// Eight int8 values, the bytes of `lo` then of `hi` in memory order.
__device__ __forceinline__ void floats_of_bytes(uint32_t lo, uint32_t hi, float (&f)[HALVES_PER_VEC]) {
#pragma unroll
  for (int e = 0; e < HALVES_PER_VEC / 2; ++e) {
    f[e] = static_cast<float>(static_cast<signed char>(lo >> (8 * e)));
    f[HALVES_PER_VEC / 2 + e] = static_cast<float>(static_cast<signed char>(hi >> (8 * e)));
  }
}

template <int LANES> __device__ __forceinline__ float lane_sum(float v) {
#pragma unroll
  for (int offset = LANES / 2; offset > 0; offset /= 2) {
    v += __shfl_xor_sync(FULL_MASK, v, offset);
  }
  return v;
}

// The single-row kernel's block with TOKENS activation rows: GEMV_THREADS / LANES output rows a block, VECS_IN_FLIGHT
// weight vectors out per lane before any math.
template <int LANES, int TOKENS> __global__ void __launch_bounds__(GEMV_THREADS) exact_lanes_kernel(const DenseParams p) {
  constexpr int ROWS_PER_BLOCK = GEMV_THREADS / LANES;
  const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / LANES;
  const int lane = threadIdx.x % LANES;
  const bool valid = row < p.n;
  const int k_vecs = p.k / HALVES_PER_VEC;
  const uint4 *wr = reinterpret_cast<const uint4 *>(p.w + (size_t)(valid ? row : 0) * p.k);

  float acc[TOKENS] = {};
  for (int base = 0; base < k_vecs; base += LANES * VECS_IN_FLIGHT) {
    uint4 wv[VECS_IN_FLIGHT], x0[VECS_IN_FLIGHT];
#pragma unroll
    for (int v = 0; v < VECS_IN_FLIGHT; ++v) {
      const int c = base + lane + v * LANES;
      if (valid && c < k_vecs) {
        wv[v] = __ldg(wr + c);
        x0[v] = load_x(p.x, p.x_ld, 0, c);
      }
    }
#pragma unroll
    for (int v = 0; v < VECS_IN_FLIGHT; ++v) {
      const int c = base + lane + v * LANES;
      if (valid && c < k_vecs) {
        acc[0] += dot8(wv[v], x0[v]);
#pragma unroll
        for (int t = 1; t < TOKENS; ++t) {
          acc[t] += dot8(wv[v], load_x(p.x, p.x_ld, t, c));
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < TOKENS; ++t) {
    acc[t] = lane_sum<LANES>(acc[t]);
  }
  if (!valid || lane != 0) {
    return;
  }
  const float b = p.bias != nullptr ? __half2float(p.bias[row]) : 0.0f;
#pragma unroll
  for (int t = 0; t < TOKENS; ++t) {
    p.y[(size_t)t * p.y_ld + row] = __float2half_rn(acc[t] + b);
  }
}

// Rows past n repeat row n - 1 and are not stored, so the loop has no row test.
template <int LANES, int TOKENS> __global__ void __launch_bounds__(GEMV_THREADS) exact_tiled_kernel(const DenseParams p) {
  constexpr int ROWS_PER_BLOCK = GEMV_THREADS / LANES * TILE_ROWS;
  const int lane = threadIdx.x % LANES;
  const int first = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / LANES * TILE_ROWS;
  const int k_vecs = p.k / HALVES_PER_VEC;
  const uint4 *wr[TILE_ROWS];
#pragma unroll
  for (int j = 0; j < TILE_ROWS; ++j) {
    wr[j] = reinterpret_cast<const uint4 *>(p.w + (size_t)min(first + j, p.n - 1) * p.k);
  }

  float acc[TILE_ROWS][TOKENS] = {};
  for (int c = lane; c < k_vecs; c += LANES) {
    uint4 wv[TILE_ROWS];
#pragma unroll
    for (int j = 0; j < TILE_ROWS; ++j) {
      wv[j] = __ldg(wr[j] + c);
    }
    float xf[TOKENS][HALVES_PER_VEC];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      floats_of(load_x(p.x, p.x_ld, t, c), xf[t]);
    }
#pragma unroll
    for (int j = 0; j < TILE_ROWS; ++j) {
      float wf[HALVES_PER_VEC];
      floats_of(wv[j], wf);
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        acc[j][t] += dot8f(wf, xf[t]);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < TILE_ROWS; ++j) {
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      acc[j][t] = lane_sum<LANES>(acc[j][t]);
    }
  }
  if (lane != 0) {
    return;
  }
#pragma unroll
  for (int j = 0; j < TILE_ROWS; ++j) {
    const int row = first + j;
    if (row < p.n) {
      const float b = p.bias != nullptr ? __half2float(p.bias[row]) : 0.0f;
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        p.y[(size_t)t * p.y_ld + row] = __float2half_rn(saturate_f16(acc[j][t] + b));
      }
    }
  }
}

// Per lane the 16-value vectors in order, each as two chains of eight that the group's scale folds into the lane.
template <int LANES, int TOKENS> __global__ void __launch_bounds__(GEMV_THREADS) w8_kernel(const W8Params p) {
  constexpr int ROWS_PER_BLOCK = GEMV_THREADS / LANES * TILE_ROWS;
  const int lane = threadIdx.x % LANES;
  const int first = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / LANES * TILE_ROWS;
  const int vecs = p.k / W8_PER_VEC;
  const int groups = p.k / W8_GROUP;
  const uint4 *qr[TILE_ROWS];
  const __half *sr[TILE_ROWS];
#pragma unroll
  for (int j = 0; j < TILE_ROWS; ++j) {
    const size_t row = min(first + j, p.n - 1);
    qr[j] = reinterpret_cast<const uint4 *>(p.q + row * p.k);
    sr[j] = p.scales + row * groups;
  }

  float acc[TILE_ROWS][TOKENS] = {};
  for (int c = lane; c < vecs; c += LANES) {
    uint4 qv[TILE_ROWS];
    float scale[TILE_ROWS];
#pragma unroll
    for (int j = 0; j < TILE_ROWS; ++j) {
      qv[j] = __ldg(qr[j] + c);
      scale[j] = __half2float(__ldg(sr[j] + c / W8_VECS_PER_GROUP));
    }
#pragma unroll
    for (int part = 0; part < W8_PARTS; ++part) {
      float xf[TOKENS][HALVES_PER_VEC];
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        floats_of(load_x(p.x, p.x_ld, t, c * W8_PARTS + part), xf[t]);
      }
#pragma unroll
      for (int j = 0; j < TILE_ROWS; ++j) {
        float wf[HALVES_PER_VEC];
        if (part == 0) {
          floats_of_bytes(qv[j].x, qv[j].y, wf);
        } else {
          floats_of_bytes(qv[j].z, qv[j].w, wf);
        }
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
          acc[j][t] = fmaf(scale[j], dot8f(wf, xf[t]), acc[j][t]);
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < TILE_ROWS; ++j) {
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      acc[j][t] = lane_sum<LANES>(acc[j][t]);
    }
  }
  if (lane != 0) {
    return;
  }
#pragma unroll
  for (int j = 0; j < TILE_ROWS; ++j) {
    const int row = first + j;
    if (row < p.n) {
      const float b = p.bias != nullptr ? __half2float(p.bias[row]) : 0.0f;
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        p.y[(size_t)t * p.y_ld + row] = __float2half_rn(saturate_f16(acc[j][t] + b));
      }
    }
  }
}

// One warp per group of 64 values: the scale is the group's largest magnitude over 127 as f16, each value the nearest
// multiple of it.
__global__ void __launch_bounds__(QUANT_THREADS)
    w8_quantize_kernel(const __half *__restrict__ w, signed char *__restrict__ q, __half *__restrict__ scales, size_t groups) {
  const int lane = threadIdx.x % WARP;
  const size_t group = (size_t)blockIdx.x * QUANT_WARPS + threadIdx.x / WARP;
  if (group >= groups) {
    return;
  }
  const size_t first = group * W8_GROUP + lane;
  float v[QUANT_PER_LANE];
  float largest = 0.0f;
#pragma unroll
  for (int i = 0; i < QUANT_PER_LANE; ++i) {
    v[i] = __half2float(w[first + i * WARP]);
    largest = fmaxf(largest, fabsf(v[i]));
  }
#pragma unroll
  for (int offset = WARP / 2; offset > 0; offset /= 2) {
    largest = fmaxf(largest, __shfl_xor_sync(FULL_MASK, largest, offset));
  }
  const __half scale = __float2half_rn(fmaxf(__fdiv_rn(largest, static_cast<float>(W8_QMAX)), W8_MIN_SCALE));
  const float step = __half2float(scale);
#pragma unroll
  for (int i = 0; i < QUANT_PER_LANE; ++i) {
    q[first + i * WARP] = static_cast<signed char>(max(-W8_QMAX, min(W8_QMAX, __float2int_rn(__fdiv_rn(v[i], step)))));
  }
  if (lane == 0) {
    scales[group] = scale;
  }
}

template <bool CLAMPED>
__device__ __forceinline__ __half swiglu_eval_h(__half gate_h, __half up_h, float limit) {
  float g = __half2float(gate_h);
  float u = __half2float(up_h);
  if (CLAMPED) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  const float silu = g <= SILU_NEG_INF_CUTOFF ? 0.0f : g / (1.0f + __expf(-g));
  return __float2half_rn(saturate_f16(silu * u));
}

template <bool CLAMPED>
__device__ __forceinline__ uint4 swiglu_eval_vec(const uint4 &gv, const uint4 &uv, float limit) {
  const __half *gp = reinterpret_cast<const __half *>(&gv);
  const __half *up = reinterpret_cast<const __half *>(&uv);
  uint4 out_v;
  __half *op = reinterpret_cast<__half *>(&out_v);
#pragma unroll
  for (int i = 0; i < HALVES_PER_VEC; ++i) {
    op[i] = swiglu_eval_h<CLAMPED>(gp[i], up[i], limit);
  }
  return out_v;
}

template <bool CLAMPED>
__global__ void __launch_bounds__(SWIGLU_THREADS)
    silu_mul_clamped_split_vec_kernel(const __half *__restrict__ gate, const __half *__restrict__ up,
                                      __half *__restrict__ out, size_t count, float limit) {
  const size_t vecs = count / HALVES_PER_VEC;
  const size_t stride = static_cast<size_t>(gridDim.x) * SWIGLU_THREADS;
  const size_t tid = static_cast<size_t>(blockIdx.x) * SWIGLU_THREADS + threadIdx.x;
  const uint4 *gv = reinterpret_cast<const uint4 *>(gate);
  const uint4 *uv = reinterpret_cast<const uint4 *>(up);
  uint4 *ov = reinterpret_cast<uint4 *>(out);
  for (size_t i = tid; i < vecs; i += stride) {
    ov[i] = swiglu_eval_vec<CLAMPED>(gv[i], uv[i], limit);
  }
  const size_t tail_idx = vecs * HALVES_PER_VEC + tid;
  if (tail_idx < count) {
    out[tail_idx] = swiglu_eval_h<CLAMPED>(gate[tail_idx], up[tail_idx], limit);
  }
}

template <bool CLAMPED>
__global__ void __launch_bounds__(SWIGLU_THREADS)
    silu_mul_clamped_split_scalar_kernel(const __half *__restrict__ gate, const __half *__restrict__ up,
                                         __half *__restrict__ out, size_t count, float limit) {
  const size_t stride = static_cast<size_t>(gridDim.x) * SWIGLU_THREADS;
  for (size_t i = static_cast<size_t>(blockIdx.x) * SWIGLU_THREADS + threadIdx.x; i < count; i += stride) {
    out[i] = swiglu_eval_h<CLAMPED>(gate[i], up[i], limit);
  }
}

template <bool CLAMPED>
__global__ void __launch_bounds__(SWIGLU_THREADS)
    silu_mul_clamped_packed_vec_kernel(const __half *__restrict__ gate_up, __half *__restrict__ out, size_t rows,
                                       size_t inter_vecs, float limit) {
  const size_t total_vecs = rows * inter_vecs;
  const size_t stride = static_cast<size_t>(gridDim.x) * SWIGLU_THREADS;
  const uint4 *src = reinterpret_cast<const uint4 *>(gate_up);
  uint4 *dst = reinterpret_cast<uint4 *>(out);
  for (size_t i = static_cast<size_t>(blockIdx.x) * SWIGLU_THREADS + threadIdx.x; i < total_vecs; i += stride) {
    const size_t r = i / inter_vecs;
    const size_t c = i % inter_vecs;
    const size_t base = r * (2 * inter_vecs) + c;
    dst[i] = swiglu_eval_vec<CLAMPED>(src[base], src[base + inter_vecs], limit);
  }
}

template <bool CLAMPED>
__global__ void __launch_bounds__(SWIGLU_THREADS)
    silu_mul_clamped_packed_scalar_kernel(const __half *__restrict__ gate_up, __half *__restrict__ out, size_t rows,
                                          size_t inter, float limit) {
  const size_t count = rows * inter;
  const size_t stride = static_cast<size_t>(gridDim.x) * SWIGLU_THREADS;
  for (size_t i = static_cast<size_t>(blockIdx.x) * SWIGLU_THREADS + threadIdx.x; i < count; i += stride) {
    const size_t r = i / inter;
    const size_t c = i % inter;
    const __half *row = gate_up + r * (2 * inter);
    out[i] = swiglu_eval_h<CLAMPED>(row[c], row[inter + c], limit);
  }
}

unsigned int swiglu_blocks(size_t items) {
  const size_t needed = (items + SWIGLU_THREADS - 1) / SWIGLU_THREADS;
  const size_t capped = needed < SWIGLU_MAX_BLOCKS ? needed : SWIGLU_MAX_BLOCKS;
  return static_cast<unsigned int>(capped > 0 ? capped : 1);
}

struct TcParams {
  const __half *x;
  const void *w;
  const __half *scales;
  const __half *bias;
  __half *y;
  int x_ld;
  int y_ld;
  int n;
  int k;
  int tokens;
};

__device__ __forceinline__ void tc_mma_m8n8k4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
               "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  (void)d;
  (void)a0;
  (void)a1;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ int tc_slot(int lane) { return (lane & 3) + 4 * (lane >> 4); }
__device__ __forceinline__ int tc_acc_row(int lane, int i) { return (lane & 1) + (i & 2) + 4 * (lane >> 4); }
__device__ __forceinline__ int tc_acc_col(int lane, int i) {
  return ((lane >> 1) & 1) * 2 + (i & 1) + ((i >> 2) & 1) * 4;
}
__device__ __forceinline__ int tc_tile_row(int qp_row, int slot) {
  return (slot & 3) + 4 * qp_row + 8 * (slot >> 2);
}

__device__ __forceinline__ uint4 dequant_w8_half8(uint32_t lo, uint32_t hi, __half2 sc2) {
  const uint32_t u_lo = lo ^ W8_SIGN_FLIP;
  const uint32_t u_hi = hi ^ W8_SIGN_FLIP;
  const uint32_t raw[4] = {
      __byte_perm(u_lo, W8_FP16_EXP, W8_PERM_LO),
      __byte_perm(u_lo, W8_FP16_EXP, W8_PERM_HI),
      __byte_perm(u_hi, W8_FP16_EXP, W8_PERM_LO),
      __byte_perm(u_hi, W8_FP16_EXP, W8_PERM_HI),
  };
  const __half bh = __ushort_as_half(W8_FP16_BIAS_HALF);
  const __half2 bias2 = __halves2half2(bh, bh);
  uint4 out;
  __half2 *h = reinterpret_cast<__half2 *>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[i] = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&raw[i]), bias2), sc2);
  }
  return out;
}

__device__ __forceinline__ void st_global_cs_v4(uint4 *dst, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  *dst = v;
#endif
}

__global__ void __launch_bounds__(DEQUANT_THREADS)
    w8_dequant_f16_kernel(const signed char *__restrict__ q, const __half *__restrict__ scales,
                          __half *__restrict__ out, size_t total_vecs) {
  const uint2 *qv = reinterpret_cast<const uint2 *>(q);
  uint4 *ov = reinterpret_cast<uint4 *>(out);
  const size_t stride = static_cast<size_t>(gridDim.x) * DEQUANT_THREADS;
  for (size_t i = static_cast<size_t>(blockIdx.x) * DEQUANT_THREADS + threadIdx.x; i < total_vecs; i += stride) {
    const uint2 packed = __ldcs(qv + i);
    const __half2 sc2 = __half2half2(__ldg(scales + (i / HALVES_PER_W8_GROUP)));
    st_global_cs_v4(ov + i, dequant_w8_half8(packed.x, packed.y, sc2));
  }
}

template <bool COOP> __device__ __forceinline__ void tc_stage_sync() {
  if constexpr (COOP) {
    __syncthreads();
  } else {
    __syncwarp();
  }
}

// SM70 mma.m8n8k4 GEMM over f16 or int8x64, reading weights once from HBM across all M <= 64 token rows.
template <bool W8, int WARPS_M, int WARPS_N, int WARPS_K, int MT>
__global__ void __launch_bounds__(TC_THREADS, TC_MIN_BLOCKS) dense_tc_kernel(const TcParams p) {
  static_assert(WARPS_M * WARPS_N * WARPS_K == TC_WARPS, "four warps per CTA");
  constexpr int COOP_WARPS = WARPS_M * WARPS_N;
  constexpr int COOP_THREADS = COOP_WARPS * WARP;
  constexpr int CTA_N = WARPS_N * TC_WARP_N;
  constexpr int WARP_M = MT * TC_MMA_N;
  constexpr int CTA_M = WARPS_M * WARP_M;
  constexpr int W_STAGE_HALVES = CTA_N * TC_STAGE_PITCH;
  constexpr int X_STAGE_HALVES = CTA_M * TC_STAGE_PITCH;
  constexpr int K_STAGE_HALVES = W_STAGE_HALVES + X_STAGE_HALVES;
  constexpr int TOTAL_STAGE_HALVES = WARPS_K * K_STAGE_HALVES;
  constexpr int F16_LOADS = CTA_N * TC_VECS_PER_SEG / COOP_THREADS;
  constexpr int F16_ROWS_STEP = COOP_THREADS / TC_VECS_PER_SEG;
  constexpr int W8_LOADS = CTA_N * TC_W8_VECS_PER_SEG / COOP_THREADS;
  constexpr int W8_ROWS_STEP = COOP_THREADS / TC_W8_VECS_PER_SEG;
  constexpr int X_LOADS = CTA_M * TC_VECS_PER_SEG / COOP_THREADS;
  constexpr int X_ROWS_STEP = COOP_THREADS / TC_VECS_PER_SEG;
  static_assert(F16_LOADS * F16_ROWS_STEP == CTA_N, "f16 weight tile divides evenly");
  static_assert(W8_LOADS * W8_ROWS_STEP == CTA_N, "w8 weight tile divides evenly");
  static_assert(X_LOADS * X_ROWS_STEP == CTA_M, "activation tile divides evenly");
  static_assert(WARPS_K == 1 || WARPS_K * CTA_M * CTA_N * sizeof(float) <= TOTAL_STAGE_HALVES * sizeof(__half),
                "K-split partials fit in stage shared memory");

  __shared__ __align__(16) __half stage[TOTAL_STAGE_HALVES];
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int k_warp = warp / COOP_WARPS;
  const int coop_warp = warp % COOP_WARPS;
  const int warp_m = coop_warp / WARPS_N;
  const int warp_n = coop_warp % WARPS_N;
  const int coop_tid = coop_warp * WARP + lane;
  const int qp = (lane >> 2) & 3;
  const int qp_row = qp & 1;
  const int qp_k = qp >> 1;
  const int slot = tc_slot(lane);
  const int tile_base = blockIdx.x * CTA_N;
  __half *w_tile = stage + k_warp * K_STAGE_HALVES;
  __half *x_tile = w_tile + W_STAGE_HALVES;

  const int segments = p.k / TC_SEGMENT;
  const int max_steps = (segments + WARPS_K - 1) / WARPS_K;
  const int x_load_row = coop_tid / TC_VECS_PER_SEG;
  const int x_load_vec = coop_tid % TC_VECS_PER_SEG;
  const int f16_load_row = coop_tid / TC_VECS_PER_SEG;
  const int f16_load_vec = coop_tid % TC_VECS_PER_SEG;
  const int w8_load_row = coop_tid / TC_W8_VECS_PER_SEG;
  const int w8_load_vec = coop_tid % TC_W8_VECS_PER_SEG;

  float acc[MT][TC_MMA_N] = {};
  uint4 wv[F16_LOADS] = {};
  uint4 qv[W8_LOADS] = {};
  __half sc[W8_LOADS] = {};
  uint4 xv[X_LOADS] = {};

  const auto prefetch = [&](int seg) {
    if constexpr (W8) {
      const auto *qb = static_cast<const signed char *>(p.w);
#pragma unroll
      for (int m = 0; m < W8_LOADS; ++m) {
        const int row = min(tile_base + w8_load_row + m * W8_ROWS_STEP, p.n - 1);
        qv[m] = __ldg(reinterpret_cast<const uint4 *>(qb + (size_t)row * p.k + seg * TC_SEGMENT) + w8_load_vec);
        sc[m] = __ldg(p.scales + (size_t)row * segments + seg);
      }
    } else {
      const auto *wh = static_cast<const __half *>(p.w);
#pragma unroll
      for (int m = 0; m < F16_LOADS; ++m) {
        const int row = min(tile_base + f16_load_row + m * F16_ROWS_STEP, p.n - 1);
        wv[m] = __ldg(reinterpret_cast<const uint4 *>(wh + (size_t)row * p.k + seg * TC_SEGMENT) + f16_load_vec);
      }
    }
#pragma unroll
    for (int m = 0; m < X_LOADS; ++m) {
      const int tok = min(x_load_row + m * X_ROWS_STEP, p.tokens - 1);
      xv[m] = __ldg(reinterpret_cast<const uint4 *>(p.x + (size_t)tok * p.x_ld + seg * TC_SEGMENT) + x_load_vec);
    }
  };

  if (k_warp < segments) {
    prefetch(k_warp);
  }
  const __half *a_row = w_tile + (warp_n * TC_WARP_N + tc_tile_row(qp_row, slot)) * TC_STAGE_PITCH +
                        qp_k * TC_HALF_SEGMENT;
  const __half *b_base = x_tile + (warp_m * WARP_M + slot) * TC_STAGE_PITCH + qp_k * TC_HALF_SEGMENT;

  for (int s = 0; s < max_steps; ++s) {
    const int seg = k_warp + s * WARPS_K;
    if (s > 0) {
      tc_stage_sync<(COOP_WARPS > 1)>();
    }
    if (seg < segments) {
      if constexpr (W8) {
#pragma unroll
        for (int m = 0; m < W8_LOADS; ++m) {
          const __half2 sc2 = __half2half2(sc[m]);
          __half *dst = w_tile + (w8_load_row + m * W8_ROWS_STEP) * TC_STAGE_PITCH + w8_load_vec * W8_PER_VEC;
          *reinterpret_cast<uint4 *>(dst) = dequant_w8_half8(qv[m].x, qv[m].y, sc2);
          *reinterpret_cast<uint4 *>(dst + HALVES_PER_VEC) = dequant_w8_half8(qv[m].z, qv[m].w, sc2);
        }
      } else {
#pragma unroll
        for (int m = 0; m < F16_LOADS; ++m) {
          *reinterpret_cast<uint4 *>(w_tile + (f16_load_row + m * F16_ROWS_STEP) * TC_STAGE_PITCH +
                                     f16_load_vec * HALVES_PER_VEC) = wv[m];
        }
      }
#pragma unroll
      for (int m = 0; m < X_LOADS; ++m) {
        *reinterpret_cast<uint4 *>(x_tile + (x_load_row + m * X_ROWS_STEP) * TC_STAGE_PITCH +
                                   x_load_vec * HALVES_PER_VEC) = xv[m];
      }
    }
    tc_stage_sync<(COOP_WARPS > 1)>();
    const int next_seg = seg + WARPS_K;
    if (next_seg < segments) {
      prefetch(next_seg);
    }
    if (seg < segments) {
#pragma unroll
      for (int c = 0; c < TC_VECS_PER_HALF; ++c) {
        const uint4 av = *reinterpret_cast<const uint4 *>(a_row + c * HALVES_PER_VEC);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint4 bv = *reinterpret_cast<const uint4 *>(b_base + mt * TC_MMA_N * TC_STAGE_PITCH +
                                                            c * HALVES_PER_VEC);
          tc_mma_m8n8k4(acc[mt], av.x, av.y, bv.x, bv.y);
          tc_mma_m8n8k4(acc[mt], av.z, av.w, bv.z, bv.w);
        }
      }
    }
  }

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int i = 0; i < TC_MMA_N; ++i) {
      acc[mt][i] += __shfl_xor_sync(FULL_MASK, acc[mt][i], 8);
    }
  }

  if constexpr (WARPS_K == 1) {
    if (qp_k == 0) {
#pragma unroll
      for (int i = 0; i < TC_MMA_N; ++i) {
        const int r = warp_n * TC_WARP_N + tc_tile_row(qp_row, tc_acc_row(lane, i));
        const int row = tile_base + r;
        if (row < p.n) {
          const float b = p.bias != nullptr ? __half2float(p.bias[row]) : 0.0f;
          const int t_col = tc_acc_col(lane, i);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const int t = warp_m * WARP_M + mt * TC_MMA_N + t_col;
            if (t < p.tokens) {
              p.y[(size_t)t * p.y_ld + row] = __float2half_rn(saturate_f16(acc[mt][i] + b));
            }
          }
        }
      }
    }
  } else {
    __syncthreads();
    float *partial = reinterpret_cast<float *>(stage);
    if (qp_k == 0) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int i = 0; i < TC_MMA_N; ++i) {
          const int r = warp_n * TC_WARP_N + tc_tile_row(qp_row, tc_acc_row(lane, i));
          const int t = warp_m * WARP_M + mt * TC_MMA_N + tc_acc_col(lane, i);
          partial[(k_warp * CTA_M + t) * CTA_N + r] = acc[mt][i];
        }
      }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < CTA_M * CTA_N; idx += TC_THREADS) {
      const int r = idx % CTA_N;
      const int t = idx / CTA_N;
      const int row = tile_base + r;
      if (t >= p.tokens || row >= p.n) {
        continue;
      }
      float sum = 0.0f;
#pragma unroll
      for (int ks = 0; ks < WARPS_K; ++ks) {
        sum += partial[(ks * CTA_M + t) * CTA_N + r];
      }
      if (p.bias != nullptr) {
        sum += __half2float(p.bias[row]);
      }
      p.y[(size_t)t * p.y_ld + row] = __float2half_rn(saturate_f16(sum));
    }
  }
}

template <bool W8, int WARPS_M, int WARPS_N, int WARPS_K, int MT>
int launch_tc_cfg(const TcParams &p, cudaStream_t s) {
  constexpr int CTA_N = WARPS_N * TC_WARP_N;
  const int blocks = (p.n + CTA_N - 1) / CTA_N;
  dense_tc_kernel<W8, WARPS_M, WARPS_N, WARPS_K, MT><<<blocks, TC_THREADS, 0, s>>>(p);
  return launch_status();
}

template <bool W8> int dispatch_tc(const TcParams &p, cudaStream_t s) {
  if (p.tokens <= 8) {
    return launch_tc_cfg<W8, 1, 1, 4, 1>(p, s);
  }
  if (p.tokens <= 16) {
    return p.n >= TC_N_MEDIUM ? launch_tc_cfg<W8, 1, 2, 2, 2>(p, s) : launch_tc_cfg<W8, 1, 1, 4, 2>(p, s);
  }
  if (p.tokens <= 32) {
    if (p.n >= TC_N_WIDE) {
      return launch_tc_cfg<W8, 1, 4, 1, 4>(p, s);
    }
    return p.n >= TC_N_SMALL ? launch_tc_cfg<W8, 1, 2, 2, 4>(p, s) : launch_tc_cfg<W8, 1, 1, 4, 4>(p, s);
  }
  return p.n >= TC_N_MEDIUM ? launch_tc_cfg<W8, 2, 2, 1, 4>(p, s) : launch_tc_cfg<W8, 2, 1, 2, 4>(p, s);
}

#define GLM5_DENSE_LAUNCH_TOKENS(KERNEL, LANES, PARAMS, BLOCKS, STREAM)                                              \
  switch ((PARAMS).tokens) {                                                                                         \
  case 1: KERNEL<LANES, 1><<<BLOCKS, GEMV_THREADS, 0, STREAM>>>(PARAMS); break;                                      \
  case 2: KERNEL<LANES, 2><<<BLOCKS, GEMV_THREADS, 0, STREAM>>>(PARAMS); break;                                      \
  case 3: KERNEL<LANES, 3><<<BLOCKS, GEMV_THREADS, 0, STREAM>>>(PARAMS); break;                                      \
  case 4: KERNEL<LANES, 4><<<BLOCKS, GEMV_THREADS, 0, STREAM>>>(PARAMS); break;                                      \
  case 5: KERNEL<LANES, 5><<<BLOCKS, GEMV_THREADS, 0, STREAM>>>(PARAMS); break;                                      \
  case 6: KERNEL<LANES, 6><<<BLOCKS, GEMV_THREADS, 0, STREAM>>>(PARAMS); break;                                      \
  case 7: KERNEL<LANES, 7><<<BLOCKS, GEMV_THREADS, 0, STREAM>>>(PARAMS); break;                                      \
  case 8: KERNEL<LANES, 8><<<BLOCKS, GEMV_THREADS, 0, STREAM>>>(PARAMS); break;                                      \
  default: return static_cast<int>(cudaErrorInvalidValue);                                                           \
  }

#define GLM5_DENSE_LAUNCH_LANES(LAUNCH, LANES, PARAMS, STREAM)                                                       \
  switch (LANES) {                                                                                                   \
  case 1: return LAUNCH<1>(PARAMS, STREAM);                                                                          \
  case 2: return LAUNCH<2>(PARAMS, STREAM);                                                                          \
  case 4: return LAUNCH<4>(PARAMS, STREAM);                                                                          \
  case 8: return LAUNCH<8>(PARAMS, STREAM);                                                                          \
  case 16: return LAUNCH<16>(PARAMS, STREAM);                                                                        \
  case 32: return LAUNCH<32>(PARAMS, STREAM);                                                                        \
  default: return static_cast<int>(cudaErrorInvalidValue);                                                           \
  }

template <int LANES> int launch_exact_lanes(const DenseParams &p, cudaStream_t s) {
  constexpr int ROWS_PER_BLOCK = GEMV_THREADS / LANES;
  const int blocks = (p.n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
  GLM5_DENSE_LAUNCH_TOKENS(exact_lanes_kernel, LANES, p, blocks, s)
  return launch_status();
}

template <int LANES> int launch_exact_tiled(const DenseParams &p, cudaStream_t s) {
  constexpr int ROWS_PER_BLOCK = GEMV_THREADS / LANES * TILE_ROWS;
  const int blocks = (p.n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
  GLM5_DENSE_LAUNCH_TOKENS(exact_tiled_kernel, LANES, p, blocks, s)
  return launch_status();
}

template <int LANES> int launch_w8(const W8Params &p, cudaStream_t s) {
  constexpr int ROWS_PER_BLOCK = GEMV_THREADS / LANES * TILE_ROWS;
  const int blocks = (p.n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
  GLM5_DENSE_LAUNCH_TOKENS(w8_kernel, LANES, p, blocks, s)
  return launch_status();
}

int dispatch_exact_lanes_once(const DenseParams &p, int lanes, cudaStream_t s) {
  GLM5_DENSE_LAUNCH_LANES(launch_exact_lanes, lanes, p, s)
}

int dispatch_exact_tiled_once(const DenseParams &p, int lanes, cudaStream_t s) {
  GLM5_DENSE_LAUNCH_LANES(launch_exact_tiled, lanes, p, s)
}

int dispatch_w8_once(const W8Params &p, int lanes, cudaStream_t s) {
  GLM5_DENSE_LAUNCH_LANES(launch_w8, lanes, p, s)
}

int dispatch_exact_lanes(const DenseParams &p, int lanes, cudaStream_t s) {
  for (int t0 = 0; t0 < p.tokens; t0 += SIMT_MAX_TOKENS) {
    DenseParams sub = p;
    sub.x = p.x + static_cast<size_t>(t0) * p.x_ld;
    sub.y = p.y + static_cast<size_t>(t0) * p.y_ld;
    sub.tokens = p.tokens - t0 < SIMT_MAX_TOKENS ? p.tokens - t0 : SIMT_MAX_TOKENS;
    const int err = dispatch_exact_lanes_once(sub, lanes, s);
    if (err != 0) {
      return err;
    }
  }
  return 0;
}

int dispatch_exact_tiled(const DenseParams &p, int lanes, cudaStream_t s) {
  for (int t0 = 0; t0 < p.tokens; t0 += SIMT_MAX_TOKENS) {
    DenseParams sub = p;
    sub.x = p.x + static_cast<size_t>(t0) * p.x_ld;
    sub.y = p.y + static_cast<size_t>(t0) * p.y_ld;
    sub.tokens = p.tokens - t0 < SIMT_MAX_TOKENS ? p.tokens - t0 : SIMT_MAX_TOKENS;
    const int err = dispatch_exact_tiled_once(sub, lanes, s);
    if (err != 0) {
      return err;
    }
  }
  return 0;
}

int dispatch_w8_gemv(const W8Params &p, int lanes, cudaStream_t s) {
  for (int t0 = 0; t0 < p.tokens; t0 += SIMT_MAX_TOKENS) {
    W8Params sub = p;
    sub.x = p.x + static_cast<size_t>(t0) * p.x_ld;
    sub.y = p.y + static_cast<size_t>(t0) * p.y_ld;
    sub.tokens = p.tokens - t0 < SIMT_MAX_TOKENS ? p.tokens - t0 : SIMT_MAX_TOKENS;
    const int err = dispatch_w8_once(sub, lanes, s);
    if (err != 0) {
      return err;
    }
  }
  return 0;
}

#undef GLM5_DENSE_LAUNCH_LANES
#undef GLM5_DENSE_LAUNCH_TOKENS

} // namespace

extern "C" int32_t mistralrs_v100_glm5_dense_max_rows() { return MAX_TOKENS; }

extern "C" int32_t mistralrs_v100_glm5_dense_w8_group() { return W8_GROUP; }

extern "C" int mistralrs_v100_glm5_dense_exact(const DenseParams *params, int32_t kernel, int64_t stream) {
  const DenseParams p = *params;
  if (p.tokens < 1 || p.tokens > MAX_TOKENS || p.n < 1 || p.k < HALVES_PER_VEC || p.k % HALVES_PER_VEC != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (kernel == KERNEL_TC) {
    if (p.tokens >= TC_MIN_TOKENS && p.k % TC_SEGMENT == 0) {
      const TcParams tc = {p.x, p.w, nullptr, p.bias, p.y, p.x_ld, p.y_ld, p.n, p.k, p.tokens};
      return dispatch_tc<false>(tc, s);
    }
    const int lanes = lanes_for(p.k / HALVES_PER_VEC);
    return p.tokens >= TC_MIN_TOKENS ? dispatch_exact_tiled(p, lanes, s) : dispatch_exact_lanes(p, lanes, s);
  }
  const int lanes = lanes_for(p.k / HALVES_PER_VEC);
  if (kernel == KERNEL_LANES) {
    return dispatch_exact_lanes(p, lanes, s);
  }
  if (kernel == KERNEL_TILED) {
    return dispatch_exact_tiled(p, lanes, s);
  }
  return static_cast<int>(cudaErrorInvalidValue);
}

extern "C" int mistralrs_v100_glm5_dense_w8(const W8Params *params, int32_t kernel, int64_t stream) {
  const W8Params p = *params;
  if (p.tokens < 1 || p.tokens > MAX_TOKENS || p.n < 1 || p.k < W8_GROUP || p.k % W8_GROUP != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (kernel == W8_KERNEL_TC) {
    if (p.tokens >= TC_MIN_TOKENS) {
      const TcParams tc = {p.x, p.q, p.scales, p.bias, p.y, p.x_ld, p.y_ld, p.n, p.k, p.tokens};
      return dispatch_tc<true>(tc, s);
    }
    return dispatch_w8_gemv(p, lanes_for(p.k / W8_PER_VEC), s);
  }
  if (kernel == W8_KERNEL_GEMV) {
    return dispatch_w8_gemv(p, lanes_for(p.k / W8_PER_VEC), s);
  }
  return static_cast<int>(cudaErrorInvalidValue);
}

// w: [n, k] f16 with k a multiple of 64; q: [n, k] int8; scales: [n, k / 64] f16.
extern "C" int mistralrs_v100_glm5_dense_w8_quantize(const __half *w, signed char *q, __half *scales, int32_t n, int32_t k,
                                                     int64_t stream) {
  if (n < 1 || k < W8_GROUP || k % W8_GROUP != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const size_t groups = static_cast<size_t>(n) * (k / W8_GROUP);
  const unsigned int blocks = static_cast<unsigned int>((groups + QUANT_WARPS - 1) / QUANT_WARPS);
  w8_quantize_kernel<<<blocks, QUANT_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(w, q, scales, groups);
  return launch_status();
}

// q: [n, k] int8 with k a multiple of 64; scales: [n, k / 64] f16; out: [n, k] f16.
extern "C" int mistralrs_v100_glm5_dense_w8_dequant_f16(const signed char *q, const __half *scales, __half *out,
                                                        int32_t n, int32_t k, int64_t stream) {
  if (n < 1 || k < W8_GROUP || k % W8_GROUP != 0 ||
      (reinterpret_cast<uintptr_t>(q) & W8_DEQUANT_ALIGN_MASK) != 0 ||
      (reinterpret_cast<uintptr_t>(out) & VEC_ALIGN_MASK) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const size_t total_vecs = static_cast<size_t>(n) * static_cast<size_t>(k / HALVES_PER_VEC);
  const size_t needed = (total_vecs + DEQUANT_THREADS - 1) / DEQUANT_THREADS;
  const unsigned int blocks =
      static_cast<unsigned int>(needed < DEQUANT_MAX_BLOCKS ? needed : DEQUANT_MAX_BLOCKS);
  w8_dequant_f16_kernel<<<blocks, DEQUANT_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(q, scales, out,
                                                                                                total_vecs);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_silu_mul_clamped(const void *gate, const void *up, void *out, size_t count,
                                                    float limit, int64_t stream) {
  if (count == 0) {
    return 0;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const auto *gp = static_cast<const __half *>(gate);
  const auto *up_p = static_cast<const __half *>(up);
  auto *op = static_cast<__half *>(out);
  const bool aligned =
      ((reinterpret_cast<uintptr_t>(gp) | reinterpret_cast<uintptr_t>(up_p) | reinterpret_cast<uintptr_t>(op)) &
       VEC_ALIGN_MASK) == 0;
  const bool clamped = std::isfinite(limit);
  if (aligned && count >= HALVES_PER_VEC) {
    const unsigned int blocks = swiglu_blocks((count + HALVES_PER_VEC - 1) / HALVES_PER_VEC);
    if (clamped) {
      silu_mul_clamped_split_vec_kernel<true><<<blocks, SWIGLU_THREADS, 0, s>>>(gp, up_p, op, count, limit);
    } else {
      silu_mul_clamped_split_vec_kernel<false><<<blocks, SWIGLU_THREADS, 0, s>>>(gp, up_p, op, count, limit);
    }
  } else {
    const unsigned int blocks = swiglu_blocks(count);
    if (clamped) {
      silu_mul_clamped_split_scalar_kernel<true><<<blocks, SWIGLU_THREADS, 0, s>>>(gp, up_p, op, count, limit);
    } else {
      silu_mul_clamped_split_scalar_kernel<false><<<blocks, SWIGLU_THREADS, 0, s>>>(gp, up_p, op, count, limit);
    }
  }
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_silu_mul_clamped_packed(const void *gate_up, void *out, size_t rows, size_t inter,
                                                           float limit, int64_t stream) {
  if (rows == 0 || inter == 0) {
    return 0;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const auto *src = static_cast<const __half *>(gate_up);
  auto *dst = static_cast<__half *>(out);
  const bool aligned = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & VEC_ALIGN_MASK) == 0;
  const bool clamped = std::isfinite(limit);
  if (aligned && inter % HALVES_PER_VEC == 0) {
    const size_t inter_vecs = inter / HALVES_PER_VEC;
    const unsigned int blocks = swiglu_blocks(rows * inter_vecs);
    if (clamped) {
      silu_mul_clamped_packed_vec_kernel<true><<<blocks, SWIGLU_THREADS, 0, s>>>(src, dst, rows, inter_vecs, limit);
    } else {
      silu_mul_clamped_packed_vec_kernel<false><<<blocks, SWIGLU_THREADS, 0, s>>>(src, dst, rows, inter_vecs, limit);
    }
  } else {
    const unsigned int blocks = swiglu_blocks(rows * inter);
    if (clamped) {
      silu_mul_clamped_packed_scalar_kernel<true><<<blocks, SWIGLU_THREADS, 0, s>>>(src, dst, rows, inter, limit);
    } else {
      silu_mul_clamped_packed_scalar_kernel<false><<<blocks, SWIGLU_THREADS, 0, s>>>(src, dst, rows, inter, limit);
    }
  }
  return launch_status();
}
