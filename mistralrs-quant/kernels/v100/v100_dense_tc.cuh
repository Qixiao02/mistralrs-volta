// SM70 tensor-core f16 and W8A16 projections for 2 to 64 decode/verify rows, plus W8 M=1 GEMV and online quantization.
#pragma once

#include <cmath>

#include "v100_dense_gemv.cuh"

namespace v100_tc {

constexpr int WARP = 32;
constexpr int QUAD_PAIRS_PER_WARP = 4;
constexpr int ROW_QUAD_PAIRS = 2;
constexpr int K_QUAD_PAIRS = 2;
constexpr int ROWS_PER_QUAD_PAIR = 8;
constexpr int TILE_ROWS = ROW_QUAD_PAIRS * ROWS_PER_QUAD_PAIR;
constexpr int CTA_ROWS_MED = 32;
constexpr int CTA_ROWS_WIDE40 = 40;
constexpr int CTA_ROWS_LARGE = 64;
constexpr int MED_N_THRESHOLD = 2048;
constexpr int WIDE40_MIN_N = 2560;
constexpr int LARGE_N_THRESHOLD = 4096;
constexpr int NARROW_MAX_N = 1024;
constexpr int NARROW_BATCH64_MAX_N = 256;
constexpr int NARROW_THRESHOLD_K = 1024;
constexpr int TOKEN_COLS = ROWS_PER_QUAD_PAIR;
constexpr int BATCH32_COLS = 32;
constexpr int BATCH40_COLS = 40;
constexpr int BATCH64_COLS = 64;
constexpr int MAX_TOKENS = BATCH64_COLS;
constexpr int W8_MAX_TOKENS = 512;
constexpr int MIN_TOKENS = 2;
constexpr int WARPS = 4;
constexpr int WIDE_WARPS = 8;
constexpr int THREADS = WARPS * WARP;
constexpr int WIDE_THREADS = WIDE_WARPS * WARP;
constexpr int MIN_BLOCKS_8 = 3;
constexpr int MIN_BLOCKS_BATCH = 4;
constexpr int MIN_BLOCKS_WIDE_GLU = 3;
constexpr int MIN_BLOCKS_40_K128 = 2;
constexpr int NARROW_MIN_BLOCKS = 2;
constexpr int K_SPLITS_8 = WARPS * K_QUAD_PAIRS;
constexpr int SEGMENT = 64;
constexpr int HALF_SEGMENT = SEGMENT / K_QUAD_PAIRS;
constexpr int VECS_PER_SEGMENT = SEGMENT / v100_gemv::HALVES_PER_VEC;
constexpr int VECS_PER_HALF_SEGMENT = HALF_SEGMENT / v100_gemv::HALVES_PER_VEC;
// 144-byte pitch shifts each row by 4 shared-memory banks so all 8 lanes of a quad-pair load conflict-free.
constexpr int STAGE_PITCH = SEGMENT + v100_gemv::HALVES_PER_VEC;
constexpr int W8_U4_F16_VECS = 2;
constexpr int K128_W8_ALIGN = W8_U4_F16_VECS * v100_gemv::HALVES_PER_VEC;
constexpr int K128_SEGMENT = 128;
constexpr int K128_PITCH = K128_SEGMENT + v100_gemv::HALVES_PER_VEC;
constexpr int K128_F16_VECS = K128_SEGMENT / v100_gemv::HALVES_PER_VEC;
constexpr int K128_W8_U4_VECS = K128_F16_VECS / W8_U4_F16_VECS;
constexpr int LOADS_W_8 = TILE_ROWS * SEGMENT / (v100_gemv::HALVES_PER_VEC * WARP);
constexpr int LOADS_X_8 = TOKEN_COLS * SEGMENT / (v100_gemv::HALVES_PER_VEC * WARP);
constexpr int ROWS_PER_LOAD = WARP / VECS_PER_SEGMENT;
constexpr int WARP_STAGE_HALVES = (TILE_ROWS + TOKEN_COLS) * STAGE_PITCH;
constexpr int STAGE8_HALVES = WARPS * WARP_STAGE_HALVES;
constexpr int STAGE64_HALVES = (TILE_ROWS + BATCH64_COLS) * STAGE_PITCH;
constexpr int LOADS_X_64 = BATCH64_COLS * VECS_PER_SEGMENT / THREADS;
constexpr int WIDE8_ROWS = CTA_ROWS_LARGE;
constexpr int WIDE8_ROW_BLOCKS = WIDE8_ROWS / TILE_ROWS;
constexpr int WIDE8_K_BLKS = WIDE_WARPS / WIDE8_ROW_BLOCKS;
constexpr int WIDE8_K_SPLITS = WIDE8_K_BLKS * K_QUAD_PAIRS;
constexpr int WIDE8_SLICE_HALVES = SEGMENT / WIDE8_K_SPLITS;
constexpr int WIDE8_SLICE_VECS = WIDE8_SLICE_HALVES / v100_gemv::HALVES_PER_VEC;
constexpr int WIDE8_W_LOADS = (WIDE8_ROWS * VECS_PER_SEGMENT) / WIDE_THREADS;
constexpr int WIDE8_X_VECS = TOKEN_COLS * VECS_PER_SEGMENT;
constexpr int WIDE8_STAGE_HALVES = (WIDE8_ROWS + TOKEN_COLS) * STAGE_PITCH;
constexpr int WIDE8_K128_SLICE_HALVES = K128_SEGMENT / WIDE8_K_SPLITS;
constexpr int WIDE8_K128_SLICE_VECS = WIDE8_K128_SLICE_HALVES / v100_gemv::HALVES_PER_VEC;
constexpr int WIDE8_W_K128_LOADS = (WIDE8_ROWS * K128_W8_U4_VECS) / WIDE_THREADS;
constexpr int WIDE8_X_K128_VECS = TOKEN_COLS * K128_F16_VECS;
constexpr int WIDE8_K128_STAGE_HALVES = (WIDE8_ROWS + TOKEN_COLS) * K128_PITCH;
constexpr int WIDE40_WARPS = 10;
constexpr int WIDE40_THREADS = WIDE40_WARPS * WARP;
constexpr int WIDE40_MIN_BLOCKS = 3;
constexpr int WIDE40_ROW_BLOCKS = CTA_ROWS_WIDE40 / ROWS_PER_QUAD_PAIR;
constexpr int WIDE40_K_BLKS = WIDE40_WARPS / WIDE40_ROW_BLOCKS;
constexpr int WIDE40_K_SPLITS = WIDE40_K_BLKS * QUAD_PAIRS_PER_WARP;
constexpr int WIDE40_SLICE_HALVES = K128_SEGMENT / WIDE40_K_SPLITS;
constexpr int WIDE40_SLICE_VECS = WIDE40_SLICE_HALVES / v100_gemv::HALVES_PER_VEC;
constexpr int WIDE40_STAGE_HALVES = (CTA_ROWS_WIDE40 + TOKEN_COLS) * K128_PITCH;
constexpr int NARROW_ROWS = ROWS_PER_QUAD_PAIR;
constexpr int NARROW_SEGMENT = 256;
constexpr int NARROW_K_SPLITS = WIDE_WARPS;
constexpr int NARROW_THREADS = WIDE_THREADS;
constexpr int NARROW_VECS_PER_SEG = NARROW_SEGMENT / v100_gemv::HALVES_PER_VEC;
constexpr int NARROW_W8_U4_VECS = NARROW_VECS_PER_SEG / W8_U4_F16_VECS;
constexpr int NARROW_SLICE_HALVES = NARROW_SEGMENT / NARROW_K_SPLITS;
constexpr int NARROW_SLICE_VECS = NARROW_SLICE_HALVES / v100_gemv::HALVES_PER_VEC;
constexpr int NARROW_TAIL_VECS = NARROW_SLICE_VECS / QUAD_PAIRS_PER_WARP;
constexpr int NARROW_PITCH = NARROW_SEGMENT + v100_gemv::HALVES_PER_VEC;
constexpr int NARROW_W8_U4_LOADS = NARROW_ROWS * NARROW_W8_U4_VECS;
constexpr int NARROW_W_LOADS = (NARROW_ROWS * NARROW_VECS_PER_SEG) / NARROW_THREADS;
constexpr int NARROW_X_LOADS = (BATCH40_COLS * NARROW_VECS_PER_SEG) / NARROW_THREADS;
constexpr int NARROW_STAGE_HALVES = (NARROW_ROWS + BATCH40_COLS) * NARROW_PITCH;
constexpr int NARROW32_X_LOADS = (BATCH32_COLS * NARROW_VECS_PER_SEG) / NARROW_THREADS;
constexpr int NARROW32_STAGE_HALVES = (NARROW_ROWS + BATCH32_COLS) * NARROW_PITCH;
constexpr int NARROW8_SLICE_HALVES = SEGMENT / QUAD_PAIRS_PER_WARP;
constexpr int NARROW8_SLICE_VECS = NARROW8_SLICE_HALVES / v100_gemv::HALVES_PER_VEC;
constexpr int NARROW8_LOADS_W = (NARROW_ROWS * VECS_PER_SEGMENT) / WARP;
constexpr int NARROW8_LOADS_X = (TOKEN_COLS * VECS_PER_SEGMENT) / WARP;
constexpr int NARROW8_WARP_STAGE_HALVES = (NARROW_ROWS + TOKEN_COLS) * STAGE_PITCH;
constexpr int NARROW8_STAGE_HALVES = WARPS * NARROW8_WARP_STAGE_HALVES;
constexpr int SHFL_QP_STEP0 = 4;
constexpr int SHFL_QP_STEP1 = 8;
constexpr int QUANT_THREADS = 256;
constexpr int DEQUANT_THREADS = 256;
constexpr size_t MAX_DEQUANT_BLOCKS = 65535;
constexpr float W8_MAX_Q = 127.0f;
constexpr unsigned int I8_SIGN_XOR = 0x80808080u;
constexpr unsigned int F16_EXP1024_PACKED = 0x64646464u;
constexpr unsigned int F16_BIAS1152_PACKED = 0x64806480u;
constexpr unsigned int PRMT_LO_PAIR = 0x5140u;
constexpr unsigned int PRMT_HI_PAIR = 0x7362u;

constexpr int batch_cta_warps(int cta_rows) { return cta_rows >= CTA_ROWS_MED ? WIDE_WARPS : WARPS; }
constexpr int batch_cta_threads(int cta_rows) { return batch_cta_warps(cta_rows) * WARP; }
constexpr int batch_min_blocks(int cta_rows, bool glu) {
  return (cta_rows >= CTA_ROWS_MED && glu) ? MIN_BLOCKS_WIDE_GLU : MIN_BLOCKS_BATCH;
}
constexpr int batch40_k128_min_blocks(int) { return MIN_BLOCKS_40_K128; }

static_assert(K_SPLITS_8 * TOKEN_COLS * TILE_ROWS * sizeof(float) <= STAGE8_HALVES * sizeof(__half),
              "M<=8 K-split partial sums fit inside stage shared memory");
static_assert(BATCH64_COLS * TILE_ROWS * sizeof(float) <= STAGE64_HALVES * sizeof(__half),
              "M<=64 output tile fits inside stage shared memory");
static_assert(WIDE8_ROW_BLOCKS * WIDE8_K_BLKS == WIDE_WARPS, "wide M<=8 warps cover row and K blocks");
static_assert(WIDE8_W_LOADS * WIDE_THREADS == WIDE8_ROWS * VECS_PER_SEGMENT, "wide M<=8 W tile splits evenly");
static_assert(WIDE8_X_VECS <= WIDE_THREADS, "wide M<=8 X tile loads in one pass");
static_assert(WIDE8_SLICE_VECS * WIDE8_K_SPLITS == VECS_PER_SEGMENT, "wide M<=8 K slice splits evenly");
static_assert(TOKEN_COLS % (WIDE_THREADS / WIDE8_ROWS) == 0, "wide M<=8 token cols split evenly across threads");
static_assert(WIDE8_K_SPLITS * TOKEN_COLS * WIDE8_ROWS * sizeof(float) <= WIDE8_STAGE_HALVES * sizeof(__half),
              "wide M<=8 K-split partial sums fit inside stage shared memory");
static_assert(K128_W8_U4_VECS * W8_U4_F16_VECS == K128_F16_VECS, "K128 W8 uint4 vectors cover segment");
static_assert(WIDE8_W_K128_LOADS * WIDE_THREADS == WIDE8_ROWS * K128_W8_U4_VECS,
              "wide M<=8 W8 K128 tile splits evenly");
static_assert(WIDE8_X_K128_VECS <= WIDE_THREADS, "wide M<=8 X K128 tile loads in one pass");
static_assert(WIDE8_K128_SLICE_VECS * WIDE8_K_SPLITS == K128_F16_VECS, "wide M<=8 K128 slice splits evenly");
static_assert(WIDE8_K_SPLITS * TOKEN_COLS * WIDE8_ROWS * sizeof(float) <= WIDE8_K128_STAGE_HALVES * sizeof(__half),
              "wide M<=8 K128 partial sums fit inside stage shared memory");
static_assert(WIDE40_ROW_BLOCKS * WIDE40_K_BLKS == WIDE40_WARPS, "wide40 warps cover row and K blocks");
static_assert(CTA_ROWS_WIDE40 * K128_W8_U4_VECS == WIDE40_THREADS, "wide40 W8 K128 loads 1 uint4 per thread");
static_assert(WIDE8_X_K128_VECS <= WIDE40_THREADS, "wide40 X K128 tile loads in one pass");
static_assert(WIDE40_SLICE_VECS * WIDE40_K_SPLITS == K128_F16_VECS, "wide40 K128 slice splits evenly");
static_assert(TOKEN_COLS * CTA_ROWS_WIDE40 == WIDE40_THREADS, "wide40 epilogue maps 1 output per thread");
static_assert(WIDE40_K_BLKS * TOKEN_COLS * CTA_ROWS_WIDE40 * sizeof(float) <= WIDE40_STAGE_HALVES * sizeof(__half),
              "wide40 K-split partial sums fit inside stage shared memory");
static_assert(NARROW_W_LOADS * NARROW_THREADS == NARROW_ROWS * NARROW_VECS_PER_SEG, "narrow W tile splits evenly");
static_assert(NARROW_W8_U4_LOADS <= NARROW_THREADS, "narrow W8 K256 tile loads in one pass");
static_assert(NARROW_X_LOADS * NARROW_THREADS == BATCH40_COLS * NARROW_VECS_PER_SEG, "narrow X40 tile splits evenly");
static_assert(NARROW_TAIL_VECS * QUAD_PAIRS_PER_WARP == NARROW_SLICE_VECS,
              "narrow tail K slice splits evenly across quad-pairs");
static_assert(NARROW_K_SPLITS * BATCH40_COLS * NARROW_ROWS * sizeof(float) <= NARROW_STAGE_HALVES * sizeof(__half),
              "narrow M<=40 K-split partial sums fit inside stage shared memory");
static_assert(NARROW32_X_LOADS * NARROW_THREADS == BATCH32_COLS * NARROW_VECS_PER_SEG, "narrow X32 tile splits evenly");
static_assert(NARROW_K_SPLITS * BATCH32_COLS * NARROW_ROWS * sizeof(float) <= NARROW32_STAGE_HALVES * sizeof(__half),
              "narrow M<=32 K-split partial sums fit inside stage shared memory");
static_assert(NARROW8_LOADS_W * WARP == NARROW_ROWS * VECS_PER_SEGMENT, "narrow M<=8 W tile splits evenly");
static_assert(NARROW8_LOADS_X * WARP == TOKEN_COLS * VECS_PER_SEGMENT, "narrow M<=8 X tile splits evenly");
static_assert(NARROW8_SLICE_VECS * QUAD_PAIRS_PER_WARP == VECS_PER_SEGMENT, "narrow M<=8 K slice splits evenly");
static_assert(WARPS * TOKEN_COLS * NARROW_ROWS * sizeof(float) <= NARROW8_STAGE_HALVES * sizeof(__half),
              "narrow M<=8 partial sums fit inside stage shared memory");

inline bool applies(int tokens, int k) {
  return tokens >= MIN_TOKENS && tokens <= MAX_TOKENS && k > 0 && k % v100_gemv::HALVES_PER_VEC == 0;
}

inline bool w8_u4_aligned(const void *w, int k) {
  return k % K128_W8_ALIGN == 0 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0u;
}

__device__ __forceinline__ void mma_m8n8k4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  __trap();
#endif
}

__device__ __forceinline__ int slot_of(int lane) { return (lane & 3) + 4 * (lane >> 4); }
__device__ __forceinline__ int acc_row(int lane, int i) { return (lane & 1) + (i & 2) + 4 * (lane >> 4); }
__device__ __forceinline__ int acc_col(int lane, int i) { return ((lane >> 1) & 1) * 2 + (i & 1) + ((i >> 2) & 1) * 4; }
__device__ __forceinline__ int tile_row_of(int qp_row, int slot) { return (slot & 3) + 4 * qp_row + 8 * (slot >> 2); }

// Bit-exact for s in [-128, 127]: f16(1024 + (s ^ 0x80)) - 1152.0 == float(s); all-zero qw unpacks to +0.0f.
__device__ __forceinline__ uint4 unpack_i8x8_to_f16(uint2 qw) {
  const uint32_t ux = qw.x ^ I8_SIGN_XOR;
  const uint32_t uy = qw.y ^ I8_SIGN_XOR;
  const uint32_t h0_u = __byte_perm(ux, F16_EXP1024_PACKED, PRMT_LO_PAIR);
  const uint32_t h1_u = __byte_perm(ux, F16_EXP1024_PACKED, PRMT_HI_PAIR);
  const uint32_t h2_u = __byte_perm(uy, F16_EXP1024_PACKED, PRMT_LO_PAIR);
  const uint32_t h3_u = __byte_perm(uy, F16_EXP1024_PACKED, PRMT_HI_PAIR);
  const uint32_t bias_u = F16_BIAS1152_PACKED;
  const __half2 bias = *reinterpret_cast<const __half2 *>(&bias_u);
  uint4 out;
  __half2 *h = reinterpret_cast<__half2 *>(&out);
  h[0] = __hsub2(*reinterpret_cast<const __half2 *>(&h0_u), bias);
  h[1] = __hsub2(*reinterpret_cast<const __half2 *>(&h1_u), bias);
  h[2] = __hsub2(*reinterpret_cast<const __half2 *>(&h2_u), bias);
  h[3] = __hsub2(*reinterpret_cast<const __half2 *>(&h3_u), bias);
  return out;
}

__device__ __forceinline__ float dot8_i8_f16(uint2 qw, const uint4 &x) {
  return v100_gemv::dot8(unpack_i8x8_to_f16(qw), x);
}

template <bool W8>
struct RawWVec {
  using Type = uint4;
};
template <>
struct RawWVec<true> {
  using Type = uint2;
};

template <bool W8, bool STREAM = false>
__device__ __forceinline__ typename RawWVec<W8>::Type load_w_raw(const void *w, int row, int k, int col) {
  if constexpr (W8) {
    if (col >= k) {
      return make_uint2(0, 0);
    }
    const int8_t *wi = static_cast<const int8_t *>(w);
    const uint2 *ptr = reinterpret_cast<const uint2 *>(wi + (size_t)row * k + col);
    if constexpr (STREAM) {
      return __ldcs(ptr);
    } else {
      return __ldg(ptr);
    }
  } else {
    if (col >= k) {
      return make_uint4(0, 0, 0, 0);
    }
    const __half *wh = static_cast<const __half *>(w);
    const uint4 *ptr = reinterpret_cast<const uint4 *>(wh + (size_t)row * k + col);
    if constexpr (STREAM) {
      return __ldcs(ptr);
    } else {
      return __ldg(ptr);
    }
  }
}

template <bool W8>
__device__ __forceinline__ uint4 unpack_w_raw(const typename RawWVec<W8>::Type &raw) {
  if constexpr (W8) {
    return unpack_i8x8_to_f16(raw);
  } else {
    return raw;
  }
}

template <bool STREAM>
__device__ __forceinline__ uint4 load_w8_u4(const void *w, int row, int k, int col) {
  if (col >= k) {
    return make_uint4(0, 0, 0, 0);
  }
  const int8_t *wi = static_cast<const int8_t *>(w);
  const uint4 *ptr = reinterpret_cast<const uint4 *>(wi + (size_t)row * k + col);
  if constexpr (STREAM) {
    return __ldcs(ptr);
  } else {
    return __ldg(ptr);
  }
}

__device__ __forceinline__ void store_w8_u4_unpacked(__half *dst, uint4 raw) {
  uint4 *out = reinterpret_cast<uint4 *>(dst);
  out[0] = unpack_i8x8_to_f16(make_uint2(raw.x, raw.y));
  out[1] = unpack_i8x8_to_f16(make_uint2(raw.z, raw.w));
}

struct SplitRow {
  __half *dst;
  int width;
};

__device__ __forceinline__ SplitRow resolve_split_row(const SplitOut &out, int row) {
  __half *dst = out.ptr[0];
  int first = 0;
  int width = out.start[1];
#pragma unroll
  for (int p = 1; p < MAX_PARTS; ++p) {
    if (p < out.parts && row >= out.start[p]) {
      dst = out.ptr[p];
      first = out.start[p];
      width = out.start[p + 1] - out.start[p];
    }
  }
  return {dst + (row - first), width};
}

template <bool W8, bool GLU>
__global__ void __launch_bounds__(THREADS, MIN_BLOCKS_8)
    dense_tc_8_kernel(v100_gemv::XRows xr, const void *__restrict__ w, const float *__restrict__ scales,
                      const __half *__restrict__ bias, SplitOut out, int tokens, int n, int k) {
  __shared__ __align__(16) __half stage[STAGE8_HALVES];
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int quad_pair = (lane >> 2) & 3;
  const int qp_row = quad_pair & 1;
  const int qp_k = quad_pair >> 1;
  const int slot = slot_of(lane);
  __half *w_tile = stage + warp * WARP_STAGE_HALVES;
  __half *x_tile = w_tile + TILE_ROWS * STAGE_PITCH;
  const int load_row = lane / VECS_PER_SEGMENT;
  const int load_vec = lane % VECS_PER_SEGMENT;
  const int tile_base = blockIdx.x * TILE_ROWS;

  const int segments = (k + SEGMENT - 1) / SEGMENT;
  const int per_warp = segments / WARPS;
  const int extra = segments % WARPS;
  const int first = warp * per_warp + (warp < extra ? warp : extra);
  const int count = per_warp + (warp < extra ? 1 : 0);

  float acc[8] = {};
  typename RawWVec<W8>::Type w_raw[LOADS_W_8];
  uint4 xv[LOADS_X_8];
  const auto load_raw = [&](int segment) {
    const int col = segment * SEGMENT + load_vec * v100_gemv::HALVES_PER_VEC;
#pragma unroll
    for (int m = 0; m < LOADS_W_8; ++m) {
      const int row = min(tile_base + load_row + ROWS_PER_LOAD * m, n - 1);
      w_raw[m] = load_w_raw<W8>(w, row, k, col);
    }
#pragma unroll
    for (int m = 0; m < LOADS_X_8; ++m) {
      const int token = min(load_row + ROWS_PER_LOAD * m, tokens - 1);
      xv[m] = col < k ? v100_gemv::load_x<GLU>(xr, token, col / v100_gemv::HALVES_PER_VEC)
                      : make_uint4(0, 0, 0, 0);
    }
  };
  const auto store = [&]() {
#pragma unroll
    for (int m = 0; m < LOADS_W_8; ++m) {
      *reinterpret_cast<uint4 *>(w_tile + (load_row + ROWS_PER_LOAD * m) * STAGE_PITCH +
                                 load_vec * v100_gemv::HALVES_PER_VEC) = unpack_w_raw<W8>(w_raw[m]);
    }
#pragma unroll
    for (int m = 0; m < LOADS_X_8; ++m) {
      *reinterpret_cast<uint4 *>(x_tile + (load_row + ROWS_PER_LOAD * m) * STAGE_PITCH +
                                 load_vec * v100_gemv::HALVES_PER_VEC) = xv[m];
    }
  };
  if (count > 0) {
    load_raw(first);
  }
  const int k_offset = qp_k * HALF_SEGMENT;
  const __half *a_row = w_tile + tile_row_of(qp_row, slot) * STAGE_PITCH + k_offset;
  const __half *b_row = x_tile + slot * STAGE_PITCH + k_offset;
  for (int i = 0; i < count; ++i) {
    __syncwarp();
    store();
    __syncwarp();
    if (i + 1 < count) {
      load_raw(first + i + 1);
    }
#pragma unroll
    for (int c = 0; c < VECS_PER_HALF_SEGMENT; ++c) {
      const uint4 a = *reinterpret_cast<const uint4 *>(a_row + c * v100_gemv::HALVES_PER_VEC);
      const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc, a.x, a.y, b.x, b.y);
      mma_m8n8k4(acc, a.z, a.w, b.z, b.w);
    }
  }
  __syncthreads();
  float *partial = reinterpret_cast<float *>(stage);
  const int k_split = warp * K_QUAD_PAIRS + qp_k;
#pragma unroll
  for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
    partial[(k_split * TOKEN_COLS + acc_col(lane, i)) * TILE_ROWS + tile_row_of(qp_row, acc_row(lane, i))] = acc[i];
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < TOKEN_COLS * TILE_ROWS; idx += THREADS) {
    const int r = idx % TILE_ROWS;
    const int t = idx / TILE_ROWS;
    const int row = tile_base + r;
    if (t >= tokens || row >= n) {
      continue;
    }
    float sum = 0.0f;
#pragma unroll
    for (int ks = 0; ks < K_SPLITS_8; ++ks) {
      sum += partial[(ks * TOKEN_COLS + t) * TILE_ROWS + r];
    }
    if constexpr (W8) {
      sum *= scales[row];
    }
    if (bias != nullptr) {
      sum += __half2float(bias[row]);
    }
    v100_gemv::write_split_elem(out, row, t, __float2half_rn(sum));
  }
}

template <bool W8, bool GLU>
__global__ void __launch_bounds__(THREADS, MIN_BLOCKS_8)
    dense_tc_8_narrow_kernel(v100_gemv::XRows xr, const void *__restrict__ w, const float *__restrict__ scales,
                             const __half *__restrict__ bias, SplitOut out, int tokens, int n, int k) {
  __shared__ __align__(16) __half stage[NARROW8_STAGE_HALVES];
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int quad_pair = (lane >> 2) & 3;
  const int slot = slot_of(lane);
  __half *w_tile = stage + warp * NARROW8_WARP_STAGE_HALVES;
  __half *x_tile = w_tile + NARROW_ROWS * STAGE_PITCH;
  const int load_row = lane / VECS_PER_SEGMENT;
  const int load_vec = lane % VECS_PER_SEGMENT;
  const int tile_base = blockIdx.x * NARROW_ROWS;

  const int segments = (k + SEGMENT - 1) / SEGMENT;
  const int per_warp = segments / WARPS;
  const int extra = segments % WARPS;
  const int first = warp * per_warp + (warp < extra ? warp : extra);
  const int count = per_warp + (warp < extra ? 1 : 0);

  float acc[8] = {};
  typename RawWVec<W8>::Type w_raw[NARROW8_LOADS_W];
  uint4 xv[NARROW8_LOADS_X];
  const auto load_raw = [&](int segment) {
    const int col = segment * SEGMENT + load_vec * v100_gemv::HALVES_PER_VEC;
#pragma unroll
    for (int m = 0; m < NARROW8_LOADS_W; ++m) {
      const int row = min(tile_base + load_row + ROWS_PER_LOAD * m, n - 1);
      w_raw[m] = load_w_raw<W8>(w, row, k, col);
    }
#pragma unroll
    for (int m = 0; m < NARROW8_LOADS_X; ++m) {
      const int token = min(load_row + ROWS_PER_LOAD * m, tokens - 1);
      xv[m] = col < k ? v100_gemv::load_x<GLU>(xr, token, col / v100_gemv::HALVES_PER_VEC)
                      : make_uint4(0, 0, 0, 0);
    }
  };
  const auto store = [&]() {
#pragma unroll
    for (int m = 0; m < NARROW8_LOADS_W; ++m) {
      *reinterpret_cast<uint4 *>(w_tile + (load_row + ROWS_PER_LOAD * m) * STAGE_PITCH +
                                 load_vec * v100_gemv::HALVES_PER_VEC) = unpack_w_raw<W8>(w_raw[m]);
    }
#pragma unroll
    for (int m = 0; m < NARROW8_LOADS_X; ++m) {
      *reinterpret_cast<uint4 *>(x_tile + (load_row + ROWS_PER_LOAD * m) * STAGE_PITCH +
                                 load_vec * v100_gemv::HALVES_PER_VEC) = xv[m];
    }
  };
  if (count > 0) {
    load_raw(first);
  }
  const int k_offset = quad_pair * NARROW8_SLICE_HALVES;
  const __half *a_row = w_tile + slot * STAGE_PITCH + k_offset;
  const __half *b_row = x_tile + slot * STAGE_PITCH + k_offset;
  for (int i = 0; i < count; ++i) {
    __syncwarp();
    store();
    __syncwarp();
    if (i + 1 < count) {
      load_raw(first + i + 1);
    }
#pragma unroll
    for (int c = 0; c < NARROW8_SLICE_VECS; ++c) {
      const uint4 a = *reinterpret_cast<const uint4 *>(a_row + c * v100_gemv::HALVES_PER_VEC);
      const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc, a.x, a.y, b.x, b.y);
      mma_m8n8k4(acc, a.z, a.w, b.z, b.w);
    }
  }
#pragma unroll
  for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
    acc[i] += __shfl_xor_sync(v100_gemv::FULL_MASK, acc[i], SHFL_QP_STEP0);
    acc[i] += __shfl_xor_sync(v100_gemv::FULL_MASK, acc[i], SHFL_QP_STEP1);
  }
  __syncthreads();
  float *partial = reinterpret_cast<float *>(stage);
  if (quad_pair == 0) {
#pragma unroll
    for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
      partial[(warp * TOKEN_COLS + acc_col(lane, i)) * NARROW_ROWS + acc_row(lane, i)] = acc[i];
    }
  }
  __syncthreads();
  if (threadIdx.x < TOKEN_COLS * NARROW_ROWS) {
    const int r = threadIdx.x % NARROW_ROWS;
    const int t = threadIdx.x / NARROW_ROWS;
    const int row = tile_base + r;
    if (t >= tokens || row >= n) {
      return;
    }
    float sum = 0.0f;
#pragma unroll
    for (int ks = 0; ks < WARPS; ++ks) {
      sum += partial[(ks * TOKEN_COLS + t) * NARROW_ROWS + r];
    }
    if constexpr (W8) {
      sum *= scales[row];
    }
    if (bias != nullptr) {
      sum += __half2float(bias[row]);
    }
    v100_gemv::write_split_elem(out, row, t, __float2half_rn(sum));
  }
}

template <bool W8, bool GLU>
__global__ void __launch_bounds__(WIDE_THREADS, batch_min_blocks(WIDE8_ROWS, GLU))
    dense_tc_8_wide_kernel(v100_gemv::XRows xr, const void *__restrict__ w, const float *__restrict__ scales,
                           const __half *__restrict__ bias, SplitOut out, int tokens, int n, int k) {
  __shared__ __align__(16) __half stage[WIDE8_STAGE_HALVES];
  __half *w_sh = stage;
  __half *x_sh = stage + WIDE8_ROWS * STAGE_PITCH;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int r_blk = warp % WIDE8_ROW_BLOCKS;
  const int k_blk = warp / WIDE8_ROW_BLOCKS;
  const int quad_pair = (lane >> 2) & 3;
  const int qp_row = quad_pair & 1;
  const int qp_k = quad_pair >> 1;
  const int k_split = k_blk * K_QUAD_PAIRS + qp_k;
  const int slot = slot_of(lane);
  const int tile_base = blockIdx.x * WIDE8_ROWS;
  const int segments = (k + SEGMENT - 1) / SEGMENT;

  float acc[8] = {};
  typename RawWVec<W8>::Type w_raw[WIDE8_W_LOADS];
  uint4 xv = make_uint4(0, 0, 0, 0);
  const auto load_raw = [&](int seg) {
#pragma unroll
    for (int m = 0; m < WIDE8_W_LOADS; ++m) {
      const int wi = tid + m * WIDE_THREADS;
      const int w_r = wi / VECS_PER_SEGMENT;
      const int w_vec = wi % VECS_PER_SEGMENT;
      const int w_col = seg * SEGMENT + w_vec * v100_gemv::HALVES_PER_VEC;
      w_raw[m] = load_w_raw<W8, !W8>(w, min(tile_base + w_r, n - 1), k, w_col);
    }
    if (tid < WIDE8_X_VECS) {
      const int tok = min(tid / VECS_PER_SEGMENT, tokens - 1);
      const int x_vec = tid % VECS_PER_SEGMENT;
      const int x_col = seg * SEGMENT + x_vec * v100_gemv::HALVES_PER_VEC;
      xv = x_col < k ? v100_gemv::load_x<GLU>(xr, tok, x_col / v100_gemv::HALVES_PER_VEC)
                     : make_uint4(0, 0, 0, 0);
    }
  };
  const auto store = [&]() {
#pragma unroll
    for (int m = 0; m < WIDE8_W_LOADS; ++m) {
      const int wi = tid + m * WIDE_THREADS;
      const int w_r = wi / VECS_PER_SEGMENT;
      const int w_vec = wi % VECS_PER_SEGMENT;
      *reinterpret_cast<uint4 *>(w_sh + w_r * STAGE_PITCH + w_vec * v100_gemv::HALVES_PER_VEC) =
          unpack_w_raw<W8>(w_raw[m]);
    }
    if (tid < WIDE8_X_VECS) {
      const int tok = tid / VECS_PER_SEGMENT;
      const int x_vec = tid % VECS_PER_SEGMENT;
      *reinterpret_cast<uint4 *>(x_sh + tok * STAGE_PITCH + x_vec * v100_gemv::HALVES_PER_VEC) = xv;
    }
  };

  load_raw(0);
  store();
  __syncthreads();
  const int k_offset = k_split * WIDE8_SLICE_HALVES;
  const __half *a_row = w_sh + (r_blk * TILE_ROWS + tile_row_of(qp_row, slot)) * STAGE_PITCH + k_offset;
  const __half *b_row = x_sh + slot * STAGE_PITCH + k_offset;
  for (int seg = 0; seg < segments; ++seg) {
    if (seg + 1 < segments) {
      load_raw(seg + 1);
    }
#pragma unroll
    for (int c = 0; c < WIDE8_SLICE_VECS; ++c) {
      const uint4 a = *reinterpret_cast<const uint4 *>(a_row + c * v100_gemv::HALVES_PER_VEC);
      const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc, a.x, a.y, b.x, b.y);
      mma_m8n8k4(acc, a.z, a.w, b.z, b.w);
    }
    if (seg + 1 < segments) {
      __syncthreads();
      store();
      __syncthreads();
    }
  }
  __syncthreads();
  float *partial = reinterpret_cast<float *>(stage);
#pragma unroll
  for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
    const int r = r_blk * TILE_ROWS + tile_row_of(qp_row, acc_row(lane, i));
    const int t = acc_col(lane, i);
    partial[(k_split * TOKEN_COLS + t) * WIDE8_ROWS + r] = acc[i];
  }
  __syncthreads();

  const int r = tid % WIDE8_ROWS;
  const int row = tile_base + r;
  if (row >= n) {
    return;
  }
  float sc = 1.0f;
  if constexpr (W8) {
    sc = scales[row];
  }
  const float b_val = bias != nullptr ? __half2float(bias[row]) : 0.0f;
  const SplitRow sr = resolve_split_row(out, row);
  constexpr int T_STRIDE = WIDE_THREADS / WIDE8_ROWS;
  const int t_init = tid / WIDE8_ROWS;
#pragma unroll
  for (int s = 0; s < TOKEN_COLS / T_STRIDE; ++s) {
    const int t = t_init + s * T_STRIDE;
    if (t < tokens) {
      float sum = partial[t * WIDE8_ROWS + r];
#pragma unroll
      for (int ks = 1; ks < WIDE8_K_SPLITS; ++ks) {
        sum += partial[(ks * TOKEN_COLS + t) * WIDE8_ROWS + r];
      }
      if constexpr (W8) {
        sum *= sc;
      }
      if (bias != nullptr) {
        sum += b_val;
      }
      sr.dst[(size_t)t * sr.width] = __float2half_rn(sum);
    }
  }
}

template <bool GLU, int CTA_ROWS = WIDE8_ROWS>
__global__ void __launch_bounds__(WIDE_THREADS, batch_min_blocks(CTA_ROWS, GLU))
    dense_tc_8_wide_w8_k128_kernel(v100_gemv::XRows xr, const void *__restrict__ w, const float *__restrict__ scales,
                                   const __half *__restrict__ bias, SplitOut out, int tokens, int n, int k) {
  constexpr int ROW_BLOCKS = CTA_ROWS / TILE_ROWS;
  constexpr int K_BLKS = WIDE_WARPS / ROW_BLOCKS;
  constexpr int K_SPLITS = K_BLKS * K_QUAD_PAIRS;
  constexpr int SLICE_HALVES = K128_SEGMENT / K_SPLITS;
  constexpr int SLICE_VECS = SLICE_HALVES / v100_gemv::HALVES_PER_VEC;
  constexpr int W_LOADS = (CTA_ROWS * K128_W8_U4_VECS) / WIDE_THREADS;
  constexpr int STAGE_HALVES = (CTA_ROWS + TOKEN_COLS) * K128_PITCH;
  constexpr int T_STRIDE = WIDE_THREADS / CTA_ROWS;
  static_assert(ROW_BLOCKS * K_BLKS == WIDE_WARPS, "wide M<=8 K128 warps cover row and K blocks");
  static_assert(W_LOADS * WIDE_THREADS == CTA_ROWS * K128_W8_U4_VECS, "wide M<=8 W8 K128 tile splits evenly");
  static_assert(SLICE_VECS * K_SPLITS == K128_F16_VECS, "wide M<=8 K128 slice splits evenly");
  static_assert(TOKEN_COLS % T_STRIDE == 0, "wide M<=8 K128 token cols split evenly across threads");
  static_assert(K_SPLITS * TOKEN_COLS * CTA_ROWS * sizeof(float) <= STAGE_HALVES * sizeof(__half),
                "wide M<=8 K128 partial sums fit inside stage shared memory");

  __shared__ __align__(16) __half stage[STAGE_HALVES];
  __half *w_sh = stage;
  __half *x_sh = stage + CTA_ROWS * K128_PITCH;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int r_blk = warp % ROW_BLOCKS;
  const int k_blk = warp / ROW_BLOCKS;
  const int quad_pair = (lane >> 2) & 3;
  const int qp_row = quad_pair & 1;
  const int qp_k = quad_pair >> 1;
  const int k_split = k_blk * K_QUAD_PAIRS + qp_k;
  const int slot = slot_of(lane);
  const int tile_base = blockIdx.x * CTA_ROWS;
  const int segments = (k + K128_SEGMENT - 1) / K128_SEGMENT;

  float acc[8] = {};
  uint4 w_raw[W_LOADS];
  uint4 xv = make_uint4(0, 0, 0, 0);
  const auto load_raw = [&](int seg) {
#pragma unroll
    for (int m = 0; m < W_LOADS; ++m) {
      const int wi = tid + m * WIDE_THREADS;
      const int w_r = wi / K128_W8_U4_VECS;
      const int w_vec = wi % K128_W8_U4_VECS;
      const int w_col = seg * K128_SEGMENT + w_vec * K128_W8_ALIGN;
      w_raw[m] = load_w8_u4<true>(w, min(tile_base + w_r, n - 1), k, w_col);
    }
    if (tid < WIDE8_X_K128_VECS) {
      const int tok = min(tid / K128_F16_VECS, tokens - 1);
      const int x_vec = tid % K128_F16_VECS;
      const int x_col = seg * K128_SEGMENT + x_vec * v100_gemv::HALVES_PER_VEC;
      xv = x_col < k ? v100_gemv::load_x<GLU>(xr, tok, x_col / v100_gemv::HALVES_PER_VEC)
                     : make_uint4(0, 0, 0, 0);
    }
  };
  const auto store = [&]() {
#pragma unroll
    for (int m = 0; m < W_LOADS; ++m) {
      const int wi = tid + m * WIDE_THREADS;
      const int w_r = wi / K128_W8_U4_VECS;
      const int w_vec = wi % K128_W8_U4_VECS;
      store_w8_u4_unpacked(w_sh + w_r * K128_PITCH + (W8_U4_F16_VECS * w_vec) * v100_gemv::HALVES_PER_VEC, w_raw[m]);
    }
    if (tid < WIDE8_X_K128_VECS) {
      const int tok = tid / K128_F16_VECS;
      const int x_vec = tid % K128_F16_VECS;
      *reinterpret_cast<uint4 *>(x_sh + tok * K128_PITCH + x_vec * v100_gemv::HALVES_PER_VEC) = xv;
    }
  };

  load_raw(0);
  store();
  __syncthreads();
  const int k_offset = k_split * SLICE_HALVES;
  const __half *a_row = w_sh + (r_blk * TILE_ROWS + tile_row_of(qp_row, slot)) * K128_PITCH + k_offset;
  const __half *b_row = x_sh + slot * K128_PITCH + k_offset;
  for (int seg = 0; seg < segments; ++seg) {
    if (seg + 1 < segments) {
      load_raw(seg + 1);
    }
#pragma unroll
    for (int c = 0; c < SLICE_VECS; ++c) {
      const uint4 a = *reinterpret_cast<const uint4 *>(a_row + c * v100_gemv::HALVES_PER_VEC);
      const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc, a.x, a.y, b.x, b.y);
      mma_m8n8k4(acc, a.z, a.w, b.z, b.w);
    }
    if (seg + 1 < segments) {
      __syncthreads();
      store();
      __syncthreads();
    }
  }
  __syncthreads();
  float *partial = reinterpret_cast<float *>(stage);
#pragma unroll
  for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
    const int r = r_blk * TILE_ROWS + tile_row_of(qp_row, acc_row(lane, i));
    const int t = acc_col(lane, i);
    partial[(k_split * TOKEN_COLS + t) * CTA_ROWS + r] = acc[i];
  }
  __syncthreads();

  const int r = tid % CTA_ROWS;
  const int row = tile_base + r;
  if (row >= n) {
    return;
  }
  const float sc = scales[row];
  const float b_val = bias != nullptr ? __half2float(bias[row]) : 0.0f;
  const SplitRow sr = resolve_split_row(out, row);
  const int t_init = tid / CTA_ROWS;
#pragma unroll
  for (int s = 0; s < TOKEN_COLS / T_STRIDE; ++s) {
    const int t = t_init + s * T_STRIDE;
    if (t < tokens) {
      float sum = partial[t * CTA_ROWS + r];
#pragma unroll
      for (int ks = 1; ks < K_SPLITS; ++ks) {
        sum += partial[(ks * TOKEN_COLS + t) * CTA_ROWS + r];
      }
      sum *= sc;
      if (bias != nullptr) {
        sum += b_val;
      }
      sr.dst[(size_t)t * sr.width] = __float2half_rn(sum);
    }
  }
}

// Single-wave 40-row W8 K=128 kernel for 2560 < N < 4096 (e.g. N=2624 -> 66 CTAs, N=3088 -> 78 CTAs <= 80 SMs).
template <bool GLU>
__global__ void __launch_bounds__(WIDE40_THREADS, WIDE40_MIN_BLOCKS)
    dense_tc_8_wide40_w8_k128_kernel(v100_gemv::XRows xr, const void *__restrict__ w, const float *__restrict__ scales,
                                     const __half *__restrict__ bias, SplitOut out, int tokens, int n, int k) {
  __shared__ __align__(16) __half stage[WIDE40_STAGE_HALVES];
  __half *w_sh = stage;
  __half *x_sh = stage + CTA_ROWS_WIDE40 * K128_PITCH;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int r_blk = warp % WIDE40_ROW_BLOCKS;
  const int k_blk = warp / WIDE40_ROW_BLOCKS;
  const int quad_pair = (lane >> 2) & 3;
  const int k_split = k_blk * QUAD_PAIRS_PER_WARP + quad_pair;
  const int slot = slot_of(lane);
  const int tile_base = blockIdx.x * CTA_ROWS_WIDE40;
  const int segments = (k + K128_SEGMENT - 1) / K128_SEGMENT;
  const int w_r = tid / K128_W8_U4_VECS;
  const int w_vec = tid % K128_W8_U4_VECS;
  const int w_row = min(tile_base + w_r, n - 1);

  float acc[8] = {};
  uint4 w_raw = make_uint4(0, 0, 0, 0);
  uint4 xv = make_uint4(0, 0, 0, 0);
  const auto load_raw = [&](int seg) {
    const int w_col = seg * K128_SEGMENT + w_vec * K128_W8_ALIGN;
    w_raw = load_w8_u4<true>(w, w_row, k, w_col);
    if (tid < WIDE8_X_K128_VECS) {
      const int tok = min(tid / K128_F16_VECS, tokens - 1);
      const int x_vec = tid % K128_F16_VECS;
      const int x_col = seg * K128_SEGMENT + x_vec * v100_gemv::HALVES_PER_VEC;
      xv = x_col < k ? v100_gemv::load_x<GLU>(xr, tok, x_col / v100_gemv::HALVES_PER_VEC)
                     : make_uint4(0, 0, 0, 0);
    }
  };
  const auto store = [&]() {
    store_w8_u4_unpacked(w_sh + w_r * K128_PITCH + (W8_U4_F16_VECS * w_vec) * v100_gemv::HALVES_PER_VEC, w_raw);
    if (tid < WIDE8_X_K128_VECS) {
      const int tok = tid / K128_F16_VECS;
      const int x_vec = tid % K128_F16_VECS;
      *reinterpret_cast<uint4 *>(x_sh + tok * K128_PITCH + x_vec * v100_gemv::HALVES_PER_VEC) = xv;
    }
  };

  load_raw(0);
  store();
  __syncthreads();
  const int k_offset = k_split * WIDE40_SLICE_HALVES;
  const __half *a_row = w_sh + (r_blk * ROWS_PER_QUAD_PAIR + slot) * K128_PITCH + k_offset;
  const __half *b_row = x_sh + slot * K128_PITCH + k_offset;
  for (int seg = 0; seg < segments; ++seg) {
    if (seg + 1 < segments) {
      load_raw(seg + 1);
    }
#pragma unroll
    for (int c = 0; c < WIDE40_SLICE_VECS; ++c) {
      const uint4 a = *reinterpret_cast<const uint4 *>(a_row + c * v100_gemv::HALVES_PER_VEC);
      const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc, a.x, a.y, b.x, b.y);
      mma_m8n8k4(acc, a.z, a.w, b.z, b.w);
    }
    if (seg + 1 < segments) {
      __syncthreads();
      store();
      __syncthreads();
    }
  }
#pragma unroll
  for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
    acc[i] += __shfl_xor_sync(v100_gemv::FULL_MASK, acc[i], SHFL_QP_STEP0);
    acc[i] += __shfl_xor_sync(v100_gemv::FULL_MASK, acc[i], SHFL_QP_STEP1);
  }
  __syncthreads();
  float *partial = reinterpret_cast<float *>(stage);
  if (quad_pair == 0) {
#pragma unroll
    for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
      const int r = r_blk * ROWS_PER_QUAD_PAIR + acc_row(lane, i);
      const int t = acc_col(lane, i);
      partial[(k_blk * TOKEN_COLS + t) * CTA_ROWS_WIDE40 + r] = acc[i];
    }
  }
  __syncthreads();

  const int r = tid % CTA_ROWS_WIDE40;
  const int t = tid / CTA_ROWS_WIDE40;
  const int row = tile_base + r;
  if (row >= n || t >= tokens) {
    return;
  }
  float sum = partial[t * CTA_ROWS_WIDE40 + r] + partial[(TOKEN_COLS + t) * CTA_ROWS_WIDE40 + r];
  sum *= scales[row];
  if (bias != nullptr) {
    sum += __half2float(bias[row]);
  }
  const SplitRow sr = resolve_split_row(out, row);
  sr.dst[(size_t)t * sr.width] = __float2half_rn(sum);
}

template <bool W8, bool GLU, int CTA_ROWS>
__global__ void __launch_bounds__(batch_cta_threads(CTA_ROWS), batch_min_blocks(CTA_ROWS, GLU))
    dense_tc_32_kernel(v100_gemv::XRows xr, const void *__restrict__ w, const float *__restrict__ scales,
                       const __half *__restrict__ bias, SplitOut out, int tokens, int n, int k) {
  constexpr int CTA_WARPS = batch_cta_warps(CTA_ROWS);
  constexpr int CTA_THREADS = batch_cta_threads(CTA_ROWS);
  constexpr int ROW_BLOCKS = CTA_ROWS / ROWS_PER_QUAD_PAIR;
  constexpr int K_SPLITS = CTA_WARPS / ROW_BLOCKS;
  constexpr int SLICE_HALVES = SEGMENT / K_SPLITS;
  constexpr int SLICE_VECS = SLICE_HALVES / v100_gemv::HALVES_PER_VEC;
  constexpr int STAGE_HALVES = (CTA_ROWS + BATCH32_COLS) * STAGE_PITCH;
  constexpr int W_LOADS = (CTA_ROWS * VECS_PER_SEGMENT) / CTA_THREADS;
  constexpr int X_LOADS = (BATCH32_COLS * VECS_PER_SEGMENT) / CTA_THREADS;
  constexpr int T_STRIDE = CTA_THREADS / CTA_ROWS;
  constexpr bool STREAM_W = !W8 && (CTA_ROWS >= CTA_ROWS_LARGE);
  static_assert(W_LOADS * CTA_THREADS == CTA_ROWS * VECS_PER_SEGMENT, "W tile splits evenly");
  static_assert(X_LOADS * CTA_THREADS == BATCH32_COLS * VECS_PER_SEGMENT, "X32 tile splits evenly");
  static_assert(BATCH32_COLS % T_STRIDE == 0, "X32 epilogue splits evenly across threads");
  static_assert(K_SPLITS * BATCH32_COLS * CTA_ROWS * sizeof(float) <= STAGE_HALVES * sizeof(__half),
                "M<=32 K-split partial sums fit inside stage shared memory");

  __shared__ __align__(16) __half stage[STAGE_HALVES];
  __half *w_sh = stage;
  __half *x_sh = stage + CTA_ROWS * STAGE_PITCH;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int r_blk = warp % ROW_BLOCKS;
  const int k_split = warp / ROW_BLOCKS;
  const int quad_pair = (lane >> 2) & 3;
  const int slot = slot_of(lane);
  const int tile_base = blockIdx.x * CTA_ROWS;
  const int segments = (k + SEGMENT - 1) / SEGMENT;

  float acc[8] = {};
  typename RawWVec<W8>::Type w_raw[W_LOADS];
  uint4 xv[X_LOADS];
  const auto load_raw = [&](int seg) {
#pragma unroll
    for (int m = 0; m < W_LOADS; ++m) {
      const int wi = tid + m * CTA_THREADS;
      const int w_r = wi / VECS_PER_SEGMENT;
      const int w_vec = wi % VECS_PER_SEGMENT;
      const int w_col = seg * SEGMENT + w_vec * v100_gemv::HALVES_PER_VEC;
      w_raw[m] = load_w_raw<W8, STREAM_W>(w, min(tile_base + w_r, n - 1), k, w_col);
    }
#pragma unroll
    for (int m = 0; m < X_LOADS; ++m) {
      const int xi = tid + m * CTA_THREADS;
      const int tok = min(xi / VECS_PER_SEGMENT, tokens - 1);
      const int x_vec = xi % VECS_PER_SEGMENT;
      const int x_col = seg * SEGMENT + x_vec * v100_gemv::HALVES_PER_VEC;
      xv[m] = x_col < k ? v100_gemv::load_x<GLU>(xr, tok, x_col / v100_gemv::HALVES_PER_VEC)
                        : make_uint4(0, 0, 0, 0);
    }
  };
  const auto store = [&]() {
#pragma unroll
    for (int m = 0; m < W_LOADS; ++m) {
      const int wi = tid + m * CTA_THREADS;
      const int w_r = wi / VECS_PER_SEGMENT;
      const int w_vec = wi % VECS_PER_SEGMENT;
      *reinterpret_cast<uint4 *>(w_sh + w_r * STAGE_PITCH + w_vec * v100_gemv::HALVES_PER_VEC) =
          unpack_w_raw<W8>(w_raw[m]);
    }
#pragma unroll
    for (int m = 0; m < X_LOADS; ++m) {
      const int xi = tid + m * CTA_THREADS;
      const int tok = xi / VECS_PER_SEGMENT;
      const int x_vec = xi % VECS_PER_SEGMENT;
      *reinterpret_cast<uint4 *>(x_sh + tok * STAGE_PITCH + x_vec * v100_gemv::HALVES_PER_VEC) = xv[m];
    }
  };

  load_raw(0);
  store();
  __syncthreads();
  const int k_off = k_split * SLICE_HALVES;
  const __half *a_row = w_sh + (r_blk * ROWS_PER_QUAD_PAIR + slot) * STAGE_PITCH + k_off;
  const __half *b_row = x_sh + (quad_pair * ROWS_PER_QUAD_PAIR + slot) * STAGE_PITCH + k_off;
  for (int seg = 0; seg < segments; ++seg) {
    if (seg + 1 < segments) {
      load_raw(seg + 1);
    }
#pragma unroll
    for (int c = 0; c < SLICE_VECS; ++c) {
      const uint4 a = *reinterpret_cast<const uint4 *>(a_row + c * v100_gemv::HALVES_PER_VEC);
      const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc, a.x, a.y, b.x, b.y);
      mma_m8n8k4(acc, a.z, a.w, b.z, b.w);
    }
    if (seg + 1 < segments) {
      __syncthreads();
      store();
      __syncthreads();
    }
  }
  __syncthreads();
  float *partial = reinterpret_cast<float *>(stage);
#pragma unroll
  for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
    const int r = r_blk * ROWS_PER_QUAD_PAIR + acc_row(lane, i);
    const int t = quad_pair * ROWS_PER_QUAD_PAIR + acc_col(lane, i);
    partial[(k_split * BATCH32_COLS + t) * CTA_ROWS + r] = acc[i];
  }
  __syncthreads();

  const int r = tid % CTA_ROWS;
  const int row = tile_base + r;
  if (row >= n) {
    return;
  }
  float sc = 1.0f;
  if constexpr (W8) {
    sc = scales[row];
  }
  const float b_val = bias != nullptr ? __half2float(bias[row]) : 0.0f;
  const SplitRow sr = resolve_split_row(out, row);
  const int t_init = tid / CTA_ROWS;
#pragma unroll
  for (int s = 0; s < BATCH32_COLS / T_STRIDE; ++s) {
    const int t = t_init + s * T_STRIDE;
    if (t < tokens) {
      float sum = partial[t * CTA_ROWS + r];
#pragma unroll
      for (int ks = 1; ks < K_SPLITS; ++ks) {
        sum += partial[(ks * BATCH32_COLS + t) * CTA_ROWS + r];
      }
      if constexpr (W8) {
        sum *= sc;
      }
      if (bias != nullptr) {
        sum += b_val;
      }
      sr.dst[(size_t)t * sr.width] = __float2half_rn(sum);
    }
  }
}

template <bool W8, bool GLU, int CTA_ROWS>
__global__ void __launch_bounds__(batch_cta_threads(CTA_ROWS), batch_min_blocks(CTA_ROWS, GLU))
    dense_tc_40_kernel(v100_gemv::XRows xr, const void *__restrict__ w, const float *__restrict__ scales,
                       const __half *__restrict__ bias, SplitOut out, int tokens, int n, int k) {
  constexpr int CTA_WARPS = batch_cta_warps(CTA_ROWS);
  constexpr int CTA_THREADS = batch_cta_threads(CTA_ROWS);
  constexpr int ROW_BLOCKS = CTA_ROWS / ROWS_PER_QUAD_PAIR;
  constexpr int K_SPLITS = CTA_WARPS / ROW_BLOCKS;
  constexpr int SLICE_HALVES = SEGMENT / K_SPLITS;
  constexpr int SLICE_VECS = SLICE_HALVES / v100_gemv::HALVES_PER_VEC;
  constexpr int TAIL_VECS = SLICE_VECS / QUAD_PAIRS_PER_WARP;
  constexpr int STAGE_HALVES = (CTA_ROWS + BATCH40_COLS) * STAGE_PITCH;
  constexpr int W_LOADS = (CTA_ROWS * VECS_PER_SEGMENT) / CTA_THREADS;
  constexpr int X_FULL_LOADS = (BATCH40_COLS * VECS_PER_SEGMENT) / CTA_THREADS;
  constexpr int X_REM_VECS = (BATCH40_COLS * VECS_PER_SEGMENT) % CTA_THREADS;
  constexpr int T_STRIDE = CTA_THREADS / CTA_ROWS;
  constexpr bool STREAM_W = !W8 && (CTA_ROWS >= CTA_ROWS_LARGE);
  static_assert(W_LOADS * CTA_THREADS == CTA_ROWS * VECS_PER_SEGMENT, "W tile splits evenly");
  static_assert(TAIL_VECS * QUAD_PAIRS_PER_WARP == SLICE_VECS, "tail K slice splits evenly across quad-pairs");
  static_assert(BATCH40_COLS % T_STRIDE == 0, "X40 epilogue splits evenly across threads");
  static_assert(K_SPLITS * BATCH40_COLS * CTA_ROWS * sizeof(float) <= STAGE_HALVES * sizeof(__half),
                "M<=40 K-split partial sums fit inside stage shared memory");

  __shared__ __align__(16) __half stage[STAGE_HALVES];
  __half *w_sh = stage;
  __half *x_sh = stage + CTA_ROWS * STAGE_PITCH;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int r_blk = warp % ROW_BLOCKS;
  const int k_split = warp / ROW_BLOCKS;
  const int quad_pair = (lane >> 2) & 3;
  const int slot = slot_of(lane);
  const int tile_base = blockIdx.x * CTA_ROWS;
  const int segments = (k + SEGMENT - 1) / SEGMENT;

  float acc[8] = {};
  float acc_tail[8] = {};
  typename RawWVec<W8>::Type w_raw[W_LOADS];
  uint4 xv[X_FULL_LOADS];
  uint4 xv_tail = make_uint4(0, 0, 0, 0);
  const auto load_raw = [&](int seg) {
#pragma unroll
    for (int m = 0; m < W_LOADS; ++m) {
      const int wi = tid + m * CTA_THREADS;
      const int w_r = wi / VECS_PER_SEGMENT;
      const int w_vec = wi % VECS_PER_SEGMENT;
      const int w_col = seg * SEGMENT + w_vec * v100_gemv::HALVES_PER_VEC;
      w_raw[m] = load_w_raw<W8, STREAM_W>(w, min(tile_base + w_r, n - 1), k, w_col);
    }
#pragma unroll
    for (int m = 0; m < X_FULL_LOADS; ++m) {
      const int xi = tid + m * CTA_THREADS;
      const int tok = min(xi / VECS_PER_SEGMENT, tokens - 1);
      const int x_vec = xi % VECS_PER_SEGMENT;
      const int x_col = seg * SEGMENT + x_vec * v100_gemv::HALVES_PER_VEC;
      xv[m] = x_col < k ? v100_gemv::load_x<GLU>(xr, tok, x_col / v100_gemv::HALVES_PER_VEC)
                        : make_uint4(0, 0, 0, 0);
    }
    if (tid < X_REM_VECS) {
      const int xi = X_FULL_LOADS * CTA_THREADS + tid;
      const int tok = min(xi / VECS_PER_SEGMENT, tokens - 1);
      const int x_vec = xi % VECS_PER_SEGMENT;
      const int x_col = seg * SEGMENT + x_vec * v100_gemv::HALVES_PER_VEC;
      xv_tail = x_col < k ? v100_gemv::load_x<GLU>(xr, tok, x_col / v100_gemv::HALVES_PER_VEC)
                          : make_uint4(0, 0, 0, 0);
    }
  };
  const auto store = [&]() {
#pragma unroll
    for (int m = 0; m < W_LOADS; ++m) {
      const int wi = tid + m * CTA_THREADS;
      const int w_r = wi / VECS_PER_SEGMENT;
      const int w_vec = wi % VECS_PER_SEGMENT;
      *reinterpret_cast<uint4 *>(w_sh + w_r * STAGE_PITCH + w_vec * v100_gemv::HALVES_PER_VEC) =
          unpack_w_raw<W8>(w_raw[m]);
    }
#pragma unroll
    for (int m = 0; m < X_FULL_LOADS; ++m) {
      const int xi = tid + m * CTA_THREADS;
      const int tok = xi / VECS_PER_SEGMENT;
      const int x_vec = xi % VECS_PER_SEGMENT;
      *reinterpret_cast<uint4 *>(x_sh + tok * STAGE_PITCH + x_vec * v100_gemv::HALVES_PER_VEC) = xv[m];
    }
    if (tid < X_REM_VECS) {
      const int xi = X_FULL_LOADS * CTA_THREADS + tid;
      const int tok = xi / VECS_PER_SEGMENT;
      const int x_vec = xi % VECS_PER_SEGMENT;
      *reinterpret_cast<uint4 *>(x_sh + tok * STAGE_PITCH + x_vec * v100_gemv::HALVES_PER_VEC) = xv_tail;
    }
  };

  load_raw(0);
  store();
  __syncthreads();
  const int k_off = k_split * SLICE_HALVES;
  const __half *a_row = w_sh + (r_blk * ROWS_PER_QUAD_PAIR + slot) * STAGE_PITCH + k_off;
  const __half *b_row = x_sh + (quad_pair * ROWS_PER_QUAD_PAIR + slot) * STAGE_PITCH + k_off;
  const int tail_k_off = quad_pair * TAIL_VECS * v100_gemv::HALVES_PER_VEC;
  const __half *a_tail = a_row + tail_k_off;
  const __half *b_tail = x_sh + (BATCH32_COLS + slot) * STAGE_PITCH + k_off + tail_k_off;
  for (int seg = 0; seg < segments; ++seg) {
    if (seg + 1 < segments) {
      load_raw(seg + 1);
    }
#pragma unroll
    for (int c = 0; c < SLICE_VECS; ++c) {
      const uint4 a = *reinterpret_cast<const uint4 *>(a_row + c * v100_gemv::HALVES_PER_VEC);
      const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc, a.x, a.y, b.x, b.y);
      mma_m8n8k4(acc, a.z, a.w, b.z, b.w);
    }
#pragma unroll
    for (int tc = 0; tc < TAIL_VECS; ++tc) {
      const uint4 at = *reinterpret_cast<const uint4 *>(a_tail + tc * v100_gemv::HALVES_PER_VEC);
      const uint4 bt = *reinterpret_cast<const uint4 *>(b_tail + tc * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc_tail, at.x, at.y, bt.x, bt.y);
      mma_m8n8k4(acc_tail, at.z, at.w, bt.z, bt.w);
    }
    if (seg + 1 < segments) {
      __syncthreads();
      store();
      __syncthreads();
    }
  }
  // acc_row and acc_col ignore lane bits 2..3, so quad-pairs sum token tile 32..39 in registers.
#pragma unroll
  for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
    acc_tail[i] += __shfl_xor_sync(v100_gemv::FULL_MASK, acc_tail[i], SHFL_QP_STEP0);
    acc_tail[i] += __shfl_xor_sync(v100_gemv::FULL_MASK, acc_tail[i], SHFL_QP_STEP1);
  }
  __syncthreads();
  float *partial = reinterpret_cast<float *>(stage);
#pragma unroll
  for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
    const int r = r_blk * ROWS_PER_QUAD_PAIR + acc_row(lane, i);
    const int t = quad_pair * ROWS_PER_QUAD_PAIR + acc_col(lane, i);
    partial[(k_split * BATCH40_COLS + t) * CTA_ROWS + r] = acc[i];
    if (quad_pair == 0) {
      const int t_tail = BATCH32_COLS + acc_col(lane, i);
      partial[(k_split * BATCH40_COLS + t_tail) * CTA_ROWS + r] = acc_tail[i];
    }
  }
  __syncthreads();

  const int r = tid % CTA_ROWS;
  const int row = tile_base + r;
  if (row >= n) {
    return;
  }
  float sc = 1.0f;
  if constexpr (W8) {
    sc = scales[row];
  }
  const float b_val = bias != nullptr ? __half2float(bias[row]) : 0.0f;
  const SplitRow sr = resolve_split_row(out, row);
  const int t_init = tid / CTA_ROWS;
#pragma unroll
  for (int s = 0; s < BATCH40_COLS / T_STRIDE; ++s) {
    const int t = t_init + s * T_STRIDE;
    if (t < tokens) {
      float sum = partial[t * CTA_ROWS + r];
#pragma unroll
      for (int ks = 1; ks < K_SPLITS; ++ks) {
        sum += partial[(ks * BATCH40_COLS + t) * CTA_ROWS + r];
      }
      if constexpr (W8) {
        sum *= sc;
      }
      if (bias != nullptr) {
        sum += b_val;
      }
      sr.dst[(size_t)t * sr.width] = __float2half_rn(sum);
    }
  }
}

template <int CTA_ROWS>
__global__ void __launch_bounds__(WIDE_THREADS, batch40_k128_min_blocks(CTA_ROWS))
    dense_tc_40_w8_k128_kernel(v100_gemv::XRows xr, const void *__restrict__ w, const float *__restrict__ scales,
                               const __half *__restrict__ bias, SplitOut out, int tokens, int n, int k) {
  constexpr int CTA_WARPS = WIDE_WARPS;
  constexpr int CTA_THREADS = WIDE_THREADS;
  constexpr int ROW_BLOCKS = CTA_ROWS / TILE_ROWS;
  constexpr int K_SPLITS = CTA_WARPS / ROW_BLOCKS;
  constexpr int SLICE_HALVES = K128_SEGMENT / K_SPLITS;
  constexpr int SLICE_VECS = SLICE_HALVES / v100_gemv::HALVES_PER_VEC;
  constexpr int TAIL_VECS = SLICE_VECS / QUAD_PAIRS_PER_WARP;
  constexpr int STAGE_LOAD_HALVES = (CTA_ROWS + BATCH40_COLS) * K128_PITCH;
  constexpr int STAGE_PARTIAL_HALVES =
      K_SPLITS * BATCH40_COLS * CTA_ROWS * static_cast<int>(sizeof(float) / sizeof(__half));
  constexpr int STAGE_HALVES =
      STAGE_LOAD_HALVES > STAGE_PARTIAL_HALVES ? STAGE_LOAD_HALVES : STAGE_PARTIAL_HALVES;
  constexpr int W_LOADS = (CTA_ROWS * K128_W8_U4_VECS) / CTA_THREADS;
  constexpr int X_FULL_LOADS = (BATCH40_COLS * K128_F16_VECS) / CTA_THREADS;
  constexpr int X_REM_VECS = (BATCH40_COLS * K128_F16_VECS) % CTA_THREADS;
  constexpr int T_STRIDE = CTA_THREADS / CTA_ROWS;
  constexpr bool STREAM_W = CTA_ROWS >= CTA_ROWS_LARGE;
  static_assert(CTA_ROWS == CTA_ROWS_MED || CTA_ROWS == CTA_ROWS_LARGE, "M<=40 W8 K128 expects 32 or 64 rows");
  static_assert(ROW_BLOCKS * K_SPLITS == CTA_WARPS, "M<=40 W8 K128 warps cover row and K blocks");
  static_assert(W_LOADS * CTA_THREADS == CTA_ROWS * K128_W8_U4_VECS, "W8 K128 tile splits evenly");
  static_assert(TAIL_VECS * QUAD_PAIRS_PER_WARP == SLICE_VECS, "tail K128 slice splits evenly across quad-pairs");
  static_assert(BATCH40_COLS % T_STRIDE == 0, "X40 epilogue splits evenly across threads");
  static_assert(K_SPLITS * BATCH40_COLS * CTA_ROWS * sizeof(float) <= STAGE_HALVES * sizeof(__half),
                "M<=40 W8 K128 K-split partial sums fit inside stage shared memory");

  __shared__ __align__(16) __half stage[STAGE_HALVES];
  __half *w_sh = stage;
  __half *x_sh = stage + CTA_ROWS * K128_PITCH;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int r_blk = warp % ROW_BLOCKS;
  const int k_split = warp / ROW_BLOCKS;
  const int quad_pair = (lane >> 2) & 3;
  const int slot = slot_of(lane);
  const int tile_base = blockIdx.x * CTA_ROWS;
  const int segments = (k + K128_SEGMENT - 1) / K128_SEGMENT;

  float acc0[8] = {};
  float acc1[8] = {};
  float acc_tail0[8] = {};
  float acc_tail1[8] = {};
  uint4 w_raw[W_LOADS];
  uint4 xv[X_FULL_LOADS];
  uint4 xv_tail = make_uint4(0, 0, 0, 0);
  const auto load_raw = [&](int seg) {
#pragma unroll
    for (int m = 0; m < W_LOADS; ++m) {
      const int wi = tid + m * CTA_THREADS;
      const int w_r = wi / K128_W8_U4_VECS;
      const int w_vec = wi % K128_W8_U4_VECS;
      const int w_col = seg * K128_SEGMENT + w_vec * K128_W8_ALIGN;
      w_raw[m] = load_w8_u4<STREAM_W>(w, min(tile_base + w_r, n - 1), k, w_col);
    }
#pragma unroll
    for (int m = 0; m < X_FULL_LOADS; ++m) {
      const int xi = tid + m * CTA_THREADS;
      const int tok = min(xi / K128_F16_VECS, tokens - 1);
      const int x_vec = xi % K128_F16_VECS;
      const int x_col = seg * K128_SEGMENT + x_vec * v100_gemv::HALVES_PER_VEC;
      xv[m] = x_col < k ? v100_gemv::load_x<false>(xr, tok, x_col / v100_gemv::HALVES_PER_VEC)
                        : make_uint4(0, 0, 0, 0);
    }
    if (tid < X_REM_VECS) {
      const int xi = X_FULL_LOADS * CTA_THREADS + tid;
      const int tok = min(xi / K128_F16_VECS, tokens - 1);
      const int x_vec = xi % K128_F16_VECS;
      const int x_col = seg * K128_SEGMENT + x_vec * v100_gemv::HALVES_PER_VEC;
      xv_tail = x_col < k ? v100_gemv::load_x<false>(xr, tok, x_col / v100_gemv::HALVES_PER_VEC)
                          : make_uint4(0, 0, 0, 0);
    }
  };
  const auto store = [&]() {
#pragma unroll
    for (int m = 0; m < W_LOADS; ++m) {
      const int wi = tid + m * CTA_THREADS;
      const int w_r = wi / K128_W8_U4_VECS;
      const int w_vec = wi % K128_W8_U4_VECS;
      store_w8_u4_unpacked(w_sh + w_r * K128_PITCH + (W8_U4_F16_VECS * w_vec) * v100_gemv::HALVES_PER_VEC, w_raw[m]);
    }
#pragma unroll
    for (int m = 0; m < X_FULL_LOADS; ++m) {
      const int xi = tid + m * CTA_THREADS;
      const int tok = xi / K128_F16_VECS;
      const int x_vec = xi % K128_F16_VECS;
      *reinterpret_cast<uint4 *>(x_sh + tok * K128_PITCH + x_vec * v100_gemv::HALVES_PER_VEC) = xv[m];
    }
    if (tid < X_REM_VECS) {
      const int xi = X_FULL_LOADS * CTA_THREADS + tid;
      const int tok = xi / K128_F16_VECS;
      const int x_vec = xi % K128_F16_VECS;
      *reinterpret_cast<uint4 *>(x_sh + tok * K128_PITCH + x_vec * v100_gemv::HALVES_PER_VEC) = xv_tail;
    }
  };

  load_raw(0);
  store();
  __syncthreads();
  const int k_off = k_split * SLICE_HALVES;
  const __half *a0_row = w_sh + (r_blk * TILE_ROWS + slot) * K128_PITCH + k_off;
  const __half *b_row = x_sh + (quad_pair * ROWS_PER_QUAD_PAIR + slot) * K128_PITCH + k_off;
  const int tail_k_off = quad_pair * TAIL_VECS * v100_gemv::HALVES_PER_VEC;
  const __half *a0_tail = a0_row + tail_k_off;
  const __half *b_tail = x_sh + (BATCH32_COLS + slot) * K128_PITCH + k_off + tail_k_off;
  for (int seg = 0; seg < segments; ++seg) {
    if (seg + 1 < segments) {
      load_raw(seg + 1);
    }
#pragma unroll
    for (int c = 0; c < SLICE_VECS; ++c) {
      const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * v100_gemv::HALVES_PER_VEC);
      const uint4 a0 = *reinterpret_cast<const uint4 *>(a0_row + c * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc0, a0.x, a0.y, b.x, b.y);
      mma_m8n8k4(acc0, a0.z, a0.w, b.z, b.w);
      const uint4 a1 =
          *reinterpret_cast<const uint4 *>(a0_row + ROWS_PER_QUAD_PAIR * K128_PITCH + c * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc1, a1.x, a1.y, b.x, b.y);
      mma_m8n8k4(acc1, a1.z, a1.w, b.z, b.w);
    }
#pragma unroll
    for (int tc = 0; tc < TAIL_VECS; ++tc) {
      const uint4 bt = *reinterpret_cast<const uint4 *>(b_tail + tc * v100_gemv::HALVES_PER_VEC);
      const uint4 at0 = *reinterpret_cast<const uint4 *>(a0_tail + tc * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc_tail0, at0.x, at0.y, bt.x, bt.y);
      mma_m8n8k4(acc_tail0, at0.z, at0.w, bt.z, bt.w);
      const uint4 at1 = *reinterpret_cast<const uint4 *>(a0_tail + ROWS_PER_QUAD_PAIR * K128_PITCH +
                                                         tc * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc_tail1, at1.x, at1.y, bt.x, bt.y);
      mma_m8n8k4(acc_tail1, at1.z, at1.w, bt.z, bt.w);
    }
    if (seg + 1 < segments) {
      __syncthreads();
      store();
      __syncthreads();
    }
  }
#pragma unroll
  for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
    acc_tail0[i] += __shfl_xor_sync(v100_gemv::FULL_MASK, acc_tail0[i], SHFL_QP_STEP0);
    acc_tail0[i] += __shfl_xor_sync(v100_gemv::FULL_MASK, acc_tail0[i], SHFL_QP_STEP1);
    acc_tail1[i] += __shfl_xor_sync(v100_gemv::FULL_MASK, acc_tail1[i], SHFL_QP_STEP0);
    acc_tail1[i] += __shfl_xor_sync(v100_gemv::FULL_MASK, acc_tail1[i], SHFL_QP_STEP1);
  }
  __syncthreads();
  float *partial = reinterpret_cast<float *>(stage);
#pragma unroll
  for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
    const int r0 = r_blk * TILE_ROWS + acc_row(lane, i);
    const int r1 = r0 + ROWS_PER_QUAD_PAIR;
    const int t = quad_pair * ROWS_PER_QUAD_PAIR + acc_col(lane, i);
    partial[(k_split * BATCH40_COLS + t) * CTA_ROWS + r0] = acc0[i];
    partial[(k_split * BATCH40_COLS + t) * CTA_ROWS + r1] = acc1[i];
    if (quad_pair == 0) {
      const int t_tail = BATCH32_COLS + acc_col(lane, i);
      partial[(k_split * BATCH40_COLS + t_tail) * CTA_ROWS + r0] = acc_tail0[i];
      partial[(k_split * BATCH40_COLS + t_tail) * CTA_ROWS + r1] = acc_tail1[i];
    }
  }
  __syncthreads();

  const int r = tid % CTA_ROWS;
  const int row = tile_base + r;
  if (row >= n) {
    return;
  }
  const float sc = scales[row];
  const float b_val = bias != nullptr ? __half2float(bias[row]) : 0.0f;
  const SplitRow sr = resolve_split_row(out, row);
  const int t_init = tid / CTA_ROWS;
#pragma unroll
  for (int s = 0; s < BATCH40_COLS / T_STRIDE; ++s) {
    const int t = t_init + s * T_STRIDE;
    if (t < tokens) {
      float sum = partial[t * CTA_ROWS + r];
      if constexpr (K_SPLITS > 1) {
#pragma unroll
        for (int ks = 1; ks < K_SPLITS; ++ks) {
          sum += partial[(ks * BATCH40_COLS + t) * CTA_ROWS + r];
        }
      }
      sum *= sc;
      if (bias != nullptr) {
        sum += b_val;
      }
      sr.dst[(size_t)t * sr.width] = __float2half_rn(sum);
    }
  }
}

template <bool W8, bool GLU>
__global__ void __launch_bounds__(NARROW_THREADS, NARROW_MIN_BLOCKS)
    dense_tc_40_narrow_kernel(v100_gemv::XRows xr, const void *__restrict__ w, const float *__restrict__ scales,
                              const __half *__restrict__ bias, SplitOut out, int tokens, int n, int k) {
  __shared__ __align__(16) __half stage[NARROW_STAGE_HALVES];
  __half *w_sh = stage;
  __half *x_sh = stage + NARROW_ROWS * NARROW_PITCH;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int k_split = warp;
  const int quad_pair = (lane >> 2) & 3;
  const int slot = slot_of(lane);
  const int tile_base = blockIdx.x * NARROW_ROWS;
  const int segments = (k + NARROW_SEGMENT - 1) / NARROW_SEGMENT;

  float acc[8] = {};
  float acc_tail[8] = {};
  uint4 w_raw[NARROW_W_LOADS] = {};
  uint4 xv[NARROW_X_LOADS];
  const auto load_raw = [&](int seg) {
    if constexpr (W8) {
      if (tid < NARROW_W8_U4_LOADS) {
        const int w_r = tid / NARROW_W8_U4_VECS;
        const int w_vec = tid % NARROW_W8_U4_VECS;
        const int w_col = seg * NARROW_SEGMENT + w_vec * K128_W8_ALIGN;
        w_raw[0] = load_w8_u4<false>(w, min(tile_base + w_r, n - 1), k, w_col);
      }
    } else {
#pragma unroll
      for (int m = 0; m < NARROW_W_LOADS; ++m) {
        const int wi = tid + m * NARROW_THREADS;
        const int w_r = wi / NARROW_VECS_PER_SEG;
        const int w_vec = wi % NARROW_VECS_PER_SEG;
        const int w_col = seg * NARROW_SEGMENT + w_vec * v100_gemv::HALVES_PER_VEC;
        w_raw[m] = load_w_raw<false>(w, min(tile_base + w_r, n - 1), k, w_col);
      }
    }
#pragma unroll
    for (int m = 0; m < NARROW_X_LOADS; ++m) {
      const int xi = tid + m * NARROW_THREADS;
      const int tok = min(xi / NARROW_VECS_PER_SEG, tokens - 1);
      const int x_vec = xi % NARROW_VECS_PER_SEG;
      const int x_col = seg * NARROW_SEGMENT + x_vec * v100_gemv::HALVES_PER_VEC;
      xv[m] = x_col < k ? v100_gemv::load_x<GLU>(xr, tok, x_col / v100_gemv::HALVES_PER_VEC)
                        : make_uint4(0, 0, 0, 0);
    }
  };
  const auto store = [&]() {
    if constexpr (W8) {
      if (tid < NARROW_W8_U4_LOADS) {
        const int w_r = tid / NARROW_W8_U4_VECS;
        const int w_vec = tid % NARROW_W8_U4_VECS;
        store_w8_u4_unpacked(w_sh + w_r * NARROW_PITCH + (W8_U4_F16_VECS * w_vec) * v100_gemv::HALVES_PER_VEC,
                             w_raw[0]);
      }
    } else {
#pragma unroll
      for (int m = 0; m < NARROW_W_LOADS; ++m) {
        const int wi = tid + m * NARROW_THREADS;
        const int w_r = wi / NARROW_VECS_PER_SEG;
        const int w_vec = wi % NARROW_VECS_PER_SEG;
        *reinterpret_cast<uint4 *>(w_sh + w_r * NARROW_PITCH + w_vec * v100_gemv::HALVES_PER_VEC) = w_raw[m];
      }
    }
#pragma unroll
    for (int m = 0; m < NARROW_X_LOADS; ++m) {
      const int xi = tid + m * NARROW_THREADS;
      const int tok = xi / NARROW_VECS_PER_SEG;
      const int x_vec = xi % NARROW_VECS_PER_SEG;
      *reinterpret_cast<uint4 *>(x_sh + tok * NARROW_PITCH + x_vec * v100_gemv::HALVES_PER_VEC) = xv[m];
    }
  };

  load_raw(0);
  store();
  __syncthreads();
  const int k_off = k_split * NARROW_SLICE_HALVES;
  const __half *a_row = w_sh + slot * NARROW_PITCH + k_off;
  const __half *b_row = x_sh + (quad_pair * ROWS_PER_QUAD_PAIR + slot) * NARROW_PITCH + k_off;
  const int tail_k_off = quad_pair * NARROW_TAIL_VECS * v100_gemv::HALVES_PER_VEC;
  const __half *a_tail = a_row + tail_k_off;
  const __half *b_tail = x_sh + (BATCH32_COLS + slot) * NARROW_PITCH + k_off + tail_k_off;
  for (int seg = 0; seg < segments; ++seg) {
    if (seg + 1 < segments) {
      load_raw(seg + 1);
    }
#pragma unroll
    for (int c = 0; c < NARROW_SLICE_VECS; ++c) {
      const uint4 a = *reinterpret_cast<const uint4 *>(a_row + c * v100_gemv::HALVES_PER_VEC);
      const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc, a.x, a.y, b.x, b.y);
      mma_m8n8k4(acc, a.z, a.w, b.z, b.w);
    }
#pragma unroll
    for (int tc = 0; tc < NARROW_TAIL_VECS; ++tc) {
      const uint4 at = *reinterpret_cast<const uint4 *>(a_tail + tc * v100_gemv::HALVES_PER_VEC);
      const uint4 bt = *reinterpret_cast<const uint4 *>(b_tail + tc * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc_tail, at.x, at.y, bt.x, bt.y);
      mma_m8n8k4(acc_tail, at.z, at.w, bt.z, bt.w);
    }
    if (seg + 1 < segments) {
      __syncthreads();
      store();
      __syncthreads();
    }
  }
#pragma unroll
  for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
    acc_tail[i] += __shfl_xor_sync(v100_gemv::FULL_MASK, acc_tail[i], SHFL_QP_STEP0);
    acc_tail[i] += __shfl_xor_sync(v100_gemv::FULL_MASK, acc_tail[i], SHFL_QP_STEP1);
  }
  __syncthreads();
  float *partial = reinterpret_cast<float *>(stage);
#pragma unroll
  for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
    const int r = acc_row(lane, i);
    const int t = quad_pair * ROWS_PER_QUAD_PAIR + acc_col(lane, i);
    partial[(k_split * BATCH40_COLS + t) * NARROW_ROWS + r] = acc[i];
    if (quad_pair == 0) {
      const int t_tail = BATCH32_COLS + acc_col(lane, i);
      partial[(k_split * BATCH40_COLS + t_tail) * NARROW_ROWS + r] = acc_tail[i];
    }
  }
  __syncthreads();

  const int r = tid % NARROW_ROWS;
  const int row = tile_base + r;
  if (row >= n) {
    return;
  }
  float sc = 1.0f;
  if constexpr (W8) {
    sc = scales[row];
  }
  const float b_val = bias != nullptr ? __half2float(bias[row]) : 0.0f;
  const SplitRow sr = resolve_split_row(out, row);
#pragma unroll
  for (int t = tid / NARROW_ROWS; t < BATCH40_COLS; t += NARROW_THREADS / NARROW_ROWS) {
    if (t < tokens) {
      float sum = partial[t * NARROW_ROWS + r];
#pragma unroll
      for (int ks = 1; ks < NARROW_K_SPLITS; ++ks) {
        sum += partial[(ks * BATCH40_COLS + t) * NARROW_ROWS + r];
      }
      if constexpr (W8) {
        sum *= sc;
      }
      if (bias != nullptr) {
        sum += b_val;
      }
      sr.dst[(size_t)t * sr.width] = __float2half_rn(sum);
    }
  }
}

template <bool W8, bool GLU>
__global__ void __launch_bounds__(NARROW_THREADS, NARROW_MIN_BLOCKS)
    dense_tc_32_narrow_kernel(v100_gemv::XRows xr, const void *__restrict__ w, const float *__restrict__ scales,
                              const __half *__restrict__ bias, SplitOut out, int tokens, int n, int k) {
  __shared__ __align__(16) __half stage[NARROW32_STAGE_HALVES];
  __half *w_sh = stage;
  __half *x_sh = stage + NARROW_ROWS * NARROW_PITCH;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int k_split = warp;
  const int quad_pair = (lane >> 2) & 3;
  const int slot = slot_of(lane);
  const int tile_base = blockIdx.x * NARROW_ROWS;
  const int tok_base = blockIdx.y * BATCH32_COLS;
  const int segments = (k + NARROW_SEGMENT - 1) / NARROW_SEGMENT;

  float acc[8] = {};
  uint4 w_raw[NARROW_W_LOADS] = {};
  uint4 xv[NARROW32_X_LOADS];
  const auto load_raw = [&](int seg) {
    if constexpr (W8) {
      if (tid < NARROW_W8_U4_LOADS) {
        const int w_r = tid / NARROW_W8_U4_VECS;
        const int w_vec = tid % NARROW_W8_U4_VECS;
        const int w_col = seg * NARROW_SEGMENT + w_vec * K128_W8_ALIGN;
        w_raw[0] = load_w8_u4<false>(w, min(tile_base + w_r, n - 1), k, w_col);
      }
    } else {
#pragma unroll
      for (int m = 0; m < NARROW_W_LOADS; ++m) {
        const int wi = tid + m * NARROW_THREADS;
        const int w_r = wi / NARROW_VECS_PER_SEG;
        const int w_vec = wi % NARROW_VECS_PER_SEG;
        const int w_col = seg * NARROW_SEGMENT + w_vec * v100_gemv::HALVES_PER_VEC;
        w_raw[m] = load_w_raw<false>(w, min(tile_base + w_r, n - 1), k, w_col);
      }
    }
#pragma unroll
    for (int m = 0; m < NARROW32_X_LOADS; ++m) {
      const int xi = tid + m * NARROW_THREADS;
      const int tok = min(tok_base + xi / NARROW_VECS_PER_SEG, tokens - 1);
      const int x_vec = xi % NARROW_VECS_PER_SEG;
      const int x_col = seg * NARROW_SEGMENT + x_vec * v100_gemv::HALVES_PER_VEC;
      xv[m] = x_col < k ? v100_gemv::load_x<GLU>(xr, tok, x_col / v100_gemv::HALVES_PER_VEC)
                        : make_uint4(0, 0, 0, 0);
    }
  };
  const auto store = [&]() {
    if constexpr (W8) {
      if (tid < NARROW_W8_U4_LOADS) {
        const int w_r = tid / NARROW_W8_U4_VECS;
        const int w_vec = tid % NARROW_W8_U4_VECS;
        store_w8_u4_unpacked(w_sh + w_r * NARROW_PITCH + (W8_U4_F16_VECS * w_vec) * v100_gemv::HALVES_PER_VEC,
                             w_raw[0]);
      }
    } else {
#pragma unroll
      for (int m = 0; m < NARROW_W_LOADS; ++m) {
        const int wi = tid + m * NARROW_THREADS;
        const int w_r = wi / NARROW_VECS_PER_SEG;
        const int w_vec = wi % NARROW_VECS_PER_SEG;
        *reinterpret_cast<uint4 *>(w_sh + w_r * NARROW_PITCH + w_vec * v100_gemv::HALVES_PER_VEC) = w_raw[m];
      }
    }
#pragma unroll
    for (int m = 0; m < NARROW32_X_LOADS; ++m) {
      const int xi = tid + m * NARROW_THREADS;
      const int tok = xi / NARROW_VECS_PER_SEG;
      const int x_vec = xi % NARROW_VECS_PER_SEG;
      *reinterpret_cast<uint4 *>(x_sh + tok * NARROW_PITCH + x_vec * v100_gemv::HALVES_PER_VEC) = xv[m];
    }
  };

  load_raw(0);
  store();
  __syncthreads();
  const int k_off = k_split * NARROW_SLICE_HALVES;
  const __half *a_row = w_sh + slot * NARROW_PITCH + k_off;
  const __half *b_row = x_sh + (quad_pair * ROWS_PER_QUAD_PAIR + slot) * NARROW_PITCH + k_off;
  for (int seg = 0; seg < segments; ++seg) {
    if (seg + 1 < segments) {
      load_raw(seg + 1);
    }
#pragma unroll
    for (int c = 0; c < NARROW_SLICE_VECS; ++c) {
      const uint4 a = *reinterpret_cast<const uint4 *>(a_row + c * v100_gemv::HALVES_PER_VEC);
      const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc, a.x, a.y, b.x, b.y);
      mma_m8n8k4(acc, a.z, a.w, b.z, b.w);
    }
    if (seg + 1 < segments) {
      __syncthreads();
      store();
      __syncthreads();
    }
  }
  __syncthreads();
  float *partial = reinterpret_cast<float *>(stage);
#pragma unroll
  for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
    const int r = acc_row(lane, i);
    const int t_local = quad_pair * ROWS_PER_QUAD_PAIR + acc_col(lane, i);
    partial[(k_split * BATCH32_COLS + t_local) * NARROW_ROWS + r] = acc[i];
  }
  __syncthreads();

  const int r = tid % NARROW_ROWS;
  const int t_local = tid / NARROW_ROWS;
  const int row = tile_base + r;
  const int t = tok_base + t_local;
  if (row >= n || t >= tokens) {
    return;
  }
  float sum = partial[t_local * NARROW_ROWS + r];
#pragma unroll
  for (int ks = 1; ks < NARROW_K_SPLITS; ++ks) {
    sum += partial[(ks * BATCH32_COLS + t_local) * NARROW_ROWS + r];
  }
  if constexpr (W8) {
    sum *= scales[row];
  }
  if (bias != nullptr) {
    sum += __half2float(bias[row]);
  }
  const SplitRow sr = resolve_split_row(out, row);
  sr.dst[(size_t)t * sr.width] = __float2half_rn(sum);
}

template <bool W8, bool GLU>
__global__ void __launch_bounds__(THREADS, MIN_BLOCKS_BATCH)
    dense_tc_64_kernel(v100_gemv::XRows xr, const void *__restrict__ w, const float *__restrict__ scales,
                       const __half *__restrict__ bias, SplitOut out, int tokens, int n, int k) {
  __shared__ __align__(16) __half stage[STAGE64_HALVES];
  __half *w_sh = stage;
  __half *x_sh = stage + TILE_ROWS * STAGE_PITCH;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int r_blk = warp & 1;
  const int t_blk = warp >> 1;
  const int quad_pair = (lane >> 2) & 3;
  const int slot = slot_of(lane);
  const int tile_base = blockIdx.x * TILE_ROWS;
  const int tok_base = blockIdx.y * BATCH64_COLS;
  const int w_r = tid / VECS_PER_SEGMENT;
  const int w_vec = tid % VECS_PER_SEGMENT;
  const int segments = (k + SEGMENT - 1) / SEGMENT;

  float acc[8] = {};
  typename RawWVec<W8>::Type w_raw;
  uint4 xv[LOADS_X_64];
  const auto load_raw = [&](int seg) {
    const int w_col = seg * SEGMENT + w_vec * v100_gemv::HALVES_PER_VEC;
    w_raw = load_w_raw<W8>(w, min(tile_base + w_r, n - 1), k, w_col);
#pragma unroll
    for (int m = 0; m < LOADS_X_64; ++m) {
      const int xi = tid + m * THREADS;
      const int tok = min(tok_base + xi / VECS_PER_SEGMENT, tokens - 1);
      const int x_vec = xi % VECS_PER_SEGMENT;
      const int x_col = seg * SEGMENT + x_vec * v100_gemv::HALVES_PER_VEC;
      xv[m] = x_col < k ? v100_gemv::load_x<GLU>(xr, tok, x_col / v100_gemv::HALVES_PER_VEC)
                        : make_uint4(0, 0, 0, 0);
    }
  };
  const auto store = [&]() {
    *reinterpret_cast<uint4 *>(w_sh + w_r * STAGE_PITCH + w_vec * v100_gemv::HALVES_PER_VEC) =
        unpack_w_raw<W8>(w_raw);
#pragma unroll
    for (int m = 0; m < LOADS_X_64; ++m) {
      const int xi = tid + m * THREADS;
      const int tok = xi / VECS_PER_SEGMENT;
      const int x_vec = xi % VECS_PER_SEGMENT;
      *reinterpret_cast<uint4 *>(x_sh + tok * STAGE_PITCH + x_vec * v100_gemv::HALVES_PER_VEC) = xv[m];
    }
  };

  load_raw(0);
  store();
  __syncthreads();
  const __half *a_row = w_sh + (r_blk * ROWS_PER_QUAD_PAIR + slot) * STAGE_PITCH;
  const __half *b_row = x_sh + (t_blk * BATCH32_COLS + quad_pair * ROWS_PER_QUAD_PAIR + slot) * STAGE_PITCH;
  for (int seg = 0; seg < segments; ++seg) {
    if (seg + 1 < segments) {
      load_raw(seg + 1);
    }
#pragma unroll
    for (int c = 0; c < VECS_PER_SEGMENT; ++c) {
      const uint4 a = *reinterpret_cast<const uint4 *>(a_row + c * v100_gemv::HALVES_PER_VEC);
      const uint4 b = *reinterpret_cast<const uint4 *>(b_row + c * v100_gemv::HALVES_PER_VEC);
      mma_m8n8k4(acc, a.x, a.y, b.x, b.y);
      mma_m8n8k4(acc, a.z, a.w, b.z, b.w);
    }
    if (seg + 1 < segments) {
      __syncthreads();
      store();
      __syncthreads();
    }
  }
  __syncthreads();
  float *out_sh = reinterpret_cast<float *>(stage);
#pragma unroll
  for (int i = 0; i < ROWS_PER_QUAD_PAIR; ++i) {
    const int r = r_blk * ROWS_PER_QUAD_PAIR + acc_row(lane, i);
    const int t = t_blk * BATCH32_COLS + quad_pair * ROWS_PER_QUAD_PAIR + acc_col(lane, i);
    out_sh[t * TILE_ROWS + r] = acc[i];
  }
  __syncthreads();
  for (int idx = tid; idx < BATCH64_COLS * TILE_ROWS; idx += THREADS) {
    const int r = idx % TILE_ROWS;
    const int t_local = idx / TILE_ROWS;
    const int t = tok_base + t_local;
    const int row = tile_base + r;
    if (t >= tokens || row >= n) {
      continue;
    }
    float sum = out_sh[t_local * TILE_ROWS + r];
    if constexpr (W8) {
      sum *= scales[row];
    }
    if (bias != nullptr) {
      sum += __half2float(bias[row]);
    }
    v100_gemv::write_split_elem(out, row, t, __float2half_rn(sum));
  }
}

template <int LANES, bool GLU>
__global__ void __launch_bounds__(v100_gemv::GEMV_THREADS)
    w8_gemv_1_kernel(v100_gemv::XRows xr, const int8_t *__restrict__ w, const float *__restrict__ scales,
                     const __half *__restrict__ bias, SplitOut out, int n, int k) {
  constexpr int ROWS_PER_BLOCK = v100_gemv::GEMV_THREADS / LANES;
  constexpr int IN_FLIGHT = (GLU && LANES == 1) ? 2 : v100_gemv::VECS_IN_FLIGHT;
  const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / LANES;
  const int lane = threadIdx.x % LANES;
  const bool valid = row < n;
  const int k_vecs = k / v100_gemv::HALVES_PER_VEC;
  const uint2 *wr = reinterpret_cast<const uint2 *>(w + (size_t)(valid ? row : 0) * k);

  float acc = 0.0f;
  for (int base = 0; base < k_vecs; base += LANES * IN_FLIGHT) {
    uint2 wv[IN_FLIGHT];
    uint4 xv[IN_FLIGHT];
#pragma unroll
    for (int v = 0; v < IN_FLIGHT; ++v) {
      const int c = base + lane + v * LANES;
      if (valid && c < k_vecs) {
        wv[v] = __ldg(wr + c);
        xv[v] = v100_gemv::load_x<GLU>(xr, 0, c);
      }
    }
#pragma unroll
    for (int v = 0; v < IN_FLIGHT; ++v) {
      const int c = base + lane + v * LANES;
      if (valid && c < k_vecs) {
        acc += dot8_i8_f16(wv[v], xv[v]);
      }
    }
  }
#pragma unroll
  for (int offset = LANES / 2; offset > 0; offset /= 2) {
    acc += __shfl_xor_sync(v100_gemv::FULL_MASK, acc, offset);
  }
  if (!valid || lane != 0) {
    return;
  }
  float val = acc * scales[row];
  if (bias != nullptr) {
    val += __half2float(bias[row]);
  }
  v100_gemv::write_split_elem(out, row, 0, __float2half_rn(val));
}

__global__ void __launch_bounds__(QUANT_THREADS)
    w8_quantize_kernel(const __half *__restrict__ w_f16, int8_t *__restrict__ w_i8, float *__restrict__ scales,
                       int n, int k) {
  __shared__ float partial[QUANT_THREADS / WARP];
  const int row = blockIdx.x;
  if (row >= n) {
    return;
  }
  const int tid = threadIdx.x;
  const int k_vecs = k / v100_gemv::HALVES_PER_VEC;
  const uint4 *src = reinterpret_cast<const uint4 *>(w_f16 + (size_t)row * k);
  float amax = 0.0f;
  for (int c = tid; c < k_vecs; c += QUANT_THREADS) {
    const uint4 v = __ldg(src + c);
    const __half2 *h = reinterpret_cast<const __half2 *>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h[i]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
#pragma unroll
  for (int offset = WARP / 2; offset > 0; offset /= 2) {
    amax = fmaxf(amax, __shfl_xor_sync(v100_gemv::FULL_MASK, amax, offset));
  }
  if (tid % WARP == 0) {
    partial[tid / WARP] = amax;
  }
  __syncthreads();
  amax = 0.0f;
#pragma unroll
  for (int w = 0; w < QUANT_THREADS / WARP; ++w) {
    amax = fmaxf(amax, partial[w]);
  }
  const float scale = amax > 0.0f ? (amax / W8_MAX_Q) : 1.0f;
  const float inv = amax > 0.0f ? (W8_MAX_Q / amax) : 0.0f;
  if (tid == 0) {
    scales[row] = scale;
  }
  uint2 *dst = reinterpret_cast<uint2 *>(w_i8 + (size_t)row * k);
  for (int c = tid; c < k_vecs; c += QUANT_THREADS) {
    const uint4 v = __ldg(src + c);
    const __half2 *h = reinterpret_cast<const __half2 *>(&v);
    uint32_t words[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h[i]);
      const int q0 = __float2int_rn(fminf(fmaxf(f.x * inv, -W8_MAX_Q), W8_MAX_Q));
      const int q1 = __float2int_rn(fminf(fmaxf(f.y * inv, -W8_MAX_Q), W8_MAX_Q));
      const uint32_t pair = (static_cast<uint32_t>(q0) & 0xffu) | ((static_cast<uint32_t>(q1) & 0xffu) << 8);
      words[i >> 1] |= pair << ((i & 1) * 16);
    }
    dst[c] = make_uint2(words[0], words[1]);
  }
}

__global__ void __launch_bounds__(DEQUANT_THREADS)
    w8_dequantize_kernel(const int8_t *__restrict__ w_i8, const float *__restrict__ scales,
                         __half *__restrict__ w_f16, int n, int k) {
  const int k_vecs = k / v100_gemv::HALVES_PER_VEC;
  const size_t total = (size_t)n * k_vecs;
  for (size_t idx = (size_t)blockIdx.x * DEQUANT_THREADS + threadIdx.x; idx < total;
       idx += (size_t)gridDim.x * DEQUANT_THREADS) {
    const int row = static_cast<int>(idx / k_vecs);
    const float sc = scales[row];
    const uint2 qw = __ldg(reinterpret_cast<const uint2 *>(w_i8) + idx);
    uint4 fv = unpack_i8x8_to_f16(qw);
    __half2 *h = reinterpret_cast<__half2 *>(&fv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h[i]);
      h[i] = __floats2half2_rn(f.x * sc, f.y * sc);
    }
    reinterpret_cast<uint4 *>(w_f16)[idx] = fv;
  }
}

template <bool W8, bool GLU>
inline cudaError_t launch_tc_any(const v100_gemv::XRows &xr, const void *w, const float *scales, const void *bias,
                                 const SplitOut &out, int tokens, int n, int k, cudaStream_t stream) {
  const __half *b = static_cast<const __half *>(bias);
  const bool u4_w8 = w8_u4_aligned(w, k);
  if (tokens <= TOKEN_COLS) {
    if (n >= LARGE_N_THRESHOLD) {
      const int grid_x = (n + WIDE8_ROWS - 1) / WIDE8_ROWS;
      if constexpr (W8) {
        if (u4_w8) {
          dense_tc_8_wide_w8_k128_kernel<GLU, CTA_ROWS_LARGE>
              <<<grid_x, WIDE_THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
          return cudaGetLastError();
        }
      }
      dense_tc_8_wide_kernel<W8, GLU><<<grid_x, WIDE_THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
    } else {
      if constexpr (W8) {
        if (n >= MED_N_THRESHOLD && u4_w8) {
          if (n > WIDE40_MIN_N) {
            const int grid_x = (n + CTA_ROWS_WIDE40 - 1) / CTA_ROWS_WIDE40;
            dense_tc_8_wide40_w8_k128_kernel<GLU>
                <<<grid_x, WIDE40_THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
            return cudaGetLastError();
          }
          const int grid_x = (n + CTA_ROWS_MED - 1) / CTA_ROWS_MED;
          dense_tc_8_wide_w8_k128_kernel<GLU, CTA_ROWS_MED>
              <<<grid_x, WIDE_THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
          return cudaGetLastError();
        }
      }
      if (n <= NARROW_MAX_N && k >= NARROW_THRESHOLD_K) {
        const int grid_x = (n + NARROW_ROWS - 1) / NARROW_ROWS;
        dense_tc_8_narrow_kernel<W8, GLU><<<grid_x, THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
      } else {
        const int grid_x = (n + TILE_ROWS - 1) / TILE_ROWS;
        dense_tc_8_kernel<W8, GLU><<<grid_x, THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
      }
    }
  } else if (tokens <= BATCH40_COLS) {
    if (n <= NARROW_MAX_N && k >= NARROW_THRESHOLD_K && (!W8 || u4_w8)) {
      const int grid_x = (n + NARROW_ROWS - 1) / NARROW_ROWS;
      if (tokens <= BATCH32_COLS) {
        dense_tc_32_narrow_kernel<W8, GLU>
            <<<dim3(grid_x, 1), NARROW_THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
      } else {
        dense_tc_40_narrow_kernel<W8, GLU>
            <<<grid_x, NARROW_THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
      }
      return cudaGetLastError();
    }
    if constexpr (W8 && !GLU) {
      if (n >= MED_N_THRESHOLD && k >= NARROW_THRESHOLD_K && u4_w8) {
        if (n >= LARGE_N_THRESHOLD) {
          const int grid_x = (n + CTA_ROWS_LARGE - 1) / CTA_ROWS_LARGE;
          dense_tc_40_w8_k128_kernel<CTA_ROWS_LARGE>
              <<<grid_x, WIDE_THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
        } else {
          const int grid_x = (n + CTA_ROWS_MED - 1) / CTA_ROWS_MED;
          dense_tc_40_w8_k128_kernel<CTA_ROWS_MED>
              <<<grid_x, WIDE_THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
        }
        return cudaGetLastError();
      }
    }
    if (tokens <= BATCH32_COLS) {
      if (n >= LARGE_N_THRESHOLD) {
        const int grid_x = (n + CTA_ROWS_LARGE - 1) / CTA_ROWS_LARGE;
        dense_tc_32_kernel<W8, GLU, CTA_ROWS_LARGE>
            <<<grid_x, WIDE_THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
      } else if (n >= MED_N_THRESHOLD) {
        const int grid_x = (n + CTA_ROWS_MED - 1) / CTA_ROWS_MED;
        dense_tc_32_kernel<W8, GLU, CTA_ROWS_MED>
            <<<grid_x, WIDE_THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
      } else {
        const int grid_x = (n + TILE_ROWS - 1) / TILE_ROWS;
        dense_tc_32_kernel<W8, GLU, TILE_ROWS><<<grid_x, THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
      }
    } else if (n >= LARGE_N_THRESHOLD) {
      const int grid_x = (n + CTA_ROWS_LARGE - 1) / CTA_ROWS_LARGE;
      dense_tc_40_kernel<W8, GLU, CTA_ROWS_LARGE>
          <<<grid_x, WIDE_THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
    } else if (n >= MED_N_THRESHOLD) {
      const int grid_x = (n + CTA_ROWS_MED - 1) / CTA_ROWS_MED;
      dense_tc_40_kernel<W8, GLU, CTA_ROWS_MED>
          <<<grid_x, WIDE_THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
    } else {
      const int grid_x = (n + TILE_ROWS - 1) / TILE_ROWS;
      dense_tc_40_kernel<W8, GLU, TILE_ROWS><<<grid_x, THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
    }
  } else if (tokens <= BATCH64_COLS && n <= NARROW_BATCH64_MAX_N && k >= NARROW_THRESHOLD_K && (!W8 || u4_w8)) {
    // Only split 41..=64 across grid.y=2 when N<=256 would starve dense_tc_64 at <=16 CTAs.
    const int grid_x = (n + NARROW_ROWS - 1) / NARROW_ROWS;
    const dim3 grid(grid_x, (tokens + BATCH32_COLS - 1) / BATCH32_COLS);
    dense_tc_32_narrow_kernel<W8, GLU><<<grid, NARROW_THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
  } else {
    const int grid_x = (n + TILE_ROWS - 1) / TILE_ROWS;
    const dim3 grid(grid_x, (tokens + BATCH64_COLS - 1) / BATCH64_COLS);
    dense_tc_64_kernel<W8, GLU><<<grid, THREADS, 0, stream>>>(xr, w, scales, b, out, tokens, n, k);
  }
  return cudaGetLastError();
}

template <bool GLU>
inline cudaError_t launch_w8_m1(const v100_gemv::XRows &xr, const int8_t *w, const float *scales, const void *bias,
                                const SplitOut &out, int n, int k, cudaStream_t stream) {
  const __half *b = static_cast<const __half *>(bias);
  switch (v100_gemv::lanes_for(k)) {
#define V100_W8_LANES(L)                                                                                        \
  case L: {                                                                                                     \
    constexpr int ROWS = v100_gemv::GEMV_THREADS / L;                                                           \
    w8_gemv_1_kernel<L, GLU><<<(n + ROWS - 1) / ROWS, v100_gemv::GEMV_THREADS, 0, stream>>>(xr, w, scales, b,   \
                                                                                             out, n, k);        \
    return cudaGetLastError();                                                                                  \
  }
    V100_W8_LANES(1)
    V100_W8_LANES(2)
    V100_W8_LANES(4)
    V100_W8_LANES(8)
    V100_W8_LANES(16)
    V100_W8_LANES(32)
#undef V100_W8_LANES
    default:
      return cudaErrorInvalidValue;
  }
}

inline cudaError_t launch(const v100_gemv::XRows &xr, const void *w, const void *bias, const SplitOut &out, int tokens,
                          int n, int k, cudaStream_t stream) {
  return launch_tc_any<false, false>(xr, w, nullptr, bias, out, tokens, n, k, stream);
}

}  // namespace v100_tc

extern "C" int32_t mistralrs_v100_dense_tc_max_tokens() { return v100_tc::MAX_TOKENS; }

extern "C" int32_t mistralrs_v100_glu_tc(const void *x, int32_t ld, const void *w, void *y, int32_t tokens, int32_t n,
                                         int32_t k, cudaStream_t stream) {
  if (!v100_tc::applies(tokens, k)) {
    return cudaErrorInvalidValue;
  }
  const v100_gemv::XRows rows = {static_cast<const __half *>(x), ld, k};
  SplitOut out = {};
  out.ptr[0] = static_cast<__half *>(y);
  out.start[1] = n;
  out.parts = 1;
  return v100_tc::launch_tc_any<false, true>(rows, w, nullptr, nullptr, out, tokens, n, k, stream);
}

extern "C" int32_t mistralrs_v100_w8_quantize(const void *w_f16, int8_t *w_i8, float *scales, int32_t n, int32_t k,
                                              cudaStream_t stream) {
  if (n <= 0 || k <= 0 || k % v100_gemv::HALVES_PER_VEC != 0) {
    return cudaErrorInvalidValue;
  }
  v100_tc::w8_quantize_kernel<<<n, v100_tc::QUANT_THREADS, 0, stream>>>(static_cast<const __half *>(w_f16), w_i8,
                                                                        scales, n, k);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_w8_dequantize(const int8_t *w_i8, const float *scales, void *w_f16, int32_t n,
                                                int32_t k, cudaStream_t stream) {
  if (n <= 0 || k <= 0 || k % v100_gemv::HALVES_PER_VEC != 0) {
    return cudaErrorInvalidValue;
  }
  const size_t vecs = (size_t)n * (k / v100_gemv::HALVES_PER_VEC);
  const size_t raw_blocks = (vecs + v100_tc::DEQUANT_THREADS - 1) / v100_tc::DEQUANT_THREADS;
  const unsigned int blocks = static_cast<unsigned int>(
      raw_blocks < v100_tc::MAX_DEQUANT_BLOCKS ? raw_blocks : v100_tc::MAX_DEQUANT_BLOCKS);
  v100_tc::w8_dequantize_kernel<<<blocks, v100_tc::DEQUANT_THREADS, 0, stream>>>(
      w_i8, scales, static_cast<__half *>(w_f16), n, k);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_w8_dense(const void *x, const int8_t *w_i8, const float *scales, const void *bias,
                                           const SplitOut *out, int32_t tokens, int32_t n, int32_t k,
                                           cudaStream_t stream) {
  if (tokens < 1 || tokens > v100_tc::W8_MAX_TOKENS || k <= 0 || k % v100_gemv::HALVES_PER_VEC != 0 ||
      out->parts < 1 || out->parts > MAX_PARTS || out->start[0] != 0 || out->start[out->parts] != n) {
    return cudaErrorInvalidValue;
  }
  const v100_gemv::XRows rows = {static_cast<const __half *>(x), k, 0};
  if (tokens == 1) {
    return v100_tc::launch_w8_m1<false>(rows, w_i8, scales, bias, *out, n, k, stream);
  }
  return v100_tc::launch_tc_any<true, false>(rows, w_i8, scales, bias, *out, tokens, n, k, stream);
}

extern "C" int32_t mistralrs_v100_w8_glu_gemv(const void *x, int32_t ld, const int8_t *w_i8, const float *scales,
                                              void *y, int32_t tokens, int32_t n, int32_t k, cudaStream_t stream) {
  if (tokens < 1 || tokens > v100_tc::W8_MAX_TOKENS || k <= 0 || k % v100_gemv::HALVES_PER_VEC != 0) {
    return cudaErrorInvalidValue;
  }
  const v100_gemv::XRows rows = {static_cast<const __half *>(x), ld, k};
  SplitOut out = {};
  out.ptr[0] = static_cast<__half *>(y);
  out.start[1] = n;
  out.parts = 1;
  if (tokens == 1) {
    return v100_tc::launch_w8_m1<true>(rows, w_i8, scales, nullptr, out, n, k, stream);
  }
  return v100_tc::launch_tc_any<true, true>(rows, w_i8, scales, nullptr, out, tokens, n, k, stream);
}
