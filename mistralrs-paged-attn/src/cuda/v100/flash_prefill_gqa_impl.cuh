// GQA-pipelined SM70 prefill for the I8G64 paged KV layout (D=256, causal).
// v1 kernel: BLOCK_M=64 / BLOCK_N=64 / 512 threads, register-lookahead K/V staging (SM70 has no cp.async),
// full 64-key P tile (one softmax barrier per key tile), f32 accumulators, explicit causal tile skipping.
// Self-contained apart from cuda_fp16/cuda_runtime/mma and int8_kv.cuh; host emulation builds define MISTRALRS_GQA_HOST_EMUL.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include "int8_kv.cuh"

namespace mistralrs_v100 {
namespace MISTRALRS_GQA_NS {

using namespace nvcuda::wmma;

constexpr int HEAD_DIM = 256;
constexpr int BLOCK_M = 64;
constexpr int BLOCK_N = 64;
constexpr int WARPS = 16;
constexpr int THREADS = WARPS * 32;
constexpr int THREADS_PER_ROW = THREADS / BLOCK_M;
constexpr int PER_UINT4 = 8;
constexpr int VECS_PER_ROW = HEAD_DIM / PER_UINT4;
constexpr int VECS_PER_TILE = BLOCK_N * VECS_PER_ROW;
constexpr int VECS_PER_THREAD = VECS_PER_TILE / THREADS;
// Q/K/B tile stride padding is a compile-time knob so the wavefront cost of `load_matrix_sync` can be
// measured for several layouts with one source (S3a experiment). 0/8/16 all keep 16-byte vectors.
#ifndef GQA_KV_PAD
#define GQA_KV_PAD 8
#endif
constexpr int KV_PAD = GQA_KV_PAD;
constexpr int Q_STRIDE = HEAD_DIM + KV_PAD;
constexpr int KV_STRIDE = HEAD_DIM + KV_PAD;
constexpr int S_STRIDE = BLOCK_N + 8;
constexpr int P_STRIDE = BLOCK_N + 8;
constexpr int VEC_STRIDE = Q_STRIDE / PER_UINT4;
constexpr int PAGE_SHIFT = 5;
constexpr int PAGE_MASK = 31;
constexpr int NEG_INF_BITS = 0xff800000u;
constexpr float NEG_INF = -1e30f;
constexpr int CARVEOUT_PERCENT = 100;
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;
constexpr int M_TILES = BLOCK_M / WMMA_M;
constexpr int N_TILES = BLOCK_N / WMMA_N;
constexpr int GQA_V1_VERSION = 1;
#ifndef MISTRALRS_GQA_HOST_EMUL
constexpr uint32_t HALF_BIAS_BYTES = 0x64646464u;
constexpr uint32_t HALF1152_PAIR = 0x64806480u;
constexpr uint32_t BYTE_SIGN_BITS = 0x80808080u;
constexpr uint32_t HALF_MAGNITUDE_MASK = 0x7fffu;
constexpr uint32_t UNCLAMPED_SCALE_MAX = 0x5fffu;
#endif

static_assert(BLOCK_N % WMMA_K == 0, "P covers whole 16-key PV steps");
static_assert(THREADS_PER_ROW * BLOCK_M == THREADS, "every thread owns one softmax row slot");
static_assert(VECS_PER_TILE == THREADS * VECS_PER_THREAD, "K/V staging divides evenly");
static_assert(Q_STRIDE % PER_UINT4 == 0 && KV_STRIDE % PER_UINT4 == 0,
              "16-byte vector strides");
static_assert(mistralrs_int8_kv::HEAD_DIM == HEAD_DIM, "int8 cache head dim");
static_assert(mistralrs_int8_kv::BLOCK_SIZE == 32, "int8 cache page size");
static_assert(mistralrs_int8_kv::ROW_BYTES % alignof(uint2) == 0, "aligned 8-byte K/V rows");
static_assert(mistralrs_int8_kv::GROUP_SIZE % PER_UINT4 == 0, "one scale per 8-value vector");

struct SmemLayout {
  union {
    struct {
      alignas(16) __half q[BLOCK_M * Q_STRIDE];
      union {
        alignas(16) __half k[BLOCK_N * KV_STRIDE];
        alignas(16) __half v[BLOCK_N * KV_STRIDE];
      } reuse_kv;
      alignas(16) float s[BLOCK_M * S_STRIDE];
      alignas(16) __half p[BLOCK_M * P_STRIDE];
    } loop;
    // The f32 epilogue tile only exists after the last PV step, so it aliases the loop buffers.
    alignas(32) float o[BLOCK_M * (HEAD_DIM + 8)];
  } scratch;
  alignas(16) float row_max[BLOCK_M];
  alignas(16) float row_sum[BLOCK_M];
  alignas(16) float row_scale[BLOCK_M];
};

constexpr size_t TOTAL_SMEM = ((sizeof(SmemLayout) + 127) & ~size_t(127));
constexpr size_t MAX_SMEM_PER_BLOCK = 98304;
static_assert(TOTAL_SMEM <= MAX_SMEM_PER_BLOCK, "shared memory exceeds the Volta per-block limit");
static_assert(offsetof(SmemLayout, scratch.o) % 32 == 0, "wmma accumulator storage needs 256-bit alignment");

__device__ __forceinline__ uint4 zero_vec() { return make_uint4(0u, 0u, 0u, 0u); }

__device__ __forceinline__ uint32_t dequant_pair(uint32_t packed, float scale) {
  const int first = static_cast<int>(static_cast<int8_t>(packed));
  const int second = static_cast<int>(static_cast<int8_t>(packed >> 8));
  const __half lo = __float2half_rn(fminf(mistralrs_int8_kv::F16_MAX,
      fmaxf(-mistralrs_int8_kv::F16_MAX, static_cast<float>(first) * scale)));
  const __half hi = __float2half_rn(fminf(mistralrs_int8_kv::F16_MAX,
      fmaxf(-mistralrs_int8_kv::F16_MAX, static_cast<float>(second) * scale)));
  return static_cast<uint32_t>(__half_as_ushort(lo)) |
         (static_cast<uint32_t>(__half_as_ushort(hi)) << 16);
}

#ifndef MISTRALRS_GQA_HOST_EMUL
__device__ __forceinline__ uint32_t dequant_pair_fast(uint32_t packed, uint32_t scale) {
  uint32_t biased, integer, product;
  const uint32_t unsigned_codes = packed ^ BYTE_SIGN_BITS;
  asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(biased) : "r"(unsigned_codes), "r"(HALF_BIAS_BYTES));
  asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(integer) : "r"(biased), "r"(HALF1152_PAIR));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(product) : "r"(integer), "r"(scale));
  return product;
}
#endif

#ifdef MISTRALRS_GQA_F16_STAGE
constexpr uint16_t STAGED_UNIT_SCALE_BITS = 0x3c00u;

__device__ __forceinline__ uint4 dequant8(uint4 payload, __half) { return payload; }

__device__ __forceinline__ uint4 fetch8(
    const uint8_t *cache, const int *table_seq, int token, int heads, int head, int vec) {
  const int page = __ldg(&table_seq[token >> PAGE_SHIFT]);
  const int64_t row = (static_cast<int64_t>(page) * heads + head) * mistralrs_int8_kv::BLOCK_SIZE +
                      (token & PAGE_MASK);
  return __ldg(reinterpret_cast<const uint4 *>(reinterpret_cast<const __half *>(cache) + row * HEAD_DIM) + vec);
}

__device__ __forceinline__ __half fetch_scale(
    const uint8_t *, const int *, int, int, int, int) {
  return __ushort_as_half(STAGED_UNIT_SCALE_BITS);
}

__device__ __forceinline__ uint4 fetch8_page(
    const uint8_t *cache, int page, int slot, int heads, int head, int vec) {
  const int64_t row = (static_cast<int64_t>(page) * heads + head) * mistralrs_int8_kv::BLOCK_SIZE + slot;
  return __ldg(reinterpret_cast<const uint4 *>(reinterpret_cast<const __half *>(cache) + row * HEAD_DIM) + vec);
}

__device__ __forceinline__ __half fetch_scale_page(
    const uint8_t *, int, int, int, int, int) {
  return __ushort_as_half(STAGED_UNIT_SCALE_BITS);
}
#else
__device__ __forceinline__ uint4 dequant8(uint2 payload, __half scale) {
#ifndef MISTRALRS_GQA_HOST_EMUL
  const uint32_t scale_bits = __half_as_ushort(scale);
  // 128 * 511.75 = 65504, including the int8 minimum -128.
  if ((scale_bits & HALF_MAGNITUDE_MASK) <= UNCLAMPED_SCALE_MAX) {
    const uint32_t pair = scale_bits | (scale_bits << 16);
    return make_uint4(dequant_pair_fast(payload.x, pair), dequant_pair_fast(payload.x >> 16, pair),
                      dequant_pair_fast(payload.y, pair), dequant_pair_fast(payload.y >> 16, pair));
  }
#endif
  const float s = __half2float(scale);
  return make_uint4(dequant_pair(payload.x, s), dequant_pair(payload.x >> 16, s),
                    dequant_pair(payload.y, s), dequant_pair(payload.y >> 16, s));
}

// One packed 8-value K/V vector of token `row` (page-table lookup included).
__device__ __forceinline__ uint2 fetch8(const uint8_t *cache, const int *table_seq,
                                        int token, int num_kv_heads, int kv_head_id,
                                        int vec) {
  const int page = __ldg(&table_seq[token >> PAGE_SHIFT]);
  const uint8_t *packed = mistralrs_int8_kv::row(
      cache, page, kv_head_id, token & PAGE_MASK, num_kv_heads);
  return __ldg(reinterpret_cast<const uint2 *>(packed + vec * PER_UINT4));
}

__device__ __forceinline__ __half fetch_scale(const uint8_t *cache, const int *table_seq,
                                              int token, int num_kv_heads, int kv_head_id,
                                              int vec) {
  const int page = __ldg(&table_seq[token >> PAGE_SHIFT]);
  const uint8_t *packed = mistralrs_int8_kv::row(
      cache, page, kv_head_id, token & PAGE_MASK, num_kv_heads);
  return __ldg(reinterpret_cast<const __half *>(packed + mistralrs_int8_kv::SCALE_OFFSET) +
               vec / (mistralrs_int8_kv::GROUP_SIZE / PER_UINT4));
}

// One packed 8-value K/V vector from an already-resolved page, so a whole tile costs two page-table
// loads instead of one per vector per thread.
__device__ __forceinline__ uint2 fetch8_page(const uint8_t *cache, int page, int slot,
                                             int num_kv_heads, int kv_head_id, int vec) {
  const uint8_t *packed = mistralrs_int8_kv::row(cache, page, kv_head_id, slot, num_kv_heads);
  return __ldg(reinterpret_cast<const uint2 *>(packed + vec * PER_UINT4));
}

__device__ __forceinline__ __half fetch_scale_page(const uint8_t *cache, int page, int slot,
                                                   int num_kv_heads, int kv_head_id, int vec) {
  const uint8_t *packed = mistralrs_int8_kv::row(cache, page, kv_head_id, slot, num_kv_heads);
  return __ldg(reinterpret_cast<const __half *>(packed + mistralrs_int8_kv::SCALE_OFFSET) +
               vec / (mistralrs_int8_kv::GROUP_SIZE / PER_UINT4));
}
#endif

__device__ __forceinline__ void clear_smem(char *smem_raw) {
#ifdef MISTRALRS_GQA_HOST_EMUL
  for (size_t i = threadIdx.x; i < TOTAL_SMEM; i += THREADS) smem_raw[i] = 0;
#else
  constexpr int N_U4 = TOTAL_SMEM / 16;
  const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  for (int i = threadIdx.x; i < N_U4; i += THREADS) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" ::"r"(address + (i << 4)),
                 "r"(0)
                 : "memory");
  }
#endif
  __syncthreads();
}

// Padded query rows return the first cached value, matching the M32/M64 readers exactly.
__device__ __forceinline__ void write_padding(const uint8_t *value_cache, __half *out,
                                              const int *table_seq, int kv_head_id,
                                              int first_row, int rows, int64_t v_block_stride,
                                              int64_t v_head_stride) {
  const int page = __ldg(table_seq);
  const uint8_t *packed = value_cache + static_cast<int64_t>(page) * v_block_stride +
                          static_cast<int64_t>(kv_head_id) * v_head_stride;
  for (int i = threadIdx.x; i < rows * HEAD_DIM; i += THREADS) {
    out[static_cast<int64_t>(first_row) * HEAD_DIM + i] =
#ifdef MISTRALRS_GQA_F16_STAGE
        reinterpret_cast<const __half *>(packed)[i % HEAD_DIM];
#else
        mistralrs_int8_kv::load(packed, i % HEAD_DIM);
#endif
  }
}

// Row of an acc fragment element within its 16x16 tile, Volta layout (also used by the mask below).
__device__ __forceinline__ int acc_row_base(int lane) {
  return (lane & 0b1) + ((lane >> 2) & 0b1) * 8 + ((lane >> 4) & 0b1) * 4;
}

__device__ __forceinline__ int acc_col_base(int lane) {
  return ((lane >> 1) & 0b1) * 2 + ((lane >> 3) & 0b1) * 8;
}

__global__ void __launch_bounds__(THREADS, 1)
    flash_prefill_gqa_int8_kernel(const __half *__restrict__ Q, const uint8_t *__restrict__ K_cache,
                                  const uint8_t *__restrict__ V_cache, __half *__restrict__ Out,
                                  const int *__restrict__ block_table,
                                  const int *__restrict__ seqused_k,
                                  const int *__restrict__ seqused_q, const int batch,
                                  const int heads, const int q_max, const int kv_capacity,
                                  const int num_kv_heads, const int block_table_stride,
                                  const float softmax_scale, const int64_t v_block_stride,
                                  const int64_t v_head_stride) {
  const int batch_id = blockIdx.y / heads;
  const int q_head_id = blockIdx.y % heads;
  if (batch_id >= batch) return;
  const int kv_group_size = heads / num_kv_heads;
  const int kv_head_id = q_head_id / kv_group_size;
  const int start_row = blockIdx.x * BLOCK_M;
  const int actual_m = seqused_q[batch_id];
  if (start_row >= actual_m) {
    // Wholly padded query rows still owe the consumer the first cached value, like the M32/M64 readers.
    if (start_row < q_max) {
      const int rows = min(BLOCK_M, q_max - start_row);
      const int64_t q_head_linear = static_cast<int64_t>(batch_id) * heads + q_head_id;
      __half *out_ptr = Out + q_head_linear * q_max * HEAD_DIM +
                        static_cast<int64_t>(start_row) * HEAD_DIM;
      write_padding(V_cache, out_ptr,
                    block_table + static_cast<int64_t>(batch_id) * block_table_stride, kv_head_id,
                    0, rows, v_block_stride, v_head_stride);
    }
    return;
  }
  const int actual_n = seqused_k[batch_id];
  const int valid_q_rows = min(BLOCK_M, actual_m - start_row);
  const int causal_q_offset = max(actual_n - actual_m, 0);

  const int64_t q_head_linear = static_cast<int64_t>(batch_id) * heads + q_head_id;
  const int64_t dense_base = q_head_linear * q_max * HEAD_DIM +
                             static_cast<int64_t>(start_row) * HEAD_DIM;
  const __half *q_ptr = Q + dense_base;
  __half *out_ptr = Out + dense_base;
  const int *table_seq = block_table + static_cast<int64_t>(batch_id) * block_table_stride;

  int max_key_pos = min(actual_n - 1, start_row + valid_q_rows - 1 + causal_q_offset);
  const int num_n_tiles =
      max_key_pos < 0 ? 0 : min((actual_n + BLOCK_N - 1) / BLOCK_N, (max_key_pos + BLOCK_N) / BLOCK_N);

  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int lane_id = tid % 32;

#ifdef MISTRALRS_GQA_HOST_EMUL
  static char smem_raw[TOTAL_SMEM];
#else
  extern __shared__ __align__(128) char smem_raw[];
#endif
  clear_smem(smem_raw);
  auto &smem = *reinterpret_cast<SmemLayout *>(smem_raw);
  __half *sQ = smem.scratch.loop.q;
  __half *sK = smem.scratch.loop.reuse_kv.k;
  __half *sV = smem.scratch.loop.reuse_kv.v;
  float *sS = smem.scratch.loop.s;
  __half *sP = smem.scratch.loop.p;
  float *sO = smem.scratch.o;
  float *sRowMax = smem.row_max;
  float *sRowSum = smem.row_sum;
  float *sRowScale = smem.row_scale;

  if (tid < BLOCK_M) {
    sRowMax[tid] = NEG_INF;
    sRowSum[tid] = 0.0f;
  }
  __syncthreads();

  const uint4 *q_vec = reinterpret_cast<const uint4 *>(q_ptr);
  uint4 *sQ_vec = reinterpret_cast<uint4 *>(sQ);
  for (int idx = tid; idx < valid_q_rows * VECS_PER_ROW; idx += THREADS) {
    const int row = idx / VECS_PER_ROW;
    const int vec = idx % VECS_PER_ROW;
    sQ_vec[row * VEC_STRIDE + vec] = __ldg(&q_vec[row * VECS_PER_ROW + vec]);
  }

  // Prologue: tile 0 of K goes straight to shared memory; the loop pipelines the rest.
  const int prologue_rows = min(BLOCK_N, actual_n);
  const int prologue_page0 = __ldg(&table_seq[0]);
  const int prologue_page1 = prologue_rows > 32 ? __ldg(&table_seq[1]) : prologue_page0;
  for (int e = 0; e < VECS_PER_THREAD; ++e) {
    const int idx = tid + e * THREADS;
    const int row = idx / VECS_PER_ROW;
    const int vec = idx % VECS_PER_ROW;
    uint4 *sK_vec = reinterpret_cast<uint4 *>(sK);
    if (row < prologue_rows) {
      const int page = row < 32 ? prologue_page0 : prologue_page1;
#ifdef MISTRALRS_GQA_F16_STAGE
      const uint4 payload = fetch8_page(K_cache, page, row & PAGE_MASK, num_kv_heads,
#else
      const uint2 payload = fetch8_page(K_cache, page, row & PAGE_MASK, num_kv_heads,
#endif
                                        kv_head_id, vec);
      const __half scale = fetch_scale_page(K_cache, page, row & PAGE_MASK, num_kv_heads,
                                            kv_head_id, vec);
      sK_vec[row * VEC_STRIDE + vec] = dequant8(payload, scale);
    } else {
      sK_vec[row * VEC_STRIDE + vec] = zero_vec();
    }
  }
  __syncthreads();

  const int o_tiles_per_warp = (M_TILES * (HEAD_DIM / WMMA_N)) / WARPS;
  const int o_tiles_n = HEAD_DIM / WMMA_N;
  const int tile_m_base = acc_row_base(lane_id);
  const int tile_col_base = acc_col_base(lane_id);
  fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> o_acc[o_tiles_per_warp];
#pragma unroll
  for (int t = 0; t < o_tiles_per_warp; ++t) fill_fragment(o_acc[t], 0.0f);

  for (int n_tile = 0; n_tile < num_n_tiles; ++n_tile) {
    const int start_col = n_tile * BLOCK_N;
    const int valid_k_rows = min(BLOCK_N, actual_n - start_col);
    const int tile_page0 = __ldg(&table_seq[start_col >> PAGE_SHIFT]);
    const int tile_page1 = valid_k_rows > 32 ? __ldg(&table_seq[(start_col >> PAGE_SHIFT) + 1])
                                             : tile_page0;

    // QK: one 16x16 output tile per warp, 16 k steps over the head dim.
    const int qk_m = (warp_id / N_TILES) * WMMA_M;
    const int qk_n = (warp_id % N_TILES) * WMMA_N;
    fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, half, row_major> q_frag;
    fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, half, col_major> k_frag;
    fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> qk_acc;
    fill_fragment(qk_acc, 0.0f);

    // Issue the V tile loads before the QK mma so their latency hides behind it.
#ifdef MISTRALRS_GQA_F16_STAGE
    uint4 v_payload[VECS_PER_THREAD];
#else
    uint2 v_payload[VECS_PER_THREAD];
#endif
    __half v_scale[VECS_PER_THREAD];
    bool v_valid[VECS_PER_THREAD];
#pragma unroll
    for (int e = 0; e < VECS_PER_THREAD; ++e) {
      const int row = (tid + e * THREADS) / VECS_PER_ROW;
      v_valid[e] = row < valid_k_rows;
    }
#pragma unroll
    for (int e = 0; e < VECS_PER_THREAD; ++e) {
      const int idx = tid + e * THREADS;
      const int row = idx / VECS_PER_ROW;
      const int vec = idx % VECS_PER_ROW;
      if (v_valid[e]) {
        const int page = row < 32 ? tile_page0 : tile_page1;
        v_payload[e] = fetch8_page(V_cache, page, row & PAGE_MASK, num_kv_heads, kv_head_id, vec);
        v_scale[e] =
            fetch_scale_page(V_cache, page, row & PAGE_MASK, num_kv_heads, kv_head_id, vec);
      }
    }

#pragma unroll
    for (int k_step = 0; k_step < HEAD_DIM / WMMA_K; ++k_step) {
      load_matrix_sync(q_frag, sQ + qk_m * Q_STRIDE + k_step * WMMA_K, Q_STRIDE);
      load_matrix_sync(k_frag, sK + qk_n * KV_STRIDE + k_step * WMMA_K, KV_STRIDE);
      mma_sync(qk_acc, q_frag, k_frag, qk_acc);
    }

#pragma unroll
    for (int i = 0; i < qk_acc.num_elements; ++i) {
      const int row = tile_m_base + ((i >> 1) & 0b1) * 2;
      const int col = tile_col_base + (i & 0b1) + ((i >> 2) & 0b1) * 4;
      const int global_m = start_row + qk_m + row;
      const int global_n = start_col + qk_n + col;
      const bool valid = global_m < start_row + valid_q_rows &&
                         global_n < start_col + valid_k_rows;
      const bool causal = global_n <= global_m + causal_q_offset;
      qk_acc.x[i] = valid && causal ? qk_acc.x[i] * softmax_scale : NEG_INF;
    }
    store_matrix_sync(sS + qk_m * S_STRIDE + qk_n, qk_acc, S_STRIDE, mem_row_major);
    __syncthreads();

    // V staging overwrites the K buffer, then the whole 64-key softmax runs into sP.
    {
      uint4 *sV_vec = reinterpret_cast<uint4 *>(sV);
#pragma unroll
      for (int e = 0; e < VECS_PER_THREAD; ++e) {
        const int idx = tid + e * THREADS;
        const int row = idx / VECS_PER_ROW;
        const int vec = idx % VECS_PER_ROW;
        sV_vec[row * VEC_STRIDE + vec] =
            v_valid[e] ? dequant8(v_payload[e], v_scale[e]) : zero_vec();
      }
    }
    {
      const int row = tid / THREADS_PER_ROW;
      const int lane_in_row = tid % THREADS_PER_ROW;
      const unsigned mask = 0xffffffffu;
      const float4 *sS_vec4 = reinterpret_cast<const float4 *>(sS + row * S_STRIDE);
      constexpr int VEC_COLS = BLOCK_N / 4;
      constexpr int VECS_PER_THREAD_SOFTMAX = VEC_COLS / THREADS_PER_ROW;
      static_assert(VECS_PER_THREAD_SOFTMAX * THREADS_PER_ROW == VEC_COLS,
                    "softmax vec4 columns divide evenly over the row threads");
      float thread_max = NEG_INF;
#pragma unroll
      for (int j = 0; j < VECS_PER_THREAD_SOFTMAX; ++j) {
        const float4 value = sS_vec4[lane_in_row + j * THREADS_PER_ROW];
        thread_max = fmaxf(thread_max, fmaxf(fmaxf(value.x, value.y), fmaxf(value.z, value.w)));
      }
#pragma unroll
      for (int offset = THREADS_PER_ROW / 2; offset > 0; offset >>= 1) {
        thread_max = fmaxf(thread_max,
                           __shfl_down_sync(mask, thread_max, offset, THREADS_PER_ROW));
      }
      const float row_max = __shfl_sync(mask, thread_max, 0, THREADS_PER_ROW);
      const float old_max = sRowMax[row];
      const float new_max = fmaxf(old_max, row_max);
      const float exp_diff = __expf(old_max - new_max);
      float thread_sum = 0.0f;
      __half2 *sP_half2 = reinterpret_cast<__half2 *>(sP + row * P_STRIDE);
#pragma unroll
      for (int j = 0; j < VECS_PER_THREAD_SOFTMAX; ++j) {
        const int vc = lane_in_row + j * THREADS_PER_ROW;
        const float4 value = sS_vec4[vc];
        const float e0 = __expf(fmaxf(value.x - new_max, -80.0f));
        const float e1 = __expf(fmaxf(value.y - new_max, -80.0f));
        const float e2 = __expf(fmaxf(value.z - new_max, -80.0f));
        const float e3 = __expf(fmaxf(value.w - new_max, -80.0f));
        thread_sum += (e0 + e1) + (e2 + e3);
        sP_half2[vc * 2] = __float22half2_rn(make_float2(e0, e1));
        sP_half2[vc * 2 + 1] = __float22half2_rn(make_float2(e2, e3));
      }
#pragma unroll
      for (int offset = THREADS_PER_ROW / 2; offset > 0; offset >>= 1) {
        thread_sum += __shfl_down_sync(mask, thread_sum, offset, THREADS_PER_ROW);
      }
      const float row_sum = __shfl_sync(mask, thread_sum, 0, THREADS_PER_ROW);
      __syncwarp();
      if (lane_in_row == 0) {
        sRowSum[row] = exp_diff * sRowSum[row] + row_sum;
        sRowMax[row] = new_max;
        sRowScale[row] = exp_diff;
      }
    }
    __syncthreads();

    // PV over the full 64-key P tile while the next K tile loads into registers.
#ifdef MISTRALRS_GQA_F16_STAGE
    uint4 k_next_payload[VECS_PER_THREAD];
#else
    uint2 k_next_payload[VECS_PER_THREAD];
#endif
    __half k_next_scale[VECS_PER_THREAD];
    const bool has_next = n_tile + 1 < num_n_tiles;
    const int next_col = start_col + BLOCK_N;
    const int next_rows = has_next ? min(BLOCK_N, actual_n - next_col) : 0;
    if (has_next) {
#pragma unroll
      for (int e = 0; e < VECS_PER_THREAD; ++e) {
        const int idx = tid + e * THREADS;
        const int row = idx / VECS_PER_ROW;
        const int vec = idx % VECS_PER_ROW;
        if (row < next_rows) {
          const int page = row < 32 ? __ldg(&table_seq[next_col >> PAGE_SHIFT])
                                    : __ldg(&table_seq[(next_col >> PAGE_SHIFT) + 1]);
          k_next_payload[e] =
              fetch8_page(K_cache, page, row & PAGE_MASK, num_kv_heads, kv_head_id, vec);
          k_next_scale[e] =
              fetch_scale_page(K_cache, page, row & PAGE_MASK, num_kv_heads, kv_head_id, vec);
        }
      }
    }
    // Every o tile of a warp sits in the same 16-row block, so P is loaded once per k step and
    // reused by the four D tiles instead of being reloaded four times.
    const int warp_tile_m = ((warp_id * o_tiles_per_warp) / o_tiles_n) * WMMA_M;
#pragma unroll
    for (int t = 0; t < o_tiles_per_warp; ++t) {
#pragma unroll
      for (int i = 0; i < o_acc[t].num_elements; ++i) {
        o_acc[t].x[i] *= sRowScale[warp_tile_m + tile_m_base + ((i >> 1) & 0b1) * 2];
      }
    }
#pragma unroll
    for (int k_step = 0; k_step < BLOCK_N / WMMA_K; ++k_step) {
      fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, half, row_major> p_frag;
      load_matrix_sync(p_frag, sP + warp_tile_m * P_STRIDE + k_step * WMMA_K, P_STRIDE);
#pragma unroll
      for (int t = 0; t < o_tiles_per_warp; ++t) {
        const int tile_d = ((warp_id * o_tiles_per_warp + t) % o_tiles_n) * WMMA_N;
        fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, half, row_major> v_frag;
        load_matrix_sync(v_frag, sV + k_step * WMMA_K * KV_STRIDE + tile_d, KV_STRIDE);
        mma_sync(o_acc[t], p_frag, v_frag, o_acc[t]);
      }
    }
    __syncthreads();

    if (has_next) {
      uint4 *sK_vec = reinterpret_cast<uint4 *>(sK);
#pragma unroll
      for (int e = 0; e < VECS_PER_THREAD; ++e) {
        const int idx = tid + e * THREADS;
        const int row = idx / VECS_PER_ROW;
        const int vec = idx % VECS_PER_ROW;
        sK_vec[row * VEC_STRIDE + vec] =
            row < next_rows ? dequant8(k_next_payload[e], k_next_scale[e]) : zero_vec();
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int t = 0; t < o_tiles_per_warp; ++t) {
    const int tile_m = ((warp_id * o_tiles_per_warp + t) / o_tiles_n) * WMMA_M;
    const int tile_d = ((warp_id * o_tiles_per_warp + t) % o_tiles_n) * WMMA_N;
    store_matrix_sync(sO + tile_m * (HEAD_DIM + 8) + tile_d, o_acc[t], HEAD_DIM + 8,
                      mem_row_major);
  }
  __syncthreads();

  const int total_vec4 = valid_q_rows * (HEAD_DIM / 4);
  for (int i = tid; i < total_vec4; i += THREADS) {
    const int row = i / (HEAD_DIM / 4);
    const int col = (i % (HEAD_DIM / 4)) * 4;
    const float inv_sum = 1.0f / fmaxf(sRowSum[row], 1e-24f);
    const float *sO_row = sO + row * (HEAD_DIM + 8);
    const __half2 low = __float22half2_rn(make_float2(sO_row[col] * inv_sum,
                                                     sO_row[col + 1] * inv_sum));
    const __half2 high = __float22half2_rn(make_float2(sO_row[col + 2] * inv_sum,
                                                      sO_row[col + 3] * inv_sum));
    __half2 *dst = reinterpret_cast<__half2 *>(out_ptr + row * HEAD_DIM + col);
    dst[0] = low;
    dst[1] = high;
  }
  const int padding_rows = BLOCK_M - valid_q_rows;
  if (start_row + valid_q_rows < q_max) {
    write_padding(V_cache, out_ptr, table_seq, kv_head_id, valid_q_rows,
                  min(padding_rows, q_max - (start_row + valid_q_rows)), v_block_stride,
                  v_head_stride);
  }
}

#if !defined(MISTRALRS_GQA_HOST_EMUL) && !defined(MISTRALRS_GQA_PROBE)
inline cudaError_t launch_flash_prefill_gqa_int8(
    const struct MistralrsV100FlashPrefillParams &p, cudaStream_t stream) {
  auto kernel = flash_prefill_gqa_int8_kernel;
  cudaError_t error = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(TOTAL_SMEM));
  if (error != cudaSuccess) return error;
  error = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                               CARVEOUT_PERCENT);
  if (error != cudaSuccess) return error;
  const int kv_len = p.block_table_stride * p.page_block_size;
  const int block_m_count = (p.seq_len_q + BLOCK_M - 1) / BLOCK_M;
  const dim3 grid(block_m_count, p.batch * p.num_heads, 1);
  const dim3 block(THREADS);
  kernel<<<grid, block, TOTAL_SMEM, stream>>>(
      static_cast<const __half *>(p.q), static_cast<const uint8_t *>(p.k),
      static_cast<const uint8_t *>(p.v), static_cast<__half *>(p.out), p.block_table,
      p.seq_lens_k, p.seq_lens_q, p.batch, p.num_heads, p.seq_len_q, kv_len, p.num_kv_heads,
      p.block_table_stride, p.softmax_scale, p.v_block_stride, p.v_head_stride);
  return cudaGetLastError();
}

// Occupancy probe for the standalone microbenchmark; the shared-memory attribute has to be set
// before the API accounts for dynamic shared memory, otherwise it reports 0 resident blocks.
inline cudaError_t probe_flash_prefill_gqa_int8(int32_t *out) {
  auto kernel = flash_prefill_gqa_int8_kernel;
  cudaError_t error = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(TOTAL_SMEM));
  if (error != cudaSuccess) return error;
  cudaFuncAttributes attributes{};
  error = cudaFuncGetAttributes(&attributes, kernel);
  if (error != cudaSuccess) return error;
  int blocks_per_sm = 0;
  error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, THREADS,
                                                       TOTAL_SMEM);
  if (error != cudaSuccess) return error;
  out[0] = static_cast<int32_t>(TOTAL_SMEM);
  out[1] = THREADS;
  out[2] = attributes.numRegs;
  out[3] = blocks_per_sm;
  out[4] = static_cast<int32_t>(attributes.localSizeBytes);
  out[5] = GQA_V1_VERSION;
  return cudaSuccess;
}
#endif

}  // namespace MISTRALRS_GQA_NS
}  // namespace mistralrs_v100
