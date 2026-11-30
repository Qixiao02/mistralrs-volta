// Portions adapted from flash-attention-v100 in 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM),
// BSD 3-Clause License, Copyright (c) 2025, D.Skryabin; modified. See THIRD_PARTY_NOTICES.md.
// SM70 flash prefill: the generic fp16 path of 1Cat-vLLM flash-attention-v100
// kernel/fused_mha_forward_paged.cu @ 615710a, minus torch, fp8, low-smem, split-kv and pipeline variants.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include "int8_kv.cuh"

namespace mistralrs_v100 {

using namespace nvcuda::wmma;

constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;
constexpr int THREADS_PER_WARP = 32;
constexpr int WARPS_PER_BLOCK = 16;
constexpr int P_SUB_TILE = 32;
constexpr int PER_UINT4 = 8;
constexpr int STANDARD_PAGE_SIZE = 32;
constexpr int STANDARD_PAGE_SHIFT = 5;
constexpr int STANDARD_PAGE_MASK = STANDARD_PAGE_SIZE - 1;
constexpr int INT8_VECTOR_ELEMS = PER_UINT4;
constexpr int INT8_PAIR_ELEMS = 2;
constexpr int INT8_BYTE_BITS = 8;
constexpr int INT8_HALF_BITS = 16;
static_assert(sizeof(uint2) == INT8_VECTOR_ELEMS);
static_assert(sizeof(uint4) == INT8_VECTOR_ELEMS * sizeof(__half));
static_assert(mistralrs_int8_kv::ROW_BYTES % alignof(uint2) == 0);
static_assert(mistralrs_int8_kv::GROUP_SIZE % INT8_VECTOR_ELEMS == 0);
static_assert(mistralrs_int8_kv::HEAD_DIM % INT8_VECTOR_ELEMS == 0);
constexpr int V_LOAD_ROWS = 8;
constexpr int WINDOW_DISABLED = -1;
// Volta's opt-in dynamic shared memory ceiling per block.
constexpr size_t MAX_SMEM_PER_BLOCK = 98304;
// Every head dim's layout needs over half of the SM's shared memory, so a second resident block never fits.
constexpr int MIN_BLOCKS_PER_SM = 1;
constexpr int M64_HEAD_DIM = 256;
constexpr int M64_CARVEOUT = 100;
constexpr size_t M64_VECTOR_BYTES = sizeof(uint4);
constexpr int PERSISTENT_CTA_MAX_BLOCKS = 80;

template <int D>
struct KernelConfig {
  static_assert(D == 64 || D == 128 || D == 256, "unsupported head dim");

  static constexpr int BLOCK_M = (D == 64) ? 64 : 32;
  static constexpr int BLOCK_N = (D == 64) ? 128 : (D == 128) ? 176 : 64;
  static constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * THREADS_PER_WARP;
  static constexpr int THREADS_PER_ROW = THREADS_PER_BLOCK / BLOCK_M;
  static constexpr int PAD = (8 - (D % 32) + 32) % 32;
  static constexpr int Q_STRIDE = D + PAD;
  static constexpr int KV_STRIDE = D + PAD;
  static constexpr bool V_COLUMN_MAJOR = false;
  static constexpr int V_STRIDE = BLOCK_N + PAD;
  static constexpr int S_STRIDE = BLOCK_N + PAD;
  static constexpr int P_STRIDE = P_SUB_TILE + PAD;
  static constexpr int P_STRICT_ELEMENTS = (D == 256) ? BLOCK_M * P_STRIDE : 1;
  static constexpr int O_STRIDE = D + PAD;

  struct alignas(128) SmemLayout {
    alignas(16) __half q[BLOCK_M * Q_STRIDE];
    union {
      alignas(16) __half k[BLOCK_N * KV_STRIDE];
      alignas(16) __half v[BLOCK_N * KV_STRIDE];
    } reuse_kv;
    union {
      alignas(16) float s[BLOCK_M * S_STRIDE];
      alignas(16) __half p[BLOCK_M * S_STRIDE];
    } reuse_sp;
    alignas(16) __half p_strict[P_STRICT_ELEMENTS];
    // WMMA accumulator loads and stores require 256-bit alignment.
    alignas(32) float o[BLOCK_M * O_STRIDE];
    alignas(16) float row_max[BLOCK_M];
    alignas(16) float row_sum[BLOCK_M];
    // Each row's exp(old max - new max) for the output accumulators held in registers.
    alignas(16) float row_scale[BLOCK_M];
  };
  // Output tiles each warp keeps in registers across the key tiles.
  static constexpr int O_TILES_PER_WARP =
      (BLOCK_M / WMMA_M) * (D / WMMA_N) / WARPS_PER_BLOCK;
  static_assert(O_TILES_PER_WARP * WARPS_PER_BLOCK == (BLOCK_M / WMMA_M) * (D / WMMA_N),
                "output tiles split evenly over the warps");

  static constexpr size_t TOTAL_SMEM =
      ((sizeof(SmemLayout) + 127) & ~size_t(127));
  static_assert(offsetof(SmemLayout, o) % 32 == 0,
                "WMMA accumulator storage must be 256-bit aligned");
  static_assert(TOTAL_SMEM <= MAX_SMEM_PER_BLOCK,
                "shared memory exceeds the Volta per-block limit");
  static_assert(TOTAL_SMEM * (MIN_BLOCKS_PER_SM + 1) > MAX_SMEM_PER_BLOCK,
                "another block would fit per SM; revisit MIN_BLOCKS_PER_SM");
};

template <bool STANDARD_PAGED>
struct M64KernelConfig {
  static constexpr int D = M64_HEAD_DIM;

  static constexpr int BLOCK_M = 64;
  static constexpr int BLOCK_N = 64;
  static constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * THREADS_PER_WARP;
  static constexpr int THREADS_PER_ROW = THREADS_PER_BLOCK / BLOCK_M;
  static constexpr int PAD = (8 - (D % 32) + 32) % 32;
  static constexpr int Q_STRIDE = D + PAD;
  static constexpr int KV_STRIDE = D + PAD;
  static constexpr bool V_COLUMN_MAJOR = STANDARD_PAGED;
  static constexpr int V_STRIDE = BLOCK_N + PAD;
  static constexpr int V_ELEMENTS =
      V_COLUMN_MAJOR ? D * V_STRIDE : BLOCK_N * KV_STRIDE;
  static constexpr int S_STRIDE = BLOCK_N + PAD;
  static constexpr int P_STRIDE = P_SUB_TILE + PAD;
  static constexpr int P_STRICT_ELEMENTS = BLOCK_M * P_STRIDE;
  static constexpr int O_STRIDE = D + PAD;

  struct alignas(128) SmemLayout {
    union {
      struct {
        alignas(16) __half q[BLOCK_M * Q_STRIDE];
        union {
          alignas(16) __half k[BLOCK_N * KV_STRIDE];
          alignas(16) __half v[V_ELEMENTS];
        } reuse_kv;
        union {
          alignas(16) float s[BLOCK_M * S_STRIDE];
          alignas(16) __half p[BLOCK_M * S_STRIDE];
        } reuse_sp;
        alignas(16) __half p_strict[P_STRICT_ELEMENTS];
      } loop;
      alignas(32) float o[BLOCK_M * O_STRIDE];
    } scratch;
    // WMMA accumulator loads and stores require 256-bit alignment.
    alignas(16) float row_max[BLOCK_M];
    alignas(16) float row_sum[BLOCK_M];
    // Each row's exp(old max - new max) for the output accumulators held in registers.
    alignas(16) float row_scale[BLOCK_M];
  };
  // Output tiles each warp keeps in registers across the key tiles.
  static constexpr int O_TILES_PER_WARP =
      (BLOCK_M / WMMA_M) * (D / WMMA_N) / WARPS_PER_BLOCK;
  static_assert(O_TILES_PER_WARP * WARPS_PER_BLOCK == (BLOCK_M / WMMA_M) * (D / WMMA_N),
                "output tiles split evenly over the warps");

  static constexpr size_t TOTAL_SMEM =
      ((sizeof(SmemLayout) + 127) & ~size_t(127));
  static_assert(offsetof(SmemLayout, scratch) % 32 == 0,
                "WMMA accumulator storage must be 256-bit aligned");
  static_assert(TOTAL_SMEM <= MAX_SMEM_PER_BLOCK,
                "shared memory exceeds the Volta per-block limit");
  static_assert(TOTAL_SMEM * (MIN_BLOCKS_PER_SM + 1) > MAX_SMEM_PER_BLOCK,
                "another block would fit per SM; revisit MIN_BLOCKS_PER_SM");
};

template <int D, bool STANDARD_PAGED, bool M64_F16, bool M64_INT8 = false>
using PrefillKernelConfig = std::conditional_t<M64_INT8,
    M64KernelConfig<false>, std::conditional_t<M64_F16,
        M64KernelConfig<STANDARD_PAGED>, KernelConfig<D>>>;

template <bool M64_F16, typename Smem>
__device__ __forceinline__ auto& loop_smem(Smem& smem) {
  if constexpr (M64_F16) return smem.scratch.loop;
  else return smem;
}

template <bool M64_F16, typename Smem>
__device__ __forceinline__ float* output_smem(Smem& smem) {
  if constexpr (M64_F16) return smem.scratch.o;
  else return smem.o;
}

static_assert(KernelConfig<256>::TOTAL_SMEM == 96640);
static_assert(M64KernelConfig<false>::TOTAL_SMEM == 91904);
static_assert(M64KernelConfig<true>::TOTAL_SMEM == 94976);
static_assert(!PrefillKernelConfig<256, true, false, true>::V_COLUMN_MAJOR);
static_assert(PrefillKernelConfig<256, true, false, true>::BLOCK_M == 64);
static_assert(PrefillKernelConfig<256, true, false, true>::BLOCK_N == 64);
static_assert(PrefillKernelConfig<256, true, false, true>::THREADS_PER_BLOCK == 512);
static_assert(PrefillKernelConfig<256, true, false, true>::TOTAL_SMEM == 91904);
static_assert(PrefillKernelConfig<256, true, true>::V_COLUMN_MAJOR);
static_assert(!PrefillKernelConfig<256, true, false>::V_COLUMN_MAJOR);

template <typename Config>
__device__ __forceinline__ void init_smem(char* smem_raw) {
  constexpr int N_U4 = Config::TOTAL_SMEM / 16;
  constexpr int THREADS_PER_BLOCK = Config::THREADS_PER_BLOCK;
  const int tid = threadIdx.x;

  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
#pragma unroll 1
  for (int i = tid; i < N_U4; i += THREADS_PER_BLOCK) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" ::"r"(addr + (i << 4)),
                 "r"(0)
                 : "memory");
  }
  __syncthreads();
}

// A null block table is the dense layout: sequence b lives entirely in page b.
__device__ __forceinline__ int physical_page(const int* block_table_seq,
                                             int virtual_page, int batch_id) {
  return block_table_seq != nullptr ? __ldg(&block_table_seq[virtual_page])
                                    : batch_id;
}

__device__ __forceinline__ uint32_t int8_dequant_pair(uint32_t packed,
                                                      float scale) {
  const int first = static_cast<int>(static_cast<int8_t>(packed));
  const int second = static_cast<int>(static_cast<int8_t>(packed >> INT8_BYTE_BITS));
  const __half lo = __float2half_rn(fminf(mistralrs_int8_kv::F16_MAX,
      fmaxf(-mistralrs_int8_kv::F16_MAX, static_cast<float>(first) * scale)));
  const __half hi = __float2half_rn(fminf(mistralrs_int8_kv::F16_MAX,
      fmaxf(-mistralrs_int8_kv::F16_MAX, static_cast<float>(second) * scale)));
  return static_cast<uint32_t>(__half_as_ushort(lo)) |
         (static_cast<uint32_t>(__half_as_ushort(hi)) << INT8_HALF_BITS);
}

__device__ __forceinline__ uint32_t int8_scalar_pair(const uint8_t* packed,
                                                     int dim) {
  return static_cast<uint32_t>(__half_as_ushort(mistralrs_int8_kv::load(packed, dim))) |
         (static_cast<uint32_t>(__half_as_ushort(
             mistralrs_int8_kv::load(packed, dim + 1))) << INT8_HALF_BITS);
}

__device__ __forceinline__ uint4 int8_load8(const uint8_t* packed, int dim) {
  if (reinterpret_cast<uintptr_t>(packed) % alignof(uint2) != 0) {
    return make_uint4(int8_scalar_pair(packed, dim),
                      int8_scalar_pair(packed, dim + INT8_PAIR_ELEMS),
                      int8_scalar_pair(packed, dim + INT8_PAIR_ELEMS * 2),
                      int8_scalar_pair(packed, dim + INT8_PAIR_ELEMS * 3));
  }
  const uint2 payload = __ldg(reinterpret_cast<const uint2*>(packed + dim));
  const float scale = __half2float(__ldg(reinterpret_cast<const __half*>(
      packed + mistralrs_int8_kv::SCALE_OFFSET) + dim / mistralrs_int8_kv::GROUP_SIZE));
  return make_uint4(int8_dequant_pair(payload.x, scale),
                    int8_dequant_pair(payload.x >> INT8_HALF_BITS, scale),
                    int8_dequant_pair(payload.y, scale),
                    int8_dequant_pair(payload.y >> INT8_HALF_BITS, scale));
}

template <int D, bool PACKED_INT8 = false>
__device__ __forceinline__ void write_standard_padding(
    const __half* V_cache, __half* Out, const int* block_table_seq,
    int kv_head_id, int first_row, int rows, int64_t v_block_stride,
    int64_t v_head_stride, int page_block_size) {
  const int page = __ldg(block_table_seq);
  for (int i = threadIdx.x; i < rows * D;
       i += KernelConfig<D>::THREADS_PER_BLOCK) {
    if constexpr (PACKED_INT8) {
      const uint8_t* packed = reinterpret_cast<const uint8_t*>(V_cache) +
                              (int64_t)page * v_block_stride +
                              (int64_t)kv_head_id * v_head_stride;
      Out[(int64_t)first_row * D + i] = mistralrs_int8_kv::load(packed, i % D);
    } else {
      const __half* src = V_cache + (int64_t)page * v_block_stride +
                          (int64_t)kv_head_id * v_head_stride;
      Out[(int64_t)first_row * D + i] = __ldg(src + (i % D) * page_block_size);
    }
  }
}

template <int D, bool IS_CAUSAL, bool STANDARD_PAGED = false,
          bool PACKED_INT8 = false, bool M64_F16 = false, bool M64_INT8 = false,
          bool PERSISTENT_CTA = false>
__global__ void __launch_bounds__(KernelConfig<D>::THREADS_PER_BLOCK, MIN_BLOCKS_PER_SM)
    flash_prefill_kernel(
        const __half* __restrict__ Q, const __half* __restrict__ K_cache,
        const __half* __restrict__ V_cache, __half* __restrict__ Out,
        float* __restrict__ softmax_lse, const int* __restrict__ block_table,
        const int* __restrict__ seqused_k, const int* __restrict__ seqused_q,
        const int B, const int H,
        const int M, const int N, const int page_block_size,
        const int block_table_stride, const int num_kv_heads,
        const int64_t k_block_stride, const int64_t k_token_stride,
        const int64_t k_head_stride, const int64_t v_block_stride,
        const int64_t v_token_stride, const int64_t v_head_stride,
        const float softmax_scale, const int window_size_left,
        const int window_size_right, const uint32_t* __restrict__ select_bits,
        const int select_words, const int select_ratio) {
  static_assert(!M64_F16 || (D == M64_HEAD_DIM && IS_CAUSAL && !PACKED_INT8));
  static_assert(!M64_INT8 || (D == M64_HEAD_DIM && IS_CAUSAL && STANDARD_PAGED &&
                            PACKED_INT8 && !M64_F16));
  using Config = PrefillKernelConfig<D, STANDARD_PAGED, M64_F16, M64_INT8>;

  constexpr int BLOCK_M = Config::BLOCK_M;
  constexpr int BLOCK_N = Config::BLOCK_N;
  constexpr int THREADS_PER_BLOCK = Config::THREADS_PER_BLOCK;
  constexpr int THREADS_PER_ROW = Config::THREADS_PER_ROW;
  constexpr int Q_STRIDE = Config::Q_STRIDE;
  constexpr int KV_STRIDE = Config::KV_STRIDE;
  constexpr int S_STRIDE = Config::S_STRIDE;
  constexpr int P_STRIDE = Config::P_STRIDE;
  constexpr int O_STRIDE = Config::O_STRIDE;
  using VMatrixLayout = std::conditional_t<Config::V_COLUMN_MAJOR, col_major, row_major>;
  const float NEG_INF = -1e30f;

  const int batch_head_id = blockIdx.z;
  if (batch_head_id >= B * H) return;

  const int batch_id = batch_head_id / H;
  const int q_head_id = batch_head_id % H;
  const int kv_group_size = H / num_kv_heads;
  const int kv_head_id = q_head_id / kv_group_size;

  const int block_m_count = (M + BLOCK_M - 1) / BLOCK_M;
  const int block_m_stride = PERSISTENT_CTA ? gridDim.x : block_m_count;

  for (int block_m = blockIdx.x; block_m < block_m_count;
       block_m += block_m_stride) {
  const int start_row = block_m * BLOCK_M;
  if (start_row >= M) break;

  const int actual_M = STANDARD_PAGED ? seqused_q[batch_id] : M;
  const size_t q_head_linear = (size_t)batch_id * H + q_head_id;
  const size_t dense_base = q_head_linear * M * D + (size_t)start_row * D;
  const __half* q_ptr = Q + dense_base;
  __half* out_ptr = Out + dense_base;
  const int* block_table_seq =
      block_table != nullptr
          ? block_table + (int64_t)batch_id * block_table_stride
          : nullptr;
  if constexpr (STANDARD_PAGED) {
    if (start_row >= actual_M) {
      write_standard_padding<D, PACKED_INT8>(V_cache, out_ptr, block_table_seq, kv_head_id,
                                0, min(BLOCK_M, M - start_row), v_block_stride,
                                v_head_stride, page_block_size);
      continue;
    }
  }
  const int actual_N = seqused_k != nullptr ? seqused_k[batch_id] : N;
  int num_n_tiles = (actual_N + BLOCK_N - 1) / BLOCK_N;
  const int valid_q_rows = min(BLOCK_M, actual_M - start_row);
  const int causal_q_offset = max(actual_N - actual_M, 0);

  int max_key_pos = actual_N - 1;
  if constexpr (IS_CAUSAL) {
    max_key_pos =
        min(max_key_pos, start_row + valid_q_rows - 1 + causal_q_offset);
  }
  if (window_size_right >= 0) {
    max_key_pos = min(max_key_pos, start_row + valid_q_rows - 1 +
                                       causal_q_offset + window_size_right);
  }
  if (max_key_pos < 0) {
    num_n_tiles = 0;
  } else {
    num_n_tiles = min(num_n_tiles, (max_key_pos + BLOCK_N) / BLOCK_N);
  }
  const int min_key_pos =
      window_size_left >= 0
          ? max(0, start_row + causal_q_offset - window_size_left)
          : 0;

  const int tid = threadIdx.x;
  const int warp_id = tid / THREADS_PER_WARP;
  const int lane_id = tid % THREADS_PER_WARP;

  const int64_t k_row_stride = k_token_stride;
  const int64_t v_row_stride = v_token_stride;

  extern __shared__ __align__(128) char smem_raw[];
  init_smem<Config>(smem_raw);
  auto& smem = *reinterpret_cast<typename Config::SmemLayout*>(smem_raw);

  auto& loop = loop_smem<M64_F16 || M64_INT8>(smem);
  __half* sQ = loop.q;
  __half* sK = loop.reuse_kv.k;
  __half* sV = loop.reuse_kv.v;
  float* sS = loop.reuse_sp.s;
  __half* sP = (D == 256) ? loop.p_strict : loop.reuse_sp.p;
  const int p_stride = (D == 256) ? P_STRIDE : S_STRIDE;
  const int p_tile_capacity = (D == 256) ? P_SUB_TILE : BLOCK_N;
  float* sO = output_smem<M64_F16 || M64_INT8>(smem);
  float* sRowMax = smem.row_max;
  float* sRowSum = smem.row_sum;
  float* sRowScale = smem.row_scale;
  int* sPageIds = reinterpret_cast<int*>(sO);
  constexpr int O_TILES = Config::O_TILES_PER_WARP;
  constexpr int O_TILES_N = D / WMMA_N;
  fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> o_acc[O_TILES];
#pragma unroll
  for (int t = 0; t < O_TILES; ++t) {
    fill_fragment(o_acc[t], 0.0f);
  }
  // Row of accumulator element i within its 16x16 tile, by the Volta fragment layout the masking below also uses.
  const int acc_row_base =
      (lane_id & 0b1) + ((lane_id >> 2) & 0b1) * 8 + ((lane_id >> 4) & 0b1) * 4;

  const int d_stride_uint4 = (D + PER_UINT4 - 1) / PER_UINT4;
  const int q_stride_uint4 = (Q_STRIDE + PER_UINT4 - 1) / PER_UINT4;
  const int kv_stride_uint4 = (KV_STRIDE + PER_UINT4 - 1) / PER_UINT4;

  if (tid < BLOCK_M) {
    sRowMax[tid] = NEG_INF;
    sRowSum[tid] = 0.0f;
  }
  __syncthreads();

  const uint4* q_vec = reinterpret_cast<const uint4*>(q_ptr);
  uint4* sQ_vec = reinterpret_cast<uint4*>(sQ);

#pragma unroll 4
  for (int idx = tid; idx < (valid_q_rows * d_stride_uint4);
       idx += THREADS_PER_BLOCK) {
    const int row = idx / d_stride_uint4;
    const int vec_col = idx % d_stride_uint4;
    uint4 q_val = make_uint4(0, 0, 0, 0);
    if (row < valid_q_rows && vec_col < d_stride_uint4) {
      q_val = __ldg(&q_vec[row * (D / PER_UINT4) + vec_col]);
    }
    sQ_vec[row * q_stride_uint4 + vec_col] = q_val;
  }
  __syncthreads();

  // Skip straight to the first tile that can intersect a left window.
  const int first_n_tile = min_key_pos / BLOCK_N;

  for (int block_n = first_n_tile; block_n < num_n_tiles; ++block_n) {
    const int start_col = block_n * BLOCK_N;
    if (start_col >= actual_N) break;
    const int valid_k_rows = min(BLOCK_N, actual_N - start_col);

    if (start_col + valid_k_rows <= min_key_pos) {
      continue;
    }

    uint4* sK_vec = reinterpret_cast<uint4*>(sK);
    const int64_t row_stride_uint4 = k_row_stride / PER_UINT4;
    const int start_page = start_col / page_block_size;
    const int page_offset = start_col % page_block_size;
    const bool single_page_tile =
        (page_offset + valid_k_rows) <= page_block_size;
    const bool two_page_tile =
        !single_page_tile &&
        (page_offset + valid_k_rows) <= (page_block_size * 2);
    const int first_page_rows =
        single_page_tile ? valid_k_rows
                         : min(valid_k_rows, page_block_size - page_offset);
    const int second_page_rows = valid_k_rows - first_page_rows;
    const int physical_block_idx0 =
        physical_page(block_table_seq, start_page, batch_id);
    const int physical_block_idx1 =
        second_page_rows > 0
            ? physical_page(block_table_seq, start_page + 1, batch_id)
            : -1;

    // D256/page32 tiles start on a page boundary and span at most two pages.
    // Broadcast page ids per warp so K/V loads avoid shared-memory page-id
    // staging and its barrier on the hot path. Other geometries keep the
    // generic shared page-id cache below.
    constexpr bool FAST_D256_PAGE_IDS =
        STANDARD_PAGED && D == 256 && !M64_F16 && !M64_INT8 && !PACKED_INT8;
    int fast_page0 = 0;
    int fast_page1 = 0;
    if constexpr (FAST_D256_PAGE_IDS) {
      if (lane_id == 0) {
        fast_page0 = physical_page(block_table_seq, start_page, batch_id);
        if (second_page_rows > 0) {
          fast_page1 = physical_page(block_table_seq, start_page + 1, batch_id);
        }
      }
      fast_page0 = __shfl_sync(0xFFFFFFFFu, fast_page0, 0);
      fast_page1 = __shfl_sync(0xFFFFFFFFu, fast_page1, 0);
    }

    if constexpr (STANDARD_PAGED && !FAST_D256_PAGE_IDS) {
      const int tile_page_count =
          (page_offset + valid_k_rows + STANDARD_PAGE_MASK) >> STANDARD_PAGE_SHIFT;
      for (int page_idx = tid; page_idx < tile_page_count;
           page_idx += THREADS_PER_BLOCK) {
        sPageIds[page_idx] = physical_page(
            block_table_seq, start_page + page_idx, batch_id);
      }
      __syncthreads();
    }

    if constexpr (PACKED_INT8) {
      static_assert(D % INT8_VECTOR_ELEMS == 0);
      static_assert(KV_STRIDE % INT8_VECTOR_ELEMS == 0);
      for (int idx = tid; idx < BLOCK_N * d_stride_uint4;
           idx += THREADS_PER_BLOCK) {
        const int row = idx / d_stride_uint4;
        const int col = (idx % d_stride_uint4) * INT8_VECTOR_ELEMS;
        uint4 value = make_uint4(0, 0, 0, 0);
        if (row < valid_k_rows) {
          const int token = start_col + row;
          const int page = physical_page(block_table_seq,
                                         token / page_block_size, batch_id);
          const uint8_t* packed = mistralrs_int8_kv::row(
              reinterpret_cast<const uint8_t*>(K_cache), page, kv_head_id,
              token % page_block_size, num_kv_heads);
          value = int8_load8(packed, col);
        }
        sK_vec[row * kv_stride_uint4 + col / INT8_VECTOR_ELEMS] = value;
      }
    } else if constexpr (STANDARD_PAGED) {
      const uint4* k_vec = reinterpret_cast<const uint4*>(K_cache);
      for (int idx = tid; idx < BLOCK_N * d_stride_uint4;
           idx += THREADS_PER_BLOCK) {
        const int row = idx % BLOCK_N;
        const int vec_col = idx / BLOCK_N;
        uint4 value = make_uint4(0, 0, 0, 0);
        if (row < valid_k_rows) {
          const int page_row = page_offset + row;
          const int page_idx = page_row >> STANDARD_PAGE_SHIFT;
          const int page_slot = page_row & STANDARD_PAGE_MASK;
          const int page = FAST_D256_PAGE_IDS
                               ? (page_idx == 0 ? fast_page0 : fast_page1)
                               : sPageIds[page_idx];
          const int64_t offset = (int64_t)page * k_block_stride +
                                 (int64_t)kv_head_id * k_head_stride +
                                 (int64_t)vec_col * page_block_size * PER_UINT4 +
                                 page_slot * PER_UINT4;
          value = __ldg(k_vec + offset / PER_UINT4);
        }
        sK_vec[row * kv_stride_uint4 + vec_col] = value;
      }
    } else {
      const uint4* k_page0_vec = reinterpret_cast<const uint4*>(
          K_cache + (int64_t)physical_block_idx0 * k_block_stride +
          (int64_t)page_offset * k_token_stride +
          (int64_t)kv_head_id * k_head_stride);
      const uint4* k_page1_vec =
          two_page_tile && second_page_rows > 0
              ? reinterpret_cast<const uint4*>(
                    K_cache + (int64_t)physical_block_idx1 * k_block_stride +
                    (int64_t)kv_head_id * k_head_stride)
              : nullptr;

#pragma unroll 2
      for (int idx = tid; idx < (valid_k_rows * d_stride_uint4);
           idx += THREADS_PER_BLOCK) {
        const int row = idx / d_stride_uint4;
        const int vec_col = idx % d_stride_uint4;

        uint4 k_val = make_uint4(0, 0, 0, 0);
        if (row < valid_k_rows && vec_col < d_stride_uint4) {
          if (single_page_tile) {
            k_val = __ldg(&k_page0_vec[row * row_stride_uint4 + vec_col]);
          } else if (two_page_tile) {
            if (row < first_page_rows) {
              k_val = __ldg(&k_page0_vec[row * row_stride_uint4 + vec_col]);
            } else {
              const int row_page1 = row - first_page_rows;
              k_val =
                  __ldg(&k_page1_vec[row_page1 * row_stride_uint4 + vec_col]);
            }
          } else {
            const uint4* k_vec = reinterpret_cast<const uint4*>(K_cache);
            const int global_token_idx = start_col + row;
            const int virtual_block_idx = global_token_idx / page_block_size;
            const int block_offset = global_token_idx % page_block_size;
            const int physical_block_idx_slow =
                physical_page(block_table_seq, virtual_block_idx, batch_id);
            const int64_t physical_offset_halves =
                (int64_t)physical_block_idx_slow * k_block_stride +
                (int64_t)block_offset * k_token_stride +
                (int64_t)kv_head_id * k_head_stride;
            const int64_t physical_offset_uint4 =
                (physical_offset_halves / PER_UINT4) + vec_col;
            k_val = __ldg(&k_vec[physical_offset_uint4]);
          }
        }
        sK_vec[row * kv_stride_uint4 + vec_col] = k_val;
      }
    }
    __syncthreads();
    {
      const int num_tiles_m_qk = (BLOCK_M + WMMA_M - 1) / WMMA_M;
      const int num_tiles_n_qk = (BLOCK_N + WMMA_N - 1) / WMMA_N;
      const int num_tiles_k_qk = (D + WMMA_K - 1) / WMMA_K;
      const int total_tiles_qk = num_tiles_m_qk * num_tiles_n_qk;
      const int tiles_per_warp_qk =
          (total_tiles_qk + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
      const unsigned row_causal = (lane_id & 0b1) + ((lane_id >> 2) & 0b1) * 8 +
                                  ((lane_id >> 4) & 0b1) * 4;
      const unsigned col_causal =
          ((lane_id >> 1) & 0b1) * 2 + ((lane_id >> 3) & 0b1) * 8;

      for (int tile_idx = 0; tile_idx < tiles_per_warp_qk; ++tile_idx) {
        const int global_tile_idx = warp_id * tiles_per_warp_qk + tile_idx;
        if (global_tile_idx >= total_tiles_qk) break;

        const int tile_m_idx = global_tile_idx / num_tiles_n_qk;
        const int tile_n_idx = global_tile_idx % num_tiles_n_qk;

        const int tile_m = tile_m_idx * WMMA_M;
        const int tile_n = tile_n_idx * WMMA_N;

        if (tile_m >= valid_q_rows || tile_n >= valid_k_rows) continue;

        fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, half, row_major> a_frag;
        fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, half, col_major> b_frag;
        fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;
        fill_fragment(acc_frag, 0.0f);

#pragma unroll
        for (int k_tile = 0; k_tile < num_tiles_k_qk; ++k_tile) {
          const int k_offset = k_tile * WMMA_K;
          if (k_offset >= D) break;

          load_matrix_sync(a_frag, sQ + tile_m * Q_STRIDE + k_offset, Q_STRIDE);
          load_matrix_sync(b_frag, sK + tile_n * KV_STRIDE + k_offset,
                           KV_STRIDE);
          mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        }

#pragma unroll
        for (int i = 0; i < acc_frag.num_elements; ++i) {
          const unsigned col = col_causal + (i & 0b1) + ((i >> 2) & 0b1) * 4;
          const unsigned row = row_causal + ((i >> 1) & 0b1) * 2;

          const int global_m = start_row + tile_m + row;
          const int global_n = start_col + tile_n + col;
          const int global_q_pos = global_m + causal_q_offset;

          const bool is_valid = (global_m < start_row + valid_q_rows) &&
                                (global_n < start_col + valid_k_rows);
          bool is_causal_valid = true;
          if constexpr (IS_CAUSAL) {
            is_causal_valid = global_n <= global_q_pos;
          }
          bool is_window_valid = true;
          if (window_size_left >= 0) {
            is_window_valid =
                is_window_valid && global_n >= global_q_pos - window_size_left;
          }
          if (window_size_right >= 0) {
            is_window_valid =
                is_window_valid && global_n <= global_q_pos + window_size_right;
          }

          // Block-sparse queries see their selected select_ratio-key blocks plus the incomplete tail block.
          bool is_selected = true;
          if (select_bits != nullptr && is_valid) {
            const int tail_start =
                ((global_q_pos + 1) / select_ratio) * select_ratio;
            if (global_n < tail_start) {
              const int blk = global_n / select_ratio;
              const uint32_t word =
                  select_bits[((size_t)batch_id * M + global_m) * select_words +
                              (blk >> 5)];
              is_selected = (word >> (blk & 31)) & 1u;
            }
          }

          acc_frag.x[i] =
              (is_valid && is_causal_valid && is_window_valid && is_selected)
                  ? acc_frag.x[i] * softmax_scale
                  : NEG_INF;
        }

        store_matrix_sync(sS + tile_m * S_STRIDE + tile_n, acc_frag, S_STRIDE,
                          mem_row_major);
      }
      __syncthreads();
    }

    uint4* sV_vec = reinterpret_cast<uint4*>(sV);
    const int64_t v_row_stride_uint4 = v_row_stride / PER_UINT4;
    if constexpr (PACKED_INT8) {
      static_assert(D % INT8_VECTOR_ELEMS == 0);
      static_assert(KV_STRIDE % INT8_VECTOR_ELEMS == 0);
      for (int idx = tid; idx < BLOCK_N * d_stride_uint4;
           idx += THREADS_PER_BLOCK) {
        const int row = idx / d_stride_uint4;
        const int col = (idx % d_stride_uint4) * INT8_VECTOR_ELEMS;
        uint4 value = make_uint4(0, 0, 0, 0);
        if (row < valid_k_rows) {
          const int token = start_col + row;
          const int page = physical_page(block_table_seq,
                                         token / page_block_size, batch_id);
          const uint8_t* packed = mistralrs_int8_kv::row(
              reinterpret_cast<const uint8_t*>(V_cache), page, kv_head_id,
              token % page_block_size, num_kv_heads);
          value = int8_load8(packed, col);
        }
        sV_vec[row * kv_stride_uint4 + col / INT8_VECTOR_ELEMS] = value;
      }
    } else if constexpr (Config::V_COLUMN_MAJOR) {
      static_assert(BLOCK_N % PER_UINT4 == 0);
      static_assert(Config::V_STRIDE % PER_UINT4 == 0);
      constexpr int V_VECTORS_PER_COL = BLOCK_N / PER_UINT4;
      uint4* v_shared = reinterpret_cast<uint4*>(sV);
      for (int idx = tid; idx < D * V_VECTORS_PER_COL; idx += THREADS_PER_BLOCK) {
        const int col = idx / V_VECTORS_PER_COL;
        const int row = (idx % V_VECTORS_PER_COL) * PER_UINT4;
        uint4 value = make_uint4(0, 0, 0, 0);
        if (row < valid_k_rows) {
          const int page_row = page_offset + row;
          const int page_idx = page_row >> STANDARD_PAGE_SHIFT;
          const int page_slot = page_row & STANDARD_PAGE_MASK;
          const int page = sPageIds[page_idx];
          const int64_t offset = (int64_t)page * v_block_stride +
                                 (int64_t)kv_head_id * v_head_stride +
                                 (int64_t)col * page_block_size +
                                 page_slot;
          const bool vector_in_page =
              page_slot + PER_UINT4 <= STANDARD_PAGE_SIZE;
          if (row + PER_UINT4 <= valid_k_rows && vector_in_page) {
            value = __ldg(reinterpret_cast<const uint4*>(V_cache + offset));
          } else {
#pragma unroll
            for (int pair = 0; pair < PER_UINT4 / 2; ++pair) {
              const int local = pair * 2;
              const int low_row = row + local;
              const int high_row = low_row + 1;
              const int low_page_row = page_offset + low_row;
              const int high_page_row = page_offset + high_row;
              const int low_page_idx = low_page_row >> STANDARD_PAGE_SHIFT;
              const int high_page_idx = high_page_row >> STANDARD_PAGE_SHIFT;
              const int low_page = FAST_D256_PAGE_IDS
                                       ? (low_page_idx == 0 ? fast_page0 : fast_page1)
                                       : sPageIds[low_page_idx];
              const int high_page = FAST_D256_PAGE_IDS
                                        ? (high_page_idx == 0 ? fast_page0 : fast_page1)
                                        : sPageIds[high_page_idx];
              const int64_t low_offset =
                  (int64_t)low_page * v_block_stride +
                  (int64_t)kv_head_id * v_head_stride +
                  (int64_t)col * page_block_size +
                  (low_page_row & STANDARD_PAGE_MASK);
              const int64_t high_offset =
                  (int64_t)high_page * v_block_stride +
                  (int64_t)kv_head_id * v_head_stride +
                  (int64_t)col * page_block_size +
                  (high_page_row & STANDARD_PAGE_MASK);
              const __half low = low_row < valid_k_rows
                  ? __ldg(V_cache + low_offset) : __float2half(0.0f);
              const __half high = high_row < valid_k_rows
                  ? __ldg(V_cache + high_offset) : __float2half(0.0f);
              const uint32_t bits = (uint32_t)__half_as_ushort(low) |
                                    ((uint32_t)__half_as_ushort(high) << 16);
              if (pair == 0) value.x = bits;
              if (pair == 1) value.y = bits;
              if (pair == 2) value.z = bits;
              if (pair == 3) value.w = bits;
            }
          }
        }
        v_shared[col * (Config::V_STRIDE / PER_UINT4) + row / PER_UINT4] = value;
      }
    } else if constexpr (STANDARD_PAGED) {
      constexpr int V_VECTOR_ROWS = 8;
      constexpr int V_LANES_PER_COL = THREADS_PER_WARP / V_LOAD_ROWS;
      constexpr int V_COLS_PER_WARP = THREADS_PER_WARP / V_LANES_PER_COL;
      const uint4* v_vec = reinterpret_cast<const uint4*>(V_cache);
      for (int col_base = warp_id * V_COLS_PER_WARP;
           col_base < D; col_base += WARPS_PER_BLOCK * V_COLS_PER_WARP) {
        const int col = col_base + lane_id / V_LANES_PER_COL;
        const int first_row = (lane_id % V_LANES_PER_COL) * V_VECTOR_ROWS;
        for (int row = first_row; row < BLOCK_N; row += THREADS_PER_WARP) {
          uint4 value = make_uint4(0, 0, 0, 0);
          if (row < valid_k_rows) {
            const int page_row = page_offset + row;
            const int page_idx = page_row >> STANDARD_PAGE_SHIFT;
            const int page_slot = page_row & STANDARD_PAGE_MASK;
            const int page = FAST_D256_PAGE_IDS
                                 ? (page_idx == 0 ? fast_page0 : fast_page1)
                                 : sPageIds[page_idx];
            const int64_t offset = (int64_t)page * v_block_stride +
                                   (int64_t)kv_head_id * v_head_stride +
                                   (int64_t)col * page_block_size +
                                   page_slot;
            const bool vector_in_page =
                page_slot + V_VECTOR_ROWS <= STANDARD_PAGE_SIZE;
            if (row + V_VECTOR_ROWS <= valid_k_rows && vector_in_page) {
              value = __ldg(v_vec + offset / PER_UINT4);
            } else {
              __half* values = reinterpret_cast<__half*>(&value);
#pragma unroll
              for (int i = 0; i < V_VECTOR_ROWS; ++i) {
                const int out_row = row + i;
                if (out_row < valid_k_rows) {
                  const int page_row = page_offset + out_row;
                  const int page_idx = page_row >> STANDARD_PAGE_SHIFT;
                  const int page = FAST_D256_PAGE_IDS
                                       ? (page_idx == 0 ? fast_page0 : fast_page1)
                                       : sPageIds[page_idx];
                  const int64_t element_offset =
                      (int64_t)page * v_block_stride +
                      (int64_t)kv_head_id * v_head_stride +
                      (int64_t)col * page_block_size +
                      (page_row & STANDARD_PAGE_MASK);
                  values[i] = __ldg(V_cache + element_offset);
                } else {
                  values[i] = __float2half(0.0f);
                }
              }
            }
          }
          const __half* values = reinterpret_cast<const __half*>(&value);
#pragma unroll
          for (int i = 0; i < V_VECTOR_ROWS; ++i) {
            const int out_row = row + i;
            if (out_row < valid_k_rows) {
              sV[out_row * KV_STRIDE + col] = values[i];
            }
          }
        }
      }
    } else {
      const uint4* v_page0_vec = reinterpret_cast<const uint4*>(
          V_cache + (int64_t)physical_block_idx0 * v_block_stride +
          (int64_t)page_offset * v_token_stride +
          (int64_t)kv_head_id * v_head_stride);
      const uint4* v_page1_vec =
          two_page_tile && second_page_rows > 0
              ? reinterpret_cast<const uint4*>(
                    V_cache + (int64_t)physical_block_idx1 * v_block_stride +
                    (int64_t)kv_head_id * v_head_stride)
              : nullptr;

#pragma unroll 2
      for (int idx = tid; idx < (valid_k_rows * d_stride_uint4);
           idx += THREADS_PER_BLOCK) {
        const int row = idx / d_stride_uint4;
        const int vec_col = idx % d_stride_uint4;

        uint4 v_val = make_uint4(0, 0, 0, 0);
        if (row < valid_k_rows && vec_col < d_stride_uint4) {
          if (single_page_tile) {
            v_val = __ldg(&v_page0_vec[row * v_row_stride_uint4 + vec_col]);
          } else if (two_page_tile) {
            if (row < first_page_rows) {
              v_val = __ldg(&v_page0_vec[row * v_row_stride_uint4 + vec_col]);
            } else {
              const int row_page1 = row - first_page_rows;
              v_val = __ldg(
                  &v_page1_vec[row_page1 * v_row_stride_uint4 + vec_col]);
            }
          } else {
            const uint4* v_vec = reinterpret_cast<const uint4*>(V_cache);
            const int global_token_idx = start_col + row;
            const int virtual_block_idx = global_token_idx / page_block_size;
            const int block_offset = global_token_idx % page_block_size;
            const int physical_block_idx_slow =
                physical_page(block_table_seq, virtual_block_idx, batch_id);
            const int64_t physical_offset_halves =
                (int64_t)physical_block_idx_slow * v_block_stride +
                (int64_t)block_offset * v_token_stride +
                (int64_t)kv_head_id * v_head_stride;
            const int64_t physical_offset_uint4 =
                (physical_offset_halves / PER_UINT4) + vec_col;
            v_val = __ldg(&v_vec[physical_offset_uint4]);
          }
        }
        sV_vec[row * kv_stride_uint4 + vec_col] = v_val;
      }
    }
    __syncthreads();

    const int softmax_sub_tile = (D == 256) ? P_SUB_TILE : p_tile_capacity;

    for (int sub_start = 0; sub_start < valid_k_rows;
         sub_start += softmax_sub_tile) {
      const int sub_valid_k_rows =
          min(softmax_sub_tile, valid_k_rows - sub_start);

      if constexpr (D == 256) {
        // sP is p_strict here, a buffer that never aliases sS, so no extra barrier.
        if (tid < valid_q_rows * THREADS_PER_ROW) {
          const int row = tid / THREADS_PER_ROW;
          const int thread_in_row = tid % THREADS_PER_ROW;
          const unsigned mask =
              (valid_q_rows == BLOCK_M) ? 0xFFFFFFFFU : __activemask();
          const int row_leader = __ffs(mask) - 1;

          float* sS_row_f = sS + row * S_STRIDE + sub_start;
          __half* sP_row_h = sP + row * p_stride;

          const int vec_cols = sub_valid_k_rows >> 2;
          const int vecs_per_thread =
              (vec_cols + THREADS_PER_ROW - 1) / THREADS_PER_ROW;
          const int tail_start = vec_cols << 2;

          float thread_max = NEG_INF;
          float4* sS_vec4 = reinterpret_cast<float4*>(sS_row_f);

#pragma unroll 4
          for (int j = 0; j < vecs_per_thread; ++j) {
            int vc = thread_in_row + j * THREADS_PER_ROW;
            if (vc < vec_cols) {
              float4 v4 = sS_vec4[vc];
              thread_max = fmaxf(thread_max,
                                 fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w)));
            }
          }

#pragma unroll
          for (int c = tail_start + thread_in_row; c < sub_valid_k_rows;
               c += THREADS_PER_ROW) {
            thread_max = fmaxf(thread_max, sS_row_f[c]);
          }

#pragma unroll
          for (int o = THREADS_PER_ROW / 2; o > 0; o >>= 1) {
            thread_max = fmaxf(thread_max, __shfl_down_sync(mask, thread_max, o,
                                                            THREADS_PER_ROW));
          }

          const float row_max =
              __shfl_sync(mask, thread_max, row_leader, THREADS_PER_ROW);
          const float old_max = sRowMax[row];
          const float new_max = fmaxf(old_max, row_max);
          const float exp_diff = __expf(old_max - new_max);

          float thread_sum = 0.0f;
          __half2 half_buffer[20];
          int vc_base = thread_in_row;
          int h2_idx = 0;
          int tail_col = -1;
          __half tail_value = __float2half(0.f);
          __half2* sP_half2 = reinterpret_cast<__half2*>(sP_row_h);

#pragma unroll 4
          for (int j = 0; j < vecs_per_thread;
               ++j, vc_base += THREADS_PER_ROW) {
            if (vc_base < vec_cols) {
              float4 v4 = sS_vec4[vc_base];

              float e0 = __expf(fmaxf(v4.x - new_max, -80.0f));
              float e1 = __expf(fmaxf(v4.y - new_max, -80.0f));
              float e2 = __expf(fmaxf(v4.z - new_max, -80.0f));
              float e3 = __expf(fmaxf(v4.w - new_max, -80.0f));

              thread_sum += (e0 + e1) + (e2 + e3);

              half_buffer[h2_idx++] = __float22half2_rn(make_float2(e0, e1));
              half_buffer[h2_idx++] = __float22half2_rn(make_float2(e2, e3));
            }
          }

#pragma unroll 4
          for (int c = tail_start + thread_in_row; c < sub_valid_k_rows;
               c += THREADS_PER_ROW) {
            float v = sS_row_f[c];
            float e = __expf(fmaxf(v - new_max, -80.0f));
            thread_sum += e;
            tail_col = c;
            tail_value = __float2half_rn(e);
          }

#pragma unroll
          for (int o = THREADS_PER_ROW / 2; o > 0; o >>= 1) {
            thread_sum +=
                __shfl_down_sync(mask, thread_sum, o, THREADS_PER_ROW);
          }

          float row_sum =
              __shfl_sync(mask, thread_sum, row_leader, THREADS_PER_ROW);

          if (thread_in_row == 0) {
            sRowSum[row] = exp_diff * sRowSum[row] + row_sum;
            sRowMax[row] = new_max;
          }

          h2_idx = 0;
          vc_base = thread_in_row;
#pragma unroll 4
          for (int j = 0; j < vecs_per_thread;
               ++j, vc_base += THREADS_PER_ROW) {
            if (vc_base < vec_cols) {
              int base_offset = vc_base * 2;
              sP_half2[base_offset] = half_buffer[h2_idx++];
              sP_half2[base_offset + 1] = half_buffer[h2_idx++];
            }
          }

          if (tail_col >= 0) {
            sP_row_h[tail_col] = tail_value;
          }

#pragma unroll 4
          for (int c = tail_start + thread_in_row; c < p_tile_capacity;
               c += THREADS_PER_ROW) {
            if (c >= sub_valid_k_rows) {
              sP_row_h[c] = __float2half(0.f);
            }
          }

          if (thread_in_row == 0) {
            sRowScale[row] = exp_diff;
          }
        }
      } else {
        // sP aliases sS here: row r's half P lands inside the float score row r/2 that another warp
        // may still be reading, so P is staged in registers and committed after a uniform barrier.
        const int row = tid / THREADS_PER_ROW;
        const int thread_in_row = tid % THREADS_PER_ROW;
        __half* sP_row_h = sP + row * p_stride;
        __half2* sP_half2 = reinterpret_cast<__half2*>(sP_row_h);
        const int vec_cols = sub_valid_k_rows >> 2;
        const int vecs_per_thread =
            (vec_cols + THREADS_PER_ROW - 1) / THREADS_PER_ROW;
        const int tail_start = vec_cols << 2;
        float exp_diff = 1.0f;
        __half2 half_buffer[20];
        int tail_col = -1;
        __half tail_value = __float2half(0.f);

        if (tid < valid_q_rows * THREADS_PER_ROW) {
          const unsigned mask =
              (valid_q_rows == BLOCK_M) ? 0xFFFFFFFFU : __activemask();
          const int row_leader = __ffs(mask) - 1;

          float* sS_row_f = sS + row * S_STRIDE + sub_start;

          float thread_max = NEG_INF;
          float4* sS_vec4 = reinterpret_cast<float4*>(sS_row_f);

#pragma unroll 4
          for (int j = 0; j < vecs_per_thread; ++j) {
            int vc = thread_in_row + j * THREADS_PER_ROW;
            if (vc < vec_cols) {
              float4 v4 = sS_vec4[vc];
              thread_max = fmaxf(thread_max,
                                 fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w)));
            }
          }

#pragma unroll
          for (int c = tail_start + thread_in_row; c < sub_valid_k_rows;
               c += THREADS_PER_ROW) {
            thread_max = fmaxf(thread_max, sS_row_f[c]);
          }

#pragma unroll
          for (int o = THREADS_PER_ROW / 2; o > 0; o >>= 1) {
            thread_max = fmaxf(thread_max, __shfl_down_sync(mask, thread_max, o,
                                                            THREADS_PER_ROW));
          }

          const float row_max =
              __shfl_sync(mask, thread_max, row_leader, THREADS_PER_ROW);
          const float old_max = sRowMax[row];
          const float new_max = fmaxf(old_max, row_max);
          exp_diff = __expf(old_max - new_max);

          float thread_sum = 0.0f;
          int vc_base = thread_in_row;
          int h2_idx = 0;

#pragma unroll 4
          for (int j = 0; j < vecs_per_thread;
               ++j, vc_base += THREADS_PER_ROW) {
            if (vc_base < vec_cols) {
              float4 v4 = sS_vec4[vc_base];

              float e0 = __expf(fmaxf(v4.x - new_max, -80.0f));
              float e1 = __expf(fmaxf(v4.y - new_max, -80.0f));
              float e2 = __expf(fmaxf(v4.z - new_max, -80.0f));
              float e3 = __expf(fmaxf(v4.w - new_max, -80.0f));

              thread_sum += (e0 + e1) + (e2 + e3);

              half_buffer[h2_idx++] = __float22half2_rn(make_float2(e0, e1));
              half_buffer[h2_idx++] = __float22half2_rn(make_float2(e2, e3));
            }
          }

#pragma unroll 4
          for (int c = tail_start + thread_in_row; c < sub_valid_k_rows;
               c += THREADS_PER_ROW) {
            float v = sS_row_f[c];
            float e = __expf(fmaxf(v - new_max, -80.0f));
            thread_sum += e;
            tail_col = c;
            tail_value = __float2half_rn(e);
          }

#pragma unroll
          for (int o = THREADS_PER_ROW / 2; o > 0; o >>= 1) {
            thread_sum +=
                __shfl_down_sync(mask, thread_sum, o, THREADS_PER_ROW);
          }

          float row_sum =
              __shfl_sync(mask, thread_sum, row_leader, THREADS_PER_ROW);

          if (thread_in_row == 0) {
            sRowSum[row] = exp_diff * sRowSum[row] + row_sum;
            sRowMax[row] = new_max;
            sRowScale[row] = exp_diff;
          }
        }

        __syncthreads();

        if (tid < valid_q_rows * THREADS_PER_ROW) {
          int h2_idx = 0;
          int vc_base = thread_in_row;
#pragma unroll 4
          for (int j = 0; j < vecs_per_thread;
               ++j, vc_base += THREADS_PER_ROW) {
            if (vc_base < vec_cols) {
              int base_offset = vc_base * 2;
              sP_half2[base_offset] = half_buffer[h2_idx++];
              sP_half2[base_offset + 1] = half_buffer[h2_idx++];
            }
          }

          if (tail_col >= 0) {
            sP_row_h[tail_col] = tail_value;
          }

#pragma unroll 4
          for (int c = tail_start + thread_in_row; c < p_tile_capacity;
               c += THREADS_PER_ROW) {
            if (c >= sub_valid_k_rows) {
              sP_row_h[c] = __float2half(0.f);
            }
          }
        }
      }
      __syncthreads();

      const int num_tiles_k_pv = (p_tile_capacity + WMMA_K - 1) / WMMA_K;

#pragma unroll
      for (int t = 0; t < O_TILES; ++t) {
        const int tile_m = ((warp_id * O_TILES + t) / O_TILES_N) * WMMA_M;
        const int tile_d = ((warp_id * O_TILES + t) % O_TILES_N) * WMMA_N;
        if (tile_m >= valid_q_rows) continue;

#pragma unroll
        for (int i = 0; i < o_acc[t].num_elements; ++i) {
          o_acc[t].x[i] *= sRowScale[tile_m + acc_row_base + ((i >> 1) & 0b1) * 2];
        }

        fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, half, row_major> a_frag;
        fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, half, VMatrixLayout> b_frag;
#pragma unroll
        for (int tile_k = 0; tile_k < num_tiles_k_pv; ++tile_k) {
          const int k_offset = tile_k * WMMA_K;
          if (k_offset >= sub_valid_k_rows) break;

          load_matrix_sync(a_frag, sP + tile_m * p_stride + k_offset, p_stride);
          load_matrix_sync(b_frag,
                           Config::V_COLUMN_MAJOR
                               ? sV + tile_d * Config::V_STRIDE + sub_start + k_offset
                               : sV + (sub_start + k_offset) * KV_STRIDE + tile_d,
                           Config::V_COLUMN_MAJOR ? Config::V_STRIDE : KV_STRIDE);
          mma_sync(o_acc[t], a_frag, b_frag, o_acc[t]);
        }
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int t = 0; t < O_TILES; ++t) {
    const int tile_m = ((warp_id * O_TILES + t) / O_TILES_N) * WMMA_M;
    const int tile_d = ((warp_id * O_TILES + t) % O_TILES_N) * WMMA_N;
    store_matrix_sync(sO + tile_m * O_STRIDE + tile_d, o_acc[t], O_STRIDE,
                      mem_row_major);
  }
  __syncthreads();

  const int total_fp16_x4 = (valid_q_rows * D) / 4;

  for (int i = tid; i < total_fp16_x4; i += THREADS_PER_BLOCK) {
    const int row = i / (D / 4);
    const int col = (i % (D / 4)) * 4;

    const float sum_clamped = fmaxf(sRowSum[row], 1e-24f);
    const float inv_sum = 1.0f / sum_clamped;
    const float* sO_row = sO + row * O_STRIDE;

    const __half h0 = __float2half_rn(sO_row[col + 0] * inv_sum);
    const __half h1 = __float2half_rn(sO_row[col + 1] * inv_sum);
    const __half h2 = __float2half_rn(sO_row[col + 2] * inv_sum);
    const __half h3 = __float2half_rn(sO_row[col + 3] * inv_sum);

    asm volatile("st.global.v4.u16 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(out_ptr + row * D + col),
                   "h"(__half_as_ushort(h0)), "h"(__half_as_ushort(h1)),
                   "h"(__half_as_ushort(h2)), "h"(__half_as_ushort(h3))
                 : "memory");
  }

  if (softmax_lse != nullptr && tid < valid_q_rows) {
    const float sum = fmaxf(sRowSum[tid], 1e-24f);
    softmax_lse[q_head_linear * M + start_row + tid] = sRowMax[tid] + logf(sum);
  }
  if constexpr (STANDARD_PAGED) {
    const int padding_rows = min(BLOCK_M, M - start_row) - valid_q_rows;
    write_standard_padding<D, PACKED_INT8>(V_cache, out_ptr, block_table_seq, kv_head_id,
                              valid_q_rows, padding_rows, v_block_stride,
                              v_head_stride, page_block_size);
  }
  }
}

}  // namespace mistralrs_v100

// Mirrored field-for-field by `V100FlashPrefillParams` in ffi.rs. Null block_table means the dense
// layout (sequence b is page b); null seq_lens_k means every sequence spans the whole page table.
struct MistralrsV100FlashPrefillParams {
  const void* q;
  const void* k;
  const void* v;
  void* out;
  float* softmax_lse;
  const int32_t* block_table;
  const int32_t* seq_lens_k;
  const int32_t* seq_lens_q;
  int64_t k_block_stride;
  int64_t k_token_stride;
  int64_t k_head_stride;
  int64_t v_block_stride;
  int64_t v_token_stride;
  int64_t v_head_stride;
  int32_t batch;
  int32_t num_heads;
  int32_t num_kv_heads;
  int32_t head_dim;
  int32_t seq_len_q;
  int32_t page_block_size;
  int32_t block_table_stride;
  int32_t is_causal;
  int32_t window_size_left;
  int32_t window_size_right;
  float softmax_scale;
  // Optional [batch * seq_len_q, select_words] bitmask of the key blocks each query may see.
  const uint32_t* select_bits;
  int32_t select_words;
  int32_t select_ratio;
};

namespace mistralrs_v100 {

template <int D, bool IS_CAUSAL, bool STANDARD_PAGED = false,
          bool PACKED_INT8 = false, bool M64_F16 = false, bool M64_INT8 = false,
          bool PERSISTENT_CTA = false>
cudaError_t launch_flash_prefill(const MistralrsV100FlashPrefillParams& p,
                                 cudaStream_t stream) {
  static_assert(!M64_F16 || (D == M64_HEAD_DIM && IS_CAUSAL && !PACKED_INT8));
  static_assert(!M64_INT8 || (D == M64_HEAD_DIM && IS_CAUSAL && STANDARD_PAGED &&
                            PACKED_INT8 && !M64_F16));
  using Config = PrefillKernelConfig<D, STANDARD_PAGED, M64_F16, M64_INT8>;
  auto kernel = flash_prefill_kernel<
      D, IS_CAUSAL, STANDARD_PAGED, PACKED_INT8, M64_F16, M64_INT8,
      PERSISTENT_CTA>;
  const size_t smem = Config::TOTAL_SMEM;
  cudaError_t err = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
  if (err != cudaSuccess) {
    return err;
  }

  if constexpr (M64_F16 || M64_INT8) {
    err = cudaFuncSetAttribute(kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout, M64_CARVEOUT);
    if (err != cudaSuccess) return err;
  }

  const int kv_len = p.block_table_stride * p.page_block_size;
  const int block_m_count = (p.seq_len_q + Config::BLOCK_M - 1) / Config::BLOCK_M;
  const int grid_x = PERSISTENT_CTA
      ? min(block_m_count, PERSISTENT_CTA_MAX_BLOCKS)
      : block_m_count;
  const dim3 grid(grid_x, 1, p.batch * p.num_heads);
  const dim3 block(Config::THREADS_PER_BLOCK);
  kernel<<<grid, block, smem, stream>>>(
      static_cast<const __half*>(p.q), static_cast<const __half*>(p.k),
      static_cast<const __half*>(p.v), static_cast<__half*>(p.out),
      p.softmax_lse, p.block_table, p.seq_lens_k, p.seq_lens_q, p.batch, p.num_heads,
      p.seq_len_q, kv_len, p.page_block_size, p.block_table_stride,
      p.num_kv_heads, p.k_block_stride, p.k_token_stride, p.k_head_stride,
      p.v_block_stride, p.v_token_stride, p.v_head_stride, p.softmax_scale,
      p.window_size_left, p.window_size_right, p.select_bits, p.select_words,
      p.select_ratio);
  return cudaGetLastError();
}

template <int D>
cudaError_t dispatch_causal(const MistralrsV100FlashPrefillParams& p,
                            cudaStream_t stream) {
  return p.is_causal != 0 ? launch_flash_prefill<D, true>(p, stream)
                          : launch_flash_prefill<D, false>(p, stream);
}

}  // namespace mistralrs_v100

extern "C" int32_t mistralrs_v100_flash_prefill_f16(
    const MistralrsV100FlashPrefillParams* params, cudaStream_t stream) {
  switch (params->head_dim) {
    case 64:
      return mistralrs_v100::dispatch_causal<64>(*params, stream);
    case 128:
      return mistralrs_v100::dispatch_causal<128>(*params, stream);
    case 256:
      return mistralrs_v100::dispatch_causal<256>(*params, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

extern "C" int32_t mistralrs_v100_flash_prefill_paged_f16(
    const MistralrsV100FlashPrefillParams* params, cudaStream_t stream) {
  if (params->block_table == nullptr || params->seq_lens_q == nullptr ||
      params->seq_lens_k == nullptr ||
      params->page_block_size != mistralrs_v100::STANDARD_PAGE_SIZE ||
      params->is_causal != 1 ||
      params->window_size_left != mistralrs_v100::WINDOW_DISABLED ||
      params->window_size_right != mistralrs_v100::WINDOW_DISABLED ||
      params->select_bits != nullptr) {
    return cudaErrorInvalidValue;
  }
  switch (params->head_dim) {
    case 64:
      return mistralrs_v100::launch_flash_prefill<64, true, true>(*params, stream);
    case 128:
      return mistralrs_v100::launch_flash_prefill<128, true, true>(*params, stream);
    case 256:
      return mistralrs_v100::launch_flash_prefill<256, true, true>(*params, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

extern "C" int32_t mistralrs_v100_flash_prefill_paged_persistent_f16(
    const MistralrsV100FlashPrefillParams* params, cudaStream_t stream) {
  if (params->block_table == nullptr || params->seq_lens_q == nullptr ||
      params->seq_lens_k == nullptr ||
      params->page_block_size != mistralrs_v100::STANDARD_PAGE_SIZE ||
      params->is_causal != 1 ||
      params->window_size_left != mistralrs_v100::WINDOW_DISABLED ||
      params->window_size_right != mistralrs_v100::WINDOW_DISABLED ||
      params->select_bits != nullptr) {
    return cudaErrorInvalidValue;
  }
  switch (params->head_dim) {
    case 64:
      return mistralrs_v100::launch_flash_prefill<
          64, true, true, false, false, false, true>(*params, stream);
    case 128:
      return mistralrs_v100::launch_flash_prefill<
          128, true, true, false, false, false, true>(*params, stream);
    case 256:
      return mistralrs_v100::launch_flash_prefill<
          256, true, true, false, false, false, true>(*params, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

extern "C" int32_t mistralrs_v100_flash_prefill_paged_int8(
    const MistralrsV100FlashPrefillParams* params, cudaStream_t stream) {
  if (params->block_table == nullptr || params->seq_lens_q == nullptr ||
      params->seq_lens_k == nullptr ||
      params->page_block_size != mistralrs_int8_kv::BLOCK_SIZE ||
      params->head_dim != mistralrs_int8_kv::HEAD_DIM ||
      params->is_causal != 1 ||
      params->window_size_left != mistralrs_v100::WINDOW_DISABLED ||
      params->window_size_right != mistralrs_v100::WINDOW_DISABLED ||
      params->select_bits != nullptr) {
    return cudaErrorInvalidValue;
  }
  return mistralrs_v100::launch_flash_prefill<
      mistralrs_int8_kv::HEAD_DIM, true, true, true>(*params, stream);
}

extern "C" int32_t mistralrs_v100_flash_prefill_paged_m64_int8(
    const MistralrsV100FlashPrefillParams* params, cudaStream_t stream) {
  if (params->block_table == nullptr || params->seq_lens_q == nullptr ||
      params->seq_lens_k == nullptr ||
      params->page_block_size != mistralrs_int8_kv::BLOCK_SIZE ||
      params->head_dim != mistralrs_int8_kv::HEAD_DIM ||
      params->is_causal != 1 ||
      params->window_size_left != mistralrs_v100::WINDOW_DISABLED ||
      params->window_size_right != mistralrs_v100::WINDOW_DISABLED ||
      params->select_bits != nullptr) {
    return cudaErrorInvalidValue;
  }
  return mistralrs_v100::launch_flash_prefill<
      mistralrs_int8_kv::HEAD_DIM, true, true, true, false, true>(*params, stream);
}

extern "C" int32_t mistralrs_v100_flash_prefill_m64_f16(
    const MistralrsV100FlashPrefillParams* params, cudaStream_t stream) {
  if (params->head_dim != mistralrs_v100::M64_HEAD_DIM ||
      params->is_causal != 1 || params->block_table != nullptr ||
      params->window_size_left != mistralrs_v100::WINDOW_DISABLED ||
      params->window_size_right != mistralrs_v100::WINDOW_DISABLED ||
      params->select_bits != nullptr) {
    return cudaErrorInvalidValue;
  }
  return mistralrs_v100::launch_flash_prefill<
      mistralrs_v100::M64_HEAD_DIM, true, false, false, true>(*params, stream);
}

extern "C" int32_t mistralrs_v100_flash_prefill_paged_m64_f16(
    const MistralrsV100FlashPrefillParams* params, cudaStream_t stream) {
  if (params->block_table == nullptr || params->seq_lens_q == nullptr ||
      params->seq_lens_k == nullptr ||
      params->page_block_size != mistralrs_v100::STANDARD_PAGE_SIZE ||
      params->head_dim != mistralrs_v100::M64_HEAD_DIM ||
      params->is_causal != 1 ||
      params->window_size_left != mistralrs_v100::WINDOW_DISABLED ||
      params->window_size_right != mistralrs_v100::WINDOW_DISABLED ||
      params->select_bits != nullptr ||
      reinterpret_cast<uintptr_t>(params->v) % mistralrs_v100::M64_VECTOR_BYTES != 0) {
    return cudaErrorInvalidValue;
  }
  return mistralrs_v100::launch_flash_prefill<
      mistralrs_v100::M64_HEAD_DIM, true, true, false, true>(*params, stream);
}

#include "flash_prefill_gqa.cuh"

struct MistralrsV100FlashPrefillStageScratch {
  void* k;
  void* v;
  int32_t* identity_table;
  int32_t pages;
};

namespace mistralrs_v100 {
namespace gqa_stage {
constexpr int kConvertThreads = 256;
constexpr int kQueryHeads = 6;
constexpr int kQueryTokens = 8192;
constexpr int kMaxPages = 262144 / STANDARD_PAGE_SIZE;

struct ConvertArgs {
  const uint8_t* k;
  const uint8_t* v;
  __half* stage_k;
  __half* stage_v;
  int32_t* identity_table;
  const int32_t* table;
  const int32_t* lengths;
  int capacity;
};

__global__ void convert_paged(ConvertArgs a) {
  const size_t vectors = static_cast<size_t>(a.capacity) * gqa_pad16::VECS_PER_ROW;
  for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < vectors; index += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const int token = static_cast<int>(index / gqa_pad16::VECS_PER_ROW);
    const int vec = index % gqa_pad16::VECS_PER_ROW;
    if (vec == 0 && (token & gqa_pad16::PAGE_MASK) == 0)
      a.identity_table[token >> gqa_pad16::PAGE_SHIFT] = token >> gqa_pad16::PAGE_SHIFT;
    uint4 k = gqa_pad16::zero_vec();
    uint4 v = gqa_pad16::zero_vec();
    if (token < a.lengths[0]) {
      const int page = __ldg(a.table + (token >> gqa_pad16::PAGE_SHIFT));
      const int slot = token & gqa_pad16::PAGE_MASK;
      k = gqa_pad16::dequant8(gqa_pad16::fetch8_page(a.k, page, slot, 1, 0, vec),
                              gqa_pad16::fetch_scale_page(a.k, page, slot, 1, 0, vec));
      v = gqa_pad16::dequant8(gqa_pad16::fetch8_page(a.v, page, slot, 1, 0, vec),
                              gqa_pad16::fetch_scale_page(a.v, page, slot, 1, 0, vec));
    }
    reinterpret_cast<uint4*>(a.stage_k)[index] = k;
    reinterpret_cast<uint4*>(a.stage_v)[index] = v;
  }
}
}  // namespace gqa_stage
}  // namespace mistralrs_v100

extern "C" int32_t mistralrs_v100_flash_prefill_paged_gqa_int8(
    const MistralrsV100FlashPrefillParams* params, cudaStream_t stream) {
  if (params->block_table == nullptr || params->seq_lens_q == nullptr ||
      params->seq_lens_k == nullptr ||
      params->page_block_size != mistralrs_v100::STANDARD_PAGE_SIZE ||
      params->head_dim != mistralrs_v100::gqa::HEAD_DIM || params->is_causal != 1 ||
      params->window_size_left != mistralrs_v100::WINDOW_DISABLED ||
      params->window_size_right != mistralrs_v100::WINDOW_DISABLED ||
      params->select_bits != nullptr || params->num_kv_heads <= 0 ||
      params->batch <= 0 || params->seq_len_q <= 0 ||
      params->num_heads % params->num_kv_heads != 0 ||
      reinterpret_cast<uintptr_t>(params->q) % alignof(uint4) != 0 ||
      reinterpret_cast<uintptr_t>(params->k) % alignof(uint2) != 0 ||
      reinterpret_cast<uintptr_t>(params->v) % alignof(uint2) != 0 ||
      reinterpret_cast<uintptr_t>(params->out) % alignof(__half2) != 0) {
    return mistralrs_v100_flash_prefill_paged_int8(params, stream);
  }
  return static_cast<int32_t>(
      mistralrs_v100::gqa::launch_flash_prefill_gqa_int8(*params, stream));
}

extern "C" int32_t mistralrs_v100_flash_prefill_paged_gqa_staged_f16(
    const MistralrsV100FlashPrefillParams* params,
    const MistralrsV100FlashPrefillStageScratch* scratch, cudaStream_t stream) {
  using namespace mistralrs_v100;
  if (params == nullptr || scratch == nullptr || params->block_table == nullptr ||
      params->seq_lens_q == nullptr || params->seq_lens_k == nullptr ||
      params->page_block_size != STANDARD_PAGE_SIZE || params->head_dim != gqa::HEAD_DIM ||
      params->batch != 1 || params->num_heads != gqa_stage::kQueryHeads || params->num_kv_heads != 1 ||
      params->seq_len_q != gqa_stage::kQueryTokens || params->is_causal != 1 ||
      params->window_size_left != WINDOW_DISABLED || params->window_size_right != WINDOW_DISABLED ||
      params->select_bits != nullptr || !gqa::use_pad16() ||
      scratch->k == nullptr || scratch->v == nullptr || scratch->identity_table == nullptr ||
      scratch->pages <= 0 || scratch->pages > gqa_stage::kMaxPages ||
      scratch->pages > params->block_table_stride ||
      reinterpret_cast<uintptr_t>(params->q) % alignof(uint4) != 0 ||
      reinterpret_cast<uintptr_t>(params->k) % alignof(uint2) != 0 ||
      reinterpret_cast<uintptr_t>(params->v) % alignof(uint2) != 0 ||
      reinterpret_cast<uintptr_t>(params->out) % alignof(__half2) != 0 ||
      reinterpret_cast<uintptr_t>(scratch->k) % alignof(uint4) != 0 ||
      reinterpret_cast<uintptr_t>(scratch->v) % alignof(uint4) != 0 ||
      reinterpret_cast<uintptr_t>(scratch->identity_table) % alignof(int32_t) != 0)
    return cudaErrorInvalidValue;
  const int capacity = scratch->pages * STANDARD_PAGE_SIZE;
  const size_t vectors = static_cast<size_t>(capacity) * gqa_pad16::VECS_PER_ROW;
  const gqa_stage::ConvertArgs convert{
      static_cast<const uint8_t*>(params->k), static_cast<const uint8_t*>(params->v),
      static_cast<__half*>(scratch->k), static_cast<__half*>(scratch->v), scratch->identity_table,
      params->block_table, params->seq_lens_k, capacity};
  gqa_stage::convert_paged<<<(vectors + gqa_stage::kConvertThreads - 1) / gqa_stage::kConvertThreads,
                             gqa_stage::kConvertThreads, 0, stream>>>(convert);
  const cudaError_t error = cudaGetLastError();
  if (error != cudaSuccess) return error;
  auto staged = *params;
  staged.k = scratch->k;
  staged.v = scratch->v;
  staged.block_table = scratch->identity_table;
  staged.block_table_stride = scratch->pages;
  staged.k_block_stride = staged.v_block_stride = STANDARD_PAGE_SIZE * gqa::HEAD_DIM * sizeof(__half);
  staged.k_head_stride = staged.v_head_stride = staged.k_block_stride;
  staged.k_token_stride = staged.v_token_stride = gqa::HEAD_DIM * sizeof(__half);
  return static_cast<int32_t>(gqa_stage_pad16::launch_flash_prefill_gqa_int8(staged, stream));
}

// Occupancy/register probe for the standalone microbenchmark; entry 0 stays the ABI version.
extern "C" int32_t mistralrs_v100_flash_prefill_gqa_resources(int32_t* out) {
  if (out == nullptr) return cudaErrorInvalidValue;
  const cudaError_t error = mistralrs_v100::gqa::probe_flash_prefill_gqa_int8(out);
  return error == cudaSuccess ? 0 : error;
}
