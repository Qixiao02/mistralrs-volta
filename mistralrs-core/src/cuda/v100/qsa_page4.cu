// Ported from flash-attention-v100 in 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM) at 3d56d991,
// BSD 3-Clause, Copyright (c) 2025, D.Skryabin; modified. See THIRD_PARTY_NOTICES.md.
// 1Cat's grouped sparse QSA page4 prefill on SM70: a planner unions the 4-key pages of eight adjacent queries into
// 32-key tiles of one m-tile category, then the q8 grouped verifier attends 8 queries x 6 heads per CTA over them.

#include <atomic>
#include <climits>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cub/block/block_radix_sort.cuh>
#include "int8_kv_reader.cuh"

namespace {

namespace wmma = nvcuda::wmma;

constexpr int kWarpSize = 32;
constexpr float kXQANegInf = -1.0e30f;
// QSA's compression ratio; a planned page is one compressed block of keys.
constexpr int kPageKeys = 4;

constexpr int kGroupedVerifyQ8MaxQ = 8;
constexpr int kGroupedVerifyQ4MaxQ = 4;
constexpr int kGroupedVerifyHeads = 6;
constexpr int kGroupedVerifyHeads4 = 4;
constexpr int kGroupedVerifyHeads8 = 8;
constexpr int kGroupedVerifyHeadDim = 256;
constexpr int kGroupedVerifyBlockN = 32;
constexpr int kGroupedVerifyQStride = 264;
constexpr int kGroupedVerifyKVStride = 264;
constexpr int kGroupedVerifyScoreStride = 32;
constexpr int kGroupedVerifyProbStride = 40;
constexpr int kGroupedVerifyThreads = 512;
constexpr int kGroupedVerifyWarps = kGroupedVerifyThreads / kWarpSize;
// PairFast: 4 warps per 16-row M-tile (12 warps/384T for group=6, 8 warps/256T for group=4/8), <= 48 KiB smem -> 2 CTAs/SM.
constexpr int kPairFastWarpsPerMTile = 4;
constexpr int kPairFastMinCtasPerSm = 2;
constexpr int kPairFastMaxSmemBytes = 48 * 1024;
constexpr int kPairFastDTilesPerWarp = (kGroupedVerifyHeadDim / 16) / kPairFastWarpsPerMTile;

template <int HEADS>
struct Page4Geometry {
  static constexpr int kHeads = HEADS;
  static constexpr int kQueries =
      (HEADS == kGroupedVerifyHeads8) ? kGroupedVerifyQ4MaxQ : kGroupedVerifyQ8MaxQ;
  static constexpr int kRows = kQueries * HEADS;
  static constexpr int kMTiles = kRows / 16;
  static constexpr int kQKWarps = kMTiles * (kGroupedVerifyBlockN / 16);
  static constexpr int kOutputTiles = kMTiles * (kGroupedVerifyHeadDim / 16);
  static constexpr int kOutputTilesPerWarp = kOutputTiles / kGroupedVerifyWarps;
  static constexpr int kPairFastWarps = kMTiles * kPairFastWarpsPerMTile;
  static constexpr int kPairFastThreads = kPairFastWarps * kWarpSize;
  static constexpr int kPairFastRowsPerWarp = kRows / kPairFastWarps;
  static constexpr int kPairFastOutputTilesPerWarp = kOutputTiles / kPairFastWarps;
  static_assert(kRows % 16 == 0, "CTA rows must be whole WMMA M-tiles");
  static_assert(kOutputTiles % kGroupedVerifyWarps == 0, "output tiles must divide evenly across warps");
  static_assert(kRows % kPairFastWarps == 0 && kPairFastRowsPerWarp == 4, "PairFast must map 4 rows per warp");
  static_assert(kOutputTiles % kPairFastWarps == 0 && kPairFastOutputTilesPerWarp == kPairFastDTilesPerWarp,
                "PairFast output tiles divide warps evenly");
};

__host__ __device__ __forceinline__ int page4_queries_for_group(int group) {
  return (group == kGroupedVerifyHeads8) ? kGroupedVerifyQ4MaxQ : kGroupedVerifyQ8MaxQ;
}

constexpr int kGroupedSparseQueries = 8;
constexpr int kGroupedSparsePlannerThreads = 512;
constexpr int kGroupedSparseHashCapacity = 8192;
constexpr unsigned long long kGroupedSparseEmptyEntry = 0x00000000ffffffffULL;
constexpr int kGroupedSparseItemsPerThread = kGroupedSparseHashCapacity / kGroupedSparsePlannerThreads;
// 1Cat's selection is 2051 = 512 * 4 + 3 keys per query: 512 selected blocks plus the incomplete tail.
constexpr int kGroupedSparseMaxTopk = 513;
// 1Cat sizes a group's plan as 513 * 8 + 56: seven categories pad by up to seven pages each.
constexpr int kGroupedSparsePlanSlack = 56;
using GroupedSparseSort = cub::BlockRadixSort<unsigned long long, kGroupedSparsePlannerThreads,
                                              kGroupedSparseItemsPerThread, unsigned long long>;
// Hash entries plus logical owners exactly fit Volta's 96 KiB opt-in limit; the sort and scans reuse them.
constexpr size_t kGroupedSparsePlannerSharedMemory =
    kGroupedSparseHashCapacity * (sizeof(unsigned long long) + sizeof(uint32_t));
static_assert(sizeof(GroupedSparseSort::TempStorage) <= kGroupedSparsePlannerSharedMemory,
              "planner sort storage exceeds the hash table");
static_assert(kGroupedSparseQueries * (kGroupedSparseMaxTopk + 1) <= kGroupedSparseHashCapacity,
              "a group's pages fit the hash table");
static_assert(kGroupedSparseQueries == kGroupedVerifyQ8MaxQ, "a planned group is one attention CTA");

template <int HEADS>
struct alignas(256) GroupedVerifySmem {
  static constexpr int kRows = Page4Geometry<HEADS>::kRows;
  union {
    struct {
      alignas(16) __half q[kRows * kGroupedVerifyQStride];
      alignas(16) __half kv[kGroupedVerifyBlockN * kGroupedVerifyKVStride];
      alignas(16) float scores[kRows * kGroupedVerifyScoreStride];
      alignas(16) __half probs[kRows * kGroupedVerifyProbStride];
    } compute;
    alignas(16) float output[kRows * kGroupedVerifyHeadDim];
  } storage;
  alignas(16) float row_max[kRows];
  alignas(16) float row_sum[kRows];
  alignas(16) float row_scale[kRows];
  alignas(16) uint32_t sparse_token_masks[kGroupedVerifyBlockN / 4];
};
static_assert(sizeof(GroupedVerifySmem<kGroupedVerifyHeads>) <= 64 * 1024,
              "packed grouped verifier (group=6) must fit Volta's 64 KiB opt-in budget");
static_assert(sizeof(GroupedVerifySmem<kGroupedVerifyHeads4>) <= 48 * 1024,
              "packed grouped verifier (group=4) must fit Volta's 48 KiB budget");
static_assert(sizeof(GroupedVerifySmem<kGroupedVerifyHeads8>) <= 48 * 1024,
              "packed grouped verifier (group=8) must fit Volta's 48 KiB budget");

template <int HEADS>
struct alignas(128) PairFastSmem {
  static constexpr int kRows = Page4Geometry<HEADS>::kRows;
  union {
    struct {
      alignas(16) __half q[kRows * kGroupedVerifyQStride];
      alignas(16) __half kv[kGroupedVerifyBlockN * kGroupedVerifyKVStride];
      union {
        alignas(16) float scores[kRows * kGroupedVerifyScoreStride];
        alignas(16) __half probs[kRows * kGroupedVerifyProbStride];
      } sp;
    } compute;
    alignas(16) float output[16 * kGroupedVerifyHeadDim];
  } storage;
  alignas(16) float row_max[kRows];
  alignas(16) float row_sum[kRows];
  alignas(16) float row_scale[kRows];
  alignas(16) uint32_t sparse_token_masks[kGroupedVerifyBlockN / 4];
  int total_kv;
  int query_len;
  const int *page_ids;
  const uint32_t *sparse_masks_base;
};
static_assert(sizeof(PairFastSmem<kGroupedVerifyHeads>) <= kPairFastMaxSmemBytes,
              "PairFast384 (group=6) must fit 2 CTAs/SM in 96 KiB Volta smem");
static_assert(sizeof(PairFastSmem<kGroupedVerifyHeads4>) <= kPairFastMaxSmemBytes,
              "PairFast256 (group=4) must fit 2 CTAs/SM in 96 KiB Volta smem");
static_assert(sizeof(PairFastSmem<kGroupedVerifyHeads8>) <= kPairFastMaxSmemBytes,
              "PairFast256 (group=8) must fit 2 CTAs/SM in 96 KiB Volta smem");

// Element strides of the gathered [rows, kv_heads, 256] K and V viewed as [rows / 4, 4, kv_heads, 256] pages.
struct Page4Strides {
  int64_t block;
  int64_t token;
  int64_t head;
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    val += __shfl_down_sync(0xffffffff, val, offset);
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
  }
  return val;
}

// load_xqa_tc_kv_vector for BLOCK_SIZE 4, the strided layout and f16 K/V.
__device__ __forceinline__ uint4 load_xqa_tc_kv_vector(const __half *__restrict__ kv_cache,
                                                       const int *__restrict__ page_ids, const int copy_idx,
                                                       const int panel_d_stride_uint4, const int tile_page_offset,
                                                       const int kv_head_idx, const Page4Strides strides) {
  const int row = copy_idx / panel_d_stride_uint4;
  const int vec_col = copy_idx % panel_d_stride_uint4;
  const int token_offset = tile_page_offset + row;
  const int logical_block = token_offset >> 2;
  const int block_offset = token_offset & 3;
  const int physical_block = page_ids[logical_block];
  const int64_t physical_offset = static_cast<int64_t>(physical_block) * strides.block +
                                  static_cast<int64_t>(block_offset) * strides.token +
                                  static_cast<int64_t>(kv_head_idx) * strides.head;
  const uint4 *cache_vec = reinterpret_cast<const uint4 *>(kv_cache);
  return __ldg(&cache_vec[physical_offset / 8 + vec_col]);
}

__device__ __forceinline__ void load_xqa_tc_kv_panel(__half *__restrict__ shared_kv,
                                                     const __half *__restrict__ kv_cache,
                                                     const int *__restrict__ page_ids, const int valid_kv_tile_rows,
                                                     const int panel_d_stride_uint4, const int kv_smem_stride_uint4,
                                                     const int tile_page_offset, const int kv_head_idx,
                                                     const Page4Strides strides) {
  uint4 *shared_vec = reinterpret_cast<uint4 *>(shared_kv);
  const int copy_count = valid_kv_tile_rows * panel_d_stride_uint4;
  for (int copy_idx = threadIdx.x; copy_idx < copy_count; copy_idx += kGroupedVerifyThreads) {
    const int row = copy_idx / panel_d_stride_uint4;
    const int vec_col = copy_idx % panel_d_stride_uint4;
    shared_vec[row * kv_smem_stride_uint4 + vec_col] = load_xqa_tc_kv_vector(
        kv_cache, page_ids, copy_idx, panel_d_stride_uint4, tile_page_offset, kv_head_idx, strides);
  }
}

template <int QK_WARPS>
__device__ __forceinline__ void grouped_verify_qk(const __half *__restrict__ shared_q,
                                                  const __half *__restrict__ shared_k,
                                                  float *__restrict__ shared_scores, const float qk_scale,
                                                  const int active_m_tiles) {
  const int warp_id = threadIdx.x / kWarpSize;
  if (warp_id >= QK_WARPS) {
    return;
  }

  const int m_tile = warp_id / (kGroupedVerifyBlockN / 16);
  if ((active_m_tiles & (1 << m_tile)) == 0) {
    return;
  }
  const int n_tile = warp_id % (kGroupedVerifyBlockN / 16);
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_fragment;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> k_fragment;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> score_fragment;
  wmma::fill_fragment(score_fragment, 0.0f);

#pragma unroll
  for (int k_offset = 0; k_offset < kGroupedVerifyHeadDim; k_offset += 16) {
    wmma::load_matrix_sync(q_fragment, shared_q + m_tile * 16 * kGroupedVerifyQStride + k_offset,
                           kGroupedVerifyQStride);
    // row-major K [N, D] is col-major K^T [D, N], the B operand of Q @ K^T
    wmma::load_matrix_sync(k_fragment, shared_k + n_tile * 16 * kGroupedVerifyKVStride + k_offset,
                           kGroupedVerifyKVStride);
    wmma::mma_sync(score_fragment, q_fragment, k_fragment, score_fragment);
  }
#pragma unroll
  for (int i = 0; i < score_fragment.num_elements; ++i) {
    score_fragment.x[i] *= qk_scale;
  }
  wmma::store_matrix_sync(shared_scores + m_tile * 16 * kGroupedVerifyScoreStride + n_tile * 16, score_fragment,
                          kGroupedVerifyScoreStride, wmma::mem_row_major);
}

// SM70 accumulator layout: elements 0, 1, 4, 5 sit on this lane's first row, 2, 3, 6, 7 two rows below.
__device__ __forceinline__ void grouped_verify_scale_output_fragment(
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> &fragment, const float *__restrict__ row_scale,
    const int tile_row_start) {
  const int lane = threadIdx.x & 31;
  const int row = (lane & 1) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4;
  const float first_scale = row_scale[tile_row_start + row];
  const float second_scale = row_scale[tile_row_start + row + 2];
  fragment.x[0] *= first_scale;
  fragment.x[1] *= first_scale;
  fragment.x[2] *= second_scale;
  fragment.x[3] *= second_scale;
  fragment.x[4] *= first_scale;
  fragment.x[5] *= first_scale;
  fragment.x[6] *= second_scale;
  fragment.x[7] *= second_scale;
}

// grouped_verify_key_visible<SPARSE_PAGE4>: bit token * 4 + key of the key's page mask.
__device__ __forceinline__ bool grouped_verify_key_visible(const uint32_t *__restrict__ sparse_tile_masks,
                                                           const int token_idx, const int query_len,
                                                           const int kv_idx, const int valid_k_rows,
                                                           const int lane_or_col) {
  const bool row_valid = token_idx < query_len && lane_or_col < valid_k_rows;
  if (!row_valid) {
    return false;
  }
  const uint32_t token_mask = sparse_tile_masks[(kv_idx & (kGroupedVerifyBlockN - 1)) >> 2];
  const int mask_bit = token_idx * 4 + (kv_idx & 3);
  return (token_mask & (1u << mask_bit)) != 0;
}

// flash_attention_grouped_verify_e5m2_partial_kernel<8, false, 4, false, false, false, FP16, true> as
// flash_attention_grouped_sparse_page4 launches it, one CTA per (group, KV head) of grid (groups, kv_heads).
// block_table, sparse_token_masks: [groups, max_num_blocks] from the planner; seq_lens: planned keys per group.
template <int HEADS>
__global__ void __launch_bounds__(kGroupedVerifyThreads, 1)
    grouped_sparse_page4_attention_kernel(const __half *__restrict__ q, const __half *__restrict__ k_cache,
                                          const __half *__restrict__ v_cache, const int *__restrict__ block_table,
                                          const int *__restrict__ seq_lens,
                                          const uint32_t *__restrict__ sparse_token_masks,
                                          __half *__restrict__ partial_out, const int tokens, const int q_heads,
                                          const int max_num_blocks, const Page4Strides kv_strides,
                                          const float qk_scale) {
  using Geo = Page4Geometry<HEADS>;
  constexpr int kQueries = Geo::kQueries;
  constexpr int kRows = Geo::kRows;
  constexpr int kOutputTilesPerWarp = Geo::kOutputTilesPerWarp;
  const int group_idx = blockIdx.x;
  const int kv_head_idx = blockIdx.y;
  const int query_len = min(kQueries, tokens - group_idx * kQueries);
  const int total_kv = seq_lens[group_idx];
  const int head_start = kv_head_idx * HEADS;
  const int tid = threadIdx.x;
  const int warp_id = tid / kWarpSize;
  const int lane_id = tid % kWarpSize;

  extern __shared__ char grouped_verify_smem_raw[];
  GroupedVerifySmem<HEADS> &smem = *reinterpret_cast<GroupedVerifySmem<HEADS> *>(grouped_verify_smem_raw);
  __half *shared_q = smem.storage.compute.q;
  __half *shared_kv = smem.storage.compute.kv;
  float *shared_scores = smem.storage.compute.scores;
  __half *shared_probs = smem.storage.compute.probs;
  const int *page_ids = block_table + static_cast<int64_t>(group_idx) * max_num_blocks;

  constexpr int kVecsPerRow = kGroupedVerifyHeadDim / 8;
  constexpr int kSharedQVecsPerRow = kGroupedVerifyQStride / 8;
  const uint4 *q_vec = reinterpret_cast<const uint4 *>(q);
  uint4 *shared_q_vec = reinterpret_cast<uint4 *>(shared_q);
  for (int idx = tid; idx < kRows * kVecsPerRow; idx += kGroupedVerifyThreads) {
    const int row = idx / kVecsPerRow;
    const int vec_col = idx % kVecsPerRow;
    const int token_idx = row / HEADS;
    const int local_head = row % HEADS;
    const int head_idx = head_start + local_head;
    if (token_idx < query_len) {
      const int64_t query_row = static_cast<int64_t>(group_idx) * kQueries + token_idx;
      shared_q_vec[row * kSharedQVecsPerRow + vec_col] =
          __ldg(q_vec + (query_row * q_heads + head_idx) * kVecsPerRow + vec_col);
    } else {
      shared_q_vec[row * kSharedQVecsPerRow + vec_col] = make_uint4(0, 0, 0, 0);
    }
  }
  if (tid < kRows) {
    smem.row_max[tid] = kXQANegInf;
    smem.row_sum[tid] = 0.0f;
    smem.row_scale[tid] = 1.0f;
  }
  __syncthreads();

  constexpr int kPanelStrideVec = kGroupedVerifyHeadDim / 8;
  constexpr int kSharedStrideVec = kGroupedVerifyKVStride / 8;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> output_fragments[kOutputTilesPerWarp];
#pragma unroll
  for (int fragment_idx = 0; fragment_idx < kOutputTilesPerWarp; ++fragment_idx) {
    wmma::fill_fragment(output_fragments[fragment_idx], 0.0f);
  }

  for (int tile_start = 0; tile_start < total_kv; tile_start += kGroupedVerifyBlockN) {
    const int valid_k_rows = min(kGroupedVerifyBlockN, total_kv - tile_start);
    const int valid_sparse_pages = (valid_k_rows + 3) / 4;
    if (tid < kGroupedVerifyBlockN / 4) {
      smem.sparse_token_masks[tid] =
          tid < valid_sparse_pages
              ? __ldg(sparse_token_masks + static_cast<int64_t>(group_idx) * max_num_blocks + (tile_start >> 2) + tid)
              : 0;
    }
    load_xqa_tc_kv_panel(shared_kv, k_cache, page_ids, valid_k_rows, kPanelStrideVec, kSharedStrideVec, tile_start,
                         kv_head_idx, kv_strides);
    for (int idx = tid + valid_k_rows * kSharedStrideVec; idx < kGroupedVerifyBlockN * kSharedStrideVec;
         idx += kGroupedVerifyThreads) {
      reinterpret_cast<uint4 *>(shared_kv)[idx] = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    // W12: zero K rows no query attends; their scores are masked anyway, this keeps NaN out of the panel.
    for (int idx = tid; idx < valid_k_rows * kSharedStrideVec; idx += kGroupedVerifyThreads) {
      const int row = idx / kSharedStrideVec;
      const uint32_t token_mask = smem.sparse_token_masks[row >> 2];
      if ((token_mask & (0x11111111u << (row & 3))) == 0) {
        reinterpret_cast<uint4 *>(shared_kv)[idx] = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    // The planner keeps a tile within one category, so only the m-tiles of its queries do work.
    uint32_t active_query_nibbles = 0;
#pragma unroll
    for (int page = 0; page < kGroupedVerifyBlockN / 4; ++page) {
      active_query_nibbles |= smem.sparse_token_masks[page];
    }
    int active_m_tiles = 0;
#pragma unroll
    for (int token = 0; token < kQueries; ++token) {
      if ((active_query_nibbles & (0xFu << (token * 4))) != 0) {
        const int first_row = token * HEADS;
        const int last_row = first_row + HEADS - 1;
        active_m_tiles |= 1 << (first_row / 16);
        active_m_tiles |= 1 << (last_row / 16);
      }
    }
    grouped_verify_qk<Geo::kQKWarps>(shared_q, shared_kv, shared_scores, qk_scale, active_m_tiles);
    __syncthreads();

#pragma unroll
    for (int row = warp_id; row < kRows; row += kGroupedVerifyWarps) {
      const int token_idx = row / HEADS;
      const int kv_idx = tile_start + lane_id;
      const bool visible =
          grouped_verify_key_visible(smem.sparse_token_masks, token_idx, query_len, kv_idx, valid_k_rows, lane_id);
      const float score = visible ? shared_scores[row * kGroupedVerifyScoreStride + lane_id] : kXQANegInf;
      const float tile_max_lane = warp_reduce_max(score);
      const float tile_max = __shfl_sync(0xffffffffu, tile_max_lane, 0);
      const float old_max = smem.row_max[row];
      const float new_max = fmaxf(old_max, tile_max);
      const float probability = visible ? __expf(fmaxf(score - new_max, -80.0f)) : 0.0f;
      const float tile_sum_lane = warp_reduce_sum(probability);
      const float tile_sum = __shfl_sync(0xffffffffu, tile_sum_lane, 0);
      const float exp_diff = tile_sum > 0.0f ? __expf(fmaxf(old_max - new_max, -80.0f)) : 1.0f;
      shared_probs[row * kGroupedVerifyProbStride + lane_id] = __float2half_rn(probability);
      // shuffles do not order memory: every lane's state reads finish before lane 0 overwrites the max
      __syncwarp();
      if (lane_id == 0) {
        if (tile_sum > 0.0f) {
          smem.row_sum[row] = smem.row_sum[row] * exp_diff + tile_sum;
          smem.row_max[row] = new_max;
        }
        smem.row_scale[row] = exp_diff;
      }
    }
    __syncthreads();
#pragma unroll
    for (int fragment_idx = 0; fragment_idx < kOutputTilesPerWarp; ++fragment_idx) {
      const int output_tile = warp_id + fragment_idx * kGroupedVerifyWarps;
      const int m_tile = output_tile / (kGroupedVerifyHeadDim / 16);
      grouped_verify_scale_output_fragment(output_fragments[fragment_idx], smem.row_scale, m_tile * 16);
    }

    load_xqa_tc_kv_panel(shared_kv, v_cache, page_ids, valid_k_rows, kPanelStrideVec, kSharedStrideVec, tile_start,
                         kv_head_idx, kv_strides);
    for (int idx = tid + valid_k_rows * kSharedStrideVec; idx < kGroupedVerifyBlockN * kSharedStrideVec;
         idx += kGroupedVerifyThreads) {
      reinterpret_cast<uint4 *>(shared_kv)[idx] = make_uint4(0, 0, 0, 0);
    }
    // W12: P = 0 does not cancel a NaN V row in the MMA, so unattended rows are zeroed once the load has landed.
    __syncthreads();
    for (int idx = tid; idx < valid_k_rows * kSharedStrideVec; idx += kGroupedVerifyThreads) {
      const int row = idx / kSharedStrideVec;
      const uint32_t token_mask = smem.sparse_token_masks[row >> 2];
      if ((token_mask & (0x11111111u << (row & 3))) == 0) {
        reinterpret_cast<uint4 *>(shared_kv)[idx] = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

#pragma unroll
    for (int fragment_idx = 0; fragment_idx < kOutputTilesPerWarp; ++fragment_idx) {
      const int output_tile = warp_id + fragment_idx * kGroupedVerifyWarps;
      const int m_tile = output_tile / (kGroupedVerifyHeadDim / 16);
      const int d_tile = output_tile % (kGroupedVerifyHeadDim / 16);
      if ((active_m_tiles & (1 << m_tile)) == 0) {
        continue;
      }
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> probability_fragment;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> value_fragment;
#pragma unroll
      for (int k_offset = 0; k_offset < kGroupedVerifyBlockN; k_offset += 16) {
        wmma::load_matrix_sync(probability_fragment,
                               shared_probs + m_tile * 16 * kGroupedVerifyProbStride + k_offset,
                               kGroupedVerifyProbStride);
        wmma::load_matrix_sync(value_fragment, shared_kv + k_offset * kGroupedVerifyKVStride + d_tile * 16,
                               kGroupedVerifyKVStride);
        wmma::mma_sync(output_fragments[fragment_idx], probability_fragment, value_fragment,
                       output_fragments[fragment_idx]);
      }
    }
    __syncthreads();
  }

  // The compute buffers are dead: reuse them for the f32 output, then normalize and write the real rows.
  __syncthreads();
  float *shared_output = smem.storage.output;
#pragma unroll
  for (int fragment_idx = 0; fragment_idx < kOutputTilesPerWarp; ++fragment_idx) {
    const int output_tile = warp_id + fragment_idx * kGroupedVerifyWarps;
    const int m_tile = output_tile / (kGroupedVerifyHeadDim / 16);
    const int d_tile = output_tile % (kGroupedVerifyHeadDim / 16);
    wmma::store_matrix_sync(shared_output + m_tile * 16 * kGroupedVerifyHeadDim + d_tile * 16,
                            output_fragments[fragment_idx], kGroupedVerifyHeadDim, wmma::mem_row_major);
  }
  __syncthreads();

  for (int idx = tid; idx < kRows * kGroupedVerifyHeadDim; idx += kGroupedVerifyThreads) {
    const int row = idx / kGroupedVerifyHeadDim;
    const int d = idx % kGroupedVerifyHeadDim;
    const int token_idx = row / HEADS;
    const int local_head = row % HEADS;
    const int head_idx = head_start + local_head;
    if (token_idx < query_len) {
      const float sum = smem.row_sum[row];
      const float scale = sum > 0.0f ? 1.0f / sum : 0.0f;
      const int64_t global_token_idx = static_cast<int64_t>(group_idx) * kQueries + token_idx;
      const int64_t output_idx = (global_token_idx * q_heads + head_idx) * kGroupedVerifyHeadDim + d;
      partial_out[output_idx] = __float2half_rn(shared_output[idx] * scale);
    }
  }
}

template <int QK_WARPS>
__device__ __forceinline__ void pairfast_qk(const __half *__restrict__ shared_q,
                                            const __half *__restrict__ shared_k,
                                            float *__restrict__ shared_scores, const float qk_scale,
                                            const int active_m_tiles) {
  const int warp_id = threadIdx.x / kWarpSize;
  if (warp_id >= QK_WARPS) {
    return;
  }
  const int m_tile = warp_id / (kGroupedVerifyBlockN / 16);
  if ((active_m_tiles & (1 << m_tile)) == 0) {
    return;
  }
  const int n_tile = warp_id % (kGroupedVerifyBlockN / 16);
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_fragment;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> k_fragment;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> score_fragment;
  wmma::fill_fragment(score_fragment, 0.0f);

#pragma unroll 1
  for (int k_offset = 0; k_offset < kGroupedVerifyHeadDim; k_offset += 16) {
    wmma::load_matrix_sync(q_fragment, shared_q + m_tile * 16 * kGroupedVerifyQStride + k_offset,
                           kGroupedVerifyQStride);
    wmma::load_matrix_sync(k_fragment, shared_k + n_tile * 16 * kGroupedVerifyKVStride + k_offset,
                           kGroupedVerifyKVStride);
    wmma::mma_sync(score_fragment, q_fragment, k_fragment, score_fragment);
  }
#pragma unroll
  for (int i = 0; i < score_fragment.num_elements; ++i) {
    score_fragment.x[i] *= qk_scale;
  }
  wmma::store_matrix_sync(shared_scores + m_tile * 16 * kGroupedVerifyScoreStride + n_tile * 16, score_fragment,
                          kGroupedVerifyScoreStride, wmma::mem_row_major);
}

template <int THREADS>
__device__ __forceinline__ void load_pairfast_i8g64_panel(
    __half *__restrict__ shared_kv, const void *__restrict__ kv_cache, const int *__restrict__ kv_page_table,
    const int *__restrict__ page_ids, const uint32_t *__restrict__ sparse_masks, const int valid_kv_tile_rows,
    const int tile_page_offset, const int kv_head_idx, const int kv_heads) {
  constexpr int kPanelStrideVec = kGroupedVerifyHeadDim / 8;
  constexpr int kSharedStrideVec = kGroupedVerifyKVStride / 8;
  uint4 *shared_vec = reinterpret_cast<uint4 *>(shared_kv);
  const int total_vecs = kGroupedVerifyBlockN * kPanelStrideVec;
  const __half2 bias = mistralrs_qsa_i8g64::as_half2(mistralrs_qsa_i8g64::I8_BIAS_HALF2);
#pragma unroll 1
  for (int copy_idx = threadIdx.x; copy_idx < total_vecs; copy_idx += THREADS) {
    const int row = copy_idx / kPanelStrideVec;
    const int vec_col = copy_idx % kPanelStrideVec;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (row < valid_kv_tile_rows) {
      const uint32_t token_mask = sparse_masks[row >> 2];
      if ((token_mask & (0x11111111u << (row & 3))) != 0u) {
        const int token_offset = tile_page_offset + row;
        const int compressed_block = page_ids[token_offset >> 2];
        const int token = compressed_block * kPageKeys + (token_offset & 3);
        const int phys_page = __ldg(kv_page_table + token / mistralrs_qsa_i8g64::BLOCK_SIZE);
        const int slot = token % mistralrs_qsa_i8g64::BLOCK_SIZE;
        const uint8_t *packed =
            mistralrs_qsa_i8g64::row(kv_cache, static_cast<size_t>(phys_page) * kv_heads + kv_head_idx, slot);
        const mistralrs_qsa_i8g64::RawVec raw = mistralrs_qsa_i8g64::load_raw(packed, vec_col * 8);
        const __half2 sc = __half2half2(raw.scale);
        const uint32_t ux = raw.qw.x ^ mistralrs_qsa_i8g64::I8_SIGN_FLIP;
        val.x = mistralrs_qsa_i8g64::as_u32(__hmul2(
            __hsub2(mistralrs_qsa_i8g64::as_half2(
                        __byte_perm(ux, mistralrs_qsa_i8g64::I8_EXPONENT_BYTES, mistralrs_qsa_i8g64::I8_PERM_LO)),
                    bias),
            sc));
        val.y = mistralrs_qsa_i8g64::as_u32(__hmul2(
            __hsub2(mistralrs_qsa_i8g64::as_half2(
                        __byte_perm(ux, mistralrs_qsa_i8g64::I8_EXPONENT_BYTES, mistralrs_qsa_i8g64::I8_PERM_HI)),
                    bias),
            sc));
        const uint32_t uy = raw.qw.y ^ mistralrs_qsa_i8g64::I8_SIGN_FLIP;
        val.z = mistralrs_qsa_i8g64::as_u32(__hmul2(
            __hsub2(mistralrs_qsa_i8g64::as_half2(
                        __byte_perm(uy, mistralrs_qsa_i8g64::I8_EXPONENT_BYTES, mistralrs_qsa_i8g64::I8_PERM_LO)),
                    bias),
            sc));
        val.w = mistralrs_qsa_i8g64::as_u32(__hmul2(
            __hsub2(mistralrs_qsa_i8g64::as_half2(
                        __byte_perm(uy, mistralrs_qsa_i8g64::I8_EXPONENT_BYTES, mistralrs_qsa_i8g64::I8_PERM_HI)),
                    bias),
            sc));
      }
    }
    shared_vec[row * kSharedStrideVec + vec_col] = val;
  }
}

// PairFast: 2 CTAs/SM, register-direct I8G64 (__byte_perm) QSA prefill without dequant scratch, optional LSE out.
template <int HEADS>
__global__ void __launch_bounds__(Page4Geometry<HEADS>::kPairFastThreads, kPairFastMinCtasPerSm)
    qsa_page4_pairfast384_i8g64_kernel(const __half *__restrict__ q, const void *__restrict__ k_cache,
                                       const void *__restrict__ v_cache, const int *__restrict__ kv_page_table,
                                       const int *__restrict__ block_table, const int *__restrict__ seq_lens,
                                       const uint32_t *__restrict__ sparse_token_masks,
                                       __half *__restrict__ partial_out, float *__restrict__ lse_out,
                                       const int tokens, const int q_heads, const int kv_heads,
                                       const int max_num_blocks, const float qk_scale) {
  using Geo = Page4Geometry<HEADS>;
  constexpr int kQueries = Geo::kQueries;
  constexpr int kRows = Geo::kRows;
  constexpr int kPairFastWarps = Geo::kPairFastWarps;
  constexpr int kPairFastThreads = Geo::kPairFastThreads;
  constexpr int kPairFastOutputTilesPerWarp = Geo::kPairFastOutputTilesPerWarp;
  extern __shared__ char smem_raw[];
  PairFastSmem<HEADS> &smem = *reinterpret_cast<PairFastSmem<HEADS> *>(smem_raw);
  const int tid = threadIdx.x;
  const int warp_id = tid / kWarpSize;
  const int lane_id = tid % kWarpSize;

  {
    const int group_idx = blockIdx.x;
    const int query_len = min(kQueries, tokens - group_idx * kQueries);
    const int head_start = blockIdx.y * HEADS;
    constexpr int kVecsPerRow = kGroupedVerifyHeadDim / 8;
    constexpr int kSharedQVecsPerRow = kGroupedVerifyQStride / 8;
    const uint4 *q_vec = reinterpret_cast<const uint4 *>(q);
    uint4 *shared_q_vec = reinterpret_cast<uint4 *>(smem.storage.compute.q);
    for (int idx = tid; idx < kRows * kVecsPerRow; idx += kPairFastThreads) {
      const int row = idx / kVecsPerRow;
      const int vec_col = idx % kVecsPerRow;
      const int token_idx = row / HEADS;
      const int local_head = row % HEADS;
      const int head_idx = head_start + local_head;
      if (token_idx < query_len) {
        const int64_t query_row = static_cast<int64_t>(group_idx) * kQueries + token_idx;
        shared_q_vec[row * kSharedQVecsPerRow + vec_col] =
            __ldg(q_vec + (query_row * q_heads + head_idx) * kVecsPerRow + vec_col);
      } else {
        shared_q_vec[row * kSharedQVecsPerRow + vec_col] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  if (tid < kRows) {
    smem.row_max[tid] = kXQANegInf;
    smem.row_sum[tid] = 0.0f;
    smem.row_scale[tid] = 1.0f;
  }
  if (tid == 0) {
    const int group_idx = static_cast<int>(blockIdx.x);
    const int64_t group_off = static_cast<int64_t>(group_idx) * max_num_blocks;
    smem.total_kv = seq_lens[group_idx];
    smem.query_len = min(kQueries, tokens - group_idx * kQueries);
    smem.page_ids = block_table + group_off;
    smem.sparse_masks_base = sparse_token_masks + group_off;
  }
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> output_fragments[kPairFastOutputTilesPerWarp];
#pragma unroll
  for (int f = 0; f < kPairFastOutputTilesPerWarp; ++f) {
    wmma::fill_fragment(output_fragments[f], 0.0f);
  }

  for (int tile_start = 0; tile_start < smem.total_kv; tile_start += kGroupedVerifyBlockN) {
    const int valid_k_rows = min(kGroupedVerifyBlockN, smem.total_kv - tile_start);
    const int valid_sparse_pages = (valid_k_rows + 3) / 4;
    if (tid < kGroupedVerifyBlockN / 4) {
      smem.sparse_token_masks[tid] =
          tid < valid_sparse_pages ? __ldg(smem.sparse_masks_base + (tile_start >> 2) + tid) : 0u;
    }
    __syncthreads();

    load_pairfast_i8g64_panel<kPairFastThreads>(smem.storage.compute.kv, k_cache, kv_page_table, smem.page_ids,
                                                smem.sparse_token_masks, valid_k_rows, tile_start, blockIdx.y,
                                                kv_heads);
    __syncthreads();

    uint32_t active_query_nibbles = 0u;
#pragma unroll
    for (int page = 0; page < kGroupedVerifyBlockN / 4; ++page) {
      active_query_nibbles |= smem.sparse_token_masks[page];
    }
    int active_m_tiles = 0;
#pragma unroll
    for (int token = 0; token < kQueries; ++token) {
      if ((active_query_nibbles & (0xFu << (token * 4))) != 0u) {
        const int first_row = token * HEADS;
        const int last_row = first_row + HEADS - 1;
        active_m_tiles |= 1 << (first_row / 16);
        active_m_tiles |= 1 << (last_row / 16);
      }
    }
    pairfast_qk<Geo::kQKWarps>(smem.storage.compute.q, smem.storage.compute.kv, smem.storage.compute.sp.scores,
                               qk_scale, active_m_tiles);
    __syncthreads();

    const int query_len = smem.query_len;
    auto do_softmax_row = [&](int row) -> __half {
      const int token_idx = row / HEADS;
      const int kv_idx = tile_start + lane_id;
      const bool visible =
          grouped_verify_key_visible(smem.sparse_token_masks, token_idx, query_len, kv_idx, valid_k_rows, lane_id);
      const float score = visible ? smem.storage.compute.sp.scores[row * kGroupedVerifyScoreStride + lane_id] : kXQANegInf;
      const float tile_max = __shfl_sync(0xffffffffu, warp_reduce_max(score), 0);
      const float old_max = smem.row_max[row];
      const float new_max = fmaxf(old_max, tile_max);
      const float probability = visible ? __expf(fmaxf(score - new_max, -80.0f)) : 0.0f;
      const float tile_sum = __shfl_sync(0xffffffffu, warp_reduce_sum(probability), 0);
      const float exp_diff = tile_sum > 0.0f ? __expf(fmaxf(old_max - new_max, -80.0f)) : 1.0f;
      __syncwarp();
      if (lane_id == 0) {
        if (tile_sum > 0.0f) {
          smem.row_sum[row] = smem.row_sum[row] * exp_diff + tile_sum;
          smem.row_max[row] = new_max;
        }
        smem.row_scale[row] = exp_diff;
      }
      return __float2half_rn(probability);
    };
    const __half2 p01 = __halves2half2(do_softmax_row(warp_id), do_softmax_row(warp_id + kPairFastWarps));
    const __half2 p23 =
        __halves2half2(do_softmax_row(warp_id + 2 * kPairFastWarps), do_softmax_row(warp_id + 3 * kPairFastWarps));
    __syncthreads();
    smem.storage.compute.sp.probs[warp_id * kGroupedVerifyProbStride + lane_id] = __low2half(p01);
    smem.storage.compute.sp.probs[(warp_id + kPairFastWarps) * kGroupedVerifyProbStride + lane_id] = __high2half(p01);
    smem.storage.compute.sp.probs[(warp_id + 2 * kPairFastWarps) * kGroupedVerifyProbStride + lane_id] =
        __low2half(p23);
    smem.storage.compute.sp.probs[(warp_id + 3 * kPairFastWarps) * kGroupedVerifyProbStride + lane_id] =
        __high2half(p23);

    const int out_m_tile = warp_id / kPairFastWarpsPerMTile;
#pragma unroll
    for (int f = 0; f < kPairFastOutputTilesPerWarp; ++f) {
      grouped_verify_scale_output_fragment(output_fragments[f], smem.row_scale, out_m_tile * 16);
    }

    load_pairfast_i8g64_panel<kPairFastThreads>(smem.storage.compute.kv, v_cache, kv_page_table, smem.page_ids,
                                                smem.sparse_token_masks, valid_k_rows, tile_start, blockIdx.y,
                                                kv_heads);
    __syncthreads();

    if ((active_m_tiles & (1 << out_m_tile)) != 0) {
      const int out_d_base = (warp_id % kPairFastWarpsPerMTile) * kPairFastDTilesPerWarp;
#pragma unroll 1
      for (int k_offset = 0; k_offset < kGroupedVerifyBlockN; k_offset += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> probability_fragment;
        wmma::load_matrix_sync(probability_fragment,
                               smem.storage.compute.sp.probs + out_m_tile * 16 * kGroupedVerifyProbStride + k_offset,
                               kGroupedVerifyProbStride);
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> value_fragment;
#pragma unroll
        for (int f = 0; f < kPairFastOutputTilesPerWarp; ++f) {
          const int d_tile = out_d_base + f;
          wmma::load_matrix_sync(value_fragment,
                                 smem.storage.compute.kv + k_offset * kGroupedVerifyKVStride + d_tile * 16,
                                 kGroupedVerifyKVStride);
          wmma::mma_sync(output_fragments[f], probability_fragment, value_fragment, output_fragments[f]);
        }
      }
    }
    __syncthreads();
  }

  const int out_m_tile = warp_id / kPairFastWarpsPerMTile;
  const int out_d_base = (warp_id % kPairFastWarpsPerMTile) * kPairFastDTilesPerWarp;
  const int group_idx = blockIdx.x;
  const int query_len = min(kQueries, tokens - group_idx * kQueries);
  const int head_start = blockIdx.y * HEADS;
  float *shared_output = smem.storage.output;
#pragma unroll
  for (int m_tile = 0; m_tile < Geo::kMTiles; ++m_tile) {
    __syncthreads();
    if (out_m_tile == m_tile) {
#pragma unroll
      for (int f = 0; f < kPairFastOutputTilesPerWarp; ++f) {
        const int d_tile = out_d_base + f;
        wmma::store_matrix_sync(shared_output + d_tile * 16, output_fragments[f], kGroupedVerifyHeadDim,
                                wmma::mem_row_major);
      }
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * kGroupedVerifyHeadDim; idx += kPairFastThreads) {
      const int local_row = idx / kGroupedVerifyHeadDim;
      const int d = idx % kGroupedVerifyHeadDim;
      const int row = m_tile * 16 + local_row;
      const int token_idx = row / HEADS;
      const int local_head = row % HEADS;
      const int head_idx = head_start + local_head;
      if (token_idx < query_len) {
        const float sum = smem.row_sum[row];
        const float scale = sum > 0.0f ? 1.0f / sum : 0.0f;
        const int64_t global_token_idx = static_cast<int64_t>(group_idx) * kQueries + token_idx;
        const int64_t out_row_idx = global_token_idx * q_heads + head_idx;
        partial_out[out_row_idx * kGroupedVerifyHeadDim + d] = __float2half_rn(shared_output[idx] * scale);
        if (lse_out != nullptr && d == 0) {
          lse_out[out_row_idx * 2] = smem.row_max[row];
          lse_out[out_row_idx * 2 + 1] = sum;
        }
      }
    }
  }
}

__device__ __forceinline__ void grouped_sparse_hash_insert(unsigned long long *__restrict__ hash_table,
                                                           uint32_t *__restrict__ logical_owners,
                                                           const int physical_microblock, const uint32_t token_mask,
                                                           const int query, const int logical_token) {
  if (physical_microblock < 0 || token_mask == 0) {
    return;
  }
  int slot = (static_cast<uint32_t>(physical_microblock) * 2654435761u) & (kGroupedSparseHashCapacity - 1);
  const unsigned long long desired =
      (static_cast<unsigned long long>(token_mask) << 32) | static_cast<uint32_t>(physical_microblock);
#pragma unroll 1
  for (int probe = 0; probe < kGroupedSparseHashCapacity; ++probe) {
    const unsigned long long old = atomicCAS(hash_table + slot, kGroupedSparseEmptyEntry, desired);
    if (old == kGroupedSparseEmptyEntry || static_cast<uint32_t>(old) == static_cast<uint32_t>(physical_microblock)) {
      atomicOr(hash_table + slot, static_cast<unsigned long long>(token_mask) << 32);
      // The first contributing query owns a shared page, whatever the insertion order or hash collisions.
      const uint32_t owner = (static_cast<uint32_t>(query) << 29) | (static_cast<uint32_t>(logical_token) >> 2);
      atomicMin(logical_owners + slot, owner);
      return;
    }
    slot = (slot + 1) & (kGroupedSparseHashCapacity - 1);
  }
}

template <int HEADS>
__device__ __forceinline__ int grouped_sparse_active_m_tiles(const uint32_t token_mask) {
  constexpr int kQueries = Page4Geometry<HEADS>::kQueries;
  int active_m_tiles = 0;
#pragma unroll
  for (int query = 0; query < kQueries; ++query) {
    if ((token_mask & (0xFu << (query * 4))) != 0) {
      const int first_row = query * HEADS;
      const int last_row = first_row + HEADS - 1;
      active_m_tiles |= 1 << (first_row / 16);
      active_m_tiles |= 1 << (last_row / 16);
    }
  }
  return active_m_tiles;
}

// grid (groups), kGroupedSparsePlannerThreads threads, kGroupedSparsePlannerSharedMemory dynamic shared memory.
// Row t of `selected` holds n_selected[t] blocks for the query at sequence_length - tokens + t; K and V arrive
// gathered in logical order, so a page's physical microblock is its logical block.
template <int HEADS>
__global__ void __launch_bounds__(kGroupedSparsePlannerThreads, 1)
    grouped_sparse_page4_plan_kernel(const int *__restrict__ selected, const int *__restrict__ n_selected,
                                     int *__restrict__ output_blocks, uint32_t *__restrict__ output_masks,
                                     int *__restrict__ output_seq_lens, const int tokens, const int sequence_length,
                                     const int selection_width, const int output_width, const int dcp_parity) {
  constexpr int kQueries = Page4Geometry<HEADS>::kQueries;
  const int group_idx = blockIdx.x;
  const int tid = threadIdx.x;
  extern __shared__ unsigned long long hash_table[];
  auto *logical_owners = reinterpret_cast<uint32_t *>(hash_table + kGroupedSparseHashCapacity);
  for (int slot = tid; slot < kGroupedSparseHashCapacity; slot += kGroupedSparsePlannerThreads) {
    hash_table[slot] = kGroupedSparseEmptyEntry;
    logical_owners[slot] = UINT_MAX;
  }
  __syncthreads();

  for (int selected_page = tid; selected_page < selection_width; selected_page += kGroupedSparsePlannerThreads) {
#pragma unroll
    for (int query = 0; query < kQueries; ++query) {
      const int row = group_idx * kQueries + query;
      if (row >= tokens) {
        continue;
      }
      const int visible_tokens = sequence_length - tokens + row + 1;
      const int row_complete_page4_count = min(visible_tokens / 4, __ldg(n_selected + row));
      if (selected_page >= row_complete_page4_count) {
        continue;
      }
      const int blk = __ldg(selected + static_cast<int64_t>(row) * selection_width + selected_page);
      if (dcp_parity >= 0 && (blk & 1) != dcp_parity) {
        continue;
      }
      const int first_token = blk * 4;
      grouped_sparse_hash_insert(hash_table, logical_owners, blk, 0xFu << (query * 4), query, first_token);
    }
  }
  if (tid < kQueries) {
    const int query = tid;
    const int row = group_idx * kQueries + query;
    if (row < tokens) {
      const int visible_tokens = sequence_length - tokens + row + 1;
      const int tail_count = visible_tokens & 3;
      const int expected_tail_token = (visible_tokens / 4) * 4;
      const int tail_blk = expected_tail_token >> 2;
      if (tail_count > 0 && (dcp_parity < 0 || (tail_blk & 1) == dcp_parity)) {
        const uint32_t tail_mask = ((1u << tail_count) - 1) << (query * 4);
        grouped_sparse_hash_insert(hash_table, logical_owners, tail_blk, tail_mask, query, expected_tail_token);
      }
    }
  }
  __syncthreads();

  // Hash slots never decide the reduction order: category first keeps tiles packed, the logical owner orders each.
  unsigned long long entries[kGroupedSparseItemsPerThread];
  unsigned long long sort_keys[kGroupedSparseItemsPerThread];
#pragma unroll
  for (int item = 0; item < kGroupedSparseItemsPerThread; ++item) {
    const int slot = tid * kGroupedSparseItemsPerThread + item;
    const unsigned long long entry = hash_table[slot];
    entries[item] = entry;
    const int category = grouped_sparse_active_m_tiles<HEADS>(static_cast<uint32_t>(entry >> 32));
    sort_keys[item] = static_cast<uint32_t>(entry) == 0xffffffffu
                          ? ULLONG_MAX
                          : (static_cast<unsigned long long>(category) << 32) | logical_owners[slot];
  }
  __syncthreads();
  auto &sort_storage = *reinterpret_cast<GroupedSparseSort::TempStorage *>(hash_table);
  // three category bits, 32 owner bits, and one bit that sorts empty slots last
  GroupedSparseSort(sort_storage).Sort(sort_keys, entries, 0, 36);
  __syncthreads();
#pragma unroll
  for (int item = 0; item < kGroupedSparseItemsPerThread; ++item) {
    hash_table[tid * kGroupedSparseItemsPerThread + item] = entries[item];
  }
  auto *category_counts = reinterpret_cast<int *>(logical_owners);
  int *category_offsets = category_counts + 8;
  int *category_cursors = category_offsets + 8;
  int *warp_category_prefix = category_cursors + 8;
  __syncthreads();

  if (tid < 8) {
    category_counts[tid] = 0;
    category_offsets[tid] = 0;
    category_cursors[tid] = 0;
  }
  __syncthreads();
  for (int slot = tid; slot < kGroupedSparseHashCapacity; slot += kGroupedSparsePlannerThreads) {
    const unsigned long long entry = hash_table[slot];
    if (static_cast<uint32_t>(entry) != 0xffffffffu) {
      const int category = grouped_sparse_active_m_tiles<HEADS>(static_cast<uint32_t>(entry >> 32));
      atomicAdd(category_counts + category, 1);
    }
  }
  __syncthreads();
  if (tid == 0) {
    int padded_offset = 0;
#pragma unroll
    for (int category = 1; category < 8; ++category) {
      category_offsets[category] = padded_offset;
      padded_offset += (category_counts[category] + 7) & ~7;
    }
    category_offsets[0] = padded_offset;
  }
  __syncthreads();
  constexpr int kPlannerWarps = kGroupedSparsePlannerThreads / kWarpSize;
  const int lane = tid & (kWarpSize - 1);
  const int warp = tid / kWarpSize;
  for (int chunk_start = 0; chunk_start < kGroupedSparseHashCapacity; chunk_start += kGroupedSparsePlannerThreads) {
    const unsigned long long entry = hash_table[chunk_start + tid];
    const uint32_t physical_microblock = static_cast<uint32_t>(entry);
    int category = 0;
    if (physical_microblock != 0xffffffffu) {
      const uint32_t token_mask = static_cast<uint32_t>(entry >> 32);
      category = grouped_sparse_active_m_tiles<HEADS>(token_mask);
    }
    unsigned category_lanes = 0;
#pragma unroll
    for (int scan_category = 1; scan_category < 8; ++scan_category) {
      const unsigned lanes = __ballot_sync(0xffffffffu, category == scan_category);
      if (category == scan_category) {
        category_lanes = lanes;
      }
      if (lane == 0) {
        warp_category_prefix[warp * 8 + scan_category] = __popc(lanes);
      }
    }
    __syncthreads();
    if (tid > 0 && tid < 8) {
      int prefix = category_cursors[tid];
#pragma unroll
      for (int scan_warp = 0; scan_warp < kPlannerWarps; ++scan_warp) {
        const int count = warp_category_prefix[scan_warp * 8 + tid];
        warp_category_prefix[scan_warp * 8 + tid] = prefix;
        prefix += count;
      }
      category_cursors[tid] = prefix;
    }
    __syncthreads();
    if (category != 0) {
      const int category_rank = warp_category_prefix[warp * 8 + category] + __popc(category_lanes & ((1u << lane) - 1));
      const int output_idx = category_offsets[category] + category_rank;
      if (output_idx < output_width) {
        output_blocks[static_cast<int64_t>(group_idx) * output_width + output_idx] =
            static_cast<int>(physical_microblock);
        output_masks[static_cast<int64_t>(group_idx) * output_width + output_idx] = static_cast<uint32_t>(entry >> 32);
      }
    }
    __syncthreads();
  }
  __syncthreads();
  if (tid > 0 && tid < 8) {
    const int category = tid;
    const int padded_count = (category_counts[category] + 7) & ~7;
    for (int local_idx = category_counts[category]; local_idx < padded_count; ++local_idx) {
      const int output_idx = category_offsets[category] + local_idx;
      if (output_idx < output_width) {
        output_blocks[static_cast<int64_t>(group_idx) * output_width + output_idx] = 0;
        output_masks[static_cast<int64_t>(group_idx) * output_width + output_idx] = 0;
      }
    }
  }
  if (tid == 0) {
    output_seq_lens[group_idx] = min(category_offsets[0], output_width) * 4;
  }
}

}  // namespace

// Mirrors `ffi::Plan` in src/v100/qsa_page4.rs field for field.
struct MistralrsV100QsaPage4Plan {
  const int32_t *selected;
  const int32_t *n_selected;
  int32_t *pages;
  uint32_t *token_masks;
  int32_t *seq_lens;
  int32_t tokens;
  int32_t kv_len;
  int32_t topk;
  int32_t width;
};

// Mirrors `ffi::Attention` in src/v100/qsa_page4.rs field for field.
struct MistralrsV100QsaPage4Attention {
  const void *q;
  const void *k;
  const void *v;
  const int32_t *pages;
  const uint32_t *token_masks;
  const int32_t *seq_lens;
  void *out;
  int32_t width;
  int32_t tokens;
  int32_t kv_heads;
  float scale;
};

struct MistralrsV100QsaPage4PairFastI8Args {
  const void *q;
  const void *k_i8;
  const void *v_i8;
  const int32_t *kv_page_table;
  const int32_t *pages;
  const uint32_t *token_masks;
  const int32_t *seq_lens;
  void *out;
  float *lse_out;
  int32_t width;
  int32_t tokens;
  int32_t kv_heads;
  float scale;
};

// The shapes page4 admits: ratio-4 blocks, 256-dim heads, 4, 6 or 8 q heads per KV head, at most 513 selected
// blocks per query, and pages that hold whole blocks.
extern "C" bool mistralrs_v100_qsa_page4_supported(int32_t ratio, int32_t head_dim, int32_t group, int32_t topk,
                                                   int32_t block_size) {
  return ratio == kPageKeys && head_dim == kGroupedVerifyHeadDim &&
         (group == kGroupedVerifyHeads || group == kGroupedVerifyHeads4 || group == kGroupedVerifyHeads8) &&
         topk >= 1 && topk <= kGroupedSparseMaxTopk && block_size > 0 && block_size % kPageKeys == 0;
}

extern "C" int32_t mistralrs_v100_qsa_page4_groups_for_group(int32_t tokens, int32_t group) {
  const int q = page4_queries_for_group(group);
  return (tokens + q - 1) / q;
}

extern "C" int32_t mistralrs_v100_qsa_page4_plan_width_for_group(int32_t topk, int32_t group) {
  return page4_queries_for_group(group) * (topk + 1) + kGroupedSparsePlanSlack;
}

extern "C" int32_t mistralrs_v100_qsa_page4_groups(int32_t tokens) {
  return mistralrs_v100_qsa_page4_groups_for_group(tokens, kGroupedVerifyHeads);
}

// Plan entries per group: every query's selection and tail, plus each category's padding to whole tiles.
extern "C" int32_t mistralrs_v100_qsa_page4_plan_width(int32_t topk) {
  return mistralrs_v100_qsa_page4_plan_width_for_group(topk, kGroupedVerifyHeads);
}

namespace {

template <int HEADS>
int32_t launch_page4_plan_dcp(const MistralrsV100QsaPage4Plan *args, int32_t dcp_parity, int64_t stream) {
  static std::atomic<uint32_t> plan_smem_mask{0u};
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 32) {
    const uint32_t bit = 1u << static_cast<unsigned int>(dev);
    if ((plan_smem_mask.load(std::memory_order_relaxed) & bit) == 0u) {
      const cudaError_t err = cudaFuncSetAttribute(grouped_sparse_page4_plan_kernel<HEADS>,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   static_cast<int>(kGroupedSparsePlannerSharedMemory));
      if (err != cudaSuccess) {
        return err;
      }
      plan_smem_mask.fetch_or(bit, std::memory_order_relaxed);
    }
  }
  grouped_sparse_page4_plan_kernel<HEADS><<<mistralrs_v100_qsa_page4_groups_for_group(args->tokens, HEADS),
                                            kGroupedSparsePlannerThreads, kGroupedSparsePlannerSharedMemory,
                                            (cudaStream_t)stream>>>(
      args->selected, args->n_selected, args->pages, args->token_masks, args->seq_lens, args->tokens, args->kv_len,
      args->topk, args->width, dcp_parity);
  return cudaGetLastError();
}

template <int HEADS>
int32_t launch_page4_pairfast_i8g64(const MistralrsV100QsaPage4PairFastI8Args *args, int64_t stream) {
  using Geo = Page4Geometry<HEADS>;
  static std::atomic<uint32_t> pf_smem_mask{0u};
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 32) {
    const uint32_t bit = 1u << static_cast<unsigned int>(dev);
    if ((pf_smem_mask.load(std::memory_order_relaxed) & bit) == 0u) {
      const cudaError_t err =
          cudaFuncSetAttribute(qsa_page4_pairfast384_i8g64_kernel<HEADS>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(sizeof(PairFastSmem<HEADS>)));
      if (err != cudaSuccess) {
        return err;
      }
      pf_smem_mask.fetch_or(bit, std::memory_order_relaxed);
    }
  }
  const dim3 grid(mistralrs_v100_qsa_page4_groups_for_group(args->tokens, HEADS), args->kv_heads);
  qsa_page4_pairfast384_i8g64_kernel<HEADS><<<grid, Geo::kPairFastThreads, sizeof(PairFastSmem<HEADS>),
                                              (cudaStream_t)stream>>>(
      static_cast<const __half *>(args->q), args->k_i8, args->v_i8, args->kv_page_table, args->pages, args->seq_lens,
      args->token_masks, static_cast<__half *>(args->out), args->lse_out, args->tokens, args->kv_heads * HEADS,
      args->kv_heads, args->width, args->scale);
  return cudaGetLastError();
}

template <int HEADS>
int32_t launch_page4_attention(const MistralrsV100QsaPage4Attention *args, int64_t stream) {
  static std::atomic<uint32_t> attn_smem_mask{0u};
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 32) {
    const uint32_t bit = 1u << static_cast<unsigned int>(dev);
    if ((attn_smem_mask.load(std::memory_order_relaxed) & bit) == 0u) {
      const cudaError_t err = cudaFuncSetAttribute(grouped_sparse_page4_attention_kernel<HEADS>,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   static_cast<int>(sizeof(GroupedVerifySmem<HEADS>)));
      if (err != cudaSuccess) {
        return err;
      }
      attn_smem_mask.fetch_or(bit, std::memory_order_relaxed);
    }
  }
  const int64_t token_stride = static_cast<int64_t>(args->kv_heads) * kGroupedVerifyHeadDim;
  const Page4Strides kv_strides{kPageKeys * token_stride, token_stride, kGroupedVerifyHeadDim};
  const dim3 grid(mistralrs_v100_qsa_page4_groups_for_group(args->tokens, HEADS), args->kv_heads);
  grouped_sparse_page4_attention_kernel<HEADS><<<grid, kGroupedVerifyThreads, sizeof(GroupedVerifySmem<HEADS>),
                                                 (cudaStream_t)stream>>>(
      static_cast<const __half *>(args->q), static_cast<const __half *>(args->k),
      static_cast<const __half *>(args->v), args->pages, args->seq_lens, args->token_masks,
      static_cast<__half *>(args->out), args->tokens, args->kv_heads * HEADS, args->width, kv_strides, args->scale);
  return cudaGetLastError();
}

}  // namespace

extern "C" int32_t mistralrs_v100_qsa_page4_plan_dcp_group(const MistralrsV100QsaPage4Plan *args, int32_t group,
                                                           int32_t dcp_parity, int64_t stream) {
  if (args == nullptr || args->tokens < 1 || args->kv_len < args->tokens || args->topk < 1 ||
      args->topk > kGroupedSparseMaxTopk ||
      args->width < mistralrs_v100_qsa_page4_plan_width_for_group(args->topk, group) ||
      dcp_parity < -1 || dcp_parity > 1) {
    return cudaErrorInvalidValue;
  }
  if (group == kGroupedVerifyHeads) {
    return launch_page4_plan_dcp<kGroupedVerifyHeads>(args, dcp_parity, stream);
  }
  if (group == kGroupedVerifyHeads4) {
    return launch_page4_plan_dcp<kGroupedVerifyHeads4>(args, dcp_parity, stream);
  }
  if (group == kGroupedVerifyHeads8) {
    return launch_page4_plan_dcp<kGroupedVerifyHeads8>(args, dcp_parity, stream);
  }
  return cudaErrorInvalidValue;
}

extern "C" int32_t mistralrs_v100_qsa_page4_plan_dcp(const MistralrsV100QsaPage4Plan *args, int32_t dcp_parity,
                                                     int64_t stream) {
  return mistralrs_v100_qsa_page4_plan_dcp_group(args, kGroupedVerifyHeads, dcp_parity, stream);
}

// selected: [tokens, topk] i32, the first n_selected[t] valid; the tokens are the last of a kv_len sequence.
// pages, token_masks: [groups, width]; seq_lens: [groups], planned keys (a multiple of 32) per group.
extern "C" int32_t mistralrs_v100_qsa_page4_plan(const MistralrsV100QsaPage4Plan *args, int64_t stream) {
  return mistralrs_v100_qsa_page4_plan_dcp_group(args, kGroupedVerifyHeads, -1, stream);
}

extern "C" int32_t mistralrs_v100_qsa_page4_pairfast384_i8g64_group(const MistralrsV100QsaPage4PairFastI8Args *args,
                                                                    int32_t group, int64_t stream) {
  if (args == nullptr || args->tokens < 1 || args->kv_heads < 1 || args->kv_page_table == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (group == kGroupedVerifyHeads) {
    return launch_page4_pairfast_i8g64<kGroupedVerifyHeads>(args, stream);
  }
  if (group == kGroupedVerifyHeads4) {
    return launch_page4_pairfast_i8g64<kGroupedVerifyHeads4>(args, stream);
  }
  if (group == kGroupedVerifyHeads8) {
    return launch_page4_pairfast_i8g64<kGroupedVerifyHeads8>(args, stream);
  }
  return cudaErrorInvalidValue;
}

extern "C" int32_t mistralrs_v100_qsa_page4_pairfast384_i8g64(const MistralrsV100QsaPage4PairFastI8Args *args,
                                                              int64_t stream) {
  return mistralrs_v100_qsa_page4_pairfast384_i8g64_group(args, kGroupedVerifyHeads, stream);
}

extern "C" int32_t mistralrs_v100_qsa_page4_attention_group(const MistralrsV100QsaPage4Attention *args, int32_t group,
                                                            int64_t stream) {
  if (args == nullptr || args->tokens < 1 || args->kv_heads < 1) {
    return cudaErrorInvalidValue;
  }
  if (group == kGroupedVerifyHeads) {
    return launch_page4_attention<kGroupedVerifyHeads>(args, stream);
  }
  if (group == kGroupedVerifyHeads4) {
    return launch_page4_attention<kGroupedVerifyHeads4>(args, stream);
  }
  if (group == kGroupedVerifyHeads8) {
    return launch_page4_attention<kGroupedVerifyHeads8>(args, stream);
  }
  return cudaErrorInvalidValue;
}

// q, out: [tokens, group * kv_heads, 256] f16; k, v: [rows, kv_heads, 256] f16 gathered in logical order with rows a
// multiple of four; the plan comes from mistralrs_v100_qsa_page4_plan for the same tokens.
extern "C" int32_t mistralrs_v100_qsa_page4_attention(const MistralrsV100QsaPage4Attention *args, int64_t stream) {
  return mistralrs_v100_qsa_page4_attention_group(args, kGroupedVerifyHeads, stream);
}
