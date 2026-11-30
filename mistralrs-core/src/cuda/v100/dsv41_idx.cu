// DeepSeek-V4.1 compressor, indexer and top-k kernels for SM70: the finish kernels (RMSNorm, RoPE, FP8/FP4 round trips and
// cache writes), the f32 indexer score on tensor cores, the exact radix top-k and the candidate-block variants.
// The C ABI is defined in dsv41_idx.h.
//
// Everything that decides a value uses explicit rounding intrinsics (__fmul_rn, __fadd_rn, __fdiv_rn, fmaf, rintf) and double
// sincos/exp, so the results do not depend on --use_fast_math or --ftz of the surrounding build.

#include <atomic>
#include <cstdint>
#include <cstring>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include "../../v100/dsv41_idx.h"
#include "../../v100/dsv41_numerics.cuh"
#include "v100_key_stationary_index.cuh"

namespace {

using namespace nvcuda;
using namespace dsv41_num;

constexpr int WARP = 32;

// Finish kernels: one block per token (or per token and head), four channels per thread over the 512-wide rows.
constexpr int FIN_THREADS = 128;
constexpr int FIN_PER_THREAD = DSV41_KV_DIM / FIN_THREADS;
constexpr int FIN_WARPS = FIN_THREADS / WARP;
// First thread that holds RoPE channels: the last 64 of the 512 (threads 112 to 127).
constexpr int ROPE_FIRST_THREAD = (DSV41_KV_DIM - DSV41_ROPE_DIM) / FIN_PER_THREAD;
constexpr int ROPE_FIRST_CHANNEL_128 = DSV41_INDEX_DIM - DSV41_ROPE_DIM;
constexpr int FP8_GROUP_THREADS = 32 / FIN_PER_THREAD;
constexpr int FP4_KV_GROUP_THREADS = 16 / FIN_PER_THREAD;

constexpr float RMS_INV_KV = 1.0f / DSV41_KV_DIM;
constexpr float RMS_INV_INDEX = 1.0f / DSV41_INDEX_DIM;

constexpr int HEADS = DSV41_INDEX_HEADS;
constexpr int DIM = DSV41_INDEX_DIM;
constexpr int INDEX_CODE_BYTES = DIM / 2;
constexpr int KV_DIM = DSV41_KV_DIM;

// Score kernel: a warp scores a tile of 16 positions against every column (token x head) of its token group on tensor cores,
// four warps per block. Rows of K are staged through a padded shared tile; the 32-channel groups of the dot product
// accumulate separately so each is exact, and are added in a fixed order.
constexpr int SCORE_WARPS = 4;
constexpr int SCORE_THREADS = SCORE_WARPS * WARP;
constexpr int SCORE_MIN_BLOCKS = 3;
constexpr int TILE_ROWS = 16;
constexpr int TILE_POSITIONS = SCORE_WARPS * TILE_ROWS;
constexpr int HALVES_PER_VEC = 8;
constexpr int ROW_VECS = DIM / HALVES_PER_VEC;
constexpr int ROW_PAD = 8;
constexpr int ROW_LD = DIM + ROW_PAD;
constexpr int K_STEPS = DIM / 16;
constexpr int DOT_GROUPS = 4;
constexpr int STEPS_PER_GROUP = K_STEPS / DOT_GROUPS;
constexpr int SCORE_LD_PAD = 4;
constexpr int CAND = DSV41_CAND_BLOCK;
using AccFrag = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

// Top-k: one block per row, four radix passes over the order-preserving float keys, then an index-order compaction.
constexpr int TOPK_THREADS = 1024;
// Split top-k: scores per stage-one block, and the most entries that stage two merges.
constexpr int SPLIT_CHUNK = 8192;
constexpr int SPLIT_MAX = 36;
constexpr int SPLIT_MAX_K = 512;
constexpr int SPLIT_MERGE_MAX_ENTRIES = SPLIT_MAX * SPLIT_MAX_K;
constexpr int MAX_DEVICES = 32;
constexpr size_t SPLIT_MERGE_DEFAULT_SMEM = 32768;
constexpr size_t SPLIT_MERGE_MAX_SMEM = static_cast<size_t>(SPLIT_MERGE_MAX_ENTRIES) * sizeof(uint32_t);
constexpr int TOPK_SMEM_DEFAULT_MAX = 8192;
constexpr int TOPK_SMEM_MAX = 16384;
constexpr size_t TOPK_SMEM_DEFAULT_BYTES = static_cast<size_t>(TOPK_SMEM_DEFAULT_MAX) * sizeof(uint32_t);
constexpr size_t TOPK_SMEM_MAX_BYTES = static_cast<size_t>(TOPK_SMEM_MAX) * sizeof(uint32_t);
constexpr int MMA_WARPS = 4;
constexpr int MMA_THREADS = MMA_WARPS * WARP;
constexpr int MMA_MIN_BLOCKS = 5;
constexpr int MMA_TILE_POSITIONS = MMA_WARPS * CAND;
constexpr int MMA_Q_VECS =
    HEADS * v100_ks_idx::KS_ROW_STRIDE_VECS + (HEADS / 8) * v100_ks_idx::KS_OCTET_PAD_VECS;
constexpr int GATHER_TILES_PER_CTA = 8;
constexpr int GATHER_MULTI_TILE_MIN = 16;
constexpr uint32_t E2M1_LOW_MAG_BYTES = 0x3e3c3800u;
constexpr uint32_t E2M1_HIGH_MAG_BYTES = 0x46444240u;
constexpr uint32_t E2M1_MAG_PERM_MASK = 0x7777u;
constexpr uint32_t PAIR_MAG_LO_PERM = 0x1404u;
constexpr uint32_t PAIR_MAG_HI_PERM = 0x3424u;
constexpr uint32_t F16_PAIR_LO_SIGN_MASK = 0x00008000u;
constexpr uint32_t F16_PAIR_HI_SIGN_MASK = 0x80000000u;
constexpr int F16_EXP_SHIFT = 10;
constexpr uint16_t F16_ONE_BITS = 0x3c00u;
constexpr uint16_t F16_2POW_NEG14_BITS = 0x0400u;
constexpr uint16_t F16_TWO_BITS = 0x4000u;
constexpr uint16_t F16_FOUR_BITS = 0x4400u;
constexpr uint16_t F16_2POW15_BITS = 0x7800u;
constexpr uint16_t F16_INF_BITS = 0x7c00u;
constexpr uint32_t E8M0_MIN_DIRECT = 100u;
constexpr uint32_t E8M0_MIN_SUBNORM_SCALE = 103u;
constexpr uint32_t E8M0_MIN_NORMAL_SCALE = 113u;
constexpr uint32_t E8M0_MAX_NORMAL_SCALE = 142u;
constexpr uint32_t E8M0_2POW16 = 143u;
constexpr uint32_t E8M0_INF = 255u;
constexpr uint32_t E8M0_F16_EXP_BIAS_DELTA = 112u;
constexpr uint32_t E8M0_F16_PRE14_BIAS_DELTA = 98u;
constexpr int TOPK_WARPS = TOPK_THREADS / WARP;
constexpr int TOPK_BINS = 256;
constexpr uint32_t TOPK_BIN_MASK = TOPK_BINS - 1;
constexpr int BINS_PER_LANE = TOPK_BINS / WARP;
constexpr int HIST_COPIES = 8;
// Entries each thread scans and compacts per round: one block scan per COMPACT_CHUNK entries.
constexpr int COMPACT_ITEMS = 4;
constexpr int COMPACT_CHUNK = 1024 * COMPACT_ITEMS;
constexpr int RADIX_BITS = 8;
constexpr int RADIX_PASSES = 4;
constexpr int RADIX_TOP_SHIFT = 24;
constexpr uint32_t SIGN_BIT = 0x80000000u;
// Scan counts pack the above-pivot count over the pivot-tie count, 16 bits each (a chunk is COMPACT_CHUNK entries).
constexpr int COUNT_SHIFT = 16;
constexpr uint32_t COUNT_MASK = 0xffffu;

constexpr int FP8_RT_THREADS = 256;
constexpr int KS_PREFILL_MIN_TOKENS = 16;
constexpr int KS_PACKED_MIN_K = 256;
constexpr int KS_F16_MIN_K = 12288;

__device__ __forceinline__ const float2 *rope_row(const float *rope, int position) {
  return reinterpret_cast<const float2 *>(rope) + static_cast<size_t>(position) * DSV41_ROPE_PAIRS;
}

// RoPE over the last 64 channels of a 512-wide row held four per thread; thread i >= ROPE_FIRST_THREAD owns pairs
// 2 * (i - ROPE_FIRST_THREAD) and one more.
__device__ __forceinline__ void rope_row512(float (&v)[FIN_PER_THREAD], int thread, int position, const float *rope,
                                            bool inverse) {
  if (thread >= ROPE_FIRST_THREAD) {
    const float2 *row = rope_row(rope, position) + 2 * (thread - ROPE_FIRST_THREAD);
    rope_pair(v[0], v[1], row[0], inverse);
    rope_pair(v[2], v[3], row[1], inverse);
  }
}

// RoPE over the last 64 channels of a 128-wide row held one per thread (partner = the adjacent lane).
__device__ __forceinline__ float rope_row128(float v, int channel, int position, const float *rope, bool inverse) {
  const float partner = __shfl_xor_sync(FULL_MASK, v, 1);
  if (channel < ROPE_FIRST_CHANNEL_128) {
    return v;
  }
  const float2 cs = rope_row(rope, position)[(channel - ROPE_FIRST_CHANNEL_128) >> 1];
  if ((channel & 1) == 0) {
    float x0 = v;
    float x1 = partner;
    rope_pair(x0, x1, cs, inverse);
    return x0;
  }
  float x0 = partner;
  float x1 = v;
  rope_pair(x0, x1, cs, inverse);
  return x1;
}

// Sum over a block of FIN_THREADS threads in a fixed order: warp butterfly, then ((w0 + w1) + (w2 + w3)).
__device__ __forceinline__ float block_sum(float v, float *warp_sums) {
#pragma unroll
  for (int o = WARP / 2; o > 0; o >>= 1) {
    v = __fadd_rn(v, __shfl_xor_sync(FULL_MASK, v, o));
  }
  if ((threadIdx.x & (WARP - 1)) == 0) {
    warp_sums[threadIdx.x / WARP] = v;
  }
  __syncthreads();
  const float total = __fadd_rn(__fadd_rn(warp_sums[0], warp_sums[1]), __fadd_rn(warp_sums[2], warp_sums[3]));
  __syncthreads();
  return total;
}

__device__ __forceinline__ void load4(const void *base, int dtype, size_t offset, float (&v)[4]) {
  if (dtype == DSV41_F32) {
    const float4 f = *reinterpret_cast<const float4 *>(static_cast<const float *>(base) + offset);
    v[0] = f.x;
    v[1] = f.y;
    v[2] = f.z;
    v[3] = f.w;
  } else {
    const uint2 u = *reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(base) + offset);
    v[0] = __half2float(__ushort_as_half(static_cast<uint16_t>(u.x & 0xffffu)));
    v[1] = __half2float(__ushort_as_half(static_cast<uint16_t>(u.x >> 16)));
    v[2] = __half2float(__ushort_as_half(static_cast<uint16_t>(u.y & 0xffffu)));
    v[3] = __half2float(__ushort_as_half(static_cast<uint16_t>(u.y >> 16)));
  }
}

__device__ __forceinline__ float load1(const void *base, int dtype, size_t offset) {
  return dtype == DSV41_F32 ? static_cast<const float *>(base)[offset]
                            : __half2float(__ushort_as_half(static_cast<const uint16_t *>(base)[offset]));
}

__device__ __forceinline__ void store4(uint16_t *dst, const float (&v)[4]) {
  const uint32_t lo = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(v[0]))) |
                      (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(v[1]))) << 16);
  const uint32_t hi = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(v[2]))) |
                      (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(v[3]))) << 16);
  *reinterpret_cast<uint2 *>(dst) = make_uint2(lo, hi);
}

// RMSNorm of a 512-wide row held four per thread: (x * (1 / sqrt(mean(x^2) + eps))) * w.
__device__ __forceinline__ void rmsnorm_row512(float (&v)[FIN_PER_THREAD], const float *w, float eps,
                                               float *warp_sums) {
  float acc = __fmul_rn(v[0], v[0]);
#pragma unroll
  for (int i = 1; i < FIN_PER_THREAD; ++i) {
    acc = fmaf(v[i], v[i], acc);
  }
  const float total = block_sum(acc, warp_sums);
  const float rstd = __frsqrt_rn(__fadd_rn(__fmul_rn(total, RMS_INV_KV), eps));
  const float4 weight = *reinterpret_cast<const float4 *>(w + threadIdx.x * FIN_PER_THREAD);
  v[0] = __fmul_rn(__fmul_rn(v[0], rstd), weight.x);
  v[1] = __fmul_rn(__fmul_rn(v[1], rstd), weight.y);
  v[2] = __fmul_rn(__fmul_rn(v[2], rstd), weight.z);
  v[3] = __fmul_rn(__fmul_rn(v[3], rstd), weight.w);
}

// ---------------------------------------------------------------------------------------------------------------------
// window_finish

__global__ void __launch_bounds__(FIN_THREADS) window_finish_kernel(Dsv41WindowFinish a) {
  __shared__ float warp_sums[FIN_WARPS];
  const int t = blockIdx.x;
  const int pos = a.pos[t];
  const int slot = a.slot[t];
  const int tid = threadIdx.x;
  float v[FIN_PER_THREAD];
  load4(a.x, a.x_dtype, static_cast<size_t>(t) * KV_DIM + tid * FIN_PER_THREAD, v);
  rmsnorm_row512(v, a.norm_w, a.eps, warp_sums);
  rope_row512(v, tid, pos, a.rope, false);
  fp8_roundtrip<FIN_PER_THREAD, FP8_GROUP_THREADS>(v);
  if (a.kv_out != nullptr) {
    store4(a.kv_out + static_cast<size_t>(t) * KV_DIM + tid * FIN_PER_THREAD, v);
  }
  // A later token of the chunk that lands on the same ring row wins.
  bool overwritten = false;
  if (t + DSV41_WINDOW < a.tokens) {
    overwritten = a.slot[t + DSV41_WINDOW] == slot && a.pos[t + DSV41_WINDOW] == pos + DSV41_WINDOW;
  }
  if (!overwritten) {
    const size_t row = static_cast<size_t>(slot) * DSV41_WINDOW + (pos & (DSV41_WINDOW - 1));
    store4(a.ring + row * KV_DIM + tid * FIN_PER_THREAD, v);
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// compress_finish

__device__ __forceinline__ int dcp_local_visible(int vis_global, int dcp_size, int dcp_rank) {
  if (dcp_size < 2) {
    return vis_global;
  }
  const int full_blocks = vis_global / CAND;
  const int rem = vis_global - full_blocks * CAND;
  const int local_blocks = (full_blocks + 1 - dcp_rank) >> 1;
  return local_blocks * CAND + (((full_blocks & 1) == dcp_rank) ? rem : 0);
}

__device__ __forceinline__ int dcp_local_entry(int global_g, int dcp_size, int dcp_rank) {
  if (dcp_size < 2) {
    return global_g;
  }
  const int blk = global_g / CAND;
  if ((blk & 1) != dcp_rank) {
    return -1;
  }
  return (blk >> 1) * CAND + (global_g & (CAND - 1));
}

__device__ __forceinline__ int dcp_global_entry(int local_g, int dcp_rank) {
  const int local_blk = local_g / CAND;
  return ((local_blk << 1) + dcp_rank) * CAND + (local_g & (CAND - 1));
}

template <bool PACKED>
__global__ void __launch_bounds__(FIN_THREADS)
    compress_finish_dcp_kernel(Dsv41CompressFinish a, int dcp_size, int dcp_rank) {
  __shared__ float warp_sums[FIN_WARPS];
  const int t = blockIdx.x;
  const int prev_t = max(t - 1, 0);
  const int pos = a.pos[t];
  const int slot = a.slot[t];
  const int prev_pos = a.pos[prev_t];
  const int prev_slot = a.slot[prev_t];
  const int tid = threadIdx.x;
  const size_t col = static_cast<size_t>(tid) * FIN_PER_THREAD;
  float v[FIN_PER_THREAD];
  if (a.ratio == 2) {
    if ((pos & 1) == 0) {
      return;
    }
    const bool prev_in_chunk = t > 0 && prev_slot == slot && prev_pos == pos - 1;
    float cur_kv[FIN_PER_THREAD];
    float cur_sc[FIN_PER_THREAD];
    float prev_kv[FIN_PER_THREAD];
    float prev_sc[FIN_PER_THREAD];
    load4(a.kv, a.in_dtype, static_cast<size_t>(t) * KV_DIM + col, cur_kv);
    load4(a.score, a.in_dtype, static_cast<size_t>(t) * KV_DIM + col, cur_sc);
    if (prev_in_chunk) {
      load4(a.kv, a.in_dtype, static_cast<size_t>(t - 1) * KV_DIM + col, prev_kv);
      load4(a.score, a.in_dtype, static_cast<size_t>(t - 1) * KV_DIM + col, prev_sc);
    } else {
      const size_t prev_row = static_cast<size_t>(slot) * 2 * KV_DIM + col;
      load4(a.kv_state, DSV41_F32, prev_row, prev_kv);
      load4(a.score_state, DSV41_F32, prev_row, prev_sc);
    }
#pragma unroll
    for (int i = 0; i < FIN_PER_THREAD; ++i) {
      const float m = fmaxf(prev_sc[i], cur_sc[i]);
      const float e_small = __double2float_rn(exp(static_cast<double>(__fsub_rn(fminf(prev_sc[i], cur_sc[i]), m))));
      const float e0 = prev_sc[i] >= cur_sc[i] ? 1.0f : e_small;
      const float e1 = cur_sc[i] >= prev_sc[i] ? 1.0f : e_small;
      const float sum = __fadd_rn(e0, e1);
      v[i] = __fadd_rn(__fmul_rn(prev_kv[i], __fdiv_rn(e0, sum)), __fmul_rn(cur_kv[i], __fdiv_rn(e1, sum)));
    }
  } else {
    load4(a.kv, a.in_dtype, static_cast<size_t>(t) * KV_DIM + col, v);
  }
  rmsnorm_row512(v, a.norm_w, a.eps, warp_sums);
  if (a.latent != nullptr) {
    store4(a.latent + static_cast<size_t>(t) * KV_DIM + col, v);
  }
  const int local_g = dcp_local_entry(pos / a.ratio, dcp_size, dcp_rank);
  if (local_g < 0 || local_g >= a.cap) {
    return;
  }
  rope_row512(v, tid, pos + 1 - a.ratio, a.rope, false);
  const size_t entry = static_cast<size_t>(slot) * a.cap + local_g;
  if constexpr (PACKED) {
    static_assert(FIN_PER_THREAD == 4);
    const float scale = fp4_e4m3_scale<FIN_PER_THREAD, FP4_KV_GROUP_THREADS>(v);
    uint8_t *row = static_cast<uint8_t *>(a.cache) + entry * DSV41_PACKED_KV_DIM;
    uint16_t codes = 0;
#pragma unroll
    for (int i = 0; i < FIN_PER_THREAD; ++i) {
      codes |= scaled_e2m1_code(v[i], scale) << (4 * i);
    }
    reinterpret_cast<uint16_t *>(row)[tid] = codes;
    if (tid % FP4_KV_GROUP_THREADS == 0) {
      row[KV_DIM / 2 + tid / FP4_KV_GROUP_THREADS] = e4m3_scale_code(scale);
    }
  } else {
    fp4_roundtrip_e4m3<FIN_PER_THREAD, FP4_KV_GROUP_THREADS>(v);
    store4(static_cast<uint16_t *>(a.cache) + entry * KV_DIM + col, v);
  }
}

template <bool PACKED>
__global__ void __launch_bounds__(FIN_THREADS) compress_finish_kernel(Dsv41CompressFinish a) {
  __shared__ float warp_sums[FIN_WARPS];
  const int t = blockIdx.x;
  const int prev_t = max(t - 1, 0);
  const int pos = a.pos[t];
  const int slot = a.slot[t];
  const int prev_pos = a.pos[prev_t];
  const int prev_slot = a.slot[prev_t];
  const int tid = threadIdx.x;
  const size_t col = static_cast<size_t>(tid) * FIN_PER_THREAD;
  float v[FIN_PER_THREAD];
  if (a.ratio == 2) {
    if ((pos & 1) == 0) {
      return;
    }
    // The first token of the group is the previous row of this chunk, or the state an earlier call left; the state is
    // only written by compress_state_kernel after this one, so a later token of the chunk cannot overwrite it first.
    const bool prev_in_chunk = t > 0 && prev_slot == slot && prev_pos == pos - 1;
    float cur_kv[FIN_PER_THREAD];
    float cur_sc[FIN_PER_THREAD];
    float prev_kv[FIN_PER_THREAD];
    float prev_sc[FIN_PER_THREAD];
    load4(a.kv, a.in_dtype, static_cast<size_t>(t) * KV_DIM + col, cur_kv);
    load4(a.score, a.in_dtype, static_cast<size_t>(t) * KV_DIM + col, cur_sc);
    if (prev_in_chunk) {
      load4(a.kv, a.in_dtype, static_cast<size_t>(t - 1) * KV_DIM + col, prev_kv);
      load4(a.score, a.in_dtype, static_cast<size_t>(t - 1) * KV_DIM + col, prev_sc);
    } else {
      const size_t prev_row = static_cast<size_t>(slot) * 2 * KV_DIM + col;
      load4(a.kv_state, DSV41_F32, prev_row, prev_kv);
      load4(a.score_state, DSV41_F32, prev_row, prev_sc);
    }
#pragma unroll
    for (int i = 0; i < FIN_PER_THREAD; ++i) {
      // exp(s - max) is 1 for the larger score, so only the smaller one needs an exp.
      const float m = fmaxf(prev_sc[i], cur_sc[i]);
      const float e_small = __double2float_rn(exp(static_cast<double>(__fsub_rn(fminf(prev_sc[i], cur_sc[i]), m))));
      const float e0 = prev_sc[i] >= cur_sc[i] ? 1.0f : e_small;
      const float e1 = cur_sc[i] >= prev_sc[i] ? 1.0f : e_small;
      const float sum = __fadd_rn(e0, e1);
      v[i] = __fadd_rn(__fmul_rn(prev_kv[i], __fdiv_rn(e0, sum)), __fmul_rn(cur_kv[i], __fdiv_rn(e1, sum)));
    }
  } else {
    load4(a.kv, a.in_dtype, static_cast<size_t>(t) * KV_DIM + col, v);
  }
  rmsnorm_row512(v, a.norm_w, a.eps, warp_sums);
  if (a.latent != nullptr) {
    store4(a.latent + static_cast<size_t>(t) * KV_DIM + col, v);
  }
  rope_row512(v, tid, pos + 1 - a.ratio, a.rope, false);
  const size_t entry = static_cast<size_t>(slot) * a.cap + pos / a.ratio;
  if constexpr (PACKED) {
    static_assert(FIN_PER_THREAD == 4);
    const float scale = fp4_e4m3_scale<FIN_PER_THREAD, FP4_KV_GROUP_THREADS>(v);
    uint8_t *row = static_cast<uint8_t *>(a.cache) + entry * DSV41_PACKED_KV_DIM;
    uint16_t codes = 0;
#pragma unroll
    for (int i = 0; i < FIN_PER_THREAD; ++i) {
      codes |= scaled_e2m1_code(v[i], scale) << (4 * i);
    }
    reinterpret_cast<uint16_t *>(row)[tid] = codes;
    if (tid % FP4_KV_GROUP_THREADS == 0) {
      row[KV_DIM / 2 + tid / FP4_KV_GROUP_THREADS] = e4m3_scale_code(scale);
    }
  } else {
    fp4_roundtrip_e4m3<FIN_PER_THREAD, FP4_KV_GROUP_THREADS>(v);
    store4(static_cast<uint16_t *>(a.cache) + entry * KV_DIM + col, v);
  }
}

// Carries the tokens a later call needs into the state: the last two tokens of every run of consecutive positions of a slot
// (the only ones whose parity row is not overwritten by a later token of the same call).
__global__ void __launch_bounds__(FIN_THREADS) compress_state_kernel(Dsv41CompressFinish a) {
  const int t = blockIdx.x;
  const int pos = a.pos[t];
  const int slot = a.slot[t];
  const bool next = t + 1 < a.tokens && a.slot[t + 1] == slot && a.pos[t + 1] == pos + 1;
  if (next && t + 2 < a.tokens && a.slot[t + 2] == slot && a.pos[t + 2] == pos + 2) {
    return;
  }
  const size_t col = static_cast<size_t>(threadIdx.x) * FIN_PER_THREAD;
  float kv[FIN_PER_THREAD];
  float sc[FIN_PER_THREAD];
  load4(a.kv, a.in_dtype, static_cast<size_t>(t) * KV_DIM + col, kv);
  load4(a.score, a.in_dtype, static_cast<size_t>(t) * KV_DIM + col, sc);
  const size_t state_row = (static_cast<size_t>(slot) * 2 + (pos & 1)) * KV_DIM + col;
  *reinterpret_cast<float4 *>(a.kv_state + state_row) = make_float4(kv[0], kv[1], kv[2], kv[3]);
  *reinterpret_cast<float4 *>(a.score_state + state_row) = make_float4(sc[0], sc[1], sc[2], sc[3]);
}

// ---------------------------------------------------------------------------------------------------------------------
// index_k_finish, index_q_finish

template <bool PACKED>
__global__ void __launch_bounds__(DIM)
    index_k_finish_dcp_kernel(Dsv41IndexKFinish a, int dcp_size, int dcp_rank) {
  __shared__ float warp_sums[DIM / WARP];
  const int t = blockIdx.x;
  const int pos = a.pos[t];
  if ((pos + 1) % a.ratio != 0) {
    return;
  }
  const int local_g = dcp_local_entry(pos / a.ratio, dcp_size, dcp_rank);
  if (local_g < 0 || local_g >= a.cap) {
    return;
  }
  const int slot = a.slot[t];
  const int c = threadIdx.x;
  float v = load1(a.x, a.in_dtype, static_cast<size_t>(t) * DIM + c);
  const float total = block_sum(__fmul_rn(v, v), warp_sums);
  const float rstd = __frsqrt_rn(__fadd_rn(__fmul_rn(total, RMS_INV_INDEX), a.eps));
  v = __fmul_rn(__fmul_rn(v, rstd), a.norm_w[c]);
  v = rope_row128(v, c, pos + 1 - a.ratio, a.rope, false);
  float g[1] = {v};
  const size_t entry = static_cast<size_t>(slot) * a.cap + local_g;
  if constexpr (PACKED) {
    const int e = fp4_e8m0_scale_exp<1, WARP>(g);
    const uint32_t code = e2m1_code(__fmul_rn(v, pow2f(-e)));
    const uint32_t other = __shfl_xor_sync(FULL_MASK, code, 1);
    auto *row = static_cast<uint8_t *>(a.kcache) + entry * DSV41_PACKED_INDEX_DIM;
    if ((c & 1) == 0) {
      row[c / 2] = static_cast<uint8_t>(code | (other << 4));
    }
    if (c % WARP == 0) {
      row[INDEX_CODE_BYTES + c / WARP] = static_cast<uint8_t>(e + F32_EXP_BIAS);
    }
  } else {
    fp4_roundtrip_e8m0<1, WARP>(g);
    static_cast<uint16_t *>(a.kcache)[entry * DIM + c] = __half_as_ushort(__float2half_rn(g[0]));
  }
}

template <bool PACKED>
__global__ void __launch_bounds__(DIM) index_k_finish_kernel(Dsv41IndexKFinish a) {
  __shared__ float warp_sums[DIM / WARP];
  const int t = blockIdx.x;
  const int pos = a.pos[t];
  if ((pos + 1) % a.ratio != 0) {
    return;
  }
  const int slot = a.slot[t];
  const int c = threadIdx.x;
  float v = load1(a.x, a.in_dtype, static_cast<size_t>(t) * DIM + c);
  const float total = block_sum(__fmul_rn(v, v), warp_sums);
  const float rstd = __frsqrt_rn(__fadd_rn(__fmul_rn(total, RMS_INV_INDEX), a.eps));
  v = __fmul_rn(__fmul_rn(v, rstd), a.norm_w[c]);
  v = rope_row128(v, c, pos + 1 - a.ratio, a.rope, false);
  float g[1] = {v};
  const size_t entry = static_cast<size_t>(slot) * a.cap + pos / a.ratio;
  if constexpr (PACKED) {
    const int e = fp4_e8m0_scale_exp<1, WARP>(g);
    const uint32_t code = e2m1_code(__fmul_rn(v, pow2f(-e)));
    const uint32_t other = __shfl_xor_sync(FULL_MASK, code, 1);
    auto *row = static_cast<uint8_t *>(a.kcache) + entry * DSV41_PACKED_INDEX_DIM;
    if ((c & 1) == 0) {
      row[c / 2] = static_cast<uint8_t>(code | (other << 4));
    }
    if (c % WARP == 0) {
      row[INDEX_CODE_BYTES + c / WARP] = static_cast<uint8_t>(e + F32_EXP_BIAS);
    }
  } else {
    fp4_roundtrip_e8m0<1, WARP>(g);
    static_cast<uint16_t *>(a.kcache)[entry * DIM + c] = __half_as_ushort(__float2half_rn(g[0]));
  }
}

__global__ void __launch_bounds__(DIM) index_q_finish_kernel(Dsv41IndexQFinish a) {
  const int t = blockIdx.y;
  const int h = blockIdx.x;
  const int c = threadIdx.x;
  const size_t at = (static_cast<size_t>(t) * HEADS + h) * DIM + c;
  float v = load1(a.x, a.in_dtype, at);
  v = rope_row128(v, c, a.pos[t], a.rope, false);
  float g[1] = {v};
  fp4_roundtrip_e8m0<1, WARP>(g);
  a.out[at] = __half_as_ushort(__float2half_rn(g[0]));
}

// ---------------------------------------------------------------------------------------------------------------------
// head_finish, fp8_roundtrip

__global__ void __launch_bounds__(FIN_THREADS) head_finish_kernel(Dsv41HeadFinish a) {
  const int t = blockIdx.y;
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  uint16_t *row = a.x + (static_cast<size_t>(t) * a.heads + h) * KV_DIM + tid * FIN_PER_THREAD;
  float v[FIN_PER_THREAD];
  load4(row, DSV41_F16, 0, v);
  rope_row512(v, tid, a.pos[t], a.rope, a.inverse != 0);
  if (a.fp8 != 0) {
    fp8_roundtrip<FIN_PER_THREAD, FP8_GROUP_THREADS>(v);
  }
  store4(row, v);
}

__global__ void __launch_bounds__(FP8_RT_THREADS) fp8_roundtrip_kernel(Dsv41Fp8Roundtrip a) {
  const size_t i = static_cast<size_t>(blockIdx.x) * FP8_RT_THREADS + threadIdx.x;
  const size_t total = static_cast<size_t>(a.rows) * a.n;
  // Whole warps own whole groups of 32, so every lane reaches the shuffles.
  float v[1] = {i < total ? load1(a.x, a.x_dtype, i) : 0.0f};
  fp8_roundtrip<1, WARP>(v);
  if (i < total) {
    a.out[i] = __half_as_ushort(__float2half_rn(v[0]));
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// index_score

// Fixed-order f32 score of a tile; see the file comment. G tokens share the K tile (and the cache slot).
__device__ __forceinline__ uint32_t decode_index_pair(uint32_t mag_bytes, uint32_t pair_codes, __half2 pre_scale,
                                                      __half2 post_scale, bool needs_pre) {
  static_assert(sizeof(__half2) == sizeof(uint32_t), "half2 must be 32 bits");
  const uint32_t raw_bits =
      mag_bytes | ((pair_codes << 12) & F16_PAIR_LO_SIGN_MASK) | ((pair_codes << 24) & F16_PAIR_HI_SIGN_MASK);
  __half2 v;
  memcpy(&v, &raw_bits, sizeof(v));
  if (needs_pre) {
    v = __hmul2(v, pre_scale);
  }
  v = __hmul2(v, post_scale);
  uint32_t out;
  memcpy(&out, &v, sizeof(out));
  return out;
}

__device__ __forceinline__ void decode_e8m0_scales(uint32_t e8m0, __half2 &pre_scale, __half2 &post_scale,
                                                   bool &needs_pre) {
  uint16_t pre_bits = F16_ONE_BITS;
  uint16_t post_bits = 0u;
  if (e8m0 >= E8M0_MIN_SUBNORM_SCALE && e8m0 <= E8M0_MAX_NORMAL_SCALE) {
    post_bits = static_cast<uint16_t>(e8m0 >= E8M0_MIN_NORMAL_SCALE
                                          ? ((e8m0 - E8M0_F16_EXP_BIAS_DELTA) << F16_EXP_SHIFT)
                                          : (1u << (e8m0 - E8M0_MIN_SUBNORM_SCALE)));
  } else if (e8m0 >= E8M0_MIN_DIRECT && e8m0 < E8M0_MIN_SUBNORM_SCALE) {
    pre_bits = F16_2POW_NEG14_BITS;
    post_bits = static_cast<uint16_t>((e8m0 - E8M0_F16_PRE14_BIAS_DELTA) << F16_EXP_SHIFT);
  } else if (e8m0 == E8M0_2POW16) {
    pre_bits = F16_TWO_BITS;
    post_bits = F16_2POW15_BITS;
  } else if (e8m0 > E8M0_2POW16 && e8m0 < E8M0_INF) {
    pre_bits = F16_FOUR_BITS;
    post_bits = F16_2POW15_BITS;
  } else if (e8m0 == E8M0_INF) {
    post_bits = F16_INF_BITS;
  }
  needs_pre = pre_bits != F16_ONE_BITS;
  const __half pre_h = __ushort_as_half(pre_bits);
  const __half post_h = __ushort_as_half(post_bits);
  pre_scale = __halves2half2(pre_h, pre_h);
  post_scale = __halves2half2(post_h, post_h);
}

__device__ __forceinline__ uint4 decode_index_word(uint32_t codes, __half2 pre_scale, __half2 post_scale,
                                                   bool needs_pre) {
  const uint32_t lo = __byte_perm(E2M1_LOW_MAG_BYTES, E2M1_HIGH_MAG_BYTES, codes & E2M1_MAG_PERM_MASK);
  const uint32_t hi = __byte_perm(E2M1_LOW_MAG_BYTES, E2M1_HIGH_MAG_BYTES, (codes >> 16) & E2M1_MAG_PERM_MASK);
  return make_uint4(
      decode_index_pair(__byte_perm(lo, 0u, PAIR_MAG_LO_PERM), codes, pre_scale, post_scale, needs_pre),
      decode_index_pair(__byte_perm(lo, 0u, PAIR_MAG_HI_PERM), codes >> 8, pre_scale, post_scale, needs_pre),
      decode_index_pair(__byte_perm(hi, 0u, PAIR_MAG_LO_PERM), codes >> 16, pre_scale, post_scale, needs_pre),
      decode_index_pair(__byte_perm(hi, 0u, PAIR_MAG_HI_PERM), codes >> 24, pre_scale, post_scale, needs_pre));
}

__device__ __forceinline__ uint4 load_packed_index_vec(const uint8_t *row, int col) {
  const uint32_t codes = *reinterpret_cast<const uint32_t *>(row + col / 2);
  const uint32_t e8m0 = row[INDEX_CODE_BYTES + col / WARP];
  __half2 pre_scale, post_scale;
  bool needs_pre = false;
  decode_e8m0_scales(e8m0, pre_scale, post_scale, needs_pre);
  return decode_index_word(codes, pre_scale, post_scale, needs_pre);
}

__device__ __forceinline__ void decode_packed_index_group(const uint4 &codes4, uint32_t e8m0, uint32_t (&out)[16]) {
  __half2 pre_scale, post_scale;
  bool needs_pre = false;
  decode_e8m0_scales(e8m0, pre_scale, post_scale, needs_pre);
  const uint4 v0 = decode_index_word(codes4.x, pre_scale, post_scale, needs_pre);
  const uint4 v1 = decode_index_word(codes4.y, pre_scale, post_scale, needs_pre);
  const uint4 v2 = decode_index_word(codes4.z, pre_scale, post_scale, needs_pre);
  const uint4 v3 = decode_index_word(codes4.w, pre_scale, post_scale, needs_pre);
  out[0] = v0.x;
  out[1] = v0.y;
  out[2] = v0.z;
  out[3] = v0.w;
  out[4] = v1.x;
  out[5] = v1.y;
  out[6] = v1.z;
  out[7] = v1.w;
  out[8] = v2.x;
  out[9] = v2.y;
  out[10] = v2.z;
  out[11] = v2.w;
  out[12] = v3.x;
  out[13] = v3.y;
  out[14] = v3.z;
  out[15] = v3.w;
}

template <int G, bool GATHER, bool PACKED>
__global__ void __launch_bounds__(SCORE_THREADS, SCORE_MIN_BLOCKS)
    index_score_kernel(Dsv41IndexScore a, int dcp_size, int dcp_rank) {
  constexpr int COLS = G * HEADS;
  constexpr int N_TILES = COLS / 16;
  constexpr int S_LD = COLS + SCORE_LD_PAD;
  static_assert(TILE_ROWS * S_LD * sizeof(float) <= TILE_ROWS * ROW_LD * sizeof(uint16_t), "S overlays the K slab");
  __shared__ __align__(32) uint16_t q_s[COLS * ROW_LD];
  __shared__ __align__(32) uint16_t slab_s[SCORE_WARPS][TILE_ROWS * ROW_LD];
  __shared__ float w_s[COLS];

  const int t0 = blockIdx.x * G;
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int slot = a.slot[t0];
  // Plain rows hold one score per visible position; compact candidate rows are indexed by candidate entry instead.
  const int visible_cap = GATHER ? a.cap : min(a.cap, a.stride);

  const int vis0 = min(dcp_local_visible(max((a.pos[t0] + 1) / a.ratio, 0), dcp_size, dcp_rank), visible_cap);
  const int vis1 =
      (G == 2 && t0 + 1 < a.tokens)
          ? min(dcp_local_visible(max((a.pos[t0 + 1] + 1) / a.ratio, 0), dcp_size, dcp_rank), visible_cap)
          : 0;
  const int vis_max = max(vis0, vis1);

  // Candidate rows (G == 1): the valid blocks are a prefix of the row.
  const int *cand_row = nullptr;
  int n_cand = 0;
  if (GATHER) {
    cand_row = a.cand + static_cast<size_t>(t0) * a.cand_blocks;
    int lo = 0;
    int hi = a.cand_blocks;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (cand_row[mid] >= 0) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    n_cand = lo;
  }
  const int rows_limit = GATHER ? min(n_cand * CAND, a.stride) : vis_max;

  if (blockIdx.y == 0 && threadIdx.x < G && t0 + static_cast<int>(threadIdx.x) < a.tokens) {
    const int t = t0 + threadIdx.x;
    const int vis = threadIdx.x == 0 ? vis0 : vis1;
    int length = vis;
    if (GATHER) {
      const int last = n_cand > 0 ? cand_row[n_cand - 1] : 0;
      length = n_cand > 0 ? (n_cand - 1) * CAND + min(max(vis - last * CAND, 0), CAND) : 0;
      length = min(length, a.stride);
    }
    a.lengths[t] = length;
    if (a.block_lengths != nullptr) {
      a.block_lengths[t] = (vis + CAND - 1) / CAND;
    }
  }
  int pos_begin = static_cast<int>(blockIdx.y) * TILE_POSITIONS;
  int pos_end = rows_limit;
  int tile_rows_step = static_cast<int>(gridDim.y) * TILE_POSITIONS;
  if constexpr (GATHER) {
    const int host_rows = min(a.stride, a.cand_blocks * CAND);
    const int host_tiles = max(1, (host_rows + TILE_POSITIONS - 1) / TILE_POSITIONS);
    const int tiles_per_cta = (host_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int tile_begin = static_cast<int>(blockIdx.y) * tiles_per_cta;
    const int tile_end = min(host_tiles, tile_begin + tiles_per_cta);
    pos_begin = tile_begin * TILE_POSITIONS;
    pos_end = min(rows_limit, tile_end * TILE_POSITIONS);
    tile_rows_step = TILE_POSITIONS;
  }
  if (pos_begin >= pos_end) {
    return;
  }

  for (int i = threadIdx.x; i < COLS * ROW_VECS; i += SCORE_THREADS) {
    const int col = i / ROW_VECS;
    const int vec = i % ROW_VECS;
    const int t = t0 + col / HEADS;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (t < a.tokens) {
      val = *reinterpret_cast<const uint4 *>(a.iq + (static_cast<size_t>(t) * HEADS + col % HEADS) * DIM +
                                              vec * HALVES_PER_VEC);
    }
    *reinterpret_cast<uint4 *>(&q_s[col * ROW_LD + vec * HALVES_PER_VEC]) = val;
  }
  if (threadIdx.x < COLS) {
    const int t = t0 + threadIdx.x / HEADS;
    const float w = t < a.tokens ? load1(a.w, a.w_dtype, static_cast<size_t>(t) * HEADS + threadIdx.x % HEADS) : 0.0f;
    w_s[threadIdx.x] = __fmul_rn(w, a.w_scale);
  }
  __syncthreads();

  uint16_t *slab = slab_s[warp];
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  auto fetch = [&](int first, int b0, int b1, uint4 (&rows)[TILE_ROWS / 2]) {
#pragma unroll
    for (int i = 0; i < TILE_ROWS / 2; ++i) {
      const int r = (lane >> 4) + 2 * i;
      const int vec = lane & (ROW_VECS - 1);
      const int j = first + r;
      int krow = -1;
      if constexpr (GATHER) {
        const int blk = (r < CAND) ? b0 : b1;
        if (blk >= 0 && j < rows_limit) {
          const int p = blk * CAND + (r & (CAND - 1));
          krow = p < vis0 ? p : -1;
        }
      } else if (j < vis_max) {
        krow = j;
      }
      rows[i] = zero;
      if (krow >= 0) {
        const size_t row = static_cast<size_t>(slot) * a.cap + krow;
        const int col = vec * HALVES_PER_VEC;
        if constexpr (PACKED) {
          rows[i] = load_packed_index_vec(static_cast<const uint8_t *>(a.kcache) + row * DSV41_PACKED_INDEX_DIM, col);
        } else {
          rows[i] = *reinterpret_cast<const uint4 *>(static_cast<const uint16_t *>(a.kcache) + row * DIM + col);
        }
      }
    }
  };
  int row0 = pos_begin + warp * TILE_ROWS;
  if (row0 >= pos_end) {
    return;
  }
  int cur_b0 = -1;
  int cur_b1 = -1;
  if constexpr (GATHER) {
    const int blk_idx = row0 / CAND;
    cur_b0 = blk_idx < n_cand ? cand_row[blk_idx] : -1;
    cur_b1 = blk_idx + 1 < n_cand ? cand_row[blk_idx + 1] : -1;
  }
  uint4 pending[TILE_ROWS / 2];
  fetch(row0, cur_b0, cur_b1, pending);
  for (; row0 < pos_end; row0 += tile_rows_step) {
#pragma unroll
    for (int i = 0; i < TILE_ROWS / 2; ++i) {
      const int r = (lane >> 4) + 2 * i;
      const int vec = lane & (ROW_VECS - 1);
      *reinterpret_cast<uint4 *>(&slab[r * ROW_LD + vec * HALVES_PER_VEC]) = pending[i];
    }
    __syncwarp();
    int next_b0 = -1;
    int next_b1 = -1;
    if (row0 + tile_rows_step < pos_end) {
      if constexpr (GATHER) {
        const int next_blk = (row0 + tile_rows_step) / CAND;
        next_b0 = next_blk < n_cand ? cand_row[next_blk] : -1;
        next_b1 = next_blk + 1 < n_cand ? cand_row[next_blk + 1] : -1;
      }
      fetch(row0 + tile_rows_step, next_b0, next_b1, pending);
    }

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[K_STEPS];
#pragma unroll
    for (int s = 0; s < K_STEPS; ++s) {
      wmma::load_matrix_sync(af[s], reinterpret_cast<const __half *>(slab) + s * 16, ROW_LD);
    }
    __syncwarp();

    float *S = reinterpret_cast<float *>(slab);
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
      AccFrag acc[DOT_GROUPS];
#pragma unroll
      for (int g = 0; g < DOT_GROUPS; ++g) {
        wmma::fill_fragment(acc[g], 0.0f);
#pragma unroll
        for (int s2 = 0; s2 < STEPS_PER_GROUP; ++s2) {
          const int step = g * STEPS_PER_GROUP + s2;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
          wmma::load_matrix_sync(bf, reinterpret_cast<const __half *>(q_s) + nt * 16 * ROW_LD + step * 16, ROW_LD);
          wmma::mma_sync(acc[g], af[step], bf, acc[g]);
        }
      }
#pragma unroll
      for (int i = 0; i < AccFrag::num_elements; ++i) {
        const float d = __fadd_rn(__fadd_rn(acc[0].x[i], acc[1].x[i]), __fadd_rn(acc[2].x[i], acc[3].x[i]));
        acc[0].x[i] = fmaxf(d, 0.0f);
      }
      wmma::store_matrix_sync(S + nt * 16, acc[0], S_LD, wmma::mem_row_major);
    }
    __syncwarp();

    const int er = lane & 15;
    const int eg = lane >> 4;
    const bool active = eg < G;
    const int t = t0 + (active ? eg : 0);
    const int vis_l = (G == 2 && eg == 1) ? vis1 : vis0;
    float score = 0.0f;
    if (active) {
#pragma unroll
      for (int h = 0; h < HEADS; ++h) {
        score = fmaf(S[er * S_LD + eg * HEADS + h], w_s[eg * HEADS + h], score);
      }
    }
    const int j = row0 + er;
    const bool live = active && t < a.tokens;
    if constexpr (GATHER) {
      if (live && j < pos_end) {
        const int blk = (er < CAND) ? cur_b0 : cur_b1;
        if (blk >= 0) {
          const int p = blk * CAND + (er & (CAND - 1));
          a.scores[static_cast<size_t>(t) * a.stride + j] = p < vis_l ? score : -pos_inf();
        }
      }
    } else if (live && j < vis_l) {
      a.scores[static_cast<size_t>(t) * a.stride + j] = score;
    }

    if constexpr (!GATHER) {
      if (a.block_scores != nullptr) {
        float m = (live && j < vis_l) ? score : -pos_inf();
        m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, 1));
        m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, 2));
        m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, 4));
        if ((lane & (CAND - 1)) == 0 && live) {
          const int block = (row0 + (lane & CAND)) / CAND;
          if (block < (vis_l + CAND - 1) / CAND) {
            const size_t block_stride = static_cast<size_t>((a.stride + CAND - 1) / CAND);
            a.block_scores[static_cast<size_t>(t) * block_stride + block] = block == (vis_l - 1) / CAND ? pos_inf() : m;
          }
        }
      }
    }
    cur_b0 = next_b0;
    cur_b1 = next_b1;
    __syncwarp();
  }
}

template <bool GATHER>
__global__ void __launch_bounds__(MMA_THREADS, MMA_MIN_BLOCKS)
    index_score_packed_mma884_kernel(Dsv41IndexScore a, int dcp_size, int dcp_rank) {
  __shared__ __align__(32) uint4 q_s[MMA_Q_VECS];
  __shared__ __align__(32) float s_slab[MMA_WARPS][CAND * v100_ks_idx::KS_S_LD];
  __shared__ float w_s[HEADS];

  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int t0 = static_cast<int>(blockIdx.x);
  const int slot = a.slot[t0];
  const int visible_cap = GATHER ? a.cap : min(a.cap, a.stride);
  const int vis0 = min(dcp_local_visible(max((a.pos[t0] + 1) / a.ratio, 0), dcp_size, dcp_rank), visible_cap);

  const int *cand_row = nullptr;
  int n_cand = 0;
  if constexpr (GATHER) {
    cand_row = a.cand + static_cast<size_t>(t0) * a.cand_blocks;
    int lo = 0;
    int hi = a.cand_blocks;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (cand_row[mid] >= 0) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    n_cand = lo;
  }
  const int rows_limit = GATHER ? min(n_cand * CAND, a.stride) : vis0;

  if (blockIdx.y == 0 && tid == 0) {
    int length = vis0;
    if constexpr (GATHER) {
      const int last = n_cand > 0 ? cand_row[n_cand - 1] : 0;
      length = n_cand > 0 ? (n_cand - 1) * CAND + min(max(vis0 - last * CAND, 0), CAND) : 0;
      length = min(length, a.stride);
    }
    a.lengths[t0] = length;
    if (a.block_lengths != nullptr) {
      a.block_lengths[t0] = (vis0 + CAND - 1) / CAND;
    }
  }

  int pos_begin = static_cast<int>(blockIdx.y) * MMA_TILE_POSITIONS;
  int pos_end = rows_limit;
  int step_rows = static_cast<int>(gridDim.y) * MMA_TILE_POSITIONS;
  if constexpr (GATHER) {
    const int host_rows = min(a.stride, a.cand_blocks * CAND);
    const int host_tiles = max(1, (host_rows + MMA_TILE_POSITIONS - 1) / MMA_TILE_POSITIONS);
    const int tiles_per_cta = (host_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int tile_begin = static_cast<int>(blockIdx.y) * tiles_per_cta;
    const int tile_end = min(host_tiles, tile_begin + tiles_per_cta);
    pos_begin = tile_begin * MMA_TILE_POSITIONS;
    pos_end = min(rows_limit, tile_end * MMA_TILE_POSITIONS);
    step_rows = MMA_TILE_POSITIONS;
  }
  if (pos_begin >= pos_end) {
    return;
  }

  const uint4 *iq_base = reinterpret_cast<const uint4 *>(a.iq + static_cast<size_t>(t0) * HEADS * DIM);
#pragma unroll
  for (int it = 0; it < (HEADS * ROW_VECS) / MMA_THREADS; ++it) {
    const int idx = tid + it * MMA_THREADS;
    const int col = idx / ROW_VECS;
    const int vec = idx % ROW_VECS;
    q_s[v100_ks_idx::ks_q_vec_offset(col) + vec] = iq_base[idx];
  }
  if (tid < HEADS) {
    w_s[tid] = __fmul_rn(load1(a.w, a.w_dtype, static_cast<size_t>(t0) * HEADS + tid), a.w_scale);
  }
  __syncthreads();

  int row0 = pos_begin + warp * CAND;
  if (row0 >= pos_end) {
    return;
  }

  const int my_row = v100_sm70::mma884_a_row(lane);
  const int my_grp = (lane >> 2) & 3;
  const int head_q = v100_sm70::mma884_b_col(lane);
  const uint8_t *kslot =
      static_cast<const uint8_t *>(a.kcache) + static_cast<size_t>(slot) * a.cap * DSV41_PACKED_INDEX_DIM;
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  auto fetch_block = [&](int first, int &blk_out, uint4 &codes_out, uint32_t &e8m0_out) {
    int krow = -1;
    if constexpr (GATHER) {
      const int blk_idx = first / CAND;
      blk_out = blk_idx < n_cand ? cand_row[blk_idx] : -1;
      if (blk_out >= 0) {
        const int p = blk_out * CAND + my_row;
        krow = p < vis0 ? p : -1;
      }
    } else {
      blk_out = first / CAND;
      const int p = first + my_row;
      krow = p < vis0 ? p : -1;
    }
    if (krow >= 0) {
      const uint8_t *kp = kslot + static_cast<size_t>(krow) * DSV41_PACKED_INDEX_DIM;
      codes_out = *reinterpret_cast<const uint4 *>(kp + my_grp * 16);
      e8m0_out = static_cast<uint32_t>(kp[INDEX_CODE_BYTES + my_grp]);
    } else {
      codes_out = zero;
      e8m0_out = 0u;
    }
  };

  int cur_blk = -1;
  uint4 cur_codes = zero;
  uint32_t cur_e8m0 = 0u;
  fetch_block(row0, cur_blk, cur_codes, cur_e8m0);

  float *s_warp = s_slab[warp];
  const int r0 = v100_sm70::mma884_c_row(lane, 0);
  const int r2 = r0 + 2;
  const int h_base = v100_sm70::mma884_c_col(lane, 0);
  float *row_scores = a.scores + static_cast<size_t>(t0) * a.stride;
  const uint4 *q_ptr = &q_s[v100_ks_idx::ks_q_vec_offset(head_q)];
  const int src0 = (lane & ~0xc) | (0 << 2);
  const int src1 = (lane & ~0xc) | (1 << 2);
  const int src2 = (lane & ~0xc) | (2 << 2);
  const int src3 = (lane & ~0xc) | (3 << 2);

  for (; row0 < pos_end; row0 += step_rows) {
    uint32_t ka[16];
    decode_packed_index_group(cur_codes, cur_e8m0, ka);
    const int blk = cur_blk;
    const int next_row0 = row0 + step_rows;
    if (next_row0 < pos_end) {
      fetch_block(next_row0, cur_blk, cur_codes, cur_e8m0);
    }

    float sum01[8] = {};
    float tmp[8] = {};
#pragma unroll
    for (int s2 = 0; s2 < 4; ++s2) {
      const uint4 qb = q_ptr[s2];
      const uint32_t a0 = __shfl_sync(FULL_MASK, ka[4 * s2 + 0], src0);
      const uint32_t a1 = __shfl_sync(FULL_MASK, ka[4 * s2 + 1], src0);
      v100_sm70::mma_m8n8k4_rc(sum01, a0, a1, qb.x, qb.y);
      const uint32_t a2 = __shfl_sync(FULL_MASK, ka[4 * s2 + 2], src0);
      const uint32_t a3 = __shfl_sync(FULL_MASK, ka[4 * s2 + 3], src0);
      v100_sm70::mma_m8n8k4_rc(sum01, a2, a3, qb.z, qb.w);
    }
    asm volatile("" ::: "memory");
#pragma unroll
    for (int s2 = 0; s2 < 4; ++s2) {
      const uint4 qb = q_ptr[4 + s2];
      const uint32_t a0 = __shfl_sync(FULL_MASK, ka[4 * s2 + 0], src1);
      const uint32_t a1 = __shfl_sync(FULL_MASK, ka[4 * s2 + 1], src1);
      v100_sm70::mma_m8n8k4_rc(tmp, a0, a1, qb.x, qb.y);
      const uint32_t a2 = __shfl_sync(FULL_MASK, ka[4 * s2 + 2], src1);
      const uint32_t a3 = __shfl_sync(FULL_MASK, ka[4 * s2 + 3], src1);
      v100_sm70::mma_m8n8k4_rc(tmp, a2, a3, qb.z, qb.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sum01[i] = __fadd_rn(sum01[i], tmp[i]);
      tmp[i] = 0.0f;
    }
    asm volatile("" ::: "memory");
    float sum23[8] = {};
#pragma unroll
    for (int s2 = 0; s2 < 4; ++s2) {
      const uint4 qb = q_ptr[8 + s2];
      const uint32_t a0 = __shfl_sync(FULL_MASK, ka[4 * s2 + 0], src2);
      const uint32_t a1 = __shfl_sync(FULL_MASK, ka[4 * s2 + 1], src2);
      v100_sm70::mma_m8n8k4_rc(sum23, a0, a1, qb.x, qb.y);
      const uint32_t a2 = __shfl_sync(FULL_MASK, ka[4 * s2 + 2], src2);
      const uint32_t a3 = __shfl_sync(FULL_MASK, ka[4 * s2 + 3], src2);
      v100_sm70::mma_m8n8k4_rc(sum23, a2, a3, qb.z, qb.w);
    }
    asm volatile("" ::: "memory");
#pragma unroll
    for (int s2 = 0; s2 < 4; ++s2) {
      const uint4 qb = q_ptr[12 + s2];
      const uint32_t a0 = __shfl_sync(FULL_MASK, ka[4 * s2 + 0], src3);
      const uint32_t a1 = __shfl_sync(FULL_MASK, ka[4 * s2 + 1], src3);
      v100_sm70::mma_m8n8k4_rc(tmp, a0, a1, qb.x, qb.y);
      const uint32_t a2 = __shfl_sync(FULL_MASK, ka[4 * s2 + 2], src3);
      const uint32_t a3 = __shfl_sync(FULL_MASK, ka[4 * s2 + 3], src3);
      v100_sm70::mma_m8n8k4_rc(tmp, a2, a3, qb.z, qb.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sum01[i] = fmaxf(__fadd_rn(sum01[i], __fadd_rn(sum23[i], tmp[i])), 0.0f);
    }
    *reinterpret_cast<float2 *>(&s_warp[r0 * v100_ks_idx::KS_S_LD + h_base]) = make_float2(sum01[0], sum01[1]);
    *reinterpret_cast<float2 *>(&s_warp[r2 * v100_ks_idx::KS_S_LD + h_base]) = make_float2(sum01[2], sum01[3]);
    *reinterpret_cast<float2 *>(&s_warp[r0 * v100_ks_idx::KS_S_LD + h_base + 4]) = make_float2(sum01[4], sum01[5]);
    *reinterpret_cast<float2 *>(&s_warp[r2 * v100_ks_idx::KS_S_LD + h_base + 4]) = make_float2(sum01[6], sum01[7]);
    __syncwarp();

    float score = 0.0f;
    if (lane < CAND) {
      const float *s_row = &s_warp[lane * v100_ks_idx::KS_S_LD];
#pragma unroll
      for (int h = 0; h < HEADS; ++h) {
        score = fmaf(s_row[h], w_s[h], score);
      }
    }

    float out_val = score;
    if constexpr (GATHER) {
      const int p = blk >= 0 ? blk * CAND + lane : vis0;
      out_val = p < vis0 ? score : -pos_inf();
    }
    const float s1 = __shfl_xor_sync(FULL_MASK, out_val, 1);
    const float s2 = __shfl_xor_sync(FULL_MASK, out_val, 2);
    const float s3 = __shfl_xor_sync(FULL_MASK, out_val, 3);
    if (lane < CAND) {
      const int j = row0 + lane;
      const int j_quad = row0 + (lane & ~3);
      float *dst4 = row_scores + j_quad;
      if constexpr (GATHER) {
        if (blk >= 0) {
          if (j_quad + 4 <= pos_end && (reinterpret_cast<uintptr_t>(dst4) & 15u) == 0u) {
            if ((lane & 3) == 0) {
              *reinterpret_cast<float4 *>(dst4) = make_float4(out_val, s1, s2, s3);
            }
          } else if (j < pos_end) {
            row_scores[j] = out_val;
          }
        }
      } else {
        if (j_quad + 4 <= vis0 && (reinterpret_cast<uintptr_t>(dst4) & 15u) == 0u) {
          if ((lane & 3) == 0) {
            *reinterpret_cast<float4 *>(dst4) = make_float4(out_val, s1, s2, s3);
          }
        } else if (j < vis0) {
          row_scores[j] = out_val;
        }
      }
    }

    if constexpr (!GATHER) {
      if (a.block_scores != nullptr) {
        float m = (lane < CAND && row0 + lane < vis0) ? score : -pos_inf();
        m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, 1));
        m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, 2));
        m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, 4));
        if (lane == 0 && row0 < vis0) {
          const int block = row0 / CAND;
          const int last_block = (vis0 - 1) / CAND;
          const size_t block_stride = static_cast<size_t>((a.stride + CAND - 1) / CAND);
          a.block_scores[static_cast<size_t>(t0) * block_stride + block] = (block == last_block) ? pos_inf() : m;
        }
      }
    }
    __syncwarp();
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// topk

// Total order of f32 values as unsigned keys; -0 and +0 share a key so the index breaks their tie.
__device__ __forceinline__ uint32_t order_key(float value) {
  const uint32_t bits = value == 0.0f ? 0u : __float_as_uint(value);
  return (bits & SIGN_BIT) ? ~bits : (bits | SIGN_BIT);
}

__device__ __forceinline__ uint32_t warp_inclusive_scan(uint32_t v, int lane) {
#pragma unroll
  for (int o = 1; o < WARP; o <<= 1) {
    const uint32_t up = __shfl_up_sync(FULL_MASK, v, o);
    if (lane >= o) {
      v += up;
    }
  }
  return v;
}

struct TopkShared {
  uint32_t histogram[TOPK_BINS * HIST_COPIES];
  uint32_t warp_counts[TOPK_WARPS];
  uint32_t prefix;
  uint32_t remaining;
  uint32_t greater_seen;
  uint32_t equal_seen;
  uint32_t chunk_total;
  uint32_t valid;
  uint32_t done;
};

// Radix select of the k-th best key of `length` > k keys: leaves the pivot key in sh.prefix and the number of entries equal to
// it that make the cut in sh.remaining. Four byte-wide passes over the keys; FUSED_PASS0 reuses pass-0 histogram.
template <bool FUSED_PASS0 = false, class KeyFn>
__device__ __forceinline__ void topk_radix(KeyFn key_of, int length, int k, TopkShared &sh) {
  const int tx = threadIdx.x;
  const int lane = tx % WARP;
  const int warp = tx / WARP;
  if constexpr (!FUSED_PASS0) {
    if (tx == 0) {
      sh.prefix = 0u;
      sh.remaining = static_cast<uint32_t>(k);
      sh.done = 0u;
    }
    __syncthreads();
  }
#pragma unroll
  for (int pass = 0; pass < RADIX_PASSES; ++pass) {
    const int shift = RADIX_TOP_SHIFT - pass * RADIX_BITS;
    const uint32_t prefix = sh.prefix;
    if (!FUSED_PASS0 || pass > 0) {
      for (int word = tx; word < TOPK_BINS * HIST_COPIES; word += TOPK_THREADS) {
        sh.histogram[word] = 0u;
      }
      __syncthreads();
      const uint32_t prefix_mask = pass == 0 ? 0u : (~0u << (shift + RADIX_BITS));
      // Scores cluster in a few bins, so the histogram has a copy per lane group: lanes of one warp that share a bin
      // land on different banks (and at most four of them on the same word).
#pragma unroll 4
      for (int i = tx; i < length; i += TOPK_THREADS) {
        const uint32_t key = key_of(i);
        if ((key & prefix_mask) == prefix) {
          atomicAdd(&sh.histogram[((key >> shift) & TOPK_BIN_MASK) * HIST_COPIES + (lane & (HIST_COPIES - 1))], 1u);
        }
      }
      __syncthreads();
    }
    // The cut bin is the highest one whose count from the top reaches `remaining`: each lane of warp 0 owns eight bins, a
    // suffix scan over the lanes finds the lane that holds it, and that lane walks its bins.
    if (warp == 0) {
      uint32_t count[BINS_PER_LANE];
      uint32_t lane_sum = 0u;
#pragma unroll
      for (int b = 0; b < BINS_PER_LANE; ++b) {
        count[b] = 0u;
#pragma unroll
        for (int c = 0; c < HIST_COPIES; ++c) {
          count[b] += sh.histogram[(lane * BINS_PER_LANE + b) * HIST_COPIES + c];
        }
        lane_sum += count[b];
      }
      uint32_t from_here = lane_sum;
#pragma unroll
      for (int o = 1; o < WARP; o <<= 1) {
        const uint32_t above_lanes = __shfl_down_sync(FULL_MASK, from_here, o);
        if (lane + o < WARP) {
          from_here += above_lanes;
        }
      }
      const uint32_t remaining = sh.remaining;
      const uint32_t above = from_here - lane_sum;
      if (from_here >= remaining && above < remaining) {
        uint32_t left = remaining - above;
        for (int b = BINS_PER_LANE - 1; b >= 0; --b) {
          if (left > count[b]) {
            left -= count[b];
          } else {
            const uint32_t new_prefix = prefix | (static_cast<uint32_t>(lane * BINS_PER_LANE + b) << shift);
            sh.prefix = new_prefix;
            sh.remaining = left;
            // Guard new_prefix != 0u so 0u padding in merge or compact buffers is never emitted as a tie.
            if (left == count[b] && new_prefix != 0u) {
              sh.done = 1u;
            }
            break;
          }
        }
      }
    }
    __syncthreads();
    if (sh.done != 0u) {
      break;
    }
  }
}

// Everything above the pivot is in, plus the first `ties` entries equal to it; emit(slot, position) gets the picks with the
// slots following position order. A thread owns COMPACT_ITEMS consecutive entries per round.
template <class Load4Fn, class EmitFn>
__device__ __forceinline__ void topk_compact_impl(Load4Fn load4, int length, uint32_t pivot, uint32_t ties,
                                                  EmitFn emit, TopkShared &sh) {
  const int tx = threadIdx.x;
  const int lane = tx % WARP;
  const int warp = tx / WARP;
  if (tx == 0) {
    sh.greater_seen = 0u;
    sh.equal_seen = 0u;
  }
  __syncthreads();
  for (int base = 0; base < length; base += COMPACT_CHUNK) {
    const int first = base + tx * COMPACT_ITEMS;
    uint32_t keys[COMPACT_ITEMS];
    load4(first, keys);
    uint32_t packed = 0u;
#pragma unroll
    for (int j = 0; j < COMPACT_ITEMS; ++j) {
      const bool live = first + j < length;
      packed += (live && keys[j] > pivot ? (1u << COUNT_SHIFT) : 0u) + (live && keys[j] == pivot ? 1u : 0u);
    }
    const uint32_t inclusive = warp_inclusive_scan(packed, lane);
    if (lane == WARP - 1) {
      sh.warp_counts[warp] = inclusive;
    }
    __syncthreads();
    if (warp == 0) {
      const uint32_t total = warp_inclusive_scan(sh.warp_counts[lane], lane);
      sh.warp_counts[lane] = total - sh.warp_counts[lane];
      if (lane == WARP - 1) {
        sh.chunk_total = total;
      }
    }
    __syncthreads();
    const uint32_t before = sh.warp_counts[warp] + inclusive - packed;
    const uint32_t chunk_total = sh.chunk_total;
    uint32_t greater_seen = sh.greater_seen + (before >> COUNT_SHIFT);
    uint32_t equal_seen = sh.equal_seen + (before & COUNT_MASK);
#pragma unroll
    for (int j = 0; j < COMPACT_ITEMS; ++j) {
      if (first + j < length) {
        if (keys[j] > pivot) {
          emit(static_cast<int>(greater_seen + min(equal_seen, ties)), first + j);
          ++greater_seen;
        } else if (keys[j] == pivot) {
          if (equal_seen < ties) {
            emit(static_cast<int>(greater_seen + equal_seen), first + j);
          }
          ++equal_seen;
        }
      }
    }
    __syncthreads();
    if (tx == 0) {
      sh.greater_seen += chunk_total >> COUNT_SHIFT;
      sh.equal_seen += chunk_total & COUNT_MASK;
    }
    __syncthreads();
  }
}

template <class KeyFn, class EmitFn>
__device__ __forceinline__ void topk_compact(KeyFn key_of, int length, uint32_t pivot, uint32_t ties, EmitFn emit,
                                             TopkShared &sh) {
  auto load4 = [&](int first, uint32_t (&keys)[COMPACT_ITEMS]) {
#pragma unroll
    for (int j = 0; j < COMPACT_ITEMS; ++j) {
      keys[j] = (first + j < length) ? key_of(first + j) : 0u;
    }
  };
  topk_compact_impl(load4, length, pivot, ties, emit, sh);
}

template <class EmitFn>
__device__ __forceinline__ void topk_compact_smem(const uint32_t *keys_s, int length, uint32_t pivot, uint32_t ties,
                                                  EmitFn emit, TopkShared &sh) {
  auto load4 = [&](int first, uint32_t (&keys)[COMPACT_ITEMS]) {
    if (first < length) {
      const uint4 v = *reinterpret_cast<const uint4 *>(&keys_s[first]);
      keys[0] = v.x;
      keys[1] = v.y;
      keys[2] = v.z;
      keys[3] = v.w;
    } else {
      keys[0] = 0u;
      keys[1] = 0u;
      keys[2] = 0u;
      keys[3] = 0u;
    }
  };
  topk_compact_impl(load4, length, pivot, ties, emit, sh);
}

template <bool WRITE_SCORES>
__global__ void __launch_bounds__(TOPK_THREADS) topk_kernel(Dsv41Topk a, float *selected_scores) {
  __shared__ TopkShared sh;
  const int row = blockIdx.x;
  const int tx = threadIdx.x;
  const int length = min(max(a.lengths[row], 0), a.stride);
  const float *scores = a.scores + static_cast<size_t>(row) * a.stride;
  int *out = a.selected + static_cast<size_t>(row) * a.k;
  float *out_s = WRITE_SCORES ? selected_scores + static_cast<size_t>(row) * a.k : nullptr;
  const int *map = a.block_map != nullptr ? a.block_map + static_cast<size_t>(row) * a.map_stride : nullptr;
  auto mapped = [&](int i) { return map != nullptr ? map[i / CAND] * CAND + i % CAND : i; };

  if (length <= a.k) {
    for (int i = tx; i < a.k; i += TOPK_THREADS) {
      out[i] = i < length ? mapped(i) : -1;
      if constexpr (WRITE_SCORES) {
        out_s[i] = i < length ? scores[i] : -pos_inf();
      }
    }
    return;
  }
  auto key_of = [&](int i) { return order_key(scores[i]); };
  topk_radix(key_of, length, a.k, sh);
  const uint32_t pivot = sh.prefix;
  const uint32_t ties = sh.remaining;
  topk_compact(
      key_of, length, pivot, ties,
      [&](int slot, int i) {
        out[slot] = mapped(i);
        if constexpr (WRITE_SCORES) {
          out_s[slot] = scores[i];
        }
      },
      sh);
}

template <bool WRITE_SCORES>
__global__ void __launch_bounds__(TOPK_THREADS, 1) topk_smem_kernel(Dsv41Topk a, float *selected_scores) {
  __shared__ TopkShared sh;
  extern __shared__ uint4 keys_s_vec[];
  uint32_t *keys_s = reinterpret_cast<uint32_t *>(keys_s_vec);
  const int row = blockIdx.x;
  const int tx = threadIdx.x;
  const int lane = tx % WARP;
  const int length = min(max(a.lengths[row], 0), a.stride);
  const float *scores = a.scores + static_cast<size_t>(row) * a.stride;
  int *out = a.selected + static_cast<size_t>(row) * a.k;
  float *out_s = WRITE_SCORES ? selected_scores + static_cast<size_t>(row) * a.k : nullptr;
  const int *map = a.block_map != nullptr ? a.block_map + static_cast<size_t>(row) * a.map_stride : nullptr;
  auto mapped = [&](int i) { return map != nullptr ? map[i / CAND] * CAND + i % CAND : i; };

  if (length <= a.k) {
    for (int i = tx; i < a.k; i += TOPK_THREADS) {
      out[i] = i < length ? mapped(i) : -1;
      if constexpr (WRITE_SCORES) {
        out_s[i] = i < length ? scores[i] : -pos_inf();
      }
    }
    return;
  }
  for (int word = tx; word < TOPK_BINS * HIST_COPIES; word += TOPK_THREADS) {
    sh.histogram[word] = 0u;
  }
  if (tx == 0) {
    sh.prefix = 0u;
    sh.remaining = static_cast<uint32_t>(a.k);
    sh.done = 0u;
  }
  __syncthreads();
  for (int i = tx; i < length; i += TOPK_THREADS) {
    const uint32_t key = order_key(scores[i]);
    keys_s[i] = key;
    atomicAdd(&sh.histogram[((key >> RADIX_TOP_SHIFT) & TOPK_BIN_MASK) * HIST_COPIES + (lane & (HIST_COPIES - 1))],
              1u);
  }
  const int padded_len = ((length + COMPACT_ITEMS - 1) / COMPACT_ITEMS) * COMPACT_ITEMS;
  if (tx < padded_len - length) {
    keys_s[length + tx] = 0u;
  }
  __syncthreads();
  auto key_of = [&](int i) { return keys_s[i]; };
  topk_radix<true>(key_of, length, a.k, sh);
  const uint32_t pivot = sh.prefix;
  const uint32_t ties = sh.remaining;
  topk_compact_smem(
      keys_s, length, pivot, ties,
      [&](int slot, int i) {
        out[slot] = mapped(i);
        if constexpr (WRITE_SCORES) {
          out_s[slot] = scores[i];
        }
      },
      sh);
}

template <bool WRITE_SCORES>
__global__ void __launch_bounds__(TOPK_THREADS, 1)
    topk_from_blocks_kernel(Dsv41Topk a, int32_t max_blocks, float *selected_scores) {
  __shared__ TopkShared sh;
  extern __shared__ uint4 keys_s_vec[];
  uint32_t *keys_s = reinterpret_cast<uint32_t *>(keys_s_vec);
  const int row = blockIdx.x;
  const int tx = threadIdx.x;
  const int lane = tx % WARP;
  const int warp = tx / WARP;
  const int vis = min(max(a.lengths[row], 0), a.stride);
  const int *block_ids = a.block_map + static_cast<size_t>(row) * a.map_stride;
  const float *scores = a.scores + static_cast<size_t>(row) * a.stride;
  int *out = a.selected + static_cast<size_t>(row) * a.k;
  float *out_s = WRITE_SCORES ? selected_scores + static_cast<size_t>(row) * a.k : nullptr;

  const int block_cap = min(max_blocks, a.map_stride);
  int lo = 0;
  int hi = block_cap;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (block_ids[mid] >= 0) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const int num_blocks = vis > 0 ? lo : 0;
  int compact_len = 0;
  if (num_blocks > 0) {
    const int last_blk = block_ids[num_blocks - 1];
    compact_len = (num_blocks - 1) * CAND + min(max(vis - last_blk * CAND, 0), CAND);
  }

  if (compact_len <= a.k) {
    for (int i = tx; i < a.k; i += TOPK_THREADS) {
      if (i < compact_len) {
        const int p = block_ids[i / CAND] * CAND + (i & (CAND - 1));
        out[i] = p;
        if constexpr (WRITE_SCORES) {
          out_s[i] = scores[p];
        }
      } else {
        out[i] = -1;
        if constexpr (WRITE_SCORES) {
          out_s[i] = -pos_inf();
        }
      }
    }
    return;
  }

  for (int word = tx; word < TOPK_BINS * HIST_COPIES; word += TOPK_THREADS) {
    sh.histogram[word] = 0u;
  }
  if (tx == 0) {
    sh.prefix = 0u;
    sh.remaining = static_cast<uint32_t>(a.k);
    sh.done = 0u;
  }
  __syncthreads();

  constexpr int BLOCKS_PER_ITER = TOPK_THREADS / CAND;
  constexpr int WARP_BLOCKS = WARP / CAND;
  const int total_block_iters = (num_blocks + BLOCKS_PER_ITER - 1) / BLOCKS_PER_ITER;
  for (int r = 0; r < total_block_iters; ++r) {
    const int bi_warp = r * BLOCKS_PER_ITER + warp * WARP_BLOCKS;
    const int my_bi = bi_warp + (lane >> 3);
    const int load_bi = bi_warp + lane;
    const int loaded_blk = (lane < WARP_BLOCKS && load_bi < num_blocks) ? __ldg(&block_ids[load_bi]) : -1;
    const int blk = __shfl_sync(FULL_MASK, loaded_blk, lane >> 3);
    const int i = my_bi * CAND + (lane & (CAND - 1));
    if (i < compact_len && blk >= 0) {
      const int p = blk * CAND + (lane & (CAND - 1));
      const uint32_t key = order_key(__ldg(&scores[p]));
      keys_s[i] = key;
      atomicAdd(&sh.histogram[((key >> RADIX_TOP_SHIFT) & TOPK_BIN_MASK) * HIST_COPIES + (lane & (HIST_COPIES - 1))],
                1u);
    }
  }
  const int padded_len = ((compact_len + COMPACT_ITEMS - 1) / COMPACT_ITEMS) * COMPACT_ITEMS;
  if (tx < padded_len - compact_len) {
    keys_s[compact_len + tx] = 0u;
  }
  __syncthreads();

  auto key_of = [&](int i) { return keys_s[i]; };
  topk_radix<true>(key_of, compact_len, a.k, sh);
  const uint32_t pivot = sh.prefix;
  const uint32_t ties = sh.remaining;
  topk_compact_smem(
      keys_s, compact_len, pivot, ties,
      [&](int slot, int i) {
        const int p = __ldg(&block_ids[i / CAND]) * CAND + (i & (CAND - 1));
        out[slot] = p;
        if constexpr (WRITE_SCORES) {
          out_s[slot] = scores[p];
        }
      },
      sh);
}

// Stage one of the split top-k: block (split, row) selects the best k of its chunk of SPLIT_CHUNK scores and leaves their keys
// and indices, in index order and padded with index -1, in work[(row * splits + split) * 2 * k ...].
__global__ void __launch_bounds__(TOPK_THREADS, 1) topk_chunk_kernel(Dsv41Topk a) {
  __shared__ TopkShared sh;
  __shared__ __align__(16) uint32_t keys_s[SPLIT_CHUNK];
  const int split = blockIdx.x;
  const int row = blockIdx.y;
  const int tx = threadIdx.x;
  const int lane = tx % WARP;
  const int work_k = a.k;
  const int length = min(max(a.lengths[row], 0), min(a.stride, a.splits * SPLIT_CHUNK));
  const int begin = split * SPLIT_CHUNK;
  const int local = max(0, min(length - begin, SPLIT_CHUNK));
  uint32_t *work_keys = a.work + (static_cast<size_t>(row) * a.splits + split) * 2 * work_k;
  int32_t *work_idx = reinterpret_cast<int32_t *>(work_keys + work_k);
  const float *scores = a.scores + static_cast<size_t>(row) * a.stride + begin;
  if (local <= a.k) {
    for (int j = tx; j < a.k; j += TOPK_THREADS) {
      work_keys[j] = j < local ? order_key(scores[j]) : 0u;
      work_idx[j] = j < local ? begin + j : -1;
    }
    return;
  }
  for (int word = tx; word < TOPK_BINS * HIST_COPIES; word += TOPK_THREADS) {
    sh.histogram[word] = 0u;
  }
  if (tx == 0) {
    sh.prefix = 0u;
    sh.remaining = static_cast<uint32_t>(a.k);
    sh.done = 0u;
  }
  __syncthreads();
  for (int i = tx; i < local; i += TOPK_THREADS) {
    const uint32_t key = order_key(scores[i]);
    keys_s[i] = key;
    atomicAdd(&sh.histogram[((key >> RADIX_TOP_SHIFT) & TOPK_BIN_MASK) * HIST_COPIES + (lane & (HIST_COPIES - 1))],
              1u);
  }
  const int padded_local = ((local + COMPACT_ITEMS - 1) / COMPACT_ITEMS) * COMPACT_ITEMS;
  if (tx < padded_local - local) {
    keys_s[local + tx] = 0u;
  }
  __syncthreads();
  auto key_of = [&](int i) { return keys_s[i]; };
  topk_radix<true>(key_of, local, a.k, sh);
  const uint32_t pivot = sh.prefix;
  const uint32_t ties = sh.remaining;
  topk_compact_smem(
      keys_s, local, pivot, ties,
      [&](int slot, int i) {
        work_keys[slot] = keys_s[i];
        work_idx[slot] = begin + i;
      },
      sh);
}

// Stage two: one block per row picks the best k of the splits * k candidates. The candidates are in index order (chunks
// ascend, each chunk's list ascends), so the same compaction yields the final ascending list.
template <bool WRITE_SCORES>
__global__ void __launch_bounds__(TOPK_THREADS, 1) topk_merge_kernel(Dsv41Topk a, float *selected_scores) {
  __shared__ TopkShared sh;
  extern __shared__ uint4 keys_s_vec[];
  uint32_t *keys_s = reinterpret_cast<uint32_t *>(keys_s_vec);
  const int row = blockIdx.x;
  const int tx = threadIdx.x;
  const int work_k = a.k;
  const int entries = a.splits * work_k;
  const int padded_entries = ((entries + COMPACT_ITEMS - 1) / COMPACT_ITEMS) * COMPACT_ITEMS;
  const uint32_t *row_work = a.work + static_cast<size_t>(row) * a.splits * 2 * work_k;
  const int *map = a.block_map != nullptr ? a.block_map + static_cast<size_t>(row) * a.map_stride : nullptr;
  const float *scores = WRITE_SCORES ? a.scores + static_cast<size_t>(row) * a.stride : nullptr;
  int *out = a.selected + static_cast<size_t>(row) * a.k;
  float *out_s = WRITE_SCORES ? selected_scores + static_cast<size_t>(row) * a.k : nullptr;
  auto at = [&](int e, int field) {
    return row_work[(e / work_k) * 2 * work_k + field * work_k + e % work_k];
  };
  if (tx == 0) {
    sh.valid = 0u;
  }
  __syncthreads();
  for (int base = 0; base < padded_entries; base += TOPK_THREADS) {
    const int e = base + tx;
    const bool live = e < entries && static_cast<int32_t>(at(e, 1)) >= 0;
    if (e < padded_entries) {
      keys_s[e] = live ? at(e, 0) : 0u;
    }
    const int live_count = __syncthreads_count(live);
    if (tx == 0) {
      sh.valid += static_cast<uint32_t>(live_count);
    }
  }
  for (int j = tx; j < a.k; j += TOPK_THREADS) {
    out[j] = -1;
    if constexpr (WRITE_SCORES) {
      out_s[j] = -pos_inf();
    }
  }
  __syncthreads();
  auto key_of = [&](int e) { return keys_s[e]; };
  // Up to k candidates: take them all (pivot 0 is below every live key, no ties).
  uint32_t pivot = 0u;
  uint32_t ties = 0u;
  if (sh.valid > static_cast<uint32_t>(a.k)) {
    topk_radix(key_of, entries, a.k, sh);
    pivot = sh.prefix;
    ties = sh.remaining;
  }
  topk_compact_smem(
      keys_s, entries, pivot, ties,
      [&](int slot, int e) {
        const int i = static_cast<int32_t>(at(e, 1));
        out[slot] = map != nullptr ? map[i / CAND] * CAND + i % CAND : i;
        if constexpr (WRITE_SCORES) {
          out_s[slot] = scores[i];
        }
      },
      sh);
}

// Merges two k-entry island top-k lists (k <= 512) into the exact global top-k and keeps this island's local entries.
__global__ void __launch_bounds__(TOPK_THREADS, 1)
    dcp2_topk_merge_kernel(const int32_t *__restrict__ idx_local, const float *__restrict__ scores_local,
                           const int32_t *__restrict__ idx_remote, const float *__restrict__ scores_remote,
                           int32_t *__restrict__ out_local_filtered, int k, int dcp_rank) {
  __shared__ TopkShared sh;
  __shared__ uint32_t keys_s[2 * SPLIT_MAX_K];
  __shared__ int32_t local_s[2 * SPLIT_MAX_K];
  __shared__ int32_t global_s[2 * SPLIT_MAX_K];
  __shared__ uint8_t is_mine_s[2 * SPLIT_MAX_K];
  __shared__ int32_t win_local_s[SPLIT_MAX_K];
  __shared__ int32_t win_count_s;

  const int row = blockIdx.x;
  const int tx = threadIdx.x;
  const int total = 2 * k;
  const int peer_rank = dcp_rank ^ 1;

  if (tx == 0) {
    sh.valid = 0u;
    win_count_s = 0;
  }
  __syncthreads();

  const size_t base = static_cast<size_t>(row) * k;
  if (tx < total) {
    const bool from_local = tx < k;
    const int j = from_local ? tx : (tx - k);
    const int32_t loc = from_local ? idx_local[base + j] : idx_remote[base + j];
    const bool live = loc >= 0;
    const float sc = live ? (from_local ? scores_local[base + j] : scores_remote[base + j]) : -pos_inf();
    keys_s[tx] = live ? order_key(sc) : 0u;
    local_s[tx] = loc;
    global_s[tx] = live ? dcp_global_entry(loc, from_local ? dcp_rank : peer_rank) : 0x7fffffff;
    is_mine_s[tx] = (live && from_local) ? 1u : 0u;
    if (live) {
      atomicAdd(&sh.valid, 1u);
    }
  }
  __syncthreads();

  // Sort the <= 1024 entries by global_s ascending so tie-breaking matches unsharded index order.
  // Since idx_local and idx_remote are each already sorted ascending, merge them into global-ascending order.
  // Use a simple parallel rank-in-other binary search over k <= 512 entries.
  __shared__ uint32_t sorted_keys[2 * SPLIT_MAX_K];
  __shared__ int32_t sorted_local[2 * SPLIT_MAX_K];
  __shared__ uint8_t sorted_mine[2 * SPLIT_MAX_K];
  if (tx < total) {
    const bool from_local = tx < k;
    const int j = from_local ? tx : (tx - k);
    const int my_g = global_s[tx];
    const int other_base = from_local ? k : 0;
    int lo = 0;
    int hi = k;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      const int og = global_s[other_base + mid];
      if (og < my_g || (og == my_g && !from_local)) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    const int pos = j + lo;
    sorted_keys[pos] = keys_s[tx];
    sorted_local[pos] = local_s[tx];
    sorted_mine[pos] = is_mine_s[tx];
  }
  __syncthreads();

  auto key_of = [&](int i) { return sorted_keys[i]; };
  uint32_t pivot = 0u;
  uint32_t ties = 0u;
  if (sh.valid > static_cast<uint32_t>(k)) {
    topk_radix(key_of, total, k, sh);
    pivot = sh.prefix;
    ties = sh.remaining;
  }

  // Mark global top-k winners, then compact only `sorted_mine[i] == 1` in ascending order.
  __shared__ uint8_t keep_mine[2 * SPLIT_MAX_K];
  if (tx < total) {
    keep_mine[tx] = 0u;
  }
  __syncthreads();
  topk_compact(
      key_of, total, pivot, ties,
      [&](int /*slot*/, int i) {
        if (sorted_mine[i] != 0u) {
          keep_mine[i] = 1u;
        }
      },
      sh);
  __syncthreads();

  const int lane = tx % WARP;
  const int warp = tx / WARP;
  const uint32_t mine = (tx < total) ? static_cast<uint32_t>(keep_mine[tx]) : 0u;
  const uint32_t inc = warp_inclusive_scan(mine, lane);
  if (lane == WARP - 1) {
    sh.warp_counts[warp] = inc;
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t w_inc = warp_inclusive_scan(sh.warp_counts[lane], lane);
    sh.warp_counts[lane] = w_inc - sh.warp_counts[lane];
    if (lane == WARP - 1) {
      win_count_s = static_cast<int32_t>(w_inc);
    }
  }
  __syncthreads();
  if (mine != 0u) {
    const int out_pos = static_cast<int>(sh.warp_counts[warp] + inc - 1u);
    if (out_pos < k) {
      win_local_s[out_pos] = sorted_local[tx];
    }
  }
  __syncthreads();

  const int kept = min(win_count_s, k);
  int32_t *out_row = out_local_filtered + base;
  if (tx < k) {
    out_row[tx] = (tx < kept) ? win_local_s[tx] : -1;
  }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// launchers

extern "C" int32_t mistralrs_v100_dsv41_window_finish(const Dsv41WindowFinish *a, int64_t stream) {
  if (a->tokens <= 0) {
    return cudaSuccess;
  }
  window_finish_kernel<<<a->tokens, FIN_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_compress_finish(const Dsv41CompressFinish *a, int64_t stream) {
  if (a->tokens <= 0) {
    return cudaSuccess;
  }
  if (a->ratio != 1 && a->ratio != 2) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (a->cache_packed != 0) {
    compress_finish_kernel<true><<<a->tokens, FIN_THREADS, 0, s>>>(*a);
  } else {
    compress_finish_kernel<false><<<a->tokens, FIN_THREADS, 0, s>>>(*a);
  }
  if (a->ratio == 2) {
    compress_state_kernel<<<a->tokens, FIN_THREADS, 0, s>>>(*a);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_compress_finish_dcp(const Dsv41CompressFinish *a, int32_t dcp_size,
                                                            int32_t dcp_rank, int64_t stream) {
  if (dcp_size < 2) {
    return mistralrs_v100_dsv41_compress_finish(a, stream);
  }
  if (a->tokens <= 0) {
    return cudaSuccess;
  }
  if ((a->ratio != 1 && a->ratio != 2) || dcp_size != 2 || (dcp_rank != 0 && dcp_rank != 1)) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (a->cache_packed != 0) {
    compress_finish_dcp_kernel<true><<<a->tokens, FIN_THREADS, 0, s>>>(*a, dcp_size, dcp_rank);
  } else {
    compress_finish_dcp_kernel<false><<<a->tokens, FIN_THREADS, 0, s>>>(*a, dcp_size, dcp_rank);
  }
  if (a->ratio == 2) {
    compress_state_kernel<<<a->tokens, FIN_THREADS, 0, s>>>(*a);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_index_k_finish(const Dsv41IndexKFinish *a, int64_t stream) {
  if (a->tokens <= 0) {
    return cudaSuccess;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (a->cache_packed != 0) {
    index_k_finish_kernel<true><<<a->tokens, DIM, 0, s>>>(*a);
  } else {
    index_k_finish_kernel<false><<<a->tokens, DIM, 0, s>>>(*a);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_index_k_finish_dcp(const Dsv41IndexKFinish *a, int32_t dcp_size,
                                                           int32_t dcp_rank, int64_t stream) {
  if (dcp_size < 2) {
    return mistralrs_v100_dsv41_index_k_finish(a, stream);
  }
  if (a->tokens <= 0) {
    return cudaSuccess;
  }
  if (dcp_size != 2 || (dcp_rank != 0 && dcp_rank != 1)) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (a->cache_packed != 0) {
    index_k_finish_dcp_kernel<true><<<a->tokens, DIM, 0, s>>>(*a, dcp_size, dcp_rank);
  } else {
    index_k_finish_dcp_kernel<false><<<a->tokens, DIM, 0, s>>>(*a, dcp_size, dcp_rank);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_index_q_finish(const Dsv41IndexQFinish *a, int64_t stream) {
  if (a->tokens <= 0) {
    return cudaSuccess;
  }
  index_q_finish_kernel<<<dim3(HEADS, a->tokens), DIM, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_head_finish(const Dsv41HeadFinish *a, int64_t stream) {
  if (a->tokens <= 0 || a->heads <= 0) {
    return cudaSuccess;
  }
  head_finish_kernel<<<dim3(a->heads, a->tokens), FIN_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_fp8_roundtrip(const Dsv41Fp8Roundtrip *a, int64_t stream) {
  const int64_t total = static_cast<int64_t>(a->rows) * a->n;
  if (total <= 0) {
    return cudaSuccess;
  }
  if (a->n % 32 != 0) {
    return cudaErrorInvalidValue;
  }
  const int64_t blocks = (total + FP8_RT_THREADS - 1) / FP8_RT_THREADS;
  fp8_roundtrip_kernel<<<static_cast<unsigned int>(blocks), FP8_RT_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*a);
  return cudaGetLastError();
}

template <bool PACKED>
struct Dsv41KsAdapter {
  Dsv41IndexScore a;
  int visible_cap;
  size_t block_stride;
  int dcp_size;
  int dcp_rank;

  __device__ __forceinline__ int tokens(int) const { return a.tokens; }

  __device__ __forceinline__ int slot(int, int t) const { return a.slot[t]; }

  __device__ __forceinline__ int visible(int, int t) const {
    const int vis_g = max((a.pos[t] + 1) / a.ratio, 0);
    return min(dcp_local_visible(vis_g, dcp_size, dcp_rank), visible_cap);
  }

  __device__ __forceinline__ void write_lengths(int, int t, int vis) const {
    a.lengths[t] = vis;
    if (a.block_lengths != nullptr) {
      a.block_lengths[t] = (vis + CAND - 1) / CAND;
    }
  }

  __device__ __forceinline__ uint4 load_k_vec(int s, int krow, int col) const {
    const size_t row = static_cast<size_t>(s) * a.cap + krow;
    if constexpr (PACKED) {
      return load_packed_index_vec(static_cast<const uint8_t *>(a.kcache) + row * DSV41_PACKED_INDEX_DIM, col);
    }
    return *reinterpret_cast<const uint4 *>(static_cast<const uint16_t *>(a.kcache) + row * DIM + col);
  }

  __device__ __forceinline__ uint4 load_q_vec(int, int t, int head, int col) const {
    return *reinterpret_cast<const uint4 *>(a.iq + (static_cast<size_t>(t) * HEADS + head) * DIM + col);
  }

  __device__ __forceinline__ float load_w(int, int t, int head) const {
    return __fmul_rn(load1(a.w, a.w_dtype, static_cast<size_t>(t) * HEADS + head), a.w_scale);
  }

  __device__ __forceinline__ float *score_row(int, int t) const {
    return a.scores + static_cast<size_t>(t) * a.stride;
  }

  __device__ __forceinline__ bool has_block_scores() const { return a.block_scores != nullptr; }

  __device__ __forceinline__ float *block_score_row(int, int t) const {
    return a.block_scores + static_cast<size_t>(t) * block_stride;
  }

  __device__ __forceinline__ void write_block_score(int, int t, int block, float m) const {
    a.block_scores[static_cast<size_t>(t) * block_stride + block] = m;
  }
};

template <class KernelPtr>
static cudaError_t opt_in_smem_attr(KernelPtr kernel, cudaFuncAttribute attr, int value,
                                    std::atomic<bool> (&opted)[MAX_DEVICES], cudaStream_t stream, bool *ready) {
  int device = 0;
  const cudaError_t dev_err = cudaGetDevice(&device);
  if (dev_err != cudaSuccess) {
    return dev_err;
  }
  if (device < 0 || device >= MAX_DEVICES) {
    return cudaErrorInvalidDevice;
  }
  if (opted[device].load(std::memory_order_acquire)) {
    *ready = true;
    return cudaSuccess;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap);
  if (cap_err == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
    const cudaError_t attr_err = cudaFuncSetAttribute(kernel, attr, value);
    if (attr_err != cudaSuccess) {
      return attr_err;
    }
    opted[device].store(true, std::memory_order_release);
    *ready = true;
  } else {
    *ready = false;
  }
  return cudaSuccess;
}

template <bool PACKED>
static void launch_index_score(const Dsv41IndexScore &a, dim3 grid, int sm_count, int dcp_size, int dcp_rank,
                               cudaStream_t stream) {
  if (a.cand != nullptr) {
    if constexpr (PACKED) {
      static std::atomic<bool> mma_gather_carveout[MAX_DEVICES];
      bool ready = false;
      opt_in_smem_attr(index_score_packed_mma884_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared, mma_gather_carveout, stream, &ready);
      index_score_packed_mma884_kernel<true><<<grid, MMA_THREADS, 0, stream>>>(a, dcp_size, dcp_rank);
    } else {
      index_score_kernel<1, true, false><<<grid, SCORE_THREADS, 0, stream>>>(a, dcp_size, dcp_rank);
    }
  } else if (a.group == 1) {
    if constexpr (PACKED) {
      static std::atomic<bool> mma_full_carveout[MAX_DEVICES];
      bool ready = false;
      opt_in_smem_attr(index_score_packed_mma884_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared, mma_full_carveout, stream, &ready);
      index_score_packed_mma884_kernel<false><<<grid, MMA_THREADS, 0, stream>>>(a, dcp_size, dcp_rank);
    } else {
      index_score_kernel<1, false, false><<<grid, SCORE_THREADS, 0, stream>>>(a, dcp_size, dcp_rank);
    }
  } else {
    const int visible_cap = min(a.cap, a.stride);
    const int rows_upper = a.max_visible > 0 ? min(a.max_visible, visible_cap) : visible_cap;
    const int min_k = PACKED ? KS_PACKED_MIN_K : KS_F16_MIN_K;
    if (a.tokens >= KS_PREFILL_MIN_TOKENS && rows_upper >= min_k) {
      const dim3 ks_grid = v100_ks_idx::ks_plan_grid(a.tokens, rows_upper, 1, sm_count);
      const Dsv41KsAdapter<PACKED> ad{
          a, visible_cap, static_cast<size_t>((a.stride + CAND - 1) / CAND), dcp_size, dcp_rank};
      if (a.block_scores != nullptr) {
        static std::atomic<bool> ks_blocks_carveout[MAX_DEVICES];
        bool ready = false;
        auto kern = v100_ks_idx::key_stationary_score_kernel<Dsv41KsAdapter<PACKED>, true>;
        opt_in_smem_attr(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared,
                         ks_blocks_carveout, stream, &ready);
        kern<<<ks_grid, v100_ks_idx::KS_THREADS, 0, stream>>>(ad);
      } else {
        static std::atomic<bool> ks_plain_carveout[MAX_DEVICES];
        bool ready = false;
        auto kern = v100_ks_idx::key_stationary_score_kernel<Dsv41KsAdapter<PACKED>, false>;
        opt_in_smem_attr(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared,
                         ks_plain_carveout, stream, &ready);
        kern<<<ks_grid, v100_ks_idx::KS_THREADS, 0, stream>>>(ad);
      }
    } else {
      index_score_kernel<2, false, PACKED><<<grid, SCORE_THREADS, 0, stream>>>(a, dcp_size, dcp_rank);
    }
  }
}

extern "C" int32_t mistralrs_v100_dsv41_index_score_dcp(const Dsv41IndexScore *a, int32_t dcp_size, int32_t dcp_rank,
                                                        int64_t stream) {
  if (a->tokens <= 0 || a->stride <= 0) {
    return cudaSuccess;
  }
  const bool gather = a->cand != nullptr;
  if ((a->group != 1 && a->group != 2) || (gather && a->group != 1) || a->ratio <= 0 ||
      (dcp_size != 1 && dcp_size != 2) || dcp_rank < 0 || dcp_rank >= dcp_size) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int rows = gather ? min(a->stride, a->cand_blocks * DSV41_CAND_BLOCK) : a->stride;
  static const int sms = [] {
    int device = 0;
    int count = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
    return count;
  }();
  const bool use_mma884 = (a->cache_packed != 0) && (gather || a->group == 1);
  const int tile_positions = use_mma884 ? MMA_TILE_POSITIONS : TILE_POSITIONS;
  const int min_blocks = use_mma884 ? MMA_MIN_BLOCKS : SCORE_MIN_BLOCKS;
  const int wave_blocks = sms * min_blocks;
  const int groups = (a->tokens + a->group - 1) / a->group;
  const int tiles = max(1, (rows + tile_positions - 1) / tile_positions);
  int grid_y = max(1, min(tiles, (wave_blocks + groups - 1) / groups));
  if (gather) {
    const int min_grid_y =
        tiles >= GATHER_MULTI_TILE_MIN ? (tiles + GATHER_TILES_PER_CTA - 1) / GATHER_TILES_PER_CTA : 1;
    const int target_y = max(min_grid_y, min(tiles, (wave_blocks * 2 + groups - 1) / groups));
    const int tiles_per_cta = max(1, tiles / target_y);
    grid_y = (tiles + tiles_per_cta - 1) / tiles_per_cta;
  }
  const dim3 grid(groups, grid_y);
  if (a->cache_packed != 0) {
    launch_index_score<true>(*a, grid, sms, dcp_size, dcp_rank, s);
  } else {
    launch_index_score<false>(*a, grid, sms, dcp_size, dcp_rank, s);
  }
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_index_score(const Dsv41IndexScore *a, int64_t stream) {
  return mistralrs_v100_dsv41_index_score_dcp(a, 1, 0, stream);
}

template <bool WRITE_SCORES>
static int32_t launch_topk_impl(const Dsv41Topk *a, float *selected_scores, int64_t stream) {
  if (a->tokens <= 0) {
    return cudaSuccess;
  }
  if (a->k < 1 || a->k > DSV41_MAX_TOPK) {
    return cudaErrorInvalidValue;
  }
  if constexpr (WRITE_SCORES) {
    if (selected_scores == nullptr) {
      return cudaErrorInvalidValue;
    }
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (a->splits > 1) {
    if (a->splits < 2 || a->splits > SPLIT_MAX ||
        static_cast<int64_t>(a->splits) * a->k > SPLIT_MERGE_MAX_ENTRIES || a->work == nullptr) {
      return cudaErrorInvalidValue;
    }
    const int entries = a->splits * a->k;
    const int padded_entries = ((entries + COMPACT_ITEMS - 1) / COMPACT_ITEMS) * COMPACT_ITEMS;
    const size_t merge_smem = static_cast<size_t>(padded_entries) * sizeof(uint32_t);
    if (merge_smem > SPLIT_MERGE_DEFAULT_SMEM) {
      static std::atomic<bool> merge_opted[MAX_DEVICES];
      bool ready = false;
      const cudaError_t attr_err = opt_in_smem_attr(topk_merge_kernel<WRITE_SCORES>,
                                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    static_cast<int>(SPLIT_MERGE_MAX_SMEM), merge_opted, s, &ready);
      if (attr_err != cudaSuccess) {
        return attr_err;
      }
      if (!ready) {
        return cudaErrorStreamCaptureUnsupported;
      }
    }
    topk_chunk_kernel<<<dim3(a->splits, a->tokens), TOPK_THREADS, 0, s>>>(*a);
    topk_merge_kernel<WRITE_SCORES><<<a->tokens, TOPK_THREADS, merge_smem, s>>>(*a, selected_scores);
    return cudaGetLastError();
  }
  if (a->stride <= TOPK_SMEM_MAX) {
    const int padded_stride = ((max(a->stride, 1) + COMPACT_ITEMS - 1) / COMPACT_ITEMS) * COMPACT_ITEMS;
    const size_t smem_bytes = static_cast<size_t>(padded_stride) * sizeof(uint32_t);
    bool use_smem = smem_bytes <= TOPK_SMEM_DEFAULT_BYTES;
    if (!use_smem) {
      static std::atomic<bool> smem_opted[MAX_DEVICES];
      const cudaError_t attr_err = opt_in_smem_attr(topk_smem_kernel<WRITE_SCORES>,
                                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    static_cast<int>(TOPK_SMEM_MAX_BYTES), smem_opted, s, &use_smem);
      if (attr_err != cudaSuccess) {
        return attr_err;
      }
    }
    if (use_smem) {
      topk_smem_kernel<WRITE_SCORES><<<a->tokens, TOPK_THREADS, smem_bytes, s>>>(*a, selected_scores);
      return cudaGetLastError();
    }
  }
  topk_kernel<WRITE_SCORES><<<a->tokens, TOPK_THREADS, 0, s>>>(*a, selected_scores);
  return cudaGetLastError();
}

template <bool WRITE_SCORES>
static int32_t launch_topk_from_blocks_impl(const Dsv41Topk *a, int32_t max_blocks, float *selected_scores,
                                            int64_t stream) {
  if (a->tokens <= 0) {
    return cudaSuccess;
  }
  if (a->k < 1 || a->k > DSV41_MAX_TOPK || max_blocks <= 0 ||
      static_cast<int64_t>(max_blocks) * CAND > TOPK_SMEM_MAX || a->block_map == nullptr ||
      a->map_stride < max_blocks) {
    return cudaErrorInvalidValue;
  }
  if constexpr (WRITE_SCORES) {
    if (selected_scores == nullptr) {
      return cudaErrorInvalidValue;
    }
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const size_t smem_bytes = static_cast<size_t>(max_blocks) * CAND * sizeof(uint32_t);
  if (smem_bytes > TOPK_SMEM_DEFAULT_BYTES) {
    static std::atomic<bool> blocks_opted[MAX_DEVICES];
    bool ready = false;
    const cudaError_t attr_err = opt_in_smem_attr(topk_from_blocks_kernel<WRITE_SCORES>,
                                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                  static_cast<int>(TOPK_SMEM_MAX_BYTES), blocks_opted, s, &ready);
    if (attr_err != cudaSuccess) {
      return attr_err;
    }
    if (!ready) {
      return cudaErrorStreamCaptureUnsupported;
    }
  }
  topk_from_blocks_kernel<WRITE_SCORES><<<a->tokens, TOPK_THREADS, smem_bytes, s>>>(*a, max_blocks, selected_scores);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_dsv41_topk(const Dsv41Topk *a, int64_t stream) {
  return launch_topk_impl<false>(a, nullptr, stream);
}

extern "C" int32_t mistralrs_v100_dsv41_topk_with_scores(const Dsv41Topk *a, float *selected_scores, int64_t stream) {
  return launch_topk_impl<true>(a, selected_scores, stream);
}

extern "C" int32_t mistralrs_v100_dsv41_topk_from_blocks(const Dsv41Topk *a, int32_t max_blocks,
                                                         float *selected_scores, int64_t stream) {
  if (selected_scores != nullptr) {
    return launch_topk_from_blocks_impl<true>(a, max_blocks, selected_scores, stream);
  }
  return launch_topk_from_blocks_impl<false>(a, max_blocks, nullptr, stream);
}

extern "C" int32_t mistralrs_v100_dsv41_dcp2_topk_merge(const int32_t *idx_local, const float *scores_local,
                                                        const int32_t *idx_remote, const float *scores_remote,
                                                        int32_t *out_local_filtered, int32_t tokens, int32_t k,
                                                        int32_t dcp_rank, int64_t stream) {
  if (tokens <= 0) {
    return cudaSuccess;
  }
  if (k < 1 || k > SPLIT_MAX_K || (dcp_rank != 0 && dcp_rank != 1) || idx_local == nullptr || scores_local == nullptr ||
      idx_remote == nullptr || scores_remote == nullptr || out_local_filtered == nullptr) {
    return cudaErrorInvalidValue;
  }
  dcp2_topk_merge_kernel<<<tokens, TOPK_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      idx_local, scores_local, idx_remote, scores_remote, out_local_filtered, k, dcp_rank);
  return cudaGetLastError();
}
