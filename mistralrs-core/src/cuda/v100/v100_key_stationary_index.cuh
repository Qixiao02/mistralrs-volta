#pragma once

#include <atomic>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "v100_sm70_mma.cuh"

namespace v100_ks_idx {

constexpr int KS_WARP = v100_sm70::SM70_WARP;
constexpr uint32_t KS_FULL_MASK = 0xffffffffu;
constexpr int KS_HEADS = 32;
constexpr int KS_DIM = 128;
constexpr int KS_WARPS = 8;
constexpr int KS_THREADS = KS_WARPS * KS_WARP;
constexpr int KS_MIN_BLOCKS = 2;
constexpr int KS_TILE_K = 64;
constexpr int KS_WARP_K = KS_TILE_K / KS_WARPS;
constexpr int KS_BT = 2;
constexpr int KS_Q_COLS = KS_BT * KS_HEADS;
constexpr int KS_HALVES_PER_VEC = 8;
constexpr int KS_ROW_VECS = KS_DIM / KS_HALVES_PER_VEC;
constexpr int KS_VECS_PER_GROUP = 4;
constexpr int KS_ROW_STRIDE_VECS = KS_ROW_VECS + 1;
constexpr int KS_OCTET_PAD_VECS = 4;
constexpr int KS_K_VECS = KS_TILE_K * KS_ROW_STRIDE_VECS;
constexpr int KS_Q_VECS = KS_Q_COLS * KS_ROW_STRIDE_VECS + (KS_Q_COLS / 8) * KS_OCTET_PAD_VECS;
constexpr int KS_S_ROWS = KS_BT * KS_WARP_K;
constexpr int KS_S_LD = KS_HEADS + 2;
constexpr int KS_W_LD = KS_HEADS + 1;
constexpr int KS_MAX_SHARD_Q = 260;
constexpr int KS_VIS_CAP = KS_MAX_SHARD_Q + KS_BT;
constexpr int KS_MIN_SHARD_Q = 4;
constexpr int KS_CAND_BLOCK = 8;
constexpr uint32_t KS_F32_INF_BITS = 0x7f800000u;
constexpr uintptr_t KS_VEC4_ALIGN_MASK = 15u;
constexpr int KS_MAX_GRID_Y = 65535;

static_assert(KS_WARP_K == v100_sm70::SM70_MMA_M && KS_WARP_K == KS_CAND_BLOCK,
              "each warp owns one 8-row MMA and candidate block");

__device__ __forceinline__ float ks_pos_inf() { return __uint_as_float(KS_F32_INF_BITS); }

// Shifts bank group by +4 every 8 heads so m8n8k4 B-operand LDS.128 has zero bank conflicts at immediate offsets.
__host__ __device__ __forceinline__ constexpr int ks_q_vec_offset(int col) {
  return col * KS_ROW_STRIDE_VECS + (col >> 3) * KS_OCTET_PAD_VECS;
}

struct KsShared {
  union {
    uint4 k_s[KS_K_VECS];
    uint4 q_s[KS_Q_VECS];
  };
  __align__(32) float s_slab[KS_WARPS][KS_S_ROWS * KS_S_LD];
  float w_s[KS_BT * KS_W_LD];
  __align__(16) float blk_max[KS_BT][KS_WARPS];
  int vis[KS_VIS_CAP];
  int warp_max[KS_WARPS];
  int warp_min[KS_WARPS];
};

// Each warp pins 8 K rows in registers for the CTA lifetime and streams coalesced 2-token Q tiles through SMEM.
template <class Adapter, bool WRITE_BLOCKS>
__global__ void __launch_bounds__(KS_THREADS, KS_MIN_BLOCKS) key_stationary_score_kernel(Adapter ad) {
  __shared__ KsShared sh;

  const int tid = threadIdx.x;
  const int warp = tid / KS_WARP;
  const int lane = tid % KS_WARP;
  const int seq = static_cast<int>(blockIdx.z);
  const int seq_tokens = ad.tokens(seq);
  const int k0 = static_cast<int>(blockIdx.x) * KS_TILE_K;
  const int raw_per_shard = (seq_tokens + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
  const int q_per_shard = (raw_per_shard + KS_BT - 1) / KS_BT * KS_BT;
  const int q_begin = static_cast<int>(blockIdx.y) * q_per_shard;
  const int q_end = min(seq_tokens, q_begin + q_per_shard);
  if (q_begin >= q_end) {
    return;
  }
  const int q_count = q_end - q_begin;

  int local_max = 0;
  int local_first = q_count;
  for (int rel = tid; rel < q_count; rel += KS_THREADS) {
    const int t = q_begin + rel;
    const int v = ad.visible(seq, t);
    sh.vis[rel] = v;
    if (blockIdx.x == 0) {
      ad.write_lengths(seq, t, v);
    }
    local_max = max(local_max, v);
    if (v > k0) {
      local_first = min(local_first, rel);
    }
  }
#pragma unroll
  for (int o = KS_WARP / 2; o > 0; o >>= 1) {
    local_max = max(local_max, __shfl_xor_sync(KS_FULL_MASK, local_max, o));
    local_first = min(local_first, __shfl_xor_sync(KS_FULL_MASK, local_first, o));
  }
  if (lane == 0) {
    sh.warp_max[warp] = local_max;
    sh.warp_min[warp] = local_first;
  }
  __syncthreads();

  int shard_vis_max = sh.warp_max[0];
  int min_rel = sh.warp_min[0];
#pragma unroll
  for (int w = 1; w < KS_WARPS; ++w) {
    shard_vis_max = max(shard_vis_max, sh.warp_max[w]);
    min_rel = min(min_rel, sh.warp_min[w]);
  }
  if (k0 >= shard_vis_max) {
    return;
  }
  const int first_rel = (min_rel / KS_BT) * KS_BT;

  const int slot = ad.slot(seq, q_begin);
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int it = 0; it < (KS_TILE_K * KS_ROW_VECS) / KS_THREADS; ++it) {
    const int idx = tid + it * KS_THREADS;
    const int r = idx / KS_ROW_VECS;
    const int vec = idx % KS_ROW_VECS;
    const int krow = k0 + r;
    sh.k_s[r * KS_ROW_STRIDE_VECS + vec] =
        krow < shard_vis_max ? ad.load_k_vec(slot, krow, vec * KS_HALVES_PER_VEC) : zero;
  }
  __syncthreads();

  const int k_warp = k0 + warp * KS_WARP_K;
  uint4 ka[KS_ROW_VECS];
  if (k_warp < shard_vis_max) {
    const int a_row = v100_sm70::mma884_a_row(lane);
    const uint4 *k_ptr = &sh.k_s[(warp * KS_WARP_K + a_row) * KS_ROW_STRIDE_VECS];
#pragma unroll
    for (int u = 0; u < KS_ROW_VECS; ++u) {
      ka[u] = k_ptr[u];
    }
  } else {
#pragma unroll
    for (int u = 0; u < KS_ROW_VECS; ++u) {
      ka[u] = zero;
    }
  }
  __syncthreads();

  for (int rel = first_rel; rel < q_count; rel += KS_BT) {
    const int vis0 = sh.vis[rel];
    const bool valid1 = (rel + 1 < q_count);
    const int vis1 = valid1 ? sh.vis[rel + 1] : 0;
    const int step_vis_max = max(vis0, vis1);
    if (step_vis_max <= k0) {
      continue;
    }

#pragma unroll 1
    for (int it = 0; it < (KS_Q_COLS * KS_ROW_VECS) / KS_THREADS; ++it) {
      const int idx = tid + it * KS_THREADS;
      const int col = idx / KS_ROW_VECS;
      const int vec = idx % KS_ROW_VECS;
      const int b = col / KS_HEADS;
      const int head = col % KS_HEADS;
      const int vis_b = b == 0 ? vis0 : vis1;
      sh.q_s[ks_q_vec_offset(col) + vec] =
          vis_b > k0 ? ad.load_q_vec(seq, q_begin + rel + b, head, vec * KS_HALVES_PER_VEC) : zero;
    }
    if (tid < KS_Q_COLS) {
      const int b = tid / KS_HEADS;
      const int head = tid % KS_HEADS;
      const int vis_b = b == 0 ? vis0 : vis1;
      sh.w_s[b * KS_W_LD + head] = vis_b > k0 ? ad.load_w(seq, q_begin + rel + b, head) : 0.0f;
    }
    __syncthreads();

    if (k_warp < step_vis_max) {
      float *s_warp = sh.s_slab[warp];
#pragma unroll 1
      for (int b = 0; b < KS_BT; ++b) {
        const int vis_b = b == 0 ? vis0 : vis1;
        if (k_warp < vis_b) {
          const int head_q = v100_sm70::mma884_b_col(lane);
          const uint4 *q_ptr = &sh.q_s[ks_q_vec_offset(b * KS_HEADS + head_q)];
          float sum01[8] = {};
          float tmp[8] = {};
#pragma unroll
          for (int s2 = 0; s2 < KS_VECS_PER_GROUP; ++s2) {
            const uint4 qb = q_ptr[s2];
            v100_sm70::mma_m8n8k4_rc(sum01, ka[s2].x, ka[s2].y, qb.x, qb.y);
            v100_sm70::mma_m8n8k4_rc(sum01, ka[s2].z, ka[s2].w, qb.z, qb.w);
          }
          asm volatile("" ::: "memory");
#pragma unroll
          for (int s2 = 0; s2 < KS_VECS_PER_GROUP; ++s2) {
            const int u = KS_VECS_PER_GROUP + s2;
            const uint4 qb = q_ptr[u];
            v100_sm70::mma_m8n8k4_rc(tmp, ka[u].x, ka[u].y, qb.x, qb.y);
            v100_sm70::mma_m8n8k4_rc(tmp, ka[u].z, ka[u].w, qb.z, qb.w);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            sum01[i] = __fadd_rn(sum01[i], tmp[i]);
            tmp[i] = 0.0f;
          }
          asm volatile("" ::: "memory");
          float sum23[8] = {};
#pragma unroll
          for (int s2 = 0; s2 < KS_VECS_PER_GROUP; ++s2) {
            const int u = 2 * KS_VECS_PER_GROUP + s2;
            const uint4 qb = q_ptr[u];
            v100_sm70::mma_m8n8k4_rc(sum23, ka[u].x, ka[u].y, qb.x, qb.y);
            v100_sm70::mma_m8n8k4_rc(sum23, ka[u].z, ka[u].w, qb.z, qb.w);
          }
          asm volatile("" ::: "memory");
#pragma unroll
          for (int s2 = 0; s2 < KS_VECS_PER_GROUP; ++s2) {
            const int u = 3 * KS_VECS_PER_GROUP + s2;
            const uint4 qb = q_ptr[u];
            v100_sm70::mma_m8n8k4_rc(tmp, ka[u].x, ka[u].y, qb.x, qb.y);
            v100_sm70::mma_m8n8k4_rc(tmp, ka[u].z, ka[u].w, qb.z, qb.w);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            sum01[i] = fmaxf(__fadd_rn(sum01[i], __fadd_rn(sum23[i], tmp[i])), 0.0f);
          }
          const int r_base = b * KS_WARP_K;
          const int r0 = v100_sm70::mma884_c_row(lane, 0);
          const int r2 = r0 + 2;
          const int h_base = v100_sm70::mma884_c_col(lane, 0);
          *reinterpret_cast<float2 *>(&s_warp[(r_base + r0) * KS_S_LD + h_base]) =
              make_float2(sum01[0], sum01[1]);
          *reinterpret_cast<float2 *>(&s_warp[(r_base + r2) * KS_S_LD + h_base]) =
              make_float2(sum01[2], sum01[3]);
          *reinterpret_cast<float2 *>(&s_warp[(r_base + r0) * KS_S_LD + h_base + 4]) =
              make_float2(sum01[4], sum01[5]);
          *reinterpret_cast<float2 *>(&s_warp[(r_base + r2) * KS_S_LD + h_base + 4]) =
              make_float2(sum01[6], sum01[7]);
        }
      }
      __syncwarp();

      const int eb = lane >> 3;
      const int er = lane & (KS_WARP_K - 1);
      const bool active_tok = eb == 0 ? (k_warp < vis0) : (eb == 1 ? (k_warp < vis1) : false);
      float score = 0.0f;
      if (active_tok) {
        const float *s_row = &s_warp[(eb * KS_WARP_K + er) * KS_S_LD];
        const float *w_row = &sh.w_s[eb * KS_W_LD];
#pragma unroll
        for (int h = 0; h < KS_HEADS; ++h) {
          score = fmaf(s_row[h], w_row[h], score);
        }
      }

      const float s1 = __shfl_xor_sync(KS_FULL_MASK, score, 1);
      const float s2 = __shfl_xor_sync(KS_FULL_MASK, score, 2);
      const float s3 = __shfl_xor_sync(KS_FULL_MASK, score, 3);
      if (active_tok) {
        const int t_out = q_begin + rel + eb;
        const int vis_l = eb == 0 ? vis0 : vis1;
        float *row_scores = ad.score_row(seq, t_out);
        const int j_quad = k_warp + (er & ~3);
        float *dst4 = row_scores + j_quad;
        if (j_quad + 4 <= vis_l && (reinterpret_cast<uintptr_t>(dst4) & KS_VEC4_ALIGN_MASK) == 0u) {
          if ((er & 3) == 0) {
            v100_sm70::st_global_cs_v4_f32(dst4, score, s1, s2, s3);
          }
        } else if (k_warp + er < vis_l) {
          row_scores[k_warp + er] = score;
        }
      }

      if constexpr (WRITE_BLOCKS) {
        if (ad.has_block_scores()) {
          const int vis_l = eb == 0 ? vis0 : (eb == 1 ? vis1 : 0);
          float m = (active_tok && (k_warp + er < vis_l)) ? score : -ks_pos_inf();
          m = fmaxf(m, __shfl_xor_sync(KS_FULL_MASK, m, 1));
          m = fmaxf(m, __shfl_xor_sync(KS_FULL_MASK, m, 2));
          m = fmaxf(m, __shfl_xor_sync(KS_FULL_MASK, m, 4));
          if (active_tok && er == 0) {
            const int block = k_warp / KS_CAND_BLOCK;
            const int last_block = (vis_l - 1) / KS_CAND_BLOCK;
            sh.blk_max[eb][warp] = block == last_block ? ks_pos_inf() : m;
          }
        }
      }
    }
    __syncthreads();

    if constexpr (WRITE_BLOCKS) {
      if (ad.has_block_scores() && warp == 0 && lane < KS_BT * KS_WARPS) {
        const int eb_out = lane >> 3;
        const int w_out = lane & (KS_WARPS - 1);
        const int vis_l = eb_out == 0 ? vis0 : vis1;
        const int n_blocks = (vis_l + KS_CAND_BLOCK - 1) / KS_CAND_BLOCK;
        const int block0 = k0 / KS_CAND_BLOCK;
        if (block0 < n_blocks) {
          float *row_blk = ad.block_score_row(seq, q_begin + rel + eb_out);
          const int b_quad = block0 + (w_out & ~3);
          float *dst4 = row_blk + b_quad;
          if (b_quad + 4 <= n_blocks && (reinterpret_cast<uintptr_t>(dst4) & KS_VEC4_ALIGN_MASK) == 0u) {
            if ((w_out & 3) == 0) {
              *reinterpret_cast<float4 *>(dst4) = *reinterpret_cast<const float4 *>(&sh.blk_max[eb_out][w_out]);
            }
          } else if (block0 + w_out < n_blocks) {
            row_blk[block0 + w_out] = sh.blk_max[eb_out][w_out];
          }
        }
      }
    }
  }
}

constexpr int KS_MAX_DEVICES = 16;

template <class KernelPtr>
inline void ks_configure_smem_carveout(KernelPtr kernel, cudaStream_t stream) {
  static std::atomic<bool> done[KS_MAX_DEVICES];
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= KS_MAX_DEVICES) {
    return;
  }
  if (!done[device].load(std::memory_order_acquire)) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
      cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared);
      done[device].store(true, std::memory_order_release);
    }
  }
}

inline dim3 ks_plan_grid(int seq_tokens, int rows_upper, int batch, int sm_count) {
  const int k_tiles = max(1, (rows_upper + KS_TILE_K - 1) / KS_TILE_K);
  const int wave_blocks = max(1, sm_count * KS_MIN_BLOCKS);
  const int min_shards = max(1, (seq_tokens + KS_MAX_SHARD_Q - 1) / KS_MAX_SHARD_Q);
  const int denom = max(1, k_tiles * max(1, batch));
  if (denom >= sm_count) {
    int q_shards = min_shards;
    if (k_tiles < 4 * sm_count && denom < 4 * sm_count && seq_tokens >= 2 * KS_MIN_SHARD_Q) {
      q_shards = max(q_shards, 2);
    }
    return dim3(static_cast<unsigned int>(k_tiles),
                static_cast<unsigned int>(q_shards),
                static_cast<unsigned int>(max(1, batch)));
  }
  const int max_shards = min(KS_MAX_GRID_Y, max(1, (seq_tokens + KS_MIN_SHARD_Q - 1) / KS_MIN_SHARD_Q));
  const int target_shards = max(1, wave_blocks / denom);
  const int q_shards = max(min_shards, min(target_shards, max_shards));
  return dim3(static_cast<unsigned int>(k_tiles),
              static_cast<unsigned int>(q_shards),
              static_cast<unsigned int>(max(1, batch)));
}

} // namespace v100_ks_idx
