// GLM-5.3-Flash DSA sparse MLA on SM70 (one 512-wide latent per token, no RoPE, k-pools of 4 tokens): the finish of the fused
// input projection (q_a / kv_a RMSNorms, indexer key LayerNorm, k-pool compression and the cache appends), the indexer score over
// the pools and their exact top-512, latent MQA attention over the selected pools' tokens plus the tail, and the per-head absorb
// GEMVs. The C ABI structs mirror v100/glm5_mla.rs.

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <type_traits>

#include "v100_sm70_mma.cuh"
#include "v100_key_stationary_index.cuh"

namespace {

using namespace nvcuda;

constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int VEC_HALVES = 8;
constexpr int Q_LORA = 1536;
constexpr int KV_DIM = 512;
constexpr int IDX_HEADS = 32;
constexpr int IDX_DIM = 128;
constexpr int KPOOL = 4;
constexpr int TOPK_POOLS = 512;
// Column blocks of a fused input projection row: q_a | kv_a | wk | k-pool gate | weights_proj.
constexpr int X_Q = 0;
constexpr int X_KV = X_Q + Q_LORA;
constexpr int X_K = X_KV + KV_DIM;
constexpr int X_GATE = X_K + IDX_DIM;
constexpr int X_W = X_GATE + IDX_DIM;
// A ring row (and a scratch row) holds one token's normalized indexer key, then its k-pool gate.
constexpr int RING_ROW = 2 * IDX_DIM;
constexpr float NEG_INF = -INFINITY;
constexpr int MAX_DEVICES = 16;
// I8G64 latent rows: the 512 values as int8, then one f16 scale per group of 64.
constexpr int LAT_GROUP = 64;
constexpr int LAT_GROUPS = KV_DIM / LAT_GROUP;
constexpr int LAT_I8_ROW_BYTES = KV_DIM + LAT_GROUPS * 2;
constexpr float LAT_QMAX = 127.0f;
constexpr float LAT_MIN_SCALE = 0x1p-24f;
constexpr int TIER_BLOCK_SHIFT = 10;
constexpr int TIER_BLOCK_MASK = (1 << TIER_BLOCK_SHIFT) - 1;
constexpr int MULTI_VERIFY_MAX_GROUP = 8;
constexpr int SINGLE_VERIFY_KS_MIN_TOKENS = 3;
constexpr int SINGLE_VERIFY_KS_QSHARD_WAVES = 2;

__device__ __forceinline__ uint64_t warp_bcast_u64(uint64_t v) {
  const uint32_t lo = __shfl_sync(FULL_MASK, static_cast<uint32_t>(v), 0);
  const uint32_t hi = __shfl_sync(FULL_MASK, static_cast<uint32_t>(v >> 32), 0);
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = WARP / 2; o > 0; o >>= 1) {
    v += __shfl_xor_sync(FULL_MASK, v, o);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = WARP / 2; o > 0; o >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, o));
  }
  return v;
}

// A captured decode step reads its past length from the device; everything else passes it by value.
__device__ __forceinline__ int past_len(const int *past, int host) { return past != nullptr ? __ldg(past) : host; }

int launch_status() {
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? 0 : static_cast<int>(err);
}

// finish: one block per token row.

constexpr int FIN_THREADS = 256;
constexpr int FIN_WARPS = FIN_THREADS / WARP;
constexpr int Q_PER_THREAD = Q_LORA / FIN_THREADS;
constexpr int KV_PER_THREAD = KV_DIM / FIN_THREADS;
static_assert(Q_PER_THREAD * FIN_THREADS == Q_LORA && KV_PER_THREAD * FIN_THREADS == KV_DIM, "finish split");
static_assert(IDX_DIM <= FIN_THREADS && IDX_HEADS <= FIN_THREADS, "finish lanes");

struct RaggedMlaRow {
  __half *latent;
  unsigned char *latent_i8;
  __half *kpool;
  __half *ring;
  int32_t past;
  int32_t cap;
  int32_t lat_cap;
  int32_t pad0;
};

constexpr int MAX_MULTI_VERIFY_SLOTS = 16;
constexpr int MAX_KPOOL_SHARD_WORLD = 4;

struct MultiVerifyMlaSlot {
  __half *latent;
  unsigned char *latent_i8;
  __half *kpool;
  __half *ring;
  __half *scratch;
  const int *past;
  int32_t row_offset;
  int32_t rows;
  int32_t s_prev;
  int32_t cap;
  int32_t lat_cap;
  int32_t pad0;
};

__device__ __forceinline__ int dcp_map_tok(int tok, int dcp_size, int dcp_rank) {
  if (tok < 0 || dcp_size <= 1) {
    return tok;
  }
  const int pool = tok / KPOOL;
  if ((pool & 1) != dcp_rank) {
    return -1;
  }
  return (pool >> 1) * KPOOL + (tok % KPOOL);
}

__device__ __forceinline__ int find_multi_slot(const MultiVerifyMlaSlot (&slots)[MAX_MULTI_VERIFY_SLOTS], int n_slots,
                                               int r) {
  int si = 0;
#pragma unroll
  for (int i = 1; i < MAX_MULTI_VERIFY_SLOTS; ++i) {
    if (i < n_slots && r >= slots[i].row_offset) {
      si = i;
    }
  }
  return si;
}

struct FinishParams {
  const __half *x;
  const float *q_norm;
  const float *kv_norm;
  const float *k_norm_w;
  const float *k_norm_b;
  const float *ape;
  __half *q_lora;
  __half *latent;
  unsigned char *latent_i8;
  __half *kpool;
  __half *ring;
  __half *scratch;
  float *w_out;
  const int *past;
  const RaggedMlaRow *ragged;
  int x_ld;
  int rows;
  int s;
  int s_prev;
  int cap;
  float rms_eps;
  float ln_eps;
  float w_scale;
  MultiVerifyMlaSlot multi_slots[MAX_MULTI_VERIFY_SLOTS];
  int32_t n_multi_slots;
  int32_t multi_max_pools;
  int32_t lat_cap;
  int32_t dcp_size;
  int32_t dcp_rank;
  int32_t dcp_pad;
  int32_t kpool_shard_world;
  int32_t kpool_shard_rank;
};
static_assert(sizeof(FinishParams) <= 4096, "FinishParams fits SM70 4KB param limit");

__device__ __forceinline__ int local_visible_pools(int global_vis, int shard_world, int shard_rank) {
  if (shard_world <= 1) {
    return global_vis;
  }
  return global_vis > shard_rank ? (global_vis - 1 - shard_rank) / shard_world + 1 : 0;
}

__device__ __forceinline__ bool owns_kpool(int pool, int shard_world, int shard_rank) {
  return shard_world <= 1 || (pool % shard_world) == shard_rank;
}

__device__ __forceinline__ int local_kpool_idx(int pool, int shard_world) {
  return shard_world > 1 ? (pool / shard_world) : pool;
}

__device__ __forceinline__ int local_kpool_stride(int cap, int shard_world) {
  const int total_pools = cap / KPOOL;
  return shard_world > 1 ? ((total_pools + shard_world - 1) / shard_world) : total_pools;
}

// softmax over the pool's slots of (gate + ape) per channel, weighting the slots' keys.
__device__ __forceinline__ float pool_value(const float (&k)[KPOOL], const float (&g)[KPOOL], const float *ape, int d) {
  float sc[KPOOL];
  float m = NEG_INF;
#pragma unroll
  for (int j = 0; j < KPOOL; ++j) {
    sc[j] = g[j] + ape[j * IDX_DIM + d];
    m = fmaxf(m, sc[j]);
  }
  float den = 0.0f;
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < KPOOL; ++j) {
    const float e = __expf(sc[j] - m);
    den += e;
    acc = fmaf(k[j], e, acc);
  }
  return acc / den;
}

__device__ __forceinline__ __half *pool_row(const FinishParams &p, int bi, int pool) {
  const int stride = local_kpool_stride(p.cap, p.kpool_shard_world);
  const int lp = local_kpool_idx(pool, p.kpool_shard_world);
  return p.kpool + ((size_t)bi * stride + lp) * IDX_DIM;
}

__global__ void __launch_bounds__(FIN_THREADS) finish_kernel(const FinishParams p) {
  __shared__ float red[4][FIN_WARPS];
  __shared__ float lat_red[KV_PER_THREAD][FIN_WARPS];
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const bool multi = p.n_multi_slots > 0;
  const int multi_si = multi ? find_multi_slot(p.multi_slots, p.n_multi_slots, r) : 0;
  const MultiVerifyMlaSlot &msl = p.multi_slots[multi_si];
  const int multi_local_r = multi ? (r - msl.row_offset) : 0;
  const bool ragged = p.ragged != nullptr;
  const RaggedMlaRow rm =
      multi ? RaggedMlaRow{msl.latent,
                           msl.latent_i8,
                           msl.kpool,
                           msl.ring,
                           past_len(msl.past, msl.s_prev) + multi_local_r,
                           msl.cap,
                           msl.lat_cap > 0 ? msl.lat_cap : msl.cap,
                           msl.pad0}
            : (ragged ? p.ragged[r]
                      : RaggedMlaRow{p.latent,
                                     p.latent_i8,
                                     p.kpool,
                                     p.ring,
                                     past_len(p.past, p.s_prev) + r % p.s,
                                     p.cap,
                                     p.lat_cap > 0 ? p.lat_cap : p.cap,
                                     p.dcp_pad});
  const int bi = (multi || ragged) ? 0 : r / p.s;
  const int pos = rm.past;
  const int lat_stride = rm.lat_cap > 0 ? rm.lat_cap : rm.cap;
  const int local_pos = dcp_map_tok(pos, p.dcp_size, p.dcp_rank);
  const __half *x = p.x + (size_t)r * p.x_ld;

  // Everything the row needs is loaded up front; the reductions are the only waits after that.
  float q[Q_PER_THREAD];
  float qw[Q_PER_THREAD];
  float kv[KV_PER_THREAD];
  float kvw[KV_PER_THREAD];
  float sq = 0.0f;
  float skv = 0.0f;
#pragma unroll
  for (int i = 0; i < Q_PER_THREAD; ++i) {
    q[i] = __half2float(x[X_Q + tid + i * FIN_THREADS]);
    qw[i] = __ldg(p.q_norm + tid + i * FIN_THREADS);
    sq = fmaf(q[i], q[i], sq);
  }
#pragma unroll
  for (int i = 0; i < KV_PER_THREAD; ++i) {
    kv[i] = __half2float(x[X_KV + tid + i * FIN_THREADS]);
    kvw[i] = __ldg(p.kv_norm + tid + i * FIN_THREADS);
    skv = fmaf(kv[i], kv[i], skv);
  }
  const bool key_lane = tid < IDX_DIM;
  const float k = key_lane ? __half2float(x[X_K + tid]) : 0.0f;
  const float kw = key_lane ? __ldg(p.k_norm_w + tid) : 0.0f;
  const float kb = key_lane ? __ldg(p.k_norm_b + tid) : 0.0f;
  const __half g = key_lane ? x[X_GATE + tid] : __float2half(0.0f);
  const float w = tid < IDX_HEADS ? __half2float(x[X_W + tid]) : 0.0f;
  // A decode row that completes its pool reads the pool's earlier slots; they are loaded with the row.
  __half *ring = rm.ring + (size_t)bi * KPOOL * RING_ROW;
  const int slot = pos % KPOOL;
  const bool completes = !multi && p.scratch == nullptr && slot == KPOOL - 1 && key_lane;
  float kk[KPOOL];
  float gg[KPOOL];
#pragma unroll
  for (int j = 0; j < KPOOL - 1; ++j) {
    kk[j] = completes ? __half2float(ring[j * RING_ROW + tid]) : 0.0f;
    gg[j] = completes ? __half2float(ring[j * RING_ROW + IDX_DIM + tid]) : 0.0f;
  }
  sq = warp_sum(sq);
  skv = warp_sum(skv);
  const float ks = warp_sum(k);
  if (lane == 0) {
    red[0][warp] = sq;
    red[1][warp] = skv;
    red[2][warp] = ks;
  }
  __syncthreads();
  float tq = 0.0f;
  float tkv = 0.0f;
  float tk = 0.0f;
#pragma unroll
  for (int w = 0; w < FIN_WARPS; ++w) {
    tq += red[0][w];
    tkv += red[1][w];
    tk += red[2][w];
  }
  const float dk = key_lane ? k - tk / IDX_DIM : 0.0f;
  const float vk = warp_sum(dk * dk);
  if (lane == 0) {
    red[3][warp] = vk;
  }
  __syncthreads();
  float tv = 0.0f;
#pragma unroll
  for (int w = 0; w < FIN_WARPS; ++w) {
    tv += red[3][w];
  }

  const float rq = rsqrtf(tq / Q_LORA + p.rms_eps);
  __half *ql = p.q_lora + (size_t)r * Q_LORA;
#pragma unroll
  for (int i = 0; i < Q_PER_THREAD; ++i) {
    const int c = tid + i * FIN_THREADS;
    ql[c] = __float2half_rn(q[i] * rq * qw[i]);
  }
  const float rkv = rsqrtf(tkv / KV_DIM + p.rms_eps);
  if (rm.latent_i8 == nullptr) {
    if (local_pos >= 0) {
      __half *lat = rm.latent + ((size_t)bi * lat_stride + local_pos) * KV_DIM;
#pragma unroll
      for (int i = 0; i < KV_PER_THREAD; ++i) {
        const int c = tid + i * FIN_THREADS;
        lat[c] = __float2half_rn(kv[i] * rkv * kvw[i]);
      }
    }
  } else {
    float lv[KV_PER_THREAD];
#pragma unroll
    for (int i = 0; i < KV_PER_THREAD; ++i) {
      lv[i] = kv[i] * rkv * kvw[i];
      const float m = warp_max(fabsf(lv[i]));
      if (lane == 0) {
        lat_red[i][warp] = m;
      }
    }
    __syncthreads();
    if (local_pos >= 0) {
      if (rm.pad0 > 0) {
        const int blk = local_pos >> TIER_BLOCK_SHIFT;
        const int off = local_pos & TIER_BLOCK_MASK;
        if (blk >= 0 && blk < rm.pad0) {
          const uint64_t *kv_dir = reinterpret_cast<const uint64_t *>(rm.latent);
          const uint64_t *sc_dir = reinterpret_cast<const uint64_t *>(rm.latent_i8);
          uint64_t kv_base = 0u;
          uint64_t sc_base = 0u;
          if (lane == 0) {
            kv_base = __ldg(kv_dir + blk);
            sc_base = __ldg(sc_dir + blk);
          }
          kv_base = warp_bcast_u64(kv_base);
          sc_base = warp_bcast_u64(sc_base);
          if (kv_base != 0u && sc_base != 0u) {
            int8_t *kv_dst = reinterpret_cast<int8_t *>(kv_base) + static_cast<size_t>(off) * KV_DIM;
            __half *sc_dst = reinterpret_cast<__half *>(sc_base) + static_cast<size_t>(off) * LAT_GROUPS;
#pragma unroll
            for (int i = 0; i < KV_PER_THREAD; ++i) {
              const int c = tid + i * FIN_THREADS;
              const int gw = tid / LAT_GROUP * 2;
              const float gmax = fmaxf(lat_red[i][gw], lat_red[i][gw + 1]);
              const __half sc = __float2half_rn(fmaxf(gmax / LAT_QMAX, LAT_MIN_SCALE));
              kv_dst[c] =
                  static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fdiv_rn(lv[i], __half2float(sc))))));
              if (tid % LAT_GROUP == 0) {
                sc_dst[c / LAT_GROUP] = sc;
              }
            }
          }
        }
      } else {
        unsigned char *dst = rm.latent_i8 + ((size_t)bi * lat_stride + local_pos) * LAT_I8_ROW_BYTES;
#pragma unroll
        for (int i = 0; i < KV_PER_THREAD; ++i) {
          const int c = tid + i * FIN_THREADS;
          // A group of 64 consecutive elements is the lanes of two neighbouring warps.
          const int gw = tid / LAT_GROUP * 2;
          const float gmax = fmaxf(lat_red[i][gw], lat_red[i][gw + 1]);
          const __half sc = __float2half_rn(fmaxf(gmax / LAT_QMAX, LAT_MIN_SCALE));
          reinterpret_cast<int8_t *>(dst)[c] =
              static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fdiv_rn(lv[i], __half2float(sc))))));
          if (tid % LAT_GROUP == 0) {
            reinterpret_cast<__half *>(dst + KV_DIM)[c / LAT_GROUP] = sc;
          }
        }
      }
    }
  }
  if (tid < IDX_HEADS) {
    p.w_out[(size_t)r * IDX_HEADS + tid] = w * p.w_scale;
  }
  if (!key_lane) {
    return;
  }
  const __half kn = __float2half_rn(fmaf(dk * rsqrtf(tv / IDX_DIM + p.ln_eps), kw, kb));
  if (multi) {
    msl.scratch[(size_t)multi_local_r * RING_ROW + tid] = kn;
    msl.scratch[(size_t)multi_local_r * RING_ROW + IDX_DIM + tid] = g;
    return;
  }
  if (p.scratch != nullptr) {
    p.scratch[(size_t)r * RING_ROW + tid] = kn;
    p.scratch[(size_t)r * RING_ROW + IDX_DIM + tid] = g;
    return;
  }
  // One row per sequence: this block owns the sequence's ring.
  if (!completes) {
    ring[slot * RING_ROW + tid] = kn;
    ring[slot * RING_ROW + IDX_DIM + tid] = g;
    return;
  }
  kk[KPOOL - 1] = __half2float(kn);
  gg[KPOOL - 1] = __half2float(g);
  const int completed_pool = pos / KPOOL;
  if (!owns_kpool(completed_pool, p.kpool_shard_world, p.kpool_shard_rank)) {
    return;
  }
  const int kstride = local_kpool_stride(rm.cap, p.kpool_shard_world);
  const int lp = local_kpool_idx(completed_pool, p.kpool_shard_world);
  __half *prow = rm.kpool + ((size_t)bi * kstride + lp) * IDX_DIM;
  prow[tid] = __float2half_rn(pool_value(kk, gg, p.ape, tid));
}

// A pool completed by a multi-token call: its tokens before `s_prev` from the ring, the rest from the scratch rows.
__device__ __forceinline__ void compress_pool(const FinishParams &p, int bi, int pool, int s_prev) {
  if (!owns_kpool(pool, p.kpool_shard_world, p.kpool_shard_rank)) {
    return;
  }
  const int d = threadIdx.x;
  float kk[KPOOL];
  float gg[KPOOL];
#pragma unroll
  for (int j = 0; j < KPOOL; ++j) {
    const int tok = pool * KPOOL + j;
    const __half *src = tok >= s_prev ? p.scratch + ((size_t)bi * p.s + tok - s_prev) * RING_ROW
                                      : p.ring + ((size_t)bi * KPOOL + tok % KPOOL) * RING_ROW;
    kk[j] = __half2float(src[d]);
    gg[j] = __half2float(src[IDX_DIM + d]);
  }
  pool_row(p, bi, pool)[d] = __float2half_rn(pool_value(kk, gg, p.ape, d));
}

// Rows of several tokens of a sequence: every pool completed by this call, its earlier tokens from the ring.
__global__ void __launch_bounds__(IDX_DIM) pool_kernel(const FinishParams p) {
  compress_pool(p, blockIdx.y, p.s_prev / KPOOL + blockIdx.x, p.s_prev);
}

// Verify rows of one sequence (past possibly on the device): a block per pool the rows can complete, idle when the past
// leaves it incomplete. The ring is left as it was, so a commit of any prefix of the rows can rebuild it.
__global__ void __launch_bounds__(IDX_DIM) verify_pool_kernel(const FinishParams p) {
  const int past = past_len(p.past, p.s_prev);
  const int pool = past / KPOOL + blockIdx.x;
  if ((pool + 1) * KPOOL > past + p.s) {
    return;
  }
  compress_pool(p, 0, pool, past);
}

__global__ void __launch_bounds__(IDX_DIM) verify_pool_multi_kernel(const FinishParams p) {
  const MultiVerifyMlaSlot &sl = p.multi_slots[blockIdx.y];
  const int slot_pools = (sl.rows + KPOOL - 1) / KPOOL;
  if (static_cast<int>(blockIdx.x) >= slot_pools) {
    return;
  }
  const int past = past_len(sl.past, sl.s_prev);
  const int pool = past / KPOOL + blockIdx.x;
  if ((pool + 1) * KPOOL > past + sl.rows || !owns_kpool(pool, p.kpool_shard_world, p.kpool_shard_rank)) {
    return;
  }
  const int d = threadIdx.x;
  float kk[KPOOL];
  float gg[KPOOL];
#pragma unroll
  for (int j = 0; j < KPOOL; ++j) {
    const int tok = pool * KPOOL + j;
    const __half *src =
        tok >= past ? sl.scratch + (size_t)(tok - past) * RING_ROW : sl.ring + (size_t)(tok % KPOOL) * RING_ROW;
    kk[j] = __half2float(src[d]);
    gg[j] = __half2float(src[IDX_DIM + d]);
  }
  const int lp = local_kpool_idx(pool, p.kpool_shard_world);
  sl.kpool[(size_t)lp * IDX_DIM + d] = __float2half_rn(pool_value(kk, gg, p.ape, d));
}

struct CommitParams {
  __half *ring;
  const __half *scratch;
  int past;
  int accepted;
};

constexpr int MLA_COMMIT_BATCH_MAX = 32;

struct CommitBatch {
  CommitParams items[MLA_COMMIT_BATCH_MAX];
  int count;
};

// The ring as single-token steps of the accepted rows leave it: each slot but the last holds its newest accepted token.
__global__ void __launch_bounds__(RING_ROW) commit_kernel(const CommitParams c) {
  const int d = threadIdx.x;
  const int last = c.past + c.accepted - 1;
#pragma unroll
  for (int slot = 0; slot < KPOOL - 1; ++slot) {
    const int pos = last - ((last - slot) % KPOOL + KPOOL) % KPOOL;
    if (pos >= c.past) {
      c.ring[slot * RING_ROW + d] = c.scratch[(size_t)(pos - c.past) * RING_ROW + d];
    }
  }
}

__global__ void __launch_bounds__(RING_ROW) commit_batch_kernel(const CommitBatch b) {
  const int idx = blockIdx.x;
  if (idx >= b.count) {
    return;
  }
  const CommitParams c = b.items[idx];
  const int d = threadIdx.x;
  const int last = c.past + c.accepted - 1;
#pragma unroll
  for (int slot = 0; slot < KPOOL - 1; ++slot) {
    const int pos = last - ((last - slot) % KPOOL + KPOOL) % KPOOL;
    if (pos >= c.past) {
      c.ring[slot * RING_ROW + d] = c.scratch[(size_t)(pos - c.past) * RING_ROW + d];
    }
  }
}

struct CommitTreeParams {
  __half *latent;
  unsigned char *latent_i8;
  __half *kpool;
  __half *ring;
  __half *scratch;
  const float *ape;
  const int32_t *path;
  int past;
  int accepted;
  int cap;
  int tier_max_blocks;
  int kpool_shard_world;
  int kpool_shard_rank;
};

__global__ void __launch_bounds__(FIN_THREADS) compact_tree_kernel(const CommitTreeParams c) {
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  for (int m = 0; m < c.accepted; ++m) {
    const int src = c.path[m];
    if (src != m) {
      if (c.tier_max_blocks > 0) {
        const int dst_tok = c.past + m;
        const int src_tok = c.past + src;
        const int dst_blk = dst_tok >> TIER_BLOCK_SHIFT;
        const int src_blk = src_tok >> TIER_BLOCK_SHIFT;
        if (dst_blk >= 0 && dst_blk < c.tier_max_blocks && src_blk >= 0 && src_blk < c.tier_max_blocks) {
          const uint64_t *kv_dir = reinterpret_cast<const uint64_t *>(c.latent);
          const uint64_t *sc_dir = reinterpret_cast<const uint64_t *>(c.latent_i8);
          uint64_t dst_kv_base = 0u;
          uint64_t src_kv_base = 0u;
          uint64_t dst_sc_base = 0u;
          uint64_t src_sc_base = 0u;
          if (lane == 0) {
            dst_kv_base = __ldg(kv_dir + dst_blk);
            src_kv_base = __ldg(kv_dir + src_blk);
            dst_sc_base = __ldg(sc_dir + dst_blk);
            src_sc_base = __ldg(sc_dir + src_blk);
          }
          dst_kv_base = warp_bcast_u64(dst_kv_base);
          src_kv_base = warp_bcast_u64(src_kv_base);
          dst_sc_base = warp_bcast_u64(dst_sc_base);
          src_sc_base = warp_bcast_u64(src_sc_base);
          if (dst_kv_base != 0u && src_kv_base != 0u && dst_sc_base != 0u && src_sc_base != 0u) {
            const int dst_off = dst_tok & TIER_BLOCK_MASK;
            const int src_off = src_tok & TIER_BLOCK_MASK;
            unsigned char *dst_kv =
                reinterpret_cast<unsigned char *>(dst_kv_base) + static_cast<size_t>(dst_off) * KV_DIM;
            const unsigned char *src_kv =
                reinterpret_cast<const unsigned char *>(src_kv_base) + static_cast<size_t>(src_off) * KV_DIM;
            for (int i = tid; i < KV_DIM; i += FIN_THREADS) {
              dst_kv[i] = src_kv[i];
            }
            if (tid < LAT_GROUPS) {
              reinterpret_cast<__half *>(dst_sc_base)[static_cast<size_t>(dst_off) * LAT_GROUPS + tid] =
                  reinterpret_cast<const __half *>(src_sc_base)[static_cast<size_t>(src_off) * LAT_GROUPS + tid];
            }
          }
        }
      } else if (c.latent_i8 == nullptr) {
        __half *dst_lat = c.latent + (size_t)(c.past + m) * KV_DIM;
        const __half *src_lat = c.latent + (size_t)(c.past + src) * KV_DIM;
        for (int i = tid; i < KV_DIM; i += FIN_THREADS) {
          dst_lat[i] = src_lat[i];
        }
      } else {
        unsigned char *dst_i8 = c.latent_i8 + (size_t)(c.past + m) * LAT_I8_ROW_BYTES;
        const unsigned char *src_i8 = c.latent_i8 + (size_t)(c.past + src) * LAT_I8_ROW_BYTES;
        for (int i = tid; i < LAT_I8_ROW_BYTES; i += FIN_THREADS) {
          dst_i8[i] = src_i8[i];
        }
      }
      if (tid < RING_ROW) {
        c.scratch[(size_t)m * RING_ROW + tid] = c.scratch[(size_t)src * RING_ROW + tid];
      }
    }
    __syncthreads();
  }
}

// After pool_kernel: the tokens of each sequence's new incomplete pool go to its ring.
__global__ void __launch_bounds__(IDX_DIM) ring_kernel(const FinishParams p) {
  const int bi = blockIdx.x;
  const int d = threadIdx.x;
  const int total = p.s_prev + p.s;
  const int first = max(p.s_prev, total / KPOOL * KPOOL);
  for (int tok = first; tok < total; ++tok) {
    const __half *src = p.scratch + ((size_t)bi * p.s + tok - p.s_prev) * RING_ROW;
    __half *dst = p.ring + ((size_t)bi * KPOOL + tok % KPOOL) * RING_ROW;
    dst[d] = src[d];
    dst[IDX_DIM + d] = src[IDX_DIM + d];
  }
}

// index score: score[t][p] = sum_h w[t][h] * relu(q[t][h] . kpool[p]) over the visible pools p < (pos + 1) / 4.
// A warp scores a tile of 16 pools against every (token, head) column of its token group on tensor cores; the 32-channel
// groups of a dot product accumulate separately and are added in a fixed order.

constexpr int SCORE_WARPS = 4;
constexpr int SCORE_THREADS = SCORE_WARPS * WARP;
constexpr int SCORE_MIN_BLOCKS = 3;
constexpr int TILE_ROWS = 16;
constexpr int TILE_POSITIONS = SCORE_WARPS * TILE_ROWS;
constexpr int IDX_ROW_VECS = IDX_DIM / VEC_HALVES;
constexpr int ROW_PAD = 8;
constexpr int ROW_LD = IDX_DIM + ROW_PAD;
constexpr int K_STEPS = IDX_DIM / 16;
constexpr int DOT_GROUPS = 4;
constexpr int STEPS_PER_GROUP = K_STEPS / DOT_GROUPS;
constexpr int SCORE_LD_PAD = 4;
using AccFrag = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

struct ScoreParams {
  const __half *iq;
  const float *w;
  const __half *kpool;
  float *scores;
  int *lengths;
  const int *past;
  const RaggedMlaRow *ragged;
  int iq_ld;
  int rows;
  int s;
  int s_prev;
  int cap_pools;
  int stride;
  int group;
  int tree_mode;
  MultiVerifyMlaSlot multi_slots[MAX_MULTI_VERIFY_SLOTS];
  int32_t n_multi_slots;
  int32_t multi_pad;
  int32_t kpool_shard_world;
  int32_t kpool_shard_rank;
};
static_assert(sizeof(ScoreParams) <= 4096, "ScoreParams fits SM70 4KB param limit");

__device__ __forceinline__ int visible_pools(const ScoreParams &a, int t) {
  int global_vis = 0;
  if (a.n_multi_slots > 0) {
    const int si = find_multi_slot(a.multi_slots, a.n_multi_slots, t);
    const MultiVerifyMlaSlot &sl = a.multi_slots[si];
    const int past = past_len(sl.past, sl.s_prev);
    global_vis = min((past + (t - sl.row_offset) + 1) / KPOOL, sl.cap / KPOOL);
  } else if (a.ragged != nullptr) {
    const RaggedMlaRow rm = a.ragged[t];
    global_vis = min((rm.past + 1) / KPOOL, rm.cap / KPOOL);
  } else if (a.tree_mode != 0) {
    global_vis = min(past_len(a.past, a.s_prev) / KPOOL, a.cap_pools);
  } else {
    global_vis = min((past_len(a.past, a.s_prev) + t % a.s + 1) / KPOOL, a.cap_pools);
  }
  return local_visible_pools(global_vis, a.kpool_shard_world, a.kpool_shard_rank);
}

// Block (bx, by) of a score grid with gdy tile columns. G tokens (consecutive, one sequence) share the K tile.
template <int G> __device__ __forceinline__ void index_score_block(const ScoreParams &a, int bx, int by, int gdy) {
  constexpr int COLS = G * IDX_HEADS;
  constexpr int N_TILES = COLS / 16;
  constexpr int S_LD = COLS + SCORE_LD_PAD;
  static_assert(TILE_ROWS * S_LD * sizeof(float) <= TILE_ROWS * ROW_LD * sizeof(__half), "S overlays the K slab");
  __shared__ __align__(32) __half q_s[COLS * ROW_LD];
  __shared__ __align__(32) __half slab_s[SCORE_WARPS][TILE_ROWS * ROW_LD];
  __shared__ float w_s[COLS];

  const int t0 = bx * G;
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int slot = t0 / a.s;
  const int vis0 = visible_pools(a, t0);
  const int vis1 = (G == 2 && t0 + 1 < a.rows) ? visible_pools(a, t0 + 1) : 0;
  const int vis_max = max(vis0, vis1);

  if (by == 0 && threadIdx.x < G && t0 + static_cast<int>(threadIdx.x) < a.rows) {
    a.lengths[t0 + threadIdx.x] = threadIdx.x == 0 ? vis0 : vis1;
  }
  if (by * TILE_POSITIONS >= vis_max) {
    return;
  }

  for (int i = threadIdx.x; i < COLS * IDX_ROW_VECS; i += SCORE_THREADS) {
    const int col = i / IDX_ROW_VECS;
    const int vec = i % IDX_ROW_VECS;
    const int t = t0 + col / IDX_HEADS;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (t < a.rows) {
      val = *reinterpret_cast<const uint4 *>(a.iq + (size_t)t * a.iq_ld + (col % IDX_HEADS) * IDX_DIM + vec * VEC_HALVES);
    }
    *reinterpret_cast<uint4 *>(&q_s[col * ROW_LD + vec * VEC_HALVES]) = val;
  }
  if (threadIdx.x < COLS) {
    const int t = t0 + threadIdx.x / IDX_HEADS;
    w_s[threadIdx.x] = t < a.rows ? a.w[(size_t)t * IDX_HEADS + threadIdx.x % IDX_HEADS] : 0.0f;
  }
  __syncthreads();

  __half *slab = slab_s[warp];
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  const int kpool_slot_stride =
      a.kpool_shard_world > 1 ? ((a.cap_pools + a.kpool_shard_world - 1) / a.kpool_shard_world) : a.cap_pools;
  const __half *kpool_base =
      a.n_multi_slots > 0
          ? a.multi_slots[find_multi_slot(a.multi_slots, a.n_multi_slots, t0)].kpool
          : (a.ragged != nullptr ? a.ragged[t0].kpool : (a.kpool + (size_t)slot * kpool_slot_stride * IDX_DIM));
  auto fetch = [&](int first, uint4 (&rows)[TILE_ROWS / 2]) {
#pragma unroll
    for (int i = 0; i < TILE_ROWS / 2; ++i) {
      const int r = (lane >> 4) + 2 * i;
      const int vec = lane & (IDX_ROW_VECS - 1);
      const int j = first + r;
      rows[i] = zero;
      if (j < vis_max) {
        rows[i] = *reinterpret_cast<const uint4 *>(kpool_base + (size_t)j * IDX_DIM + vec * VEC_HALVES);
      }
    }
  };
  const int tile_rows_step = gdy * TILE_POSITIONS;
  int row0 = by * TILE_POSITIONS + warp * TILE_ROWS;
  if (row0 >= vis_max) {
    return;
  }
  uint4 pending[TILE_ROWS / 2];
  fetch(row0, pending);
  for (; row0 < vis_max; row0 += tile_rows_step) {
#pragma unroll
    for (int i = 0; i < TILE_ROWS / 2; ++i) {
      const int r = (lane >> 4) + 2 * i;
      const int vec = lane & (IDX_ROW_VECS - 1);
      *reinterpret_cast<uint4 *>(&slab[r * ROW_LD + vec * VEC_HALVES]) = pending[i];
    }
    __syncwarp();
    if (row0 + tile_rows_step < vis_max) {
      fetch(row0 + tile_rows_step, pending);
    }

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[K_STEPS];
#pragma unroll
    for (int st = 0; st < K_STEPS; ++st) {
      wmma::load_matrix_sync(af[st], slab + st * 16, ROW_LD);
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
          wmma::load_matrix_sync(bf, q_s + nt * 16 * ROW_LD + step * 16, ROW_LD);
          wmma::mma_sync(acc[g], af[step], bf, acc[g]);
        }
      }
#pragma unroll
      for (int i = 0; i < AccFrag::num_elements; ++i) {
        const float d = (acc[0].x[i] + acc[1].x[i]) + (acc[2].x[i] + acc[3].x[i]);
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
      for (int h = 0; h < IDX_HEADS; ++h) {
        score = fmaf(S[er * S_LD + eg * IDX_HEADS + h], w_s[eg * IDX_HEADS + h], score);
      }
    }
    const int j = row0 + er;
    if (active && t < a.rows && j < vis_l) {
      a.scores[(size_t)t * a.stride + j] = score;
    }
    __syncwarp();
  }
}

template <int G>
__global__ void __launch_bounds__(SCORE_THREADS, SCORE_MIN_BLOCKS) index_score_kernel(const ScoreParams a) {
  index_score_block<G>(a, blockIdx.x, blockIdx.y, gridDim.y);
}

struct MultiVerifyKsAdapter {
  ScoreParams a;

  __device__ __forceinline__ int tokens(int seq) const { return a.multi_slots[seq].rows; }

  __device__ __forceinline__ int visible(int seq, int t) const {
    const MultiVerifyMlaSlot &sl = a.multi_slots[seq];
    const int past = past_len(sl.past, sl.s_prev);
    const int g = min((past + t + 1) / KPOOL, sl.cap / KPOOL);
    return local_visible_pools(g, a.kpool_shard_world, a.kpool_shard_rank);
  }

  __device__ __forceinline__ void write_lengths(int seq, int t, int v) const {
    a.lengths[a.multi_slots[seq].row_offset + t] = v;
  }

  __device__ __forceinline__ int slot(int seq, int) const { return seq; }

  __device__ __forceinline__ uint4 load_k_vec(int slot_idx, int krow, int col) const {
    return __ldg(reinterpret_cast<const uint4 *>(a.multi_slots[slot_idx].kpool + (size_t)krow * IDX_DIM + col));
  }

  __device__ __forceinline__ uint4 load_q_vec(int seq, int t, int head, int col) const {
    const int r = a.multi_slots[seq].row_offset + t;
    return __ldg(reinterpret_cast<const uint4 *>(a.iq + (size_t)r * a.iq_ld + head * IDX_DIM + col));
  }

  __device__ __forceinline__ float load_w(int seq, int t, int head) const {
    const int r = a.multi_slots[seq].row_offset + t;
    return __ldg(a.w + (size_t)r * IDX_HEADS + head);
  }

  __device__ __forceinline__ float *score_row(int seq, int t) const {
    const int r = a.multi_slots[seq].row_offset + t;
    return a.scores + (size_t)r * a.stride;
  }

  __device__ __forceinline__ bool has_block_scores() const { return false; }

  __device__ __forceinline__ float *block_score_row(int, int) const { return nullptr; }
};

struct SingleVerifyKsAdapter {
  ScoreParams a;

  __device__ __forceinline__ int tokens(int) const { return a.s; }

  __device__ __forceinline__ int visible(int, int t) const {
    const int past = past_len(a.past, a.s_prev);
    const int g = a.tree_mode != 0 ? min(past / KPOOL, a.cap_pools) : min((past + t + 1) / KPOOL, a.cap_pools);
    return local_visible_pools(g, a.kpool_shard_world, a.kpool_shard_rank);
  }

  __device__ __forceinline__ void write_lengths(int, int t, int v) const { a.lengths[t] = v; }

  __device__ __forceinline__ int slot(int, int) const { return 0; }

  __device__ __forceinline__ uint4 load_k_vec(int, int krow, int col) const {
    return __ldg(reinterpret_cast<const uint4 *>(a.kpool + (size_t)krow * IDX_DIM + col));
  }

  __device__ __forceinline__ uint4 load_q_vec(int, int t, int head, int col) const {
    return __ldg(reinterpret_cast<const uint4 *>(a.iq + (size_t)t * a.iq_ld + head * IDX_DIM + col));
  }

  __device__ __forceinline__ float load_w(int, int t, int head) const {
    return __ldg(a.w + (size_t)t * IDX_HEADS + head);
  }

  __device__ __forceinline__ float *score_row(int, int t) const { return a.scores + (size_t)t * a.stride; }

  __device__ __forceinline__ bool has_block_scores() const { return false; }

  __device__ __forceinline__ float *block_score_row(int, int) const { return nullptr; }
};

// top-k: exact by (score descending, index ascending), indices out in ascending order and -1 padded. One block per row
// (four radix passes over order-preserving keys, then an index-order compaction), or chunks of a long row selected by their
// own blocks and merged.

constexpr int TOPK_THREADS = 1024;
constexpr int SPLIT_CHUNK = 8192;
constexpr int SPLIT_MAX = 16;
constexpr int TOPK_WARPS = TOPK_THREADS / WARP;
constexpr int TOPK_BINS = 256;
constexpr uint32_t TOPK_BIN_MASK = TOPK_BINS - 1;
constexpr int BINS_PER_LANE = TOPK_BINS / WARP;
constexpr int HIST_COPIES = 8;
constexpr int COMPACT_ITEMS = 4;
constexpr int COMPACT_CHUNK = TOPK_THREADS * COMPACT_ITEMS;
constexpr int RADIX_BITS = 8;
constexpr int RADIX_PASSES = 4;
constexpr int RADIX_TOP_SHIFT = 24;
constexpr uint32_t SIGN_BIT = 0x80000000u;
// Scan counts pack the above-pivot count over the pivot-tie count, 16 bits each (a chunk is COMPACT_CHUNK entries).
constexpr int COUNT_SHIFT = 16;
constexpr uint32_t COUNT_MASK = 0xffffu;
static_assert(TOPK_THREADS >= TOPK_BINS && TOPK_WARPS <= WARP && COMPACT_CHUNK <= COUNT_MASK, "top-k block shape");

struct TopkParams {
  const float *scores;
  const int *lengths;
  int *selected;
  uint32_t *work;
  int rows;
  int stride;
  int splits;
};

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
  uint32_t bins[TOPK_BINS];
  uint32_t warp_counts[TOPK_WARPS];
  uint32_t prefix;
  uint32_t remaining;
  uint32_t greater_seen;
  uint32_t equal_seen;
  uint32_t chunk_total;
  uint32_t valid;
};

// Radix select of the k-th best key of `length` > k keys: leaves the pivot key in sh.prefix and the number of entries equal to
// it that make the cut in sh.remaining.
template <class KeyFn> __device__ __forceinline__ void topk_radix(KeyFn key_of, int length, int k, TopkShared &sh) {
  const int tx = threadIdx.x;
  const int lane = tx % WARP;
  const int warp = tx / WARP;
  if (tx == 0) {
    sh.prefix = 0u;
    sh.remaining = static_cast<uint32_t>(k);
  }
  for (int word = tx; word < TOPK_BINS * HIST_COPIES; word += TOPK_THREADS) {
    sh.histogram[word] = 0u;
  }
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < RADIX_PASSES; ++pass) {
    const int shift = RADIX_TOP_SHIFT - pass * RADIX_BITS;
    const uint32_t prefix = sh.prefix;
    const uint32_t prefix_mask = pass == 0 ? 0u : (~0u << (shift + RADIX_BITS));
#pragma unroll 4
    for (int i = tx; i < length; i += TOPK_THREADS) {
      const uint32_t key = key_of(i);
      if ((key & prefix_mask) == prefix) {
        atomicAdd(&sh.histogram[((key >> shift) & TOPK_BIN_MASK) * HIST_COPIES + (lane & (HIST_COPIES - 1))], 1u);
      }
    }
    __syncthreads();
    // Each bin's thread also clears its copies for the next pass.
    if (tx < TOPK_BINS) {
      uint32_t total = 0u;
#pragma unroll
      for (int c = 0; c < HIST_COPIES; ++c) {
        total += sh.histogram[tx * HIST_COPIES + c];
        sh.histogram[tx * HIST_COPIES + c] = 0u;
      }
      sh.bins[tx] = total;
    }
    __syncthreads();
    if (warp == 0) {
      uint32_t count[BINS_PER_LANE];
      uint32_t lane_sum = 0u;
#pragma unroll
      for (int b = 0; b < BINS_PER_LANE; ++b) {
        count[b] = sh.bins[lane * BINS_PER_LANE + b];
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
            sh.prefix = prefix | (static_cast<uint32_t>(lane * BINS_PER_LANE + b) << shift);
            sh.remaining = left;
            break;
          }
        }
      }
    }
    __syncthreads();
  }
}

// Everything above the pivot is in, plus the first `ties` entries equal to it; emit(slot, position) gets the picks with the
// slots following position order.
template <class KeyFn, class EmitFn>
__device__ __forceinline__ void topk_compact(KeyFn key_of, int length, uint32_t pivot, uint32_t ties, EmitFn emit,
                                             TopkShared &sh) {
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
    uint32_t packed = 0u;
#pragma unroll
    for (int j = 0; j < COMPACT_ITEMS; ++j) {
      const bool live = first + j < length;
      keys[j] = live ? key_of(first + j) : 0u;
      packed += (live && keys[j] > pivot ? (1u << COUNT_SHIFT) : 0u) + (live && keys[j] == pivot ? 1u : 0u);
    }
    const uint32_t inclusive = warp_inclusive_scan(packed, lane);
    if (lane == WARP - 1) {
      sh.warp_counts[warp] = inclusive;
    }
    __syncthreads();
    if (warp == 0) {
      const uint32_t mine = lane < TOPK_WARPS ? sh.warp_counts[lane] : 0u;
      const uint32_t total = warp_inclusive_scan(mine, lane);
      if (lane < TOPK_WARPS) {
        sh.warp_counts[lane] = total - mine;
      }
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

// Rows of up to SPLIT_CHUNK scores keep their keys in shared memory for every pass; longer ones (only past SPLIT_MAX chunks,
// shorter long rows take the split kernels) reread the scores.
__global__ void __launch_bounds__(TOPK_THREADS) topk_kernel(const TopkParams a) {
  __shared__ TopkShared sh;
  __shared__ uint32_t keys_s[SPLIT_CHUNK];
  const int row = blockIdx.x;
  const int tx = threadIdx.x;
  const int length = min(max(a.lengths[row], 0), a.stride);
  const float *scores = a.scores + (size_t)row * a.stride;
  int *out = a.selected + (size_t)row * TOPK_POOLS;
  if (length <= TOPK_POOLS) {
    for (int i = tx; i < TOPK_POOLS; i += TOPK_THREADS) {
      out[i] = i < length ? i : -1;
    }
    return;
  }
  const bool staged = length <= SPLIT_CHUNK;
  if (staged) {
    for (int i = tx; i < length; i += TOPK_THREADS) {
      keys_s[i] = order_key(scores[i]);
    }
    __syncthreads();
  }
  auto key_of = [&](int i) { return staged ? keys_s[i] : order_key(scores[i]); };
  topk_radix(key_of, length, TOPK_POOLS, sh);
  const uint32_t pivot = sh.prefix;
  const uint32_t ties = sh.remaining;
  topk_compact(key_of, length, pivot, ties, [&](int slot, int i) { out[slot] = i; }, sh);
}

// Stage one of the split top-k: block (split, row) selects the best k of its chunk and leaves their keys and indices, in index
// order and padded with index -1, in work[(row * splits + split) * 2 * k ...].
__global__ void __launch_bounds__(TOPK_THREADS, 1) topk_chunk_kernel(const TopkParams a) {
  __shared__ TopkShared sh;
  __shared__ uint32_t keys_s[SPLIT_CHUNK];
  const int split = blockIdx.x;
  const int row = blockIdx.y;
  const int tx = threadIdx.x;
  const int length = min(max(a.lengths[row], 0), a.stride);
  if (length <= TOPK_POOLS) {
    return;
  }
  const int begin = split * SPLIT_CHUNK;
  const int local = max(0, min(length - begin, SPLIT_CHUNK));
  uint32_t *work_keys = a.work + ((size_t)row * a.splits + split) * 2 * TOPK_POOLS;
  int32_t *work_idx = reinterpret_cast<int32_t *>(work_keys + TOPK_POOLS);
  const float *scores = a.scores + (size_t)row * a.stride + begin;
  for (int i = tx; i < local; i += TOPK_THREADS) {
    keys_s[i] = order_key(scores[i]);
  }
  __syncthreads();
  if (local <= TOPK_POOLS) {
    for (int j = tx; j < TOPK_POOLS; j += TOPK_THREADS) {
      work_keys[j] = j < local ? keys_s[j] : 0u;
      work_idx[j] = j < local ? begin + j : -1;
    }
    return;
  }
  auto key_of = [&](int i) { return keys_s[i]; };
  topk_radix(key_of, local, TOPK_POOLS, sh);
  const uint32_t pivot = sh.prefix;
  const uint32_t ties = sh.remaining;
  topk_compact(key_of, local, pivot, ties,
               [&](int slot, int i) {
                 work_keys[slot] = keys_s[i];
                 work_idx[slot] = begin + i;
               },
               sh);
}

// Stage two: one block per row picks the best k of the splits * k candidates, which are already in index order.
__global__ void __launch_bounds__(TOPK_THREADS, 1) topk_merge_kernel(const TopkParams a) {
  __shared__ TopkShared sh;
  __shared__ uint32_t keys_s[SPLIT_MAX * TOPK_POOLS];
  const int row = blockIdx.x;
  const int tx = threadIdx.x;
  const int length = min(max(a.lengths[row], 0), a.stride);
  int *out = a.selected + (size_t)row * TOPK_POOLS;
  if (length <= TOPK_POOLS) {
    for (int j = tx; j < TOPK_POOLS; j += TOPK_THREADS) {
      out[j] = j < length ? j : -1;
    }
    return;
  }
  const int entries = a.splits * TOPK_POOLS;
  const uint32_t *row_work = a.work + (size_t)row * a.splits * 2 * TOPK_POOLS;
  auto at = [&](int e, int field) {
    return row_work[(e / TOPK_POOLS) * 2 * TOPK_POOLS + field * TOPK_POOLS + e % TOPK_POOLS];
  };
  if (tx == 0) {
    sh.valid = 0u;
  }
  __syncthreads();
  for (int base = 0; base < entries; base += TOPK_THREADS) {
    const int e = base + tx;
    const bool live = e < entries && static_cast<int32_t>(at(e, 1)) >= 0;
    if (e < entries) {
      keys_s[e] = live ? at(e, 0) : 0u;
    }
    const int live_count = __syncthreads_count(live);
    if (tx == 0) {
      sh.valid += static_cast<uint32_t>(live_count);
    }
  }
  for (int j = tx; j < TOPK_POOLS; j += TOPK_THREADS) {
    out[j] = -1;
  }
  __syncthreads();
  auto key_of = [&](int e) { return keys_s[e]; };
  // Up to k candidates: take them all (pivot 0 is below every live key, no ties).
  uint32_t pivot = 0u;
  uint32_t ties = 0u;
  if (sh.valid > static_cast<uint32_t>(TOPK_POOLS)) {
    topk_radix(key_of, entries, TOPK_POOLS, sh);
    pivot = sh.prefix;
    ties = sh.remaining;
  }
  topk_compact(key_of, entries, pivot, ties,
               [&](int slot, int e) { out[slot] = static_cast<int32_t>(at(e, 1)); }, sh);
}

constexpr int SHARD_MERGE_CAP = MAX_KPOOL_SHARD_WORLD * TOPK_POOLS;
constexpr int PACK_SHARD_THREADS = TOPK_POOLS;
constexpr uint32_t SHARD_POOL_EMPTY = 0xffffffffu;
static_assert(SHARD_MERGE_CAP == 2048 && (SHARD_MERGE_CAP / 2) == TOPK_THREADS,
              "2048-entry bitonic merge maps 1 pair per thread");

__global__ void __launch_bounds__(PACK_SHARD_THREADS)
pack_sharded_topk_kernel(const float *__restrict__ scores, const int32_t *__restrict__ local_sel,
                         uint32_t *__restrict__ packed, int rows, int stride, int shard_world, int shard_rank) {
  const int row = static_cast<int>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  if (row >= rows || tx >= TOPK_POOLS) {
    return;
  }
  const int lp = local_sel[(size_t)row * TOPK_POOLS + tx];
  uint32_t *dst = packed + (size_t)row * (2 * TOPK_POOLS);
  if (lp >= 0 && lp < stride) {
    dst[tx] = order_key(scores[(size_t)row * stride + lp]);
    dst[TOPK_POOLS + tx] = static_cast<uint32_t>(lp * shard_world + shard_rank);
  } else {
    dst[tx] = 0u;
    dst[TOPK_POOLS + tx] = SHARD_POOL_EMPTY;
  }
}

__global__ void __launch_bounds__(TOPK_THREADS, 1)
merge_sharded_topk_rows_kernel(const uint32_t *__restrict__ gathered, int32_t *__restrict__ out, int rows,
                               int shard_world) {
  __shared__ TopkShared sh;
  __shared__ uint32_t keys_s[SHARD_MERGE_CAP];
  __shared__ uint32_t pools_s[SHARD_MERGE_CAP];
  const int row = static_cast<int>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  if (row >= rows) {
    return;
  }
  for (int e = tx; e < SHARD_MERGE_CAP; e += TOPK_THREADS) {
    const int w = e / TOPK_POOLS;
    const int j = e % TOPK_POOLS;
    if (w < shard_world) {
      const uint32_t *src = gathered + ((size_t)w * rows + row) * (2 * TOPK_POOLS);
      keys_s[e] = src[j];
      pools_s[e] = src[TOPK_POOLS + j];
    } else {
      keys_s[e] = 0u;
      pools_s[e] = SHARD_POOL_EMPTY;
    }
  }
  __syncthreads();

  // Sort candidates ascending by global pool id so tie-breaking and output order match replicated top-k exactly.
  for (int k = 2; k <= SHARD_MERGE_CAP; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int blk = tx / j;
      const int off = tx % j;
      const int i = blk * (2 * j) + off;
      const int ixj = i + j;
      const bool asc = (i & k) == 0;
      const uint32_t pi = pools_s[i];
      const uint32_t pj = pools_s[ixj];
      if (asc ? (pi > pj) : (pi < pj)) {
        pools_s[i] = pj;
        pools_s[ixj] = pi;
        const uint32_t ki = keys_s[i];
        keys_s[i] = keys_s[ixj];
        keys_s[ixj] = ki;
      }
      __syncthreads();
    }
  }

  if (tx == 0) {
    sh.valid = 0u;
  }
  __syncthreads();
  for (int base = 0; base < SHARD_MERGE_CAP; base += TOPK_THREADS) {
    const int e = base + tx;
    const bool live = pools_s[e] != SHARD_POOL_EMPTY;
    const int c = __syncthreads_count(live);
    if (tx == 0) {
      sh.valid += static_cast<uint32_t>(c);
    }
  }
  __syncthreads();

  int32_t *row_out = out + (size_t)row * TOPK_POOLS;
  const int valid = static_cast<int>(sh.valid);
  if (valid <= TOPK_POOLS) {
    for (int j = tx; j < TOPK_POOLS; j += TOPK_THREADS) {
      row_out[j] = j < valid ? static_cast<int32_t>(pools_s[j]) : -1;
    }
    return;
  }
  for (int j = tx; j < TOPK_POOLS; j += TOPK_THREADS) {
    row_out[j] = -1;
  }
  __syncthreads();
  auto key_of = [&](int e) { return keys_s[e]; };
  topk_radix(key_of, valid, TOPK_POOLS, sh);
  const uint32_t pivot = sh.prefix;
  const uint32_t ties = sh.remaining;
  topk_compact(key_of, valid, pivot, ties,
               [&](int slot, int e) { row_out[slot] = static_cast<int32_t>(pools_s[e]); }, sh);
}

constexpr int STAGE_THREADS = 256;
constexpr int STAGE_MAX_BLOCKS = 1024;
constexpr int INDEX_K_BLK = 4096;
constexpr int SLAB_WARPS = 4;
constexpr int SLAB_THREADS = SLAB_WARPS * WARP;
constexpr int SLAB_POOLS_PER_WARP = 2 * WARP;
constexpr int SLAB_POOLS_PER_CTA = SLAB_WARPS * SLAB_POOLS_PER_WARP;
constexpr int DENSE_TOPK_THREADS = 256;
constexpr int UNFOLD_THREADS = TOPK_POOLS / 4;

struct SlabReduceParams {
  const float *dot_tile;
  const float *w;
  float *scores;
  int32_t *lengths;
  int32_t b_q;
  int32_t p0;
  int32_t k_len;
  int32_t stride;
  int32_t pos_base;
  int32_t cap_pools;
};

__global__ void __launch_bounds__(STAGE_THREADS)
stage_2d_f16_kernel(const __half *__restrict__ src, __half *__restrict__ dst, int rows, int src_ld, int dst_rows,
                    int cols) {
  const int vecs_per_row = cols / VEC_HALVES;
  const int total_vecs = dst_rows * vecs_per_row;
  for (int idx = blockIdx.x * STAGE_THREADS + threadIdx.x; idx < total_vecs; idx += gridDim.x * STAGE_THREADS) {
    const int r = idx / vecs_per_row;
    const int v = idx % vecs_per_row;
    const uint4 val =
        r < rows ? __ldg(reinterpret_cast<const uint4 *>(src + (size_t)r * src_ld) + v) : make_uint4(0u, 0u, 0u, 0u);
    reinterpret_cast<uint4 *>(dst + (size_t)r * cols)[v] = val;
  }
}

__global__ void __launch_bounds__(SLAB_THREADS) index_slab_reduce_kernel(const SlabReduceParams a) {
  const int q = blockIdx.y;
  const int vis = min((a.pos_base + q + 1) / KPOOL, a.cap_pools);
  if (a.p0 == 0 && blockIdx.x == 0 && threadIdx.x == 0) {
    a.lengths[q] = vis;
  }
  const int cta_p0 = blockIdx.x * SLAB_POOLS_PER_CTA;
  if (cta_p0 >= a.k_len || a.p0 + cta_p0 >= vis) {
    return;
  }
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int p_local = cta_p0 + warp * SLAB_POOLS_PER_WARP + lane * 2;
  const int p_global = a.p0 + p_local;
  const bool active = p_local < a.k_len && p_global < vis;
  const float w_lane = __ldg(a.w + (size_t)q * IDX_HEADS + lane);
  const float *q_dots = a.dot_tile + (size_t)q * IDX_HEADS * INDEX_K_BLK + p_local;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
#pragma unroll
  for (int h = 0; h < IDX_HEADS; ++h) {
    const float wh = __shfl_sync(FULL_MASK, w_lane, h);
    if (active) {
      const float2 df = __ldg(reinterpret_cast<const float2 *>(q_dots + (size_t)h * INDEX_K_BLK));
      acc0 = fmaf(fmaxf(df.x, 0.0f), wh, acc0);
      acc1 = fmaf(fmaxf(df.y, 0.0f), wh, acc1);
    }
  }
  if (!active) {
    return;
  }
  float *dst = a.scores + (size_t)q * a.stride + p_global;
  if (p_global + 1 < vis && p_local + 1 < a.k_len) {
    *reinterpret_cast<float2 *>(dst) = make_float2(acc0, acc1);
  } else {
    dst[0] = acc0;
  }
}

__global__ void __launch_bounds__(DENSE_TOPK_THREADS)
index_fill_dense_topk_kernel(int32_t *__restrict__ selected, int rows, int pos_base, int cap_pools) {
  const int q = blockIdx.x;
  if (q >= rows) {
    return;
  }
  const int vis = min((pos_base + q + 1) / KPOOL, cap_pools);
  int32_t *out = selected + (size_t)q * TOPK_POOLS;
  for (int i = threadIdx.x; i < TOPK_POOLS; i += DENSE_TOPK_THREADS) {
    out[i] = i < vis ? i : -1;
  }
}

__global__ void __launch_bounds__(UNFOLD_THREADS)
unfold_row_shares_kernel(const int32_t *__restrict__ gathered, int32_t *__restrict__ out, int rows, int half,
                         int world) {
  const int r = blockIdx.x;
  if (r >= rows) {
    return;
  }
  const int b = r / half;
  const int in_half = r % half;
  const int src_half = b < world ? (2 * b) : (2 * (2 * world - 1 - b) + 1);
  const int src_row = src_half * half + in_half;
  const int4 val = __ldg(reinterpret_cast<const int4 *>(gathered + (size_t)src_row * TOPK_POOLS) + threadIdx.x);
  reinterpret_cast<int4 *>(out + (size_t)r * TOPK_POOLS)[threadIdx.x] = val;
}

__global__ void __launch_bounds__(UNFOLD_THREADS)
pack_row_shares_u16_kernel(const int32_t *__restrict__ src, uint32_t *__restrict__ dst, int rows) {
  const int r = blockIdx.x;
  if (r >= rows) {
    return;
  }
  const int4 v = __ldg(reinterpret_cast<const int4 *>(src + (size_t)r * TOPK_POOLS) + threadIdx.x);
  const uint32_t c0 = static_cast<uint32_t>(v.x + 1) & 0xffffu;
  const uint32_t c1 = static_cast<uint32_t>(v.y + 1) & 0xffffu;
  const uint32_t c2 = static_cast<uint32_t>(v.z + 1) & 0xffffu;
  const uint32_t c3 = static_cast<uint32_t>(v.w + 1) & 0xffffu;
  reinterpret_cast<uint2 *>(dst + (size_t)r * (TOPK_POOLS / 2))[threadIdx.x] =
      make_uint2(c0 | (c1 << 16), c2 | (c3 << 16));
}

__global__ void __launch_bounds__(UNFOLD_THREADS)
unfold_row_shares_u16_kernel(const uint32_t *__restrict__ gathered, int32_t *__restrict__ out, int rows, int half,
                             int world) {
  const int r = blockIdx.x;
  if (r >= rows) {
    return;
  }
  const int b = r / half;
  const int in_half = r % half;
  const int src_half = b < world ? (2 * b) : (2 * (2 * world - 1 - b) + 1);
  const int src_row = src_half * half + in_half;
  const uint2 p =
      __ldg(reinterpret_cast<const uint2 *>(gathered + (size_t)src_row * (TOPK_POOLS / 2)) + threadIdx.x);
  const int4 val = make_int4(static_cast<int32_t>(p.x & 0xffffu) - 1, static_cast<int32_t>(p.x >> 16) - 1,
                             static_cast<int32_t>(p.y & 0xffffu) - 1, static_cast<int32_t>(p.y >> 16) - 1);
  reinterpret_cast<int4 *>(out + (size_t)r * TOPK_POOLS)[threadIdx.x] = val;
}

// attention: a row's entries are its selected pools' tokens (all complete pools when it has at most 512) and then the tokens
// of its incomplete pool. A CTA streams tiles of 64 entries for 16 heads (8 for TP=8 shapes) through an online softmax with the
// PV accumulators in registers; with several CTAs per row their partial (max, sum, acc) states merge in a fixed order.

constexpr int TILE = 64;
constexpr int ATT_WARPS = 16;
constexpr int ATT_THREADS = ATT_WARPS * WARP;
constexpr int GROUP_HEADS = 16;
constexpr int HALF_GROUP_HEADS = 8;
constexpr int KV_ROW_VECS = KV_DIM / VEC_HALVES;
constexpr int ATT_ROWS_PER_PASS = ATT_THREADS / KV_ROW_VECS;
constexpr int ATT_LOADS = TILE / ATT_ROWS_PER_PASS;
// Row stride of the kv tile; 16 halves of padding spread the wmma fragment loads over the banks.
constexpr int KV_LD = KV_DIM + 16;
constexpr int QK_HALVES = 2;
constexpr int QK_WARPS = (TILE / 16) * QK_HALVES;
constexpr int QK_SLICE = KV_DIM / QK_HALVES;
constexpr int QK_STEPS = QK_SLICE / 16;
constexpr int P_LD = TILE + 8;
constexpr int PV_DIMS = KV_DIM / ATT_WARPS;
constexpr int PV_FRAGS = PV_DIMS / 16;
constexpr int PV_STEPS = TILE / 16;
constexpr int FRAG_ELEMS = 16 * 16;
constexpr int Q_LOADS = GROUP_HEADS * KV_DIM / VEC_HALVES / (ATT_WARPS * WARP);
// float4 stores of a warp's [16 heads][32 dims] partial.
constexpr int PART_ROW_VECS = PV_DIMS / 4;
constexpr int MERGE_SPLIT = 2;
constexpr int MERGE_THREADS = KV_DIM / 2 / MERGE_SPLIT;
constexpr int MERGE_BATCH = 8;
constexpr int MAX_MERGE_CHUNKS = (TOPK_POOLS * KPOOL + KPOOL - 1 + TILE - 1) / TILE;
// Row of an accumulator fragment element i of a 16x16 tile on Volta: base(lane) + 2 * ((i >> 1) & 1).
constexpr int ACC_ROW_STRIDE = 2;
// Split a row over more CTAs until the grid covers this many waves of the SMs.
constexpr int ATT_TARGET_WAVES = 2;
static_assert(ATT_LOADS * ATT_ROWS_PER_PASS == TILE && TILE == 2 * WARP, "softmax gives each lane two entries of a head");
static_assert(ATT_WARPS == GROUP_HEADS, "softmax gives each head a warp");

struct AttnSmem {
  alignas(32) __half kv[TILE * KV_LD];
  alignas(32) __half q[GROUP_HEADS * KV_LD];
  alignas(32) float s[QK_WARPS][FRAG_ELEMS];
  alignas(32) __half p[GROUP_HEADS * P_LD];
  float alpha[GROUP_HEADS];
  float l[GROUP_HEADS];
  unsigned char live[TILE];
  int sel[TOPK_POOLS];
  int row_bi;
  int row_hist;
  int row_tail_start;
  int row_suffix_start;
  int row_entries;
  uint16_t row_mask;
};
constexpr size_t ATT_SMEM_BYTES = sizeof(AttnSmem);
static_assert(ATT_SMEM_BYTES <= 96 * 1024, "attention CTA exceeds the Volta shared memory ceiling");
static_assert(ATT_WARPS * PV_FRAGS * FRAG_ELEMS * sizeof(float) <= TILE * KV_LD * sizeof(__half), "output staging fits");

struct AttnParams {
  const __half *q;
  const __half *latent;
  const unsigned char *latent_i8;
  const int *sel;
  __half *out;
  float *part_acc;
  float *part_ml;
  const int *past;
  const RaggedMlaRow *ragged;
  const uint16_t *tree_mask;
  int rows;
  int heads;
  int groups;
  int s;
  int s_prev;
  int cap;
  int tiles_per_cta;
  int chunks;
  int i8;
  float score_scale_log2;
  MultiVerifyMlaSlot multi_slots[MAX_MULTI_VERIFY_SLOTS];
  int32_t n_multi_slots;
  int32_t multi_pad;
  float *lse_out;
  int32_t lat_cap;
  int32_t dcp_size;
  int32_t dcp_rank;
  int32_t prefill_bq;
};
static_assert(sizeof(AttnParams) <= 4096, "AttnParams fits SM70 4KB param limit");

struct RowInfo {
  int bi;
  int hist;
  int tail_start;
  int suffix_start;
  int entries;
  uint16_t mask;
};

__device__ __forceinline__ RowInfo row_info(const AttnParams &p, int r) {
  if (p.n_multi_slots > 0) {
    const int si = find_multi_slot(p.multi_slots, p.n_multi_slots, r);
    const MultiVerifyMlaSlot &sl = p.multi_slots[si];
    const int pos = past_len(sl.past, sl.s_prev) + (r - sl.row_offset);
    const int n_pools = (pos + 1) / KPOOL;
    RowInfo row;
    row.bi = si;
    row.hist = min(n_pools, TOPK_POOLS) * KPOOL;
    row.tail_start = n_pools * KPOOL;
    row.suffix_start = -1;
    row.entries = row.hist + pos + 1 - row.tail_start;
    row.mask = 0xffffu;
    return row;
  }
  if (p.tree_mask != nullptr) {
    const int base = past_len(p.past, p.s_prev);
    const int n_pools = base / KPOOL;
    RowInfo row;
    row.bi = 0;
    row.hist = min(n_pools, TOPK_POOLS) * KPOOL;
    row.tail_start = n_pools * KPOOL;
    row.suffix_start = row.hist + (base - row.tail_start);
    row.entries = row.suffix_start + p.s;
    row.mask = __ldg(p.tree_mask + r);
    return row;
  }
  const int pos = p.ragged != nullptr ? p.ragged[r].past : (past_len(p.past, p.s_prev) + r % p.s);
  const int n_pools = (pos + 1) / KPOOL;
  RowInfo row;
  row.bi = r / p.s;
  row.hist = min(n_pools, TOPK_POOLS) * KPOOL;
  row.tail_start = n_pools * KPOOL;
  row.suffix_start = -1;
  row.entries = row.hist + pos + 1 - row.tail_start;
  row.mask = 0xffffu;
  return row;
}

// `sel` is the row's selection staged in shared memory, or null for every complete pool.
__device__ __forceinline__ int entry_token(const RowInfo &row, const int *sel, int e) {
  if (e >= row.entries) {
    return -1;
  }
  if (e < row.hist) {
    const int pool = sel != nullptr ? sel[e / KPOOL] : e / KPOOL;
    return pool < 0 ? -1 : pool * KPOOL + e % KPOOL;
  }
  if (row.suffix_start >= 0 && e >= row.suffix_start) {
    const int node = e - row.suffix_start;
    return ((row.mask >> node) & 1u) ? (row.tail_start + e - row.hist) : -1;
  }
  return row.tail_start + e - row.hist;
}

__device__ __forceinline__ uint32_t pack_half2(float a, float b) {
  const __half2 v = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t *>(&v);
}

__device__ __forceinline__ int acc_row_base(int lane) {
  return (lane & 1) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4;
}

// A latent row as the attention kernel stages it from the cache (Raw) and expands to f16 for shared memory.
struct F16Tile {
  struct Raw {
    uint4 v;
  };
  struct CacheCtx {
    const __half *lat;
  };
  static __device__ __forceinline__ CacheCtx bind(const AttnParams &p, int bi) {
    const int lat_stride = p.lat_cap > 0 ? p.lat_cap : p.cap;
    const __half *lat = p.n_multi_slots > 0
                            ? p.multi_slots[bi].latent
                            : (p.ragged != nullptr ? p.ragged[bi].latent : (p.latent + (size_t)bi * lat_stride * KV_DIM));
    return CacheCtx{lat};
  }
  static __device__ __forceinline__ Raw zero() { return Raw{make_uint4(0u, 0u, 0u, 0u)}; }
  static __device__ __forceinline__ Raw load_warp(CacheCtx &ctx, int tok, int vec, int /*lane*/) {
    return Raw{__ldg(reinterpret_cast<const uint4 *>(ctx.lat + (size_t)tok * KV_DIM) + vec)};
  }
  static __device__ __forceinline__ uint4 halves(const Raw &r) { return r.v; }
};

// Bytes of an int8 pair become the halves 1024 + (x + 128) by prepending the exponent byte of 1024.0 to the sign-flipped
// value, so subtracting 1152 leaves x exactly; the group scale multiplies after, rounding once like an f32 product would.
constexpr uint32_t I8_SIGN_FLIP = 0x80808080u;
constexpr uint32_t I8_EXPONENT_BYTES = 0x64646464u;
constexpr uint32_t I8_PERM_FIRST_PAIR = 0x5140u;
constexpr uint32_t I8_PERM_SECOND_PAIR = 0x5342u;
constexpr uint32_t I8_BIAS_HALF2 = 0x64806480u;

__device__ __forceinline__ __half2 half2_from_bits(uint32_t v) { return *reinterpret_cast<__half2 *>(&v); }

struct I8Tile {
  struct Raw {
    uint2 q;
    __half2 scale;
  };
  struct CacheCtx {
    const uint64_t *kv_dir;
    const uint64_t *sc_dir;
    const unsigned char *flat_base;
    int tier_max_blocks;
    int cached_blk;
    uint64_t cached_kv_base;
    uint64_t cached_sc_base;
  };
  static __device__ __forceinline__ CacheCtx bind(const AttnParams &p, int bi) {
    const int tier_max_blocks =
        p.n_multi_slots > 0 ? p.multi_slots[bi].pad0 : (p.ragged != nullptr ? p.ragged[bi].pad0 : p.multi_pad);
    if (tier_max_blocks > 0) {
      const uint64_t *kv_dir = reinterpret_cast<const uint64_t *>(
          p.n_multi_slots > 0 ? p.multi_slots[bi].latent : (p.ragged != nullptr ? p.ragged[bi].latent : p.latent));
      const uint64_t *sc_dir = reinterpret_cast<const uint64_t *>(
          p.n_multi_slots > 0 ? p.multi_slots[bi].latent_i8
                              : (p.ragged != nullptr ? p.ragged[bi].latent_i8 : p.latent_i8));
      return CacheCtx{kv_dir, sc_dir, nullptr, tier_max_blocks, -1, 0u, 0u};
    }
    const int lat_stride = p.lat_cap > 0 ? p.lat_cap : p.cap;
    const unsigned char *base =
        p.n_multi_slots > 0
            ? p.multi_slots[bi].latent_i8
            : (p.ragged != nullptr ? p.ragged[bi].latent_i8 : (p.latent_i8 + (size_t)bi * lat_stride * LAT_I8_ROW_BYTES));
    return CacheCtx{nullptr, nullptr, base, 0, -1, 0u, 0u};
  }
  static __device__ __forceinline__ Raw zero() { return Raw{make_uint2(0u, 0u), half2_from_bits(0u)}; }
  // Requires warp-uniform tok (all 32 lanes cover one 256-dim half of the same token row).
  static __device__ __forceinline__ Raw load_warp(CacheCtx &ctx, int tok, int vec, int lane) {
    const unsigned char *kv_row = nullptr;
    const __half *sc_row = nullptr;
    if (ctx.tier_max_blocks > 0) {
      const int blk = tok >> TIER_BLOCK_SHIFT;
      const int off = tok & TIER_BLOCK_MASK;
      if (blk < 0 || blk >= ctx.tier_max_blocks) {
        return zero();
      }
      if (blk != ctx.cached_blk) {
        uint64_t kv_base = 0u;
        uint64_t sc_base = 0u;
        if (lane == 0) {
          kv_base = __ldg(ctx.kv_dir + blk);
          sc_base = __ldg(ctx.sc_dir + blk);
        }
        ctx.cached_blk = blk;
        ctx.cached_kv_base = warp_bcast_u64(kv_base);
        ctx.cached_sc_base = warp_bcast_u64(sc_base);
      }
      if (ctx.cached_kv_base == 0u || ctx.cached_sc_base == 0u) {
        return zero();
      }
      kv_row = reinterpret_cast<const unsigned char *>(ctx.cached_kv_base) + static_cast<size_t>(off) * KV_DIM;
      sc_row = reinterpret_cast<const __half *>(ctx.cached_sc_base) + static_cast<size_t>(off) * LAT_GROUPS;
    } else {
      const unsigned char *row = ctx.flat_base + static_cast<size_t>(tok) * LAT_I8_ROW_BYTES;
      kv_row = row;
      sc_row = reinterpret_cast<const __half *>(row + KV_DIM);
    }
    Raw r;
    r.q = __ldg(reinterpret_cast<const uint2 *>(kv_row) + vec);
    uint32_t sc_bits = 0u;
    if (lane < 4) {
      const __half2 h2 = __half2half2(__ldg(sc_row + (vec >> 5) * 4 + lane));
      sc_bits = *reinterpret_cast<const uint32_t *>(&h2);
    }
    r.scale = half2_from_bits(__shfl_sync(FULL_MASK, sc_bits, lane >> 3));
    return r;
  }
  static __device__ __forceinline__ uint4 halves(const Raw &r) {
    const __half2 bias = half2_from_bits(I8_BIAS_HALF2);
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t w = (k < 2 ? r.q.x : r.q.y) ^ I8_SIGN_FLIP;
      const uint32_t pair = __byte_perm(w, I8_EXPONENT_BYTES, (k & 1) ? I8_PERM_SECOND_PAIR : I8_PERM_FIRST_PAIR);
      const __half2 v = __hmul2(__hsub2(half2_from_bits(pair), bias), r.scale);
      o[k] = *reinterpret_cast<const uint32_t *>(&v);
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
  }
};

template <int GH, typename Tile>
__global__ void __launch_bounds__(ATT_THREADS, 1) attn_kernel(const AttnParams p) {
  constexpr int PART_STORES_GH = GH * PART_ROW_VECS / WARP;
  extern __shared__ __align__(32) unsigned char smem_raw[];
  AttnSmem &sm = *reinterpret_cast<AttnSmem *>(smem_raw);
  const int c = blockIdx.x;
  const int r = blockIdx.y;
  const int g = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const RowInfo row = row_info(p, r);
  const int n_tiles = (row.entries + TILE - 1) / TILE;
  const int t_begin = c * p.tiles_per_cta;
  const int t_end = min(t_begin + p.tiles_per_cta, n_tiles);
  if (t_begin >= t_end) {
    return;
  }

  // q and the selection go out together; the selection is staged once so no tile's gather waits on it.
  const __half *q_src = p.q + ((size_t)r * p.heads + g * GH) * KV_DIM;
  uint4 q_regs[Q_LOADS];
#pragma unroll
  for (int i = 0; i < Q_LOADS; ++i) {
    const int h = (tid + i * ATT_THREADS) / KV_ROW_VECS;
    const int v = (tid + i * ATT_THREADS) % KV_ROW_VECS;
    q_regs[i] = h < GH ? __ldg(reinterpret_cast<const uint4 *>(q_src + h * KV_DIM) + v) : make_uint4(0u, 0u, 0u, 0u);
  }

  if (tid == 0) {
    sm.row_bi = row.bi;
    sm.row_hist = row.hist;
    sm.row_tail_start = row.tail_start;
    sm.row_suffix_start = row.suffix_start;
    sm.row_entries = row.entries;
    sm.row_mask = row.mask;
  }
  if (p.sel != nullptr) {
    for (int i = tid; i < TOPK_POOLS; i += ATT_THREADS) {
      sm.sel[i] = __ldg(p.sel + (size_t)r * TOPK_POOLS + i);
    }
  }
  __syncthreads();
  const int *sel = p.sel != nullptr ? sm.sel : nullptr;

  // Store q into shared memory before staging the first KV tile so q_regs do not overlap regs[ATT_LOADS].
#pragma unroll
  for (int i = 0; i < Q_LOADS; ++i) {
    const int h = (tid + i * ATT_THREADS) / KV_ROW_VECS;
    const int v = (tid + i * ATT_THREADS) % KV_ROW_VECS;
    *reinterpret_cast<uint4 *>(sm.q + h * KV_LD + v * VEC_HALVES) = q_regs[i];
  }

  static_assert(KV_ROW_VECS == 2 * WARP, "attn warp-uniform token row");
  const int vec = tid % KV_ROW_VECS;
  const int e0 = tid / KV_ROW_VECS;
  typename Tile::CacheCtx tile_ctx = Tile::bind(p, sm.row_bi);
  typename Tile::Raw regs[ATT_LOADS];
  bool live[ATT_LOADS];
  auto load_tile = [&](int t) {
    const RowInfo rinfo{sm.row_bi, sm.row_hist, sm.row_tail_start, sm.row_suffix_start, sm.row_entries, sm.row_mask};
#pragma unroll
    for (int i = 0; i < ATT_LOADS; ++i) {
      const int global_tok = entry_token(rinfo, sel, t * TILE + e0 + i * ATT_ROWS_PER_PASS);
      const int tok = dcp_map_tok(global_tok, p.dcp_size, p.dcp_rank);
      live[i] = tok >= 0;
      regs[i] = live[i] ? Tile::load_warp(tile_ctx, tok, vec, lane) : Tile::zero();
    }
  };
  load_tile(t_begin);

  float m_run = NEG_INF;
  float l_run = 0.0f;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[PV_FRAGS];
#pragma unroll
  for (int j = 0; j < PV_FRAGS; ++j) {
    wmma::fill_fragment(oacc[j], 0.0f);
  }
  const int row_base = acc_row_base(lane);

  for (int t = t_begin; t < t_end; ++t) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < ATT_LOADS; ++i) {
      const int e = e0 + i * ATT_ROWS_PER_PASS;
      *reinterpret_cast<uint4 *>(sm.kv + e * KV_LD + vec * VEC_HALVES) = Tile::halves(regs[i]);
      if (vec == 0) {
        sm.live[e] = live[i];
      }
    }
    if (t + 1 < t_end) {
      load_tile(t + 1);
    }
    __syncthreads();

    if (warp < QK_WARPS) {
      const int et = warp / QK_HALVES;
      const int half = warp % QK_HALVES;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc;
      wmma::fill_fragment(sacc, 0.0f);
#pragma unroll
      for (int kk = 0; kk < QK_STEPS; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
        wmma::load_matrix_sync(qa, sm.q + half * QK_SLICE + kk * 16, KV_LD);
        wmma::load_matrix_sync(kb, sm.kv + et * 16 * KV_LD + half * QK_SLICE + kk * 16, KV_LD);
        wmma::mma_sync(sacc, qa, kb, sacc);
      }
      wmma::store_matrix_sync(sm.s[warp], sacc, 16, wmma::mem_row_major);
    }
    __syncthreads();

    {
      const int h = warp;
      float pv[2] = {0.0f, 0.0f};
      float alpha = 1.0f;
      if (h < GH) {
        float s2[2];
        float mt = NEG_INF;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int e = lane * 2 + j;
          const int et = e / 16;
          const int col = h * 16 + e % 16;
          const float sc = sm.s[et * QK_HALVES][col] + sm.s[et * QK_HALVES + 1][col];
          s2[j] = sm.live[e] ? sc * p.score_scale_log2 : NEG_INF;
          mt = fmaxf(mt, s2[j]);
        }
        mt = warp_max(mt);
        const float m_new = fmaxf(m_run, mt);
        if (m_new != NEG_INF) {
          alpha = exp2f(m_run - m_new);
          pv[0] = exp2f(s2[0] - m_new);
          pv[1] = exp2f(s2[1] - m_new);
        }
        const float l = warp_sum(pv[0] + pv[1]);
        l_run = fmaf(l_run, alpha, l);
        m_run = m_new;
      }
      *reinterpret_cast<__half2 *>(sm.p + h * P_LD + lane * 2) = __floats2half2_rn(pv[0], pv[1]);
      if (lane == 0) {
        sm.alpha[h] = alpha;
      }
    }
    __syncthreads();

    const float alpha_lo = sm.alpha[row_base];
    const float alpha_hi = sm.alpha[row_base + ACC_ROW_STRIDE];
#pragma unroll
    for (int j = 0; j < PV_FRAGS; ++j) {
#pragma unroll
      for (int i = 0; i < oacc[j].num_elements; ++i) {
        oacc[j].x[i] *= ((i >> 1) & 1) ? alpha_hi : alpha_lo;
      }
    }
#pragma unroll
    for (int kt = 0; kt < PV_STEPS; ++kt) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
      wmma::load_matrix_sync(pa, sm.p + kt * 16, P_LD);
#pragma unroll
      for (int j = 0; j < PV_FRAGS; ++j) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
        wmma::load_matrix_sync(vb, sm.kv + kt * 16 * KV_LD + warp * PV_DIMS + j * 16, KV_LD);
        wmma::mma_sync(oacc[j], pa, vb, oacc[j]);
      }
    }
  }

  if (p.chunks == 1) {
    float *stage = reinterpret_cast<float *>(sm.kv) + warp * PV_FRAGS * FRAG_ELEMS;
#pragma unroll
    for (int j = 0; j < PV_FRAGS; ++j) {
      wmma::store_matrix_sync(stage + j * FRAG_ELEMS, oacc[j], 16, wmma::mem_row_major);
    }
    if (lane == 0) {
      sm.l[warp] = l_run;
      if (p.lse_out != nullptr && warp < GH) {
        reinterpret_cast<float2 *>(p.lse_out)[(size_t)r * p.heads + g * GH + warp] =
            make_float2(m_run, l_run);
      }
    }
    __syncthreads();
    const int h = lane / PV_FRAGS;
    const int j = lane % PV_FRAGS;
    if (h < GH) {
      const float inv = sm.l[h] > 0.0f ? (1.0f / sm.l[h]) : 0.0f;
      const float *src = stage + j * FRAG_ELEMS + h * 16;
      uint32_t words[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        words[i] = pack_half2(src[2 * i] * inv, src[2 * i + 1] * inv);
      }
      uint4 *dst = reinterpret_cast<uint4 *>(p.out + ((size_t)r * p.heads + g * GH + h) * KV_DIM + warp * PV_DIMS +
                                             j * 16);
      dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
      dst[1] = make_uint4(words[4], words[5], words[6], words[7]);
    }
    return;
  }
  const size_t part = ((size_t)r * gridDim.z + g) * p.chunks + c;
  float2 *part_ml = reinterpret_cast<float2 *>(p.part_ml);
  if (lane == 0 && warp < GH) {
    part_ml[part * GH + warp] = make_float2(m_run, l_run);
  }
  // Through a warp-private staging tile so each head's 32 dims leave as one 128-byte segment.
  __syncthreads();
  float *stage = reinterpret_cast<float *>(sm.kv) + warp * PV_FRAGS * FRAG_ELEMS;
#pragma unroll
  for (int j = 0; j < PV_FRAGS; ++j) {
    wmma::store_matrix_sync(stage + j * FRAG_ELEMS, oacc[j], 16, wmma::mem_row_major);
  }
  __syncwarp();
  float *acc_out = p.part_acc + part * GH * KV_DIM + warp * PV_DIMS;
#pragma unroll
  for (int i = 0; i < PART_STORES_GH; ++i) {
    const int idx = i * WARP + lane;
    const int h = idx / PART_ROW_VECS;
    const int q4 = idx % PART_ROW_VECS;
    const int j = q4 / (16 / 4);
    const float4 v = *reinterpret_cast<const float4 *>(stage + j * FRAG_ELEMS + h * 16 + (q4 % (16 / 4)) * 4);
    *reinterpret_cast<float4 *>(acc_out + (size_t)h * KV_DIM + q4 * 4) = v;
  }
}

constexpr int PRE_BQ = 2;
constexpr int PRE_Q_ROWS = PRE_BQ * HALF_GROUP_HEADS;
constexpr int PRE_TILE = 16;
constexpr int PRE_KV_LD = KV_DIM + 8;
constexpr int PRE_P_LD = PRE_TILE + 8;
constexpr int PRE_LOADS = PRE_TILE / ATT_ROWS_PER_PASS;
constexpr int PRE_Q_LOADS = PRE_Q_ROWS * KV_ROW_VECS / ATT_THREADS;
constexpr int PRE_QK_SLICE = KV_DIM / ATT_WARPS;
constexpr int PRE_QK_STEPS = PRE_QK_SLICE / 16;
constexpr int PRE_S_BUFS = ATT_WARPS / 2;
constexpr int PRE_MAX_UNION = PRE_BQ * TOPK_POOLS;
static_assert(PRE_Q_ROWS == 16 && PRE_LOADS * ATT_ROWS_PER_PASS == PRE_TILE && PRE_Q_LOADS == 2,
              "prefill attention block shape");

struct PrefillAttnSmem {
  union {
    struct {
      alignas(32) __half kv[PRE_TILE * PRE_KV_LD];
      alignas(32) __half q[PRE_Q_ROWS * PRE_KV_LD];
    } t;
    alignas(32) float stage[ATT_WARPS * PV_FRAGS * FRAG_ELEMS];
  } u;
  union {
    alignas(32) float s[PRE_S_BUFS][FRAG_ELEMS];
    struct {
      int sel0[TOPK_POOLS];
      int sel1[TOPK_POOLS];
      int c_arr[TOPK_POOLS];
      uint32_t warp_scan[ATT_WARPS];
      int extra;
    } init;
  } m;
  alignas(32) __half p[PRE_Q_ROWS * PRE_P_LD];
  float alpha[PRE_Q_ROWS];
  float l[PRE_Q_ROWS];
  int union_pool[PRE_MAX_UNION];
  unsigned char union_mask[PRE_MAX_UNION];
  unsigned char live[PRE_TILE];
  int u_pools;
  int pool_entries;
  int tail0_start;
  int tail0_len;
  int tail1_start;
  int total_entries;
  int n_tiles;
  int r0;
  int valid1;
  int bi;
};
constexpr size_t PREFILL_ATT_SMEM_BYTES = sizeof(PrefillAttnSmem);
static_assert(PREFILL_ATT_SMEM_BYTES <= 48 * 1024, "prefill attention exceeds 48 KB two-CTA smem budget");

__device__ __forceinline__ int lower_bound_int(const int *arr, int n, int target) {
  int lo = 0;
  int hi = n;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (arr[mid] < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

template <typename Tile>
__global__ void __launch_bounds__(ATT_THREADS, 2) prefill_attn_kernel(const AttnParams p) {
  extern __shared__ __align__(32) unsigned char smem_raw[];
  PrefillAttnSmem &sm = *reinterpret_cast<PrefillAttnSmem *>(smem_raw);
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int pairs_per_seq = (p.s + 1) / 2;
  const int bi = blockIdx.y / pairs_per_seq;
  const int q0 = (blockIdx.y % pairs_per_seq) * PRE_BQ;
  const bool valid1 = q0 + 1 < p.s;
  const int r0 = bi * p.s + q0;
  const int r1 = r0 + 1;
  const int pos0 = p.s_prev + q0;
  const int pos1 = pos0 + 1;
  const int g = blockIdx.z;

#pragma unroll
  for (int i = 0; i < PRE_Q_LOADS; ++i) {
    const int idx = tid + i * ATT_THREADS;
    const int qh = idx / KV_ROW_VECS;
    const int v = idx % KV_ROW_VECS;
    const int q_sub = qh / HALF_GROUP_HEADS;
    const int h_local = qh % HALF_GROUP_HEADS;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (q_sub == 0 || valid1) {
      const int r_q = q_sub == 0 ? r0 : r1;
      const __half *q_row = p.q + ((size_t)r_q * p.heads + g * HALF_GROUP_HEADS + h_local) * KV_DIM;
      qv = __ldg(reinterpret_cast<const uint4 *>(q_row) + v);
    }
    *reinterpret_cast<uint4 *>(sm.u.t.q + qh * PRE_KV_LD + v * VEC_HALVES) = qv;
  }

  const int n_pools0 = (pos0 + 1) / KPOOL;
  const int n_pools1 = valid1 ? (pos1 + 1) / KPOOL : 0;
  if (p.sel != nullptr) {
    const int a = __ldg(p.sel + (size_t)r0 * TOPK_POOLS + tid);
    const int b = valid1 ? __ldg(p.sel + (size_t)r1 * TOPK_POOLS + tid) : -1;
    sm.m.init.sel0[tid] = a;
    sm.m.init.sel1[tid] = b;
    const int len0 = __syncthreads_count(a >= 0);
    const int len1 = __syncthreads_count(b >= 0);
    const int ja = tid < len1 ? lower_bound_int(sm.m.init.sel0, len0, b) : 0;
    const bool keep_c = tid < len1 && (ja >= len0 || sm.m.init.sel0[ja] != b);
    const uint32_t inc = warp_inclusive_scan(keep_c ? 1u : 0u, lane);
    if (lane == WARP - 1) {
      sm.m.init.warp_scan[warp] = inc;
    }
    __syncthreads();
    if (warp == 0) {
      const uint32_t mine = lane < ATT_WARPS ? sm.m.init.warp_scan[lane] : 0u;
      const uint32_t tot = warp_inclusive_scan(mine, lane);
      if (lane < ATT_WARPS) {
        sm.m.init.warp_scan[lane] = tot - mine;
      }
      if (lane == WARP - 1) {
        sm.m.init.extra = static_cast<int>(tot);
      }
    }
    __syncthreads();
    const int extra = sm.m.init.extra;
    if (keep_c) {
      sm.m.init.c_arr[sm.m.init.warp_scan[warp] + inc - 1u] = b;
    }
    __syncthreads();
    if (tid < len0) {
      const int jb = lower_bound_int(sm.m.init.sel1, len1, a);
      const bool in_b = jb < len1 && sm.m.init.sel1[jb] == a;
      const int rank_c = lower_bound_int(sm.m.init.c_arr, extra, a);
      sm.union_pool[tid + rank_c] = a;
      sm.union_mask[tid + rank_c] = in_b ? 3 : 1;
    }
    if (tid < extra) {
      const int c_val = sm.m.init.c_arr[tid];
      const int rank_a = lower_bound_int(sm.m.init.sel0, len0, c_val);
      sm.union_pool[tid + rank_a] = c_val;
      sm.union_mask[tid + rank_a] = 2;
    }
    if (tid == 0) {
      sm.u_pools = len0 + extra;
    }
    __syncthreads();
  } else {
    const int hp0 = min(n_pools0, TOPK_POOLS);
    const int hp1 = min(n_pools1, TOPK_POOLS);
    const int u = max(hp0, hp1);
    for (int i = tid; i < u; i += ATT_THREADS) {
      sm.union_pool[i] = i;
      sm.union_mask[i] = static_cast<unsigned char>((i < hp0 ? 1 : 0) | (i < hp1 ? 2 : 0));
    }
    if (tid == 0) {
      sm.u_pools = u;
    }
    __syncthreads();
  }

  if (tid == 0) {
    const int pe = sm.u_pools * KPOOL;
    const int t0s = n_pools0 * KPOOL;
    const int t0l = pos0 + 1 - t0s;
    const int t1s = n_pools1 * KPOOL;
    const int t1l = valid1 ? (pos1 + 1 - t1s) : 0;
    const int tot = pe + t0l + t1l;
    sm.pool_entries = pe;
    sm.tail0_start = t0s;
    sm.tail0_len = t0l;
    sm.tail1_start = t1s;
    sm.total_entries = tot;
    sm.n_tiles = (tot + PRE_TILE - 1) / PRE_TILE;
    sm.r0 = r0;
    sm.valid1 = valid1 ? 1 : 0;
    sm.bi = bi;
  }
  __syncthreads();
  const int n_tiles = sm.n_tiles;

  const int vec = tid % KV_ROW_VECS;
  const int e0 = tid / KV_ROW_VECS;
  typename Tile::CacheCtx tile_ctx = Tile::bind(p, sm.bi);
  typename Tile::Raw regs[PRE_LOADS];
  unsigned char mask_regs[PRE_LOADS];
  auto load_tile = [&](int t) {
    const int pool_entries = sm.pool_entries;
    const int tail0_end = pool_entries + sm.tail0_len;
    const int total_entries = sm.total_entries;
#pragma unroll
    for (int i = 0; i < PRE_LOADS; ++i) {
      const int e = t * PRE_TILE + e0 + i * ATT_ROWS_PER_PASS;
      int tok = -1;
      unsigned char m = 0;
      if (e < pool_entries) {
        const int u = e / KPOOL;
        tok = sm.union_pool[u] * KPOOL + (e % KPOOL);
        m = sm.union_mask[u];
      } else if (e < tail0_end) {
        tok = sm.tail0_start + (e - pool_entries);
        m = 1;
      } else if (e < total_entries) {
        tok = sm.tail1_start + (e - tail0_end);
        m = 2;
      }
      tok = dcp_map_tok(tok, p.dcp_size, p.dcp_rank);
      if (tok < 0) {
        m = 0;
      }
      mask_regs[i] = m;
      regs[i] = m != 0 ? Tile::load_warp(tile_ctx, tok, vec, lane) : Tile::zero();
    }
  };
  load_tile(0);

  float m_run = NEG_INF;
  float l_run = 0.0f;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[PV_FRAGS];
#pragma unroll
  for (int j = 0; j < PV_FRAGS; ++j) {
    wmma::fill_fragment(oacc[j], 0.0f);
  }

  for (int t = 0; t < n_tiles; ++t) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < PRE_LOADS; ++i) {
      const int e = e0 + i * ATT_ROWS_PER_PASS;
      *reinterpret_cast<uint4 *>(sm.u.t.kv + e * PRE_KV_LD + vec * VEC_HALVES) = Tile::halves(regs[i]);
      if (vec == 0) {
        sm.live[e] = mask_regs[i];
      }
    }
    if (t + 1 < n_tiles) {
      load_tile(t + 1);
    }
    __syncthreads();

    {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc;
      wmma::fill_fragment(sacc, 0.0f);
      const int k_base = warp * PRE_QK_SLICE;
#pragma unroll
      for (int kk = 0; kk < PRE_QK_STEPS; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
        wmma::load_matrix_sync(qa, sm.u.t.q + k_base + kk * 16, PRE_KV_LD);
        wmma::load_matrix_sync(kb, sm.u.t.kv + k_base + kk * 16, PRE_KV_LD);
        wmma::mma_sync(sacc, qa, kb, sacc);
      }
      if (warp >= PRE_S_BUFS) {
        wmma::store_matrix_sync(sm.m.s[warp - PRE_S_BUFS], sacc, 16, wmma::mem_row_major);
      }
      __syncthreads();
      if (warp < PRE_S_BUFS) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> hi_acc;
        wmma::load_matrix_sync(hi_acc, sm.m.s[warp], 16, wmma::mem_row_major);
#pragma unroll
        for (int i = 0; i < sacc.num_elements; ++i) {
          sacc.x[i] += hi_acc.x[i];
        }
        wmma::store_matrix_sync(sm.m.s[warp], sacc, 16, wmma::mem_row_major);
      }
    }
    __syncthreads();

    {
      const int h = warp;
      const int e = lane & (PRE_TILE - 1);
      const int b0 = (lane >> 4) * 4;
      const int col = h * 16 + e;
      float sc = (sm.m.s[b0][col] + sm.m.s[b0 + 1][col]) + (sm.m.s[b0 + 2][col] + sm.m.s[b0 + 3][col]);
      sc += __shfl_xor_sync(FULL_MASK, sc, 16);
      const unsigned char q_bit = static_cast<unsigned char>(1u << (warp / HALF_GROUP_HEADS));
      const bool entry_live = lane < PRE_TILE && (sm.live[e] & q_bit) != 0;
      const float s_val = entry_live ? sc * p.score_scale_log2 : NEG_INF;
      const float mt = warp_max(s_val);
      const float m_new = fmaxf(m_run, mt);
      float alpha = 1.0f;
      float pv = 0.0f;
      if (m_new != NEG_INF) {
        alpha = exp2f(m_run - m_new);
        if (entry_live) {
          pv = exp2f(s_val - m_new);
        }
      }
      const float l = warp_sum(pv);
      l_run = fmaf(l_run, alpha, l);
      m_run = m_new;
      if (lane < PRE_TILE) {
        sm.p[h * PRE_P_LD + lane] = __float2half_rn(pv);
      }
      if (lane == 0) {
        sm.alpha[h] = alpha;
      }
    }
    __syncthreads();

    const int row_base = acc_row_base(lane);
    const float alpha_lo = sm.alpha[row_base];
    const float alpha_hi = sm.alpha[row_base + ACC_ROW_STRIDE];
#pragma unroll
    for (int j = 0; j < PV_FRAGS; ++j) {
#pragma unroll
      for (int i = 0; i < oacc[j].num_elements; ++i) {
        oacc[j].x[i] *= ((i >> 1) & 1) ? alpha_hi : alpha_lo;
      }
    }
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
    wmma::load_matrix_sync(pa, sm.p, PRE_P_LD);
#pragma unroll
    for (int j = 0; j < PV_FRAGS; ++j) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
      wmma::load_matrix_sync(vb, sm.u.t.kv + warp * PV_DIMS + j * 16, PRE_KV_LD);
      wmma::mma_sync(oacc[j], pa, vb, oacc[j]);
    }
  }

  const int r0_ep = sm.r0;
  const bool valid1_ep = sm.valid1 != 0;
  if (lane == 0) {
    sm.l[warp] = l_run;
    if (p.lse_out != nullptr) {
      const int q_sub_w = warp / HALF_GROUP_HEADS;
      const int h_loc_w = warp % HALF_GROUP_HEADS;
      if (q_sub_w == 0 || valid1_ep) {
        const int r_w = q_sub_w == 0 ? r0_ep : (r0_ep + 1);
        reinterpret_cast<float2 *>(p.lse_out)[(size_t)r_w * p.heads + g * HALF_GROUP_HEADS + h_loc_w] =
            make_float2(m_run, l_run);
      }
    }
  }
  __syncthreads();
  float *stage = sm.u.stage + warp * PV_FRAGS * FRAG_ELEMS;
#pragma unroll
  for (int j = 0; j < PV_FRAGS; ++j) {
    wmma::store_matrix_sync(stage + j * FRAG_ELEMS, oacc[j], 16, wmma::mem_row_major);
  }
  __syncwarp();
  const int qh = lane / PV_FRAGS;
  const int j = lane % PV_FRAGS;
  const int q_sub = qh / HALF_GROUP_HEADS;
  const int h_local = qh % HALF_GROUP_HEADS;
  if (q_sub == 0 || valid1_ep) {
    const int r_out = q_sub == 0 ? r0_ep : (r0_ep + 1);
    const float inv = sm.l[qh] > 0.0f ? (1.0f / sm.l[qh]) : 0.0f;
    const float *src = stage + j * FRAG_ELEMS + qh * 16;
    uint32_t words[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      words[i] = pack_half2(src[2 * i] * inv, src[2 * i + 1] * inv);
    }
    uint4 *dst = reinterpret_cast<uint4 *>(
        p.out + ((size_t)r_out * p.heads + g * HALF_GROUP_HEADS + h_local) * KV_DIM + warp * PV_DIMS + j * 16);
    dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
    dst[1] = make_uint4(words[4], words[5], words[6], words[7]);
  }
}

constexpr int PRE4_BQ = 4;
constexpr int PRE4_Q_ROWS = PRE4_BQ * HALF_GROUP_HEADS;
constexpr int PRE4_TILE = 32;
constexpr int PRE4_KV_VECS = KV_DIM / VEC_HALVES;
constexpr int PRE4_P_VECS = 5;
constexpr int PRE4_S_LD = 34;
constexpr int PRE4_LOADS = PRE4_TILE / ATT_ROWS_PER_PASS;
constexpr int PRE4_Q_LOADS = PRE4_Q_ROWS * PRE4_KV_VECS / ATT_THREADS;
constexpr int PRE4_MAX_UNION = PRE4_BQ * TOPK_POOLS;
constexpr int PRE4_MAX_TAIL = 8;
static_assert(PRE4_Q_ROWS == 32 && PRE4_TILE == WARP && PRE4_LOADS * ATT_ROWS_PER_PASS == PRE4_TILE &&
                  PRE4_Q_LOADS == 4,
              "prefill4 attention block shape");

// Bit-reversed 3-bit XOR using bit 3 keeps QK LDS.128 and PV LDS.64 (with odd-row uint2 swap) conflict-free.
__device__ __forceinline__ int pre4_kv_swiz(int r, int c) {
  const int sw = ((r & 2) << 1) | (((r >> 3) & 1) << 1) | (r & 1);
  return c ^ sw;
}

__device__ __forceinline__ int pre4_q_swiz(int r, int c) { return c ^ (r & 7); }

__device__ __forceinline__ float pre4_fast_exp2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

struct Prefill4AttnSmem {
  union {
    struct {
      alignas(32) uint4 q[PRE4_Q_ROWS * PRE4_KV_VECS];
      union {
        alignas(32) uint4 kv[PRE4_TILE * PRE4_KV_VECS];
        struct {
          int sel[PRE4_BQ][TOPK_POOLS];
          int m01_pool[2 * TOPK_POOLS];
          int m23_pool[2 * TOPK_POOLS];
          int c_pool[2 * TOPK_POOLS];
          unsigned char m01_mask[2 * TOPK_POOLS];
          unsigned char m23_mask[2 * TOPK_POOLS];
          unsigned char c_mask[2 * TOPK_POOLS];
          uint32_t warp_scan[ATT_WARPS];
          int extra;
        } init;
      } k;
    } t;
    alignas(32) __half out_h[PRE4_Q_ROWS * KV_DIM];
  } u;
  alignas(32) float s[4][PRE4_Q_ROWS][PRE4_S_LD];
  alignas(32) uint4 p[PRE4_Q_ROWS * PRE4_P_VECS];
  float alpha[PRE4_Q_ROWS];
  float l[PRE4_Q_ROWS];
  int union_pool[PRE4_MAX_UNION];
  unsigned char union_mask[PRE4_MAX_UNION];
  unsigned char live[PRE4_TILE];
  int tail_tok[PRE4_MAX_TAIL];
  unsigned char tail_mask[PRE4_MAX_TAIL];
  int u_pools;
  int pool_entries;
  int n_tail;
  int total_entries;
  int n_tiles;
  int r0;
  int n_valid;
  int bi;
  int h_base;
};
constexpr size_t PREFILL4_ATT_SMEM_BYTES = sizeof(Prefill4AttnSmem);
static_assert(PREFILL4_ATT_SMEM_BYTES <= 96 * 1024, "prefill4 attention exceeds Volta 96 KB smem ceiling");

__device__ __forceinline__ int merge_pair_512(const int *a, int len_a, unsigned char mask_a, const int *b, int len_b,
                                              unsigned char mask_b, int *c_pool, uint32_t *warp_scan, int *extra_slot,
                                              int *out_p, unsigned char *out_m, int tid, int warp, int lane) {
  const int bval = tid < len_b ? b[tid] : -1;
  const int ja = tid < len_b ? lower_bound_int(a, len_a, bval) : 0;
  const bool keep = tid < len_b && (ja >= len_a || a[ja] != bval);
  const uint32_t inc = warp_inclusive_scan(keep ? 1u : 0u, lane);
  if (lane == WARP - 1) {
    warp_scan[warp] = inc;
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t mine = lane < ATT_WARPS ? warp_scan[lane] : 0u;
    const uint32_t tot = warp_inclusive_scan(mine, lane);
    if (lane < ATT_WARPS) {
      warp_scan[lane] = tot - mine;
    }
    if (lane == WARP - 1) {
      *extra_slot = static_cast<int>(tot);
    }
  }
  __syncthreads();
  const int extra = *extra_slot;
  if (keep) {
    c_pool[warp_scan[warp] + inc - 1u] = bval;
  }
  __syncthreads();
  if (tid < len_a) {
    const int aval = a[tid];
    const int jb = lower_bound_int(b, len_b, aval);
    const bool in_b = jb < len_b && b[jb] == aval;
    const int rc = lower_bound_int(c_pool, extra, aval);
    out_p[tid + rc] = aval;
    out_m[tid + rc] = in_b ? static_cast<unsigned char>(mask_a | mask_b) : mask_a;
  }
  if (tid < extra) {
    const int cval = c_pool[tid];
    const int ra = lower_bound_int(a, len_a, cval);
    out_p[tid + ra] = cval;
    out_m[tid + ra] = mask_b;
  }
  __syncthreads();
  return len_a + extra;
}

__device__ __forceinline__ int merge_pair_1024(const int *a, const unsigned char *ma, int len_a, const int *b,
                                               const unsigned char *mb, int len_b, int *c_pool, unsigned char *c_mask,
                                               uint32_t *warp_scan, int *extra_slot, int *out_p, unsigned char *out_m,
                                               int tid, int warp, int lane) {
  // Contiguous pair per thread keeps compacted c_pool strictly sorted in thread order.
  const int j0 = 2 * tid;
  const int j1 = j0 + 1;
  int b0 = -1;
  int b1 = -1;
  bool k0 = false;
  bool k1 = false;
  if (j0 < len_b) {
    b0 = b[j0];
    const int ja = lower_bound_int(a, len_a, b0);
    k0 = ja >= len_a || a[ja] != b0;
  }
  if (j1 < len_b) {
    b1 = b[j1];
    const int ja = lower_bound_int(a, len_a, b1);
    k1 = ja >= len_a || a[ja] != b1;
  }
  const uint32_t cnt = (k0 ? 1u : 0u) + (k1 ? 1u : 0u);
  const uint32_t inc = warp_inclusive_scan(cnt, lane);
  if (lane == WARP - 1) {
    warp_scan[warp] = inc;
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t mine = lane < ATT_WARPS ? warp_scan[lane] : 0u;
    const uint32_t tot = warp_inclusive_scan(mine, lane);
    if (lane < ATT_WARPS) {
      warp_scan[lane] = tot - mine;
    }
    if (lane == WARP - 1) {
      *extra_slot = static_cast<int>(tot);
    }
  }
  __syncthreads();
  const int extra = *extra_slot;
  uint32_t wpos = warp_scan[warp] + inc - cnt;
  if (k0) {
    c_pool[wpos] = b0;
    c_mask[wpos] = mb[j0];
    ++wpos;
  }
  if (k1) {
    c_pool[wpos] = b1;
    c_mask[wpos] = mb[j1];
  }
  __syncthreads();
  for (int i = tid; i < len_a; i += ATT_THREADS) {
    const int aval = a[i];
    const int jb = lower_bound_int(b, len_b, aval);
    const unsigned char m = ma[i] | ((jb < len_b && b[jb] == aval) ? mb[jb] : static_cast<unsigned char>(0));
    const int rc = lower_bound_int(c_pool, extra, aval);
    out_p[i + rc] = aval;
    out_m[i + rc] = m;
  }
  for (int k = tid; k < extra; k += ATT_THREADS) {
    const int cval = c_pool[k];
    const int ra = lower_bound_int(a, len_a, cval);
    out_p[k + ra] = cval;
    out_m[k + ra] = c_mask[k];
  }
  __syncthreads();
  return len_a + extra;
}

template <typename Tile, int GROUP_H = HALF_GROUP_HEADS>
__global__ void __launch_bounds__(ATT_THREADS, 1) prefill4_attn_kernel(const AttnParams p) {
  static_assert(GROUP_H == HALF_GROUP_HEADS || GROUP_H == GROUP_HEADS, "prefill4 group heads");
  constexpr int BQ = PRE4_Q_ROWS / GROUP_H;
  constexpr int WARPS_PER_Q = GROUP_H / 2;
  extern __shared__ __align__(32) unsigned char smem_raw[];
  Prefill4AttnSmem &sm = *reinterpret_cast<Prefill4AttnSmem *>(smem_raw);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h_slices = p.heads / GROUP_H;
  const int h_slice = static_cast<int>(blockIdx.x) % h_slices;
  const int h_base = h_slice * GROUP_H;
  const int qg_idx = static_cast<int>(blockIdx.x) / h_slices;
  const int groups_per_seq = (p.s + BQ - 1) / BQ;
  const int bi = qg_idx / groups_per_seq;
  const int q0 = (qg_idx % groups_per_seq) * BQ;
  const int n_valid = min(BQ, p.s - q0);
  const int r0 = bi * p.s + q0;
  const int pos0 = p.s_prev + q0;

#pragma unroll
  for (int i = 0; i < PRE4_Q_LOADS; ++i) {
    const int idx = tid + i * ATT_THREADS;
    const int qh = idx / PRE4_KV_VECS;
    const int v = idx % PRE4_KV_VECS;
    const int q_sub = qh / GROUP_H;
    const int h_local = qh % GROUP_H;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (q_sub < n_valid) {
      const __half *q_row = p.q + ((size_t)(r0 + q_sub) * p.heads + h_base + h_local) * KV_DIM;
      qv = __ldg(reinterpret_cast<const uint4 *>(q_row) + v);
    }
    sm.u.t.q[qh * PRE4_KV_VECS + pre4_q_swiz(qh, v)] = qv;
  }

  if (p.sel != nullptr) {
    auto &in = sm.u.t.k.init;
    int len[BQ];
#pragma unroll
    for (int qi = 0; qi < BQ; ++qi) {
      const int v = qi < n_valid ? __ldg(p.sel + (size_t)(r0 + qi) * TOPK_POOLS + tid) : -1;
      in.sel[qi][tid] = v;
      len[qi] = __syncthreads_count(v >= 0);
    }
    int u_pools = 0;
    if constexpr (BQ == 2) {
      u_pools = merge_pair_512(in.sel[0], len[0], 1, in.sel[1], len[1], 2, in.c_pool, in.warp_scan, &in.extra,
                               sm.union_pool, sm.union_mask, tid, warp, lane);
    } else {
      const int len01 = merge_pair_512(in.sel[0], len[0], 1, in.sel[1], len[1], 2, in.c_pool, in.warp_scan, &in.extra,
                                       in.m01_pool, in.m01_mask, tid, warp, lane);
      const int len23 = merge_pair_512(in.sel[2], len[2], 4, in.sel[3], len[3], 8, in.c_pool, in.warp_scan, &in.extra,
                                       in.m23_pool, in.m23_mask, tid, warp, lane);
      u_pools =
          merge_pair_1024(in.m01_pool, in.m01_mask, len01, in.m23_pool, in.m23_mask, len23, in.c_pool, in.c_mask,
                          in.warp_scan, &in.extra, sm.union_pool, sm.union_mask, tid, warp, lane);
    }
    if (tid == 0) {
      sm.u_pools = u_pools;
    }
  } else {
    int hp[BQ];
#pragma unroll
    for (int qi = 0; qi < BQ; ++qi) {
      hp[qi] = qi < n_valid ? min((pos0 + qi + 1) / KPOOL, TOPK_POOLS) : 0;
    }
    const int u = hp[n_valid - 1];
    for (int i = tid; i < u; i += ATT_THREADS) {
      unsigned char m = 0;
#pragma unroll
      for (int qi = 0; qi < BQ; ++qi) {
        if (i < hp[qi]) {
          m |= static_cast<unsigned char>(1u << qi);
        }
      }
      sm.union_pool[i] = i;
      sm.union_mask[i] = m;
    }
    if (tid == 0) {
      sm.u_pools = u;
    }
    __syncthreads();
  }

  if (tid == 0) {
    int n_tail = 0;
    for (int qi = 0; qi < n_valid; ++qi) {
      const int pos_i = pos0 + qi;
      const int ts = ((pos_i + 1) / KPOOL) * KPOOL;
      const unsigned char bit = static_cast<unsigned char>(1u << qi);
      for (int tok = ts; tok <= pos_i; ++tok) {
        int found = -1;
        for (int j = 0; j < n_tail; ++j) {
          if (sm.tail_tok[j] == tok) {
            found = j;
            break;
          }
        }
        if (found >= 0) {
          sm.tail_mask[found] |= bit;
        } else {
          sm.tail_tok[n_tail] = tok;
          sm.tail_mask[n_tail] = bit;
          ++n_tail;
        }
      }
    }
    const int pe = sm.u_pools * KPOOL;
    const int tot = pe + n_tail;
    sm.pool_entries = pe;
    sm.n_tail = n_tail;
    sm.total_entries = tot;
    sm.n_tiles = (tot + PRE4_TILE - 1) / PRE4_TILE;
    sm.r0 = r0;
    sm.n_valid = n_valid;
    sm.bi = bi;
    sm.h_base = h_base;
  }
  __syncthreads();
  const int n_tiles = sm.n_tiles;
  const int pool_entries = sm.pool_entries;
  const int total_entries = sm.total_entries;
  const int cur_bi = sm.bi;

  static_assert(PRE4_KV_VECS == 2 * WARP, "prefill4 warp-uniform token row");
  const int vec = tid % PRE4_KV_VECS;
  const int e0 = tid / PRE4_KV_VECS;
  typename Tile::CacheCtx tile_ctx = Tile::bind(p, cur_bi);

  typename Tile::Raw regs[PRE4_LOADS];
  unsigned char mask_regs[PRE4_LOADS];
  auto load_tile = [&](int t) {
#pragma unroll
    for (int i = 0; i < PRE4_LOADS; ++i) {
      const int e = t * PRE4_TILE + e0 + i * ATT_ROWS_PER_PASS;
      int tok = -1;
      unsigned char m = 0;
      if (e < pool_entries) {
        const int u = e >> 2;
        tok = (sm.union_pool[u] << 2) + (e & 3);
        m = sm.union_mask[u];
      } else if (e < total_entries) {
        const int ti = e - pool_entries;
        tok = sm.tail_tok[ti];
        m = sm.tail_mask[ti];
      }
      if (p.dcp_size > 1) {
        tok = dcp_map_tok(tok, p.dcp_size, p.dcp_rank);
        if (tok < 0) {
          m = 0;
        }
      }
      mask_regs[i] = m;
      regs[i] = m != 0 ? Tile::load_warp(tile_ctx, tok, vec, lane) : Tile::zero();
    }
  };
  if (n_tiles > 0) {
    load_tile(0);
  }

  const int a_row = v100_sm70::mma884_a_row(lane);
  const int b_col = v100_sm70::mma884_b_col(lane);
  const int c_r0 = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int c_col_base = ((lane >> 2) & 3) * 8 + (((lane >> 1) & 1) << 1);
  const int b_odd = b_col & 1;
  const int qk_m_half = warp >> 3;
  const int qk_ks = warp & 7;
  const int qk_k0 = qk_ks * 8;
  const int pv_v_u4_base = warp * 4;
  const int pv_quad = (lane >> 2) & 3;
  const int pv_vk = lane & 3;
  const int pv_hi = (lane >> 4) & 1;

  float m_run[2] = {NEG_INF, NEG_INF};
  float l_run[2] = {0.0f, 0.0f};
  float oacc[4][8];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      oacc[m][i] = 0.0f;
    }
  }
  const unsigned char q_bit = static_cast<unsigned char>(1u << (warp / WARPS_PER_Q));

  for (int t = 0; t < n_tiles; ++t) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < PRE4_LOADS; ++i) {
      const int e = e0 + i * ATT_ROWS_PER_PASS;
      uint4 hv = Tile::halves(regs[i]);
      if (e & 1) {
        hv = make_uint4(hv.z, hv.w, hv.x, hv.y);
      }
      sm.u.t.k.kv[e * PRE4_KV_VECS + pre4_kv_swiz(e, vec)] = hv;
      if (vec == 0) {
        sm.live[e] = mask_regs[i];
      }
    }
    if (t + 1 < n_tiles) {
      load_tile(t + 1);
    }
    __syncthreads();

    {
      float sacc[2][8];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sacc[m][i] = 0.0f;
        }
      }
      const int qr0 = qk_m_half * 16 + a_row;
      const int qr1 = qr0 + 8;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int kv_c = qk_k0 + k;
        const uint4 qa0 = sm.u.t.q[qr0 * PRE4_KV_VECS + pre4_q_swiz(qr0, kv_c)];
        const uint4 qa1 = sm.u.t.q[qr1 * PRE4_KV_VECS + pre4_q_swiz(qr1, kv_c)];
        uint4 kb = sm.u.t.k.kv[b_col * PRE4_KV_VECS + pre4_kv_swiz(b_col, kv_c)];
        if (b_odd) {
          kb = make_uint4(kb.z, kb.w, kb.x, kb.y);
        }
        v100_sm70::mma_m8n8k4_rc(sacc[0], qa0.x, qa0.y, kb.x, kb.y);
        v100_sm70::mma_m8n8k4_rc(sacc[0], qa0.z, qa0.w, kb.z, kb.w);
        v100_sm70::mma_m8n8k4_rc(sacc[1], qa1.x, qa1.y, kb.x, kb.y);
        v100_sm70::mma_m8n8k4_rc(sacc[1], qa1.z, qa1.w, kb.z, kb.w);
      }
      if (qk_ks >= 4) {
        const int slot = qk_ks - 4;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          const int r_a = qk_m_half * 16 + m * 8 + c_r0;
          const int r_b = r_a + 2;
          *reinterpret_cast<float2 *>(&sm.s[slot][r_a][c_col_base]) = make_float2(sacc[m][0], sacc[m][1]);
          *reinterpret_cast<float2 *>(&sm.s[slot][r_b][c_col_base]) = make_float2(sacc[m][2], sacc[m][3]);
          *reinterpret_cast<float2 *>(&sm.s[slot][r_a][c_col_base + 4]) = make_float2(sacc[m][4], sacc[m][5]);
          *reinterpret_cast<float2 *>(&sm.s[slot][r_b][c_col_base + 4]) = make_float2(sacc[m][6], sacc[m][7]);
        }
      }
      __syncthreads();
      if (qk_ks < 4) {
        const int slot = qk_ks;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          const int r_a = qk_m_half * 16 + m * 8 + c_r0;
          const int r_b = r_a + 2;
          float2 *pa0 = reinterpret_cast<float2 *>(&sm.s[slot][r_a][c_col_base]);
          float2 *pb0 = reinterpret_cast<float2 *>(&sm.s[slot][r_b][c_col_base]);
          float2 *pa4 = reinterpret_cast<float2 *>(&sm.s[slot][r_a][c_col_base + 4]);
          float2 *pb4 = reinterpret_cast<float2 *>(&sm.s[slot][r_b][c_col_base + 4]);
          float2 v = *pa0;
          *pa0 = make_float2(v.x + sacc[m][0], v.y + sacc[m][1]);
          v = *pb0;
          *pb0 = make_float2(v.x + sacc[m][2], v.y + sacc[m][3]);
          v = *pa4;
          *pa4 = make_float2(v.x + sacc[m][4], v.y + sacc[m][5]);
          v = *pb4;
          *pb4 = make_float2(v.x + sacc[m][6], v.y + sacc[m][7]);
        }
      }
    }
    __syncthreads();

    {
      const bool entry_live = (sm.live[lane] & q_bit) != 0;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int qh = warp * 2 + k;
        const float sc =
            (sm.s[0][qh][lane] + sm.s[1][qh][lane]) + (sm.s[2][qh][lane] + sm.s[3][qh][lane]);
        const float s_val = entry_live ? sc * p.score_scale_log2 : NEG_INF;
        const float mt = warp_max(s_val);
        const float m_new = fmaxf(m_run[k], mt);
        float alpha = 1.0f;
        float pv = 0.0f;
        if (m_new != NEG_INF) {
          alpha = pre4_fast_exp2f(m_run[k] - m_new);
          if (entry_live) {
            pv = pre4_fast_exp2f(s_val - m_new);
          }
        }
        l_run[k] = fmaf(l_run[k], alpha, warp_sum(pv));
        m_run[k] = m_new;
        const float pv_nb = __shfl_xor_sync(FULL_MASK, pv, 1);
        if ((lane & 1) == 0) {
          reinterpret_cast<__half2 *>(sm.p + qh * PRE4_P_VECS)[lane >> 1] = __floats2half2_rn(pv, pv_nb);
        }
        if (lane == 0) {
          sm.alpha[qh] = alpha;
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const float a_lo = sm.alpha[m * 8 + c_r0];
      const float a_hi = sm.alpha[m * 8 + c_r0 + 2];
      oacc[m][0] *= a_lo;
      oacc[m][1] *= a_lo;
      oacc[m][2] *= a_hi;
      oacc[m][3] *= a_hi;
      oacc[m][4] *= a_lo;
      oacc[m][5] *= a_lo;
      oacc[m][6] *= a_hi;
      oacc[m][7] *= a_hi;
    }

#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint4 p0 = sm.p[(0 * 8 + a_row) * PRE4_P_VECS + kk];
      const uint4 p1 = sm.p[(1 * 8 + a_row) * PRE4_P_VECS + kk];
      const uint4 p2 = sm.p[(2 * 8 + a_row) * PRE4_P_VECS + kk];
      const uint4 p3 = sm.p[(3 * 8 + a_row) * PRE4_P_VECS + kk];
      const int vr0 = kk * 8 + pv_vk;
      const int vr1 = vr0 + 4;
      const uint2 vb0 = reinterpret_cast<const uint2 *>(
          &sm.u.t.k.kv[vr0 * PRE4_KV_VECS + pre4_kv_swiz(vr0, pv_v_u4_base + pv_quad)])[pv_hi ^ (vr0 & 1)];
      const uint2 vb1 = reinterpret_cast<const uint2 *>(
          &sm.u.t.k.kv[vr1 * PRE4_KV_VECS + pre4_kv_swiz(vr1, pv_v_u4_base + pv_quad)])[pv_hi ^ (vr1 & 1)];
      v100_sm70::mma_m8n8k4_rr(oacc[0], p0.x, p0.y, vb0.x, vb0.y);
      v100_sm70::mma_m8n8k4_rr(oacc[0], p0.z, p0.w, vb1.x, vb1.y);
      v100_sm70::mma_m8n8k4_rr(oacc[1], p1.x, p1.y, vb0.x, vb0.y);
      v100_sm70::mma_m8n8k4_rr(oacc[1], p1.z, p1.w, vb1.x, vb1.y);
      v100_sm70::mma_m8n8k4_rr(oacc[2], p2.x, p2.y, vb0.x, vb0.y);
      v100_sm70::mma_m8n8k4_rr(oacc[2], p2.z, p2.w, vb1.x, vb1.y);
      v100_sm70::mma_m8n8k4_rr(oacc[3], p3.x, p3.y, vb0.x, vb0.y);
      v100_sm70::mma_m8n8k4_rr(oacc[3], p3.z, p3.w, vb1.x, vb1.y);
    }
  }

  const int r0_ep = sm.r0;
  const int n_valid_ep = sm.n_valid;
  const int h_base_ep = sm.h_base;
  if (lane == 0) {
    sm.l[warp * 2] = l_run[0];
    sm.l[warp * 2 + 1] = l_run[1];
    if (p.lse_out != nullptr) {
      const int q_sub_w = warp / WARPS_PER_Q;
      if (q_sub_w < n_valid_ep) {
        const int r_w = r0_ep + q_sub_w;
        const int h0 = (warp * 2) % GROUP_H;
        reinterpret_cast<float2 *>(p.lse_out)[(size_t)r_w * p.heads + h_base_ep + h0] = make_float2(m_run[0], l_run[0]);
        reinterpret_cast<float2 *>(p.lse_out)[(size_t)r_w * p.heads + h_base_ep + h0 + 1] =
            make_float2(m_run[1], l_run[1]);
      }
    }
  }
  __syncthreads();
  const int col_w = warp * 32 + c_col_base;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int r_a = m * 8 + c_r0;
    const int r_b = r_a + 2;
    const float inv_a = sm.l[r_a] > 0.0f ? (1.0f / sm.l[r_a]) : 0.0f;
    const float inv_b = sm.l[r_b] > 0.0f ? (1.0f / sm.l[r_b]) : 0.0f;
    *reinterpret_cast<__half2 *>(&sm.u.out_h[r_a * KV_DIM + col_w]) =
        __floats2half2_rn(oacc[m][0] * inv_a, oacc[m][1] * inv_a);
    *reinterpret_cast<__half2 *>(&sm.u.out_h[r_b * KV_DIM + col_w]) =
        __floats2half2_rn(oacc[m][2] * inv_b, oacc[m][3] * inv_b);
    *reinterpret_cast<__half2 *>(&sm.u.out_h[r_a * KV_DIM + col_w + 4]) =
        __floats2half2_rn(oacc[m][4] * inv_a, oacc[m][5] * inv_a);
    *reinterpret_cast<__half2 *>(&sm.u.out_h[r_b * KV_DIM + col_w + 4]) =
        __floats2half2_rn(oacc[m][6] * inv_b, oacc[m][7] * inv_b);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < PRE4_Q_LOADS; ++i) {
    const int idx = tid + i * ATT_THREADS;
    const int qh = idx / PRE4_KV_VECS;
    const int v = idx % PRE4_KV_VECS;
    const int q_sub = qh / GROUP_H;
    const int h_local = qh % GROUP_H;
    if (q_sub < n_valid_ep) {
      const int r_out = r0_ep + q_sub;
      __half *dst = p.out + ((size_t)r_out * p.heads + h_base_ep + h_local) * KV_DIM;
      reinterpret_cast<uint4 *>(dst)[v] = reinterpret_cast<const uint4 *>(sm.u.out_h + qh * KV_DIM)[v];
    }
  }
}

// Merged and normalized dims (dim, dim + 1) of head h of the row whose chunk states start at part `base`.
template <int GH>
__device__ __forceinline__ float2 merge_dims(const AttnParams &p, const float2 *ml_s, int active_chunks, size_t base,
                                             int h, int dim, float *top_out, float *den_out) {
  float top = NEG_INF;
  for (int c = 0; c < active_chunks; ++c) {
    top = fmaxf(top, ml_s[c].x);
  }
  float den = 0.0f;
  float2 acc = make_float2(0.0f, 0.0f);
  // Batches of loads in flight: the chunks are independent, the loop latency is the cost.
  for (int c0 = 0; c0 < active_chunks; c0 += MERGE_BATCH) {
    float2 a[MERGE_BATCH];
#pragma unroll
    for (int j = 0; j < MERGE_BATCH; ++j) {
      const int c = c0 + j;
      a[j] = make_float2(0.0f, 0.0f);
      if (c < active_chunks && ml_s[c].x != NEG_INF) {
        a[j] = __ldg(reinterpret_cast<const float2 *>(p.part_acc + ((base + c) * GH + h) * KV_DIM + dim));
      }
    }
#pragma unroll
    for (int j = 0; j < MERGE_BATCH; ++j) {
      const int c = c0 + j;
      if (c < active_chunks && ml_s[c].x != NEG_INF) {
        const float w = exp2f(ml_s[c].x - top);
        den = fmaf(w, ml_s[c].y, den);
        acc.x = fmaf(w, a[j].x, acc.x);
        acc.y = fmaf(w, a[j].y, acc.y);
      }
    }
  }
  *top_out = top;
  *den_out = den;
  const float inv = den > 0.0f ? (1.0f / den) : 0.0f;
  return make_float2(acc.x * inv, acc.y * inv);
}

// One CTA = 256 dims of one head of one row: the row's active chunks merge in index order.
template <int GH> __global__ void __launch_bounds__(MERGE_THREADS) merge_kernel(const AttnParams p) {
  const int h = blockIdx.x / MERGE_SPLIT;
  const int part = blockIdx.x % MERGE_SPLIT;
  const int r = blockIdx.y;
  const int g = blockIdx.z;
  const int dim = (part * MERGE_THREADS + threadIdx.x) * 2;
  const RowInfo row = row_info(p, r);
  const int n_tiles = (row.entries + TILE - 1) / TILE;
  const int active_chunks = min(p.chunks, max(1, (n_tiles + p.tiles_per_cta - 1) / p.tiles_per_cta));
  __shared__ float2 ml_s[MAX_MERGE_CHUNKS];
  const size_t base = ((size_t)r * gridDim.z + g) * p.chunks;
  const float2 *ml = reinterpret_cast<const float2 *>(p.part_ml);
  for (int c = threadIdx.x; c < active_chunks; c += MERGE_THREADS) {
    ml_s[c] = __ldg(ml + (base + c) * GH + h);
  }
  __syncthreads();
  float top = NEG_INF;
  float den = 0.0f;
  const float2 v = merge_dims<GH>(p, ml_s, active_chunks, base, h, dim, &top, &den);
  if (p.lse_out != nullptr && part == 0 && threadIdx.x == 0) {
    reinterpret_cast<float2 *>(p.lse_out)[(size_t)r * p.heads + g * GH + h] = make_float2(top, den);
  }
  *reinterpret_cast<__half2 *>(p.out + ((size_t)r * p.heads + g * GH + h) * KV_DIM + dim) = __floats2half2_rn(v.x, v.y);
}

// head GEMV: y[t][h * n + j] = w[h][j] . x[t][h] for up to 8 tokens, LANES lanes per output row with 16-byte loads.

constexpr int GEMV_THREADS = 128;
constexpr int GEMV_VECS_IN_FLIGHT = 4;
constexpr int GEMV_MAX_TOKENS = 8;

struct HeadGemvParams {
  const __half *x;
  const __half *w;
  __half *y;
  int x_ld;
  int x_hs;
  int y_ld;
  int heads;
  int n;
  int k;
  int tokens;
};

__device__ __forceinline__ float dot8(const uint4 &a, const uint4 &b) {
  const __half2 *ha = reinterpret_cast<const __half2 *>(&a);
  const __half2 *hb = reinterpret_cast<const __half2 *>(&b);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < VEC_HALVES / 2; ++i) {
    const float2 fa = __half22float2(ha[i]);
    const float2 fb = __half22float2(hb[i]);
    acc = fmaf(fa.x, fb.x, acc);
    acc = fmaf(fa.y, fb.y, acc);
  }
  return acc;
}

template <int LANES, int TOKENS> __global__ void __launch_bounds__(GEMV_THREADS) head_gemv_kernel(const HeadGemvParams p) {
  constexpr int ROWS_PER_BLOCK = GEMV_THREADS / LANES;
  const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / LANES;
  const int lane = threadIdx.x % LANES;
  const bool valid = row < p.heads * p.n;
  const int h = valid ? row / p.n : 0;
  const int k_vecs = p.k / VEC_HALVES;
  const uint4 *wr = reinterpret_cast<const uint4 *>(p.w + (size_t)(valid ? row : 0) * p.k);
  const __half *xh = p.x + (size_t)h * p.x_hs;
  float acc[TOKENS] = {};
  for (int base = 0; base < k_vecs; base += LANES * GEMV_VECS_IN_FLIGHT) {
    uint4 wv[GEMV_VECS_IN_FLIGHT];
#pragma unroll
    for (int v = 0; v < GEMV_VECS_IN_FLIGHT; ++v) {
      const int c = base + lane + v * LANES;
      if (valid && c < k_vecs) {
        wv[v] = __ldg(wr + c);
      }
    }
#pragma unroll
    for (int v = 0; v < GEMV_VECS_IN_FLIGHT; ++v) {
      const int c = base + lane + v * LANES;
      if (valid && c < k_vecs) {
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
          acc[t] += dot8(wv[v], __ldg(reinterpret_cast<const uint4 *>(xh + (size_t)t * p.x_ld) + c));
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < TOKENS; ++t) {
#pragma unroll
    for (int offset = LANES / 2; offset > 0; offset /= 2) {
      acc[t] += __shfl_xor_sync(FULL_MASK, acc[t], offset);
    }
  }
  if (!valid || lane != 0) {
    return;
  }
#pragma unroll
  for (int t = 0; t < TOKENS; ++t) {
    p.y[(size_t)t * p.y_ld + row] = __float2half_rn(acc[t]);
  }
}

template <int LANES> int launch_head_gemv(const HeadGemvParams &p, cudaStream_t s) {
  constexpr int ROWS_PER_BLOCK = GEMV_THREADS / LANES;
  const int blocks = (p.heads * p.n + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
  switch (p.tokens) {
  case 1: head_gemv_kernel<LANES, 1><<<blocks, GEMV_THREADS, 0, s>>>(p); break;
  case 2: head_gemv_kernel<LANES, 2><<<blocks, GEMV_THREADS, 0, s>>>(p); break;
  case 3: head_gemv_kernel<LANES, 3><<<blocks, GEMV_THREADS, 0, s>>>(p); break;
  case 4: head_gemv_kernel<LANES, 4><<<blocks, GEMV_THREADS, 0, s>>>(p); break;
  case 5: head_gemv_kernel<LANES, 5><<<blocks, GEMV_THREADS, 0, s>>>(p); break;
  case 6: head_gemv_kernel<LANES, 6><<<blocks, GEMV_THREADS, 0, s>>>(p); break;
  case 7: head_gemv_kernel<LANES, 7><<<blocks, GEMV_THREADS, 0, s>>>(p); break;
  case 8: head_gemv_kernel<LANES, 8><<<blocks, GEMV_THREADS, 0, s>>>(p); break;
  default: return static_cast<int>(cudaErrorInvalidValue);
  }
  return launch_status();
}

// q side of a decode step: one launch both absorbs q_nope into the latent (per-head GEMV, 64 rows a block with every weight
// load in flight) and scores the indexer pools; the two read the same q projection and nothing of each other.

constexpr int QA_ROWS = 64;
constexpr int QA_LANES = 16;
constexpr int QA_ROWS_PER_PASS = SCORE_THREADS / QA_LANES;
constexpr int QA_PASSES = QA_ROWS / QA_ROWS_PER_PASS;
constexpr int QA_K = 256;
constexpr int QA_VECS = QA_K / VEC_HALVES / QA_LANES;
// The fused launch pays off only while both grids are small: a single decode row.
constexpr int QSIDE_ROWS = 1;

template <int TOKENS> __device__ __forceinline__ void absorb_block(const HeadGemvParams &g, int block) {
  const int lane = threadIdx.x % QA_LANES;
  const int sub = threadIdx.x / QA_LANES;
  const int total = g.heads * g.n;
  uint4 w[QA_PASSES][QA_VECS];
#pragma unroll
  for (int pass = 0; pass < QA_PASSES; ++pass) {
    const int row = block * QA_ROWS + pass * QA_ROWS_PER_PASS + sub;
    const uint4 *wr = reinterpret_cast<const uint4 *>(g.w + (size_t)min(row, total - 1) * QA_K);
#pragma unroll
    for (int v = 0; v < QA_VECS; ++v) {
      w[pass][v] = __ldg(wr + lane + v * QA_LANES);
    }
  }
#pragma unroll
  for (int pass = 0; pass < QA_PASSES; ++pass) {
    const int row = block * QA_ROWS + pass * QA_ROWS_PER_PASS + sub;
    const __half *xh = g.x + (size_t)(min(row, total - 1) / g.n) * g.x_hs;
    float acc[TOKENS];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      acc[t] = 0.0f;
#pragma unroll
      for (int v = 0; v < QA_VECS; ++v) {
        acc[t] += dot8(w[pass][v], __ldg(reinterpret_cast<const uint4 *>(xh + (size_t)t * g.x_ld) + lane + v * QA_LANES));
      }
#pragma unroll
      for (int offset = QA_LANES / 2; offset > 0; offset /= 2) {
        acc[t] += __shfl_xor_sync(FULL_MASK, acc[t], offset);
      }
    }
    if (lane == 0 && row < total) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        g.y[(size_t)t * g.y_ld + row] = __float2half_rn(acc[t]);
      }
    }
  }
}

// Blocks [0, score_blocks) score (groups = rows, G = 1), the rest absorb.
template <int TOKENS>
__global__ void __launch_bounds__(SCORE_THREADS, SCORE_MIN_BLOCKS) qside_kernel(const ScoreParams a, const HeadGemvParams g,
                                                                                int score_ty) {
  const int score_blocks = a.rows * score_ty;
  if (static_cast<int>(blockIdx.x) < score_blocks) {
    index_score_block<1>(a, blockIdx.x % a.rows, blockIdx.x / a.rows, score_ty);
  } else {
    absorb_block<TOKENS>(g, blockIdx.x - score_blocks);
  }
}

int sm_count() {
  static const int count = [] {
    int device = 0;
    int sms = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    return sms;
  }();
  return count;
}

// Tile columns of a score grid of `groups` token groups: a block loops over tiles, so a wave of resident blocks covers any
// row length.
int score_tile_columns(const ScoreParams &a, int groups) {
  const int wave_blocks = sm_count() * SCORE_MIN_BLOCKS;
  const int tiles = (a.stride + TILE_POSITIONS - 1) / TILE_POSITIONS;
  return max(1, min(tiles, (wave_blocks + groups - 1) / groups));
}

template <int GH, typename Tile> int opt_in_attn_smem() {
  static std::atomic<bool> opted_in[MAX_DEVICES];
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= MAX_DEVICES) {
    return -1;
  }
  if (!opted_in[device].load()) {
    const cudaError_t err = cudaFuncSetAttribute(attn_kernel<GH, Tile>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 static_cast<int>(ATT_SMEM_BYTES));
    if (err != cudaSuccess) {
      return static_cast<int>(err);
    }
    opted_in[device].store(true);
  }
  return 0;
}

template <typename Tile> int opt_in_prefill_attn_smem() {
  static std::atomic<bool> opted_in[MAX_DEVICES];
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= MAX_DEVICES) {
    return -1;
  }
  if (!opted_in[device].load(std::memory_order_acquire)) {
    const cudaError_t err = cudaFuncSetAttribute(
        prefill_attn_kernel<Tile>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) {
      return static_cast<int>(err);
    }
    opted_in[device].store(true, std::memory_order_release);
  }
  return 0;
}

template <typename Tile, int GROUP_H = HALF_GROUP_HEADS> int opt_in_prefill4_attn_smem() {
  static std::atomic<bool> opted_in[MAX_DEVICES];
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= MAX_DEVICES) {
    return -1;
  }
  if (!opted_in[device].load(std::memory_order_acquire)) {
    cudaError_t err = cudaFuncSetAttribute(prefill4_attn_kernel<Tile, GROUP_H>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(PREFILL4_ATT_SMEM_BYTES));
    if (err != cudaSuccess) {
      return static_cast<int>(err);
    }
    err = cudaFuncSetAttribute(prefill4_attn_kernel<Tile, GROUP_H>, cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) {
      return static_cast<int>(err);
    }
    opted_in[device].store(true, std::memory_order_release);
  }
  return 0;
}

template <typename Tile> int launch_prefill_attn(const AttnParams &p, dim3 grid, cudaStream_t s) {
  const int opted = opt_in_prefill_attn_smem<Tile>();
  if (opted != 0) {
    return opted;
  }
  prefill_attn_kernel<Tile><<<grid, ATT_THREADS, PREFILL_ATT_SMEM_BYTES, s>>>(p);
  return 0;
}

template <typename Tile, int GROUP_H = HALF_GROUP_HEADS>
int launch_prefill4_attn(const AttnParams &p, dim3 grid, cudaStream_t s) {
  const int opted = opt_in_prefill4_attn_smem<Tile, GROUP_H>();
  if (opted != 0) {
    return opted;
  }
  prefill4_attn_kernel<Tile, GROUP_H><<<grid, ATT_THREADS, PREFILL4_ATT_SMEM_BYTES, s>>>(p);
  return 0;
}

int default_prefill_bq(bool /*sparse*/) {
  static const int env_bq = [] {
    const char *env = std::getenv("GLM5_MLA_PREFILL_BQ");
    if (env == nullptr || env[0] == '\0') {
      return 0;
    }
    if (env[0] == '1' && env[1] == '\0') {
      return 1;
    }
    if (env[0] == '2' && env[1] == '\0') {
      return PRE_BQ;
    }
    if (env[0] == '4' && env[1] == '\0') {
      return PRE4_BQ;
    }
    return 0;
  }();
  if (env_bq > 0) {
    return env_bq;
  }
  // 4Q union shares I8Tile KV reads across 4 queries on both dense and real sparse overlap.
  return PRE4_BQ;
}

template <int GH, typename Tile> int launch_attn(const AttnParams &p, dim3 grid, cudaStream_t s) {
  const int opted = opt_in_attn_smem<GH, Tile>();
  if (opted != 0) {
    return opted;
  }
  attn_kernel<GH, Tile><<<grid, ATT_THREADS, ATT_SMEM_BYTES, s>>>(p);
  return 0;
}

} // namespace

extern "C" int mistralrs_v100_glm5_mla_finish(const FinishParams *params, int64_t stream) {
  const FinishParams p = *params;
  // The pool and ring kernels of multi-token steps take the past by value only.
  if (p.rows <= 0 || p.s <= 0 || p.rows % p.s != 0 || (p.past != nullptr && p.scratch != nullptr) ||
      (p.ragged != nullptr && (p.s != 1 || p.scratch != nullptr))) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  finish_kernel<<<p.rows, FIN_THREADS, 0, s>>>(p);
  if (p.scratch != nullptr) {
    const int batch = p.rows / p.s;
    const int new_pools = (p.s_prev + p.s) / KPOOL - p.s_prev / KPOOL;
    if (new_pools > 0) {
      pool_kernel<<<dim3(new_pools, batch), IDX_DIM, 0, s>>>(p);
    }
    ring_kernel<<<batch, IDX_DIM, 0, s>>>(p);
  }
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_finish_verify(const FinishParams *params, int64_t stream) {
  const FinishParams p = *params;
  if (p.rows <= 0 || p.rows != p.s || p.scratch == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  finish_kernel<<<p.rows, FIN_THREADS, 0, s>>>(p);
  verify_pool_kernel<<<(p.s + KPOOL - 1) / KPOOL, IDX_DIM, 0, s>>>(p);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_finish_multi_verify(const FinishParams *params, int64_t stream) {
  const FinishParams p = *params;
  if (p.rows <= 0 || p.n_multi_slots < 1 || p.n_multi_slots > MAX_MULTI_VERIFY_SLOTS || p.multi_max_pools <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  finish_kernel<<<p.rows, FIN_THREADS, 0, s>>>(p);
  verify_pool_multi_kernel<<<dim3(p.multi_max_pools, p.n_multi_slots), IDX_DIM, 0, s>>>(p);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_finish_tree(const FinishParams *params, int64_t stream) {
  const FinishParams p = *params;
  if (p.rows <= 0 || p.rows != p.s || p.scratch == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  finish_kernel<<<p.rows, FIN_THREADS, 0, s>>>(p);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_commit(const CommitParams *params, int64_t stream) {
  const CommitParams c = *params;
  if (c.past < 0 || c.accepted <= 0 || c.ring == nullptr || c.scratch == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  commit_kernel<<<1, RING_ROW, 0, reinterpret_cast<cudaStream_t>(stream)>>>(c);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_commit_batch(const CommitBatch *batch, int64_t stream) {
  if (batch->count < 1 || batch->count > MLA_COMMIT_BATCH_MAX) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  commit_batch_kernel<<<batch->count, RING_ROW, 0, reinterpret_cast<cudaStream_t>(stream)>>>(*batch);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_commit_tree(const CommitTreeParams *params, int64_t stream) {
  const CommitTreeParams c = *params;
  if (c.past < 0 || c.accepted <= 0 || c.ring == nullptr || c.scratch == nullptr || c.path == nullptr ||
      c.kpool == nullptr || c.ape == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  compact_tree_kernel<<<1, FIN_THREADS, 0, s>>>(c);
  FinishParams fp{};
  fp.kpool = c.kpool;
  fp.ring = c.ring;
  fp.scratch = c.scratch;
  fp.ape = c.ape;
  fp.rows = c.accepted;
  fp.s = c.accepted;
  fp.s_prev = c.past;
  fp.cap = c.cap;
  fp.kpool_shard_world = c.kpool_shard_world;
  fp.kpool_shard_rank = c.kpool_shard_rank;
  verify_pool_kernel<<<(c.accepted + KPOOL - 1) / KPOOL, IDX_DIM, 0, s>>>(fp);
  CommitParams cp{c.ring, c.scratch, c.past, c.accepted};
  commit_kernel<<<1, RING_ROW, 0, s>>>(cp);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_index_score(const ScoreParams *params, int64_t stream) {
  const ScoreParams a = *params;
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (a.n_multi_slots > 0 && a.group > 1) {
    if (a.rows <= 0 || a.stride <= 0 || a.ragged != nullptr || a.n_multi_slots > MAX_MULTI_VERIFY_SLOTS ||
        a.group > MULTI_VERIFY_MAX_GROUP) {
      return static_cast<int>(cudaErrorInvalidValue);
    }
    int max_slot_rows = 0;
    for (int i = 0; i < a.n_multi_slots; ++i) {
      const int sr = a.multi_slots[i].rows;
      if (sr <= 0 || sr > v100_ks_idx::KS_MAX_SHARD_Q) {
        return static_cast<int>(cudaErrorInvalidValue);
      }
      max_slot_rows = max(max_slot_rows, sr);
    }
    const int k_tiles = max(1, (a.stride + v100_ks_idx::KS_TILE_K - 1) / v100_ks_idx::KS_TILE_K);
    const int denom = k_tiles * a.n_multi_slots;
    const int q_shards = (denom < sm_count() && max_slot_rows >= 2 * v100_ks_idx::KS_MIN_SHARD_Q) ? 2 : 1;
    const dim3 grid(static_cast<unsigned int>(k_tiles), static_cast<unsigned int>(q_shards),
                    static_cast<unsigned int>(a.n_multi_slots));
    v100_ks_idx::ks_configure_smem_carveout(
        v100_ks_idx::key_stationary_score_kernel<MultiVerifyKsAdapter, false>, s);
    v100_ks_idx::key_stationary_score_kernel<MultiVerifyKsAdapter, false>
        <<<grid, v100_ks_idx::KS_THREADS, 0, s>>>(MultiVerifyKsAdapter{a});
    return launch_status();
  }
  if (a.n_multi_slots == 0 && a.ragged == nullptr && a.rows == a.s && a.s >= SINGLE_VERIFY_KS_MIN_TOKENS &&
      a.s <= v100_ks_idx::KS_MAX_SHARD_Q) {
    if (a.rows <= 0 || a.stride <= 0) {
      return static_cast<int>(cudaErrorInvalidValue);
    }
    const int k_tiles = max(1, (a.stride + v100_ks_idx::KS_TILE_K - 1) / v100_ks_idx::KS_TILE_K);
    const int q_shards =
        (k_tiles < SINGLE_VERIFY_KS_QSHARD_WAVES * sm_count() && a.s >= 2 * v100_ks_idx::KS_MIN_SHARD_Q) ? 2 : 1;
    const dim3 grid(static_cast<unsigned int>(k_tiles), static_cast<unsigned int>(q_shards), 1u);
    v100_ks_idx::ks_configure_smem_carveout(
        v100_ks_idx::key_stationary_score_kernel<SingleVerifyKsAdapter, false>, s);
    v100_ks_idx::key_stationary_score_kernel<SingleVerifyKsAdapter, false>
        <<<grid, v100_ks_idx::KS_THREADS, 0, s>>>(SingleVerifyKsAdapter{a});
    return launch_status();
  }
  if (a.rows <= 0 || a.stride <= 0 || (a.group != 1 && a.group != 2) || (a.group == 2 && a.s % 2 != 0) ||
      (a.ragged != nullptr && (a.s != 1 || a.group != 1)) ||
      (a.n_multi_slots > 0 && (a.n_multi_slots > MAX_MULTI_VERIFY_SLOTS || a.group != 1))) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int groups = (a.rows + a.group - 1) / a.group;
  const dim3 grid(groups, score_tile_columns(a, groups));
  if (a.group == 1) {
    index_score_kernel<1><<<grid, SCORE_THREADS, 0, s>>>(a);
  } else {
    index_score_kernel<2><<<grid, SCORE_THREADS, 0, s>>>(a);
  }
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_topk(const TopkParams *params, int64_t stream) {
  const TopkParams a = *params;
  if (a.rows <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (a.splits > 1) {
    if (a.work == nullptr || a.splits > SPLIT_MAX || a.stride > a.splits * SPLIT_CHUNK) {
      return static_cast<int>(cudaErrorInvalidValue);
    }
    topk_chunk_kernel<<<dim3(a.splits, a.rows), TOPK_THREADS, 0, s>>>(a);
    topk_merge_kernel<<<a.rows, TOPK_THREADS, 0, s>>>(a);
    return launch_status();
  }
  topk_kernel<<<a.rows, TOPK_THREADS, 0, s>>>(a);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_pack_sharded_topk(const float *scores, const int32_t *local_sel,
                                                         uint32_t *packed, int32_t rows, int32_t stride,
                                                         int32_t shard_world, int32_t shard_rank, int64_t stream) {
  if (rows <= 0 || stride <= 0 || shard_world <= 1 || shard_world > MAX_KPOOL_SHARD_WORLD || shard_rank < 0 ||
      shard_rank >= shard_world || scores == nullptr || local_sel == nullptr || packed == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  pack_sharded_topk_kernel<<<rows, PACK_SHARD_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      scores, local_sel, packed, rows, stride, shard_world, shard_rank);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_merge_sharded_topk(const uint32_t *gathered, int32_t *out, int32_t rows,
                                                          int32_t shard_world, int64_t stream) {
  if (rows <= 0 || shard_world <= 1 || shard_world > MAX_KPOOL_SHARD_WORLD || gathered == nullptr || out == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  merge_sharded_topk_rows_kernel<<<rows, TOPK_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      gathered, out, rows, shard_world);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_stage_q(const __half *src, __half *dst, int32_t rows, int32_t src_ld,
                                               int32_t dst_rows, int32_t cols, int64_t stream) {
  if (rows < 0 || dst_rows <= 0 || rows > dst_rows || cols <= 0 || cols % VEC_HALVES != 0 || src_ld < cols ||
      src_ld % VEC_HALVES != 0 || (rows > 0 && src == nullptr) || dst == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int total_vecs = dst_rows * (cols / VEC_HALVES);
  const int blocks = min(STAGE_MAX_BLOCKS, (total_vecs + STAGE_THREADS - 1) / STAGE_THREADS);
  stage_2d_f16_kernel<<<blocks, STAGE_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(src, dst, rows, src_ld,
                                                                                            dst_rows, cols);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_slab_reduce(const SlabReduceParams *params, int64_t stream) {
  const SlabReduceParams a = *params;
  if (a.b_q <= 0 || a.p0 < 0 || a.k_len <= 0 || a.k_len > INDEX_K_BLK || a.stride <= 0 || a.cap_pools <= 0 ||
      a.dot_tile == nullptr || a.w == nullptr || a.scores == nullptr || a.lengths == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid((a.k_len + SLAB_POOLS_PER_CTA - 1) / SLAB_POOLS_PER_CTA, a.b_q);
  index_slab_reduce_kernel<<<grid, SLAB_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(a);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_fill_dense_topk(int32_t *selected, int32_t rows, int32_t pos_base,
                                                       int32_t cap_pools, int64_t stream) {
  if (rows <= 0 || cap_pools < 0 || selected == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  index_fill_dense_topk_kernel<<<rows, DENSE_TOPK_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      selected, rows, pos_base, cap_pools);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_unfold_rows(const int32_t *gathered, int32_t *out, int32_t rows, int32_t half,
                                                   int32_t world, int64_t stream) {
  if (rows <= 0 || half <= 0 || world <= 0 || gathered == nullptr || out == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  unfold_row_shares_kernel<<<rows, UNFOLD_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(gathered, out, rows,
                                                                                                half, world);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_pack_rows_u16(const int32_t *src, uint32_t *dst, int32_t rows, int64_t stream) {
  if (rows <= 0 || src == nullptr || dst == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  pack_row_shares_u16_kernel<<<rows, UNFOLD_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(src, dst, rows);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_unfold_rows_u16(const uint32_t *gathered, int32_t *out, int32_t rows,
                                                       int32_t half, int32_t world, int64_t stream) {
  if (rows <= 0 || half <= 0 || world <= 0 || gathered == nullptr || out == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  unfold_row_shares_u16_kernel<<<rows, UNFOLD_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(gathered, out, rows,
                                                                                                    half, world);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_attn_plan(int32_t row_groups, int32_t max_entries, int32_t *tiles_per_cta,
                                                 int32_t *chunks) {
  if (row_groups <= 0 || max_entries <= 0 || tiles_per_cta == nullptr || chunks == nullptr) {
    return -1;
  }
  const int n_tiles = (max_entries + TILE - 1) / TILE;
  const int target = ATT_TARGET_WAVES * sm_count();
  const int want = row_groups >= target ? 1 : min(n_tiles, max(1, target / row_groups));
  const int tpc = (n_tiles + want - 1) / want;
  *tiles_per_cta = tpc;
  *chunks = (n_tiles + tpc - 1) / tpc;
  return 0;
}

extern "C" int mistralrs_v100_glm5_mla_attn(const AttnParams *params, int64_t stream) {
  const AttnParams p = *params;
  const bool tiered_single = p.n_multi_slots == 0 && p.ragged == nullptr && p.multi_pad > 0;
  const bool valid_store =
      p.n_multi_slots > 0
          ? (p.n_multi_slots <= MAX_MULTI_VERIFY_SLOTS)
          : (p.ragged != nullptr ? (p.s == 1)
                                 : (tiered_single ? (p.latent != nullptr && p.latent_i8 != nullptr)
                                                  : ((p.latent == nullptr) != (p.latent_i8 == nullptr))));
  const int gh = p.groups > 0 ? p.heads / p.groups : 0;
  if (p.rows <= 0 || p.s <= 0 || p.chunks <= 0 || p.tiles_per_cta <= 0 || p.groups <= 0 ||
      p.heads != p.groups * gh || (gh != HALF_GROUP_HEADS && gh != GROUP_HEADS) ||
      (p.chunks > 1 && (p.part_acc == nullptr || p.part_ml == nullptr || p.chunks > MAX_MERGE_CHUNKS)) ||
      !valid_store) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool i8 = (p.ragged != nullptr || p.n_multi_slots > 0 || tiered_single) ? (p.i8 != 0) : (p.latent_i8 != nullptr);
  if ((p.heads % HALF_GROUP_HEADS == 0) && p.chunks == 1 && p.s > GEMV_MAX_TOKENS && p.past == nullptr &&
      p.ragged == nullptr && p.n_multi_slots == 0 && p.tree_mask == nullptr && p.rows % p.s == 0) {
    const int bq = p.prefill_bq > 0 ? p.prefill_bq : default_prefill_bq(p.sel != nullptr);
    const int h_slices = p.heads / HALF_GROUP_HEADS;
    if (bq == PRE4_BQ) {
      if (p.heads % GROUP_HEADS == 0) {
        // 2 queries x 16 heads fills all 32 Q rows while shrinking the sparse pool union by ~35%.
        constexpr int BQ16 = PRE4_Q_ROWS / GROUP_HEADS;
        const int h_slices16 = p.heads / GROUP_HEADS;
        const int groups_per_seq = (p.s + BQ16 - 1) / BQ16;
        const dim3 pre_grid((p.rows / p.s) * groups_per_seq * h_slices16, 1, 1);
        const int status = i8 ? launch_prefill4_attn<I8Tile, GROUP_HEADS>(p, pre_grid, s)
                              : launch_prefill4_attn<F16Tile, GROUP_HEADS>(p, pre_grid, s);
        return status != 0 ? status : launch_status();
      }
      const int groups_per_seq = (p.s + PRE4_BQ - 1) / PRE4_BQ;
      const dim3 pre_grid((p.rows / p.s) * groups_per_seq * h_slices, 1, 1);
      const int status = i8 ? launch_prefill4_attn<I8Tile, HALF_GROUP_HEADS>(p, pre_grid, s)
                            : launch_prefill4_attn<F16Tile, HALF_GROUP_HEADS>(p, pre_grid, s);
      return status != 0 ? status : launch_status();
    }
    if (bq == PRE_BQ) {
      const int pairs_per_seq = (p.s + 1) / 2;
      const dim3 pre_grid(1, (p.rows / p.s) * pairs_per_seq, h_slices);
      const int status = i8 ? launch_prefill_attn<I8Tile>(p, pre_grid, s) : launch_prefill_attn<F16Tile>(p, pre_grid, s);
      return status != 0 ? status : launch_status();
    }
  }
  const dim3 grid(p.chunks, p.rows, p.groups);
  int status;
  if (gh == HALF_GROUP_HEADS) {
    status =
        i8 ? launch_attn<HALF_GROUP_HEADS, I8Tile>(p, grid, s) : launch_attn<HALF_GROUP_HEADS, F16Tile>(p, grid, s);
  } else {
    status = i8 ? launch_attn<GROUP_HEADS, I8Tile>(p, grid, s) : launch_attn<GROUP_HEADS, F16Tile>(p, grid, s);
  }
  if (status != 0) {
    return status;
  }
  if (p.chunks > 1) {
    if (gh == HALF_GROUP_HEADS) {
      merge_kernel<HALF_GROUP_HEADS><<<dim3(gh * MERGE_SPLIT, p.rows, p.groups), MERGE_THREADS, 0, s>>>(p);
    } else {
      merge_kernel<GROUP_HEADS><<<dim3(gh * MERGE_SPLIT, p.rows, p.groups), MERGE_THREADS, 0, s>>>(p);
    }
  }
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_qside(const ScoreParams *score, const HeadGemvParams *absorb, int64_t stream) {
  const ScoreParams a = *score;
  const HeadGemvParams g = *absorb;
  if (a.rows != QSIDE_ROWS || a.stride <= 0 || a.group != 1 || g.tokens != a.rows || g.k != QA_K || g.heads <= 0 ||
      g.n <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int ty = score_tile_columns(a, a.rows);
  const int blocks = a.rows * ty + (g.heads * g.n + QA_ROWS - 1) / QA_ROWS;
  qside_kernel<QSIDE_ROWS><<<blocks, SCORE_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(a, g, ty);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_head_gemv(const HeadGemvParams *params, int64_t stream) {
  const HeadGemvParams p = *params;
  if (p.tokens <= 0 || p.tokens > GEMV_MAX_TOKENS || p.heads <= 0 || p.n <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (p.k == 256) {
    return launch_head_gemv<16>(p, s);
  }
  if (p.k == 512) {
    return launch_head_gemv<32>(p, s);
  }
  return static_cast<int>(cudaErrorInvalidValue);
}

namespace {

constexpr int DCP_RING_SLOTS = 4;
constexpr int DCP_MAX_ROWS = 64;
constexpr int DCP_MAX_HEADS = 16;
constexpr int DCP_V_DIM = 256;
constexpr int DCP_HEAD_PACKS = DCP_V_DIM / VEC_HALVES;
constexpr int DCP_V_PACKS = DCP_MAX_HEADS * DCP_HEAD_PACKS;
constexpr int DCP_LSE_FLOATS = DCP_MAX_HEADS * 2;
constexpr int DCP_MERGE_THREADS = 256;

struct alignas(128) DcpSlotPayload {
  uint4 v_packs[DCP_MAX_ROWS * DCP_V_PACKS];
  float lse[DCP_MAX_ROWS * DCP_LSE_FLOATS];
};

struct alignas(128) DcpIslandFlag {
  uint32_t seq;
  uint32_t pad[31];
};

struct alignas(128) DcpHostBridge {
  DcpSlotPayload payload[DCP_RING_SLOTS][2];
  DcpIslandFlag ready[DCP_RING_SLOTS][2];
};

struct DcpDeviceScratch {
  uint32_t seq;
  uint32_t row_done[DCP_RING_SLOTS];
};

struct DcpDmaHostTask {
  DcpHostBridge *shm_bridge;
  const uint8_t *tx_host;
  uint8_t *rx_host;
  size_t v_bytes;
  size_t lse_bytes;
  uint32_t *host_seq;
  int island;
};

__device__ __forceinline__ void dcp_st_rel_sys_u32(uint32_t *ptr, uint32_t val) {
#if __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
#else
  *reinterpret_cast<volatile uint32_t *>(ptr) = val;
#endif
}

__device__ __forceinline__ uint32_t dcp_ld_acq_sys_u32(const uint32_t *ptr) {
  uint32_t val;
#if __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
#else
  val = *reinterpret_cast<const volatile uint32_t *>(ptr);
#endif
  return val;
}

__device__ __forceinline__ float2 dcp_lse_weights(float2 lse0, float2 lse1) {
  const float m0 = lse0.x;
  const float l0 = lse0.y;
  const float m1 = lse1.x;
  const float l1 = lse1.y;
  if (l0 <= 0.0f && l1 <= 0.0f) {
    return make_float2(0.0f, 0.0f);
  }
  if (l0 <= 0.0f) {
    return make_float2(0.0f, 1.0f);
  }
  if (l1 <= 0.0f) {
    return make_float2(1.0f, 0.0f);
  }
  const float m_max = fmaxf(m0, m1);
  const float u0 = l0 * exp2f(m0 - m_max);
  const float u1 = l1 * exp2f(m1 - m_max);
  const float inv = 1.0f / (u0 + u1);
  return make_float2(u0 * inv, u1 * inv);
}

__device__ __forceinline__ uint4 dcp_merge_pack(const uint4 &p0, const uint4 &p1, float2 w) {
  const __half2 *h0 = reinterpret_cast<const __half2 *>(&p0);
  const __half2 *h1 = reinterpret_cast<const __half2 *>(&p1);
  uint4 out;
  __half2 *ho = reinterpret_cast<__half2 *>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f0 = __half22float2(h0[i]);
    const float2 f1 = __half22float2(h1[i]);
    ho[i] = __floats2half2_rn(fmaf(w.x, f0.x, w.y * f1.x), fmaf(w.x, f0.y, w.y * f1.y));
  }
  return out;
}

__global__ void __launch_bounds__(DCP_MERGE_THREADS)
dcp2_lse_merge_bridge_kernel(const __half *__restrict__ v_local, const float *__restrict__ lse_local,
                             __half *__restrict__ v_out, DcpHostBridge *__restrict__ bridge,
                             DcpDeviceScratch *__restrict__ scratch, int rows, int heads, int island) {
  __shared__ uint32_t s_seq;
  __shared__ float2 s_w[DCP_MAX_HEADS];
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    s_seq = scratch->seq + 1u;
  }
  __syncthreads();

  const uint32_t cur_seq = s_seq;
  const uint32_t slot = cur_seq & static_cast<uint32_t>(DCP_RING_SLOTS - 1);
  const int peer_island = island ^ 1;
  const int row_packs = heads * DCP_HEAD_PACKS;
  const uint4 *src_v = reinterpret_cast<const uint4 *>(v_local) + static_cast<size_t>(row) * row_packs;
  uint4 *dst_tx_v = bridge->payload[slot][island].v_packs + static_cast<size_t>(row) * row_packs;
  for (int p = tid; p < row_packs; p += DCP_MERGE_THREADS) {
    dst_tx_v[p] = src_v[p];
  }
  if (tid < heads * 2) {
    bridge->payload[slot][island].lse[row * heads * 2 + tid] = lse_local[row * heads * 2 + tid];
  }
  __syncthreads();
  __threadfence_system();

  if (tid == 0) {
    if (atomicAdd(&scratch->row_done[slot], 1u) == static_cast<uint32_t>(rows - 1)) {
      scratch->row_done[slot] = 0u;
      scratch->seq = cur_seq;
      __threadfence();
      dcp_st_rel_sys_u32(&bridge->ready[slot][island].seq, cur_seq);
    }
    while (static_cast<int32_t>(dcp_ld_acq_sys_u32(&bridge->ready[slot][peer_island].seq) - cur_seq) < 0) {
    }
  }
  __syncthreads();

  if (tid < heads) {
    const float2 loc = reinterpret_cast<const float2 *>(lse_local)[row * heads + tid];
    const float2 rem = reinterpret_cast<const float2 *>(bridge->payload[slot][peer_island].lse)[row * heads + tid];
    const float2 lse0 = (island == 0) ? loc : rem;
    const float2 lse1 = (island == 0) ? rem : loc;
    s_w[tid] = dcp_lse_weights(lse0, lse1);
  }
  __syncthreads();

  const uint4 *rx_v = bridge->payload[slot][peer_island].v_packs + static_cast<size_t>(row) * row_packs;
  uint4 *dst_v = reinterpret_cast<uint4 *>(v_out) + static_cast<size_t>(row) * row_packs;
  for (int p = tid; p < row_packs; p += DCP_MERGE_THREADS) {
    const int h = p / DCP_HEAD_PACKS;
    const uint4 loc_p = src_v[p];
    const uint4 rem_p = rx_v[p];
    const uint4 p0 = (island == 0) ? loc_p : rem_p;
    const uint4 p1 = (island == 0) ? rem_p : loc_p;
    dst_v[p] = dcp_merge_pack(p0, p1, s_w[h]);
  }
}

__global__ void __launch_bounds__(DCP_MERGE_THREADS)
dcp2_lse_merge_local_kernel(const __half *__restrict__ v_local, const float *__restrict__ lse_local,
                            const __half *__restrict__ v_remote, const float *__restrict__ lse_remote,
                            __half *__restrict__ v_out, int heads, int island) {
  __shared__ float2 s_w[DCP_MAX_HEADS];
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < heads) {
    const float2 loc = reinterpret_cast<const float2 *>(lse_local)[row * heads + tid];
    const float2 rem = reinterpret_cast<const float2 *>(lse_remote)[row * heads + tid];
    const float2 lse0 = (island == 0) ? loc : rem;
    const float2 lse1 = (island == 0) ? rem : loc;
    s_w[tid] = dcp_lse_weights(lse0, lse1);
  }
  __syncthreads();

  const int row_packs = heads * DCP_HEAD_PACKS;
  const uint4 *src_loc = reinterpret_cast<const uint4 *>(v_local) + static_cast<size_t>(row) * row_packs;
  const uint4 *src_rem = reinterpret_cast<const uint4 *>(v_remote) + static_cast<size_t>(row) * row_packs;
  uint4 *dst_v = reinterpret_cast<uint4 *>(v_out) + static_cast<size_t>(row) * row_packs;
  for (int p = tid; p < row_packs; p += DCP_MERGE_THREADS) {
    const int h = p / DCP_HEAD_PACKS;
    const uint4 loc_p = src_loc[p];
    const uint4 rem_p = src_rem[p];
    const uint4 p0 = (island == 0) ? loc_p : rem_p;
    const uint4 p1 = (island == 0) ? rem_p : loc_p;
    dst_v[p] = dcp_merge_pack(p0, p1, s_w[h]);
  }
}

inline void dcp_cpu_pause() {
#if defined(_MSC_VER) && defined(_M_X64)
  _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
  asm volatile("pause" ::: "memory");
#endif
}

inline void dcp_host_store_rel(uint32_t *ptr, uint32_t val) {
#if defined(_MSC_VER)
  std::atomic_thread_fence(std::memory_order_release);
  *reinterpret_cast<volatile uint32_t *>(ptr) = val;
#else
  __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
#endif
}

inline uint32_t dcp_host_load_acq(const uint32_t *ptr) {
#if defined(_MSC_VER)
  const uint32_t val = *reinterpret_cast<const volatile uint32_t *>(ptr);
  std::atomic_thread_fence(std::memory_order_acquire);
  return val;
#else
  return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#endif
}

void CUDART_CB dcp_dma_host_exchange_cb(void *user_data) {
  DcpDmaHostTask *t = static_cast<DcpDmaHostTask *>(user_data);
  const uint32_t cur_seq = *(t->host_seq) + 1u;
  *(t->host_seq) = cur_seq;
  const uint32_t slot = cur_seq & static_cast<uint32_t>(DCP_RING_SLOTS - 1);
  const int island = t->island;
  const int peer_island = island ^ 1;

  if (t->v_bytes > 0) {
    std::memcpy(t->shm_bridge->payload[slot][island].v_packs, t->tx_host, t->v_bytes);
  }
  if (t->lse_bytes > 0) {
    std::memcpy(t->shm_bridge->payload[slot][island].lse, t->tx_host + t->v_bytes, t->lse_bytes);
  }
  dcp_host_store_rel(&t->shm_bridge->ready[slot][island].seq, cur_seq);

  while (static_cast<int32_t>(dcp_host_load_acq(&t->shm_bridge->ready[slot][peer_island].seq) - cur_seq) < 0) {
    dcp_cpu_pause();
  }
  if (t->v_bytes > 0) {
    std::memcpy(t->rx_host, t->shm_bridge->payload[slot][peer_island].v_packs, t->v_bytes);
  }
  if (t->lse_bytes > 0) {
    std::memcpy(t->rx_host + t->v_bytes, t->shm_bridge->payload[slot][peer_island].lse, t->lse_bytes);
  }
}

} // namespace

extern "C" size_t mistralrs_v100_glm5_mla_dcp_bridge_bytes() { return sizeof(DcpHostBridge); }

extern "C" size_t mistralrs_v100_glm5_mla_dcp_max_rows() { return static_cast<size_t>(DCP_MAX_ROWS); }

extern "C" int mistralrs_v100_glm5_mla_dcp_scratch_alloc(void **out_dev) {
  if (out_dev == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  DcpDeviceScratch *p = nullptr;
  cudaError_t err = cudaMalloc(reinterpret_cast<void **>(&p), sizeof(DcpDeviceScratch));
  if (err != cudaSuccess) {
    return static_cast<int>(err);
  }
  err = cudaMemset(p, 0, sizeof(DcpDeviceScratch));
  if (err != cudaSuccess) {
    cudaFree(p);
    return static_cast<int>(err);
  }
  *out_dev = p;
  return 0;
}

extern "C" int mistralrs_v100_glm5_mla_dcp_scratch_free(void *dev) {
  if (dev == nullptr) {
    return 0;
  }
  return static_cast<int>(cudaFree(dev));
}

extern "C" int mistralrs_v100_glm5_mla_dcp_host_alloc(size_t bytes, int mapped, void **out_host, void **out_dev) {
  if (out_host == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  unsigned int flags = cudaHostAllocPortable | (mapped ? cudaHostAllocMapped : 0u);
  void *h = nullptr;
  cudaError_t err = cudaHostAlloc(&h, bytes, flags);
  if (err != cudaSuccess) {
    return static_cast<int>(err);
  }
  std::memset(h, 0, bytes);
  if (mapped && out_dev != nullptr) {
    err = cudaHostGetDevicePointer(out_dev, h, 0);
    if (err != cudaSuccess) {
      cudaFreeHost(h);
      return static_cast<int>(err);
    }
  } else if (out_dev != nullptr) {
    *out_dev = nullptr;
  }
  *out_host = h;
  return 0;
}

extern "C" int mistralrs_v100_glm5_mla_dcp_host_dev_ptr(void *host_ptr, void **out_dev) {
  if (host_ptr == nullptr || out_dev == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  return static_cast<int>(cudaHostGetDevicePointer(out_dev, host_ptr, 0));
}

extern "C" int mistralrs_v100_glm5_mla_dcp_host_free(void *host_ptr) {
  if (host_ptr == nullptr) {
    return 0;
  }
  return static_cast<int>(cudaFreeHost(host_ptr));
}

extern "C" int mistralrs_v100_glm5_mla_dcp_event_create(void **out_event) {
  if (out_event == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaEvent_t ev = nullptr;
  cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
  if (err != cudaSuccess) {
    return static_cast<int>(err);
  }
  *out_event = ev;
  return 0;
}

extern "C" int mistralrs_v100_glm5_mla_dcp_event_destroy(void *event) {
  if (event == nullptr) {
    return 0;
  }
  return static_cast<int>(cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event)));
}

extern "C" int mistralrs_v100_glm5_mla_dcp2_merge_bridge(const void *v_local, const void *lse_local, void *v_out,
                                                         void *bridge_dev, void *scratch_dev, int32_t rows,
                                                         int32_t heads, int32_t island, int64_t stream) {
  if (rows <= 0 || rows > DCP_MAX_ROWS || heads <= 0 || heads > DCP_MAX_HEADS || (island != 0 && island != 1) ||
      v_local == nullptr || lse_local == nullptr || v_out == nullptr || bridge_dev == nullptr ||
      scratch_dev == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  dcp2_lse_merge_bridge_kernel<<<rows, DCP_MERGE_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const __half *>(v_local), reinterpret_cast<const float *>(lse_local),
      reinterpret_cast<__half *>(v_out), reinterpret_cast<DcpHostBridge *>(bridge_dev),
      reinterpret_cast<DcpDeviceScratch *>(scratch_dev), rows, heads, island);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_dcp_dma_exchange(
    const void *v_local, const void *lse_local, void *v_remote_dev, void *lse_remote_dev, void *v_out,
    void *tx_host, void *rx_host, void *shm_bridge, void *d2h_event, void *task_slot, uint32_t *host_seq,
    int32_t rows, int32_t heads, int32_t island, int64_t stream) {
  if (rows <= 0 || rows > DCP_MAX_ROWS || heads <= 0 || heads > DCP_MAX_HEADS || (island != 0 && island != 1)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const size_t v_bytes = static_cast<size_t>(rows) * static_cast<size_t>(heads) * DCP_V_DIM * sizeof(__half);
  const size_t lse_bytes = static_cast<size_t>(rows) * static_cast<size_t>(heads) * 2u * sizeof(float);
  uint8_t *tx = reinterpret_cast<uint8_t *>(tx_host);
  uint8_t *rx = reinterpret_cast<uint8_t *>(rx_host);

  cudaError_t err = cudaMemcpyAsync(tx, v_local, v_bytes, cudaMemcpyDeviceToHost, s);
  if (err != cudaSuccess) {
    return static_cast<int>(err);
  }
  err = cudaMemcpyAsync(tx + v_bytes, lse_local, lse_bytes, cudaMemcpyDeviceToHost, s);
  if (err != cudaSuccess) {
    return static_cast<int>(err);
  }

  DcpDmaHostTask *task = reinterpret_cast<DcpDmaHostTask *>(task_slot);
  task->shm_bridge = reinterpret_cast<DcpHostBridge *>(shm_bridge);
  task->tx_host = tx;
  task->rx_host = rx;
  task->v_bytes = v_bytes;
  task->lse_bytes = lse_bytes;
  task->host_seq = host_seq;
  task->island = island;

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  err = cudaStreamIsCapturing(s, &cap_status);
  if (err != cudaSuccess) {
    return static_cast<int>(err);
  }
  if (cap_status == cudaStreamCaptureStatusNone) {
    cudaEvent_t ev = reinterpret_cast<cudaEvent_t>(d2h_event);
    err = cudaEventRecord(ev, s);
    if (err != cudaSuccess) {
      return static_cast<int>(err);
    }
    err = cudaEventSynchronize(ev);
    if (err != cudaSuccess) {
      return static_cast<int>(err);
    }
    dcp_dma_host_exchange_cb(task);
  } else {
    err = cudaLaunchHostFunc(s, dcp_dma_host_exchange_cb, task);
    if (err != cudaSuccess) {
      return static_cast<int>(err);
    }
  }

  err = cudaMemcpyAsync(v_remote_dev, rx, v_bytes, cudaMemcpyHostToDevice, s);
  if (err != cudaSuccess) {
    return static_cast<int>(err);
  }
  err = cudaMemcpyAsync(lse_remote_dev, rx + v_bytes, lse_bytes, cudaMemcpyHostToDevice, s);
  if (err != cudaSuccess) {
    return static_cast<int>(err);
  }

  dcp2_lse_merge_local_kernel<<<rows, DCP_MERGE_THREADS, 0, s>>>(
      reinterpret_cast<const __half *>(v_local), reinterpret_cast<const float *>(lse_local),
      reinterpret_cast<const __half *>(v_remote_dev), reinterpret_cast<const float *>(lse_remote_dev),
      reinterpret_cast<__half *>(v_out), heads, island);
  return launch_status();
}
