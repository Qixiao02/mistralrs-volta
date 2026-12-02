// SM70 tiered I8G64 MLA kernels: block-table latent append, 32 KB bitset union-pool deduplication + topk remapping,
// and coalesced HBM / DEVICEMAP UVA gather into a compact LatentCache buffer for glm5_mla.cu attn_kernel.

#include <cmath>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int Q_LORA = 1536;
constexpr int KV_DIM = 512;
constexpr int IDX_HEADS = 32;
constexpr int IDX_DIM = 128;
constexpr int KPOOL = 4;
constexpr int TOPK_POOLS = 512;
constexpr int COMPACT_MIN_BASE_POOL = TOPK_POOLS + 1;

constexpr int X_Q = 0;
constexpr int X_KV = X_Q + Q_LORA;
constexpr int X_K = X_KV + KV_DIM;
constexpr int X_GATE = X_K + IDX_DIM;
constexpr int X_W = X_GATE + IDX_DIM;
constexpr int RING_ROW = 2 * IDX_DIM;
constexpr float NEG_INF = -INFINITY;

constexpr int LAT_GROUP = 64;
constexpr int LAT_GROUPS = KV_DIM / LAT_GROUP;
constexpr int LAT_SCALE_BYTES = LAT_GROUPS * static_cast<int>(sizeof(__half));
constexpr int LAT_I8_ROW_BYTES = KV_DIM + LAT_SCALE_BYTES;
constexpr float LAT_QMAX = 127.0f;
constexpr float LAT_MIN_SCALE = 0x1p-24f;

constexpr int BLOCK_TOKENS = 1024;
constexpr int BLOCK_SHIFT = 10;
constexpr int BLOCK_MASK = BLOCK_TOKENS - 1;
constexpr int POOLS_PER_BLOCK = BLOCK_TOKENS / KPOOL;
constexpr int POOL_KV_BYTES = KPOOL * KV_DIM;
constexpr int POOL_SCALE_BYTES = KPOOL * LAT_SCALE_BYTES;
constexpr int POOL_TOTAL_BYTES = POOL_KV_BYTES + POOL_SCALE_BYTES;
constexpr int POOL_TOTAL_VECS = POOL_TOTAL_BYTES / static_cast<int>(sizeof(uint4));
constexpr int MAX_BATCH_COLD_SLOTS = 16;
constexpr int POOL_SCATTER_THREADS = 128;
constexpr int MAX_POOL_SCATTER_CTAS = 2048;
static_assert(POOL_TOTAL_BYTES == 2112 && (POOL_TOTAL_BYTES % 16) == 0, "4-token pool is 16-byte aligned");

constexpr int MAX_TIER_TOKENS = 1 << 20;
constexpr int MAX_TIER_BLOCKS = MAX_TIER_TOKENS / BLOCK_TOKENS;
constexpr int BLOCK_MASK_WORDS = MAX_TIER_BLOCKS / WARP;
constexpr int MAX_TIER_POOLS = MAX_TIER_TOKENS / KPOOL;
constexpr int BITSET_WORDS = MAX_TIER_POOLS / 32;
constexpr int DEDUP_THREADS = 1024;
constexpr int DEDUP_WARPS = DEDUP_THREADS / WARP;
constexpr int WORDS_PER_THREAD = BITSET_WORDS / DEDUP_THREADS;
constexpr int POOLS_PER_THREAD_SHIFT = 8;
constexpr int WORD_IN_THREAD_MASK = WORDS_PER_THREAD - 1;
static_assert(BITSET_WORDS == 8192, "1M tokens at kpool=4 requires 8192 u32 words (32 KB)");
static_assert(DEDUP_THREADS * WORDS_PER_THREAD == BITSET_WORDS, "bitset evenly partitions across CTA");
static_assert(DEDUP_THREADS == MAX_TIER_BLOCKS && WORDS_PER_THREAD * 32 == POOLS_PER_BLOCK &&
                  BLOCK_MASK_WORDS == DEDUP_WARPS,
              "each dedup thread owns one 1024-token block for ballot mask");

constexpr int FIN_THREADS = 256;
constexpr int FIN_WARPS = FIN_THREADS / WARP;
constexpr int Q_PER_THREAD = Q_LORA / FIN_THREADS;
constexpr int KV_PER_THREAD = KV_DIM / FIN_THREADS;

constexpr int GATHER_WARPS = KPOOL;
constexpr int GATHER_THREADS = GATHER_WARPS * WARP;
constexpr int MAX_GATHER_POOL_CTAS = 2048;
constexpr int SPAN_WARPS = 8;
constexpr int SPAN_THREADS = SPAN_WARPS * WARP;
constexpr int MAX_SPAN_CTAS = 1024;
constexpr int MAX_DIR_UPDATES = 16;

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

__device__ __forceinline__ int past_len(const int32_t *past, int32_t host) {
  return past != nullptr ? __ldg(past) : host;
}

int launch_status() {
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? 0 : static_cast<int>(err);
}

struct DirUpdateBatch {
  uint64_t *kv_dir;
  uint64_t *scale_dir;
  int32_t count;
  int32_t pad;
  int32_t block_idx[MAX_DIR_UPDATES];
  uint64_t kv_ptr[MAX_DIR_UPDATES];
  uint64_t scale_ptr[MAX_DIR_UPDATES];
};

__global__ void __launch_bounds__(WARP) update_block_dir_kernel(const DirUpdateBatch b) {
  const int i = threadIdx.x;
  if (i < b.count) {
    const int blk = b.block_idx[i];
    b.kv_dir[blk] = b.kv_ptr[i];
    b.scale_dir[blk] = b.scale_ptr[i];
  }
}

struct TierFinishParams {
  const __half *x;
  const float *q_norm;
  const float *kv_norm;
  const float *k_norm_w;
  const float *k_norm_b;
  const float *ape;
  __half *q_lora;
  const uint64_t *kv_block_ptrs;
  const uint64_t *scale_block_ptrs;
  __half *kpool;
  __half *ring;
  __half *scratch;
  float *w_out;
  const int32_t *past;
  int32_t x_ld;
  int32_t rows;
  int32_t s;
  int32_t s_prev;
  int32_t cap;
  int32_t max_blocks;
  float rms_eps;
  float ln_eps;
  float w_scale;
  int32_t kpool_shard_world;
  int32_t kpool_shard_rank;
};
static_assert(sizeof(TierFinishParams) <= 4096, "TierFinishParams fits SM70 4KB param limit");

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

__device__ __forceinline__ __half *tier_pool_row(const TierFinishParams &p, int pool) {
  const int local_pool = p.kpool_shard_world > 1 ? (pool / p.kpool_shard_world) : pool;
  return p.kpool + static_cast<size_t>(local_pool) * IDX_DIM;
}

__device__ __forceinline__ bool tier_owns_pool(const TierFinishParams &p, int pool) {
  return p.kpool_shard_world <= 1 || (pool % p.kpool_shard_world) == p.kpool_shard_rank;
}

__global__ void __launch_bounds__(FIN_THREADS) tier_finish_kernel(const TierFinishParams p) {
  __shared__ float red[4][FIN_WARPS];
  __shared__ float lat_red[KV_PER_THREAD][FIN_WARPS];
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int pos = past_len(p.past, p.s_prev) + r % p.s;
  const __half *x = p.x + static_cast<size_t>(r) * p.x_ld;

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

  __half *ring = p.ring;
  const int slot = pos % KPOOL;
  const bool completes = p.scratch == nullptr && slot == KPOOL - 1 && key_lane;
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
  for (int wi = 0; wi < FIN_WARPS; ++wi) {
    tq += red[0][wi];
    tkv += red[1][wi];
    tk += red[2][wi];
  }
  const float dk = key_lane ? k - tk / IDX_DIM : 0.0f;
  const float vk = warp_sum(dk * dk);
  if (lane == 0) {
    red[3][warp] = vk;
  }
  __syncthreads();
  float tv = 0.0f;
#pragma unroll
  for (int wi = 0; wi < FIN_WARPS; ++wi) {
    tv += red[3][wi];
  }

  const float rq = rsqrtf(tq / Q_LORA + p.rms_eps);
  __half *ql = p.q_lora + static_cast<size_t>(r) * Q_LORA;
#pragma unroll
  for (int i = 0; i < Q_PER_THREAD; ++i) {
    const int c = tid + i * FIN_THREADS;
    ql[c] = __float2half_rn(q[i] * rq * qw[i]);
  }

  const float rkv = rsqrtf(tkv / KV_DIM + p.rms_eps);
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
  const int blk = pos >> BLOCK_SHIFT;
  const int off = pos & BLOCK_MASK;
  if (blk >= 0 && blk < p.max_blocks) {
    int8_t *kv_dst = reinterpret_cast<int8_t *>(p.kv_block_ptrs[blk]) + static_cast<size_t>(off) * KV_DIM;
    __half *sc_dst = reinterpret_cast<__half *>(p.scale_block_ptrs[blk]) + static_cast<size_t>(off) * LAT_GROUPS;
#pragma unroll
    for (int i = 0; i < KV_PER_THREAD; ++i) {
      const int c = tid + i * FIN_THREADS;
      const int gw = tid / LAT_GROUP * 2;
      const float gmax = fmaxf(lat_red[i][gw], lat_red[i][gw + 1]);
      const __half sc = __float2half_rn(fmaxf(gmax / LAT_QMAX, LAT_MIN_SCALE));
      kv_dst[c] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fdiv_rn(lv[i], __half2float(sc))))));
      if (tid % LAT_GROUP == 0) {
        sc_dst[c / LAT_GROUP] = sc;
      }
    }
  }

  if (tid < IDX_HEADS) {
    p.w_out[static_cast<size_t>(r) * IDX_HEADS + tid] = w * p.w_scale;
  }
  if (!key_lane) {
    return;
  }
  const __half kn = __float2half_rn(fmaf(dk * rsqrtf(tv / IDX_DIM + p.ln_eps), kw, kb));
  if (p.scratch != nullptr) {
    p.scratch[static_cast<size_t>(r) * RING_ROW + tid] = kn;
    p.scratch[static_cast<size_t>(r) * RING_ROW + IDX_DIM + tid] = g;
    return;
  }
  if (!completes) {
    ring[slot * RING_ROW + tid] = kn;
    ring[slot * RING_ROW + IDX_DIM + tid] = g;
    return;
  }
  kk[KPOOL - 1] = __half2float(kn);
  gg[KPOOL - 1] = __half2float(g);
  const int completed_pool = pos / KPOOL;
  if (!tier_owns_pool(p, completed_pool)) {
    return;
  }
  __half *prow = tier_pool_row(p, completed_pool);
  prow[tid] = __float2half_rn(pool_value(kk, gg, p.ape, tid));
}

__device__ __forceinline__ void tier_compress_pool(const TierFinishParams &p, int pool, int s_prev) {
  if (!tier_owns_pool(p, pool)) {
    return;
  }
  const int d = threadIdx.x;
  float kk[KPOOL];
  float gg[KPOOL];
#pragma unroll
  for (int j = 0; j < KPOOL; ++j) {
    const int tok = pool * KPOOL + j;
    const __half *src = tok >= s_prev ? p.scratch + static_cast<size_t>(tok - s_prev) * RING_ROW
                                      : p.ring + static_cast<size_t>(tok % KPOOL) * RING_ROW;
    kk[j] = __half2float(src[d]);
    gg[j] = __half2float(src[IDX_DIM + d]);
  }
  tier_pool_row(p, pool)[d] = __float2half_rn(pool_value(kk, gg, p.ape, d));
}

__global__ void __launch_bounds__(IDX_DIM) tier_pool_kernel(const TierFinishParams p) {
  tier_compress_pool(p, p.s_prev / KPOOL + blockIdx.x, p.s_prev);
}

__global__ void __launch_bounds__(IDX_DIM) tier_verify_pool_kernel(const TierFinishParams p) {
  const int past = past_len(p.past, p.s_prev);
  const int pool = past / KPOOL + blockIdx.x;
  if ((pool + 1) * KPOOL > past + p.s) {
    return;
  }
  tier_compress_pool(p, pool, past);
}

__global__ void __launch_bounds__(IDX_DIM) tier_ring_kernel(const TierFinishParams p) {
  const int d = threadIdx.x;
  const int total = p.s_prev + p.s;
  const int first = max(p.s_prev, total / KPOOL * KPOOL);
  for (int tok = first; tok < total; ++tok) {
    const __half *src = p.scratch + static_cast<size_t>(tok - p.s_prev) * RING_ROW;
    __half *dst = p.ring + static_cast<size_t>(tok % KPOOL) * RING_ROW;
    dst[d] = src[d];
    dst[IDX_DIM + d] = src[IDX_DIM + d];
  }
}

struct TierGatherParams {
  const uint64_t *kv_block_ptrs;
  const uint64_t *scale_block_ptrs;
  const int32_t *topk_in;
  int32_t *topk_out;
  int32_t *remapped_pools_out;
  int32_t *unique_pools;
  int32_t *unique_count;
  int32_t *compact_past;
  unsigned char *compact_latent_i8;
  const int32_t *d_past;
  uint32_t *used_block_mask;
  int32_t rows;
  int32_t width;
  int32_t token_mode;
  int32_t s;
  int32_t s_prev;
  int32_t max_blocks;
  int32_t base_pool;
  int32_t compact_cap;
  int32_t skip_tail;
  int32_t gather_pad;
};

__device__ __forceinline__ int compute_tail_tokens(const TierGatherParams &p) {
  const int actual_past = past_len(p.d_past, p.s_prev);
  return (actual_past & (KPOOL - 1)) + p.s;
}

__device__ __forceinline__ bool is_compact_overflow(const TierGatherParams &p, int unique_count) {
  const int effective_base_pool = max(p.base_pool, COMPACT_MIN_BASE_POOL);
  if (p.d_past == nullptr) {
    return unique_count > effective_base_pool;
  }
  const int base_pool = max(unique_count, effective_base_pool);
  return base_pool * KPOOL + compute_tail_tokens(p) > p.compact_cap;
}

__device__ __forceinline__ void copy_token_to_compact(
    const uint64_t *kv_block_ptrs,
    const uint64_t *scale_block_ptrs,
    unsigned char *compact_latent_i8,
    int src_tok,
    int dst_tok,
    int lane) {
  const int blk = src_tok >> BLOCK_SHIFT;
  const uint64_t kv_base = kv_block_ptrs[blk];
  const uint64_t sc_base = scale_block_ptrs[blk];
  if (kv_base == 0u || sc_base == 0u) {
    return;
  }
  const int off = src_tok & BLOCK_MASK;
  const unsigned char *kv_src =
      reinterpret_cast<const unsigned char *>(kv_base) + static_cast<size_t>(off) * KV_DIM;
  const unsigned char *sc_src =
      reinterpret_cast<const unsigned char *>(sc_base) + static_cast<size_t>(off) * LAT_SCALE_BYTES;
  unsigned char *dst = compact_latent_i8 + static_cast<size_t>(dst_tok) * LAT_I8_ROW_BYTES;
  reinterpret_cast<uint4 *>(dst)[lane] = reinterpret_cast<const uint4 *>(kv_src)[lane];
  if (lane == 0) {
    *reinterpret_cast<uint4 *>(dst + KV_DIM) = *reinterpret_cast<const uint4 *>(sc_src);
  }
}

// One CTA builds the 32 KB bitmask over 262,144 4-token pools (1M tokens), computes prefix-sum compact IDs,
// emits ascending unique pool IDs, and rewrites topk_out in pool mode ([rows, 512]) or token mode ([rows, 2048]).
__global__ void __launch_bounds__(DEDUP_THREADS) union_dedup_remap_kernel(const TierGatherParams p) {
  __shared__ uint32_t seen[BITSET_WORDS];
  __shared__ uint32_t thread_offset[DEDUP_THREADS];
  __shared__ uint32_t warp_totals[DEDUP_WARPS];

  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;

#pragma unroll
  for (int w = 0; w < WORDS_PER_THREAD; ++w) {
    seen[tid * WORDS_PER_THREAD + w] = 0u;
  }
  __syncthreads();

  const int max_pools = min(p.max_blocks * POOLS_PER_BLOCK, MAX_TIER_POOLS);
  const int total_elems = p.rows * p.width;
  for (int idx = tid; idx < total_elems; idx += DEDUP_THREADS) {
    const int raw = __ldg(p.topk_in + idx);
    if (raw >= 0) {
      const int pool = p.token_mode != 0 ? (raw >> 2) : raw;
      if (pool < max_pools) {
        atomicOr(&seen[pool >> 5], 1u << (pool & 31));
      }
    }
  }
  __syncthreads();

  uint32_t words[WORDS_PER_THREAD];
  uint32_t my_count = 0u;
#pragma unroll
  for (int w = 0; w < WORDS_PER_THREAD; ++w) {
    words[w] = seen[tid * WORDS_PER_THREAD + w];
    my_count += static_cast<uint32_t>(__popc(words[w]));
  }
  if (p.used_block_mask != nullptr) {
    const uint32_t blk_mask = __ballot_sync(FULL_MASK, my_count > 0u);
    if (lane == 0) {
      p.used_block_mask[warp] = blk_mask;
    }
  }

  uint32_t warp_scan = my_count;
#pragma unroll
  for (int offset = 1; offset < WARP; offset <<= 1) {
    const uint32_t n = __shfl_up_sync(FULL_MASK, warp_scan, offset);
    if (lane >= offset) {
      warp_scan += n;
    }
  }
  if (lane == WARP - 1) {
    warp_totals[warp] = warp_scan;
  }
  __syncthreads();

  if (warp == 0) {
    uint32_t wt = warp_totals[lane];
#pragma unroll
    for (int offset = 1; offset < WARP; offset <<= 1) {
      const uint32_t n = __shfl_up_sync(FULL_MASK, wt, offset);
      if (lane >= offset) {
        wt += n;
      }
    }
    warp_totals[lane] = wt;
  }
  __syncthreads();

  const uint32_t warp_base = warp > 0 ? warp_totals[warp - 1] : 0u;
  const uint32_t base = warp_base + warp_scan - my_count;
  thread_offset[tid] = base;

  const int total_unique = static_cast<int>(warp_totals[DEDUP_WARPS - 1]);
  const bool overflow = is_compact_overflow(p, total_unique);

  if (!overflow) {
    uint32_t cursor = base;
#pragma unroll
    for (int w = 0; w < WORDS_PER_THREAD; ++w) {
      uint32_t mask = words[w];
      const int pool_base = (tid * WORDS_PER_THREAD + w) * 32;
      while (mask != 0u) {
        const int bit = __ffs(mask) - 1;
        if (static_cast<int>(cursor) * KPOOL < p.compact_cap) {
          p.unique_pools[cursor] = pool_base + bit;
        }
        ++cursor;
        mask &= mask - 1u;
      }
    }
  }
  if (tid == 0) {
    *p.unique_count = total_unique;
    if (p.compact_past != nullptr) {
      const int actual_past = past_len(p.d_past, p.s_prev);
      const int effective_base_pool = max(p.base_pool, COMPACT_MIN_BASE_POOL);
      const int base_pool = overflow ? effective_base_pool : max(total_unique, effective_base_pool);
      *p.compact_past = base_pool * KPOOL + (actual_past & (KPOOL - 1));
    }
  }
  __syncthreads();

  const bool write_pools = p.token_mode != 0 && p.remapped_pools_out != nullptr;
  for (int idx = tid; idx < total_elems; idx += DEDUP_THREADS) {
    int32_t out_val = -1;
    int32_t pool_val = -1;
    if (!overflow) {
      const int raw = __ldg(p.topk_in + idx);
      if (raw >= 0) {
        const int pool = p.token_mode != 0 ? (raw >> 2) : raw;
        if (pool < max_pools) {
          const int owner = pool >> POOLS_PER_THREAD_SHIFT;
          const int rem_w = (pool >> 5) & WORD_IN_THREAD_MASK;
          const int bit = pool & 31;
          uint32_t rank = thread_offset[owner];
          for (int u = 0; u < rem_w; ++u) {
            rank += static_cast<uint32_t>(__popc(seen[owner * WORDS_PER_THREAD + u]));
          }
          const uint32_t mask_below = (1u << bit) - 1u;
          rank += static_cast<uint32_t>(__popc(seen[owner * WORDS_PER_THREAD + rem_w] & mask_below));
          pool_val = static_cast<int32_t>(rank);
          out_val = p.token_mode != 0 ? static_cast<int32_t>((rank << 2) | (raw & 3)) : pool_val;
        }
      }
    }
    p.topk_out[idx] = out_val;
    if (write_pools && (idx & (KPOOL - 1)) == 0) {
      p.remapped_pools_out[idx >> 2] = pool_val;
    }
  }
}

__global__ void __launch_bounds__(GATHER_THREADS) gather_compact_pools_kernel(const TierGatherParams p) {
  const int unique_count = *p.unique_count;
  if (is_compact_overflow(p, unique_count)) {
    return;
  }
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int max_tok = p.max_blocks * BLOCK_TOKENS;

  if (blockIdx.x == 0) {
    if (p.skip_tail != 0) {
      return;
    }
    const int actual_past = past_len(p.d_past, p.s_prev);
    const int tail_src_base = (actual_past / KPOOL) * KPOOL;
    const int tail_tokens = (actual_past & (KPOOL - 1)) + p.s;
    const int base_pool = max(unique_count, max(p.base_pool, COMPACT_MIN_BASE_POOL));
    const int tail_dst_base = base_pool * KPOOL;
    for (int j = warp; j < tail_tokens; j += GATHER_WARPS) {
      const int src_tok = tail_src_base + j;
      const int dst_tok = tail_dst_base + j;
      if (src_tok >= 0 && src_tok < max_tok && dst_tok < p.compact_cap) {
        copy_token_to_compact(p.kv_block_ptrs, p.scale_block_ptrs, p.compact_latent_i8, src_tok, dst_tok, lane);
      }
    }
    return;
  }

  const int max_pools = p.max_blocks * POOLS_PER_BLOCK;
  const int pool_ctas = static_cast<int>(gridDim.x) - 1;
  for (int u = static_cast<int>(blockIdx.x) - 1; u < unique_count; u += pool_ctas) {
    const int dst_tok = u * KPOOL + warp;
    if (dst_tok < p.compact_cap) {
      const int src_pool = p.unique_pools[u];
      if (src_pool >= 0 && src_pool < max_pools) {
        copy_token_to_compact(
            p.kv_block_ptrs,
            p.scale_block_ptrs,
            p.compact_latent_i8,
            src_pool * KPOOL + warp,
            dst_tok,
            lane);
      }
    }
  }
}

struct TierSpanParams {
  const uint64_t *kv_block_ptrs;
  const uint64_t *scale_block_ptrs;
  unsigned char *flat_latent_i8;
  const int32_t *d_past;
  int32_t start;
  int32_t len;
  int32_t max_blocks;
  int32_t flat_cap;
};

__global__ void __launch_bounds__(SPAN_THREADS) gather_dense_prefix_kernel(const TierSpanParams p) {
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int total = past_len(p.d_past, p.start) + p.len;
  const int limit = min(total, min(p.max_blocks * BLOCK_TOKENS, p.flat_cap));
  const int stride = static_cast<int>(gridDim.x) * SPAN_WARPS;
  for (int tok = static_cast<int>(blockIdx.x) * SPAN_WARPS + warp; tok < limit; tok += stride) {
    copy_token_to_compact(p.kv_block_ptrs, p.scale_block_ptrs, p.flat_latent_i8, tok, tok, lane);
  }
}

__global__ void __launch_bounds__(SPAN_THREADS) pack_span_kernel(const TierSpanParams p) {
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int max_tok = p.max_blocks * BLOCK_TOKENS;
  const int stride = static_cast<int>(gridDim.x) * SPAN_WARPS;
  for (int i = static_cast<int>(blockIdx.x) * SPAN_WARPS + warp; i < p.len; i += stride) {
    const int src_tok = p.start + i;
    if (src_tok >= 0 && src_tok < max_tok && i < p.flat_cap) {
      copy_token_to_compact(p.kv_block_ptrs, p.scale_block_ptrs, p.flat_latent_i8, src_tok, i, lane);
    }
  }
}

__global__ void __launch_bounds__(SPAN_THREADS) unpack_span_kernel(const TierSpanParams p) {
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int max_tok = p.max_blocks * BLOCK_TOKENS;
  const int stride = static_cast<int>(gridDim.x) * SPAN_WARPS;
  for (int i = static_cast<int>(blockIdx.x) * SPAN_WARPS + warp; i < p.len; i += stride) {
    const int dst_tok = p.start + i;
    if (dst_tok >= 0 && dst_tok < max_tok && i < p.flat_cap) {
      const int blk = dst_tok >> BLOCK_SHIFT;
      const int off = dst_tok & BLOCK_MASK;
      unsigned char *kv_dst =
          reinterpret_cast<unsigned char *>(p.kv_block_ptrs[blk]) + static_cast<size_t>(off) * KV_DIM;
      unsigned char *sc_dst =
          reinterpret_cast<unsigned char *>(p.scale_block_ptrs[blk]) + static_cast<size_t>(off) * LAT_SCALE_BYTES;
      const unsigned char *src = p.flat_latent_i8 + static_cast<size_t>(i) * LAT_I8_ROW_BYTES;
      reinterpret_cast<uint4 *>(kv_dst)[lane] = reinterpret_cast<const uint4 *>(src)[lane];
      if (lane == 0) {
        *reinterpret_cast<uint4 *>(sc_dst) = *reinterpret_cast<const uint4 *>(src + KV_DIM);
      }
    }
  }
}

struct PoolScatterParams {
  const unsigned char *staged_pools;
  unsigned char *pool_cache;
  const int32_t *dst_slots;
  int32_t count;
  int32_t pool_cap;
};
static_assert(sizeof(PoolScatterParams) <= 4096, "PoolScatterParams fits SM70 4KB param limit");

__global__ void __launch_bounds__(POOL_SCATTER_THREADS) scatter_staged_pools_kernel(const PoolScatterParams p) {
  for (int i = static_cast<int>(blockIdx.x); i < p.count; i += static_cast<int>(gridDim.x)) {
    const int dst_slot = __ldg(p.dst_slots + i);
    if (dst_slot < 0 || dst_slot >= p.pool_cap) {
      continue;
    }
    const uint4 *src =
        reinterpret_cast<const uint4 *>(p.staged_pools + static_cast<size_t>(i) * POOL_TOTAL_BYTES);
    uint4 *dst = reinterpret_cast<uint4 *>(p.pool_cache + static_cast<size_t>(dst_slot) * POOL_TOTAL_BYTES);
    for (int v = static_cast<int>(threadIdx.x); v < POOL_TOTAL_VECS; v += POOL_SCATTER_THREADS) {
      dst[v] = __ldg(src + v);
    }
  }
}

struct BatchColdSlotDesc {
  const uint64_t *kv_block_ptrs;
  const uint64_t *scale_block_ptrs;
  int32_t max_blocks;
  int32_t unique_offset;
  int32_t unique_count;
  int32_t compact_tok_base;
  int32_t tail_src_base;
  int32_t tail_dst_base;
  int32_t tail_tokens;
  int32_t tail_work_offset;
};

struct BatchPoolGatherParams {
  const unsigned char *pool_cache;
  const int32_t *unique_pools;
  const int32_t *pool_cache_slots;
  unsigned char *compact_latent_i8;
  BatchColdSlotDesc slots[MAX_BATCH_COLD_SLOTS];
  int32_t n_slots;
  int32_t total_unique;
  int32_t pool_cap;
  int32_t compact_cap;
  int32_t total_tail_tokens;
  int32_t pad0;
};
static_assert(sizeof(BatchPoolGatherParams) <= 4096, "BatchPoolGatherParams fits SM70 4KB param limit");

__global__ void __launch_bounds__(GATHER_THREADS)
gather_compact_from_pool_cache_kernel(const BatchPoolGatherParams p) {
  const int tid = static_cast<int>(threadIdx.x);
  const int tok_j = tid >> 5;
  const int vec = tid & 31;
  const int total_work = p.total_unique + p.total_tail_tokens;
  for (int work = static_cast<int>(blockIdx.x); work < total_work; work += static_cast<int>(gridDim.x)) {
    if (work < p.total_unique) {
      int si = 0;
#pragma unroll
      for (int i = 1; i < MAX_BATCH_COLD_SLOTS; ++i) {
        if (i < p.n_slots && work >= p.slots[i].unique_offset) {
          si = i;
        }
      }
      const BatchColdSlotDesc &sl = p.slots[si];
      const int u_local = work - sl.unique_offset;
      if (u_local < 0 || u_local >= sl.unique_count) {
        continue;
      }
      const int dst_tok = sl.compact_tok_base + u_local * KPOOL + tok_j;
      if (dst_tok < 0 || dst_tok >= p.compact_cap) {
        continue;
      }
      unsigned char *dst_row = p.compact_latent_i8 + static_cast<size_t>(dst_tok) * LAT_I8_ROW_BYTES;
      const int cache_slot = __ldg(p.pool_cache_slots + work);
      if (cache_slot >= 0 && cache_slot < p.pool_cap && p.pool_cache != nullptr) {
        const unsigned char *src_pool = p.pool_cache + static_cast<size_t>(cache_slot) * POOL_TOTAL_BYTES;
        reinterpret_cast<uint4 *>(dst_row)[vec] =
            __ldg(reinterpret_cast<const uint4 *>(src_pool + static_cast<size_t>(tok_j) * KV_DIM) + vec);
        if (vec == 0) {
          *reinterpret_cast<uint4 *>(dst_row + KV_DIM) =
              __ldg(reinterpret_cast<const uint4 *>(src_pool + POOL_KV_BYTES) + tok_j);
        }
      } else {
        const int orig_pool = __ldg(p.unique_pools + work);
        if (orig_pool < 0 || sl.kv_block_ptrs == nullptr || sl.scale_block_ptrs == nullptr) {
          continue;
        }
        const int src_tok = orig_pool * KPOOL + tok_j;
        const int blk = src_tok >> BLOCK_SHIFT;
        const int off = src_tok & BLOCK_MASK;
        if (blk < 0 || blk >= sl.max_blocks) {
          continue;
        }
        const uint64_t kv_base = __ldg(sl.kv_block_ptrs + blk);
        const uint64_t sc_base = __ldg(sl.scale_block_ptrs + blk);
        if (kv_base == 0u || sc_base == 0u) {
          continue;
        }
        const unsigned char *kv_src =
            reinterpret_cast<const unsigned char *>(kv_base) + static_cast<size_t>(off) * KV_DIM;
        const unsigned char *sc_src =
            reinterpret_cast<const unsigned char *>(sc_base) + static_cast<size_t>(off) * LAT_SCALE_BYTES;
        reinterpret_cast<uint4 *>(dst_row)[vec] = __ldg(reinterpret_cast<const uint4 *>(kv_src) + vec);
        if (vec == 0) {
          *reinterpret_cast<uint4 *>(dst_row + KV_DIM) = __ldg(reinterpret_cast<const uint4 *>(sc_src));
        }
      }
    } else if (tid < WARP) {
      const int tail_work = work - p.total_unique;
      int si = 0;
#pragma unroll
      for (int i = 1; i < MAX_BATCH_COLD_SLOTS; ++i) {
        if (i < p.n_slots && tail_work >= p.slots[i].tail_work_offset) {
          si = i;
        }
      }
      const BatchColdSlotDesc &sl = p.slots[si];
      const int local_tail = tail_work - sl.tail_work_offset;
      if (local_tail < 0 || local_tail >= sl.tail_tokens || sl.kv_block_ptrs == nullptr ||
          sl.scale_block_ptrs == nullptr) {
        continue;
      }
      const int src_tok = sl.tail_src_base + local_tail;
      const int dst_tok = sl.tail_dst_base + local_tail;
      const int blk = src_tok >> BLOCK_SHIFT;
      const int off = src_tok & BLOCK_MASK;
      if (src_tok < 0 || blk < 0 || blk >= sl.max_blocks || dst_tok < 0 || dst_tok >= p.compact_cap) {
        continue;
      }
      const uint64_t kv_base = __ldg(sl.kv_block_ptrs + blk);
      const uint64_t sc_base = __ldg(sl.scale_block_ptrs + blk);
      if (kv_base == 0u || sc_base == 0u) {
        continue;
      }
      const unsigned char *kv_src =
          reinterpret_cast<const unsigned char *>(kv_base) + static_cast<size_t>(off) * KV_DIM;
      const unsigned char *sc_src =
          reinterpret_cast<const unsigned char *>(sc_base) + static_cast<size_t>(off) * LAT_SCALE_BYTES;
      unsigned char *dst_row = p.compact_latent_i8 + static_cast<size_t>(dst_tok) * LAT_I8_ROW_BYTES;
      reinterpret_cast<uint4 *>(dst_row)[tid] = __ldg(reinterpret_cast<const uint4 *>(kv_src) + tid);
      if (tid == 0) {
        *reinterpret_cast<uint4 *>(dst_row + KV_DIM) = __ldg(reinterpret_cast<const uint4 *>(sc_src));
      }
    }
  }
}

} // namespace

extern "C" int mistralrs_v100_glm5_mla_tier_update_dir(const DirUpdateBatch *batch, int64_t stream) {
  if (batch == nullptr || batch->count <= 0 || batch->count > MAX_DIR_UPDATES || batch->kv_dir == nullptr ||
      batch->scale_dir == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const DirUpdateBatch b = *batch;
  update_block_dir_kernel<<<1, WARP, 0, reinterpret_cast<cudaStream_t>(stream)>>>(b);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_tier_finish(const TierFinishParams *params, int64_t stream) {
  if (params == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const TierFinishParams p = *params;
  if (p.rows <= 0 || p.s <= 0 || p.rows != p.s || (p.past != nullptr && p.scratch != nullptr) ||
      p.kv_block_ptrs == nullptr || p.scale_block_ptrs == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  tier_finish_kernel<<<p.rows, FIN_THREADS, 0, s>>>(p);
  if (p.scratch != nullptr) {
    const int new_pools = (p.s_prev + p.s) / KPOOL - p.s_prev / KPOOL;
    if (new_pools > 0) {
      tier_pool_kernel<<<new_pools, IDX_DIM, 0, s>>>(p);
    }
    tier_ring_kernel<<<1, IDX_DIM, 0, s>>>(p);
  }
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_tier_finish_verify(const TierFinishParams *params, int64_t stream) {
  if (params == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const TierFinishParams p = *params;
  if (p.rows <= 0 || p.rows != p.s || p.scratch == nullptr || p.kv_block_ptrs == nullptr ||
      p.scale_block_ptrs == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  tier_finish_kernel<<<p.rows, FIN_THREADS, 0, s>>>(p);
  tier_verify_pool_kernel<<<(p.s + KPOOL - 1) / KPOOL, IDX_DIM, 0, s>>>(p);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_tier_dedup_remap(const TierGatherParams *params, int64_t stream) {
  if (params == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const TierGatherParams p = *params;
  if (p.rows <= 0 || p.width <= 0 || p.s <= 0 || p.max_blocks <= 0 || p.compact_cap <= 0 || p.topk_in == nullptr ||
      p.topk_out == nullptr || p.unique_pools == nullptr || p.unique_count == nullptr ||
      (p.remapped_pools_out != nullptr && (p.token_mode == 0 || (p.width % KPOOL) != 0))) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  union_dedup_remap_kernel<<<1, DEDUP_THREADS, 0, s>>>(p);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_tier_gather_only(const TierGatherParams *params, int64_t stream) {
  if (params == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const TierGatherParams p = *params;
  if (p.rows <= 0 || p.width <= 0 || p.s <= 0 || p.max_blocks <= 0 || p.compact_cap <= 0 ||
      p.kv_block_ptrs == nullptr || p.scale_block_ptrs == nullptr || p.unique_pools == nullptr ||
      p.unique_count == nullptr || p.compact_latent_i8 == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int max_possible_pools = min(p.rows * TOPK_POOLS, min(p.max_blocks * POOLS_PER_BLOCK, MAX_TIER_POOLS));
  const int pool_ctas = max(1, min(max_possible_pools, MAX_GATHER_POOL_CTAS));
  gather_compact_pools_kernel<<<pool_ctas + 1, GATHER_THREADS, 0, s>>>(p);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_tier_gather_remap(const TierGatherParams *params, int64_t stream) {
  if (params == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const TierGatherParams p = *params;
  if (p.rows <= 0 || p.width <= 0 || p.s <= 0 || p.max_blocks <= 0 || p.compact_cap <= 0 ||
      p.kv_block_ptrs == nullptr || p.scale_block_ptrs == nullptr || p.topk_in == nullptr || p.topk_out == nullptr ||
      p.unique_pools == nullptr || p.unique_count == nullptr || p.compact_latent_i8 == nullptr ||
      (p.remapped_pools_out != nullptr && (p.token_mode == 0 || (p.width % KPOOL) != 0))) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  union_dedup_remap_kernel<<<1, DEDUP_THREADS, 0, s>>>(p);
  const int max_possible_pools = min(p.rows * TOPK_POOLS, min(p.max_blocks * POOLS_PER_BLOCK, MAX_TIER_POOLS));
  const int pool_ctas = max(1, min(max_possible_pools, MAX_GATHER_POOL_CTAS));
  gather_compact_pools_kernel<<<pool_ctas + 1, GATHER_THREADS, 0, s>>>(p);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_tier_gather_prefix(const TierSpanParams *params, int64_t stream) {
  if (params == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const TierSpanParams p = *params;
  if (p.len <= 0 || p.max_blocks <= 0 || p.flat_cap <= 0 || p.kv_block_ptrs == nullptr ||
      p.scale_block_ptrs == nullptr || p.flat_latent_i8 == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int est_total = p.d_past != nullptr ? p.flat_cap : (p.start + p.len);
  const int ctas = max(1, min((est_total + SPAN_WARPS - 1) / SPAN_WARPS, MAX_SPAN_CTAS));
  gather_dense_prefix_kernel<<<ctas, SPAN_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(p);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_tier_pack_span(const TierSpanParams *params, int64_t stream) {
  if (params == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const TierSpanParams p = *params;
  if (p.start < 0 || p.len <= 0 || p.max_blocks <= 0 || p.flat_cap < p.len || p.kv_block_ptrs == nullptr ||
      p.scale_block_ptrs == nullptr || p.flat_latent_i8 == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int ctas = max(1, min((p.len + SPAN_WARPS - 1) / SPAN_WARPS, MAX_SPAN_CTAS));
  pack_span_kernel<<<ctas, SPAN_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(p);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_tier_unpack_span(const TierSpanParams *params, int64_t stream) {
  if (params == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const TierSpanParams p = *params;
  if (p.start < 0 || p.len <= 0 || p.max_blocks <= 0 || p.flat_cap < p.len || p.kv_block_ptrs == nullptr ||
      p.scale_block_ptrs == nullptr || p.flat_latent_i8 == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int ctas = max(1, min((p.len + SPAN_WARPS - 1) / SPAN_WARPS, MAX_SPAN_CTAS));
  unpack_span_kernel<<<ctas, SPAN_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(p);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_tier_scatter_pools(const PoolScatterParams *params, int64_t stream) {
  if (params == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const PoolScatterParams p = *params;
  if (p.count <= 0) {
    return 0;
  }
  if (p.pool_cap <= 0 || p.staged_pools == nullptr || p.pool_cache == nullptr || p.dst_slots == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int ctas = max(1, min(p.count, MAX_POOL_SCATTER_CTAS));
  scatter_staged_pools_kernel<<<ctas, POOL_SCATTER_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(p);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_tier_gather_from_pool_cache(const BatchPoolGatherParams *params,
                                                                   int64_t stream) {
  if (params == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const BatchPoolGatherParams p = *params;
  if (p.n_slots <= 0 || p.n_slots > MAX_BATCH_COLD_SLOTS || p.compact_cap <= 0 || p.compact_latent_i8 == nullptr ||
      (p.total_unique > 0 && (p.unique_pools == nullptr || p.pool_cache_slots == nullptr))) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int total_work = p.total_unique + p.total_tail_tokens;
  if (total_work <= 0) {
    return 0;
  }
  const int ctas = max(1, min(total_work, MAX_GATHER_POOL_CTAS));
  gather_compact_from_pool_cache_kernel<<<ctas, GATHER_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(p);
  return launch_status();
}
