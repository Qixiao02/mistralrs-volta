// GLM-5.3 MLA index scoring split over tensor-parallel ranks on SM70: the pooled keys a single decode row sees are cut into
// one run per rank; a rank scores its run, leaves the candidates of its top-512 for a sum all-reduce and then merges every
// rank's candidates into the row's top-512. The score, absorb and radix select code is that of glm5_mla.cu, so a pool gets
// the score and a row the selection of the unsplit kernels. The C ABI structs mirror v100/glm5_mla_index.rs.

#include <cmath>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include "v100_key_stationary_index.cuh"

namespace {

using namespace nvcuda;

constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int VEC_HALVES = 8;
constexpr int IDX_HEADS = 32;
constexpr int IDX_DIM = 128;
constexpr int KPOOL = 4;
constexpr int TOPK_POOLS = 512;
constexpr int MAX_WORLD = 8;
// A run starts on a multiple of the pools a score block covers per pass, so a pool keeps its tile slot.
constexpr int SHARD_ALIGN = 64;

__device__ __forceinline__ int past_len(const int *past, int host) { return past != nullptr ? __ldg(past) : host; }

int launch_status() {
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? 0 : static_cast<int>(err);
}

struct ShardParams {
  const __half *iq;
  const float *w;
  const __half *kpool;
  float *scores;
  float *cands;
  const int *past;
  int s_prev;
  int cap_pools;
  int capacity;
  int chunks;
  int rank;
  int world;
};

struct PoolRun {
  int lo;
  int count;
};

// The rank's run of the pools the row sees: equal aligned shares in rank order, the last ones short or empty.
__device__ __forceinline__ PoolRun pool_run(const ShardParams &a) {
  const int vis = min((past_len(a.past, a.s_prev) + 1) / KPOOL, a.cap_pools);
  const int share = min(((vis + a.world - 1) / a.world + SHARD_ALIGN - 1) / SHARD_ALIGN * SHARD_ALIGN, a.capacity);
  const int lo = min(a.rank * share, vis);
  return PoolRun{lo, min(share, vis - lo)};
}

// Index score of one row over the rank's run: score[p] = sum_h w[h] * relu(q[h] . kpool[lo + p]), the single-token case
// of index_score_block in glm5_mla.cu with the pools offset by the run's start.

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
constexpr int SCORE_COLS = IDX_HEADS;
constexpr int SCORE_N_TILES = SCORE_COLS / 16;
constexpr int S_LD = SCORE_COLS + SCORE_LD_PAD;
using AccFrag = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
static_assert(TILE_ROWS * S_LD * sizeof(float) <= TILE_ROWS * ROW_LD * sizeof(__half), "S overlays the K slab");
static_assert(SHARD_ALIGN == TILE_POSITIONS, "a run starts on a block's tile positions");

__device__ __forceinline__ void shard_score_block(const ShardParams &a, int by, int gdy) {
  __shared__ __align__(32) __half q_s[SCORE_COLS * ROW_LD];
  __shared__ __align__(32) __half slab_s[SCORE_WARPS][TILE_ROWS * ROW_LD];
  __shared__ float w_s[SCORE_COLS];

  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const PoolRun run = pool_run(a);
  if (by * TILE_POSITIONS >= run.count) {
    return;
  }

  for (int i = threadIdx.x; i < SCORE_COLS * IDX_ROW_VECS; i += SCORE_THREADS) {
    const int col = i / IDX_ROW_VECS;
    const int vec = i % IDX_ROW_VECS;
    *reinterpret_cast<uint4 *>(&q_s[col * ROW_LD + vec * VEC_HALVES]) =
        *reinterpret_cast<const uint4 *>(a.iq + col * IDX_DIM + vec * VEC_HALVES);
  }
  if (threadIdx.x < SCORE_COLS) {
    w_s[threadIdx.x] = a.w[threadIdx.x];
  }
  __syncthreads();

  const __half *keys = a.kpool + (size_t)run.lo * IDX_DIM;
  __half *slab = slab_s[warp];
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  auto fetch = [&](int first, uint4 (&rows)[TILE_ROWS / 2]) {
#pragma unroll
    for (int i = 0; i < TILE_ROWS / 2; ++i) {
      const int r = (lane >> 4) + 2 * i;
      const int vec = lane & (IDX_ROW_VECS - 1);
      const int j = first + r;
      rows[i] = zero;
      if (j < run.count) {
        rows[i] = *reinterpret_cast<const uint4 *>(keys + (size_t)j * IDX_DIM + vec * VEC_HALVES);
      }
    }
  };
  const int tile_rows_step = gdy * TILE_POSITIONS;
  int row0 = by * TILE_POSITIONS + warp * TILE_ROWS;
  if (row0 >= run.count) {
    return;
  }
  uint4 pending[TILE_ROWS / 2];
  fetch(row0, pending);
  for (; row0 < run.count; row0 += tile_rows_step) {
#pragma unroll
    for (int i = 0; i < TILE_ROWS / 2; ++i) {
      const int r = (lane >> 4) + 2 * i;
      const int vec = lane & (IDX_ROW_VECS - 1);
      *reinterpret_cast<uint4 *>(&slab[r * ROW_LD + vec * VEC_HALVES]) = pending[i];
    }
    __syncwarp();
    if (row0 + tile_rows_step < run.count) {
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
    for (int nt = 0; nt < SCORE_N_TILES; ++nt) {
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
    const bool active = (lane >> 4) == 0;
    float score = 0.0f;
    if (active) {
#pragma unroll
      for (int h = 0; h < IDX_HEADS; ++h) {
        score = fmaf(S[er * S_LD + h], w_s[h], score);
      }
    }
    const int j = row0 + er;
    if (active && j < run.count) {
      a.scores[j] = score;
    }
    __syncwarp();
  }
}

// Absorb of the row's q_nope into the latent, absorb_block<1> of glm5_mla.cu, sharing the launch with the score blocks.

constexpr int QA_ROWS = 64;
constexpr int QA_LANES = 16;
constexpr int QA_ROWS_PER_PASS = SCORE_THREADS / QA_LANES;
constexpr int QA_PASSES = QA_ROWS / QA_ROWS_PER_PASS;
constexpr int QA_K = 256;
constexpr int QA_VECS = QA_K / VEC_HALVES / QA_LANES;

// HeadGemvParams of glm5_mla.cu, field for field.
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

__device__ __forceinline__ void absorb_block(const HeadGemvParams &g, int block) {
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
    float acc = 0.0f;
#pragma unroll
    for (int v = 0; v < QA_VECS; ++v) {
      acc += dot8(w[pass][v], __ldg(reinterpret_cast<const uint4 *>(xh) + lane + v * QA_LANES));
    }
#pragma unroll
    for (int offset = QA_LANES / 2; offset > 0; offset /= 2) {
      acc += __shfl_xor_sync(FULL_MASK, acc, offset);
    }
    if (lane == 0 && row < total) {
      g.y[row] = __float2half_rn(acc);
    }
  }
}

// Blocks [0, score_ty) score the rank's run, the rest absorb.
__global__ void __launch_bounds__(SCORE_THREADS, SCORE_MIN_BLOCKS) shard_qside_kernel(const ShardParams a,
                                                                                      const HeadGemvParams g,
                                                                                      int score_ty) {
  if (static_cast<int>(blockIdx.x) < score_ty) {
    shard_score_block(a, blockIdx.x, score_ty);
  } else {
    absorb_block(g, blockIdx.x - score_ty);
  }
}

// Candidates and merge: exact top-512 by (score descending, pool ascending), the radix select of glm5_mla.cu. A rank's
// candidates of a chunk are that chunk's best 512 in pool order; the best 512 of every chunk's candidates, ties to the
// earlier one, are the best 512 of all pools because the chunks are in pool order.

constexpr int TOPK_THREADS = 1024;
constexpr int TOPK_CHUNK = 8192;
constexpr int MERGE_MAX_CHUNKS = 16;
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
constexpr int COUNT_SHIFT = 16;
constexpr uint32_t COUNT_MASK = 0xffffu;
static_assert(TOPK_THREADS >= TOPK_BINS && TOPK_WARPS <= WARP && COMPACT_CHUNK <= COUNT_MASK, "top-k block shape");
// A candidate is three f32 fields, each exact in f32 and zero for no candidate, so that the sum of every rank's buffer,
// which is zero outside the rank's own chunks, holds every rank's candidates: its key's halves and its pool + 1.
constexpr int CAND_FIELDS = 3;
constexpr int CAND_KEY_HIGH = 0;
constexpr int CAND_KEY_LOW = 1;
constexpr int CAND_POOL = 2;
constexpr int CAND_SLOT = CAND_FIELDS * TOPK_POOLS;
constexpr int KEY_HALF_BITS = 16;
constexpr uint32_t KEY_HALF_MASK = 0xffffu;
static_assert(MERGE_MAX_CHUNKS * TOPK_CHUNK < (1 << 24), "a pool + 1 is exact in f32");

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

// Block rank * chunks + chunk: the rank's own blocks leave the candidates of their chunk of its run, the others zeros.
__global__ void __launch_bounds__(TOPK_THREADS, 1) shard_candidates_kernel(const ShardParams a) {
  __shared__ TopkShared sh;
  __shared__ uint32_t keys_s[TOPK_CHUNK];
  const int tx = threadIdx.x;
  const int chunk = blockIdx.x % a.chunks;
  float *slot = a.cands + (size_t)blockIdx.x * CAND_SLOT;
  if (static_cast<int>(blockIdx.x) / a.chunks != a.rank) {
    for (int i = tx; i < CAND_SLOT; i += TOPK_THREADS) {
      slot[i] = 0.0f;
    }
    return;
  }
  const PoolRun run = pool_run(a);
  const int begin = chunk * TOPK_CHUNK;
  const int local = max(0, min(run.count - begin, TOPK_CHUNK));
  const float *scores = a.scores + begin;
  for (int i = tx; i < local; i += TOPK_THREADS) {
    keys_s[i] = order_key(scores[i]);
  }
  __syncthreads();
  const int first_pool = run.lo + begin + 1;
  auto emit = [&](int j, int i) {
    const uint32_t key = keys_s[i];
    slot[CAND_KEY_HIGH * TOPK_POOLS + j] = static_cast<float>(key >> KEY_HALF_BITS);
    slot[CAND_KEY_LOW * TOPK_POOLS + j] = static_cast<float>(key & KEY_HALF_MASK);
    slot[CAND_POOL * TOPK_POOLS + j] = static_cast<float>(first_pool + i);
  };
  if (local <= TOPK_POOLS) {
    for (int j = tx; j < TOPK_POOLS; j += TOPK_THREADS) {
      if (j < local) {
        emit(j, j);
      } else {
#pragma unroll
        for (int f = 0; f < CAND_FIELDS; ++f) {
          slot[f * TOPK_POOLS + j] = 0.0f;
        }
      }
    }
    return;
  }
  auto key_of = [&](int i) { return keys_s[i]; };
  topk_radix(key_of, local, TOPK_POOLS, sh);
  const uint32_t pivot = sh.prefix;
  const uint32_t ties = sh.remaining;
  topk_compact(key_of, local, pivot, ties, emit, sh);
}

// One block picks the best 512 of the `slots` chunks of candidates, which are in pool order.
__global__ void __launch_bounds__(TOPK_THREADS, 1) shard_merge_kernel(const float *cands, int *selected, int slots) {
  __shared__ TopkShared sh;
  __shared__ uint32_t keys_s[MERGE_MAX_CHUNKS * TOPK_POOLS];
  const int tx = threadIdx.x;
  const int entries = slots * TOPK_POOLS;
  auto field = [&](int e, int f) { return cands[(size_t)(e / TOPK_POOLS) * CAND_SLOT + f * TOPK_POOLS + e % TOPK_POOLS]; };
  if (tx == 0) {
    sh.valid = 0u;
  }
  __syncthreads();
  for (int base = 0; base < entries; base += TOPK_THREADS) {
    const int e = base + tx;
    const bool live = e < entries && field(e, CAND_POOL) > 0.0f;
    if (e < entries) {
      keys_s[e] = live ? (static_cast<uint32_t>(field(e, CAND_KEY_HIGH)) << KEY_HALF_BITS) |
                             static_cast<uint32_t>(field(e, CAND_KEY_LOW))
                       : 0u;
    }
    const int live_count = __syncthreads_count(live);
    if (tx == 0) {
      sh.valid += static_cast<uint32_t>(live_count);
    }
  }
  for (int j = tx; j < TOPK_POOLS; j += TOPK_THREADS) {
    selected[j] = -1;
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
               [&](int j, int e) { selected[j] = static_cast<int>(field(e, CAND_POOL)) - 1; }, sh);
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

bool valid_shards(const ShardParams &a) {
  return a.world >= 2 && a.world <= MAX_WORLD && a.rank >= 0 && a.rank < a.world && a.chunks >= 1 &&
         a.world * a.chunks <= MERGE_MAX_CHUNKS && a.capacity > 0 && a.capacity % SHARD_ALIGN == 0 &&
         a.capacity <= a.chunks * TOPK_CHUNK && a.cap_pools > 0 && a.kpool != nullptr && a.scores != nullptr;
}

struct Glm5PrefillScoreParams {
  const __half *iq;
  const float *w;
  const __half *kpool;
  float *scores;
  int32_t *lengths;
  const int32_t *past;
  int32_t iq_ld;
  int32_t rows;
  int32_t s;
  int32_t s_prev;
  int32_t cap_pools;
  int32_t stride;
  int32_t max_visible;
};

struct Glm5KsAdapter {
  Glm5PrefillScoreParams a;
  int visible_cap;

  __device__ __forceinline__ int tokens(int) const { return a.s; }

  __device__ __forceinline__ int slot(int seq, int) const { return seq; }

  __device__ __forceinline__ int visible(int, int t) const {
    const int p = past_len(a.past, a.s_prev) + t + 1;
    return min(max(p / KPOOL, 0), visible_cap);
  }

  __device__ __forceinline__ void write_lengths(int seq, int t, int vis) const {
    a.lengths[seq * a.s + t] = vis;
  }

  __device__ __forceinline__ uint4 load_k_vec(int s, int krow, int col) const {
    const size_t row = static_cast<size_t>(s) * a.cap_pools + krow;
    return *reinterpret_cast<const uint4 *>(a.kpool + row * IDX_DIM + col);
  }

  __device__ __forceinline__ uint4 load_q_vec(int seq, int t, int head, int col) const {
    const size_t r = static_cast<size_t>(seq * a.s + t);
    return *reinterpret_cast<const uint4 *>(a.iq + r * a.iq_ld + head * IDX_DIM + col);
  }

  __device__ __forceinline__ float load_w(int seq, int t, int head) const {
    return a.w[static_cast<size_t>(seq * a.s + t) * IDX_HEADS + head];
  }

  __device__ __forceinline__ float *score_row(int seq, int t) const {
    return a.scores + static_cast<size_t>(seq * a.s + t) * a.stride;
  }
};

} // namespace

extern "C" int mistralrs_v100_glm5_mla_index_prefill_score(const Glm5PrefillScoreParams *params, int64_t stream) {
  if (params == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const Glm5PrefillScoreParams a = *params;
  if (a.rows <= 0 || a.stride <= 0) {
    return 0;
  }
  if (a.s <= 0 || a.rows % a.s != 0 || a.cap_pools <= 0 || a.iq == nullptr || a.w == nullptr ||
      a.kpool == nullptr || a.scores == nullptr || a.lengths == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int batch = a.rows / a.s;
  const int visible_cap = min(a.cap_pools, a.stride);
  const int rows_upper = a.max_visible > 0 ? min(a.max_visible, visible_cap) : visible_cap;
  const dim3 grid = v100_ks_idx::ks_plan_grid(a.s, rows_upper, batch, sm_count());
  const Glm5KsAdapter ad{a, visible_cap};
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  auto kern = v100_ks_idx::key_stationary_score_kernel<Glm5KsAdapter, false>;
  v100_ks_idx::ks_configure_smem_carveout(kern, s);
  kern<<<grid, v100_ks_idx::KS_THREADS, 0, s>>>(ad);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_index_shard_qside(const ShardParams *shard, const HeadGemvParams *absorb,
                                                         int64_t stream) {
  const ShardParams a = *shard;
  const HeadGemvParams g = *absorb;
  if (!valid_shards(a) || a.iq == nullptr || a.w == nullptr || g.tokens != 1 || g.k != QA_K || g.heads <= 0 ||
      g.n <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  // A block loops over tiles, so a wave of resident blocks covers any run.
  const int tiles = (a.capacity + TILE_POSITIONS - 1) / TILE_POSITIONS;
  const int ty = max(1, min(tiles, sm_count() * SCORE_MIN_BLOCKS));
  const int blocks = ty + (g.heads * g.n + QA_ROWS - 1) / QA_ROWS;
  shard_qside_kernel<<<blocks, SCORE_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(a, g, ty);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_index_shard_candidates(const ShardParams *shard, int64_t stream) {
  const ShardParams a = *shard;
  if (!valid_shards(a) || a.cands == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  shard_candidates_kernel<<<a.world * a.chunks, TOPK_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(a);
  return launch_status();
}

extern "C" int mistralrs_v100_glm5_mla_index_shard_merge(const float *cands, int32_t *selected, int32_t slots,
                                                         int64_t stream) {
  if (cands == nullptr || selected == nullptr || slots < 1 || slots > MERGE_MAX_CHUNKS) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  shard_merge_kernel<<<1, TOPK_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(cands, selected, slots);
  return launch_status();
}
