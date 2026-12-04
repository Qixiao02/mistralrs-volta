// Portions adapted from 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM), Apache License 2.0; modified.
// See THIRD_PARTY_NOTICES.md.
// Grouped sparse QSA attention for later prompt chunks on SM70: a CTA owns up to 48 rows (queries x the q heads
// of one kv head) and reads the union of their selected 4-key blocks once, 16 blocks a step, WMMA for QK^T and PV.

#include <cfloat>
#include <cstdint>
#include <mutex>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include "int8_kv_reader.cuh"

namespace {

using namespace nvcuda::wmma;

constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int WMMA_DIM = 16;
constexpr int HEAD_DIM = 256;
constexpr int RATIO = 4;
// Each query owns one nibble of a block's mask; bit u of it is the block's key u.
constexpr int NIBBLE = 4;
constexpr uint32_t FULL_NIBBLE = 0xfu;
constexpr int MAX_QUERIES = 32 / NIBBLE;
constexpr int ROWS = 48;
constexpr int M_TILES = ROWS / WMMA_DIM;
constexpr int STEP_BLOCKS = 16;
constexpr int BLOCK_N = STEP_BLOCKS * RATIO;
constexpr int N_TILES = BLOCK_N / WMMA_DIM;
constexpr int D_TILES = HEAD_DIM / WMMA_DIM;
// Warp (m, n) scores tile (m, n) and accumulates output tiles (m, n * D_TILES_PER_WARP + i).
constexpr int WARPS = M_TILES * N_TILES;
constexpr int THREADS = WARPS * WARP;
constexpr int D_TILES_PER_WARP = D_TILES / N_TILES;
// f32 accumulator elements a lane holds on SM70.
constexpr int ACC_ELEMS = 8;
// Padding keeps WMMA leading dimensions legal and staggers banks.
constexpr int PAD = 8;
constexpr int LD_Q = HEAD_DIM + PAD;
constexpr int LD_KV = HEAD_DIM + PAD;
constexpr int LD_P = BLOCK_N + PAD;
constexpr int LD_O = HEAD_DIM + PAD;
constexpr int VEC = 8;
constexpr int ROW_VECS = HEAD_DIM / VEC;
constexpr int TILE_VECS = BLOCK_N * ROW_VECS;
constexpr int SLOTS = 2;
constexpr float NEG_SENTINEL = -1e30f;
constexpr float LOG2E = 1.4426950408889634f;
// Volta's opt-in dynamic shared memory ceiling per block.
constexpr size_t MAX_SMEM = 98304;

constexpr int PLAN_THREADS = 512;
constexpr int PLAN_WARPS = PLAN_THREADS / WARP;
constexpr int WORD_BITS = 32;
// 8192 bitmap words cover 262144 blocks (1M keys), tiled in 2048-word passes to stay under Volta's 96 KiB SMEM.
constexpr int PLAN_MAX_WORDS = 8192;
constexpr int PLAN_TILE_WORDS = 2048;
constexpr int PLAN_MAX_TILES = PLAN_MAX_WORDS / PLAN_TILE_WORDS;
static_assert(PLAN_MAX_WORDS % PLAN_TILE_WORDS == 0, "plan word limit splits into equal tiles");
static_assert((size_t)MAX_QUERIES * PLAN_TILE_WORDS * sizeof(uint32_t) +
                  (size_t)PLAN_MAX_TILES * (PLAN_WARPS + 1) * (1 << M_TILES) * sizeof(int) <=
              MAX_SMEM,
              "plan tile bitmap fits within Volta dynamic shared memory");

constexpr int DEQUANT_THREADS = 256;

static_assert(ROWS % WMMA_DIM == 0 && BLOCK_N % WMMA_DIM == 0 && D_TILES % N_TILES == 0, "tiles split evenly");
static_assert(THREADS <= 1024, "one CTA");

template <int KernelRows> struct GroupedGeometry {
  static constexpr int ROWS = KernelRows;
  static constexpr int M_TILES = ROWS / WMMA_DIM;
  static constexpr int THREADS = M_TILES * N_TILES * WARP;
  static constexpr int TILE_PER_THREAD = (TILE_VECS + THREADS - 1) / THREADS;
  static constexpr int CLASSES = 1 << M_TILES;
};

template <int KernelRows> struct alignas(128) GroupedSmem {
  static constexpr int ROWS = KernelRows;
  union {
    struct {
      alignas(32) __half q[ROWS * LD_Q];
      // the step's keys as [key][LD_KV] for QK^T, then its values in the same place for PV
      alignas(32) __half kv[BLOCK_N * LD_KV];
      alignas(32) __half p[ROWS * LD_P];
    } step;
    alignas(32) float o[ROWS * LD_O];
  } u;
  float max_part[N_TILES][ROWS];
  float sum_part[N_TILES][ROWS];
  float row_inv[ROWS];
  alignas(16) int32_t block[SLOTS][STEP_BLOCKS];
  alignas(16) uint32_t mask[SLOTS][STEP_BLOCKS];
};
using AttnSmem = GroupedSmem<ROWS>;
static_assert(sizeof(GroupedSmem<WMMA_DIM>) <= MAX_SMEM && sizeof(GroupedSmem<WMMA_DIM * 2>) <= MAX_SMEM,
              "grouped attention exceeds Volta's shared memory");
static_assert(sizeof(AttnSmem) <= MAX_SMEM, "grouped attention exceeds Volta's shared memory");

using FragA = fragment<matrix_a, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, row_major>;
using FragB = fragment<matrix_b, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, row_major>;
using FragBT = fragment<matrix_b, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, col_major>;
using FragC = fragment<accumulator, WMMA_DIM, WMMA_DIM, WMMA_DIM, float>;

// Adjacent queries a CTA takes at `group` q heads each: as many as 48 rows hold, up to the mask nibbles; 0 past 48.
__host__ __device__ __forceinline__ int queries_per_cta(int group) {
  if (group <= 0 || group > ROWS) {
    return 0;
  }
  return ROWS / group < MAX_QUERIES ? ROWS / group : MAX_QUERIES;
}

__host__ __device__ __forceinline__ int rows_for_queries(int group, int queries) {
  if (queries <= 0 || queries > queries_per_cta(group)) {
    return 0;
  }
  return (queries * group + WMMA_DIM - 1) / WMMA_DIM * WMMA_DIM;
}

// Bitmap words per query for a kv_len sequence: blocks [0, (kv_len - 1) / RATIO].
__host__ __device__ __forceinline__ int plan_words(int kv_len) {
  return ((kv_len - 1) / RATIO + WORD_BITS) / WORD_BITS;
}

// m-tiles holding query i's rows [i * group, (i + 1) * group).
__device__ __forceinline__ uint32_t query_tiles(int i, int group) {
  const int first = i * group / WMMA_DIM;
  const int last = ((i + 1) * group - 1) / WMMA_DIM;
  return ((2u << last) - 1u) & ~((1u << first) - 1u);
}

// Keys of a block that at least one query of the group sees.
__device__ __forceinline__ uint32_t seen_keys(uint32_t mask) {
  mask |= mask >> 16;
  mask |= mask >> 8;
  mask |= mask >> 4;
  return mask & FULL_NIBBLE;
}

// Query i's blocks in tiled bitmap word (w0 + lw): its selected blocks plus its incomplete tail block.
__device__ __forceinline__ uint32_t member_word(const uint32_t *bits, int tile_w, int w0, int i, int lw, int pos) {
  uint32_t m = bits[i * tile_w + lw];
  const int w = w0 + lw;
  const int seen = pos + 1;
  const int tail = seen / RATIO;
  if (seen % RATIO != 0 && tail / WORD_BITS == w) {
    m |= 1u << (tail % WORD_BITS);
  }
  return m;
}

// The blocks of tiled word (w0 + lw) by class: cls[c] for c in [1, CLASSES).
template <int KernelRows>
__device__ __forceinline__ void classify_word(const uint32_t *bits, int tile_w, int w0, int lw, int n_queries,
                                              int pos0, int group,
                                              uint32_t (&cls)[GroupedGeometry<KernelRows>::CLASSES]) {
  constexpr int M_TILES = GroupedGeometry<KernelRows>::M_TILES;
  constexpr int CLASSES = GroupedGeometry<KernelRows>::CLASSES;
  uint32_t tiles[M_TILES] = {};
  for (int i = 0; i < n_queries; ++i) {
    const uint32_t m = member_word(bits, tile_w, w0, i, lw, pos0 + i);
    const uint32_t qt = query_tiles(i, group);
#pragma unroll
    for (int t = 0; t < M_TILES; ++t) {
      if (qt >> t & 1u) {
        tiles[t] |= m;
      }
    }
  }
#pragma unroll
  for (int c = 1; c < CLASSES; ++c) {
    uint32_t sel = FULL_MASK;
#pragma unroll
    for (int t = 0; t < M_TILES; ++t) {
      sel &= (c >> t & 1) ? tiles[t] : ~tiles[t];
    }
    cls[c] = sel;
  }
}

// Token bits of block b in tile [w0, w0 + tile_w) for every query of the group.
__device__ __forceinline__ uint32_t block_mask(const uint32_t *bits, int tile_w, int w0, int b, int n_queries,
                                               int pos0) {
  const int lw = b / WORD_BITS - w0;
  const uint32_t bit = 1u << (b % WORD_BITS);
  uint32_t mask = 0u;
  for (int i = 0; i < n_queries; ++i) {
    const int seen = pos0 + i + 1;
    uint32_t nib = 0u;
    if ((bits[i * tile_w + lw] & bit) != 0u) {
      nib = FULL_NIBBLE;
    } else if (b == seen / RATIO) {
      nib = (1u << (seen % RATIO)) - 1u;
    }
    mask |= nib << (NIBBLE * i);
  }
  return mask;
}

__device__ __forceinline__ void scatter_plan_tile(uint32_t *bits, int tile_w, int w0,
                                                  const int32_t *__restrict__ selected,
                                                  const int32_t *__restrict__ n_selected, int t0, int n_queries,
                                                  int pos0, int topk, int tid) {
  for (int w = tid; w < n_queries * tile_w; w += PLAN_THREADS) {
    bits[w] = 0u;
  }
  __syncthreads();
  const int b_begin = w0 * WORD_BITS;
  const int b_end = (w0 + tile_w) * WORD_BITS;
  for (int i = 0; i < n_queries; ++i) {
    const int t = t0 + i;
    const int complete = (pos0 + i + 1) / RATIO;
    const int hi = min(complete, b_end);
    const int32_t *row = selected + (size_t)t * topk;
    const int n = n_selected[t];
    for (int j = tid; j < n; j += PLAN_THREADS) {
      const int b = row[j];
      if (b >= b_begin && b < hi) {
        atomicOr(&bits[i * tile_w + (b - b_begin) / WORD_BITS], 1u << (b % WORD_BITS));
      }
    }
  }
  __syncthreads();
}

// grid (groups), PLAN_THREADS threads, queries * min(plan_words, PLAN_TILE_WORDS) u32 dynamic SMEM.
// Lists each group's blocks in class order, ascending within a class; token t sits at kv_len - tokens + t.
template <int KernelRows>
__global__ void __launch_bounds__(PLAN_THREADS)
    qsa_grouped_plan_kernel(const int32_t *__restrict__ selected, const int32_t *__restrict__ n_selected,
                            int tokens, int kv_len, int topk, int queries, int group, int stride,
                            int32_t *__restrict__ plan_block, uint32_t *__restrict__ plan_mask,
                            int32_t *__restrict__ plan_count) {
  constexpr int CLASSES = GroupedGeometry<KernelRows>::CLASSES;
  extern __shared__ uint32_t bits[];
  __shared__ int warp_total[PLAN_MAX_TILES][PLAN_WARPS][CLASSES];
  __shared__ int tile_class_base[PLAN_MAX_TILES][CLASSES];
  const int grp = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid % WARP;
  const int warp = tid / WARP;
  const int t0 = grp * queries;
  const int n_queries = min(queries, tokens - t0);
  const int pos0 = kv_len - tokens + t0;
  const int words = plan_words(pos0 + n_queries);
  const int n_tiles = (words + PLAN_TILE_WORDS - 1) / PLAN_TILE_WORDS;

  int before[PLAN_MAX_TILES][CLASSES] = {};
  for (int tile = 0; tile < n_tiles; ++tile) {
    const int w0 = tile * PLAN_TILE_WORDS;
    const int tile_w = min(PLAN_TILE_WORDS, words - w0);
    scatter_plan_tile(bits, tile_w, w0, selected, n_selected, t0, n_queries, pos0, topk, tid);
    // Each thread walks a contiguous run of words, so thread order is block order within a class.
    const int per = (tile_w + PLAN_THREADS - 1) / PLAN_THREADS;
    const int lw_begin = min(tile_w, tid * per);
    const int lw_end = min(tile_w, lw_begin + per);
    int count[CLASSES] = {};
    for (int lw = lw_begin; lw < lw_end; ++lw) {
      uint32_t cls[CLASSES];
      classify_word<KernelRows>(bits, tile_w, w0, lw, n_queries, pos0, group, cls);
#pragma unroll
      for (int c = 1; c < CLASSES; ++c) {
        count[c] += __popc(cls[c]);
      }
    }
#pragma unroll
    for (int c = 1; c < CLASSES; ++c) {
      int v = count[c];
#pragma unroll
      for (int o = 1; o < WARP; o <<= 1) {
        const int up = __shfl_up_sync(FULL_MASK, v, o);
        if (lane >= o) {
          v += up;
        }
      }
      before[tile][c] = v - count[c];
      if (lane == WARP - 1) {
        warp_total[tile][warp][c] = v;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    int base = 0;
    for (int c = 1; c < CLASSES; ++c) {
      for (int tile = 0; tile < n_tiles; ++tile) {
        tile_class_base[tile][c] = base;
        for (int w = 0; w < PLAN_WARPS; ++w) {
          base += warp_total[tile][w][c];
        }
      }
    }
    plan_count[grp] = base;
  }
  __syncthreads();

  int32_t *out_block = plan_block + (size_t)grp * stride;
  uint32_t *out_mask = plan_mask + (size_t)grp * stride;
  // Emit the last tile first because its bitmaps are already resident in bits[].
  for (int tile = n_tiles - 1; tile >= 0; --tile) {
    const int w0 = tile * PLAN_TILE_WORDS;
    const int tile_w = min(PLAN_TILE_WORDS, words - w0);
    if (tile < n_tiles - 1) {
      __syncthreads();
      scatter_plan_tile(bits, tile_w, w0, selected, n_selected, t0, n_queries, pos0, topk, tid);
    }
    int next[CLASSES] = {};
#pragma unroll
    for (int c = 1; c < CLASSES; ++c) {
      next[c] = tile_class_base[tile][c] + before[tile][c];
      for (int w = 0; w < warp; ++w) {
        next[c] += warp_total[tile][w][c];
      }
    }
    const int per = (tile_w + PLAN_THREADS - 1) / PLAN_THREADS;
    const int lw_begin = min(tile_w, tid * per);
    const int lw_end = min(tile_w, lw_begin + per);
    for (int lw = lw_begin; lw < lw_end; ++lw) {
      uint32_t cls[CLASSES];
      classify_word<KernelRows>(bits, tile_w, w0, lw, n_queries, pos0, group, cls);
#pragma unroll
      for (int c = 1; c < CLASSES; ++c) {
        for (uint32_t m = cls[c]; m != 0u; m &= m - 1u) {
          const int b = (w0 + lw) * WORD_BITS + __ffs(static_cast<int>(m)) - 1;
          out_block[next[c]] = b;
          out_mask[next[c]] = block_mask(bits, tile_w, w0, b, n_queries, pos0);
          ++next[c];
        }
      }
    }
  }
}

// The step's 64 key rows of a gathered [kv_len, kv_heads, 256] cache; keys no query sees, as past kv_len, stay zero.
template <int KernelRows = ROWS, bool PACKED_INT8 = false>
__device__ __forceinline__ void load_tile(uint4 (&reg)[GroupedGeometry<KernelRows>::TILE_PER_THREAD], const __half *__restrict__ src,
                                          const int32_t *block, const uint32_t *mask, int kv_heads, int g,
                                          int tid, const int32_t *page_table) {
  constexpr int THREADS = GroupedGeometry<KernelRows>::THREADS;
  constexpr int TILE_PER_THREAD = GroupedGeometry<KernelRows>::TILE_PER_THREAD;
#pragma unroll
  for (int r = 0; r < TILE_PER_THREAD; ++r) {
    const int idx = tid + r * THREADS;
    const int key = idx / ROW_VECS;
    const int j = key / RATIO;
    const int u = key % RATIO;
    reg[r] = make_uint4(0u, 0u, 0u, 0u);
    if (idx < TILE_VECS && (seen_keys(mask[j]) >> u & 1u)) {
      if constexpr (PACKED_INT8) {
        const int token = block[j] * RATIO + u;
        const int page = __ldg(page_table + token / mistralrs_qsa_i8g64::BLOCK_SIZE);
        const uint8_t *packed = mistralrs_qsa_i8g64::row(
            src, static_cast<size_t>(page) * kv_heads + g, token % mistralrs_qsa_i8g64::BLOCK_SIZE);
        reg[r] = mistralrs_qsa_i8g64::load_vec(packed, idx % ROW_VECS * VEC);
      } else {
        const size_t row = (size_t)(block[j] * RATIO + u) * kv_heads + g;
        reg[r] = __ldg(reinterpret_cast<const uint4 *>(src + row * HEAD_DIM) + idx % ROW_VECS);
      }
    }
  }
}

template <int KernelRows = ROWS>
__device__ __forceinline__ void store_tile(__half *dst, const uint4 (&reg)[GroupedGeometry<KernelRows>::TILE_PER_THREAD], int tid) {
  constexpr int THREADS = GroupedGeometry<KernelRows>::THREADS;
  constexpr int TILE_PER_THREAD = GroupedGeometry<KernelRows>::TILE_PER_THREAD;
#pragma unroll
  for (int r = 0; r < TILE_PER_THREAD; ++r) {
    const int idx = tid + r * THREADS;
    if (idx < TILE_VECS) {
      *reinterpret_cast<uint4 *>(dst + (idx / ROW_VECS) * LD_KV + (idx % ROW_VECS) * VEC) = reg[r];
    }
  }
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return (uint32_t)__half_as_ushort(__low2half(h)) | ((uint32_t)__half_as_ushort(__high2half(h)) << 16);
}

// grid (groups, kv_heads), THREADS threads, sizeof(AttnSmem) dynamic shared memory; the next step's K and V load
// into registers while a step computes.
template <int KernelRows = ROWS, bool PACKED_INT8 = false>
__global__ void __launch_bounds__(GroupedGeometry<KernelRows>::THREADS, 1)
    qsa_grouped_attention_kernel(const __half *__restrict__ q, const __half *__restrict__ k,
                                 const __half *__restrict__ v, const int32_t *__restrict__ plan_block,
                                 const uint32_t *__restrict__ plan_mask, const int32_t *__restrict__ plan_count,
                                 int stride, int tokens, int q_heads, int kv_heads, int group, int queries,
                                 float scale_log2, __half *__restrict__ out,
                                 const int32_t *__restrict__ page_table) {
  constexpr int ROWS = KernelRows;
  constexpr int THREADS = GroupedGeometry<KernelRows>::THREADS;
  constexpr int TILE_PER_THREAD = GroupedGeometry<KernelRows>::TILE_PER_THREAD;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  GroupedSmem<KernelRows> &sm = *reinterpret_cast<GroupedSmem<KernelRows> *>(smem_raw);
  const int grp = blockIdx.x;
  const int g = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int t0 = grp * queries;
  const int n_queries = min(queries, tokens - t0);
  const int count = plan_count[grp];
  const int n_steps = (count + STEP_BLOCKS - 1) / STEP_BLOCKS;
  const int32_t *blocks = plan_block + (size_t)grp * stride;
  const uint32_t *masks = plan_mask + (size_t)grp * stride;

  // SM70 accumulator layout: element e is at row row_base + 2 * (e >> 1 & 1), col col_base + (e & 1) + 4 * (e >> 2 & 1)
  const int row_base = (lane & 1) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4;
  const int col_base = ((lane >> 1) & 1) * 2 + ((lane >> 3) & 1) * 8;
  const int m_tile = warp / N_TILES;
  const int n_tile = warp % N_TILES;
  const int r0 = m_tile * WMMA_DIM + row_base;
  const int r1 = r0 + 2;
  // Rows padded past queries * group reuse the last nibble; their output is never written.
  const int shift0 = min(r0 / group, MAX_QUERIES - 1) * NIBBLE;
  const int shift1 = min(r1 / group, MAX_QUERIES - 1) * NIBBLE;
  const int col0 = n_tile * WMMA_DIM + col_base;
  const int blk0 = col0 / RATIO;
  const int key0 = col0 % RATIO;
  uint32_t tile_nibbles = 0u;
  for (int i = 0; i < queries; ++i) {
    if (query_tiles(i, group) >> m_tile & 1u) {
      tile_nibbles |= FULL_NIBBLE << (NIBBLE * i);
    }
  }

  // Row r is query r / group at head g * group + r % group.
  for (int idx = tid; idx < ROWS * ROW_VECS; idx += THREADS) {
    const int r = idx / ROW_VECS;
    const int i = r / group;
    uint4 x = make_uint4(0u, 0u, 0u, 0u);
    if (i < n_queries) {
      const size_t row = (size_t)(t0 + i) * q_heads + g * group + r % group;
      x = __ldg(reinterpret_cast<const uint4 *>(q + row * HEAD_DIM) + idx % ROW_VECS);
    }
    *reinterpret_cast<uint4 *>(sm.u.step.q + r * LD_Q + (idx % ROW_VECS) * VEC) = x;
  }
  // Lanes below STEP_BLOCKS stage plan entries: slot s % SLOTS holds step s, registers hold the step after it.
  int32_t next_block = 0;
  uint32_t next_mask = 0u;
  if (tid < STEP_BLOCKS) {
    sm.block[0][tid] = tid < count ? blocks[tid] : 0;
    sm.mask[0][tid] = tid < count ? masks[tid] : 0u;
    const int e = STEP_BLOCKS + tid;
    next_block = e < count ? blocks[e] : 0;
    next_mask = e < count ? masks[e] : 0u;
  }
  __syncthreads();
  uint4 kreg[TILE_PER_THREAD];
  uint4 vreg[TILE_PER_THREAD];
  load_tile<KernelRows, PACKED_INT8>(kreg, k, sm.block[0], sm.mask[0], kv_heads, g, tid, page_table);
  load_tile<KernelRows, PACKED_INT8>(vreg, v, sm.block[0], sm.mask[0], kv_heads, g, tid, page_table);

  FragC acc_o[D_TILES_PER_WARP];
#pragma unroll
  for (int i = 0; i < D_TILES_PER_WARP; ++i) {
    fill_fragment(acc_o[i], 0.0f);
  }
  // Running max (log2 units) and this lane's share of the running sum, for rows r0 and r1.
  float max0 = NEG_SENTINEL;
  float max1 = NEG_SENTINEL;
  float sum0 = 0.0f;
  float sum1 = 0.0f;

  for (int s = 0; s < n_steps; ++s) {
    const int slot = s % SLOTS;
    const int next_slot = slot ^ 1;
    const bool more = s + 1 < n_steps;
    store_tile<KernelRows>(sm.u.step.kv, kreg, tid);
    if (tid < STEP_BLOCKS) {
      sm.block[next_slot][tid] = next_block;
      sm.mask[next_slot][tid] = next_mask;
      const int e = (s + 2) * STEP_BLOCKS + tid;
      next_block = e < count ? blocks[e] : 0;
      next_mask = e < count ? masks[e] : 0u;
    }
    __syncthreads();
    if (more) {
      load_tile<KernelRows, PACKED_INT8>(kreg, k, sm.block[next_slot], sm.mask[next_slot], kv_heads, g, tid, page_table);
    }
    uint32_t any = 0u;
#pragma unroll
    for (int j = 0; j < STEP_BLOCKS; ++j) {
      any |= sm.mask[slot][j];
    }
    // Uniform per warp: a step whose blocks no query of this m-tile sees leaves its rows untouched.
    const bool active = (any & tile_nibbles) != 0u;
    float sv[ACC_ELEMS] = {};
    uint32_t vis = 0u;
    if (active) {
      FragC acc;
      fill_fragment(acc, 0.0f);
      const __half *qa = sm.u.step.q + m_tile * WMMA_DIM * LD_Q;
      const __half *kb = sm.u.step.kv + n_tile * WMMA_DIM * LD_KV;
#pragma unroll
      for (int kk = 0; kk < HEAD_DIM; kk += WMMA_DIM) {
        FragA fa;
        FragBT fb;
        load_matrix_sync(fa, qa + kk, LD_Q);
        load_matrix_sync(fb, kb + kk, LD_KV);
        mma_sync(acc, fa, fb, acc);
      }
      const uint32_t mask_lo = sm.mask[slot][blk0];
      const uint32_t mask_hi = sm.mask[slot][blk0 + 1];
#pragma unroll
      for (int e = 0; e < ACC_ELEMS; ++e) {
        const uint32_t m = (e & 4) ? mask_hi : mask_lo;
        const bool seen = (m >> (((e & 2) ? shift1 : shift0) + key0 + (e & 1))) & 1u;
        sv[e] = seen ? acc.x[e] * scale_log2 : NEG_SENTINEL;
        vis |= (uint32_t)seen << e;
      }
      float mx0 = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5]));
      float mx1 = fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7]));
      // lanes sharing a row differ only in bits 1 and 3
      mx0 = fmaxf(mx0, __shfl_xor_sync(FULL_MASK, mx0, 2));
      mx0 = fmaxf(mx0, __shfl_xor_sync(FULL_MASK, mx0, 8));
      mx1 = fmaxf(mx1, __shfl_xor_sync(FULL_MASK, mx1, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(FULL_MASK, mx1, 8));
      if (col_base == 0) {
        sm.max_part[n_tile][r0] = mx0;
        sm.max_part[n_tile][r1] = mx1;
      }
    }
    __syncthreads();
    store_tile<KernelRows>(sm.u.step.kv, vreg, tid);
    if (more) {
      load_tile<KernelRows, PACKED_INT8>(vreg, v, sm.block[next_slot], sm.mask[next_slot], kv_heads, g, tid, page_table);
    }
    float scale0 = 1.0f;
    float scale1 = 1.0f;
    if (active) {
      float tile0 = sm.max_part[0][r0];
      float tile1 = sm.max_part[0][r1];
#pragma unroll
      for (int n = 1; n < N_TILES; ++n) {
        tile0 = fmaxf(tile0, sm.max_part[n][r0]);
        tile1 = fmaxf(tile1, sm.max_part[n][r1]);
      }
      const float new0 = fmaxf(max0, tile0);
      const float new1 = fmaxf(max1, tile1);
      scale0 = exp2f(max0 - new0);
      scale1 = exp2f(max1 - new1);
      max0 = new0;
      max1 = new1;
      float pr[ACC_ELEMS];
#pragma unroll
      for (int e = 0; e < ACC_ELEMS; ++e) {
        pr[e] = (vis >> e & 1u) ? exp2f(sv[e] - ((e & 2) ? new1 : new0)) : 0.0f;
      }
      const __half2 p01 = __floats2half2_rn(pr[0], pr[1]);
      const __half2 p23 = __floats2half2_rn(pr[2], pr[3]);
      const __half2 p45 = __floats2half2_rn(pr[4], pr[5]);
      const __half2 p67 = __floats2half2_rn(pr[6], pr[7]);
      // the denominator sums the f16 weights PV multiplies
      const float2 f01 = __half22float2(p01);
      const float2 f23 = __half22float2(p23);
      const float2 f45 = __half22float2(p45);
      const float2 f67 = __half22float2(p67);
      sum0 = sum0 * scale0 + ((f01.x + f01.y) + (f45.x + f45.y));
      sum1 = sum1 * scale1 + ((f23.x + f23.y) + (f67.x + f67.y));
      __half *prow0 = sm.u.step.p + r0 * LD_P + col0;
      __half *prow1 = sm.u.step.p + r1 * LD_P + col0;
      *reinterpret_cast<__half2 *>(prow0) = p01;
      *reinterpret_cast<__half2 *>(prow0 + 4) = p45;
      *reinterpret_cast<__half2 *>(prow1) = p23;
      *reinterpret_cast<__half2 *>(prow1 + 4) = p67;
    }
    __syncthreads();
    if (active) {
#pragma unroll
      for (int i = 0; i < D_TILES_PER_WARP; ++i) {
#pragma unroll
        for (int e = 0; e < ACC_ELEMS; ++e) {
          acc_o[i].x[e] *= (e & 2) ? scale1 : scale0;
        }
      }
      const __half *pa = sm.u.step.p + m_tile * WMMA_DIM * LD_P;
      const __half *vb = sm.u.step.kv + n_tile * D_TILES_PER_WARP * WMMA_DIM;
#pragma unroll
      for (int kk = 0; kk < BLOCK_N; kk += WMMA_DIM) {
        FragA fa;
        load_matrix_sync(fa, pa + kk, LD_P);
#pragma unroll
        for (int i = 0; i < D_TILES_PER_WARP; ++i) {
          FragB fb;
          load_matrix_sync(fb, vb + kk * LD_KV + i * WMMA_DIM, LD_KV);
          mma_sync(acc_o[i], fa, fb, acc_o[i]);
        }
      }
    }
    __syncthreads();
  }

  // lanes sharing a row hold disjoint columns of its sum
  sum0 += __shfl_xor_sync(FULL_MASK, sum0, 2);
  sum0 += __shfl_xor_sync(FULL_MASK, sum0, 8);
  sum1 += __shfl_xor_sync(FULL_MASK, sum1, 2);
  sum1 += __shfl_xor_sync(FULL_MASK, sum1, 8);
  if (col_base == 0) {
    sm.sum_part[n_tile][r0] = sum0;
    sm.sum_part[n_tile][r1] = sum1;
  }
#pragma unroll
  for (int i = 0; i < D_TILES_PER_WARP; ++i) {
    store_matrix_sync(sm.u.o + m_tile * WMMA_DIM * LD_O + (n_tile * D_TILES_PER_WARP + i) * WMMA_DIM, acc_o[i],
                      LD_O, mem_row_major);
  }
  __syncthreads();
  if (tid < ROWS) {
    float total = 0.0f;
#pragma unroll
    for (int n = 0; n < N_TILES; ++n) {
      total += sm.sum_part[n][tid];
    }
    sm.row_inv[tid] = total > 0.0f ? 1.0f / total : 0.0f;
  }
  __syncthreads();
  for (int idx = tid; idx < ROWS * ROW_VECS; idx += THREADS) {
    const int r = idx / ROW_VECS;
    const int i = r / group;
    if (i >= n_queries) {
      continue;
    }
    const int c = idx % ROW_VECS;
    const float inv = sm.row_inv[r];
    const float *src = sm.u.o + r * LD_O + c * VEC;
    const uint4 packed = make_uint4(pack_half2(src[0] * inv, src[1] * inv), pack_half2(src[2] * inv, src[3] * inv),
                                    pack_half2(src[4] * inv, src[5] * inv), pack_half2(src[6] * inv, src[7] * inv));
    const size_t row = (size_t)(t0 + i) * q_heads + g * group + r % group;
    *reinterpret_cast<uint4 *>(out + row * HEAD_DIM + c * VEC) = packed;
  }
}

// grid (kv_len * kv_heads * ROW_VECS / DEQUANT_THREADS), one 8-dim vector of K and of V per thread, into the dense
// [kv_len, kv_heads, 256] rows the f16 kernel reads; load_vec is the packed kernel's decode, so both see equal keys.
__global__ void __launch_bounds__(DEQUANT_THREADS)
    qsa_i8g64_dequant_kernel(const void *__restrict__ k, const void *__restrict__ v,
                             const int32_t *__restrict__ page_table, int kv_len, int kv_heads,
                             __half *__restrict__ k_out, __half *__restrict__ v_out) {
  const size_t idx = (size_t)blockIdx.x * DEQUANT_THREADS + threadIdx.x;
  if (idx >= (size_t)kv_len * kv_heads * ROW_VECS) {
    return;
  }
  const size_t out_row = idx / ROW_VECS;
  const int vec = idx % ROW_VECS;
  const int token = static_cast<int>(out_row / kv_heads);
  const int g = static_cast<int>(out_row % kv_heads);
  const int page = __ldg(page_table + token / mistralrs_qsa_i8g64::BLOCK_SIZE);
  const size_t head = static_cast<size_t>(page) * kv_heads + g;
  const int slot = token % mistralrs_qsa_i8g64::BLOCK_SIZE;
  reinterpret_cast<uint4 *>(k_out + out_row * HEAD_DIM)[vec] =
      mistralrs_qsa_i8g64::load_vec(mistralrs_qsa_i8g64::row(k, head, slot), vec * VEC);
  reinterpret_cast<uint4 *>(v_out + out_row * HEAD_DIM)[vec] =
      mistralrs_qsa_i8g64::load_vec(mistralrs_qsa_i8g64::row(v, head, slot), vec * VEC);
}

struct PlanDispatch {
  const int32_t *selected;
  const int32_t *n_selected;
  int tokens;
  int kv_len;
  int topk;
  int group;
  int queries;
  int32_t *plan_block;
  uint32_t *plan_mask;
  int32_t *plan_count;
  int stride;
  cudaStream_t stream;
};

template <int KernelRows> cudaError_t launch_plan(const PlanDispatch &args) {
  const int words = plan_words(args.kv_len);
  const int tile_words = words < PLAN_TILE_WORDS ? words : PLAN_TILE_WORDS;
  const size_t smem = (size_t)args.queries * tile_words * sizeof(uint32_t);
  const cudaError_t err = cudaFuncSetAttribute(qsa_grouped_plan_kernel<KernelRows>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (err != cudaSuccess) {
    return err;
  }
  qsa_grouped_plan_kernel<KernelRows><<<(args.tokens + args.queries - 1) / args.queries, PLAN_THREADS, smem,
                                       args.stream>>>(args.selected, args.n_selected, args.tokens, args.kv_len,
                                                      args.topk, args.queries, args.group, args.stride,
                                                      args.plan_block, args.plan_mask, args.plan_count);
  return cudaGetLastError();
}

struct AttentionDispatch {
  const __half *q;
  const __half *k;
  const __half *v;
  const int32_t *plan_block;
  const uint32_t *plan_mask;
  const int32_t *plan_count;
  int stride;
  int tokens;
  int q_heads;
  int kv_heads;
  int group;
  int queries;
  float scale;
  __half *out;
  cudaStream_t stream;
  const int32_t *page_table;
};

template <int KernelRows, bool PACKED_INT8 = false> cudaError_t launch_attention(const AttentionDispatch &args) {
  const cudaError_t err = cudaFuncSetAttribute(qsa_grouped_attention_kernel<KernelRows, PACKED_INT8>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               (int)sizeof(GroupedSmem<KernelRows>));
  if (err != cudaSuccess) {
    return err;
  }
  const dim3 grid((args.tokens + args.queries - 1) / args.queries, args.kv_heads);
  qsa_grouped_attention_kernel<KernelRows, PACKED_INT8>
      <<<grid, GroupedGeometry<KernelRows>::THREADS, sizeof(GroupedSmem<KernelRows>), args.stream>>>(
          args.q, args.k, args.v, args.plan_block, args.plan_mask, args.plan_count, args.stride, args.tokens,
          args.q_heads, args.kv_heads, args.group, args.queries, args.scale * LOG2E, args.out, args.page_table);
  return cudaGetLastError();
}

}  // namespace

extern "C" int32_t mistralrs_v100_qsa_grouped_queries(int32_t group) { return queries_per_cta(group); }

extern "C" int32_t mistralrs_v100_qsa_grouped_rows(int32_t group, int32_t queries) {
  return rows_for_queries(group, queries);
}

extern "C" bool mistralrs_v100_qsa_grouped_supported_with_queries(int32_t ratio, int32_t head_dim,
                                                                  int32_t kv_len, int32_t group,
                                                                  int32_t queries) {
  return ratio == RATIO && head_dim == HEAD_DIM && kv_len >= 1 && rows_for_queries(group, queries) > 0 &&
         plan_words(kv_len) <= PLAN_MAX_WORDS;
}

extern "C" bool mistralrs_v100_qsa_grouped_supported(int32_t ratio, int32_t head_dim, int32_t kv_len,
                                                     int32_t group) {
  return mistralrs_v100_qsa_grouped_supported_with_queries(ratio, head_dim, kv_len, group, queries_per_cta(group));
}

extern "C" int32_t mistralrs_v100_qsa_grouped_plan_stride_with_queries(int32_t topk, int32_t queries) {
  const int entries = queries * (topk + 1);
  return (entries + STEP_BLOCKS - 1) / STEP_BLOCKS * STEP_BLOCKS;
}

extern "C" int32_t mistralrs_v100_qsa_grouped_plan_stride(int32_t topk, int32_t group) {
  return mistralrs_v100_qsa_grouped_plan_stride_with_queries(topk, queries_per_cta(group));
}

extern "C" int32_t mistralrs_v100_qsa_grouped_plan_with_queries(
    const int32_t *selected, const int32_t *n_selected, int32_t tokens, int32_t kv_len, int32_t topk,
    int32_t group, int32_t queries, int32_t *plan_block, uint32_t *plan_mask, int32_t *plan_count,
    int32_t stride, int64_t stream) {
  const int rows = rows_for_queries(group, queries);
  if (rows == 0 || tokens < 0 || kv_len < tokens || topk < 1 ||
      stride < mistralrs_v100_qsa_grouped_plan_stride_with_queries(topk, queries)) {
    return cudaErrorInvalidValue;
  }
  if (tokens == 0) {
    return cudaSuccess;
  }
  if (plan_words(kv_len) > PLAN_MAX_WORDS) {
    return cudaErrorInvalidValue;
  }
  const PlanDispatch args = {selected, n_selected, tokens, kv_len, topk, group, queries,
                             plan_block, plan_mask, plan_count, stride, (cudaStream_t)stream};
  switch (rows) {
  case WMMA_DIM:
    return launch_plan<WMMA_DIM>(args);
  case WMMA_DIM * 2:
    return launch_plan<WMMA_DIM * 2>(args);
  default:
    return launch_plan<ROWS>(args);
  }
}

extern "C" int32_t mistralrs_v100_qsa_grouped_plan(const int32_t *selected, const int32_t *n_selected,
                                                   int32_t tokens, int32_t kv_len, int32_t topk, int32_t group,
                                                   int32_t *plan_block, uint32_t *plan_mask, int32_t *plan_count,
                                                   int32_t stride, int64_t stream) {
  return mistralrs_v100_qsa_grouped_plan_with_queries(selected, n_selected, tokens, kv_len, topk, group,
                                                       queries_per_cta(group), plan_block, plan_mask,
                                                       plan_count, stride, stream);
}

extern "C" int32_t mistralrs_v100_qsa_grouped_attention_with_queries(
    const void *q, const void *k, const void *v, const int32_t *plan_block, const uint32_t *plan_mask,
    const int32_t *plan_count, int32_t stride, int32_t tokens, int32_t q_heads, int32_t kv_heads,
    int32_t queries, float scale, void *out, int64_t stream) {
  if (kv_heads < 1 || q_heads % kv_heads != 0) {
    return cudaErrorInvalidValue;
  }
  const int group = q_heads / kv_heads;
  const int rows = rows_for_queries(group, queries);
  if (rows == 0 || tokens < 0) {
    return cudaErrorInvalidValue;
  }
  if (tokens == 0) {
    return cudaSuccess;
  }
  const AttentionDispatch args = {static_cast<const __half *>(q), static_cast<const __half *>(k),
                                  static_cast<const __half *>(v), plan_block, plan_mask, plan_count,
                                  stride, tokens, q_heads, kv_heads, group, queries, scale,
                                  static_cast<__half *>(out), (cudaStream_t)stream, nullptr};
  switch (rows) {
  case WMMA_DIM:
    return launch_attention<WMMA_DIM>(args);
  case WMMA_DIM * 2:
    return launch_attention<WMMA_DIM * 2>(args);
  default:
    return launch_attention<ROWS>(args);
  }
}

extern "C" int32_t mistralrs_v100_qsa_grouped_attention(const void *q, const void *k, const void *v,
                                                        const int32_t *plan_block, const uint32_t *plan_mask,
                                                        const int32_t *plan_count, int32_t stride, int32_t tokens,
                                                        int32_t q_heads, int32_t kv_heads, float scale, void *out,
                                                        int64_t stream) {
  const int queries = kv_heads > 0 ? queries_per_cta(q_heads / kv_heads) : 0;
  return mistralrs_v100_qsa_grouped_attention_with_queries(q, k, v, plan_block, plan_mask, plan_count, stride,
                                                           tokens, q_heads, kv_heads, queries, scale, out, stream);
}

extern "C" int32_t mistralrs_v100_qsa_i8g64_dequant(const void *k, const void *v, const int32_t *page_table,
                                                    int32_t kv_len, int32_t kv_heads, void *k_out, void *v_out,
                                                    int64_t stream) {
  if (kv_len < 1 || kv_heads < 1 || page_table == nullptr) {
    return cudaErrorInvalidValue;
  }
  const size_t vectors = (size_t)kv_len * kv_heads * ROW_VECS;
  const unsigned int blocks = (unsigned int)((vectors + DEQUANT_THREADS - 1) / DEQUANT_THREADS);
  qsa_i8g64_dequant_kernel<<<blocks, DEQUANT_THREADS, 0, (cudaStream_t)stream>>>(
      k, v, page_table, kv_len, kv_heads, static_cast<__half *>(k_out), static_cast<__half *>(v_out));
  return cudaGetLastError();
}

struct MistralrsQsaGroupedInt8Params {
  const void *q;
  const void *k;
  const void *v;
  const int32_t *page_table;
  const int32_t *plan_block;
  const uint32_t *plan_mask;
  const int32_t *plan_count;
  int32_t stride;
  int32_t tokens;
  int32_t q_heads;
  int32_t kv_heads;
  int32_t queries;
  float scale;
  void *out;
};
constexpr size_t GROUPED_INT8_PARAMS_BYTES = 88;
static_assert(sizeof(MistralrsQsaGroupedInt8Params) == GROUPED_INT8_PARAMS_BYTES, "grouped I8G64 launch ABI");

extern "C" int32_t mistralrs_v100_qsa_grouped_attention_int8(
    const MistralrsQsaGroupedInt8Params *p, int64_t stream) {
  if (p->kv_heads < 1 || p->q_heads % p->kv_heads != 0 || p->page_table == nullptr) {
    return cudaErrorInvalidValue;
  }
  const int group = p->q_heads / p->kv_heads;
  const int rows = rows_for_queries(group, p->queries);
  if (rows == 0 || p->tokens < 1) {
    return cudaErrorInvalidValue;
  }
  const AttentionDispatch args = {static_cast<const __half *>(p->q), static_cast<const __half *>(p->k),
                                  static_cast<const __half *>(p->v), p->plan_block, p->plan_mask, p->plan_count,
                                  p->stride, p->tokens, p->q_heads, p->kv_heads, group, p->queries, p->scale,
                                  static_cast<__half *>(p->out), (cudaStream_t)stream, p->page_table};
  switch (rows) {
  case WMMA_DIM:
    return launch_attention<WMMA_DIM, true>(args);
  case WMMA_DIM * 2:
    return launch_attention<WMMA_DIM * 2, true>(args);
  default:
    return launch_attention<ROWS, true>(args);
  }
}

struct MistralrsQsaVerifyTcParams {
  const void *q;
  const void *k_cache;
  const void *v_cache;
  const int32_t *selected;
  const int32_t *n_selected;
  const int32_t *block_tables;
  const uint32_t *kv_lens;
  uint2 *union_desc;
  uint32_t *union_mask;
  int32_t *union_count;
  float *part_acc;
  float *part_ml;
  void *out;
  const void *gate;
  int64_t gate_row_stride;
  int64_t gate_head_stride;
  int32_t n_seqs;
  int32_t q_len;
  int32_t topk;
  int32_t max_pages_per_seq;
  int32_t block_size;
  int32_t union_stride;
  int32_t q_heads;
  int32_t kv_heads;
  int32_t splits;
  int32_t packed_int8;
  int32_t flashinfer_layout;
  int32_t q_is_bhtd;
  float scale;
  int32_t pad;
};
constexpr size_t VERIFY_TC_PARAMS_BYTES = 184;
static_assert(sizeof(MistralrsQsaVerifyTcParams) == VERIFY_TC_PARAMS_BYTES, "verify TC launch ABI");

namespace verify_tc {

constexpr int VERIFY_PLAN_THREADS = 256;
constexpr int VERIFY_PLAN_WARPS = VERIFY_PLAN_THREADS / WARP;
// 8192 bitmap words cover 262144 blocks (1M keys), tiled in 4096-word passes inside 48 KiB static SMEM.
constexpr int VERIFY_MAX_WORDS = 8192;
constexpr int VERIFY_TILE_WORDS = 4096;
constexpr int VERIFY_SMEM_MASKS = 4104;
static_assert(VERIFY_MAX_WORDS % VERIFY_TILE_WORDS == 0, "verify word limit splits into equal tiles");
static_assert((size_t)VERIFY_TILE_WORDS * (sizeof(uint32_t) + sizeof(uint16_t)) +
                  (size_t)VERIFY_SMEM_MASKS * sizeof(uint32_t) +
                  (size_t)(VERIFY_PLAN_WARPS + 1) * sizeof(int) <=
                  48 * 1024,
              "verify plan static smem fits 48 KiB");

constexpr int VERIFY_WARPS_4 = 4;
constexpr int VERIFY_WARPS_6 = 6;
constexpr int VERIFY_WARPS_8 = 8;
constexpr int VERIFY_KV_LOAD_THREADS = VERIFY_WARPS_4 * WARP;
constexpr int VERIFY_ROWS_PER_WARP = 8;
constexpr int VERIFY_EPILOGUE_ROWS = 16;

constexpr int verify_warps_for(int q_len, int group) {
  const int total = q_len * group;
  if (total <= VERIFY_WARPS_4 * VERIFY_ROWS_PER_WARP) {
    return VERIFY_WARPS_4;
  }
  if (total <= VERIFY_WARPS_6 * VERIFY_ROWS_PER_WARP) {
    return VERIFY_WARPS_6;
  }
  return VERIFY_WARPS_8;
}
constexpr int VERIFY_STEP_KEYS = 8;
constexpr int VERIFY_VT_STRIDE = VERIFY_STEP_KEYS;
constexpr int VERIFY_QP_DIMS = 64;
constexpr int VERIFY_QP_TILES = VERIFY_QP_DIMS / 8;
constexpr int VERIFY_K_SPLIT = 8;
constexpr int VERIFY_MAX_SPLITS = 64;
constexpr int VERIFY_TARGET_CTAS = 240;
constexpr int VERIFY_FUSED_MAX_SPLITS = 16;
constexpr int VERIFY_FUSED_MAX_CTAS = 80;
constexpr int VERIFY_FUSED_MAX_GROUPS = VERIFY_FUSED_MAX_CTAS / 2;
constexpr int VERIFY_FUSED_BARRIER_STRIDE = 32;
constexpr int VERIFY_FUSED_SINGLE_SPLIT_PAIRS = 16;
constexpr int VERIFY_FUSED_MAX_DEVICES = 16;
constexpr int VERIFY_FUSED_MAX_STREAM_SLOTS = 16;
constexpr int VERIFY_REDUCE_DIMS = 32;
constexpr int VERIFY_REDUCE_LANES = 8;
constexpr int VERIFY_REDUCE_THREADS = VERIFY_REDUCE_DIMS * VERIFY_REDUCE_LANES;
static_assert(VERIFY_MAX_SPLITS <= 2 * WARP, "verify reduce warp 0 covers all splits in two loads");

struct VerifyBarrierEntry {
  cudaStream_t stream;
  uint32_t *buf;
  bool used;
};

struct VerifyBarrierPool {
  std::mutex mu;
  VerifyBarrierEntry entries[VERIFY_FUSED_MAX_DEVICES][VERIFY_FUSED_MAX_STREAM_SLOTS];
};

VerifyBarrierPool &verify_fused_barrier_pool() {
  static VerifyBarrierPool pool{};
  return pool;
}

uint32_t *get_verify_fused_barrier(cudaStream_t s) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= VERIFY_FUSED_MAX_DEVICES) {
    return nullptr;
  }
  VerifyBarrierPool &pool = verify_fused_barrier_pool();
  std::lock_guard<std::mutex> lock(pool.mu);
  int free_slot = -1;
  for (int i = 0; i < VERIFY_FUSED_MAX_STREAM_SLOTS; ++i) {
    if (pool.entries[dev][i].used && pool.entries[dev][i].stream == s) {
      return pool.entries[dev][i].buf;
    }
    if (!pool.entries[dev][i].used && free_slot < 0) {
      free_slot = i;
    }
  }
  if (free_slot < 0) {
    return nullptr;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    return nullptr;
  }
  uint32_t *buf = nullptr;
  const size_t bytes =
      static_cast<size_t>(VERIFY_FUSED_MAX_GROUPS) * VERIFY_FUSED_BARRIER_STRIDE * sizeof(uint32_t);
  if (cudaMalloc(reinterpret_cast<void **>(&buf), bytes) != cudaSuccess) {
    return nullptr;
  }
  if (cudaMemset(buf, 0, bytes) != cudaSuccess) {
    cudaFree(buf);
    return nullptr;
  }
  pool.entries[dev][free_slot] = VerifyBarrierEntry{s, buf, true};
  return buf;
}

__device__ __forceinline__ uint32_t vtc_ld_acquire_gpu_u32(const uint32_t *addr) {
  uint32_t val;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
  return val;
}

__device__ __forceinline__ void vtc_st_release_gpu_u32(uint32_t *addr, uint32_t val) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" : : "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t vtc_atom_add_acq_rel_gpu_u32(uint32_t *addr, uint32_t val) {
  uint32_t old;
  asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(addr), "r"(val)
               : "memory");
  return old;
}

__device__ __forceinline__ float vtc_ld_cg_f32(const float *addr) {
  float val;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(addr));
  return val;
}

__device__ __forceinline__ float2 vtc_ld_cg_f32x2(const float2 *addr) {
  float2 val;
  asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(val.x), "=f"(val.y) : "l"(addr));
  return val;
}

__device__ __forceinline__ void vtc_st_cg_f32(float *addr, float val) {
  asm volatile("st.global.cg.f32 [%0], %1;" : : "l"(addr), "f"(val));
}

__device__ __forceinline__ int verify_fused_active_splits(int splits, int n_union) {
  const int n_pairs = (n_union + 1) >> 1;
  if (splits <= 1 || n_pairs <= VERIFY_FUSED_SINGLE_SPLIT_PAIRS) {
    return 1;
  }
  int active = (n_pairs + 3) >> 2;
  if (active > splits) {
    active = splits;
  }
  return active < 1 ? 1 : active;
}

__device__ __forceinline__ int verify_active_splits(int splits, int n_union) {
  const int n_pairs = (n_union + 1) >> 1;
  int active = (n_pairs < splits) ? n_pairs : splits;
  return (active < 1) ? 1 : active;
}

__device__ __forceinline__ uint2 dense_block_desc(const int32_t *seq_pages, int max_pages_per_seq,
                                                  int block_size, int kv_len, int blk) {
  const int key0 = blk * RATIO;
  const int page_idx = key0 / block_size;
  const int off = key0 - page_idx * block_size;
  const int phys_page = (page_idx < max_pages_per_seq) ? __ldg(seq_pages + page_idx) : 0;
  int live = kv_len - key0;
  if (live > RATIO) {
    live = RATIO;
  } else if (live < 0) {
    live = 0;
  }
  return make_uint2(static_cast<uint32_t>(phys_page), static_cast<uint32_t>((off << 4) | live));
}

__device__ __forceinline__ uint32_t dense_pair_vis(int kv_len, int q_len, int qi, int u, bool has1) {
  const int pos = kv_len - q_len + qi;
  if (pos < 0) {
    return 0u;
  }
  const int vis0 = pos + 1 - u * RATIO;
  const uint32_t lo = (vis0 >= RATIO) ? FULL_NIBBLE : (vis0 > 0 ? ((1u << vis0) - 1u) : 0u);
  uint32_t hi = 0u;
  if (has1) {
    const int vis1 = vis0 - RATIO;
    hi = (vis1 >= RATIO) ? FULL_NIBBLE : (vis1 > 0 ? ((1u << vis1) - 1u) : 0u);
  }
  return lo | (hi << 4);
}

// Bit-exact match to qsa_gate_mul_kernel: round y and sigmoid(gate) to f16 before half multiply.
__device__ __forceinline__ __half apply_optional_gate(float y_f32, const __half *gate,
                                                      int64_t gate_row_stride,
                                                      int64_t gate_head_stride, size_t row,
                                                      int q_heads, int d) {
  const __half yh = __float2half_rn(y_f32);
  if (gate == nullptr) {
    return yh;
  }
  const size_t token = row / static_cast<size_t>(q_heads);
  const size_t head = row - token * static_cast<size_t>(q_heads);
  const float gf = __half2float(__ldg(gate + static_cast<int64_t>(token) * gate_row_stride +
                                      static_cast<int64_t>(head) * gate_head_stride + d));
  const __half gh = __float2half_rn(1.0f / (1.0f + expf(-gf)));
  return __hmul(yh, gh);
}

__device__ __forceinline__ void mma_m8n8k4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0,
                                           uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, "
      "{%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  __trap();
#endif
}

__device__ __forceinline__ int tc_slot(int lane) { return (lane & 3) + 4 * (lane >> 4); }
__device__ __forceinline__ int tc_acc_row(int lane, int i) {
  return (lane & 1) + (i & 2) + 4 * (lane >> 4);
}
__device__ __forceinline__ int tc_acc_col(int lane, int i) {
  return ((lane >> 1) & 1) * 2 + (i & 1) + ((i >> 2) & 1) * 4;
}

// Builds per-sequence sorted union of selected 4-key blocks and incomplete tails with 4-bit query masks.
__global__ void __launch_bounds__(VERIFY_PLAN_THREADS)
    qsa_verify_plan_kernel(const int32_t *__restrict__ selected,
                           const int32_t *__restrict__ n_selected,
                           const int32_t *__restrict__ block_tables,
                           const uint32_t *__restrict__ kv_lens,
                           uint2 *__restrict__ union_desc,
                           uint32_t *__restrict__ union_mask,
                           int32_t *__restrict__ union_count,
                           int n_seqs,
                           int q_len,
                           int topk,
                           int max_pages_per_seq,
                           int block_size,
                           int union_stride) {
  __shared__ uint32_t sh_present[VERIFY_TILE_WORDS];
  __shared__ uint16_t sh_prefix[VERIFY_TILE_WORDS];
  __shared__ uint32_t sh_masks[VERIFY_SMEM_MASKS];
  __shared__ int sh_warp_tot[VERIFY_PLAN_WARPS];
  __shared__ int sh_running;

  const int seq = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (seq >= n_seqs) {
    return;
  }

  const int kv_len = static_cast<int>(kv_lens[seq]);
  if (kv_len <= 0) {
    if (tid == 0) {
      union_count[seq] = 0;
    }
    return;
  }

  const int seq_blocks = (kv_len + RATIO - 1) / RATIO;
  const int32_t *seq_pages = block_tables + static_cast<size_t>(seq) * max_pages_per_seq;
  uint2 *seq_desc = union_desc + static_cast<size_t>(seq) * union_stride;
  uint32_t *seq_mask = union_mask + static_cast<size_t>(seq) * union_stride;

  // Short contexts where every query keeps all complete blocks skip the bitmap scan.
  bool dense_fast = (selected == nullptr || n_selected == nullptr);
  if (!dense_fast && (kv_len / RATIO) <= topk && seq_blocks <= union_stride) {
    dense_fast = true;
    for (int qi = 0; qi < q_len; ++qi) {
      const int pos = kv_len - q_len + qi;
      if (pos >= 0 && n_selected[seq * q_len + qi] != (pos + 1) / RATIO) {
        dense_fast = false;
        break;
      }
    }
  }
  if (dense_fast) {
    const int u_count = min(seq_blocks, union_stride);
    for (int blk = tid; blk < u_count; blk += VERIFY_PLAN_THREADS) {
      seq_desc[blk] = dense_block_desc(seq_pages, max_pages_per_seq, block_size, kv_len, blk);
      const int key0 = blk * RATIO;
      uint32_t m = 0u;
      for (int qi = 0; qi < q_len; ++qi) {
        const int pos = kv_len - q_len + qi;
        if (pos >= 0) {
          const int vis = pos + 1 - key0;
          if (vis >= RATIO) {
            m |= FULL_NIBBLE << (NIBBLE * qi);
          } else if (vis > 0) {
            m |= ((1u << vis) - 1u) << (NIBBLE * qi);
          }
        }
      }
      seq_mask[blk] = m;
    }
    if (tid == 0) {
      union_count[seq] = u_count;
    }
    return;
  }

  int n_words = (seq_blocks + WORD_BITS - 1) / WORD_BITS;
  if (n_words > VERIFY_MAX_WORDS) {
    n_words = VERIFY_MAX_WORDS;
  }

  int tile_u_base = 0;

  for (int w0 = 0; w0 < n_words && tile_u_base < union_stride; w0 += VERIFY_TILE_WORDS) {
    const int tile_w = min(VERIFY_TILE_WORDS, n_words - w0);
    const int b_begin = w0 << 5;
    const int b_end = (w0 + tile_w) << 5;

    for (int lw = tid; lw < tile_w; lw += VERIFY_PLAN_THREADS) {
      sh_present[lw] = 0u;
    }
    if (tid == 0) {
      sh_running = 0;
    }
    __syncthreads();

    for (int qi = 0; qi < q_len; ++qi) {
      const int pos = kv_len - q_len + qi;
      if (pos < 0) {
        continue;
      }
      const int t = seq * q_len + qi;
      const int n_sel = n_selected[t];
      const int max_complete = (pos + 1) / RATIO;
      const int hi = min(max_complete, b_end);
      const int32_t *sel_row = selected + static_cast<size_t>(t) * topk;
      for (int i = tid; i < n_sel; i += VERIFY_PLAN_THREADS) {
        const int blk = sel_row[i];
        if (blk >= b_begin && blk < hi) {
          atomicOr(&sh_present[(blk >> 5) - w0], 1u << (blk & 31));
        }
      }
      if (tid == 0) {
        const int rem = (pos + 1) & 3;
        if (rem > 0) {
          const int tblk = (pos + 1) >> 2;
          if (tblk >= b_begin && tblk < b_end) {
            atomicOr(&sh_present[(tblk >> 5) - w0], 1u << (tblk & 31));
          }
        }
      }
    }
    __syncthreads();

    for (int base = 0; base < tile_w; base += VERIFY_PLAN_THREADS) {
      const int lw = base + tid;
      const int cnt = (lw < tile_w) ? __popc(sh_present[lw]) : 0;
      int inc = cnt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(FULL_MASK, inc, o);
        if (lane >= o) {
          inc += n;
        }
      }
      if (lane == 31) {
        sh_warp_tot[warp] = inc;
      }
      __syncthreads();
      if (warp == 0) {
        int winc = (lane < VERIFY_PLAN_WARPS) ? sh_warp_tot[lane] : 0;
#pragma unroll
        for (int o = 1; o < VERIFY_PLAN_WARPS; o <<= 1) {
          const int n = __shfl_up_sync(FULL_MASK, winc, o);
          if (lane >= o) {
            winc += n;
          }
        }
        if (lane < VERIFY_PLAN_WARPS) {
          sh_warp_tot[lane] = winc;
        }
      }
      __syncthreads();
      const int warp_excl = (warp > 0) ? sh_warp_tot[warp - 1] : 0;
      const int excl = sh_running + warp_excl + inc - cnt;
      if (lw < tile_w) {
        sh_prefix[lw] = static_cast<uint16_t>(excl);
      }
      __syncthreads();
      if (tid == 0) {
        sh_running += sh_warp_tot[VERIFY_PLAN_WARPS - 1];
      }
      __syncthreads();
    }

    const int tile_union = sh_running;
    const int tile_cap = min(tile_union, union_stride - tile_u_base);
    if (tile_cap > 0) {
      const bool use_smem_masks = (tile_cap <= VERIFY_SMEM_MASKS);
      uint32_t *mask_buf = use_smem_masks ? sh_masks : (seq_mask + tile_u_base);
      for (int lu = tid; lu < tile_cap; lu += VERIFY_PLAN_THREADS) {
        mask_buf[lu] = 0u;
      }
      __syncthreads();

      for (int qi = 0; qi < q_len; ++qi) {
        const int pos = kv_len - q_len + qi;
        if (pos < 0) {
          continue;
        }
        const int t = seq * q_len + qi;
        const int n_sel = n_selected[t];
        const int max_complete = (pos + 1) / RATIO;
        const int hi = min(max_complete, b_end);
        const int32_t *sel_row = selected + static_cast<size_t>(t) * topk;
        const uint32_t full_qmask = FULL_NIBBLE << (NIBBLE * qi);
        for (int i = tid; i < n_sel; i += VERIFY_PLAN_THREADS) {
          const int blk = sel_row[i];
          if (blk >= b_begin && blk < hi) {
            const int lw = (blk >> 5) - w0;
            const int b = blk & 31;
            const int lu = sh_prefix[lw] + __popc(sh_present[lw] & ((1u << b) - 1u));
            if (lu < tile_cap) {
              atomicOr(&mask_buf[lu], full_qmask);
            }
          }
        }
        if (tid == 0) {
          const int rem = (pos + 1) & 3;
          if (rem > 0) {
            const int tblk = (pos + 1) >> 2;
            if (tblk >= b_begin && tblk < b_end) {
              const int lw = (tblk >> 5) - w0;
              const int b = tblk & 31;
              const int lu = sh_prefix[lw] + __popc(sh_present[lw] & ((1u << b) - 1u));
              if (lu < tile_cap) {
                atomicOr(&mask_buf[lu], ((1u << rem) - 1u) << (NIBBLE * qi));
              }
            }
          }
        }
      }
      __syncthreads();

      for (int lw = tid; lw < tile_w; lw += VERIFY_PLAN_THREADS) {
        uint32_t word = sh_present[lw];
        int lu = sh_prefix[lw];
        while (word != 0u && lu < tile_cap) {
          const int bit = __ffs(word) - 1;
          const int blk = ((w0 + lw) << 5) + bit;
          const int key0 = blk * RATIO;
          const int page_idx = key0 / block_size;
          const int off = key0 - page_idx * block_size;
          const int phys_page = (page_idx < max_pages_per_seq) ? seq_pages[page_idx] : 0;
          int live = kv_len - key0;
          if (live > RATIO) {
            live = RATIO;
          } else if (live < 0) {
            live = 0;
          }
          const int u = tile_u_base + lu;
          seq_desc[u] =
              make_uint2(static_cast<uint32_t>(phys_page), static_cast<uint32_t>((off << 4) | live));
          if (use_smem_masks) {
            seq_mask[u] = sh_masks[lu];
          }
          lu += 1;
          word &= (word - 1u);
        }
      }
      tile_u_base += tile_cap;
    }
    __syncthreads();
  }

  if (tid == 0) {
    union_count[seq] = tile_u_base;
  }
}

template <int WARPS>
struct VerifyTcSmem {
  static_assert(WARPS % 2 == 0, "verify warps must be even for 2-warp epilogue halves");
  union {
    struct {
      __half k[VERIFY_STEP_KEYS][HEAD_DIM + PAD];
      __half v_t[HEAD_DIM][VERIFY_VT_STRIDE];
      __half p[WARPS][VERIFY_ROWS_PER_WARP][VERIFY_STEP_KEYS + PAD];
    } kv;
    float out[VERIFY_EPILOGUE_ROWS][HEAD_DIM + PAD];
    struct {
      float weight[VERIFY_FUSED_MAX_SPLITS];
      float inv_total;
    } red;
  };
};

static_assert((VERIFY_VT_STRIDE * sizeof(__half)) % alignof(uint2) == 0,
              "v_t row stride must preserve uint2 alignment");

// XOR swizzle spreads PV (qp, slot) uint2 loads across all 32 banks without extra smem padding.
__device__ __forceinline__ int vt_row(int d) {
  return (d & ~7) | ((d & 7) ^ ((d >> 3) & 7) ^ (((d >> 6) & 1) << 2));
}

__device__ __forceinline__ int vt_col(int d, int k) {
  return k ^ (((d >> 7) & 1) << 2);
}

struct VerifyKvPairCtx {
  const void *k_cache;
  const void *v_cache;
  uint2 desc0;
  uint2 desc1;
  bool has1;
  int kv_heads;
  int kv_h;
  int block_size;
};

struct VerifyPackedRaw {
  mistralrs_qsa_i8g64::RawVec k[2];
  mistralrs_qsa_i8g64::RawVec v[2];
  uint32_t valid_mask;
};

__device__ __forceinline__ void load_verify_kv_pair_raw(const VerifyKvPairCtx &ctx,
                                                        VerifyPackedRaw &raw) {
  const int tid = threadIdx.x;
  raw.valid_mask = 0u;
  if (tid >= VERIFY_KV_LOAD_THREADS) {
    return;
  }
  const int in_blk = tid >> 5;
  const int dim = (tid & 31) * 8;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const uint2 desc = (pass == 0) ? ctx.desc0 : ctx.desc1;
    const bool blk_valid = (pass == 0) || ctx.has1;
    const int off = static_cast<int>(desc.y >> 4);
    const int live = blk_valid ? static_cast<int>(desc.y & 0xfu) : 0;
    if (in_blk < live) {
      const size_t head = static_cast<size_t>(desc.x) * ctx.kv_heads + ctx.kv_h;
      raw.k[pass] = mistralrs_qsa_i8g64::load_raw(
          mistralrs_qsa_i8g64::row(ctx.k_cache, head, off + in_blk), dim);
      raw.v[pass] = mistralrs_qsa_i8g64::load_raw(
          mistralrs_qsa_i8g64::row(ctx.v_cache, head, off + in_blk), dim);
      raw.valid_mask |= (1u << pass);
    }
  }
}

template <int WARPS>
__device__ __forceinline__ void store_verify_kv_pair_packed(const VerifyPackedRaw &raw,
                                                            VerifyTcSmem<WARPS> &sh) {
  const int tid = threadIdx.x;
  if (tid >= VERIFY_KV_LOAD_THREADS) {
    return;
  }
  const int in_blk = tid >> 5;
  const int dim = (tid & 31) * 8;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int key_j = pass * 4 + in_blk;
    const bool valid = ((raw.valid_mask >> pass) & 1u) != 0u;
    const uint4 k_vec = valid ? mistralrs_qsa_i8g64::unpack_vec(raw.k[pass].qw, raw.k[pass].scale)
                              : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4 *>(&sh.kv.k[key_j][dim]) = k_vec;

    const uint4 v_vec = valid ? mistralrs_qsa_i8g64::unpack_vec(raw.v[pass].qw, raw.v[pass].scale)
                              : make_uint4(0u, 0u, 0u, 0u);
    const __half *vh = reinterpret_cast<const __half *>(&v_vec);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sh.kv.v_t[vt_row(dim + i)][vt_col(dim + i, key_j)] = vh[i];
    }
  }
}

template <bool PACKED_INT8, bool FI, int WARPS>
__device__ __forceinline__ void load_verify_kv_pair(const VerifyKvPairCtx &ctx,
                                                    VerifyTcSmem<WARPS> &sh) {
  const int tid = threadIdx.x;
  if (tid >= VERIFY_KV_LOAD_THREADS) {
    return;
  }
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int vec_id = pass * VERIFY_KV_LOAD_THREADS + tid;
    const int key_j = vec_id >> 5;
    const int dim_vec = vec_id & 31;
    const int dim = dim_vec * 8;
    const int blk_sub = key_j >> 2;
    const int in_blk = key_j & 3;
    const uint2 desc = (blk_sub == 0) ? ctx.desc0 : ctx.desc1;
    const bool blk_valid = (blk_sub == 0) || ctx.has1;
    const int off = static_cast<int>(desc.y >> 4);
    const int live = blk_valid ? static_cast<int>(desc.y & 0xfu) : 0;
    uint4 k_vec = make_uint4(0u, 0u, 0u, 0u);
    if (in_blk < live) {
      const size_t head = static_cast<size_t>(desc.x) * ctx.kv_heads + ctx.kv_h;
      if constexpr (PACKED_INT8) {
        k_vec = mistralrs_qsa_i8g64::load_vec(
            mistralrs_qsa_i8g64::row(ctx.k_cache, head, off + in_blk), dim);
      } else if constexpr (FI) {
        const __half *base = static_cast<const __half *>(ctx.k_cache) +
                             (head * ctx.block_size + off + in_blk) * HEAD_DIM + dim;
        k_vec = __ldg(reinterpret_cast<const uint4 *>(base));
      } else {
        const __half *base =
            static_cast<const __half *>(ctx.k_cache) +
            ((head * (HEAD_DIM / VERIFY_K_SPLIT) + dim_vec) * ctx.block_size + off + in_blk) *
                VERIFY_K_SPLIT;
        k_vec = __ldg(reinterpret_cast<const uint4 *>(base));
      }
    }
    *reinterpret_cast<uint4 *>(&sh.kv.k[key_j][dim]) = k_vec;

    if constexpr (PACKED_INT8 || FI) {
      uint4 v_vec = make_uint4(0u, 0u, 0u, 0u);
      if (in_blk < live) {
        const size_t head = static_cast<size_t>(desc.x) * ctx.kv_heads + ctx.kv_h;
        if constexpr (PACKED_INT8) {
          v_vec = mistralrs_qsa_i8g64::load_vec(
              mistralrs_qsa_i8g64::row(ctx.v_cache, head, off + in_blk), dim);
        } else {
          const __half *base = static_cast<const __half *>(ctx.v_cache) +
                               (head * ctx.block_size + off + in_blk) * HEAD_DIM + dim;
          v_vec = __ldg(reinterpret_cast<const uint4 *>(base));
        }
      }
      const __half *vh = reinterpret_cast<const __half *>(&v_vec);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sh.kv.v_t[vt_row(dim + i)][vt_col(dim + i, key_j)] = vh[i];
      }
    }
  }

  if constexpr (!PACKED_INT8 && !FI) {
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int item = pass * VERIFY_KV_LOAD_THREADS + tid;
      const int dim = item >> 1;
      const int blk_sub = item & 1;
      const uint2 desc = (blk_sub == 0) ? ctx.desc0 : ctx.desc1;
      const bool blk_valid = (blk_sub == 0) || ctx.has1;
      const int off = static_cast<int>(desc.y >> 4);
      const int live = blk_valid ? static_cast<int>(desc.y & 0xfu) : 0;
      uint2 v4 = make_uint2(0u, 0u);
      if (live > 0) {
        const size_t head = static_cast<size_t>(desc.x) * ctx.kv_heads + ctx.kv_h;
        const __half *base = static_cast<const __half *>(ctx.v_cache) +
                             (head * HEAD_DIM + dim) * ctx.block_size + off;
        v4 = __ldg(reinterpret_cast<const uint2 *>(base));
        const uint32_t lo_m = live > 1 ? 0xffffffffu : 0x0000ffffu;
        const uint32_t hi_m = live > 3 ? 0xffffffffu : (live > 2 ? 0x0000ffffu : 0u);
        v4.x &= lo_m;
        v4.y &= hi_m;
      }
      *reinterpret_cast<uint2 *>(&sh.kv.v_t[vt_row(dim)][vt_col(dim, blk_sub * 4)]) = v4;
    }
  }
}

// SM70 mma.sync.m8n8k4 multi-query shared-KV verify attention across 2 union blocks (8 keys) per step.
template <bool PACKED_INT8, bool FI, int WARPS>
__global__ void __launch_bounds__(WARPS * WARP, WARPS == VERIFY_WARPS_4 ? 3 : 2)
    qsa_verify_tc_kernel(MistralrsQsaVerifyTcParams p, int group, int h_slices) {
  constexpr int THREADS = WARPS * WARP;
  constexpr int SLICE_ROWS = WARPS * VERIFY_ROWS_PER_WARP;
  constexpr int EPILOGUE_HALVES = WARPS / 2;
  __shared__ VerifyTcSmem<WARPS> sh;

  const int seq = blockIdx.x;
  const int kv_h = blockIdx.y / h_slices;
  const int h_slice = blockIdx.y - kv_h * h_slices;
  const int split = blockIdx.z;
  const int splits = gridDim.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int slot = tc_slot(lane);

  const int total_qh = p.q_len * group;
  const bool short_dense = (p.union_desc == nullptr);
  const int kv_len = short_dense ? static_cast<int>(p.kv_lens[seq]) : 0;
  const int n_union =
      short_dense ? (kv_len > 0 ? (kv_len + RATIO - 1) / RATIO : 0) : p.union_count[seq];
  const int active_splits = verify_active_splits(splits, n_union);
  if (split >= active_splits) {
    return;
  }
  const int n_pairs = (n_union + 1) >> 1;
  const int pair_begin = static_cast<int>(static_cast<long long>(n_pairs) * split / active_splits);
  const int pair_end =
      static_cast<int>(static_cast<long long>(n_pairs) * (split + 1) / active_splits);
  const int u_begin = pair_begin * 2;
  const int u_end = (pair_end * 2 < n_union) ? (pair_end * 2) : n_union;

  if (u_begin >= u_end) {
    for (int lr = 0; lr < SLICE_ROWS; ++lr) {
      const int qh = h_slice * SLICE_ROWS + lr;
      if (qh >= total_qh) {
        break;
      }
      const int qi = qh / group;
      const int gh = qh - qi * group;
      const size_t row =
          static_cast<size_t>(seq * p.q_len + qi) * p.q_heads + kv_h * group + gh;
      if (splits == 1) {
        __half *out_h = static_cast<__half *>(p.out) + row * HEAD_DIM;
        for (int d = tid; d < HEAD_DIM; d += THREADS) {
          out_h[d] = __float2half_rn(0.0f);
        }
      } else if (tid == 0) {
        vtc_st_cg_f32(&p.part_ml[(row * splits + split) * 2], -FLT_MAX);
        vtc_st_cg_f32(&p.part_ml[(row * splits + split) * 2 + 1], 0.0f);
      }
    }
    return;
  }

  uint2 q_reg[16];
  const int qh_a = h_slice * SLICE_ROWS + warp * VERIFY_ROWS_PER_WARP + slot;
  if (qh_a < total_qh) {
    const int qi_a = qh_a / group;
    const int gh_a = qh_a - qi_a * group;
    const size_t q_row =
        (p.q_is_bhtd != 0)
            ? (static_cast<size_t>(seq) * p.q_heads + kv_h * group + gh_a) * p.q_len + qi_a
            : static_cast<size_t>(seq * p.q_len + qi_a) * p.q_heads + kv_h * group + gh_a;
    const __half *q_ptr =
        static_cast<const __half *>(p.q) + q_row * HEAD_DIM + qp * VERIFY_QP_DIMS;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(q_ptr + v * 8));
      q_reg[2 * v] = make_uint2(raw.x, raw.y);
      q_reg[2 * v + 1] = make_uint2(raw.z, raw.w);
    }
  } else {
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      q_reg[k] = make_uint2(0u, 0u);
    }
  }

  float acc_o[VERIFY_QP_TILES][8];
#pragma unroll
  for (int dt = 0; dt < VERIFY_QP_TILES; ++dt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc_o[dt][i] = 0.0f;
    }
  }

  const int r0_local = (lane & 1) + 4 * (lane >> 4);
  const int r1_local = r0_local + 2;
  const int qh0 = h_slice * SLICE_ROWS + warp * VERIFY_ROWS_PER_WARP + r0_local;
  const int qh1 = h_slice * SLICE_ROWS + warp * VERIFY_ROWS_PER_WARP + r1_local;
  const int qi0 = qh0 / group;
  const int qi1 = qh1 / group;

  float m0 = -FLT_MAX;
  float l0 = 0.0f;
  float m1 = -FLT_MAX;
  float l1 = 0.0f;

  const int32_t *seq_pages =
      short_dense ? (p.block_tables + static_cast<size_t>(seq) * p.max_pages_per_seq) : nullptr;
  const uint2 *seq_desc =
      short_dense ? nullptr : (p.union_desc + static_cast<size_t>(seq) * p.union_stride);
  const uint32_t *seq_mask =
      short_dense ? nullptr : (p.union_mask + static_cast<size_t>(seq) * p.union_stride);

  VerifyPackedRaw raw_kv{};
  uint32_t cur_mask0 = 0u;
  uint32_t cur_mask1 = 0u;
  if constexpr (PACKED_INT8) {
    const bool has1_init = (u_begin + 1 < u_end);
    const uint2 desc0_init =
        short_dense
            ? dense_block_desc(seq_pages, p.max_pages_per_seq, p.block_size, kv_len, u_begin)
            : seq_desc[u_begin];
    const uint2 desc1_init =
        has1_init
            ? (short_dense ? dense_block_desc(seq_pages, p.max_pages_per_seq, p.block_size, kv_len,
                                              u_begin + 1)
                           : seq_desc[u_begin + 1])
            : make_uint2(0u, 0u);
    if (!short_dense) {
      cur_mask0 = seq_mask[u_begin];
      cur_mask1 = has1_init ? seq_mask[u_begin + 1] : 0u;
    }
    const VerifyKvPairCtx init_ctx{p.k_cache, p.v_cache, desc0_init, desc1_init,
                                   has1_init, p.kv_heads, kv_h, p.block_size};
    load_verify_kv_pair_raw(init_ctx, raw_kv);
  }

  for (int u = u_begin; u < u_end; u += 2) {
    const bool has1 = (u + 1 < u_end);
    uint32_t mask0 = 0u;
    uint32_t mask1 = 0u;
    if constexpr (PACKED_INT8) {
      store_verify_kv_pair_packed(raw_kv, sh);
      mask0 = cur_mask0;
      mask1 = cur_mask1;
    } else {
      const uint2 desc0 =
          short_dense ? dense_block_desc(seq_pages, p.max_pages_per_seq, p.block_size, kv_len, u)
                      : seq_desc[u];
      const uint2 desc1 =
          has1 ? (short_dense
                      ? dense_block_desc(seq_pages, p.max_pages_per_seq, p.block_size, kv_len, u + 1)
                      : seq_desc[u + 1])
               : make_uint2(0u, 0u);
      if (!short_dense) {
        mask0 = seq_mask[u];
        mask1 = has1 ? seq_mask[u + 1] : 0u;
      }
      const VerifyKvPairCtx kv_ctx{p.k_cache, p.v_cache, desc0, desc1,
                                   has1, p.kv_heads, kv_h, p.block_size};
      load_verify_kv_pair<false, FI, WARPS>(kv_ctx, sh);
    }
    __syncthreads();

    if constexpr (PACKED_INT8) {
      const int u_next = u + 2;
      if (u_next < u_end) {
        const bool next_has1 = (u_next + 1 < u_end);
        const uint2 next_desc0 =
            short_dense
                ? dense_block_desc(seq_pages, p.max_pages_per_seq, p.block_size, kv_len, u_next)
                : seq_desc[u_next];
        const uint2 next_desc1 =
            next_has1
                ? (short_dense ? dense_block_desc(seq_pages, p.max_pages_per_seq, p.block_size,
                                                  kv_len, u_next + 1)
                               : seq_desc[u_next + 1])
                : make_uint2(0u, 0u);
        if (!short_dense) {
          cur_mask0 = seq_mask[u_next];
          cur_mask1 = next_has1 ? seq_mask[u_next + 1] : 0u;
        }
        const VerifyKvPairCtx next_ctx{p.k_cache, p.v_cache, next_desc0, next_desc1,
                                       next_has1, p.kv_heads, kv_h, p.block_size};
        load_verify_kv_pair_raw(next_ctx, raw_kv);
      }
    }

    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      const uint2 bk =
          *reinterpret_cast<const uint2 *>(&sh.kv.k[slot][qp * VERIFY_QP_DIMS + ks * 4]);
      mma_m8n8k4(s, q_reg[ks].x, q_reg[ks].y, bk.x, bk.y);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s[i] += __shfl_xor_sync(FULL_MASK, s[i], 4);
      s[i] += __shfl_xor_sync(FULL_MASK, s[i], 8);
      s[i] *= p.scale;
    }

    const uint32_t vis0 =
        (qh0 < total_qh)
            ? (short_dense
                   ? dense_pair_vis(kv_len, p.q_len, qi0, u, has1)
                   : (((mask0 >> (NIBBLE * qi0)) & FULL_NIBBLE) |
                      (((mask1 >> (NIBBLE * qi0)) & FULL_NIBBLE) << 4)))
            : 0u;
    const uint32_t vis1 =
        (qh1 < total_qh)
            ? (short_dense
                   ? dense_pair_vis(kv_len, p.q_len, qi1, u, has1)
                   : (((mask0 >> (NIBBLE * qi1)) & FULL_NIBBLE) |
                      (((mask1 >> (NIBBLE * qi1)) & FULL_NIBBLE) << 4)))
            : 0u;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = tc_acc_col(lane, i);
      const uint32_t vis = ((i & 2) == 0) ? vis0 : vis1;
      if (((vis >> c) & 1u) == 0u) {
        s[i] = -FLT_MAX;
      }
    }

    float mx0 = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[4], s[5]));
    mx0 = fmaxf(mx0, __shfl_xor_sync(FULL_MASK, mx0, 2));
    float mx1 = fmaxf(fmaxf(s[2], s[3]), fmaxf(s[6], s[7]));
    mx1 = fmaxf(mx1, __shfl_xor_sync(FULL_MASK, mx1, 2));

    float pw[8];
    if (mx0 > -FLT_MAX) {
      const float new_m0 = fmaxf(m0, mx0);
      if (m0 > -FLT_MAX && new_m0 > m0) {
        const float alpha0 = __expf(m0 - new_m0);
        l0 *= alpha0;
#pragma unroll
        for (int dt = 0; dt < VERIFY_QP_TILES; ++dt) {
          acc_o[dt][0] *= alpha0;
          acc_o[dt][1] *= alpha0;
          acc_o[dt][4] *= alpha0;
          acc_o[dt][5] *= alpha0;
        }
      }
      m0 = new_m0;
      pw[0] = (s[0] > -FLT_MAX) ? __expf(s[0] - m0) : 0.0f;
      pw[1] = (s[1] > -FLT_MAX) ? __expf(s[1] - m0) : 0.0f;
      pw[4] = (s[4] > -FLT_MAX) ? __expf(s[4] - m0) : 0.0f;
      pw[5] = (s[5] > -FLT_MAX) ? __expf(s[5] - m0) : 0.0f;
    } else {
      pw[0] = 0.0f;
      pw[1] = 0.0f;
      pw[4] = 0.0f;
      pw[5] = 0.0f;
    }
    float psum0 = pw[0] + pw[1] + pw[4] + pw[5];
    psum0 += __shfl_xor_sync(FULL_MASK, psum0, 2);
    l0 += psum0;

    if (mx1 > -FLT_MAX) {
      const float new_m1 = fmaxf(m1, mx1);
      if (m1 > -FLT_MAX && new_m1 > m1) {
        const float alpha1 = __expf(m1 - new_m1);
        l1 *= alpha1;
#pragma unroll
        for (int dt = 0; dt < VERIFY_QP_TILES; ++dt) {
          acc_o[dt][2] *= alpha1;
          acc_o[dt][3] *= alpha1;
          acc_o[dt][6] *= alpha1;
          acc_o[dt][7] *= alpha1;
        }
      }
      m1 = new_m1;
      pw[2] = (s[2] > -FLT_MAX) ? __expf(s[2] - m1) : 0.0f;
      pw[3] = (s[3] > -FLT_MAX) ? __expf(s[3] - m1) : 0.0f;
      pw[6] = (s[6] > -FLT_MAX) ? __expf(s[6] - m1) : 0.0f;
      pw[7] = (s[7] > -FLT_MAX) ? __expf(s[7] - m1) : 0.0f;
    } else {
      pw[2] = 0.0f;
      pw[3] = 0.0f;
      pw[6] = 0.0f;
      pw[7] = 0.0f;
    }
    float psum1 = pw[2] + pw[3] + pw[6] + pw[7];
    psum1 += __shfl_xor_sync(FULL_MASK, psum1, 2);
    l1 += psum1;

    if (qp == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sh.kv.p[warp][tc_acc_row(lane, i)][tc_acc_col(lane, i)] = __float2half_rn(pw[i]);
      }
    }
    __syncwarp(FULL_MASK);

    if (__any_sync(FULL_MASK, (mx0 > -FLT_MAX) || (mx1 > -FLT_MAX))) {
      const uint2 p_k0 = *reinterpret_cast<const uint2 *>(&sh.kv.p[warp][slot][0]);
      const uint2 p_k4 = *reinterpret_cast<const uint2 *>(&sh.kv.p[warp][slot][4]);
#pragma unroll
      for (int dt = 0; dt < VERIFY_QP_TILES; ++dt) {
        const int d_col = qp * VERIFY_QP_DIMS + dt * 8 + slot;
        const int vr = vt_row(d_col);
        const uint2 bv0 = *reinterpret_cast<const uint2 *>(&sh.kv.v_t[vr][vt_col(d_col, 0)]);
        const uint2 bv4 = *reinterpret_cast<const uint2 *>(&sh.kv.v_t[vr][vt_col(d_col, 4)]);
        mma_m8n8k4(acc_o[dt], p_k0.x, p_k0.y, bv0.x, bv0.y);
        mma_m8n8k4(acc_o[dt], p_k4.x, p_k4.y, bv4.x, bv4.y);
      }
    }
    __syncthreads();
  }

  const float inv0 = (splits == 1) ? (l0 > 0.0f ? (1.0f / l0) : 0.0f) : 1.0f;
  const float inv1 = (splits == 1) ? (l1 > 0.0f ? (1.0f / l1) : 0.0f) : 1.0f;

  for (int half_idx = 0; half_idx < EPILOGUE_HALVES; ++half_idx) {
    if ((warp >> 1) == half_idx) {
      const int local_warp = warp & 1;
#pragma unroll
      for (int dt = 0; dt < VERIFY_QP_TILES; ++dt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r = local_warp * VERIFY_ROWS_PER_WARP + tc_acc_row(lane, i);
          const int d = qp * VERIFY_QP_DIMS + dt * 8 + tc_acc_col(lane, i);
          const float scale_out = ((i & 2) == 0) ? inv0 : inv1;
          sh.out[r][d] = acc_o[dt][i] * scale_out;
        }
      }
      if (splits > 1 && qp == 0 && ((lane & 2) == 0)) {
        if (qh0 < total_qh) {
          const size_t row0 =
              static_cast<size_t>(seq * p.q_len + qi0) * p.q_heads + kv_h * group +
              (qh0 - qi0 * group);
          p.part_ml[(row0 * splits + split) * 2] = m0;
          p.part_ml[(row0 * splits + split) * 2 + 1] = l0;
        }
        if (qh1 < total_qh) {
          const size_t row1 =
              static_cast<size_t>(seq * p.q_len + qi1) * p.q_heads + kv_h * group +
              (qh1 - qi1 * group);
          p.part_ml[(row1 * splits + split) * 2] = m1;
          p.part_ml[(row1 * splits + split) * 2 + 1] = l1;
        }
      }
    }
    __syncthreads();

    for (int r = 0; r < VERIFY_EPILOGUE_ROWS; ++r) {
      const int qh = h_slice * SLICE_ROWS + half_idx * VERIFY_EPILOGUE_ROWS + r;
      if (qh >= total_qh) {
        break;
      }
      const int qi = qh / group;
      const int gh = qh - qi * group;
      const size_t row =
          static_cast<size_t>(seq * p.q_len + qi) * p.q_heads + kv_h * group + gh;
      if (splits == 1) {
        __half *dst = static_cast<__half *>(p.out) + row * HEAD_DIM;
        const __half *gate = static_cast<const __half *>(p.gate);
        for (int d = tid; d < HEAD_DIM; d += THREADS) {
          dst[d] = apply_optional_gate(sh.out[r][d], gate, p.gate_row_stride, p.gate_head_stride,
                                       row, p.q_heads, d);
        }
      } else {
        float *dst = p.part_acc + (row * splits + split) * HEAD_DIM;
        for (int d = tid; d < HEAD_DIM; d += THREADS) {
          dst[d] = sh.out[r][d];
        }
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(VERIFY_REDUCE_THREADS)
    qsa_verify_reduce_kernel(const float *__restrict__ part_acc,
                             const float *__restrict__ part_ml,
                             const int32_t *__restrict__ union_count,
                             const uint32_t *__restrict__ kv_lens,
                             int q_len,
                             int q_heads,
                             int splits,
                             const __half *__restrict__ gate,
                             int64_t gate_row_stride,
                             int64_t gate_head_stride,
                             __half *__restrict__ out) {
  __shared__ float weight[VERIFY_MAX_SPLITS];
  __shared__ float sh_inv_total;
  __shared__ float lanes[VERIFY_REDUCE_LANES][VERIFY_REDUCE_DIMS];
  const size_t row = blockIdx.x;
  const int dl = threadIdx.x % VERIFY_REDUCE_DIMS;
  const int k = threadIdx.x / VERIFY_REDUCE_DIMS;
  const int d = blockIdx.y * VERIFY_REDUCE_DIMS + dl;
  const int seq = static_cast<int>(row / (static_cast<size_t>(q_len) * q_heads));
  const int n_union = (union_count != nullptr)
                          ? union_count[seq]
                          : ((kv_lens[seq] > 0u)
                                 ? static_cast<int>((kv_lens[seq] + RATIO - 1u) / RATIO)
                                 : 0);
  const int active_splits = verify_active_splits(splits, n_union);
  const float2 *ml2 = reinterpret_cast<const float2 *>(part_ml + row * splits * 2);

  if (k == 0) {
    const int sp0 = dl;
    const int sp1 = dl + WARP;
    const float2 p0 = (sp0 < active_splits) ? ml2[sp0] : make_float2(-FLT_MAX, 0.0f);
    const float2 p1 = (sp1 < active_splits) ? ml2[sp1] : make_float2(-FLT_MAX, 0.0f);
    float top = -FLT_MAX;
    if (p0.y > 0.0f) {
      top = fmaxf(top, p0.x);
    }
    if (p1.y > 0.0f) {
      top = fmaxf(top, p1.x);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      top = fmaxf(top, __shfl_xor_sync(FULL_MASK, top, off));
    }
    const float w0 = (p0.y > 0.0f) ? __expf(p0.x - top) : 0.0f;
    const float w1 = (p1.y > 0.0f) ? __expf(p1.x - top) : 0.0f;
    if (sp0 < active_splits) {
      weight[sp0] = w0;
    }
    if (sp1 < active_splits) {
      weight[sp1] = w1;
    }
    float total = fmaf(p0.y, w0, p1.y * w1);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      total += __shfl_xor_sync(FULL_MASK, total, off);
    }
    if (dl == 0) {
      sh_inv_total = (total > 0.0f) ? (1.0f / total) : 0.0f;
    }
  }
  __syncthreads();

  float a = 0.0f;
  for (int sp = k; sp < active_splits; sp += VERIFY_REDUCE_LANES) {
    const float w = weight[sp];
    if (w > 0.0f) {
      a = fmaf(part_acc[(row * splits + sp) * HEAD_DIM + d], w, a);
    }
  }
  lanes[k][dl] = a;
  __syncthreads();
  if (k == 0) {
    float sum = 0.0f;
#pragma unroll
    for (int kk = 0; kk < VERIFY_REDUCE_LANES; ++kk) {
      sum += lanes[kk][dl];
    }
    out[row * HEAD_DIM + d] = apply_optional_gate(sum * sh_inv_total, gate, gate_row_stride,
                                                  gate_head_stride, row, q_heads, d);
  }
}

// Single-kernel co-resident short-ctx TC verify attention + L2 barrier + fused sigmoid gate.
template <bool PACKED_INT8, bool FI, int WARPS>
__global__ void __launch_bounds__(WARPS * WARP, WARPS == VERIFY_WARPS_4 ? 3 : 2)
    qsa_verify_tc_fused_gate_kernel(MistralrsQsaVerifyTcParams p, int group, int h_slices,
                                    uint32_t *barrier) {
  constexpr int THREADS = WARPS * WARP;
  constexpr int SLICE_ROWS = WARPS * VERIFY_ROWS_PER_WARP;
  constexpr int EPILOGUE_HALVES = WARPS / 2;
  __shared__ VerifyTcSmem<WARPS> sh;
  __shared__ uint32_t sh_ep;

  const int seq = static_cast<int>(blockIdx.x);
  const int kv_h = static_cast<int>(blockIdx.y) / h_slices;
  const int h_slice = static_cast<int>(blockIdx.y) - kv_h * h_slices;
  const int split = static_cast<int>(blockIdx.z);
  const int splits = static_cast<int>(gridDim.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int slot = tc_slot(lane);

  const int total_qh = p.q_len * group;
  const int kv_len = static_cast<int>(p.kv_lens[seq]);
  const int n_union = (kv_len > 0) ? ((kv_len + RATIO - 1) / RATIO) : 0;
  const int active_splits = verify_fused_active_splits(splits, n_union);
  if (split >= active_splits) {
    return;
  }
  const bool direct_out = (active_splits == 1);
  const int group_id = seq * (p.kv_heads * h_slices) + static_cast<int>(blockIdx.y);
  uint32_t ep = 0u;
  if (!direct_out) {
    if (tid == 0) {
      sh_ep = vtc_ld_acquire_gpu_u32(barrier + group_id * VERIFY_FUSED_BARRIER_STRIDE + 2);
    }
    __syncthreads();
    ep = sh_ep;
  }

  const int n_pairs = (n_union + 1) >> 1;
  const int pair_begin =
      direct_out ? 0 : static_cast<int>(static_cast<long long>(n_pairs) * split / active_splits);
  const int pair_end =
      direct_out ? n_pairs
                 : static_cast<int>(static_cast<long long>(n_pairs) * (split + 1) / active_splits);
  const int u_begin = pair_begin * 2;
  const int u_end = (pair_end * 2 < n_union) ? (pair_end * 2) : n_union;

  if (u_begin >= u_end) {
    for (int lr = 0; lr < SLICE_ROWS; ++lr) {
      const int qh = h_slice * SLICE_ROWS + lr;
      if (qh >= total_qh) {
        break;
      }
      const int qi = qh / group;
      const int gh = qh - qi * group;
      const size_t row =
          static_cast<size_t>(seq * p.q_len + qi) * p.q_heads + kv_h * group + gh;
      if (direct_out) {
        __half *out_h = static_cast<__half *>(p.out) + row * HEAD_DIM;
        for (int d = tid; d < HEAD_DIM; d += THREADS) {
          out_h[d] = __float2half_rn(0.0f);
        }
      } else if (tid == 0) {
        vtc_st_cg_f32(&p.part_ml[(row * splits + split) * 2], -FLT_MAX);
        vtc_st_cg_f32(&p.part_ml[(row * splits + split) * 2 + 1], 0.0f);
      }
    }
    if (direct_out) {
      return;
    }
  } else {
    uint2 q_reg[16];
    const int qh_a = h_slice * SLICE_ROWS + warp * VERIFY_ROWS_PER_WARP + slot;
    if (qh_a < total_qh) {
      const int qi_a = qh_a / group;
      const int gh_a = qh_a - qi_a * group;
      const size_t q_row =
          (p.q_is_bhtd != 0)
              ? (static_cast<size_t>(seq) * p.q_heads + kv_h * group + gh_a) * p.q_len + qi_a
              : static_cast<size_t>(seq * p.q_len + qi_a) * p.q_heads + kv_h * group + gh_a;
      const __half *q_ptr =
          static_cast<const __half *>(p.q) + q_row * HEAD_DIM + qp * VERIFY_QP_DIMS;
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(q_ptr + v * 8));
        q_reg[2 * v] = make_uint2(raw.x, raw.y);
        q_reg[2 * v + 1] = make_uint2(raw.z, raw.w);
      }
    } else {
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        q_reg[k] = make_uint2(0u, 0u);
      }
    }

    float acc_o[VERIFY_QP_TILES][8];
#pragma unroll
    for (int dt = 0; dt < VERIFY_QP_TILES; ++dt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc_o[dt][i] = 0.0f;
      }
    }

    const int r0_local = (lane & 1) + 4 * (lane >> 4);
    const int r1_local = r0_local + 2;
    const int qh0 = h_slice * SLICE_ROWS + warp * VERIFY_ROWS_PER_WARP + r0_local;
    const int qh1 = h_slice * SLICE_ROWS + warp * VERIFY_ROWS_PER_WARP + r1_local;
    const int qi0 = qh0 / group;
    const int qi1 = qh1 / group;

    float m0 = -FLT_MAX;
    float l0 = 0.0f;
    float m1 = -FLT_MAX;
    float l1 = 0.0f;

    const int32_t *seq_pages = p.block_tables + static_cast<size_t>(seq) * p.max_pages_per_seq;
    VerifyPackedRaw raw_kv{};
    if constexpr (PACKED_INT8) {
      const bool has1_init = (u_begin + 1 < u_end);
      const uint2 desc0_init =
          dense_block_desc(seq_pages, p.max_pages_per_seq, p.block_size, kv_len, u_begin);
      const uint2 desc1_init =
          has1_init
              ? dense_block_desc(seq_pages, p.max_pages_per_seq, p.block_size, kv_len, u_begin + 1)
              : make_uint2(0u, 0u);
      const VerifyKvPairCtx init_ctx{p.k_cache, p.v_cache, desc0_init, desc1_init,
                                     has1_init, p.kv_heads, kv_h, p.block_size};
      load_verify_kv_pair_raw(init_ctx, raw_kv);
    }

    for (int u = u_begin; u < u_end; u += 2) {
      const bool has1 = (u + 1 < u_end);
      if constexpr (PACKED_INT8) {
        store_verify_kv_pair_packed(raw_kv, sh);
      } else {
        const uint2 desc0 =
            dense_block_desc(seq_pages, p.max_pages_per_seq, p.block_size, kv_len, u);
        const uint2 desc1 =
            has1 ? dense_block_desc(seq_pages, p.max_pages_per_seq, p.block_size, kv_len, u + 1)
                 : make_uint2(0u, 0u);
        const VerifyKvPairCtx kv_ctx{p.k_cache, p.v_cache, desc0, desc1,
                                     has1, p.kv_heads, kv_h, p.block_size};
        load_verify_kv_pair<false, FI, WARPS>(kv_ctx, sh);
      }
      __syncthreads();

      if constexpr (PACKED_INT8) {
        const int u_next = u + 2;
        if (u_next < u_end) {
          const bool next_has1 = (u_next + 1 < u_end);
          const uint2 next_desc0 =
              dense_block_desc(seq_pages, p.max_pages_per_seq, p.block_size, kv_len, u_next);
          const uint2 next_desc1 =
              next_has1 ? dense_block_desc(seq_pages, p.max_pages_per_seq, p.block_size, kv_len,
                                           u_next + 1)
                        : make_uint2(0u, 0u);
          const VerifyKvPairCtx next_ctx{p.k_cache, p.v_cache, next_desc0, next_desc1,
                                         next_has1, p.kv_heads, kv_h, p.block_size};
          load_verify_kv_pair_raw(next_ctx, raw_kv);
        }
      }

      float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        const uint2 bk =
            *reinterpret_cast<const uint2 *>(&sh.kv.k[slot][qp * VERIFY_QP_DIMS + ks * 4]);
        mma_m8n8k4(s, q_reg[ks].x, q_reg[ks].y, bk.x, bk.y);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s[i] += __shfl_xor_sync(FULL_MASK, s[i], 4);
        s[i] += __shfl_xor_sync(FULL_MASK, s[i], 8);
        s[i] *= p.scale;
      }

      const uint32_t vis0 =
          (qh0 < total_qh) ? dense_pair_vis(kv_len, p.q_len, qi0, u, has1) : 0u;
      const uint32_t vis1 =
          (qh1 < total_qh) ? dense_pair_vis(kv_len, p.q_len, qi1, u, has1) : 0u;

#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c = tc_acc_col(lane, i);
        const uint32_t vis = ((i & 2) == 0) ? vis0 : vis1;
        if (((vis >> c) & 1u) == 0u) {
          s[i] = -FLT_MAX;
        }
      }

      float mx0 = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[4], s[5]));
      mx0 = fmaxf(mx0, __shfl_xor_sync(FULL_MASK, mx0, 2));
      float mx1 = fmaxf(fmaxf(s[2], s[3]), fmaxf(s[6], s[7]));
      mx1 = fmaxf(mx1, __shfl_xor_sync(FULL_MASK, mx1, 2));

      float pw[8];
      if (mx0 > -FLT_MAX) {
        const float new_m0 = fmaxf(m0, mx0);
        if (m0 > -FLT_MAX && new_m0 > m0) {
          const float alpha0 = __expf(m0 - new_m0);
          l0 *= alpha0;
#pragma unroll
          for (int dt = 0; dt < VERIFY_QP_TILES; ++dt) {
            acc_o[dt][0] *= alpha0;
            acc_o[dt][1] *= alpha0;
            acc_o[dt][4] *= alpha0;
            acc_o[dt][5] *= alpha0;
          }
        }
        m0 = new_m0;
        pw[0] = (s[0] > -FLT_MAX) ? __expf(s[0] - m0) : 0.0f;
        pw[1] = (s[1] > -FLT_MAX) ? __expf(s[1] - m0) : 0.0f;
        pw[4] = (s[4] > -FLT_MAX) ? __expf(s[4] - m0) : 0.0f;
        pw[5] = (s[5] > -FLT_MAX) ? __expf(s[5] - m0) : 0.0f;
      } else {
        pw[0] = 0.0f;
        pw[1] = 0.0f;
        pw[4] = 0.0f;
        pw[5] = 0.0f;
      }
      float psum0 = pw[0] + pw[1] + pw[4] + pw[5];
      psum0 += __shfl_xor_sync(FULL_MASK, psum0, 2);
      l0 += psum0;

      if (mx1 > -FLT_MAX) {
        const float new_m1 = fmaxf(m1, mx1);
        if (m1 > -FLT_MAX && new_m1 > m1) {
          const float alpha1 = __expf(m1 - new_m1);
          l1 *= alpha1;
#pragma unroll
          for (int dt = 0; dt < VERIFY_QP_TILES; ++dt) {
            acc_o[dt][2] *= alpha1;
            acc_o[dt][3] *= alpha1;
            acc_o[dt][6] *= alpha1;
            acc_o[dt][7] *= alpha1;
          }
        }
        m1 = new_m1;
        pw[2] = (s[2] > -FLT_MAX) ? __expf(s[2] - m1) : 0.0f;
        pw[3] = (s[3] > -FLT_MAX) ? __expf(s[3] - m1) : 0.0f;
        pw[6] = (s[6] > -FLT_MAX) ? __expf(s[6] - m1) : 0.0f;
        pw[7] = (s[7] > -FLT_MAX) ? __expf(s[7] - m1) : 0.0f;
      } else {
        pw[2] = 0.0f;
        pw[3] = 0.0f;
        pw[6] = 0.0f;
        pw[7] = 0.0f;
      }
      float psum1 = pw[2] + pw[3] + pw[6] + pw[7];
      psum1 += __shfl_xor_sync(FULL_MASK, psum1, 2);
      l1 += psum1;

      if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sh.kv.p[warp][tc_acc_row(lane, i)][tc_acc_col(lane, i)] = __float2half_rn(pw[i]);
        }
      }
      __syncwarp(FULL_MASK);

      if (__any_sync(FULL_MASK, (mx0 > -FLT_MAX) || (mx1 > -FLT_MAX))) {
        const uint2 p_k0 = *reinterpret_cast<const uint2 *>(&sh.kv.p[warp][slot][0]);
        const uint2 p_k4 = *reinterpret_cast<const uint2 *>(&sh.kv.p[warp][slot][4]);
#pragma unroll
        for (int dt = 0; dt < VERIFY_QP_TILES; ++dt) {
          const int d_col = qp * VERIFY_QP_DIMS + dt * 8 + slot;
          const int vr = vt_row(d_col);
          const uint2 bv0 = *reinterpret_cast<const uint2 *>(&sh.kv.v_t[vr][vt_col(d_col, 0)]);
          const uint2 bv4 = *reinterpret_cast<const uint2 *>(&sh.kv.v_t[vr][vt_col(d_col, 4)]);
          mma_m8n8k4(acc_o[dt], p_k0.x, p_k0.y, bv0.x, bv0.y);
          mma_m8n8k4(acc_o[dt], p_k4.x, p_k4.y, bv4.x, bv4.y);
        }
      }
      __syncthreads();
    }

    const float inv0 = direct_out ? (l0 > 0.0f ? (1.0f / l0) : 0.0f) : 1.0f;
    const float inv1 = direct_out ? (l1 > 0.0f ? (1.0f / l1) : 0.0f) : 1.0f;

    for (int half_idx = 0; half_idx < EPILOGUE_HALVES; ++half_idx) {
      if ((warp >> 1) == half_idx) {
        const int local_warp = warp & 1;
#pragma unroll
        for (int dt = 0; dt < VERIFY_QP_TILES; ++dt) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int r = local_warp * VERIFY_ROWS_PER_WARP + tc_acc_row(lane, i);
            const int d = qp * VERIFY_QP_DIMS + dt * 8 + tc_acc_col(lane, i);
            const float scale_out = ((i & 2) == 0) ? inv0 : inv1;
            sh.out[r][d] = acc_o[dt][i] * scale_out;
          }
        }
        if (!direct_out && qp == 0 && ((lane & 2) == 0)) {
          if (qh0 < total_qh) {
            const size_t row0 =
                static_cast<size_t>(seq * p.q_len + qi0) * p.q_heads + kv_h * group +
                (qh0 - qi0 * group);
            vtc_st_cg_f32(&p.part_ml[(row0 * splits + split) * 2], m0);
            vtc_st_cg_f32(&p.part_ml[(row0 * splits + split) * 2 + 1], l0);
          }
          if (qh1 < total_qh) {
            const size_t row1 =
                static_cast<size_t>(seq * p.q_len + qi1) * p.q_heads + kv_h * group +
                (qh1 - qi1 * group);
            vtc_st_cg_f32(&p.part_ml[(row1 * splits + split) * 2], m1);
            vtc_st_cg_f32(&p.part_ml[(row1 * splits + split) * 2 + 1], l1);
          }
        }
      }
      __syncthreads();

      for (int r = 0; r < VERIFY_EPILOGUE_ROWS; ++r) {
        const int qh = h_slice * SLICE_ROWS + half_idx * VERIFY_EPILOGUE_ROWS + r;
        if (qh >= total_qh) {
          break;
        }
        const int qi = qh / group;
        const int gh = qh - qi * group;
        const size_t row =
            static_cast<size_t>(seq * p.q_len + qi) * p.q_heads + kv_h * group + gh;
        if (direct_out) {
          __half *dst = static_cast<__half *>(p.out) + row * HEAD_DIM;
          const __half *gate = static_cast<const __half *>(p.gate);
          for (int d = tid; d < HEAD_DIM; d += THREADS) {
            dst[d] = apply_optional_gate(sh.out[r][d], gate, p.gate_row_stride, p.gate_head_stride,
                                         row, p.q_heads, d);
          }
        } else {
          float *dst = p.part_acc + (row * splits + split) * HEAD_DIM;
          for (int d = tid; d < HEAD_DIM; d += THREADS) {
            vtc_st_cg_f32(&dst[d], sh.out[r][d]);
          }
        }
      }
      __syncthreads();
    }
    if (direct_out) {
      return;
    }
  }

  // Dual-epoch L2 arrival barrier; last CTA resets alternate epoch slot for next launch/replay.
  __syncthreads();
  if (tid == 0) {
    uint32_t *grp_bar = barrier + group_id * VERIFY_FUSED_BARRIER_STRIDE;
    const uint32_t target = static_cast<uint32_t>(active_splits);
    const uint32_t prev = vtc_atom_add_acq_rel_gpu_u32(grp_bar + ep, 1u);
    if (prev + 1u == target) {
      vtc_st_release_gpu_u32(grp_bar + (ep ^ 1u), 0u);
      vtc_st_release_gpu_u32(grp_bar + 2, ep ^ 1u);
    } else {
      while (vtc_ld_acquire_gpu_u32(grp_bar + ep) < target) {
      }
    }
  }
  __syncthreads();

  const int n_slice_rows = min(SLICE_ROWS, total_qh - h_slice * SLICE_ROWS);
  const __half *gate = static_cast<const __half *>(p.gate);
  for (int lr = split; lr < n_slice_rows; lr += active_splits) {
    const int qh = h_slice * SLICE_ROWS + lr;
    const int qi = qh / group;
    const int gh = qh - qi * group;
    const size_t row =
        static_cast<size_t>(seq * p.q_len + qi) * p.q_heads + kv_h * group + gh;
    if (warp == 0) {
      const float2 *ml2 = reinterpret_cast<const float2 *>(p.part_ml + row * splits * 2);
      const float2 ml =
          (lane < active_splits) ? vtc_ld_cg_f32x2(ml2 + lane) : make_float2(-FLT_MAX, 0.0f);
      float top = (ml.y > 0.0f) ? ml.x : -FLT_MAX;
#pragma unroll
      for (int off = WARP / 2; off > 0; off >>= 1) {
        top = fmaxf(top, __shfl_xor_sync(FULL_MASK, top, off));
      }
      const float w = (lane < active_splits && ml.y > 0.0f) ? __expf(ml.x - top) : 0.0f;
      if (lane < active_splits) {
        sh.red.weight[lane] = w;
      }
      float total = ml.y * w;
#pragma unroll
      for (int off = WARP / 2; off > 0; off >>= 1) {
        total += __shfl_xor_sync(FULL_MASK, total, off);
      }
      if (lane == 0) {
        sh.red.inv_total = (total > 0.0f) ? (1.0f / total) : 0.0f;
      }
    }
    __syncthreads();
    const float inv = sh.red.inv_total;
    __half *dst = static_cast<__half *>(p.out) + row * HEAD_DIM;
    for (int d = tid; d < HEAD_DIM; d += THREADS) {
      if (inv > 0.0f) {
        float a = 0.0f;
        for (int sp = 0; sp < active_splits; ++sp) {
          const float w = sh.red.weight[sp];
          if (w > 0.0f) {
            a = fmaf(vtc_ld_cg_f32(&p.part_acc[(row * splits + sp) * HEAD_DIM + d]), w, a);
          }
        }
        dst[d] = apply_optional_gate(a * inv, gate, p.gate_row_stride, p.gate_head_stride, row,
                                     p.q_heads, d);
      } else {
        dst[d] = __float2half_rn(0.0f);
      }
    }
    __syncthreads();
  }
}

template <int WARPS>
static inline void launch_verify_tc_fused(const MistralrsQsaVerifyTcParams &params,
                                          dim3 tc_grid,
                                          int group,
                                          int h_slices,
                                          uint32_t *barrier,
                                          cudaStream_t s) {
  constexpr int THREADS = WARPS * WARP;
  if (params.packed_int8 != 0) {
    qsa_verify_tc_fused_gate_kernel<true, true, WARPS>
        <<<tc_grid, THREADS, 0, s>>>(params, group, h_slices, barrier);
  } else if (params.flashinfer_layout != 0) {
    qsa_verify_tc_fused_gate_kernel<false, true, WARPS>
        <<<tc_grid, THREADS, 0, s>>>(params, group, h_slices, barrier);
  } else {
    qsa_verify_tc_fused_gate_kernel<false, false, WARPS>
        <<<tc_grid, THREADS, 0, s>>>(params, group, h_slices, barrier);
  }
}

template <int WARPS>
static inline void launch_verify_tc(const MistralrsQsaVerifyTcParams &params,
                                    dim3 tc_grid,
                                    int group,
                                    int h_slices,
                                    cudaStream_t s) {
  constexpr int THREADS = WARPS * WARP;
  if (params.packed_int8 != 0) {
    qsa_verify_tc_kernel<true, true, WARPS><<<tc_grid, THREADS, 0, s>>>(params, group, h_slices);
  } else if (params.flashinfer_layout != 0) {
    qsa_verify_tc_kernel<false, true, WARPS><<<tc_grid, THREADS, 0, s>>>(params, group, h_slices);
  } else {
    qsa_verify_tc_kernel<false, false, WARPS><<<tc_grid, THREADS, 0, s>>>(params, group, h_slices);
  }
}

} // namespace verify_tc

extern "C" int32_t mistralrs_v100_qsa_grouped_max_blocks() { return PLAN_MAX_WORDS * WORD_BITS; }

extern "C" int32_t mistralrs_v100_qsa_verify_max_blocks() { return verify_tc::VERIFY_MAX_WORDS * WORD_BITS; }

extern "C" int32_t mistralrs_v100_qsa_verify_splits(
    int32_t n_seqs, int32_t q_len, int32_t q_heads, int32_t kv_heads, int32_t max_blocks) {
  if (n_seqs < 1 || q_len < 1 || kv_heads < 1 || q_heads < kv_heads || q_heads % kv_heads != 0) {
    return 1;
  }
  const int group = q_heads / kv_heads;
  const int warps = verify_tc::verify_warps_for(q_len, group);
  const int slice_rows = warps * verify_tc::VERIFY_ROWS_PER_WARP;
  const int h_slices = (q_len * group + slice_rows - 1) / slice_rows;
  const long long base_ctas = static_cast<long long>(n_seqs) * kv_heads * h_slices;
  const int max_pairs = (max_blocks + 1) / 2;
  if (max_pairs <= 1 || base_ctas >= verify_tc::VERIFY_TARGET_CTAS) {
    return 1;
  }
  long long want = (verify_tc::VERIFY_TARGET_CTAS + base_ctas - 1) / base_ctas;
  if (want > max_pairs) {
    want = max_pairs;
  }
  if (want > verify_tc::VERIFY_MAX_SPLITS) {
    want = verify_tc::VERIFY_MAX_SPLITS;
  }
  return static_cast<int32_t>(want < 1 ? 1 : want);
}

extern "C" int32_t mistralrs_v100_qsa_verify_fused_splits(
    int32_t n_seqs, int32_t q_len, int32_t q_heads, int32_t kv_heads, int32_t max_blocks) {
  if (n_seqs < 1 || q_len < 1 || kv_heads < 1 || q_heads < kv_heads || q_heads % kv_heads != 0) {
    return 0;
  }
  const int group = q_heads / kv_heads;
  const int warps = verify_tc::verify_warps_for(q_len, group);
  const int slice_rows = warps * verify_tc::VERIFY_ROWS_PER_WARP;
  const int h_slices = (q_len * group + slice_rows - 1) / slice_rows;
  const long long base_ctas = static_cast<long long>(n_seqs) * kv_heads * h_slices;
  if (base_ctas > verify_tc::VERIFY_FUSED_MAX_CTAS) {
    return 0;
  }
  const int max_pairs = (max_blocks + 1) / 2;
  if (max_pairs <= verify_tc::VERIFY_FUSED_SINGLE_SPLIT_PAIRS ||
      base_ctas > verify_tc::VERIFY_FUSED_MAX_GROUPS) {
    return 1;
  }
  long long want = verify_tc::VERIFY_FUSED_MAX_CTAS / base_ctas;
  if (want > verify_tc::VERIFY_FUSED_MAX_SPLITS) {
    want = verify_tc::VERIFY_FUSED_MAX_SPLITS;
  }
  const int useful = (max_pairs + 3) / 4;
  if (want > useful) {
    want = useful;
  }
  return static_cast<int32_t>(want < 1 ? 1 : want);
}

extern "C" int32_t mistralrs_v100_qsa_verify_plan_and_attn(
    const MistralrsQsaVerifyTcParams *params, int64_t stream) {
  if (params == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (params->n_seqs <= 0 || params->q_len <= 0) {
    return cudaSuccess;
  }
  const bool short_dense = (params->selected == nullptr || params->n_selected == nullptr);
  if (params->q_len > MAX_QUERIES || params->kv_heads < 1 ||
      params->q_heads % params->kv_heads != 0 || params->splits < 1 ||
      params->splits > verify_tc::VERIFY_MAX_SPLITS ||
      (params->splits > 1 && (params->part_acc == nullptr || params->part_ml == nullptr)) ||
      (!short_dense && (params->union_desc == nullptr || params->union_mask == nullptr ||
                        params->union_count == nullptr))) {
    return cudaErrorInvalidValue;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  MistralrsQsaVerifyTcParams lp = *params;
  if (short_dense) {
    lp.union_desc = nullptr;
    lp.union_mask = nullptr;
    lp.union_count = nullptr;
  } else {
    verify_tc::qsa_verify_plan_kernel<<<lp.n_seqs, verify_tc::VERIFY_PLAN_THREADS, 0, s>>>(
        lp.selected, lp.n_selected, lp.block_tables, lp.kv_lens, lp.union_desc, lp.union_mask,
        lp.union_count, lp.n_seqs, lp.q_len, lp.topk, lp.max_pages_per_seq, lp.block_size,
        lp.union_stride);
  }

  const int group = lp.q_heads / lp.kv_heads;
  const int warps = verify_tc::verify_warps_for(lp.q_len, group);
  const int slice_rows = warps * verify_tc::VERIFY_ROWS_PER_WARP;
  const int h_slices = (lp.q_len * group + slice_rows - 1) / slice_rows;
  const dim3 tc_grid(lp.n_seqs, lp.kv_heads * h_slices, lp.splits);
  if (warps == verify_tc::VERIFY_WARPS_8) {
    verify_tc::launch_verify_tc<verify_tc::VERIFY_WARPS_8>(lp, tc_grid, group, h_slices, s);
  } else if (warps == verify_tc::VERIFY_WARPS_6) {
    verify_tc::launch_verify_tc<verify_tc::VERIFY_WARPS_6>(lp, tc_grid, group, h_slices, s);
  } else {
    verify_tc::launch_verify_tc<verify_tc::VERIFY_WARPS_4>(lp, tc_grid, group, h_slices, s);
  }
  if (lp.splits > 1) {
    const dim3 red_grid(static_cast<unsigned int>(lp.n_seqs * lp.q_len * lp.q_heads),
                        HEAD_DIM / verify_tc::VERIFY_REDUCE_DIMS);
    verify_tc::qsa_verify_reduce_kernel<<<red_grid, verify_tc::VERIFY_REDUCE_THREADS, 0, s>>>(
        lp.part_acc, lp.part_ml, lp.union_count, lp.kv_lens, lp.q_len, lp.q_heads, lp.splits,
        static_cast<const __half *>(lp.gate), lp.gate_row_stride, lp.gate_head_stride,
        static_cast<__half *>(lp.out));
  }
  return cudaGetLastError();
}

extern "C" void mistralrs_v100_qsa_verify_fused_prewarm(int64_t stream) {
  (void)verify_tc::get_verify_fused_barrier(reinterpret_cast<cudaStream_t>(stream));
}

extern "C" int32_t mistralrs_v100_qsa_verify_fused_gate(
    const MistralrsQsaVerifyTcParams *params, int64_t stream) {
  if (params == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (params->n_seqs <= 0 || params->q_len <= 0) {
    return cudaSuccess;
  }
  if (params->selected != nullptr || params->n_selected != nullptr ||
      params->q_len > MAX_QUERIES || params->kv_heads < 1 ||
      params->q_heads % params->kv_heads != 0 || params->splits < 1 ||
      params->splits > verify_tc::VERIFY_FUSED_MAX_SPLITS ||
      (params->splits > 1 && (params->part_acc == nullptr || params->part_ml == nullptr))) {
    return cudaErrorInvalidValue;
  }
  const int group = params->q_heads / params->kv_heads;
  const int warps = verify_tc::verify_warps_for(params->q_len, group);
  const int slice_rows = warps * verify_tc::VERIFY_ROWS_PER_WARP;
  const int h_slices = (params->q_len * group + slice_rows - 1) / slice_rows;
  const long long base_ctas = static_cast<long long>(params->n_seqs) * params->kv_heads * h_slices;
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  uint32_t *barrier =
      (params->splits > 1) ? verify_tc::get_verify_fused_barrier(s) : nullptr;
  if (base_ctas * params->splits > verify_tc::VERIFY_FUSED_MAX_CTAS ||
      (params->splits > 1 &&
       (base_ctas > verify_tc::VERIFY_FUSED_MAX_GROUPS || barrier == nullptr))) {
    return mistralrs_v100_qsa_verify_plan_and_attn(params, stream);
  }
  MistralrsQsaVerifyTcParams lp = *params;
  lp.union_desc = nullptr;
  lp.union_mask = nullptr;
  lp.union_count = nullptr;
  const dim3 tc_grid(lp.n_seqs, lp.kv_heads * h_slices, lp.splits);
  if (warps == verify_tc::VERIFY_WARPS_8) {
    verify_tc::launch_verify_tc_fused<verify_tc::VERIFY_WARPS_8>(
        lp, tc_grid, group, h_slices, barrier, s);
  } else if (warps == verify_tc::VERIFY_WARPS_6) {
    verify_tc::launch_verify_tc_fused<verify_tc::VERIFY_WARPS_6>(
        lp, tc_grid, group, h_slices, barrier, s);
  } else {
    verify_tc::launch_verify_tc_fused<verify_tc::VERIFY_WARPS_4>(
        lp, tc_grid, group, h_slices, barrier, s);
  }
  return cudaGetLastError();
}

namespace qsa_dcp {

constexpr int DCP_HEAD_DIM = 256;
constexpr int DCP_LOCAL_HEADS = 6;
constexpr int DCP_RING_SLOTS = 4;
constexpr int DCP_RING_MASK = DCP_RING_SLOTS - 1;
constexpr int DCP_MAX_TOKENS = 64;
constexpr int DCP_MAX_ROWS = DCP_MAX_TOKENS * DCP_LOCAL_HEADS;
constexpr int DCP_SLOT_O_BYTES = DCP_MAX_ROWS * DCP_HEAD_DIM * sizeof(__half);
constexpr int DCP_SLOT_LSE_BYTES = DCP_MAX_ROWS * 2 * sizeof(float);
constexpr int DCP_SLOT_STRIDE = ((DCP_SLOT_O_BYTES + DCP_SLOT_LSE_BYTES + 127) / 128) * 128;
constexpr int DCP_MERGE_THREADS = 128;
constexpr int DCP_FILTER_THREADS = 256;

struct alignas(128) QsaDcpBridge {
  uint32_t seq[2];
  uint32_t pad[30];
  volatile uint32_t ready[2][DCP_RING_SLOTS];
  volatile uint32_t row_counts[2][DCP_RING_SLOTS];
  uint32_t pad2[16];
  uint8_t payload[2][DCP_RING_SLOTS][DCP_SLOT_STRIDE];
};

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const volatile uint32_t *addr) {
  uint32_t val;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
  return val;
}

__device__ __forceinline__ void st_release_sys_u32(volatile uint32_t *addr, uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(addr), "r"(val) : "memory");
}

__global__ void __launch_bounds__(DCP_FILTER_THREADS)
    qsa_dcp_filter_selected_kernel(const int32_t *__restrict__ selected, const int32_t *__restrict__ n_selected,
                                   int32_t *__restrict__ out_selected, int32_t *__restrict__ out_n_selected,
                                   int tokens, int topk, int dcp_parity) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= tokens) {
    return;
  }
  __shared__ int s_cnt;
  if (threadIdx.x == 0) {
    s_cnt = 0;
  }
  __syncthreads();
  const int n = n_selected[t];
  const int32_t *src = selected + static_cast<size_t>(t) * topk;
  int32_t *dst = out_selected + static_cast<size_t>(t) * topk;
  for (int i = threadIdx.x; i < n; i += DCP_FILTER_THREADS) {
    const int32_t blk = __ldg(src + i);
    if (blk >= 0 && (blk & 1) == dcp_parity) {
      const int pos = atomicAdd(&s_cnt, 1);
      dst[pos] = blk;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    out_n_selected[t] = s_cnt;
  }
}

__device__ __forceinline__ void merge_lse_weights(float m0, float l0, float m1, float l1, float &s0, float &s1) {
  const float m = fmaxf(m0, m1);
  const float w0 = (l0 > 0.0f) ? (l0 * __expf(fmaxf(m0 - m, -80.0f))) : 0.0f;
  const float w1 = (l1 > 0.0f) ? (l1 * __expf(fmaxf(m1 - m, -80.0f))) : 0.0f;
  const float denom = w0 + w1;
  const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  s0 = w0 * inv;
  s1 = w1 * inv;
}

__global__ void __launch_bounds__(WARP)
    qsa_dcp_merge_lse_kernel(const __half *__restrict__ o_local, const float *__restrict__ lse_local,
                             const __half *__restrict__ o_remote, const float *__restrict__ lse_remote,
                             __half *__restrict__ o_out, int rows, int island) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int lane = threadIdx.x;
  const float ml = lse_local[row * 2];
  const float ll = lse_local[row * 2 + 1];
  const float mr = lse_remote[row * 2];
  const float lr = lse_remote[row * 2 + 1];
  const float m0 = (island == 0) ? ml : mr;
  const float l0 = (island == 0) ? ll : lr;
  const float m1 = (island == 0) ? mr : ml;
  const float l1 = (island == 0) ? lr : ll;
  float s0 = 0.0f;
  float s1 = 0.0f;
  merge_lse_weights(m0, l0, m1, l1, s0, s1);

  const uint4 vl = __ldg(reinterpret_cast<const uint4 *>(o_local + static_cast<size_t>(row) * DCP_HEAD_DIM) + lane);
  const uint4 vr = __ldg(reinterpret_cast<const uint4 *>(o_remote + static_cast<size_t>(row) * DCP_HEAD_DIM) + lane);
  const uint4 v0 = (island == 0) ? vl : vr;
  const uint4 v1 = (island == 0) ? vr : vl;
  const __half2 *h0 = reinterpret_cast<const __half2 *>(&v0);
  const __half2 *h1 = reinterpret_cast<const __half2 *>(&v1);
  uint4 vo;
  __half2 *ho = reinterpret_cast<__half2 *>(&vo);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f0 = __half22float2(h0[j]);
    const float2 f1 = __half22float2(h1[j]);
    ho[j] = __floats2half2_rn(fmaf(s0, f0.x, s1 * f1.x), fmaf(s0, f0.y, s1 * f1.y));
  }
  reinterpret_cast<uint4 *>(o_out + static_cast<size_t>(row) * DCP_HEAD_DIM)[lane] = vo;
}

__global__ void __launch_bounds__(DCP_MERGE_THREADS)
    qsa_dcp_bridge_exchange_merge_kernel(QsaDcpBridge *__restrict__ bridge, const __half *__restrict__ o_local,
                                         const float *__restrict__ lse_local, __half *__restrict__ o_out, int rows,
                                         int island) {
  const int tid = threadIdx.x;
  const int peer = island ^ 1;
  __shared__ uint32_t s_seq;
  if (tid == 0) {
    s_seq = bridge->seq[island] + 1u;
    bridge->seq[island] = s_seq;
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const int slot = static_cast<int>(seq & DCP_RING_MASK);

  uint8_t *my_buf = bridge->payload[island][slot];
  uint4 *dst_o = reinterpret_cast<uint4 *>(my_buf);
  const uint4 *src_o = reinterpret_cast<const uint4 *>(o_local);
  const int total_o_vecs = rows * (DCP_HEAD_DIM / VEC);
  for (int i = tid; i < total_o_vecs; i += DCP_MERGE_THREADS) {
    dst_o[i] = __ldg(src_o + i);
  }
  float *dst_lse = reinterpret_cast<float *>(my_buf + static_cast<size_t>(rows) * DCP_HEAD_DIM * sizeof(__half));
  for (int i = tid; i < rows * 2; i += DCP_MERGE_THREADS) {
    dst_lse[i] = __ldg(lse_local + i);
  }
  __syncthreads();
  if (tid == 0) {
    bridge->row_counts[island][slot] = static_cast<uint32_t>(rows);
    __threadfence_system();
    st_release_sys_u32(&bridge->ready[island][slot], seq);
    while (ld_acquire_sys_u32(&bridge->ready[peer][slot]) != seq) {
#if __CUDA_ARCH__ >= 700
      __nanosleep(32);
#endif
    }
    __threadfence_system();
  }
  __syncthreads();

  const uint8_t *peer_buf = bridge->payload[peer][slot];
  const uint4 *rem_o = reinterpret_cast<const uint4 *>(peer_buf);
  const float *rem_lse =
      reinterpret_cast<const float *>(peer_buf + static_cast<size_t>(rows) * DCP_HEAD_DIM * sizeof(__half));
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  constexpr int WARPS = DCP_MERGE_THREADS / WARP;
  for (int row = warp; row < rows; row += WARPS) {
    const float ml = __ldg(lse_local + row * 2);
    const float ll = __ldg(lse_local + row * 2 + 1);
    const float mr = rem_lse[row * 2];
    const float lr = rem_lse[row * 2 + 1];
    const float m0 = (island == 0) ? ml : mr;
    const float l0 = (island == 0) ? ll : lr;
    const float m1 = (island == 0) ? mr : ml;
    const float l1 = (island == 0) ? lr : ll;
    float s0 = 0.0f;
    float s1 = 0.0f;
    merge_lse_weights(m0, l0, m1, l1, s0, s1);

    const uint4 vl = __ldg(src_o + static_cast<size_t>(row) * (DCP_HEAD_DIM / VEC) + lane);
    const uint4 vr = rem_o[static_cast<size_t>(row) * (DCP_HEAD_DIM / VEC) + lane];
    const uint4 v0 = (island == 0) ? vl : vr;
    const uint4 v1 = (island == 0) ? vr : vl;
    const __half2 *h0 = reinterpret_cast<const __half2 *>(&v0);
    const __half2 *h1 = reinterpret_cast<const __half2 *>(&v1);
    uint4 vo;
    __half2 *ho = reinterpret_cast<__half2 *>(&vo);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f0 = __half22float2(h0[j]);
      const float2 f1 = __half22float2(h1[j]);
      ho[j] = __floats2half2_rn(fmaf(s0, f0.x, s1 * f1.x), fmaf(s0, f0.y, s1 * f1.y));
    }
    reinterpret_cast<uint4 *>(o_out + static_cast<size_t>(row) * DCP_HEAD_DIM)[lane] = vo;
  }
}

}  // namespace qsa_dcp

extern "C" size_t mistralrs_v100_qsa_dcp_bridge_bytes() { return sizeof(qsa_dcp::QsaDcpBridge); }

extern "C" void mistralrs_v100_qsa_dcp_bridge_ptrs(void *host_bridge, uint32_t **ready_out, uint32_t **row_counts_out,
                                                   uint8_t **payload_out, size_t *slot_stride_out) {
  qsa_dcp::QsaDcpBridge *b = static_cast<qsa_dcp::QsaDcpBridge *>(host_bridge);
  *ready_out = const_cast<uint32_t *>(&b->ready[0][0]);
  *row_counts_out = const_cast<uint32_t *>(&b->row_counts[0][0]);
  *payload_out = &b->payload[0][0][0];
  *slot_stride_out = static_cast<size_t>(qsa_dcp::DCP_SLOT_STRIDE);
}

extern "C" int32_t mistralrs_v100_qsa_dcp_max_rows() { return qsa_dcp::DCP_MAX_ROWS; }

extern "C" int32_t mistralrs_v100_qsa_dcp_filter_selected(const int32_t *selected, const int32_t *n_selected,
                                                          int32_t *out_selected, int32_t *out_n_selected,
                                                          int32_t tokens, int32_t topk, int32_t dcp_parity,
                                                          int64_t stream) {
  if (tokens < 0 || topk < 1 || dcp_parity < 0 || dcp_parity > 1) {
    return cudaErrorInvalidValue;
  }
  if (tokens == 0) {
    return cudaSuccess;
  }
  qsa_dcp::qsa_dcp_filter_selected_kernel<<<tokens, qsa_dcp::DCP_FILTER_THREADS, 0,
                                            reinterpret_cast<cudaStream_t>(stream)>>>(
      selected, n_selected, out_selected, out_n_selected, tokens, topk, dcp_parity);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_qsa_dcp_merge_lse(const void *o_local, const float *lse_local, const void *o_remote,
                                                    const float *lse_remote, void *o_out, int32_t rows, int32_t island,
                                                    int64_t stream) {
  if (rows < 0 || island < 0 || island > 1) {
    return cudaErrorInvalidValue;
  }
  if (rows == 0) {
    return cudaSuccess;
  }
  qsa_dcp::qsa_dcp_merge_lse_kernel<<<rows, WARP, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half *>(o_local), lse_local, static_cast<const __half *>(o_remote), lse_remote,
      static_cast<__half *>(o_out), rows, island);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_qsa_dcp_bridge_exchange_merge(void *bridge, const void *o_local,
                                                                const float *lse_local, void *o_out, int32_t rows,
                                                                int32_t island, int64_t stream) {
  if (bridge == nullptr || rows < 0 || rows > qsa_dcp::DCP_MAX_ROWS || island < 0 || island > 1) {
    return cudaErrorInvalidValue;
  }
  if (rows == 0) {
    return cudaSuccess;
  }
  qsa_dcp::qsa_dcp_bridge_exchange_merge_kernel<<<1, qsa_dcp::DCP_MERGE_THREADS, 0,
                                                  reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<qsa_dcp::QsaDcpBridge *>(bridge), static_cast<const __half *>(o_local), lse_local,
      static_cast<__half *>(o_out), rows, island);
  return cudaGetLastError();
}
