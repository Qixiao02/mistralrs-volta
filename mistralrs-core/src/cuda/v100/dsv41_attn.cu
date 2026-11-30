// DeepSeek-V4.1 sparse MQA attention on SM70: 16 local q heads share one D512 kv vector per entry (K = V), over a window of
// up to 128 entries and up to 512 gathered compressed entries, with a per-head sink and an inverse RoPE on the output.
// Decode splits a row's entries into blocks of 16 (one CTA each, FP32 partial state) and merges them in a fixed order,
// so a row's bits depend on its own data only; prefill runs a whole row in one CTA with an online softmax.

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include "../../v100/dsv41_numerics.cuh"

namespace {

using namespace nvcuda;

constexpr int HEADS = 16;
constexpr int HALF_HEADS = 8;
constexpr int HEAD_DIM = 512;
constexpr int ROPE_DIM = 64;
constexpr int ROPE_PAIRS = ROPE_DIM / 2;
constexpr int NOPE_DIM = HEAD_DIM - ROPE_DIM;
constexpr int WINDOW = 128;
constexpr int TOPK = 512;
constexpr int BLOCK = 16;
constexpr int WINDOW_BLOCKS = WINDOW / BLOCK;
constexpr int TOPK_BLOCKS = TOPK / BLOCK;
// Decode blocks: DEC_TILES 16-entry tiles per CTA, one warp per (tile, d-slice) for QK and one warp per 32 output dims for PV.
constexpr int DEC_TILES = 4;
constexpr int DEC_ENTRIES = DEC_TILES * BLOCK;
constexpr int DEC_SLICES = 4;
constexpr int DEC_WARPS = DEC_TILES * DEC_SLICES;
constexpr int DEC_SLICE = HEAD_DIM / DEC_SLICES;
constexpr int DEC_SLICE_TILES = DEC_SLICE / 16;
constexpr int DEC_PV_DIMS = HEAD_DIM / DEC_WARPS;
constexpr int DEC_PV_TILES = DEC_PV_DIMS / 16;
constexpr int DEC_WINDOW_BLOCKS = WINDOW / DEC_ENTRIES;
constexpr int DEC_TOPK_BLOCKS = TOPK / DEC_ENTRIES;
constexpr int DEC_FULL_BLOCKS = DEC_WINDOW_BLOCKS + DEC_TOPK_BLOCKS;
// Row stride of the P tiles; the 8-half pad moves each row to other banks (a 128-byte stride would 8-way conflict).
constexpr int DEC_P_LD = DEC_ENTRIES + 8;
constexpr int WARP = 32;
constexpr int WMMA_DIM = 16;
constexpr int VEC_HALVES = 8;
constexpr int ROW_VECS = HEAD_DIM / VEC_HALVES;
constexpr int FP4_CODE_BYTES = HEAD_DIM / 2;
constexpr int FP4_SCALE_CHANNELS = 16;
constexpr int FP4_ROW_BYTES = FP4_CODE_BYTES + HEAD_DIM / FP4_SCALE_CHANNELS;
// Row stride of the kv tile in shared memory; 16 halves of padding spread the wmma fragment loads over the banks.
constexpr int KV_LD = HEAD_DIM + 16;
// Devices a process can drive; the shared memory opt-in of the decode kernel is per device.
constexpr int MAX_DEVICES = 16;
// Prefill CTAs: 8 warps and two resident CTAs per SM keep 16 warps in flight on at most 128 registers each.
constexpr int PREFILL_WARPS = 8;
constexpr int PREFILL_MIN_CTAS = 2;
// CTAs per (row, head) in the merge: each takes 512 / SPLIT dims, two per thread.
constexpr int MERGE_SPLIT = 2;
constexpr int RING_APPEND_THREADS = ROW_VECS;
// Channels per FP8 scale of the output round trip.
constexpr int FP8_GROUP = 32;
// 512^-0.5 * log2(e): scores live in the log2 domain so the softmax runs on exp2.
constexpr float SCORE_SCALE_LOG2 = 0.044194173824159216f * 1.4426950408889634f;
constexpr float LOG2E = 1.4426950408889634f;
// Probabilities scale by 2^12 before the f16 hi/lo split (keeps small ones out of the f16 subnormals); undone at the end.
constexpr float P_SCALE = 4096.0f;
constexpr float P_UNSCALE = 1.0f / 4096.0f;
constexpr float NEG_INF = -INFINITY;
// Row of an accumulator fragment element i of a 16x16 tile on Volta: base(lane) + 2 * ((i >> 1) & 1).
constexpr int ACC_ROW_STRIDE = 2;

struct Row {
  int pos;
  int win_len;
  int slot;
  int chain;
};

// ABI mirror of Dsv41AttnParams in dsv41_attn.rs.
struct Params {
  const __half *q;
  const __half *kv_new;
  __half *ring;
  const __half *comp;
  const int *topk;
  const Row *meta;
  const float *sink;
  const float *cos_sin;
  __half *out;
  float *part_acc;
  float *part_ml;
  int rows;
  int comp_cap;
  // Decode only: rotate the last 64 dims of every head of q on load (q is the raw projection), and take the output through the
  // FP8 round trip before it is stored. Both match the head_finish / fp8_roundtrip kernels bit for bit.
  int rope_q;
  int fp8_out;
};

constexpr size_t PARAMS_BYTES = 104;
static_assert(sizeof(Params) == PARAMS_BYTES, "Dsv41AttnParams layout changed");
static_assert(sizeof(Row) == 16, "Dsv41AttnRow layout changed");

// Compile-time geometry of a CTA of W warps: the warps split the head dim in whole 16-wide tiles.
template <int W> struct Geo {
  static constexpr int THREADS = W * WARP;
  static constexpr int SLICE = HEAD_DIM / W;
  static constexpr int SLICE_TILES = SLICE / WMMA_DIM;
  // Softmax work: one thread per ELEMS entries of one head, GROUP lanes per head.
  static constexpr int ELEMS = HEADS * BLOCK / THREADS;
  static constexpr int GROUP = BLOCK / ELEMS;
  // kv rows are loaded as 16-byte vectors, ROWS_PER_PASS rows at a time.
  static constexpr int ROWS_PER_PASS = THREADS / ROW_VECS;
  static constexpr int LOADS = BLOCK / ROWS_PER_PASS;
  static_assert(HEAD_DIM % (W * WMMA_DIM) == 0, "warps split the head dim in whole tiles");
  static_assert(ELEMS >= 1 && GROUP * ELEMS == BLOCK && (GROUP & (GROUP - 1)) == 0, "softmax grouping");
  static_assert(ROWS_PER_PASS * LOADS == BLOCK && ROWS_PER_PASS * ROW_VECS == THREADS, "kv load grouping");
};

// TABLE: ints of the row's top-k kept in shared memory.
template <int W, int TABLE> struct Smem {
  alignas(32) __half kv[BLOCK * KV_LD];
  alignas(32) float s[W][HEADS * BLOCK];
  alignas(32) __half p_hi[HEADS * BLOCK];
  alignas(32) __half p_lo[HEADS * BLOCK];
  alignas(16) int topk[TABLE];
  float alpha[HEADS];
  float scale[HEADS];
};

// Row of the kv tile for the window entry of age `age` (0 = the row's own token), or null when it is not live.
__device__ __forceinline__ const uint4 *window_row(const Params &p, const Row &row, int r, int age) {
  if (row.pos < 0 || age >= row.win_len) {
    return nullptr;
  }
  if (age <= row.chain) {
    return reinterpret_cast<const uint4 *>(p.kv_new + (size_t)(r - age) * HEAD_DIM);
  }
  const size_t slot_row = (size_t)row.slot * WINDOW + ((row.pos - age) & (WINDOW - 1));
  return reinterpret_cast<const uint4 *>(p.ring + slot_row * HEAD_DIM);
}

// Row of the kv tile for compressed entry number `idx`, or null when it is unreachable (negative or past the pool).
template <bool PACKED>
__device__ __forceinline__ const uint4 *comp_row(const Params &p, const Row &row, int idx) {
  if (row.pos < 0 || (unsigned)idx >= (unsigned)p.comp_cap) {
    return nullptr;
  }
  const size_t slot_row = (size_t)row.slot * p.comp_cap + idx;
  if constexpr (PACKED) {
    return reinterpret_cast<const uint4 *>(reinterpret_cast<const uint8_t *>(p.comp) + slot_row * FP4_ROW_BYTES);
  }
  return reinterpret_cast<const uint4 *>(p.comp + slot_row * HEAD_DIM);
}

// The compressed entry number comes from a shared top-k table when given, else from global memory.
template <bool PACKED>
__device__ __forceinline__ const uint4 *entry_row(const Params &p, const Row &row, int r, int blk, int e, const int *table) {
  if (blk < WINDOW_BLOCKS) {
    return window_row(p, row, r, blk * BLOCK + e);
  }
  const int at = (blk - WINDOW_BLOCKS) * BLOCK + e;
  return comp_row<PACKED>(p, row, table ? table[at] : __ldg(p.topk + (size_t)r * TOPK + at));
}

__device__ __forceinline__ uint4 fetch_kv_vec(const uint4 *src, int vec, bool packed) {
  if (!src) {
    return make_uint4(0u, 0u, 0u, 0u);
  }
  if (packed) {
    const uint8_t *row = reinterpret_cast<const uint8_t *>(src);
    const uint32_t codes = __ldg(reinterpret_cast<const uint32_t *>(row) + vec);
    const uint8_t scale = __ldg(row + FP4_CODE_BYTES + vec * VEC_HALVES / FP4_SCALE_CHANNELS);
    return make_uint4(codes, scale, 0u, 0u);
  }
  return __ldg(src + vec);
}

__device__ __forceinline__ uint32_t fp4_half_pair(uint32_t magnitudes, uint32_t codes, __half2 scale) {
  const __half lo = __ushort_as_half(((magnitudes & 0xffu) << 8) | ((codes & 0x08u) << 12));
  const __half hi = __ushort_as_half((magnitudes & 0xff00u) | ((codes & 0x80u) << 8));
  const __half2 pair = __hmul2(__halves2half2(lo, hi), scale);
  return uint32_t(__half_as_ushort(__low2half(pair))) | (uint32_t(__half_as_ushort(__high2half(pair))) << 16);
}

__device__ __forceinline__ uint4 unpack_kv_vec(uint4 data, bool packed) {
  if (!packed) {
    return data;
  }
  const uint32_t s = data.y;
  const __half scale = s < 8 ? __float2half_rn(float(s) * 0x1p-9f) : __ushort_as_half((s + 64u) << 7);
  const __half2 scale2 = __halves2half2(scale, scale);
  // E2M1 values have only high bytes in half; every nonzero scaled result is exactly representable in half.
  constexpr uint32_t LOW_MAGNITUDES = 0x3e3c3800u;
  constexpr uint32_t HIGH_MAGNITUDES = 0x46444240u;
  const uint32_t lo = __byte_perm(LOW_MAGNITUDES, HIGH_MAGNITUDES, data.x & 0x7777u);
  const uint32_t hi = __byte_perm(LOW_MAGNITUDES, HIGH_MAGNITUDES, (data.x >> 16) & 0x7777u);
  return make_uint4(fp4_half_pair(lo, data.x, scale2), fp4_half_pair(lo >> 16, data.x >> 8, scale2),
                    fp4_half_pair(hi, data.x >> 16, scale2), fp4_half_pair(hi >> 16, data.x >> 24, scale2));
}

template <int W> struct KvRegs {
  uint4 v[Geo<W>::LOADS];
};

template <int W, bool PACKED>
__device__ __forceinline__ void load_block(const Params &p, const Row &row, int r, int blk, const int *table, int tid,
                                           KvRegs<W> &regs) {
  const int vec = tid % ROW_VECS;
  const int e0 = tid / ROW_VECS;
#pragma unroll
  for (int i = 0; i < Geo<W>::LOADS; ++i) {
    const uint4 *src = entry_row<PACKED>(p, row, r, blk, e0 + i * Geo<W>::ROWS_PER_PASS, table);
    regs.v[i] = fetch_kv_vec(src, vec, PACKED && blk >= WINDOW_BLOCKS);
  }
}

template <int W, int TABLE>
__device__ __forceinline__ void store_block(Smem<W, TABLE> &sm, int tid, const KvRegs<W> &regs, bool packed) {
  const int vec = tid % ROW_VECS;
  const int e0 = tid / ROW_VECS;
#pragma unroll
  for (int i = 0; i < Geo<W>::LOADS; ++i) {
    *reinterpret_cast<uint4 *>(sm.kv + (e0 + i * Geo<W>::ROWS_PER_PASS) * KV_LD + vec * VEC_HALVES) =
        unpack_kv_vec(regs.v[i], packed);
  }
}

template <int W> using QFrags = wmma::fragment<wmma::matrix_a, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::row_major>;

template <int W, int H = HEADS, int TABLE = TOPK>
__device__ __forceinline__ void load_q(const Params &p, int r, int tid, int warp, Smem<W, TABLE> &sm,
                                       QFrags<W> (&qa)[Geo<W>::SLICE_TILES]) {
  if constexpr (H == HEADS) {
    const __half *q_row = p.q + (size_t)r * HEADS * HEAD_DIM + warp * Geo<W>::SLICE;
#pragma unroll
    for (int kk = 0; kk < Geo<W>::SLICE_TILES; ++kk) {
      wmma::load_matrix_sync(qa[kk], q_row + kk * WMMA_DIM, HEAD_DIM);
    }
  } else {
    const uint4 *q_src = reinterpret_cast<const uint4 *>(p.q + (size_t)r * H * HEAD_DIM);
    const int vec = tid % ROW_VECS;
    const int e0 = tid / ROW_VECS;
#pragma unroll
    for (int i = 0; i < Geo<W>::LOADS; ++i) {
      const int h_row = e0 + i * Geo<W>::ROWS_PER_PASS;
      *reinterpret_cast<uint4 *>(sm.kv + h_row * KV_LD + vec * VEC_HALVES) =
          h_row < H ? __ldg(q_src + h_row * ROW_VECS + vec) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < Geo<W>::SLICE_TILES; ++kk) {
      wmma::load_matrix_sync(qa[kk], sm.kv + warp * Geo<W>::SLICE + kk * WMMA_DIM, KV_LD);
    }
    __syncthreads();
  }
}

// Each warp's d-slice of S = q k^T for the 16 entries in shared memory.
template <int W, int TABLE>
__device__ __forceinline__ void qk_partial(Smem<W, TABLE> &sm, int warp, const QFrags<W> (&qa)[Geo<W>::SLICE_TILES]) {
  wmma::fragment<wmma::accumulator, WMMA_DIM, WMMA_DIM, WMMA_DIM, float> sacc;
  wmma::fill_fragment(sacc, 0.0f);
#pragma unroll
  for (int kk = 0; kk < Geo<W>::SLICE_TILES; ++kk) {
    wmma::fragment<wmma::matrix_b, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::col_major> kb;
    wmma::load_matrix_sync(kb, sm.kv + warp * Geo<W>::SLICE + kk * WMMA_DIM, KV_LD);
    wmma::mma_sync(sacc, qa[kk], kb, sacc);
  }
  wmma::store_matrix_sync(sm.s[warp], sacc, BLOCK, wmma::mem_row_major);
}

// Scores of this thread's entries in the log2 domain (-inf for dead entries), the warp partials summed in fixed order.
template <int W, int TABLE>
__device__ __forceinline__ void block_scores(const Smem<W, TABLE> &sm, int tid, const bool (&live)[Geo<W>::ELEMS], float (&s2)[Geo<W>::ELEMS]) {
  const int h = tid / Geo<W>::GROUP;
  const int c = (tid % Geo<W>::GROUP) * Geo<W>::ELEMS;
#pragma unroll
  for (int j = 0; j < Geo<W>::ELEMS; ++j) {
    const int at = h * BLOCK + c + j;
    float s = sm.s[0][at];
#pragma unroll
    for (int w = 1; w < W; ++w) {
      s += sm.s[w][at];
    }
    s2[j] = live[j] ? s * SCORE_SCALE_LOG2 : NEG_INF;
  }
}

template <int W> __device__ __forceinline__ float group_max(float v) {
#pragma unroll
  for (int off = 1; off < Geo<W>::GROUP; off <<= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, Geo<W>::GROUP));
  }
  return v;
}

template <int W> __device__ __forceinline__ float group_sum(float v) {
#pragma unroll
  for (int off = 1; off < Geo<W>::GROUP; off <<= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off, Geo<W>::GROUP);
  }
  return v;
}

// p * 2^12 as an f16 pair of (high, low) halves whose sum is the f32 value to about 22 bits.
template <int W, int TABLE>
__device__ __forceinline__ void store_probs(Smem<W, TABLE> &sm, int tid, const float (&pv)[Geo<W>::ELEMS]) {
  const int h = tid / Geo<W>::GROUP;
  const int c = (tid % Geo<W>::GROUP) * Geo<W>::ELEMS;
#pragma unroll
  for (int j = 0; j < Geo<W>::ELEMS; ++j) {
    const float a = pv[j] * P_SCALE;
    const __half hi = __float2half_rn(a);
    const __half lo = __float2half_rn(a - __half2float(hi));
    sm.p_hi[h * BLOCK + c + j] = hi;
    sm.p_lo[h * BLOCK + c + j] = lo;
  }
}

template <int W, bool PACKED>
__device__ __forceinline__ void thread_live(const Params &p, const Row &row, int r, int blk, int tid, const int *table,
                                            bool (&live)[Geo<W>::ELEMS]) {
  const int c = (tid % Geo<W>::GROUP) * Geo<W>::ELEMS;
#pragma unroll
  for (int j = 0; j < Geo<W>::ELEMS; ++j) {
    live[j] = entry_row<PACKED>(p, row, r, blk, c + j, table) != nullptr;
  }
}

__device__ __forceinline__ size_t block_index(int r, int n_blocks, int blk) {
  return (size_t)r * n_blocks + blk;
}

constexpr int DEC_THREADS = DEC_WARPS * WARP;
constexpr int DEC_ROWS_PER_PASS = DEC_THREADS / ROW_VECS;
constexpr int DEC_LOADS = DEC_ENTRIES / DEC_ROWS_PER_PASS;
static_assert(DEC_ROWS_PER_PASS * ROW_VECS == DEC_THREADS && DEC_LOADS * DEC_ROWS_PER_PASS == DEC_ENTRIES, "kv load grouping");
static_assert(DEC_ENTRIES == 2 * WARP, "the softmax gives each lane two entries of a head");
static_assert(DEC_WARPS == HEADS, "the softmax gives each head a warp");

struct DecodeSmem {
  alignas(32) __half kv[DEC_ENTRIES * KV_LD];
  // q for the QK fragments; once every warp has its S partial in registers the same bytes take the partials.
  union {
    alignas(32) __half q[HEADS * KV_LD];
    alignas(32) float s[DEC_WARPS][HEADS * BLOCK];
  } qs;
  alignas(32) __half p_hi[HEADS * DEC_P_LD];
  alignas(32) __half p_lo[HEADS * DEC_P_LD];
  unsigned char live[DEC_ENTRIES];
};
constexpr size_t DECODE_SMEM_BYTES = sizeof(DecodeSmem);
static_assert(DECODE_SMEM_BYTES <= 96 * 1024, "decode block exceeds the Volta shared memory ceiling");
static_assert(sizeof(float) * DEC_WARPS * HEADS * BLOCK <= sizeof(__half) * HEADS * KV_LD, "S partials fit over q");
constexpr int DEC_Q_LOADS = HEADS / DEC_ROWS_PER_PASS;
// 16-byte vectors of a head row before the RoPE channels, and the rotated pairs one such vector holds.
constexpr int ROPE_FIRST_VEC = NOPE_DIM / VEC_HALVES;
constexpr int ROPE_VEC_PAIRS = VEC_HALVES / 2;

// The RoPE pairs of the 16-byte vector `v` (eight halves), rounded back to f16 like head_finish stores them.
__device__ __forceinline__ uint4 rotate_q_vec(uint4 v, const float4 &cos4, const float4 &sin4) {
  uint32_t words[ROPE_VEC_PAIRS] = {v.x, v.y, v.z, v.w};
  const float cosines[ROPE_VEC_PAIRS] = {cos4.x, cos4.y, cos4.z, cos4.w};
  const float sines[ROPE_VEC_PAIRS] = {sin4.x, sin4.y, sin4.z, sin4.w};
#pragma unroll
  for (int j = 0; j < ROPE_VEC_PAIRS; ++j) {
    const __half2 pair = *reinterpret_cast<const __half2 *>(&words[j]);
    float x0 = __low2float(pair);
    float x1 = __high2float(pair);
    dsv41_num::rope_pair(x0, x1, make_float2(cosines[j], sines[j]), false);
    const __half2 rotated = __floats2half2_rn(x0, x1);
    words[j] = *reinterpret_cast<const uint32_t *>(&rotated);
  }
  return make_uint4(words[0], words[1], words[2], words[3]);
}

// One CTA = a block of 64 entries of one row for all H heads. QK: warp (tile t, d-slice k) multiplies its 16 entries by
// 128 dims of q; the four slices of a tile sum in fixed order. The softmax of the block runs in the log2 domain, one warp
// per head; PV gives each warp 32 output dims over all 64 entries. The partial (max, sum, acc[16][512]) goes to the merge.
template <bool PACKED = false, int H = HEADS>
__global__ void __launch_bounds__(DEC_THREADS, 1) attn_decode_kernel(const Params p, int n_blocks) {
  extern __shared__ __align__(32) unsigned char smem_raw[];
  DecodeSmem &sm = *reinterpret_cast<DecodeSmem *>(smem_raw);
  const int blk = blockIdx.x;
  const int r = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const Row row = p.meta[r];
  float2 *part_ml = reinterpret_cast<float2 *>(p.part_ml);

  const int vec = tid % ROW_VECS;
  const int e0 = tid / ROW_VECS;
  uint4 q_loaded[DEC_Q_LOADS];
  const uint4 *q_src = reinterpret_cast<const uint4 *>(p.q + (size_t)r * H * HEAD_DIM) + e0 * ROW_VECS + vec;
#pragma unroll
  for (int i = 0; i < DEC_Q_LOADS; ++i) {
    q_loaded[i] = (e0 + i * DEC_ROWS_PER_PASS < H) ? __ldg(q_src + i * DEC_ROWS_PER_PASS * ROW_VECS)
                                                   : make_uint4(0u, 0u, 0u, 0u);
  }
  // The threads that hold RoPE channels of q fetch their rotation (four cosines and four sines) with the other loads.
  const bool rotates_q = p.rope_q != 0 && vec >= ROPE_FIRST_VEC && row.pos >= 0;
  float4 cos4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 sin4 = cos4;
  if (rotates_q) {
    const float *table = p.cos_sin + (size_t)row.pos * ROPE_DIM + (vec - ROPE_FIRST_VEC) * ROPE_VEC_PAIRS;
    cos4 = __ldg(reinterpret_cast<const float4 *>(table));
    sin4 = __ldg(reinterpret_cast<const float4 *>(table + ROPE_PAIRS));
  }
  int idx[DEC_LOADS] = {};
  if (blk >= DEC_WINDOW_BLOCKS) {
    const int *topk_row = p.topk + (size_t)r * TOPK + (blk - DEC_WINDOW_BLOCKS) * DEC_ENTRIES + e0;
#pragma unroll
    for (int i = 0; i < DEC_LOADS; ++i) {
      idx[i] = __ldg(topk_row + i * DEC_ROWS_PER_PASS);
    }
  }
  uint4 loaded[DEC_LOADS];
  bool any_live = false;
  const bool packed = PACKED && blk >= DEC_WINDOW_BLOCKS;
#pragma unroll
  for (int i = 0; i < DEC_LOADS; ++i) {
    const int e = e0 + i * DEC_ROWS_PER_PASS;
    const uint4 *src = blk < DEC_WINDOW_BLOCKS ? window_row(p, row, r, blk * DEC_ENTRIES + e)
                                               : comp_row<PACKED>(p, row, idx[i]);
    loaded[i] = fetch_kv_vec(src, vec, packed);
    any_live |= src != nullptr;
    if (vec == 0) {
      sm.live[e] = src != nullptr;
    }
  }
  if (!__syncthreads_or(any_live)) {
    if (tid < H) {
      part_ml[block_index(r, n_blocks, blk) * HEADS + tid] = make_float2(NEG_INF, 0.0f);
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < DEC_LOADS; ++i) {
    *reinterpret_cast<uint4 *>(sm.kv + (e0 + i * DEC_ROWS_PER_PASS) * KV_LD + vec * VEC_HALVES) =
        unpack_kv_vec(loaded[i], packed);
  }
#pragma unroll
  for (int i = 0; i < DEC_Q_LOADS; ++i) {
    const int h_row = e0 + i * DEC_ROWS_PER_PASS;
    *reinterpret_cast<uint4 *>(sm.qs.q + h_row * KV_LD + vec * VEC_HALVES) =
        (rotates_q && h_row < H) ? rotate_q_vec(q_loaded[i], cos4, sin4) : q_loaded[i];
  }
  __syncthreads();

  const int tile = warp / DEC_SLICES;
  const int slice = warp % DEC_SLICES;
  wmma::fragment<wmma::accumulator, WMMA_DIM, WMMA_DIM, WMMA_DIM, float> sacc[2];
  wmma::fill_fragment(sacc[0], 0.0f);
  wmma::fill_fragment(sacc[1], 0.0f);
#pragma unroll
  for (int kk = 0; kk < DEC_SLICE_TILES; ++kk) {
    wmma::fragment<wmma::matrix_a, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::row_major> qa;
    wmma::fragment<wmma::matrix_b, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::col_major> kb;
    wmma::load_matrix_sync(qa, sm.qs.q + slice * DEC_SLICE + kk * WMMA_DIM, KV_LD);
    wmma::load_matrix_sync(kb, sm.kv + tile * BLOCK * KV_LD + slice * DEC_SLICE + kk * WMMA_DIM, KV_LD);
    wmma::mma_sync(sacc[kk % 2], qa, kb, sacc[kk % 2]);
  }
#pragma unroll
  for (int i = 0; i < sacc[0].num_elements; ++i) {
    sacc[0].x[i] += sacc[1].x[i];
  }
  __syncthreads();
  wmma::store_matrix_sync(sm.qs.s[warp], sacc[0], BLOCK, wmma::mem_row_major);
  __syncthreads();

  {
    const int h = warp;
    if (h < H) {
      float s2[2];
      float m = NEG_INF;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int c = lane * 2 + j;
        const int at = h * BLOCK + c % BLOCK;
        const int base = (c / BLOCK) * DEC_SLICES;
        float s = sm.qs.s[base][at];
#pragma unroll
        for (int k = 1; k < DEC_SLICES; ++k) {
          s += sm.qs.s[base + k][at];
        }
        s2[j] = sm.live[c] ? s * SCORE_SCALE_LOG2 : NEG_INF;
        m = fmaxf(m, s2[j]);
      }
#pragma unroll
      for (int off = 1; off < WARP; off <<= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
      }
      float pv[2];
      float l = 0.0f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        pv[j] = exp2f(s2[j] - m);
        l += pv[j];
        const float a = pv[j] * P_SCALE;
        const __half hi = __float2half_rn(a);
        sm.p_hi[h * DEC_P_LD + lane * 2 + j] = hi;
        sm.p_lo[h * DEC_P_LD + lane * 2 + j] = __float2half_rn(a - __half2float(hi));
      }
#pragma unroll
      for (int off = 1; off < WARP; off <<= 1) {
        l += __shfl_xor_sync(0xffffffffu, l, off);
      }
      if (lane == 0) {
        part_ml[block_index(r, n_blocks, blk) * HEADS + h] = make_float2(m, l);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        sm.p_hi[h * DEC_P_LD + lane * 2 + j] = __float2half_rn(0.0f);
        sm.p_lo[h * DEC_P_LD + lane * 2 + j] = __float2half_rn(0.0f);
      }
    }
  }
  __syncthreads();

  wmma::fragment<wmma::accumulator, WMMA_DIM, WMMA_DIM, WMMA_DIM, float> oacc[DEC_PV_TILES];
#pragma unroll
  for (int j = 0; j < DEC_PV_TILES; ++j) {
    wmma::fill_fragment(oacc[j], 0.0f);
  }
#pragma unroll
  for (int kt = 0; kt < DEC_TILES; ++kt) {
    wmma::fragment<wmma::matrix_a, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::row_major> a_hi;
    wmma::fragment<wmma::matrix_a, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::row_major> a_lo;
    wmma::load_matrix_sync(a_lo, sm.p_lo + kt * BLOCK, DEC_P_LD);
    wmma::load_matrix_sync(a_hi, sm.p_hi + kt * BLOCK, DEC_P_LD);
#pragma unroll
    for (int j = 0; j < DEC_PV_TILES; ++j) {
      wmma::fragment<wmma::matrix_b, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::row_major> vb;
      wmma::load_matrix_sync(vb, sm.kv + kt * BLOCK * KV_LD + warp * DEC_PV_DIMS + j * WMMA_DIM, KV_LD);
      wmma::mma_sync(oacc[j], a_lo, vb, oacc[j]);
      wmma::mma_sync(oacc[j], a_hi, vb, oacc[j]);
    }
  }
  float *acc_out = p.part_acc + block_index(r, n_blocks, blk) * HEADS * HEAD_DIM + warp * DEC_PV_DIMS;
#pragma unroll
  for (int j = 0; j < DEC_PV_TILES; ++j) {
    wmma::store_matrix_sync(acc_out + j * WMMA_DIM, oacc[j], HEAD_DIM, wmma::mem_row_major);
  }
}

// Inverse RoPE of the pair (x0, x1) at dim `dim` >= NOPE_DIM, by the conjugate of the table's rotation for `pos`.
__device__ __forceinline__ void inverse_rope(const Params &p, int pos, int dim, float &x0, float &x1) {
  const int pair = (dim - NOPE_DIM) / 2;
  const float *table = p.cos_sin + (size_t)pos * ROPE_DIM;
  const float c = __ldg(table + pair);
  const float s = __ldg(table + ROPE_PAIRS + pair);
  const float y0 = fmaf(x0, c, x1 * s);
  const float y1 = fmaf(x1, c, -(x0 * s));
  x0 = y0;
  x1 = y1;
}

// One CTA = half of one head's 512 dims for one row: blocks merge in index order, the sink joins the max, then the
// inverse RoPE on the last 64 dims; the same CTAs append this row's kv to the ring once every block has read it.
template <int N_BLOCKS, int SPLIT, int H = HEADS>
__global__ void __launch_bounds__(HEAD_DIM / 2 / SPLIT) attn_merge_kernel(const Params p) {
  constexpr int THREADS = HEAD_DIM / 2 / SPLIT;
  constexpr int APPEND_HALVES = HEAD_DIM / (H * SPLIT);
  constexpr int APPEND_VECS = APPEND_HALVES / VEC_HALVES;
  static_assert(APPEND_VECS >= 1 && APPEND_VECS * VEC_HALVES * H * SPLIT == HEAD_DIM, "ring append split");
  const int r = blockIdx.y;
  const int h = blockIdx.x / SPLIT;
  const int part = blockIdx.x % SPLIT;
  const int tid = threadIdx.x;
  const Row row = p.meta[r];
  const int dim = (part * THREADS + tid) * 2;

  if (p.ring != nullptr && row.pos >= 0 && tid < APPEND_VECS) {
    const int chunk = blockIdx.x * APPEND_HALVES;
    const uint4 v = *reinterpret_cast<const uint4 *>(p.kv_new + (size_t)r * HEAD_DIM + chunk + tid * VEC_HALVES);
    const size_t slot_row = (size_t)row.slot * WINDOW + (row.pos & (WINDOW - 1));
    *reinterpret_cast<uint4 *>(p.ring + slot_row * HEAD_DIM + chunk + tid * VEC_HALVES) = v;
  }

  const float2 *ml = reinterpret_cast<const float2 *>(p.part_ml) + block_index(r, N_BLOCKS, 0) * HEADS + h;
  float m[N_BLOCKS];
  float l[N_BLOCKS];
  float entries_max = NEG_INF;
#pragma unroll
  for (int b = 0; b < N_BLOCKS; ++b) {
    const float2 v = __ldg(ml + (size_t)b * HEADS);
    m[b] = v.x;
    l[b] = v.y;
    entries_max = fmaxf(entries_max, v.x);
  }
  __half2 result = __floats2half2_rn(0.0f, 0.0f);
  if (row.pos >= 0 && entries_max != NEG_INF) {
    const float sink2 = p.sink[h] * LOG2E;
    const float top = fmaxf(entries_max, sink2);
    const float2 *acc_in = reinterpret_cast<const float2 *>(p.part_acc + block_index(r, N_BLOCKS, 0) * HEADS * HEAD_DIM +
                                                          (size_t)h * HEAD_DIM + dim);
    float den = 0.0f;
    float2 acc = make_float2(0.0f, 0.0f);
    float w[N_BLOCKS];
#pragma unroll
    for (int b = 0; b < N_BLOCKS; ++b) {
      w[b] = m[b] == NEG_INF ? 0.0f : exp2f(m[b] - top);
    }
    float2 loaded[N_BLOCKS] = {};
#pragma unroll
    for (int b = 0; b < N_BLOCKS; ++b) {
      if (m[b] != NEG_INF) {
        loaded[b] = __ldg(acc_in + (size_t)b * (HEADS * HEAD_DIM / 2));
      }
    }
#pragma unroll
    for (int b = 0; b < N_BLOCKS; ++b) {
      if (m[b] != NEG_INF) {
        den = fmaf(w[b], l[b], den);
        acc.x = fmaf(w[b], loaded[b].x, acc.x);
        acc.y = fmaf(w[b], loaded[b].y, acc.y);
      }
    }
    den += exp2f(sink2 - top);
    const float scale = P_UNSCALE * __fdiv_rn(1.0f, den);
    float x0 = acc.x * scale;
    float x1 = acc.y * scale;
    if (dim >= NOPE_DIM) {
      inverse_rope(p, row.pos, dim, x0, x1);
    }
    result = __floats2half2_rn(x0, x1);
  }
  if (p.fp8_out != 0) {
    // Groups of 32 dims are 16 threads aligned inside a warp, and every lane of the CTA reaches this point.
    float rounded[2] = {__low2float(result), __high2float(result)};
    dsv41_num::fp8_roundtrip<2, FP8_GROUP / 2>(rounded);
    result = __floats2half2_rn(rounded[0], rounded[1]);
  }
  *reinterpret_cast<__half2 *>(p.out + ((size_t)r * H + h) * HEAD_DIM + dim) = result;
}

__device__ __forceinline__ unsigned pack_half2(float a, float b) {
  const __half2 v = __floats2half2_rn(a, b);
  return *reinterpret_cast<const unsigned *>(&v);
}

// Row of a 16x16 accumulator tile held by this lane for element i, see ACC_ROW_STRIDE.
__device__ __forceinline__ int acc_row_base(int lane) {
  return (lane & 1) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4;
}

// One CTA = one whole row: its live blocks stream through one online softmax with the PV accumulators held in registers.
template <int W, bool PACKED = false, int H = HEADS>
__global__ void __launch_bounds__(Geo<W>::THREADS, PREFILL_MIN_CTAS) attn_prefill_kernel(const Params p) {
  using G = Geo<W>;
  __shared__ Smem<W, TOPK> sm;
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const Row row = p.meta[r];
  __half *out_row = p.out + (size_t)r * H * HEAD_DIM;
  const bool has_topk = p.topk != nullptr && p.comp != nullptr;

  if (row.pos < 0) {
    for (int i = tid; i < H * HEAD_DIM / VEC_HALVES; i += G::THREADS) {
      reinterpret_cast<uint4 *>(out_row)[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  if (has_topk) {
    for (int i = tid; i < TOPK / 4; i += G::THREADS) {
      reinterpret_cast<int4 *>(sm.topk)[i] = __ldg(reinterpret_cast<const int4 *>(p.topk + (size_t)r * TOPK) + i);
    }
  }
  __syncthreads();

  // Live blocks as a bit set: window blocks from the window length, compressed blocks from their entries.
  uint64_t blocks = 0;
  for (int b = 0; b < WINDOW_BLOCKS; ++b) {
    if (b * BLOCK < row.win_len) {
      blocks |= uint64_t(1) << b;
    }
  }
  if (has_topk) {
    for (int b = 0; b < TOPK_BLOCKS; ++b) {
      bool any = false;
      for (int e = 0; e < BLOCK; ++e) {
        any |= (unsigned)sm.topk[b * BLOCK + e] < (unsigned)p.comp_cap;
      }
      if (any) {
        blocks |= uint64_t(1) << (WINDOW_BLOCKS + b);
      }
    }
  }
  const int *table = has_topk ? sm.topk : nullptr;

  QFrags<W> qa[G::SLICE_TILES];
  load_q<W, H>(p, r, tid, warp, sm, qa);
  wmma::fragment<wmma::accumulator, WMMA_DIM, WMMA_DIM, WMMA_DIM, float> acc[G::SLICE_TILES];
#pragma unroll
  for (int t = 0; t < G::SLICE_TILES; ++t) {
    wmma::fill_fragment(acc[t], 0.0f);
  }
  const int h = tid / G::GROUP;
  float m_run = NEG_INF;
  float l_run = 0.0f;
  const int row_base = acc_row_base(lane);

  int cur = blocks ? __ffsll((long long)blocks) - 1 : -1;
  KvRegs<W> regs;
  if (cur >= 0) {
    load_block<W, PACKED>(p, row, r, cur, table, tid, regs);
  }
  while (cur >= 0) {
    blocks &= blocks - 1;
    const int next = blocks ? __ffsll((long long)blocks) - 1 : -1;
    __syncthreads();
    store_block<W>(sm, tid, regs, PACKED && cur >= WINDOW_BLOCKS);
    if (next >= 0) {
      load_block<W, PACKED>(p, row, r, next, table, tid, regs);
    }
    __syncthreads();
    qk_partial<W>(sm, warp, qa);
    __syncthreads();

    float alpha;
    {
      bool live[G::ELEMS];
      thread_live<W, PACKED>(p, row, r, cur, tid, table, live);
      float s2[G::ELEMS];
      block_scores<W>(sm, tid, live, s2);
      float m_blk = NEG_INF;
#pragma unroll
      for (int j = 0; j < G::ELEMS; ++j) {
        m_blk = fmaxf(m_blk, s2[j]);
      }
      m_blk = group_max<W>(m_blk);
      const float m_new = fmaxf(m_run, m_blk);
      alpha = exp2f(m_run - m_new);
      float pv[G::ELEMS];
      float l_blk = 0.0f;
#pragma unroll
      for (int j = 0; j < G::ELEMS; ++j) {
        pv[j] = exp2f(s2[j] - m_new);
        l_blk += pv[j];
      }
      l_blk = group_sum<W>(l_blk);
      l_run = fmaf(l_run, alpha, l_blk);
      m_run = m_new;
      store_probs<W>(sm, tid, pv);
      if (tid % G::GROUP == 0) {
        sm.alpha[h] = alpha;
      }
    }
    __syncthreads();

    const float alpha_lo = sm.alpha[row_base];
    const float alpha_hi = sm.alpha[row_base + ACC_ROW_STRIDE];
    wmma::fragment<wmma::matrix_a, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::row_major> a_hi;
    wmma::fragment<wmma::matrix_a, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::row_major> a_lo;
    wmma::load_matrix_sync(a_hi, sm.p_hi, BLOCK);
    wmma::load_matrix_sync(a_lo, sm.p_lo, BLOCK);
#pragma unroll
    for (int t = 0; t < G::SLICE_TILES; ++t) {
#pragma unroll
      for (int i = 0; i < acc[t].num_elements; ++i) {
        acc[t].x[i] *= ((i >> 1) & 1) ? alpha_hi : alpha_lo;
      }
      wmma::fragment<wmma::matrix_b, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::row_major> vb;
      wmma::load_matrix_sync(vb, sm.kv + warp * G::SLICE + t * WMMA_DIM, KV_LD);
      wmma::mma_sync(acc[t], a_lo, vb, acc[t]);
      wmma::mma_sync(acc[t], a_hi, vb, acc[t]);
    }
    cur = next;
  }

  // Per head: the sink joins the max, then o = acc * 2^-12 * w / den with w the rescale to the joint max.
  if (tid % G::GROUP == 0) {
    float scale = 0.0f;
    if (h < H && m_run != NEG_INF) {
      const float sink2 = p.sink[h] * LOG2E;
      const float top = fmaxf(m_run, sink2);
      const float w = exp2f(m_run - top);
      const float den = fmaf(l_run, w, exp2f(sink2 - top));
      scale = P_UNSCALE * w * __fdiv_rn(1.0f, den);
    }
    sm.scale[h] = scale;
  }
  __syncthreads();
  const int out_row_in_tile = lane / 2;
  const int out_col = (lane & 1) * 8;
  const float scale = sm.scale[out_row_in_tile];
#pragma unroll
  for (int t = 0; t < G::SLICE_TILES; ++t) {
    wmma::store_matrix_sync(sm.s[warp], acc[t], WMMA_DIM, wmma::mem_row_major);
    __syncwarp();
    const int dim = warp * G::SLICE + t * WMMA_DIM + out_col;
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x[i] = sm.s[warp][out_row_in_tile * WMMA_DIM + out_col + i] * scale;
    }
    if (dim >= NOPE_DIM) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        inverse_rope(p, row.pos, dim + i, x[i], x[i + 1]);
      }
    }
    const uint4 packed = make_uint4(pack_half2(x[0], x[1]), pack_half2(x[2], x[3]), pack_half2(x[4], x[5]), pack_half2(x[6], x[7]));
    if (out_row_in_tile < H) {
      *reinterpret_cast<uint4 *>(out_row + (size_t)out_row_in_tile * HEAD_DIM + dim) = packed;
    }
    __syncwarp();
  }
}

// After a prompt chunk: the last min(rows, 128) rows land in their ring slots (consecutive positions, so slots differ).
__global__ void __launch_bounds__(RING_APPEND_THREADS) ring_append_kernel(const Params p, int first_row) {
  const int r = first_row + blockIdx.x;
  const Row row = p.meta[r];
  if (row.pos < 0) {
    return;
  }
  const size_t slot_row = (size_t)row.slot * WINDOW + (row.pos & (WINDOW - 1));
  reinterpret_cast<uint4 *>(p.ring + slot_row * HEAD_DIM)[threadIdx.x] =
      reinterpret_cast<const uint4 *>(p.kv_new + (size_t)r * HEAD_DIM)[threadIdx.x];
}

int launch_status() {
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? 0 : static_cast<int>(err);
}

} // namespace

extern "C" int mistralrs_v100_dsv41_attn_supported(int32_t heads, int32_t head_dim, int32_t topk_width) {
  return (heads == HEADS || heads == HALF_HEADS) && head_dim == HEAD_DIM && (topk_width == 0 || topk_width == TOPK);
}

extern "C" int mistralrs_v100_dsv41_attn_workspace_bytes(int32_t rows, int32_t has_topk, int64_t *acc_bytes,
                                                        int64_t *ml_bytes) {
  if (rows < 0 || acc_bytes == nullptr || ml_bytes == nullptr) {
    return -1;
  }
  const int64_t blocks = has_topk ? DEC_FULL_BLOCKS : DEC_WINDOW_BLOCKS;
  *acc_bytes = (int64_t)rows * blocks * HEADS * HEAD_DIM * (int64_t)sizeof(float);
  *ml_bytes = (int64_t)rows * blocks * HEADS * 2 * (int64_t)sizeof(float);
  return 0;
}

namespace {

template <bool PACKED, int H = HEADS> int launch_decode(const Params *params, int64_t stream) {
  if (params == nullptr || params->rows <= 0 || params->part_acc == nullptr || params->part_ml == nullptr) {
    return -1;
  }
  const Params p = *params;
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool has_topk = p.topk != nullptr && p.comp != nullptr;
  const int n_blocks = has_topk ? DEC_FULL_BLOCKS : DEC_WINDOW_BLOCKS;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= MAX_DEVICES) {
    return -1;
  }
  static std::atomic<bool> opted_in[MAX_DEVICES];
  if (!opted_in[device].load()) {
    const cudaError_t err = cudaFuncSetAttribute(attn_decode_kernel<PACKED, H>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 static_cast<int>(DECODE_SMEM_BYTES));
    if (err != cudaSuccess) {
      return static_cast<int>(err);
    }
    opted_in[device].store(true);
  }
  attn_decode_kernel<PACKED, H><<<dim3(n_blocks, p.rows), DEC_THREADS, DECODE_SMEM_BYTES, s>>>(p, n_blocks);
  const dim3 merge_grid(H * MERGE_SPLIT, p.rows);
  constexpr int MERGE_THREADS = HEAD_DIM / 2 / MERGE_SPLIT;
  if (has_topk) {
    attn_merge_kernel<DEC_FULL_BLOCKS, MERGE_SPLIT, H><<<merge_grid, MERGE_THREADS, 0, s>>>(p);
  } else {
    attn_merge_kernel<DEC_WINDOW_BLOCKS, MERGE_SPLIT, H><<<merge_grid, MERGE_THREADS, 0, s>>>(p);
  }
  return launch_status();
}

template <bool PACKED, int H = HEADS> int launch_prefill(const Params *params, int64_t stream) {
  if (params == nullptr || params->rows <= 0) {
    return -1;
  }
  const Params p = *params;
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  attn_prefill_kernel<PREFILL_WARPS, PACKED, H><<<p.rows, Geo<PREFILL_WARPS>::THREADS, 0, s>>>(p);
  if (p.ring != nullptr) {
    const int tail = p.rows < WINDOW ? p.rows : WINDOW;
    ring_append_kernel<<<tail, RING_APPEND_THREADS, 0, s>>>(p, p.rows - tail);
  }
  return launch_status();
}

// PairFast multi-query prefill: 16 warps (2 warp-groups of 8 warps), double-buffered KV in dynamic SMEM,
// named bar.sync per warp-group so Q0/Q1 overlap QK/Softmax/PV with only 1 CTA-wide barrier per block.
constexpr int PAIR_QUERIES = 2;
constexpr int PAIR_GROUP_WARPS = PREFILL_WARPS;
constexpr int PAIR_WARPS = PAIR_QUERIES * PAIR_GROUP_WARPS;
constexpr int PAIR_THREADS = PAIR_WARPS * WARP;
constexpr int PAIR_MIN_CTAS = 1;
constexpr int PAIR_ROWS_PER_PASS = PAIR_THREADS / ROW_VECS;
constexpr int PAIR_LOADS = BLOCK / PAIR_ROWS_PER_PASS;
constexpr int PAIR_UNION_CAP = PAIR_QUERIES * TOPK;
static_assert(PAIR_ROWS_PER_PASS * PAIR_LOADS == BLOCK && PAIR_ROWS_PER_PASS * ROW_VECS == PAIR_THREADS,
              "pairfast kv load grouping");

__device__ __forceinline__ void pair_wg_sync(int qg) {
  if (qg == 0) {
    asm volatile("bar.sync 1, 256;" ::: "memory");
  } else {
    asm volatile("bar.sync 2, 256;" ::: "memory");
  }
}

struct PairSmem {
  alignas(32) __half kv0[BLOCK * KV_LD];
  union {
    alignas(32) __half kv1[BLOCK * KV_LD];
    struct {
      alignas(16) int topk0[TOPK];
      alignas(16) int topk1[TOPK];
      alignas(16) int b_prefix[TOPK];
      alignas(16) int b_only[TOPK];
    } merge;
  } stage1;
  alignas(32) float s[PAIR_QUERIES][PAIR_GROUP_WARPS][HEADS * BLOCK];
  alignas(32) __half p_hi[PAIR_QUERIES][HEADS * BLOCK];
  alignas(32) __half p_lo[PAIR_QUERIES][HEADS * BLOCK];
  alignas(16) int union_idx[PAIR_UNION_CAP];
  alignas(16) uint8_t union_mask[PAIR_UNION_CAP];
  float alpha[PAIR_QUERIES][HEADS];
  float scale[PAIR_QUERIES][HEADS];
  int warp_scan[PAIR_WARPS];
  Row row[PAIR_QUERIES];
  int na;
  int nb;
  int union_len;
  int win_union_len;
  int win_blocks;
  int total_blocks;
  int flags;
};
static_assert(sizeof(PairSmem) <= 65536, "PairSmem must fit <= 64 KiB dynamic SMEM");

constexpr int PAIR_FLAG_VALID0 = 1;
constexpr int PAIR_FLAG_VALID1 = 2;
constexpr int PAIR_FLAG_SAME_SLOT = 4;
constexpr int PAIR_FLAG_CONSEC = 8;
constexpr int PAIR_FLAG_INCLUDE_WIN = 16;

__device__ __forceinline__ int smem_lower_bound(const int *arr, int n, int target) {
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

__device__ __forceinline__ const uint4 *pair_entry_row(const Params &p, const Row &row0, const Row &row1, int r0,
                                                       int r1, bool pair_consecutive, bool include_win,
                                                       int win_union_len, int win_blocks, int blk, int e,
                                                       const int *union_idx, int union_len, bool packed_comp,
                                                       uint8_t &mask_out) {
  if (include_win && blk < win_blocks) {
    const int u = blk * BLOCK + e;
    if (u >= win_union_len) {
      mask_out = 0;
      return nullptr;
    }
    if (pair_consecutive) {
      const bool live0 = (u >= 1) && ((u - 1) < row0.win_len);
      const bool live1 = (u < row1.win_len);
      mask_out = (live0 ? 1u : 0u) | (live1 ? 2u : 0u);
      if (mask_out == 0) {
        return nullptr;
      }
      return (u == 0) ? window_row(p, row1, r1, 0) : window_row(p, row0, r0, u - 1);
    }
    if (u < row0.win_len) {
      mask_out = 1u;
      return window_row(p, row0, r0, u);
    }
    const int age1 = u - row0.win_len;
    if (row1.pos >= 0 && age1 < row1.win_len) {
      mask_out = 2u;
      return window_row(p, row1, r1, age1);
    }
    mask_out = 0;
    return nullptr;
  }
  const int comp_at = (blk - (include_win ? win_blocks : 0)) * BLOCK + e;
  if (comp_at < 0 || comp_at >= union_len) {
    mask_out = 0;
    return nullptr;
  }
  const int idx = union_idx[comp_at];
  if ((unsigned)idx >= (unsigned)p.comp_cap) {
    mask_out = 0;
    return nullptr;
  }
  const int slot = (row0.pos >= 0) ? row0.slot : row1.slot;
  const size_t slot_row = (size_t)slot * p.comp_cap + idx;
  mask_out = 3u;
  if (packed_comp) {
    return reinterpret_cast<const uint4 *>(reinterpret_cast<const uint8_t *>(p.comp) + slot_row * FP4_ROW_BYTES);
  }
  return reinterpret_cast<const uint4 *>(p.comp + slot_row * HEAD_DIM);
}

template <bool PACKED, int H, bool OUTPUT_LSE>
__global__ void __launch_bounds__(PAIR_THREADS, PAIR_MIN_CTAS)
    attn_prefill_pairfast_kernel(const Params p, float *dcp_lse, int include_window_sink) {
  using G = Geo<PAIR_GROUP_WARPS>;
  extern __shared__ uint8_t raw_pair_smem[];
  PairSmem &sm = *reinterpret_cast<PairSmem *>(raw_pair_smem);

  const int r0 = blockIdx.x * PAIR_QUERIES;
  const int r1 = r0 + 1;
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int qg = warp / PAIR_GROUP_WARPS;
  const int q_warp = warp % PAIR_GROUP_WARPS;
  const int q_tid = q_warp * WARP + lane;
  const int qr = (qg == 0) ? r0 : r1;

  if (tid == 0) {
    const Row r_a = p.meta[r0];
    const Row r_b = (r1 < p.rows) ? p.meta[r1] : Row{-1, 0, 0, 0};
    sm.row[0] = r_a;
    sm.row[1] = r_b;
    const bool v0 = r_a.pos >= 0;
    const bool v1 = (r1 < p.rows) && (r_b.pos >= 0);
    const bool ss = v0 && v1 && (r_a.slot == r_b.slot);
    const bool cc = ss && (r_b.pos == r_a.pos + 1);
    const bool iw = include_window_sink != 0;
    sm.flags = (v0 ? PAIR_FLAG_VALID0 : 0) | (v1 ? PAIR_FLAG_VALID1 : 0) | (ss ? PAIR_FLAG_SAME_SLOT : 0) |
               (cc ? PAIR_FLAG_CONSEC : 0) | (iw ? PAIR_FLAG_INCLUDE_WIN : 0);
    sm.na = 0;
    sm.nb = 0;
    sm.union_len = 0;
  }
  __syncthreads();

  const bool q_valid = ((sm.flags >> qg) & 1) != 0;
  if (!q_valid && qr < p.rows) {
    __half *out_r = p.out + (size_t)qr * H * HEAD_DIM;
    for (int i = q_tid; i < H * HEAD_DIM / VEC_HALVES; i += G::THREADS) {
      reinterpret_cast<uint4 *>(out_r)[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (OUTPUT_LSE) {
      if (dcp_lse != nullptr && q_tid < H) {
        reinterpret_cast<float2 *>(dcp_lse)[(size_t)qr * H + q_tid] = make_float2(NEG_INF, 0.0f);
      }
    }
  }
  if ((sm.flags & (PAIR_FLAG_VALID0 | PAIR_FLAG_VALID1)) == 0) {
    return;
  }

  const bool has_topk = p.topk != nullptr && p.comp != nullptr;
  if (has_topk) {
    const bool valid0 = (sm.flags & PAIR_FLAG_VALID0) != 0;
    const bool valid1 = (sm.flags & PAIR_FLAG_VALID1) != 0;
    const bool same_slot = (sm.flags & PAIR_FLAG_SAME_SLOT) != 0;
    if (same_slot || !valid0 || !valid1) {
      // 512 threads == TOPK: 1 element per thread for lockstep union with minimal barriers.
      sm.stage1.merge.topk0[tid] = valid0 ? __ldg(p.topk + (size_t)r0 * TOPK + tid) : -1;
      sm.stage1.merge.topk1[tid] = valid1 ? __ldg(p.topk + (size_t)r1 * TOPK + tid) : -1;
      __syncthreads();

      const bool ok0 = (unsigned)sm.stage1.merge.topk0[tid] < (unsigned)p.comp_cap;
      const bool ok0_next = (tid + 1 < TOPK) && ((unsigned)sm.stage1.merge.topk0[tid + 1] < (unsigned)p.comp_cap);
      if (ok0 && !ok0_next) {
        sm.na = tid + 1;
      }
      const bool ok1 = (unsigned)sm.stage1.merge.topk1[tid] < (unsigned)p.comp_cap;
      const bool ok1_next = (tid + 1 < TOPK) && ((unsigned)sm.stage1.merge.topk1[tid + 1] < (unsigned)p.comp_cap);
      if (ok1 && !ok1_next) {
        sm.nb = tid + 1;
      }
      __syncthreads();

      const int na = sm.na;
      const int nb = sm.nb;
      int b_rank_in_a = 0;
      int is_b_only = 0;
      if (tid < nb) {
        const int val = sm.stage1.merge.topk1[tid];
        b_rank_in_a = smem_lower_bound(sm.stage1.merge.topk0, na, val);
        const bool in_a = (b_rank_in_a < na && sm.stage1.merge.topk0[b_rank_in_a] == val);
        is_b_only = in_a ? 0 : 1;
      }
      int inc = is_b_only;
#pragma unroll
      for (int off = 1; off < WARP; off <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) {
          inc += up;
        }
      }
      if (lane == WARP - 1) {
        sm.warp_scan[warp] = inc;
      }
      __syncthreads();
      if (warp == 0) {
        int ws = (lane < PAIR_WARPS) ? sm.warp_scan[lane] : 0;
#pragma unroll
        for (int off = 1; off < PAIR_WARPS; off <<= 1) {
          const int up = __shfl_up_sync(0xffffffffu, ws, off);
          if (lane >= off) {
            ws += up;
          }
        }
        if (lane < PAIR_WARPS) {
          sm.warp_scan[lane] = ws;
        }
      }
      __syncthreads();
      const int warp_base = (warp > 0) ? sm.warp_scan[warp - 1] : 0;
      const int b_prefix_me = warp_base + inc - is_b_only;
      sm.stage1.merge.b_prefix[tid] = b_prefix_me;
      const int b_only_total = sm.warp_scan[PAIR_WARPS - 1];
      if (tid == 0) {
        sm.union_len = na + b_only_total;
      }
      __syncthreads();

      if (tid < nb && is_b_only != 0) {
        const int pos = b_rank_in_a + b_prefix_me;
        sm.union_idx[pos] = sm.stage1.merge.topk1[tid];
        sm.union_mask[pos] = 2u;
      }
      if (tid < na) {
        const int val = sm.stage1.merge.topk0[tid];
        const int lo = smem_lower_bound(sm.stage1.merge.topk1, nb, val);
        const bool in_b = (lo < nb && sm.stage1.merge.topk1[lo] == val);
        const int b_before = (lo < nb) ? sm.stage1.merge.b_prefix[lo] : b_only_total;
        const int pos = tid + b_before;
        sm.union_idx[pos] = val;
        sm.union_mask[pos] = in_b ? 3u : 1u;
      }
      __syncthreads();
    } else {
      const int v0 = __ldg(p.topk + (size_t)r0 * TOPK + tid);
      const int v1 = __ldg(p.topk + (size_t)r1 * TOPK + tid);
      sm.union_idx[tid] = v0;
      sm.union_mask[tid] = ((unsigned)v0 < (unsigned)p.comp_cap) ? 1u : 0u;
      sm.union_idx[TOPK + tid] = v1;
      sm.union_mask[TOPK + tid] = ((unsigned)v1 < (unsigned)p.comp_cap) ? 2u : 0u;
      if (tid == 0) {
        sm.union_len = PAIR_UNION_CAP;
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    const int f = sm.flags;
    const int wlen = ((f & PAIR_FLAG_INCLUDE_WIN) == 0)
                         ? 0
                         : (((f & PAIR_FLAG_CONSEC) != 0)
                                ? max(sm.row[1].win_len, sm.row[0].win_len + 1)
                                : (((f & PAIR_FLAG_VALID0) ? sm.row[0].win_len : 0) +
                                   ((f & PAIR_FLAG_VALID1) ? sm.row[1].win_len : 0)));
    const int wb = (wlen + BLOCK - 1) / BLOCK;
    const int cb = has_topk ? ((sm.union_len + BLOCK - 1) / BLOCK) : 0;
    sm.win_union_len = wlen;
    sm.win_blocks = wb;
    sm.total_blocks = wb + cb;
  }
  __syncthreads();

  // Keep each query's Q fragments in registers (zero Q reloads across blocks!).
  QFrags<PAIR_GROUP_WARPS> qa[G::SLICE_TILES];
  if (q_valid) {
    const __half *q_row = p.q + (size_t)qr * HEADS * HEAD_DIM + q_warp * G::SLICE;
#pragma unroll
    for (int t = 0; t < G::SLICE_TILES; ++t) {
      wmma::load_matrix_sync(qa[t], q_row + t * WMMA_DIM, HEAD_DIM);
    }
  }

  wmma::fragment<wmma::accumulator, WMMA_DIM, WMMA_DIM, WMMA_DIM, float> acc[G::SLICE_TILES];
#pragma unroll
  for (int t = 0; t < G::SLICE_TILES; ++t) {
    wmma::fill_fragment(acc[t], 0.0f);
  }
  float m_run = NEG_INF;
  float l_run = 0.0f;
  const int row_base = acc_row_base(lane);

  auto load_pair_blk = [&](int blk, uint4 (&regs)[PAIR_LOADS]) {
    const int vec = tid % ROW_VECS;
    const int e0 = tid / ROW_VECS;
    const int f = sm.flags;
    const int wb = sm.win_blocks;
    const bool is_comp = blk >= wb;
    const bool packed_blk = PACKED && is_comp;
#pragma unroll
    for (int i = 0; i < PAIR_LOADS; ++i) {
      const int e = e0 + i * PAIR_ROWS_PER_PASS;
      uint8_t dummy = 0;
      const uint4 *src = nullptr;
      if (is_comp && (f & PAIR_FLAG_SAME_SLOT) == 0 && (f & PAIR_FLAG_VALID0) != 0 && (f & PAIR_FLAG_VALID1) != 0) {
        const int comp_at = (blk - wb) * BLOCK + e;
        if (comp_at < PAIR_UNION_CAP) {
          src = comp_row<PACKED>(p, sm.row[comp_at < TOPK ? 0 : 1], sm.union_idx[comp_at]);
        }
      } else {
        src = pair_entry_row(p, sm.row[0], sm.row[1], r0, r1, (f & PAIR_FLAG_CONSEC) != 0,
                             (f & PAIR_FLAG_INCLUDE_WIN) != 0, sm.win_union_len, wb, blk, e, sm.union_idx, sm.union_len,
                             PACKED, dummy);
      }
      regs[i] = fetch_kv_vec(src, vec, packed_blk);
    }
  };

  auto store_pair_blk = [&](__half *dst_kv, const uint4 (&regs)[PAIR_LOADS], bool packed_blk) {
    const int vec = tid % ROW_VECS;
    const int e0 = tid / ROW_VECS;
#pragma unroll
    for (int i = 0; i < PAIR_LOADS; ++i) {
      *reinterpret_cast<uint4 *>(dst_kv + (e0 + i * PAIR_ROWS_PER_PASS) * KV_LD + vec * VEC_HALVES) =
          unpack_kv_vec(regs[i], packed_blk);
    }
  };

  const int total_blocks = sm.total_blocks;
  const int wb = sm.win_blocks;
  uint4 kv_regs[PAIR_LOADS];
  if (total_blocks > 0) {
    load_pair_blk(0, kv_regs);
    store_pair_blk(sm.kv0, kv_regs, PACKED && (0 >= wb));
    __syncthreads();
  }

  for (int blk = 0; blk < total_blocks; ++blk) {
    const bool is_comp = blk >= wb;
    __half *cur_kv = ((blk & 1) == 0) ? sm.kv0 : sm.stage1.kv1;
    __half *nxt_kv = ((blk & 1) == 0) ? sm.stage1.kv1 : sm.kv0;

    // Overlap next block's global load with current block's QK + Softmax + PV.
    if (blk + 1 < total_blocks) {
      load_pair_blk(blk + 1, kv_regs);
    }

    bool q_active = q_valid;
    if (q_active) {
      if (!is_comp) {
        const int u0 = blk * BLOCK;
        const int u1 = u0 + BLOCK - 1;
        if ((sm.flags & PAIR_FLAG_CONSEC) != 0) {
          q_active = (qg == 0) ? (u1 >= 1 && (u0 - 1) < sm.row[0].win_len) : (u0 < sm.row[1].win_len);
        } else {
          const int w0 = (sm.flags & PAIR_FLAG_VALID0) ? sm.row[0].win_len : 0;
          q_active = (qg == 0) ? (u0 < w0) : (u1 >= w0 && (u0 - w0) < sm.row[1].win_len);
        }
      } else {
        const int b0 = (blk - wb) * BLOCK;
        const int ulen = sm.union_len;
        const uint8_t want = static_cast<uint8_t>(1u << qg);
        uint8_t any = 0;
#pragma unroll
        for (int e = 0; e < BLOCK; ++e) {
          if (b0 + e < ulen) {
            any |= sm.union_mask[b0 + e];
          }
        }
        q_active = (any & want) != 0;
      }
    }

    if (q_active) {
      wmma::fragment<wmma::accumulator, WMMA_DIM, WMMA_DIM, WMMA_DIM, float> sacc;
      wmma::fill_fragment(sacc, 0.0f);
#pragma unroll
      for (int kk = 0; kk < G::SLICE_TILES; ++kk) {
        wmma::fragment<wmma::matrix_b, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::col_major> kb;
        wmma::load_matrix_sync(kb, cur_kv + q_warp * G::SLICE + kk * WMMA_DIM, KV_LD);
        wmma::mma_sync(sacc, qa[kk], kb, sacc);
      }
      wmma::store_matrix_sync(sm.s[qg][q_warp], sacc, BLOCK, wmma::mem_row_major);
      pair_wg_sync(qg);

      const int h = q_tid / G::GROUP;
      const int c_base = (q_tid % G::GROUP) * G::ELEMS;
      float s2[G::ELEMS];
      float m_blk = NEG_INF;
#pragma unroll
      for (int j = 0; j < G::ELEMS; ++j) {
        bool lv = false;
        if (!is_comp) {
          const int u = blk * BLOCK + c_base + j;
          if ((sm.flags & PAIR_FLAG_CONSEC) != 0) {
            lv = (qg == 0) ? (u >= 1 && (u - 1) < sm.row[0].win_len) : (u < sm.row[1].win_len);
          } else {
            const int w0 = (sm.flags & PAIR_FLAG_VALID0) ? sm.row[0].win_len : 0;
            lv = (qg == 0) ? (u < w0) : (u >= w0 && (u - w0) < sm.row[1].win_len);
          }
        } else {
          const int at = (blk - wb) * BLOCK + c_base + j;
          lv = (at < sm.union_len) && (((sm.union_mask[at] >> qg) & 1u) != 0);
        }
        const int at_s = h * BLOCK + c_base + j;
        float s = sm.s[qg][0][at_s];
#pragma unroll
        for (int w = 1; w < PAIR_GROUP_WARPS; ++w) {
          s += sm.s[qg][w][at_s];
        }
        s2[j] = lv ? s * SCORE_SCALE_LOG2 : NEG_INF;
        m_blk = fmaxf(m_blk, s2[j]);
      }
      m_blk = group_max<PAIR_GROUP_WARPS>(m_blk);
      const float m_new = fmaxf(m_run, m_blk);
      const float alpha = (m_run == NEG_INF) ? 0.0f : exp2f(m_run - m_new);
      float l_blk = 0.0f;
#pragma unroll
      for (int j = 0; j < G::ELEMS; ++j) {
        const float pv = (m_new == NEG_INF) ? 0.0f : exp2f(s2[j] - m_new);
        l_blk += pv;
        const float a = pv * P_SCALE;
        const __half hi = __float2half_rn(a);
        sm.p_hi[qg][h * BLOCK + c_base + j] = hi;
        sm.p_lo[qg][h * BLOCK + c_base + j] = __float2half_rn(a - __half2float(hi));
      }
      l_blk = group_sum<PAIR_GROUP_WARPS>(l_blk);
      l_run = fmaf(l_run, alpha, l_blk);
      m_run = m_new;
      if (q_tid % G::GROUP == 0) {
        sm.alpha[qg][h] = alpha;
      }
      pair_wg_sync(qg);

      const float a_lo_s = sm.alpha[qg][row_base];
      const float a_hi_s = sm.alpha[qg][row_base + ACC_ROW_STRIDE];
      wmma::fragment<wmma::matrix_a, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::row_major> a_hi, a_lo;
      wmma::load_matrix_sync(a_hi, sm.p_hi[qg], BLOCK);
      wmma::load_matrix_sync(a_lo, sm.p_lo[qg], BLOCK);
#pragma unroll
      for (int t = 0; t < G::SLICE_TILES; ++t) {
#pragma unroll
        for (int i = 0; i < acc[t].num_elements; ++i) {
          acc[t].x[i] *= ((i >> 1) & 1) ? a_hi_s : a_lo_s;
        }
        wmma::fragment<wmma::matrix_b, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::row_major> vb;
        wmma::load_matrix_sync(vb, cur_kv + q_warp * G::SLICE + t * WMMA_DIM, KV_LD);
        wmma::mma_sync(acc[t], a_lo, vb, acc[t]);
        wmma::mma_sync(acc[t], a_hi, vb, acc[t]);
      }
    }

    if (blk + 1 < total_blocks) {
      store_pair_blk(nxt_kv, kv_regs, PACKED && ((blk + 1) >= wb));
      __syncthreads();
    }
  }

  if (!q_valid) {
    return;
  }
  if (q_tid % G::GROUP == 0) {
    const int h = q_tid / G::GROUP;
    float scale = 0.0f;
    float lse_m = NEG_INF;
    float lse_l = 0.0f;
    if (h < H) {
      if ((sm.flags & PAIR_FLAG_INCLUDE_WIN) != 0) {
        const float sink2 = p.sink[h] * LOG2E;
        const float top = fmaxf(m_run, sink2);
        const float w = (m_run == NEG_INF) ? 0.0f : exp2f(m_run - top);
        const float den = fmaf(l_run, w, exp2f(sink2 - top));
        if (m_run != NEG_INF) {
          scale = P_UNSCALE * w * __fdiv_rn(1.0f, den);
        }
        lse_m = top;
        lse_l = den;
      } else if (m_run != NEG_INF && l_run > 0.0f) {
        scale = P_UNSCALE * __fdiv_rn(1.0f, l_run);
        lse_m = m_run;
        lse_l = l_run;
      }
    }
    sm.scale[qg][h] = scale;
    if constexpr (OUTPUT_LSE) {
      if (dcp_lse != nullptr && h < H) {
        reinterpret_cast<float2 *>(dcp_lse)[(size_t)qr * H + h] = make_float2(lse_m, lse_l);
      }
    }
  }
  pair_wg_sync(qg);

  __half *out_row = p.out + (size_t)qr * H * HEAD_DIM;
  const int out_row_in_tile = lane / 2;
  const int out_col = (lane & 1) * 8;
  const float scale = sm.scale[qg][out_row_in_tile];
  const int pos_val = sm.row[qg].pos;
#pragma unroll
  for (int t = 0; t < G::SLICE_TILES; ++t) {
    wmma::store_matrix_sync(sm.s[qg][q_warp], acc[t], WMMA_DIM, wmma::mem_row_major);
    __syncwarp();
    const int dim = q_warp * G::SLICE + t * WMMA_DIM + out_col;
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x[i] = sm.s[qg][q_warp][out_row_in_tile * WMMA_DIM + out_col + i] * scale;
    }
    if (dim >= NOPE_DIM) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        inverse_rope(p, pos_val, dim + i, x[i], x[i + 1]);
      }
    }
    const uint4 packed = make_uint4(pack_half2(x[0], x[1]), pack_half2(x[2], x[3]), pack_half2(x[4], x[5]),
                                    pack_half2(x[6], x[7]));
    if (out_row_in_tile < H) {
      *reinterpret_cast<uint4 *>(out_row + (size_t)out_row_in_tile * HEAD_DIM + dim) = packed;
    }
    __syncwarp();
  }
}

// Decode merge variant emitting raw merged-ready (O_local, float2(top, den)) for Cross-Island DCP=2.
template <int N_BLOCKS, int SPLIT, int H = HEADS>
__global__ void __launch_bounds__(HEAD_DIM / 2 / SPLIT)
    attn_merge_dcp_kernel(const Params p, float *dcp_lse, int include_window_sink) {
  constexpr int THREADS = HEAD_DIM / 2 / SPLIT;
  constexpr int APPEND_HALVES = HEAD_DIM / (H * SPLIT);
  constexpr int APPEND_VECS = APPEND_HALVES / VEC_HALVES;
  const int r = blockIdx.y;
  const int h = blockIdx.x / SPLIT;
  const int part = blockIdx.x % SPLIT;
  const int tid = threadIdx.x;
  const Row row = p.meta[r];
  const int dim = (part * THREADS + tid) * 2;

  if (p.ring != nullptr && row.pos >= 0 && tid < APPEND_VECS) {
    const int chunk = blockIdx.x * APPEND_HALVES;
    const uint4 v = *reinterpret_cast<const uint4 *>(p.kv_new + (size_t)r * HEAD_DIM + chunk + tid * VEC_HALVES);
    const size_t slot_row = (size_t)row.slot * WINDOW + (row.pos & (WINDOW - 1));
    *reinterpret_cast<uint4 *>(p.ring + slot_row * HEAD_DIM + chunk + tid * VEC_HALVES) = v;
  }

  const int first_b = (include_window_sink != 0) ? 0 : DEC_WINDOW_BLOCKS;
  const float2 *ml = reinterpret_cast<const float2 *>(p.part_ml) + block_index(r, N_BLOCKS, 0) * HEADS + h;
  float m[N_BLOCKS];
  float l[N_BLOCKS];
  float entries_max = NEG_INF;
#pragma unroll
  for (int b = 0; b < N_BLOCKS; ++b) {
    if (b >= first_b) {
      const float2 v = __ldg(ml + (size_t)b * HEADS);
      m[b] = v.x;
      l[b] = v.y;
      entries_max = fmaxf(entries_max, v.x);
    } else {
      m[b] = NEG_INF;
      l[b] = 0.0f;
    }
  }
  __half2 result = __floats2half2_rn(0.0f, 0.0f);
  float out_m = NEG_INF;
  float out_l = 0.0f;
  if (row.pos >= 0) {
    if (include_window_sink != 0) {
      const float sink2 = p.sink[h] * LOG2E;
      const float top = fmaxf(entries_max, sink2);
      const float2 *acc_in = reinterpret_cast<const float2 *>(
          p.part_acc + block_index(r, N_BLOCKS, 0) * HEADS * HEAD_DIM + (size_t)h * HEAD_DIM + dim);
      float den = 0.0f;
      float2 acc = make_float2(0.0f, 0.0f);
#pragma unroll
      for (int b = 0; b < N_BLOCKS; ++b) {
        if (m[b] != NEG_INF) {
          const float w = exp2f(m[b] - top);
          const float2 loaded = __ldg(acc_in + (size_t)b * (HEADS * HEAD_DIM / 2));
          den = fmaf(w, l[b], den);
          acc.x = fmaf(w, loaded.x, acc.x);
          acc.y = fmaf(w, loaded.y, acc.y);
        }
      }
      den += exp2f(sink2 - top);
      out_m = top;
      out_l = den;
      if (entries_max != NEG_INF) {
        const float scale = P_UNSCALE * __fdiv_rn(1.0f, den);
        float x0 = acc.x * scale;
        float x1 = acc.y * scale;
        if (dim >= NOPE_DIM) {
          inverse_rope(p, row.pos, dim, x0, x1);
        }
        result = __floats2half2_rn(x0, x1);
      }
    } else if (entries_max != NEG_INF) {
      const float top = entries_max;
      const float2 *acc_in = reinterpret_cast<const float2 *>(
          p.part_acc + block_index(r, N_BLOCKS, 0) * HEADS * HEAD_DIM + (size_t)h * HEAD_DIM + dim);
      float den = 0.0f;
      float2 acc = make_float2(0.0f, 0.0f);
#pragma unroll
      for (int b = 0; b < N_BLOCKS; ++b) {
        if (b >= first_b && m[b] != NEG_INF) {
          const float w = exp2f(m[b] - top);
          const float2 loaded = __ldg(acc_in + (size_t)b * (HEADS * HEAD_DIM / 2));
          den = fmaf(w, l[b], den);
          acc.x = fmaf(w, loaded.x, acc.x);
          acc.y = fmaf(w, loaded.y, acc.y);
        }
      }
      out_m = top;
      out_l = den;
      if (den > 0.0f) {
        const float scale = P_UNSCALE * __fdiv_rn(1.0f, den);
        float x0 = acc.x * scale;
        float x1 = acc.y * scale;
        if (dim >= NOPE_DIM) {
          inverse_rope(p, row.pos, dim, x0, x1);
        }
        result = __floats2half2_rn(x0, x1);
      }
    }
  }
  if (part == 0 && tid == 0 && dcp_lse != nullptr) {
    reinterpret_cast<float2 *>(dcp_lse)[(size_t)r * H + h] = make_float2(out_m, out_l);
  }
  *reinterpret_cast<__half2 *>(p.out + ((size_t)r * H + h) * HEAD_DIM + dim) = result;
}

// Cross-Island DCP=2 LSE merge + Strict-IOMMU-safe /dev/shm host bridge for DSv4.1 (HEADS=16, HEAD_DIM=512).
constexpr int DSV41_DCP_RING_SLOTS = 4;
constexpr int DSV41_DCP_MAX_ROWS = 64;
constexpr int DSV41_DCP_HEAD_PACKS = HEAD_DIM / VEC_HALVES;
constexpr int DSV41_DCP_ROW_PACKS = HEADS * DSV41_DCP_HEAD_PACKS;
constexpr int DSV41_DCP_LSE_FLOATS = HEADS * 2;
constexpr int DSV41_DCP_MERGE_THREADS = HEAD_DIM / 2;

struct alignas(128) Dsv41DcpSlotPayload {
  uint4 v_packs[DSV41_DCP_MAX_ROWS * DSV41_DCP_ROW_PACKS];
  float lse[DSV41_DCP_MAX_ROWS * DSV41_DCP_LSE_FLOATS];
};

struct alignas(128) Dsv41DcpIslandFlag {
  uint32_t seq;
  uint32_t pad[31];
};

struct alignas(128) Dsv41DcpHostBridge {
  Dsv41DcpSlotPayload payload[DSV41_DCP_RING_SLOTS][2];
  Dsv41DcpIslandFlag ready[DSV41_DCP_RING_SLOTS][2];
};

struct Dsv41DcpDeviceScratch {
  uint32_t seq;
  uint32_t row_done[DSV41_DCP_RING_SLOTS];
};

struct Dsv41DcpDmaHostTask {
  Dsv41DcpHostBridge *shm_bridge;
  const uint8_t *tx_host;
  uint8_t *rx_host;
  size_t v_bytes;
  size_t lse_bytes;
  uint32_t *host_seq;
  int island;
};

__device__ __forceinline__ void dsv41_dcp_st_rel_sys_u32(uint32_t *ptr, uint32_t val) {
#if __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
#else
  *reinterpret_cast<volatile uint32_t *>(ptr) = val;
#endif
}

__device__ __forceinline__ uint32_t dsv41_dcp_ld_acq_sys_u32(const uint32_t *ptr) {
  uint32_t val;
#if __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
#else
  val = *reinterpret_cast<const volatile uint32_t *>(ptr);
#endif
  return val;
}

__device__ __forceinline__ float2 dsv41_dcp_lse_weights(float2 lse0, float2 lse1) {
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
  const float inv = __fdiv_rn(1.0f, u0 + u1);
  return make_float2(u0 * inv, u1 * inv);
}

__global__ void __launch_bounds__(DSV41_DCP_MERGE_THREADS)
    dsv41_dcp2_lse_merge_local_kernel(const __half *__restrict__ v_local, const float *__restrict__ lse_local,
                                      const __half *__restrict__ v_remote, const float *__restrict__ lse_remote,
                                      __half *__restrict__ v_out, int heads, int island, int fp8_out) {
  const int h = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int dim = tid * 2;
  const float2 loc = reinterpret_cast<const float2 *>(lse_local)[(size_t)row * heads + h];
  const float2 rem = reinterpret_cast<const float2 *>(lse_remote)[(size_t)row * heads + h];
  const float2 lse0 = (island == 0) ? loc : rem;
  const float2 lse1 = (island == 0) ? rem : loc;
  const float2 w = dsv41_dcp_lse_weights(lse0, lse1);

  const size_t off = ((size_t)row * heads + h) * HEAD_DIM + dim;
  const __half2 h_loc = *reinterpret_cast<const __half2 *>(v_local + off);
  const __half2 h_rem = *reinterpret_cast<const __half2 *>(v_remote + off);
  const float2 f0 = __half22float2((island == 0) ? h_loc : h_rem);
  const float2 f1 = __half22float2((island == 0) ? h_rem : h_loc);
  float merged[2] = {fmaf(w.x, f0.x, w.y * f1.x), fmaf(w.x, f0.y, w.y * f1.y)};
  if (fp8_out != 0) {
    dsv41_num::fp8_roundtrip<2, FP8_GROUP / 2>(merged);
  }
  *reinterpret_cast<__half2 *>(v_out + off) = __floats2half2_rn(merged[0], merged[1]);
}

__global__ void __launch_bounds__(DSV41_DCP_MERGE_THREADS)
    dsv41_dcp2_lse_merge_bridge_kernel(const __half *__restrict__ v_local, const float *__restrict__ lse_local,
                                       __half *__restrict__ v_out, Dsv41DcpHostBridge *__restrict__ bridge,
                                       Dsv41DcpDeviceScratch *__restrict__ scratch, int rows, int heads, int island,
                                       int fp8_out) {
  __shared__ uint32_t s_seq;
  __shared__ float2 s_w[HEADS];
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    s_seq = scratch->seq + 1u;
  }
  __syncthreads();

  const uint32_t cur_seq = s_seq;
  const uint32_t slot = cur_seq & static_cast<uint32_t>(DSV41_DCP_RING_SLOTS - 1);
  const int peer_island = island ^ 1;
  const int row_packs = heads * DSV41_DCP_HEAD_PACKS;
  const uint4 *src_v = reinterpret_cast<const uint4 *>(v_local) + static_cast<size_t>(row) * row_packs;
  uint4 *dst_tx_v = bridge->payload[slot][island].v_packs + static_cast<size_t>(row) * row_packs;
  for (int p = tid; p < row_packs; p += DSV41_DCP_MERGE_THREADS) {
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
      dsv41_dcp_st_rel_sys_u32(&bridge->ready[slot][island].seq, cur_seq);
    }
    while (static_cast<int32_t>(dsv41_dcp_ld_acq_sys_u32(&bridge->ready[slot][peer_island].seq) - cur_seq) < 0) {
    }
  }
  __syncthreads();

  if (tid < heads) {
    const float2 loc = reinterpret_cast<const float2 *>(lse_local)[row * heads + tid];
    const float2 rem = reinterpret_cast<const float2 *>(bridge->payload[slot][peer_island].lse)[row * heads + tid];
    const float2 lse0 = (island == 0) ? loc : rem;
    const float2 lse1 = (island == 0) ? rem : loc;
    s_w[tid] = dsv41_dcp_lse_weights(lse0, lse1);
  }
  __syncthreads();

  const __half *rx_v =
      reinterpret_cast<const __half *>(bridge->payload[slot][peer_island].v_packs + static_cast<size_t>(row) * row_packs);
  const __half *loc_v = v_local + static_cast<size_t>(row) * heads * HEAD_DIM;
  __half *dst_v = v_out + static_cast<size_t>(row) * heads * HEAD_DIM;
  const int dim = tid * 2;
  for (int h = 0; h < heads; ++h) {
    const float2 w = s_w[h];
    const size_t h_off = static_cast<size_t>(h) * HEAD_DIM + dim;
    const __half2 h_loc = *reinterpret_cast<const __half2 *>(loc_v + h_off);
    const __half2 h_rem = *reinterpret_cast<const __half2 *>(rx_v + h_off);
    const float2 f0 = __half22float2((island == 0) ? h_loc : h_rem);
    const float2 f1 = __half22float2((island == 0) ? h_rem : h_loc);
    float merged[2] = {fmaf(w.x, f0.x, w.y * f1.x), fmaf(w.x, f0.y, w.y * f1.y)};
    if (fp8_out != 0) {
      dsv41_num::fp8_roundtrip<2, FP8_GROUP / 2>(merged);
    }
    *reinterpret_cast<__half2 *>(dst_v + h_off) = __floats2half2_rn(merged[0], merged[1]);
  }
}

inline void dsv41_dcp_cpu_pause() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
  asm volatile("pause" ::: "memory");
#endif
}

inline void dsv41_dcp_host_store_rel(uint32_t *ptr, uint32_t val) {
#if defined(_MSC_VER)
  std::atomic_thread_fence(std::memory_order_release);
  *reinterpret_cast<volatile uint32_t *>(ptr) = val;
#else
  __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
#endif
}

inline uint32_t dsv41_dcp_host_load_acq(const uint32_t *ptr) {
#if defined(_MSC_VER)
  const uint32_t val = *reinterpret_cast<const volatile uint32_t *>(ptr);
  std::atomic_thread_fence(std::memory_order_acquire);
  return val;
#else
  return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#endif
}

void CUDART_CB dsv41_dcp_dma_host_exchange_cb(void *user_data) {
  Dsv41DcpDmaHostTask *t = static_cast<Dsv41DcpDmaHostTask *>(user_data);
  const uint32_t cur_seq = *(t->host_seq) + 1u;
  *(t->host_seq) = cur_seq;
  const uint32_t slot = cur_seq & static_cast<uint32_t>(DSV41_DCP_RING_SLOTS - 1);
  const int island = t->island;
  const int peer_island = island ^ 1;
  if (t->v_bytes > 0) {
    std::memcpy(t->shm_bridge->payload[slot][island].v_packs, t->tx_host, t->v_bytes);
  }
  if (t->lse_bytes > 0) {
    std::memcpy(t->shm_bridge->payload[slot][island].lse, t->tx_host + t->v_bytes, t->lse_bytes);
  }
  dsv41_dcp_host_store_rel(&t->shm_bridge->ready[slot][island].seq, cur_seq);
  while (static_cast<int32_t>(dsv41_dcp_host_load_acq(&t->shm_bridge->ready[slot][peer_island].seq) - cur_seq) < 0) {
    dsv41_dcp_cpu_pause();
  }
  if (t->v_bytes > 0) {
    std::memcpy(t->rx_host, t->shm_bridge->payload[slot][peer_island].v_packs, t->v_bytes);
  }
  if (t->lse_bytes > 0) {
    std::memcpy(t->rx_host + t->v_bytes, t->shm_bridge->payload[slot][peer_island].lse, t->lse_bytes);
  }
}

// Intra-Island DCP=4 3-launch P2P attention (attn_prep_dcp -> dcp_mqa16_p2p -> dcp_p2p_combine).
constexpr int DCP4_PEERS = 4;
constexpr int DCP4_GROUPS_PER_CTA = 2;
constexpr int DCP4_WARPS_PER_Q = PREFILL_WARPS;
constexpr int DCP4_THREADS = DCP4_GROUPS_PER_CTA * DCP4_WARPS_PER_Q * WARP;
constexpr int DCP4_ROWS_PER_PASS = DCP4_THREADS / ROW_VECS;
constexpr int DCP4_LOADS = BLOCK / DCP4_ROWS_PER_PASS;

struct Dcp4P2pParams {
  const __half *q_local;
  __half *p2p_q[DCP4_PEERS];
  __half *p2p_out[DCP4_PEERS];
  const __half *kv_new;
  __half *ring;
  const __half *comp;
  const int *topk;
  const Row *meta;
  const float *sinks_all;
  const float *cos_sin;
  __half *out_local;
  int rows;
  int comp_cap;
  int island_rank;
  int packed;
  int rope_q;
  int fp8_out;
};

struct Dcp4Smem {
  alignas(32) __half kv[BLOCK * KV_LD];
  alignas(32) float s[DCP4_GROUPS_PER_CTA][DCP4_WARPS_PER_Q][HEADS * BLOCK];
  alignas(32) __half p_hi[DCP4_GROUPS_PER_CTA][HEADS * BLOCK];
  alignas(32) __half p_lo[DCP4_GROUPS_PER_CTA][HEADS * BLOCK];
  alignas(16) int topk[TOPK];
  float alpha[DCP4_GROUPS_PER_CTA][HEADS];
  float scale[DCP4_GROUPS_PER_CTA][HEADS];
  Row row;
  uint64_t blocks;
};
static_assert(sizeof(Dcp4Smem) <= 48 * 1024, "Dcp4Smem must fit in 48 KiB static shared memory");

template <bool PACKED>
__device__ __forceinline__ const uint4 *dcp4_entry_row(const Dcp4P2pParams &p, const Row &row, int r, int blk, int e,
                                                       const int *table) {
  if (blk < WINDOW_BLOCKS) {
    const int age = blk * BLOCK + e;
    if (row.pos < 0 || age >= row.win_len) {
      return nullptr;
    }
    if (age <= row.chain) {
      return reinterpret_cast<const uint4 *>(p.kv_new + (size_t)(r - age) * HEAD_DIM);
    }
    const size_t slot_row = (size_t)row.slot * WINDOW + ((row.pos - age) & (WINDOW - 1));
    return reinterpret_cast<const uint4 *>(p.ring + slot_row * HEAD_DIM);
  }
  const int at = (blk - WINDOW_BLOCKS) * BLOCK + e;
  const int idx = table ? table[at] : __ldg(p.topk + (size_t)r * TOPK + at);
  if (row.pos < 0 || (unsigned)idx >= (unsigned)p.comp_cap) {
    return nullptr;
  }
  const size_t slot_row = (size_t)row.slot * p.comp_cap + idx;
  if constexpr (PACKED) {
    return reinterpret_cast<const uint4 *>(reinterpret_cast<const uint8_t *>(p.comp) + slot_row * FP4_ROW_BYTES);
  }
  return reinterpret_cast<const uint4 *>(p.comp + slot_row * HEAD_DIM);
}

__global__ void __launch_bounds__(256) dsv41_attn_prep_dcp_kernel(const Dcp4P2pParams p) {
  const int r = static_cast<int>(blockIdx.y);
  const int h = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const Row row = p.meta[r];
  __half *dst = p.p2p_q[p.island_rank] + ((size_t)r * HEADS + h) * HEAD_DIM;
  const __half *src = p.q_local + ((size_t)r * HEADS + h) * HEAD_DIM;
  if (tid < ROW_VECS) {
    uint4 v = __ldg(reinterpret_cast<const uint4 *>(src) + tid);
    if (p.rope_q != 0 && tid >= ROPE_FIRST_VEC && row.pos >= 0) {
      const float *table = p.cos_sin + (size_t)row.pos * ROPE_DIM + (tid - ROPE_FIRST_VEC) * ROPE_VEC_PAIRS;
      const float4 cos4 = __ldg(reinterpret_cast<const float4 *>(table));
      const float4 sin4 = __ldg(reinterpret_cast<const float4 *>(table + ROPE_PAIRS));
      v = rotate_q_vec(v, cos4, sin4);
    }
    reinterpret_cast<uint4 *>(dst)[tid] = v;
  }
}

template <bool PACKED>
__global__ void __launch_bounds__(DCP4_THREADS, 1) dsv41_dcp_mqa16_p2p_kernel(const Dcp4P2pParams p) {
  using G = Geo<DCP4_WARPS_PER_Q>;
  __shared__ Dcp4Smem sm;
  const int pair_id = static_cast<int>(blockIdx.x);
  const int local_r = static_cast<int>(blockIdx.y);
  const int r = local_r * DCP4_PEERS + p.island_rank;
  if (r >= p.rows) {
    return;
  }
  const int tid = threadIdx.x;
  const int warp = tid / WARP;
  const int lane = tid % WARP;
  const int qg = warp / DCP4_WARPS_PER_Q;
  const int q_warp = warp % DCP4_WARPS_PER_Q;
  const int q_tid = q_warp * WARP + lane;
  const int peer_hg = pair_id * DCP4_GROUPS_PER_CTA + qg;
  if (tid == 0) {
    sm.row = p.meta[r];
  }
  __syncthreads();
  const bool has_topk = p.topk != nullptr && p.comp != nullptr;

  if (sm.row.pos < 0) {
    __half *out_hg = p.p2p_out[p.island_rank] + ((size_t)local_r * DCP4_PEERS + peer_hg) * HEADS * HEAD_DIM;
    for (int i = q_tid; i < HEADS * HEAD_DIM / VEC_HALVES; i += G::THREADS) {
      reinterpret_cast<uint4 *>(out_hg)[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }

  if (has_topk) {
    sm.topk[tid] = __ldg(p.topk + (size_t)r * TOPK + tid);
  }
  __syncthreads();

  if (tid == 0) {
    uint64_t blocks = 0;
    for (int b = 0; b < WINDOW_BLOCKS; ++b) {
      if (b * BLOCK < sm.row.win_len) {
        blocks |= uint64_t(1) << b;
      }
    }
    if (has_topk) {
      for (int b = 0; b < TOPK_BLOCKS; ++b) {
        bool any = false;
        for (int e = 0; e < BLOCK; ++e) {
          any |= (unsigned)sm.topk[b * BLOCK + e] < (unsigned)p.comp_cap;
        }
        if (any) {
          blocks |= uint64_t(1) << (WINDOW_BLOCKS + b);
        }
      }
    }
    sm.blocks = blocks;
  }
  __syncthreads();

  QFrags<DCP4_WARPS_PER_Q> qa[G::SLICE_TILES];
  {
    const __half *q_peer = p.p2p_q[peer_hg] + (size_t)r * HEADS * HEAD_DIM + q_warp * G::SLICE;
#pragma unroll
    for (int kk = 0; kk < G::SLICE_TILES; ++kk) {
      wmma::load_matrix_sync(qa[kk], q_peer + kk * WMMA_DIM, HEAD_DIM);
    }
  }
  wmma::fragment<wmma::accumulator, WMMA_DIM, WMMA_DIM, WMMA_DIM, float> acc[G::SLICE_TILES];
#pragma unroll
  for (int t = 0; t < G::SLICE_TILES; ++t) {
    wmma::fill_fragment(acc[t], 0.0f);
  }
  float m_run = NEG_INF;
  float l_run = 0.0f;

  auto load_blk = [&](int blk, uint4 (&regs)[DCP4_LOADS]) {
    const int vec = tid % ROW_VECS;
    const int e0 = tid / ROW_VECS;
#pragma unroll
    for (int i = 0; i < DCP4_LOADS; ++i) {
      const uint4 *src =
          dcp4_entry_row<PACKED>(p, sm.row, r, blk, e0 + i * DCP4_ROWS_PER_PASS, has_topk ? sm.topk : nullptr);
      regs[i] = fetch_kv_vec(src, vec, PACKED && blk >= WINDOW_BLOCKS);
    }
  };

  int cur = sm.blocks ? __ffsll((long long)sm.blocks) - 1 : -1;
  uint4 regs[DCP4_LOADS];
  if (cur >= 0) {
    load_blk(cur, regs);
  }
  while (cur >= 0) {
    const uint64_t rem = (cur < 63) ? (sm.blocks & (~uint64_t(0) << (cur + 1))) : 0ull;
    const int next = rem ? __ffsll((long long)rem) - 1 : -1;
    __syncthreads();
    {
      const int vec = tid % ROW_VECS;
      const int e0 = tid / ROW_VECS;
#pragma unroll
      for (int i = 0; i < DCP4_LOADS; ++i) {
        *reinterpret_cast<uint4 *>(sm.kv + (e0 + i * DCP4_ROWS_PER_PASS) * KV_LD + vec * VEC_HALVES) =
            unpack_kv_vec(regs[i], PACKED && cur >= WINDOW_BLOCKS);
      }
    }
    if (next >= 0) {
      load_blk(next, regs);
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, WMMA_DIM, WMMA_DIM, WMMA_DIM, float> sacc;
    wmma::fill_fragment(sacc, 0.0f);
#pragma unroll
    for (int kk = 0; kk < G::SLICE_TILES; ++kk) {
      wmma::fragment<wmma::matrix_b, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::col_major> kb;
      wmma::load_matrix_sync(kb, sm.kv + q_warp * G::SLICE + kk * WMMA_DIM, KV_LD);
      wmma::mma_sync(sacc, qa[kk], kb, sacc);
    }
    wmma::store_matrix_sync(sm.s[qg][q_warp], sacc, BLOCK, wmma::mem_row_major);
    __syncthreads();

    {
      const int h = q_tid / G::GROUP;
      const int c_base = (q_tid % G::GROUP) * G::ELEMS;
      float s2[G::ELEMS];
      float m_blk = NEG_INF;
#pragma unroll
      for (int j = 0; j < G::ELEMS; ++j) {
        const bool live = dcp4_entry_row<PACKED>(p, sm.row, r, cur, c_base + j, has_topk ? sm.topk : nullptr) != nullptr;
        const int at = h * BLOCK + c_base + j;
        float s = sm.s[qg][0][at];
#pragma unroll
        for (int w = 1; w < DCP4_WARPS_PER_Q; ++w) {
          s += sm.s[qg][w][at];
        }
        s2[j] = live ? s * SCORE_SCALE_LOG2 : NEG_INF;
        m_blk = fmaxf(m_blk, s2[j]);
      }
      m_blk = group_max<DCP4_WARPS_PER_Q>(m_blk);
      const float m_new = fmaxf(m_run, m_blk);
      const float alpha = (m_run == NEG_INF) ? 0.0f : exp2f(m_run - m_new);
      float l_blk = 0.0f;
#pragma unroll
      for (int j = 0; j < G::ELEMS; ++j) {
        const float pv = exp2f(s2[j] - m_new);
        l_blk += pv;
        const float a = pv * P_SCALE;
        const __half hi = __float2half_rn(a);
        sm.p_hi[qg][h * BLOCK + c_base + j] = hi;
        sm.p_lo[qg][h * BLOCK + c_base + j] = __float2half_rn(a - __half2float(hi));
      }
      l_blk = group_sum<DCP4_WARPS_PER_Q>(l_blk);
      l_run = fmaf(l_run, alpha, l_blk);
      m_run = m_new;
      if (q_tid % G::GROUP == 0) {
        sm.alpha[qg][h] = alpha;
      }
    }
    __syncthreads();

    const int row_base = acc_row_base(lane);
    const float alpha_lo = sm.alpha[qg][row_base];
    const float alpha_hi = sm.alpha[qg][row_base + ACC_ROW_STRIDE];
    wmma::fragment<wmma::matrix_a, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::row_major> a_hi;
    wmma::fragment<wmma::matrix_a, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::row_major> a_lo;
    wmma::load_matrix_sync(a_hi, sm.p_hi[qg], BLOCK);
    wmma::load_matrix_sync(a_lo, sm.p_lo[qg], BLOCK);
#pragma unroll
    for (int t = 0; t < G::SLICE_TILES; ++t) {
#pragma unroll
      for (int i = 0; i < acc[t].num_elements; ++i) {
        acc[t].x[i] *= ((i >> 1) & 1) ? alpha_hi : alpha_lo;
      }
      wmma::fragment<wmma::matrix_b, WMMA_DIM, WMMA_DIM, WMMA_DIM, __half, wmma::row_major> vb;
      wmma::load_matrix_sync(vb, sm.kv + q_warp * G::SLICE + t * WMMA_DIM, KV_LD);
      wmma::mma_sync(acc[t], a_lo, vb, acc[t]);
      wmma::mma_sync(acc[t], a_hi, vb, acc[t]);
    }
    cur = next;
  }

  if (q_tid % G::GROUP == 0) {
    const int h = q_tid / G::GROUP;
    float scale = 0.0f;
    if (m_run != NEG_INF) {
      const float sink2 = p.sinks_all[peer_hg * HEADS + h] * LOG2E;
      const float top = fmaxf(m_run, sink2);
      const float w = exp2f(m_run - top);
      const float den = fmaf(l_run, w, exp2f(sink2 - top));
      scale = P_UNSCALE * w * __fdiv_rn(1.0f, den);
    }
    sm.scale[qg][h] = scale;
  }
  __syncthreads();

  __half *out_hg = p.p2p_out[p.island_rank] + ((size_t)local_r * DCP4_PEERS + peer_hg) * HEADS * HEAD_DIM;

  const int out_row_in_tile = lane / 2;
  const int out_col = (lane & 1) * 8;
  const float scale = sm.scale[qg][out_row_in_tile];
#pragma unroll
  for (int t = 0; t < G::SLICE_TILES; ++t) {
    wmma::store_matrix_sync(sm.s[qg][q_warp], acc[t], WMMA_DIM, wmma::mem_row_major);
    __syncwarp();
    const int dim = q_warp * G::SLICE + t * WMMA_DIM + out_col;
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x[i] = sm.s[qg][q_warp][out_row_in_tile * WMMA_DIM + out_col + i] * scale;
    }
    const uint4 packed = make_uint4(pack_half2(x[0], x[1]), pack_half2(x[2], x[3]), pack_half2(x[4], x[5]),
                                    pack_half2(x[6], x[7]));
    *reinterpret_cast<uint4 *>(out_hg + (size_t)out_row_in_tile * HEAD_DIM + dim) = packed;
    __syncwarp();
  }
}

__global__ void __launch_bounds__(DSV41_DCP_MERGE_THREADS) dsv41_dcp_p2p_combine_kernel(const Dcp4P2pParams p) {
  const int h = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int dim = tid * 2;
  const Row row = p.meta[r];
  const int owner = r & (DCP4_PEERS - 1);
  const int local_r = r >> 2;
  const __half *src = p.p2p_out[owner] + (((size_t)local_r * DCP4_PEERS + p.island_rank) * HEADS + h) * HEAD_DIM + dim;
  const __half2 raw = *reinterpret_cast<const __half2 *>(src);
  float vals[2] = {__low2float(raw), __high2float(raw)};
  if (row.pos >= 0 && dim >= NOPE_DIM) {
    Params rp = {};
    rp.cos_sin = p.cos_sin;
    inverse_rope(rp, row.pos, dim, vals[0], vals[1]);
  }
  if (p.fp8_out != 0) {
    dsv41_num::fp8_roundtrip<2, FP8_GROUP / 2>(vals);
  }
  *reinterpret_cast<__half2 *>(p.out_local + ((size_t)r * HEADS + h) * HEAD_DIM + dim) =
      __floats2half2_rn(vals[0], vals[1]);
}

template <bool PACKED, int H = HEADS>
int launch_prefill_pairfast(const Params *params, float *dcp_lse, int include_window_sink, int64_t stream) {
  if (params == nullptr || params->rows <= 0) {
    return -1;
  }
  const Params p = *params;
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int pairs = (p.rows + PAIR_QUERIES - 1) / PAIR_QUERIES;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= MAX_DEVICES) {
    return -1;
  }
  constexpr int PAIR_SMEM_BYTES = static_cast<int>(sizeof(PairSmem));
  if (dcp_lse != nullptr) {
    static std::atomic<bool> opted_in_lse[MAX_DEVICES];
    if (!opted_in_lse[device].load()) {
      const cudaError_t err = cudaFuncSetAttribute(attn_prefill_pairfast_kernel<PACKED, H, true>,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize, PAIR_SMEM_BYTES);
      if (err != cudaSuccess) {
        return static_cast<int>(err);
      }
      opted_in_lse[device].store(true);
    }
    attn_prefill_pairfast_kernel<PACKED, H, true><<<pairs, PAIR_THREADS, PAIR_SMEM_BYTES, s>>>(p, dcp_lse,
                                                                                               include_window_sink);
  } else {
    static std::atomic<bool> opted_in_plain[MAX_DEVICES];
    if (!opted_in_plain[device].load()) {
      const cudaError_t err = cudaFuncSetAttribute(attn_prefill_pairfast_kernel<PACKED, H, false>,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize, PAIR_SMEM_BYTES);
      if (err != cudaSuccess) {
        return static_cast<int>(err);
      }
      opted_in_plain[device].store(true);
    }
    attn_prefill_pairfast_kernel<PACKED, H, false><<<pairs, PAIR_THREADS, PAIR_SMEM_BYTES, s>>>(p, nullptr,
                                                                                                include_window_sink);
  }
  if (p.ring != nullptr) {
    const int tail = p.rows < WINDOW ? p.rows : WINDOW;
    ring_append_kernel<<<tail, RING_APPEND_THREADS, 0, s>>>(p, p.rows - tail);
  }
  return launch_status();
}

template <bool PACKED, int H = HEADS>
int launch_decode_dcp(const Params *params, float *dcp_lse, int include_window_sink, int64_t stream) {
  if (params == nullptr || params->rows <= 0 || params->part_acc == nullptr || params->part_ml == nullptr ||
      dcp_lse == nullptr) {
    return -1;
  }
  const Params p = *params;
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool has_topk = p.topk != nullptr && p.comp != nullptr;
  const int n_blocks = has_topk ? DEC_FULL_BLOCKS : DEC_WINDOW_BLOCKS;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= MAX_DEVICES) {
    return -1;
  }
  static std::atomic<bool> opted_in[MAX_DEVICES];
  if (!opted_in[device].load()) {
    const cudaError_t err = cudaFuncSetAttribute(attn_decode_kernel<PACKED, H>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 static_cast<int>(DECODE_SMEM_BYTES));
    if (err != cudaSuccess) {
      return static_cast<int>(err);
    }
    opted_in[device].store(true);
  }
  attn_decode_kernel<PACKED, H><<<dim3(n_blocks, p.rows), DEC_THREADS, DECODE_SMEM_BYTES, s>>>(p, n_blocks);
  const dim3 merge_grid(H * MERGE_SPLIT, p.rows);
  constexpr int MERGE_THREADS = HEAD_DIM / 2 / MERGE_SPLIT;
  if (has_topk) {
    attn_merge_dcp_kernel<DEC_FULL_BLOCKS, MERGE_SPLIT, H>
        <<<merge_grid, MERGE_THREADS, 0, s>>>(p, dcp_lse, include_window_sink);
  } else {
    attn_merge_dcp_kernel<DEC_WINDOW_BLOCKS, MERGE_SPLIT, H>
        <<<merge_grid, MERGE_THREADS, 0, s>>>(p, dcp_lse, include_window_sink);
  }
  return launch_status();
}

} // namespace

extern "C" int mistralrs_v100_dsv41_attn_decode(const Params *params, int64_t stream) {
  return launch_decode<false, HEADS>(params, stream);
}

extern "C" int mistralrs_v100_dsv41_attn_prefill(const Params *params, int64_t stream) {
  return launch_prefill<false, HEADS>(params, stream);
}

extern "C" int mistralrs_v100_dsv41_attn_decode_fp4(const Params *params, int64_t stream) {
  return launch_decode<true, HEADS>(params, stream);
}

extern "C" int mistralrs_v100_dsv41_attn_prefill_fp4(const Params *params, int64_t stream) {
  return launch_prefill<true, HEADS>(params, stream);
}

extern "C" int mistralrs_v100_dsv41_attn_decode_h8(const Params *params, int64_t stream) {
  return launch_decode<false, HALF_HEADS>(params, stream);
}

extern "C" int mistralrs_v100_dsv41_attn_prefill_h8(const Params *params, int64_t stream) {
  return launch_prefill<false, HALF_HEADS>(params, stream);
}

extern "C" int mistralrs_v100_dsv41_attn_decode_fp4_h8(const Params *params, int64_t stream) {
  return launch_decode<true, HALF_HEADS>(params, stream);
}

extern "C" int mistralrs_v100_dsv41_attn_prefill_fp4_h8(const Params *params, int64_t stream) {
  return launch_prefill<true, HALF_HEADS>(params, stream);
}

extern "C" int mistralrs_v100_dsv41_attn_prefill_pairfast(const Params *params, int64_t stream) {
  return launch_prefill_pairfast<false, HEADS>(params, nullptr, 1, stream);
}

extern "C" int mistralrs_v100_dsv41_attn_prefill_pairfast_fp4(const Params *params, int64_t stream) {
  return launch_prefill_pairfast<true, HEADS>(params, nullptr, 1, stream);
}

extern "C" int mistralrs_v100_dsv41_attn_prefill_dcp(const Params *params, float *dcp_lse, int32_t include_window_sink,
                                                     int32_t packed, int64_t stream) {
  return packed ? launch_prefill_pairfast<true, HEADS>(params, dcp_lse, include_window_sink, stream)
                : launch_prefill_pairfast<false, HEADS>(params, dcp_lse, include_window_sink, stream);
}

extern "C" int mistralrs_v100_dsv41_attn_decode_dcp(const Params *params, float *dcp_lse, int32_t include_window_sink,
                                                    int32_t packed, int64_t stream) {
  return packed ? launch_decode_dcp<true, HEADS>(params, dcp_lse, include_window_sink, stream)
                : launch_decode_dcp<false, HEADS>(params, dcp_lse, include_window_sink, stream);
}

extern "C" size_t mistralrs_v100_dsv41_dcp_bridge_bytes() { return sizeof(Dsv41DcpHostBridge); }

extern "C" size_t mistralrs_v100_dsv41_dcp_max_rows() { return static_cast<size_t>(DSV41_DCP_MAX_ROWS); }

extern "C" int mistralrs_v100_dsv41_dcp_scratch_alloc(void **out_dev) {
  if (out_dev == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  Dsv41DcpDeviceScratch *p = nullptr;
  cudaError_t err = cudaMalloc(reinterpret_cast<void **>(&p), sizeof(Dsv41DcpDeviceScratch));
  if (err != cudaSuccess) {
    return static_cast<int>(err);
  }
  err = cudaMemset(p, 0, sizeof(Dsv41DcpDeviceScratch));
  if (err != cudaSuccess) {
    cudaFree(p);
    return static_cast<int>(err);
  }
  *out_dev = p;
  return 0;
}

extern "C" int mistralrs_v100_dsv41_dcp_scratch_free(void *dev) {
  return dev == nullptr ? 0 : static_cast<int>(cudaFree(dev));
}

extern "C" int mistralrs_v100_dsv41_dcp_host_alloc(size_t bytes, int32_t mapped, void **out_host, void **out_dev) {
  if (out_host == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const unsigned int flags = cudaHostAllocPortable | (mapped ? cudaHostAllocMapped : 0u);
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
  }
  *out_host = h;
  return 0;
}

extern "C" int mistralrs_v100_dsv41_dcp_host_free(void *host) {
  return host == nullptr ? 0 : static_cast<int>(cudaFreeHost(host));
}

extern "C" int mistralrs_v100_dsv41_dcp_host_register_mapped(void *host_ptr, size_t bytes, void **out_dev) {
  if (host_ptr == nullptr || out_dev == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaError_t err = cudaHostRegister(host_ptr, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
  if (err != cudaSuccess && err != cudaErrorHostMemoryAlreadyRegistered) {
    return static_cast<int>(err);
  }
  err = cudaHostGetDevicePointer(out_dev, host_ptr, 0);
  return static_cast<int>(err);
}

extern "C" int mistralrs_v100_dsv41_dcp_host_unregister(void *host_ptr) {
  if (host_ptr == nullptr) {
    return 0;
  }
  const cudaError_t err = cudaHostUnregister(host_ptr);
  return (err == cudaSuccess || err == cudaErrorHostMemoryNotRegistered) ? 0 : static_cast<int>(err);
}

extern "C" int mistralrs_v100_dsv41_dcp2_lse_merge_local(const void *v_local, const float *lse_local,
                                                         const void *v_remote, const float *lse_remote, void *v_out,
                                                         int32_t rows, int32_t heads, int32_t island, int32_t fp8_out,
                                                         int64_t stream) {
  if (rows <= 0 || heads <= 0 || heads > HEADS) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  dsv41_dcp2_lse_merge_local_kernel<<<dim3(heads, rows), DSV41_DCP_MERGE_THREADS, 0, s>>>(
      static_cast<const __half *>(v_local), lse_local, static_cast<const __half *>(v_remote), lse_remote,
      static_cast<__half *>(v_out), heads, island, fp8_out);
  return launch_status();
}

extern "C" int mistralrs_v100_dsv41_dcp2_lse_merge_bridge(const void *v_local, const float *lse_local, void *v_out,
                                                          void *bridge_dev, void *scratch_dev, int32_t rows,
                                                          int32_t heads, int32_t island, int32_t fp8_out,
                                                          int64_t stream) {
  if (rows <= 0 || rows > DSV41_DCP_MAX_ROWS || heads <= 0 || heads > HEADS || bridge_dev == nullptr ||
      scratch_dev == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  dsv41_dcp2_lse_merge_bridge_kernel<<<rows, DSV41_DCP_MERGE_THREADS, 0, s>>>(
      static_cast<const __half *>(v_local), lse_local, static_cast<__half *>(v_out),
      static_cast<Dsv41DcpHostBridge *>(bridge_dev), static_cast<Dsv41DcpDeviceScratch *>(scratch_dev), rows, heads,
      island, fp8_out);
  return launch_status();
}

extern "C" int mistralrs_v100_dsv41_dcp2_dma_exchange(void *shm_bridge, void *tx_host, void *rx_host,
                                                      const void *v_local_dev, const float *lse_local_dev,
                                                      void *v_remote_dev, float *lse_remote_dev, uint32_t *host_seq,
                                                      int32_t rows, int32_t heads, int32_t island, int64_t stream) {
  if (rows <= 0 || rows > DSV41_DCP_MAX_ROWS || heads <= 0 || heads > HEADS || shm_bridge == nullptr ||
      tx_host == nullptr || rx_host == nullptr || host_seq == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const size_t v_bytes = static_cast<size_t>(rows) * heads * HEAD_DIM * sizeof(__half);
  const size_t lse_bytes = static_cast<size_t>(rows) * heads * 2 * sizeof(float);
  cudaError_t err = cudaMemcpyAsync(tx_host, v_local_dev, v_bytes, cudaMemcpyDeviceToHost, s);
  if (err != cudaSuccess) {
    return static_cast<int>(err);
  }
  err = cudaMemcpyAsync(static_cast<uint8_t *>(tx_host) + v_bytes, lse_local_dev, lse_bytes, cudaMemcpyDeviceToHost, s);
  if (err != cudaSuccess) {
    return static_cast<int>(err);
  }
  static thread_local Dsv41DcpDmaHostTask task;
  task.shm_bridge = static_cast<Dsv41DcpHostBridge *>(shm_bridge);
  task.tx_host = static_cast<const uint8_t *>(tx_host);
  task.rx_host = static_cast<uint8_t *>(rx_host);
  task.v_bytes = v_bytes;
  task.lse_bytes = lse_bytes;
  task.host_seq = host_seq;
  task.island = island;
  err = cudaLaunchHostFunc(s, dsv41_dcp_dma_host_exchange_cb, &task);
  if (err != cudaSuccess) {
    return static_cast<int>(err);
  }
  err = cudaMemcpyAsync(v_remote_dev, rx_host, v_bytes, cudaMemcpyHostToDevice, s);
  if (err != cudaSuccess) {
    return static_cast<int>(err);
  }
  err = cudaMemcpyAsync(lse_remote_dev, static_cast<const uint8_t *>(rx_host) + v_bytes, lse_bytes,
                        cudaMemcpyHostToDevice, s);
  return static_cast<int>(err);
}

extern "C" int mistralrs_v100_dsv41_check_island_p2p_clique(int32_t island_base) {
  if (island_base < 0) {
    return 0;
  }
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || island_base + DCP4_PEERS > count) {
    return 0;
  }
  for (int i = 0; i < DCP4_PEERS; ++i) {
    for (int j = 0; j < DCP4_PEERS; ++j) {
      if (i == j) {
        continue;
      }
      int can = 0;
      if (cudaDeviceCanAccessPeer(&can, island_base + i, island_base + j) != cudaSuccess || can == 0) {
        return 0;
      }
    }
  }
  return 1;
}

extern "C" int mistralrs_v100_dsv41_attn_prep_dcp(const Dcp4P2pParams *params, int64_t stream) {
  if (params == nullptr || params->rows <= 0 || params->island_rank < 0 || params->island_rank >= DCP4_PEERS) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  dsv41_attn_prep_dcp_kernel<<<dim3(HEADS, params->rows), 256, 0, s>>>(*params);
  return launch_status();
}

extern "C" int mistralrs_v100_dsv41_dcp_mqa16_p2p(const Dcp4P2pParams *params, int64_t stream) {
  if (params == nullptr || params->rows <= 0 || params->island_rank < 0 || params->island_rank >= DCP4_PEERS) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int local_rows = (params->rows - params->island_rank + DCP4_PEERS - 1) / DCP4_PEERS;
  if (local_rows <= 0) {
    return 0;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (params->packed != 0) {
    dsv41_dcp_mqa16_p2p_kernel<true><<<dim3(2, local_rows), DCP4_THREADS, 0, s>>>(*params);
  } else {
    dsv41_dcp_mqa16_p2p_kernel<false><<<dim3(2, local_rows), DCP4_THREADS, 0, s>>>(*params);
  }
  return launch_status();
}

extern "C" int mistralrs_v100_dsv41_dcp_p2p_combine(const Dcp4P2pParams *params, int64_t stream) {
  if (params == nullptr || params->rows <= 0 || params->island_rank < 0 || params->island_rank >= DCP4_PEERS) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  dsv41_dcp_p2p_combine_kernel<<<dim3(HEADS, params->rows), DSV41_DCP_MERGE_THREADS, 0, s>>>(*params);
  if (params->ring != nullptr) {
    Params rp = {};
    rp.kv_new = params->kv_new;
    rp.ring = params->ring;
    rp.meta = params->meta;
    rp.rows = params->rows;
    const int tail = params->rows < WINDOW ? params->rows : WINDOW;
    ring_append_kernel<<<tail, RING_APPEND_THREADS, 0, s>>>(rp, params->rows - tail);
  }
  return launch_status();
}
