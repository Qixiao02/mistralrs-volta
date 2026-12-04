// Portions adapted from 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM), Apache License 2.0; modified.
// See THIRD_PARTY_NOTICES.md.
// Key-stationary QSA indexer for SM70 prompt chunks: each CTA stages 64 paged block keys into ks[64] once and streams
// warp-direct query pairs across Volta mma.sync.aligned.m8n8k4, followed by an exact deterministic float4 top-k.

#include <algorithm>
#include <climits>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int WORD_BITS = 32;
constexpr int HEADS = 4;
constexpr int HEAD_DIM = 128;
constexpr int TILE_QUERIES = 32;
constexpr int WARP_QUERIES = 4;
constexpr int PAIR_QUERIES = 2;
constexpr int TILE_KEYS = 64;
constexpr int HALF_KEYS = 32;
constexpr int SCORE_WARPS = TILE_QUERIES / WARP_QUERIES;
constexpr int SCORE_THREADS = SCORE_WARPS * WARP;
constexpr int SCORE_MIN_BLOCKS = 2;
constexpr int SCORE_CARVEOUT_PCT = 50;
constexpr int HALVES_PER_VEC = 8;
constexpr int ROW_VECS = HEAD_DIM / HALVES_PER_VEC;
constexpr int K_GROUP_VECS = 4;
constexpr int KEY_VECS = TILE_KEYS * ROW_VECS / SCORE_THREADS;
static_assert(KEY_VECS * SCORE_THREADS == TILE_KEYS * ROW_VECS, "key tiles split evenly");
constexpr int V100_SMS = 80;
constexpr int TARGET_SCORE_CTAS = V100_SMS * 4;
constexpr int MAX_TILES_PER_GROUP = 16;
constexpr int LANE_ROW_MASK = 19;

constexpr int TOPK_THREADS = 256;
constexpr int TOPK_MIN_BLOCKS = 2;
constexpr int TOPK_WARPS = TOPK_THREADS / WARP;
constexpr int FLOATS_PER_VEC = 4;
static_assert(TOPK_WARPS <= WARP, "one warp scans the warp totals");
constexpr int TOPK_BINS = 256;
constexpr unsigned int COARSE_FINE_LO = 0x3d800000u;
constexpr unsigned int COARSE_FINE_HI = 0x45000000u;
constexpr int COARSE_FINE_SHIFT = 19;
constexpr int COARSE_TAIL_SHIFT = 21;
constexpr unsigned int COARSE_FINE_BASE = 2u;
constexpr unsigned int COARSE_TAIL_BASE = 242u;
constexpr unsigned int COARSE_MAX_BIN = 255u;
constexpr int TOP_BYTE_SHIFT = 24;
constexpr int RADIX_BITS = 8;
constexpr int REFINE_PASSES = 3;
constexpr unsigned int BYTE_MASK = 0xffu;
constexpr unsigned int TOP_BYTE_MASK = 0xff000000u;
constexpr int MAX_BLOCKS_512K = 1 << 17;
constexpr int MAX_WORDS_512K = MAX_BLOCKS_512K / WORD_BITS;
constexpr int MAX_BLOCKS = 1 << 18;
constexpr int MAX_WORDS = MAX_BLOCKS / WORD_BITS;
constexpr size_t MAX_VOLTA_SMEM = 96 * 1024;
constexpr int CANDIDATES = 1280;
constexpr int KEY_I8_ROW_BYTES = 136;
constexpr int KEY_I8_SCALE_OFFSET = HEAD_DIM;
constexpr float KEY_I8_QMAX = 127.0f;
constexpr float KEY_I8_INV_QMAX = 1.0f / 127.0f;
constexpr float KEY_I8_F16_MAX = 65504.0f;
constexpr uint32_t KEY_I8_SIGN_FLIP = 0x80808080u;
constexpr uint32_t KEY_I8_EXP_BYTES = 0x64646464u;
constexpr uint32_t KEY_I8_BIAS_HALF2 = 0x64806480u;
constexpr uint32_t KEY_I8_PERM_LO = 0x5140u;
constexpr uint32_t KEY_I8_PERM_HI = 0x7362u;
constexpr uint32_t KEY_I8_HALF_MAG_MASK = 0x7fffu;
// 511.75: 128 * 511.75 == 65504.0 (F16_MAX), so int8 products never overflow f16.
constexpr uint32_t KEY_I8_UNCLAMPED_SCALE_MAX = 0x5fffu;
constexpr int PACK_WARPS = 8;
constexpr int PACK_THREADS = PACK_WARPS * WARP;
static_assert(KEY_I8_ROW_BYTES == 136 && KEY_I8_ROW_BYTES % alignof(uint2) == 0,
              "INT8 block_keys row must stay 8-byte aligned");
static_assert((size_t)2 * MAX_WORDS_512K * sizeof(unsigned int) +
                  (size_t)(TOPK_BINS + 2 * CANDIDATES + TOPK_WARPS + 4) * sizeof(unsigned int) <=
                  48 * 1024,
              "512K top-k smem fits 48 KiB for 2 CTAs/SM on SM70");
static_assert((size_t)2 * MAX_WORDS * sizeof(unsigned int) +
                  (size_t)(TOPK_BINS + 2 * CANDIDATES + TOPK_WARPS + 4) * sizeof(unsigned int) <=
                  MAX_VOLTA_SMEM,
              "1M top-k smem fits 96 KiB Volta opt-in dynamic shared memory");

struct TokenRows {
  const int *tok_seq;
  const int *tok_local;
  const int *seq_start;
  const int *seq_len;
  int n_tokens;
  int n_seqs;
  int q_len;
};

struct PagedTables {
  const int *block_tables;
  const unsigned int *kv_lens;
  int max_blocks_per_seq;
  int block_size;
};

struct SelectArgs {
  const __half *q;
  const void *keys;
  float *scores;
  int *selected;
  int *n_selected;
  TokenRows layout;
  PagedTables pg;
  int stride;
  int chunk_rows;
  int ratio;
  int topk;
  int out_row0;
  int keys_i8;
  int shared_prefix_blocks;
};

struct Pick {
  int bin;
  unsigned int above;
};

__device__ __forceinline__ void mma_m8n8k4_rc(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
               "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  (void)c;
  (void)a0;
  (void)a1;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

// Swizzles 16B shared-memory slots so STS.128 and m8n8k4 RC LDS.128 have zero bank conflicts.
__device__ __forceinline__ int swz_slot(int row, int slot) {
  return slot ^ (((row & 3) << 1) | ((row >> 3) & 1));
}

__device__ __forceinline__ int blocks_of(const SelectArgs &a, int t, int &seq) {
  const TokenRows &l = a.layout;
  seq = l.tok_seq ? l.tok_seq[t] : t / l.q_len;
  if (seq < 0) {
    return 0;
  }
  const int local = l.tok_seq ? l.tok_local[t] : t % l.q_len;
  const int len = l.seq_len ? l.seq_len[seq] : l.q_len;
  const int pos = static_cast<int>(a.pg.kv_lens[seq]) - len + local;
  return pos < 0 ? 0 : (pos + 1) / a.ratio;
}

__device__ __forceinline__ long long key_row(const SelectArgs &a, int seq, int block) {
  const int pos = block * a.ratio;
  const int page = a.pg.block_tables[static_cast<size_t>(seq) * a.pg.max_blocks_per_seq + pos / a.pg.block_size];
  return (static_cast<long long>(page) * a.pg.block_size + pos % a.pg.block_size) / a.ratio;
}

__device__ __forceinline__ void emit_relu_headsum(float *out, int key_base, int limit, int lane, int quad,
                                                  const float (&acc)[8]) {
  const bool odd = (lane & 1) != 0;
  const int cb = quad * 8 + (((lane >> 1) & 1) << 1);
  const int col = key_base + cb + (odd ? 4 : 0);

  const float send0 = fmaxf(odd ? acc[0] : acc[4], 0.0f);
  const float send1 = fmaxf(odd ? acc[1] : acc[5], 0.0f);
  const float send2 = fmaxf(odd ? acc[2] : acc[6], 0.0f);
  const float send3 = fmaxf(odd ? acc[3] : acc[7], 0.0f);
  const float recv0 = __shfl_xor_sync(FULL_MASK, send0, 1);
  const float recv1 = __shfl_xor_sync(FULL_MASK, send1, 1);
  const float recv2 = __shfl_xor_sync(FULL_MASK, send2, 1);
  const float recv3 = __shfl_xor_sync(FULL_MASK, send3, 1);
  const float own0 = fmaxf(odd ? acc[4] : acc[0], 0.0f);
  const float own1 = fmaxf(odd ? acc[5] : acc[1], 0.0f);
  const float own2 = fmaxf(odd ? acc[6] : acc[2], 0.0f);
  const float own3 = fmaxf(odd ? acc[7] : acc[3], 0.0f);

  const float h0_0 = odd ? recv0 : own0;
  const float h1_0 = odd ? own0 : recv0;
  const float h2_0 = odd ? recv2 : own2;
  const float h3_0 = odd ? own2 : recv2;
  const float h0_1 = odd ? recv1 : own1;
  const float h1_1 = odd ? own1 : recv1;
  const float h2_1 = odd ? recv3 : own3;
  const float h3_1 = odd ? own3 : recv3;

  const float s0 = __fadd_rn(__fadd_rn(__fadd_rn(h0_0, h1_0), h2_0), h3_0);
  const float s1 = __fadd_rn(__fadd_rn(__fadd_rn(h0_1, h1_1), h2_1), h3_1);

  if (col + 1 < limit) {
    *reinterpret_cast<float2 *>(out + col) = make_float2(s0, s1);
  } else if (col < limit) {
    out[col] = s0;
  }
}

__device__ __forceinline__ __half2 i8_as_half2(uint32_t bits) {
  return *reinterpret_cast<const __half2 *>(&bits);
}

__device__ __forceinline__ uint32_t i8_as_u32(__half2 v) {
  return *reinterpret_cast<const uint32_t *>(&v);
}

__device__ __forceinline__ uint4 unpack_i8x8_to_h8(uint2 qw, __half scale_h) {
  const __half2 bias = i8_as_half2(KEY_I8_BIAS_HALF2);
  const uint32_t ux = qw.x ^ KEY_I8_SIGN_FLIP;
  const uint32_t uy = qw.y ^ KEY_I8_SIGN_FLIP;
  const __half2 p0 = __hsub2(i8_as_half2(__byte_perm(ux, KEY_I8_EXP_BYTES, KEY_I8_PERM_LO)), bias);
  const __half2 p1 = __hsub2(i8_as_half2(__byte_perm(ux, KEY_I8_EXP_BYTES, KEY_I8_PERM_HI)), bias);
  const __half2 p2 = __hsub2(i8_as_half2(__byte_perm(uy, KEY_I8_EXP_BYTES, KEY_I8_PERM_LO)), bias);
  const __half2 p3 = __hsub2(i8_as_half2(__byte_perm(uy, KEY_I8_EXP_BYTES, KEY_I8_PERM_HI)), bias);
  const uint32_t scale_bits = __half_as_ushort(scale_h);
  if ((scale_bits & KEY_I8_HALF_MAG_MASK) <= KEY_I8_UNCLAMPED_SCALE_MAX) {
    const __half2 sc = __half2half2(scale_h);
    return make_uint4(i8_as_u32(__hmul2(p0, sc)), i8_as_u32(__hmul2(p1, sc)),
                      i8_as_u32(__hmul2(p2, sc)), i8_as_u32(__hmul2(p3, sc)));
  }
  const float scale = __half2float(scale_h);
  const __half2 pairs[4] = {p0, p1, p2, p3};
  uint32_t words[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(pairs[i]);
    const float lo = fminf(KEY_I8_F16_MAX, fmaxf(-KEY_I8_F16_MAX, f.x * scale));
    const float hi = fminf(KEY_I8_F16_MAX, fmaxf(-KEY_I8_F16_MAX, f.y * scale));
    words[i] = i8_as_u32(__floats2half2_rn(lo, hi));
  }
  return make_uint4(words[0], words[1], words[2], words[3]);
}

template <bool KEYS_I8>
__device__ __forceinline__ void stage_key_tile(__half (&ks)[TILE_KEYS][HEAD_DIM], const SelectArgs &a, int seq,
                                               int key0, int max_blocks_seq, int tx) {
#pragma unroll
  for (int i = 0; i < KEY_VECS; ++i) {
    const int idx = i * SCORE_THREADS + tx;
    const int j_local = idx / ROW_VECS;
    const int slot = idx % ROW_VECS;
    const int j = key0 + j_local;
    uint4 kv = make_uint4(0u, 0u, 0u, 0u);
    if (j < max_blocks_seq) {
      const long long krow = key_row(a, seq, j);
      if constexpr (KEYS_I8) {
        const uint8_t *row_ptr = static_cast<const uint8_t *>(a.keys) + krow * KEY_I8_ROW_BYTES;
        const uint2 qw = __ldg(reinterpret_cast<const uint2 *>(row_ptr + slot * HALVES_PER_VEC));
        const __half sc = __ldg(reinterpret_cast<const __half *>(row_ptr + KEY_I8_SCALE_OFFSET));
        kv = unpack_i8x8_to_h8(qw, sc);
      } else {
        const __half *f16_keys = static_cast<const __half *>(a.keys);
        kv = __ldg(reinterpret_cast<const uint4 *>(f16_keys + krow * HEAD_DIM + slot * HALVES_PER_VEC));
      }
    }
    *reinterpret_cast<uint4 *>(&ks[j_local][swz_slot(j_local, slot) * HALVES_PER_VEC]) = kv;
  }
}

__device__ __forceinline__ void score_warp_queries(const SelectArgs &a, const __half (&ks)[TILE_KEYS][HEAD_DIM],
                                                   int row0, int key0, int qw0, int lim_a, int lim_b, int lane,
                                                   int quad, int mma_row, int ck0, int ck1) {
  const bool active_a = __any_sync(FULL_MASK, lim_a > 0);
  const bool active_b = __any_sync(FULL_MASK, lim_b > 0);
  if (!active_a && !active_b) {
    return;
  }
  const __half *qt_row = a.q + (static_cast<size_t>(row0 + qw0) * HEADS + mma_row) * HEAD_DIM;

  float acc0_a[8] = {};
  float acc1_a[8] = {};
  float acc0_b[8] = {};
  float acc1_b[8] = {};

#pragma unroll
  for (int slot_base = 0; slot_base < ROW_VECS; slot_base += K_GROUP_VECS) {
    uint4 q_ld_a = make_uint4(0u, 0u, 0u, 0u);
    uint4 q_ld_b = make_uint4(0u, 0u, 0u, 0u);
    const int col_h = (slot_base + quad) * HALVES_PER_VEC;
    if (lim_a > 0) {
      q_ld_a = __ldg(reinterpret_cast<const uint4 *>(qt_row + col_h));
    }
    if (lim_b > 0) {
      q_ld_b = __ldg(reinterpret_cast<const uint4 *>(qt_row + PAIR_QUERIES * HEADS * HEAD_DIM + col_h));
    }

#pragma unroll
    for (int sub = 0; sub < K_GROUP_VECS; ++sub) {
      const int slot = slot_base + sub;
      const int src_lane = (lane & LANE_ROW_MASK) | (sub << 2);
      const uint32_t qa0 = __shfl_sync(FULL_MASK, q_ld_a.x, src_lane);
      const uint32_t qa1 = __shfl_sync(FULL_MASK, q_ld_a.y, src_lane);
      const uint32_t qb0 = __shfl_sync(FULL_MASK, q_ld_b.x, src_lane);
      const uint32_t qb1 = __shfl_sync(FULL_MASK, q_ld_b.y, src_lane);
      const uint4 kb0 = *reinterpret_cast<const uint4 *>(&ks[ck0][swz_slot(ck0, slot) * HALVES_PER_VEC]);
      mma_m8n8k4_rc(acc0_a, qa0, qa1, kb0.x, kb0.y);
      mma_m8n8k4_rc(acc0_b, qb0, qb1, kb0.x, kb0.y);
      const uint4 kb1 = *reinterpret_cast<const uint4 *>(&ks[ck1][swz_slot(ck1, slot) * HALVES_PER_VEC]);
      mma_m8n8k4_rc(acc1_a, qa0, qa1, kb1.x, kb1.y);
      mma_m8n8k4_rc(acc1_b, qb0, qb1, kb1.x, kb1.y);

      const uint32_t qa2 = __shfl_sync(FULL_MASK, q_ld_a.z, src_lane);
      const uint32_t qa3 = __shfl_sync(FULL_MASK, q_ld_a.w, src_lane);
      const uint32_t qb2 = __shfl_sync(FULL_MASK, q_ld_b.z, src_lane);
      const uint32_t qb3 = __shfl_sync(FULL_MASK, q_ld_b.w, src_lane);
      mma_m8n8k4_rc(acc0_a, qa2, qa3, kb0.z, kb0.w);
      mma_m8n8k4_rc(acc0_b, qb2, qb3, kb0.z, kb0.w);
      mma_m8n8k4_rc(acc1_a, qa2, qa3, kb1.z, kb1.w);
      mma_m8n8k4_rc(acc1_b, qb2, qb3, kb1.z, kb1.w);
    }
  }

  if (active_a) {
    const int qi_a = qw0 + ((lane & 16) ? 1 : 0);
    float *out_a = a.scores + static_cast<size_t>(lim_a > 0 ? qi_a : 0) * a.stride;
    emit_relu_headsum(out_a, key0, lim_a, lane, quad, acc0_a);
    emit_relu_headsum(out_a, key0 + HALF_KEYS, lim_a, lane, quad, acc1_a);
  }
  if (active_b) {
    const int qi_b = qw0 + PAIR_QUERIES + ((lane & 16) ? 1 : 0);
    float *out_b = a.scores + static_cast<size_t>(lim_b > 0 ? qi_b : 0) * a.stride;
    emit_relu_headsum(out_b, key0, lim_b, lane, quad, acc0_b);
    emit_relu_headsum(out_b, key0 + HALF_KEYS, lim_b, lane, quad, acc1_b);
  }
}

// Key-stationary SM70 scorer: stages 64 paged keys into ks[64] once per shared-prefix tile or active sequence.
template <bool KEYS_I8>
__global__ void __launch_bounds__(SCORE_THREADS, SCORE_MIN_BLOCKS)
    qsa_tc_score_kernel(SelectArgs a, int row0, int rows, int tiles_per_group) {
  __shared__ __align__(16) __half ks[TILE_KEYS][HEAD_DIM];
  __shared__ int s_meta[4];

  const int kt = blockIdx.x;
  const int key0 = kt * TILE_KEYS;
  const int q0 = blockIdx.y * tiles_per_group * TILE_QUERIES;
  const int q1 = min(rows, q0 + tiles_per_group * TILE_QUERIES);
  if (q0 >= q1) {
    return;
  }

  const int tx = threadIdx.x;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const int quad = (lane >> 2) & 3;
  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int ck0 = quad * 8 + mma_row;
  const int ck1 = HALF_KEYS + ck0;

  const bool single_seq_flat =
      (a.layout.n_seqs == 1 && a.layout.tok_seq == nullptr && a.layout.seq_len == nullptr);

  // Tiles strictly inside shared_prefix_blocks load keys once and score all active sequences together.
  if (!single_seq_flat && a.shared_prefix_blocks > 0 && key0 + TILE_KEYS <= a.shared_prefix_blocks) {
    if (tx == 0) {
      s_meta[0] = q1;
      s_meta[1] = -1;
      s_meta[2] = 0;
      s_meta[3] = -1;
    }
    __syncthreads();

    int my_first_r = q1;
    int my_last_r = -1;
    int my_max_nb = 0;
    int my_max_seq = -1;
    for (int r = q0 + tx; r < q1; r += SCORE_THREADS) {
      int s = -1;
      const int nb = blocks_of(a, row0 + r, s);
      if (s >= 0 && nb > a.topk && nb > key0) {
        my_first_r = min(my_first_r, r);
        my_last_r = max(my_last_r, r);
        if (nb > my_max_nb) {
          my_max_nb = nb;
          my_max_seq = s;
        }
      }
    }
    if (my_first_r < q1) {
      atomicMin(&s_meta[0], my_first_r);
      atomicMax(&s_meta[1], my_last_r);
      atomicMax(&s_meta[2], my_max_nb);
    }
    __syncthreads();
    const int first_r = s_meta[0];
    const int last_r = s_meta[1];
    const int max_blocks_any = s_meta[2];
    if (first_r > last_r) {
      return;
    }
    if (my_max_nb == max_blocks_any && my_max_seq >= 0) {
      atomicMax(&s_meta[3], my_max_seq);
    }
    __syncthreads();
    const int ref_seq = s_meta[3];
    stage_key_tile<KEYS_I8>(ks, a, ref_seq, key0, max_blocks_any, tx);
    __syncthreads();

    const int step_r0 = q0 + ((first_r - q0) / TILE_QUERIES) * TILE_QUERIES;
    for (int step_r = step_r0; step_r <= last_r; step_r += TILE_QUERIES) {
      const int qw0 = step_r + warp * WARP_QUERIES;
      int my_lim = 0;
      if (lane < WARP_QUERIES) {
        const int r = qw0 + lane;
        int s = -1;
        const int nb = (r < q1) ? blocks_of(a, row0 + r, s) : 0;
        my_lim = (s >= 0 && nb > a.topk && nb > key0) ? nb : 0;
      }
      const int lim_a = __shfl_sync(FULL_MASK, my_lim, (lane & 16) ? 1 : 0);
      const int lim_b = __shfl_sync(FULL_MASK, my_lim, (lane & 16) ? 3 : 2);
      score_warp_queries(a, ks, row0, key0, qw0, lim_a, lim_b, lane, quad, mma_row, ck0, ck1);
    }
    return;
  }

  int start_seq = INT_MAX;
  if (single_seq_flat) {
    const int kv_len = static_cast<int>(a.pg.kv_lens[0]);
    const int last_pos = kv_len - a.layout.q_len + row0 + q1 - 1;
    const int max_nb = (last_pos < 0 || row0 + q1 - 1 >= a.layout.q_len) ? 0 : (last_pos + 1) / a.ratio;
    if (max_nb <= a.topk || max_nb <= key0) {
      return;
    }
    start_seq = 0;
  } else {
    int local_first_seq = INT_MAX;
    for (int r = q0 + tx; r < q1; r += SCORE_THREADS) {
      int s = -1;
      const int nb = blocks_of(a, row0 + r, s);
      if (s >= 0 && nb > a.topk && nb > key0 && s < local_first_seq) {
        local_first_seq = s;
      }
    }
    if (tx == 0) {
      s_meta[0] = INT_MAX;
    }
    __syncthreads();
    if (local_first_seq < INT_MAX) {
      atomicMin(&s_meta[0], local_first_seq);
    }
    __syncthreads();
    start_seq = s_meta[0];
  }

  const int flat_base_pos = single_seq_flat ? (static_cast<int>(a.pg.kv_lens[0]) - a.layout.q_len + row0) : 0;
  const int flat_r_end = single_seq_flat ? min(q1, max(q0, a.layout.q_len - row0)) : q1;

  for (int seq = start_seq; seq < INT_MAX;) {
    int first_r = q1;
    int last_r = -1;
    int max_blocks_seq = 0;
    int next_seq = INT_MAX;

    if (single_seq_flat) {
      if (flat_r_end > q0) {
        const int last_pos = flat_base_pos + flat_r_end - 1;
        max_blocks_seq = last_pos < 0 ? 0 : (last_pos + 1) / a.ratio;
        const int need_blocks = max(a.topk, key0) + 1;
        if (max_blocks_seq >= need_blocks) {
          const int min_pos = need_blocks * a.ratio - 1;
          first_r = max(q0, min_pos - flat_base_pos);
          last_r = flat_r_end - 1;
        }
      }
    } else {
      if (tx == 0) {
        s_meta[0] = q1;
        s_meta[1] = -1;
        s_meta[2] = 0;
        s_meta[3] = INT_MAX;
      }
      __syncthreads();

      int my_first_r = q1;
      int my_last_r = -1;
      int my_max_nb = 0;
      int my_next_seq = INT_MAX;
      for (int r = q0 + tx; r < q1; r += SCORE_THREADS) {
        int s = -1;
        const int nb = blocks_of(a, row0 + r, s);
        if (s >= 0 && nb > a.topk && nb > key0) {
          if (s == seq) {
            my_first_r = min(my_first_r, r);
            my_last_r = max(my_last_r, r);
            my_max_nb = max(my_max_nb, nb);
          } else if (s > seq) {
            my_next_seq = min(my_next_seq, s);
          }
        }
      }
      if (my_first_r < q1) {
        atomicMin(&s_meta[0], my_first_r);
        atomicMax(&s_meta[1], my_last_r);
        atomicMax(&s_meta[2], my_max_nb);
      }
      if (my_next_seq < INT_MAX) {
        atomicMin(&s_meta[3], my_next_seq);
      }
      __syncthreads();

      first_r = s_meta[0];
      last_r = s_meta[1];
      max_blocks_seq = s_meta[2];
      next_seq = s_meta[3];
    }

    if (first_r <= last_r) {
      stage_key_tile<KEYS_I8>(ks, a, seq, key0, max_blocks_seq, tx);
      __syncthreads();

      const int step_r0 = q0 + ((first_r - q0) / TILE_QUERIES) * TILE_QUERIES;
      for (int step_r = step_r0; step_r <= last_r; step_r += TILE_QUERIES) {
        const int qw0 = step_r + warp * WARP_QUERIES;
        int my_lim = 0;
        if (lane < WARP_QUERIES) {
          const int r = qw0 + lane;
          if (single_seq_flat) {
            const int pos = flat_base_pos + r;
            const int nb = (r < flat_r_end && pos >= 0) ? (pos + 1) / a.ratio : 0;
            my_lim = (nb > a.topk && nb > key0) ? nb : 0;
          } else {
            int s = -1;
            const int nb = (r < q1) ? blocks_of(a, row0 + r, s) : 0;
            my_lim = (s == seq && nb > a.topk && nb > key0) ? nb : 0;
          }
        }
        const int lim_a = __shfl_sync(FULL_MASK, my_lim, (lane & 16) ? 1 : 0);
        const int lim_b = __shfl_sync(FULL_MASK, my_lim, (lane & 16) ? 3 : 2);
        score_warp_queries(a, ks, row0, key0, qw0, lim_a, lim_b, lane, quad, mma_row, ck0, ck1);
      }
      if (next_seq < INT_MAX) {
        __syncthreads();
      }
    }
    seq = next_seq;
  }
}

__device__ __forceinline__ unsigned int score_key(float v) {
  return v > 0.0f ? __float_as_uint(v) : 0u;
}

// Monotone 256-bin mapping with 4 mantissa bits over [0.0625, 2048.0) so active bins fit in SMEM CANDIDATES.
__device__ __forceinline__ unsigned int coarse_bin(unsigned int key) {
  if (key == 0u) {
    return 0u;
  }
  if (key < COARSE_FINE_LO) {
    return 1u;
  }
  if (key < COARSE_FINE_HI) {
    return COARSE_FINE_BASE + ((key - COARSE_FINE_LO) >> COARSE_FINE_SHIFT);
  }
  return min(COARSE_MAX_BIN, COARSE_TAIL_BASE + ((key - COARSE_FINE_HI) >> COARSE_TAIL_SHIFT));
}

template <typename F>
__device__ __forceinline__ void for_each_key(const float *row, int nb, F f) {
  const int vecs = nb / FLOATS_PER_VEC;
  const float4 *row4 = reinterpret_cast<const float4 *>(row);
  for (int i = threadIdx.x; i < vecs; i += TOPK_THREADS) {
    const float4 v = __ldg(row4 + i);
    const int j = i * FLOATS_PER_VEC;
    f(j, score_key(v.x));
    f(j + 1, score_key(v.y));
    f(j + 2, score_key(v.z));
    f(j + 3, score_key(v.w));
  }
  for (int j = vecs * FLOATS_PER_VEC + threadIdx.x; j < nb; j += TOPK_THREADS) {
    f(j, score_key(row[j]));
  }
}

__device__ __forceinline__ unsigned int block_exclusive_sum(unsigned int v, unsigned int *warp_sums) {
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  unsigned int x = v;
#pragma unroll
  for (int o = 1; o < WARP; o <<= 1) {
    const unsigned int y = __shfl_up_sync(FULL_MASK, x, o);
    if (lane >= o) {
      x += y;
    }
  }
  __syncthreads();
  if (lane == WARP - 1) {
    warp_sums[warp] = x;
  }
  __syncthreads();
  if (warp == 0) {
    unsigned int w = lane < TOPK_WARPS ? warp_sums[lane] : 0u;
#pragma unroll
    for (int o = 1; o < WARP; o <<= 1) {
      const unsigned int y = __shfl_up_sync(FULL_MASK, w, o);
      if (lane >= o) {
        w += y;
      }
    }
    if (lane < TOPK_WARPS) {
      warp_sums[lane] = w;
    }
  }
  __syncthreads();
  return x - v + (warp > 0 ? warp_sums[warp - 1] : 0u);
}

__device__ __forceinline__ Pick pick_bin_256(const unsigned int *hist, unsigned int need, unsigned int *warp_sums,
                                             Pick *result) {
  const int bin = TOPK_BINS - 1 - static_cast<int>(threadIdx.x);
  const unsigned int c = hist[bin];
  const unsigned int acc = block_exclusive_sum(c, warp_sums);
  if (acc < need && acc + c >= need) {
    *result = Pick{bin, acc};
  }
  __syncthreads();
  return *result;
}

__device__ __forceinline__ void mark(unsigned int *picked, unsigned int *ties, unsigned int block, unsigned int key,
                                     unsigned int pivot) {
  const unsigned int bit = 1u << (block % WORD_BITS);
  if (key > pivot) {
    atomicOr(&picked[block / WORD_BITS], bit);
  } else if (key == pivot) {
    atomicOr(&ties[block / WORD_BITS], bit);
  }
}

template <int MIN_BLOCKS>
__global__ void __launch_bounds__(TOPK_THREADS, MIN_BLOCKS) qsa_tc_topk_kernel(SelectArgs a, int row0) {
  extern __shared__ unsigned int dyn_bits[];
  const int max_words = (a.stride + WORD_BITS - 1) / WORD_BITS;
  unsigned int *picked = dyn_bits;
  unsigned int *ties = dyn_bits + max_words;
  __shared__ unsigned int hist[TOPK_BINS];
  __shared__ unsigned int cand_key[CANDIDATES];
  // 32-bit block indices are required past 256K (65536 blocks).
  __shared__ uint32_t cand_block[CANDIDATES];
  __shared__ unsigned int warp_sums[TOPK_WARPS];
  __shared__ unsigned int n_cand;
  __shared__ Pick pick;

  const int tid = threadIdx.x;
  const int t = row0 + blockIdx.x;
  int seq;
  const int nb = blocks_of(a, t, seq);
  int *out = a.selected + static_cast<size_t>(t - a.out_row0) * a.topk;
  if (nb <= a.topk) {
    for (int i = tid; i < a.topk; i += TOPK_THREADS) {
      out[i] = i < nb ? i : -1;
    }
    if (tid == 0) {
      a.n_selected[t - a.out_row0] = nb;
    }
    return;
  }

  const float *row = a.scores + static_cast<size_t>(blockIdx.x) * a.stride;
  const int words = (nb + WORD_BITS - 1) / WORD_BITS;
  hist[tid] = 0u;
  for (int i = tid; i < words; i += TOPK_THREADS) {
    picked[i] = 0u;
  }
  if (tid == 0) {
    n_cand = 0u;
  }
  __syncthreads();

  for_each_key(row, nb, [&](int, unsigned int key) { atomicAdd(&hist[coarse_bin(key)], 1u); });
  __syncthreads();
  const Pick coarse = pick_bin_256(hist, a.topk, warp_sums, &pick);
  const int in_bin = hist[coarse.bin];
  const bool cached = in_bin <= CANDIDATES;
  __syncthreads();

  hist[tid] = 0u;
  __syncthreads();
  for_each_key(row, nb, [&](int j, unsigned int key) {
    const int bin = static_cast<int>(coarse_bin(key));
    if (bin > coarse.bin) {
      atomicOr(&picked[j / WORD_BITS], 1u << (j % WORD_BITS));
    } else if (bin == coarse.bin) {
      if (coarse.bin > 0) {
        atomicAdd(&hist[key >> TOP_BYTE_SHIFT], 1u);
      }
      if (cached) {
        const unsigned int c = atomicAdd(&n_cand, 1u);
        cand_block[c] = static_cast<uint32_t>(j);
        cand_key[c] = key;
      }
    }
  });
  __syncthreads();

  unsigned int need = a.topk - coarse.above;
  unsigned int pivot = 0u;
  if (coarse.bin > 0) {
    const Pick p0 = pick_bin_256(hist, need, warp_sums, &pick);
    need -= p0.above;
    unsigned int prefix = static_cast<unsigned int>(p0.bin) << TOP_BYTE_SHIFT;
    unsigned int mask = TOP_BYTE_MASK;

#pragma unroll
    for (int pass = 0; pass < REFINE_PASSES; ++pass) {
      const int shift = TOP_BYTE_SHIFT - (pass + 1) * RADIX_BITS;
      hist[tid] = 0u;
      __syncthreads();
      if (cached) {
        for (int i = tid; i < in_bin; i += TOPK_THREADS) {
          const unsigned int key = cand_key[i];
          if ((key & mask) == prefix) {
            atomicAdd(&hist[(key >> shift) & BYTE_MASK], 1u);
          }
        }
      } else {
        for_each_key(row, nb, [&](int, unsigned int key) {
          if (static_cast<int>(coarse_bin(key)) == coarse.bin && (key & mask) == prefix) {
            atomicAdd(&hist[(key >> shift) & BYTE_MASK], 1u);
          }
        });
      }
      __syncthreads();
      const Pick pf = pick_bin_256(hist, need, warp_sums, &pick);
      need -= pf.above;
      prefix |= static_cast<unsigned int>(pf.bin) << shift;
      mask |= BYTE_MASK << shift;
    }
    pivot = prefix;
  }

  for (int i = tid; i < words; i += TOPK_THREADS) {
    ties[i] = 0u;
  }
  __syncthreads();
  if (cached) {
    for (int i = tid; i < in_bin; i += TOPK_THREADS) {
      mark(picked, ties, cand_block[i], cand_key[i], pivot);
    }
  } else {
    for_each_key(row, nb, [&](int j, unsigned int key) {
      if (static_cast<int>(coarse_bin(key)) == coarse.bin) {
        mark(picked, ties, j, key, pivot);
      }
    });
  }
  __syncthreads();

  const int per = (words + TOPK_THREADS - 1) / TOPK_THREADS;
  const int w0 = min(tid * per, words);
  const int w1 = min(w0 + per, words);
  unsigned int local = 0u;
  for (int w = w0; w < w1; ++w) {
    local += __popc(ties[w]);
  }
  unsigned int seen = block_exclusive_sum(local, warp_sums);
  for (int w = w0; w < w1 && seen < need; ++w) {
    unsigned int bits = ties[w];
    unsigned int keep = 0u;
    for (; bits != 0u && seen < need; ++seen) {
      const unsigned int low = bits & (0u - bits);
      keep |= low;
      bits ^= low;
    }
    picked[w] |= keep;
  }
  __syncthreads();
  local = 0u;
  for (int w = w0; w < w1; ++w) {
    local += __popc(picked[w]);
  }
  unsigned int slot = block_exclusive_sum(local, warp_sums);
  for (int w = w0; w < w1; ++w) {
    for (unsigned int bits = picked[w]; bits != 0u; bits &= bits - 1u) {
      out[slot++] = w * WORD_BITS + __ffs(bits) - 1;
    }
  }
  if (tid == 0) {
    a.n_selected[t - a.out_row0] = a.topk;
  }
}

__global__ void __launch_bounds__(PACK_THREADS)
    qsa_block_keys_pack_i8_kernel(const __half *__restrict__ src_f16, uint8_t *__restrict__ dst_i8, int n_blocks) {
  const int row = static_cast<int>(blockIdx.x) * PACK_WARPS + (threadIdx.x >> 5);
  if (row >= n_blocks) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const __half *src = src_f16 + static_cast<size_t>(row) * HEAD_DIM + lane * 4;
  const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(src));
  const float2 f0 = __half22float2(i8_as_half2(raw.x));
  const float2 f1 = __half22float2(i8_as_half2(raw.y));
  const float v[4] = {f0.x, f0.y, f1.x, f1.y};
  float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, off));
  }
  const float raw_scale = fminf(amax * KEY_I8_INV_QMAX, KEY_I8_F16_MAX);
  const __half scale_h = __float2half_rn(raw_scale);
  const float scale_f = __half2float(scale_h);
  const float inv_scale = scale_f > 0.0f ? (1.0f / scale_f) : 0.0f;
  uint32_t packed = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float qf = fminf(KEY_I8_QMAX, fmaxf(-KEY_I8_QMAX, rintf(v[i] * inv_scale)));
    const int qi = static_cast<int>(qf);
    packed |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * i);
  }
  uint8_t *dst = dst_i8 + static_cast<size_t>(row) * KEY_I8_ROW_BYTES;
  reinterpret_cast<uint32_t *>(dst)[lane] = packed;
  if (lane == 0) {
    *reinterpret_cast<__half *>(dst + KEY_I8_SCALE_OFFSET) = scale_h;
    *reinterpret_cast<uint16_t *>(dst + KEY_I8_SCALE_OFFSET + 2) = 0u;
    *reinterpret_cast<uint32_t *>(dst + KEY_I8_SCALE_OFFSET + 4) = 0u;
  }
}

__global__ void __launch_bounds__(PACK_THREADS)
    qsa_block_keys_dequant_i8_kernel(const uint8_t *__restrict__ src_i8, __half *__restrict__ dst_f16, int n_blocks) {
  const size_t total_vecs = static_cast<size_t>(n_blocks) * ROW_VECS;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * PACK_THREADS + threadIdx.x; idx < total_vecs;
       idx += static_cast<size_t>(gridDim.x) * PACK_THREADS) {
    const size_t row = idx / ROW_VECS;
    const int slot = static_cast<int>(idx % ROW_VECS);
    const uint8_t *src = src_i8 + row * KEY_I8_ROW_BYTES;
    const uint2 qw = __ldg(reinterpret_cast<const uint2 *>(src + slot * HALVES_PER_VEC));
    const __half sc = __ldg(reinterpret_cast<const __half *>(src + KEY_I8_SCALE_OFFSET));
    *reinterpret_cast<uint4 *>(dst_f16 + row * HEAD_DIM + slot * HALVES_PER_VEC) =
        unpack_i8x8_to_h8(qw, sc);
  }
}

cudaError_t configure_tc_indexer_device() {
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) {
    return err;
  }
  static uint32_t configured_mask = 0u;
  const uint32_t dev_bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if ((configured_mask & dev_bit) == 0u) {
    constexpr int TOPK_1M_DYN_SMEM = static_cast<int>(2 * static_cast<size_t>(MAX_WORDS) * sizeof(unsigned int));
    if ((err = cudaFuncSetAttribute(qsa_tc_score_kernel<false>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    SCORE_CARVEOUT_PCT)) != cudaSuccess ||
        (err = cudaFuncSetAttribute(qsa_tc_score_kernel<true>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    SCORE_CARVEOUT_PCT)) != cudaSuccess ||
        (err = cudaFuncSetAttribute(qsa_tc_topk_kernel<TOPK_MIN_BLOCKS>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared)) != cudaSuccess ||
        (err = cudaFuncSetAttribute(qsa_tc_topk_kernel<1>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared)) != cudaSuccess ||
        (err = cudaFuncSetAttribute(qsa_tc_topk_kernel<1>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    TOPK_1M_DYN_SMEM)) != cudaSuccess) {
      return err;
    }
    configured_mask |= dev_bit;
  }
  return cudaSuccess;
}

void launch_score_chunk(const SelectArgs &a, int row0, int rows, int key_tiles, cudaStream_t s) {
  const int query_tiles = (rows + TILE_QUERIES - 1) / TILE_QUERIES;
  const int min_groups = (query_tiles + MAX_TILES_PER_GROUP - 1) / MAX_TILES_PER_GROUP;
  const int target_groups = (TARGET_SCORE_CTAS + key_tiles - 1) / key_tiles;
  const int q_groups = std::max(1, std::min(query_tiles, std::max(min_groups, target_groups)));
  const int tiles_per_group = (query_tiles + q_groups - 1) / q_groups;
  const int active_q_groups = (query_tiles + tiles_per_group - 1) / tiles_per_group;
  if (a.keys_i8 != 0) {
    qsa_tc_score_kernel<true><<<dim3(key_tiles, active_q_groups), SCORE_THREADS, 0, s>>>(a, row0, rows,
                                                                                          tiles_per_group);
  } else {
    qsa_tc_score_kernel<false><<<dim3(key_tiles, active_q_groups), SCORE_THREADS, 0, s>>>(a, row0, rows,
                                                                                           tiles_per_group);
  }
}

}  // namespace

extern "C" int32_t mistralrs_v100_qsa_tc_max_blocks() { return MAX_BLOCKS; }

// Scores and selects tokens [row_begin, row_end), chunk_rows at a time; stride must be 4-float aligned for float4.
extern "C" int32_t mistralrs_v100_qsa_tc_select(SelectArgs a, int32_t row_begin, int32_t row_end, int64_t stream) {
  if (a.stride <= 0 || a.stride > MAX_BLOCKS || a.stride % FLOATS_PER_VEC != 0 || row_begin < 0 ||
      row_begin > row_end || row_end > a.layout.n_tokens ||
      (row_begin < row_end && (row_begin % TILE_QUERIES != 0 || a.out_row0 > row_begin))) {
    return cudaErrorInvalidValue;
  }
  cudaError_t err = configure_tc_indexer_device();
  if (err != cudaSuccess) {
    return err;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int key_tiles = (a.stride + TILE_KEYS - 1) / TILE_KEYS;
  constexpr size_t TOPK_SMEM_512K = 2 * static_cast<size_t>(MAX_WORDS_512K) * sizeof(unsigned int);
  const size_t topk_smem = 2 * static_cast<size_t>((a.stride + WORD_BITS - 1) / WORD_BITS) * sizeof(unsigned int);
  for (int row0 = row_begin; row0 < row_end; row0 += a.chunk_rows) {
    const int rows = std::min(a.chunk_rows, row_end - row0);
    launch_score_chunk(a, row0, rows, key_tiles, s);
    if (topk_smem <= TOPK_SMEM_512K) {
      qsa_tc_topk_kernel<TOPK_MIN_BLOCKS><<<rows, TOPK_THREADS, topk_smem, s>>>(a, row0);
    } else {
      qsa_tc_topk_kernel<1><<<rows, TOPK_THREADS, topk_smem, s>>>(a, row0);
    }
  }
  return cudaGetLastError();
}

// Scores tokens [row_begin, row_end) into a.scores without running single-CTA top-k (for qsa_topk_long handoff).
extern "C" int32_t mistralrs_v100_qsa_tc_score_only(SelectArgs a, int32_t row_begin, int32_t row_end, int64_t stream) {
  if (a.stride <= 0 || a.stride > MAX_BLOCKS || a.stride % FLOATS_PER_VEC != 0 || row_begin < 0 ||
      row_begin > row_end || row_end > a.layout.n_tokens || (row_end - row_begin) > a.chunk_rows) {
    return cudaErrorInvalidValue;
  }
  if (row_begin == row_end) {
    return cudaSuccess;
  }
  cudaError_t err = configure_tc_indexer_device();
  if (err != cudaSuccess) {
    return err;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int key_tiles = (a.stride + TILE_KEYS - 1) / TILE_KEYS;
  launch_score_chunk(a, row_begin, row_end - row_begin, key_tiles, s);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_qsa_pack_block_keys_i8(const void *src_f16, void *dst_i8, int32_t n_blocks,
                                                         int64_t stream) {
  if (n_blocks < 0 || (n_blocks > 0 && (src_f16 == nullptr || dst_i8 == nullptr))) {
    return cudaErrorInvalidValue;
  }
  if (n_blocks == 0) {
    return cudaSuccess;
  }
  const unsigned int blocks = static_cast<unsigned int>((n_blocks + PACK_WARPS - 1) / PACK_WARPS);
  qsa_block_keys_pack_i8_kernel<<<blocks, PACK_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half *>(src_f16), static_cast<uint8_t *>(dst_i8), n_blocks);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_qsa_dequant_block_keys_i8(const void *src_i8, void *dst_f16, int32_t n_blocks,
                                                            int64_t stream) {
  if (n_blocks < 0 || (n_blocks > 0 && (src_i8 == nullptr || dst_f16 == nullptr))) {
    return cudaErrorInvalidValue;
  }
  if (n_blocks == 0) {
    return cudaSuccess;
  }
  const size_t total_vecs = static_cast<size_t>(n_blocks) * ROW_VECS;
  const size_t grid = (total_vecs + PACK_THREADS - 1) / PACK_THREADS;
  const unsigned int blocks = static_cast<unsigned int>(grid < 65535u ? grid : 65535u);
  qsa_block_keys_dequant_i8_kernel<<<blocks, PACK_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint8_t *>(src_i8), static_cast<__half *>(dst_f16), n_blocks);
  return cudaGetLastError();
}
