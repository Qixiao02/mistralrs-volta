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
constexpr int TOPK_MIN_BLOCKS = 4;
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
constexpr int MAX_BLOCKS = 1 << 16;
constexpr int MAX_WORDS = MAX_BLOCKS / WORD_BITS;
constexpr int CANDIDATES = 1280;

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
  const __half *keys;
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

// Key-stationary SM70 scorer: blockIdx.x stages 64 paged keys into ks[64] once per active sequence while each warp
// streams 4 queries directly through L1/L2 without query SMEM or inner-loop barriers.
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
#pragma unroll
      for (int i = 0; i < KEY_VECS; ++i) {
        const int idx = i * SCORE_THREADS + tx;
        const int j_local = idx / ROW_VECS;
        const int slot = idx % ROW_VECS;
        const int j = key0 + j_local;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        if (j < max_blocks_seq) {
          kv = __ldg(reinterpret_cast<const uint4 *>(
              a.keys + key_row(a, seq, j) * HEAD_DIM + slot * HALVES_PER_VEC));
        }
        *reinterpret_cast<uint4 *>(&ks[j_local][swz_slot(j_local, slot) * HALVES_PER_VEC]) = kv;
      }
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
        const bool active_a = __any_sync(FULL_MASK, lim_a > 0);
        const bool active_b = __any_sync(FULL_MASK, lim_b > 0);
        if (!active_a && !active_b) {
          continue;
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

__global__ void __launch_bounds__(TOPK_THREADS, TOPK_MIN_BLOCKS) qsa_tc_topk_kernel(SelectArgs a, int row0) {
  __shared__ unsigned int picked[MAX_WORDS];
  __shared__ union {
    unsigned int hist[TOPK_BINS];
    unsigned int ties[MAX_WORDS];
  } scratch;
  __shared__ unsigned int cand_key[CANDIDATES];
  __shared__ uint16_t cand_block[CANDIDATES];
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
  scratch.hist[tid] = 0u;
  for (int i = tid; i < words; i += TOPK_THREADS) {
    picked[i] = 0u;
  }
  if (tid == 0) {
    n_cand = 0u;
  }
  __syncthreads();

  for_each_key(row, nb, [&](int, unsigned int key) { atomicAdd(&scratch.hist[coarse_bin(key)], 1u); });
  __syncthreads();
  const Pick coarse = pick_bin_256(scratch.hist, a.topk, warp_sums, &pick);
  const int in_bin = scratch.hist[coarse.bin];
  const bool cached = in_bin <= CANDIDATES;
  __syncthreads();

  scratch.hist[tid] = 0u;
  __syncthreads();
  for_each_key(row, nb, [&](int j, unsigned int key) {
    const int bin = static_cast<int>(coarse_bin(key));
    if (bin > coarse.bin) {
      atomicOr(&picked[j / WORD_BITS], 1u << (j % WORD_BITS));
    } else if (bin == coarse.bin) {
      if (coarse.bin > 0) {
        atomicAdd(&scratch.hist[key >> TOP_BYTE_SHIFT], 1u);
      }
      if (cached) {
        const unsigned int c = atomicAdd(&n_cand, 1u);
        cand_block[c] = static_cast<uint16_t>(j);
        cand_key[c] = key;
      }
    }
  });
  __syncthreads();

  unsigned int need = a.topk - coarse.above;
  unsigned int pivot = 0u;
  if (coarse.bin > 0) {
    const Pick p0 = pick_bin_256(scratch.hist, need, warp_sums, &pick);
    need -= p0.above;
    unsigned int prefix = static_cast<unsigned int>(p0.bin) << TOP_BYTE_SHIFT;
    unsigned int mask = TOP_BYTE_MASK;

#pragma unroll
    for (int pass = 0; pass < REFINE_PASSES; ++pass) {
      const int shift = TOP_BYTE_SHIFT - (pass + 1) * RADIX_BITS;
      scratch.hist[tid] = 0u;
      __syncthreads();
      if (cached) {
        for (int i = tid; i < in_bin; i += TOPK_THREADS) {
          const unsigned int key = cand_key[i];
          if ((key & mask) == prefix) {
            atomicAdd(&scratch.hist[(key >> shift) & BYTE_MASK], 1u);
          }
        }
      } else {
        for_each_key(row, nb, [&](int, unsigned int key) {
          if (static_cast<int>(coarse_bin(key)) == coarse.bin && (key & mask) == prefix) {
            atomicAdd(&scratch.hist[(key >> shift) & BYTE_MASK], 1u);
          }
        });
      }
      __syncthreads();
      const Pick pf = pick_bin_256(scratch.hist, need, warp_sums, &pick);
      need -= pf.above;
      prefix |= static_cast<unsigned int>(pf.bin) << shift;
      mask |= BYTE_MASK << shift;
    }
    pivot = prefix;
  }

  for (int i = tid; i < words; i += TOPK_THREADS) {
    scratch.ties[i] = 0u;
  }
  __syncthreads();
  if (cached) {
    for (int i = tid; i < in_bin; i += TOPK_THREADS) {
      mark(picked, scratch.ties, cand_block[i], cand_key[i], pivot);
    }
  } else {
    for_each_key(row, nb, [&](int j, unsigned int key) {
      if (static_cast<int>(coarse_bin(key)) == coarse.bin) {
        mark(picked, scratch.ties, j, key, pivot);
      }
    });
  }
  __syncthreads();

  const int per = (words + TOPK_THREADS - 1) / TOPK_THREADS;
  const int w0 = min(tid * per, words);
  const int w1 = min(w0 + per, words);
  unsigned int local = 0u;
  for (int w = w0; w < w1; ++w) {
    local += __popc(scratch.ties[w]);
  }
  unsigned int seen = block_exclusive_sum(local, warp_sums);
  for (int w = w0; w < w1 && seen < need; ++w) {
    unsigned int bits = scratch.ties[w];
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

}  // namespace

extern "C" int32_t mistralrs_v100_qsa_tc_max_blocks() { return MAX_BLOCKS; }

// Scores and selects tokens [row_begin, row_end), chunk_rows at a time; stride must be 4-float aligned for float4.
extern "C" int32_t mistralrs_v100_qsa_tc_select(SelectArgs a, int32_t row_begin, int32_t row_end, int64_t stream) {
  if (a.stride <= 0 || a.stride > MAX_BLOCKS || a.stride % FLOATS_PER_VEC != 0 || row_begin < 0 ||
      row_begin > row_end || row_end > a.layout.n_tokens ||
      (row_begin < row_end && (row_begin % TILE_QUERIES != 0 || a.out_row0 > row_begin))) {
    return cudaErrorInvalidValue;
  }
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) {
    return err;
  }
  static uint32_t configured_mask = 0u;
  const uint32_t dev_bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if ((configured_mask & dev_bit) == 0u) {
    err = cudaFuncSetAttribute(
        qsa_tc_score_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        SCORE_CARVEOUT_PCT);
    if (err != cudaSuccess) {
      return err;
    }
    err = cudaFuncSetAttribute(
        qsa_tc_topk_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) {
      return err;
    }
    configured_mask |= dev_bit;
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int key_tiles = (a.stride + TILE_KEYS - 1) / TILE_KEYS;
  for (int row0 = row_begin; row0 < row_end; row0 += a.chunk_rows) {
    const int rows = std::min(a.chunk_rows, row_end - row0);
    const int query_tiles = (rows + TILE_QUERIES - 1) / TILE_QUERIES;
    const int min_groups = (query_tiles + MAX_TILES_PER_GROUP - 1) / MAX_TILES_PER_GROUP;
    const int target_groups = (TARGET_SCORE_CTAS + key_tiles - 1) / key_tiles;
    const int q_groups = std::max(1, std::min(query_tiles, std::max(min_groups, target_groups)));
    const int tiles_per_group = (query_tiles + q_groups - 1) / q_groups;
    const int active_q_groups = (query_tiles + tiles_per_group - 1) / tiles_per_group;
    qsa_tc_score_kernel<<<dim3(key_tiles, active_q_groups), SCORE_THREADS, 0, s>>>(a, row0, rows, tiles_per_group);
    qsa_tc_topk_kernel<<<rows, TOPK_THREADS, 0, s>>>(a, row0);
  }
  return cudaGetLastError();
}
