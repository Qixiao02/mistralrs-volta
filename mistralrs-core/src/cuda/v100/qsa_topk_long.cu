// Ported from 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM) at 3d56d991, Apache License 2.0; modified.
// See THIRD_PARTY_NOTICES.md.
// QSA block top-k for long decode rows on SM70 after 1Cat's persistent top-k: rows up to 8192 blocks take a 2048-bin
// f16 histogram, longer rows up to the radix threshold a 256-bin coarse pass plus f32 radix refinement, and rows past
// it a group of CTAs that radix-selects the row through global histograms. Every path picks the top-k by f32 bits,
// admits pivot ties lowest block first and writes the blocks in ascending order.

#include <cmath>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Same layouts as Q4Tokens and Q4Paged in qwen4_exp.cu; both arrive by value from Rust.
struct TopkTokens {
  const int *tok_seq;
  const int *tok_local;
  const int *seq_start;
  const int *seq_len;
  int n_tokens;
  int n_seqs;
  int q_len;
};

struct TopkPaged {
  const int *block_tables;
  const unsigned int *kv_lens;
  int max_blocks_per_seq;
  int block_size;
};

// scores [tokens, stride] f32 holds each token's (pos + 1) / ratio block scores; selected [tokens, topk].
struct TopkArgs {
  const float *scores;
  int *selected;
  int *n_selected;
  TopkTokens tokens;
  TopkPaged paged;
  void *states;
  int stride;
  int topk;
  int ratio;
  int radix_threshold;
};

// From mistralrs_v100_qsa_topk_long_plan; states must hold workspace_bytes.
struct TopkPlan {
  int groups;
  int ctas_per_group;
  int chunk;
  long long workspace_bytes;
};

namespace {

constexpr int WARP = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;
constexpr int THREADS = 1024;
constexpr int WARPS = THREADS / WARP;
constexpr int RADIX = 256;
// 1Cat pads its radix histograms; bin 256 stays zero as the suffix-sum sentinel.
constexpr int RADIX_PAD = RADIX + 128;
constexpr int DECODE_BINS = 2048;
// HIST2048_THRESHOLD
constexpr int DECODE_MAX_LEN = 8192;
constexpr int VEC = 4;
constexpr int DECODE_VECS = DECODE_MAX_LEN / VEC / THREADS;
constexpr int DECODE_ITEMS = DECODE_VECS * VEC;
// RADIX_THRESHOLD: the longest row one CTA takes, which the selection bitmaps cover.
constexpr int MAX_SINGLE_LEN = 32768;
constexpr int WORD_BITS = 32;
constexpr int BITMAP_WORDS = MAX_SINGLE_LEN / WORD_BITS;
// Threshold-bin blocks kept in shared memory (1Cat's decode DBUF); past it a pass rescans the row.
constexpr int CANDIDATES = 3708;
constexpr int MAX_TOPK = 2048;
// 32 CTAs * 8192 keys/CTA = 262144 blocks (1M tokens at ratio=4).
constexpr int MAX_GROUP_CTAS = 32;
// Ordered keys a CTA of a group holds.
constexpr int MAX_CHUNK = 8192;
constexpr int RADIX_ROUNDS = 4;
constexpr int SCALARS = 8;

static_assert(WARPS == WARP, "warp 0 scans the warp totals");
static_assert(DECODE_BINS == 2 * THREADS, "two decode bins per thread");
static_assert(BITMAP_WORDS <= THREADS, "one bitmap word per thread");
static_assert(MAX_TOPK <= CANDIDATES, "an exact threshold bin always fits");

enum SingleScalar { S_THRESHOLD, S_REMAINING, S_REFINE, S_COUNT0, S_COUNT1 };
enum GroupScalar { G_PREFIX, G_REMAINING, G_BIN, G_NEXT };

struct SingleSmem {
  // The 2048 decode bins, else two RADIX_PAD radix buffers.
  unsigned int hist[DECODE_BINS];
  int cand[2][CANDIDATES];
  unsigned int picked[BITMAP_WORDS];
  unsigned int ties[BITMAP_WORDS];
  unsigned int warp_sums[WARPS];
  int scalars[SCALARS];
};

struct GroupSmem {
  unsigned int local_hist[RADIX];
  unsigned int suffix[RADIX];
  unsigned long long warp_sums[WARPS];
  unsigned int scalars[SCALARS];
  unsigned int keys[MAX_CHUNK];
};

union TopkSmem {
  SingleSmem single;
  GroupSmem group;
};

// Coordination of one group's CTAs; the launcher zeroes it before every launch.
struct RowState {
  // Triple buffered: a round adds into one while CTA 0 clears the next and nobody reads the third.
  unsigned int hist[3][RADIX];
  int arrival;
  unsigned int gt[MAX_GROUP_CTAS];
  unsigned int eq[MAX_GROUP_CTAS];
};

// convert_to_uint32_v2: unsigned order of the f32 values.
__device__ __forceinline__ uint32_t ordered_key(float x) {
  const uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ uint32_t half_key(float x) {
  const uint32_t bits = __half_as_ushort(__float2half_rn(x));
  return (bits & 0x8000u) ? (~bits & 0xffffu) : (bits | 0x8000u);
}

// decode_bin: the top 11 bits of the f16 key.
struct DecodeBins {
  static __device__ __forceinline__ uint32_t bin(float x) { return half_key(x) >> 5; }
};

// convert_to_uint8: the top byte of the f16 key.
struct CoarseBins {
  static __device__ __forceinline__ uint32_t bin(float x) { return half_key(x) >> 8; }
};

__device__ __forceinline__ int load_volatile(const int *p) { return *reinterpret_cast<const volatile int *>(p); }

__device__ __forceinline__ void mark(unsigned int *bits, int idx) {
  atomicOr(&bits[idx / WORD_BITS], 1u << (idx % WORD_BITS));
}

// Exclusive prefix sum of v in thread order; *total receives the block's sum. Every thread must call.
template <typename U> __device__ __forceinline__ U block_exclusive_sum(U v, U *warp_sums, U *total) {
  const int lane = threadIdx.x % WARP;
  const int warp = threadIdx.x / WARP;
  U x = v;
#pragma unroll
  for (int o = 1; o < WARP; o <<= 1) {
    const U y = __shfl_up_sync(FULL_MASK, x, o);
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
    U w = warp_sums[lane];
#pragma unroll
    for (int o = 1; o < WARP; o <<= 1) {
      const U y = __shfl_up_sync(FULL_MASK, w, o);
      if (lane >= o) {
        w += y;
      }
    }
    warp_sums[lane] = w;
  }
  __syncthreads();
  *total = warp_sums[WARPS - 1];
  return x - v + (warp > 0 ? warp_sums[warp - 1] : U(0));
}

// r0[i] becomes the count of bins >= i, ping-ponging through r1; r0 must hold a synced histogram.
__device__ __forceinline__ void suffix_sum(unsigned int *r0, unsigned int *r1) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned int *src = (i & 1) ? r1 : r0;
    unsigned int *dst = (i & 1) ? r0 : r1;
    if (threadIdx.x < RADIX) {
      const int stride = 1 << i;
      unsigned int v = src[threadIdx.x];
      if (threadIdx.x + stride < RADIX) {
        v += src[threadIdx.x + stride];
      }
      dst[threadIdx.x] = v;
    }
    __syncthreads();
  }
}

// Four scores from `base`; scores past len read as -inf. Aligned rows load whole vectors.
__device__ __forceinline__ void load4(const float *row, int base, int len, bool aligned, float (&v)[VEC]) {
  if (aligned && base + VEC - 1 < len) {
    const float4 f = __ldcg(reinterpret_cast<const float4 *>(row + base));
    v[0] = f.x;
    v[1] = f.y;
    v[2] = f.z;
    v[3] = f.w;
  } else {
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
      v[k] = base + k < len ? __ldcg(row + base + k) : -INFINITY;
    }
  }
}

// Appends idx for the lanes that take it, one atomic per warp; counts all of them, stores the first CANDIDATES.
// Every lane of the warp must call.
__device__ __forceinline__ void push_candidate(bool take, int idx, int *count, int *cand) {
  const unsigned int m = __ballot_sync(FULL_MASK, take);
  if (m == 0u) {
    return;
  }
  const int lane = threadIdx.x % WARP;
  int base = 0;
  if (lane == 0) {
    base = atomicAdd(count, __popc(m));
  }
  base = __shfl_sync(FULL_MASK, base, 0);
  if (take) {
    const int pos = base + __popc(m & ((1u << lane) - 1u));
    if (pos < CANDIDATES) {
      cand[pos] = idx;
    }
  }
}

// f(block, key) for the candidates: the buffered ones while they fit, else every block of the row in the coarse bin
// whose key matches prefix under mask.
template <class Bins, class F>
__device__ __forceinline__ void for_candidates(const float *row, int len, uint32_t coarse, uint32_t count,
                                               const int *cand, uint32_t prefix, uint32_t mask, F f) {
  if (count <= (uint32_t)CANDIDATES) {
    for (int i = threadIdx.x; i < (int)count; i += THREADS) {
      const int idx = cand[i];
      f(idx, ordered_key(row[idx]));
    }
  } else {
    for (int idx = threadIdx.x; idx < len; idx += THREADS) {
      const float x = row[idx];
      const uint32_t key = ordered_key(x);
      if (Bins::bin(x) == coarse && (key & mask) == prefix) {
        f(idx, key);
      }
    }
  }
}

// The f32 radix passes over the coarse threshold bin: marks blocks above the final pivot as picked and, past the last
// byte, the pivot's ties; returns how many ties to admit. `remaining` is less than the candidate count. With
// hist_ready the candidates' top key bytes are already counted in hist.
template <class Bins>
__device__ uint32_t refine(const float *row, int len, uint32_t coarse, uint32_t remaining, uint32_t count,
                           bool hist_ready, SingleSmem &s) {
  const int tx = threadIdx.x;
  unsigned int *r0 = s.hist;
  unsigned int *r1 = s.hist + RADIX_PAD;
  uint32_t prefix = 0u;
  uint32_t mask = 0u;
  int src = 0;
  if (!hist_ready) {
    if (tx < RADIX + 1) {
      r0[tx] = 0u;
    }
    __syncthreads();
    for_candidates<Bins>(row, len, coarse, count, s.cand[src], prefix, mask,
                         [&](int, uint32_t key) { atomicAdd(&r0[key >> 24], 1u); });
    __syncthreads();
  }
  for (int pass = 0; pass < RADIX_ROUNDS; ++pass) {
    const int shift = 24 - 8 * pass;
    const int dst = src ^ 1;
    suffix_sum(r0, r1);
    if (tx < RADIX && r0[tx] > remaining && r0[tx + 1] <= remaining) {
      s.scalars[S_REFINE] = tx;
      s.scalars[S_COUNT0 + dst] = 0;
    }
    __syncthreads();
    const uint32_t thr = s.scalars[S_REFINE];
    remaining -= r0[thr + 1];
    if (remaining == 0u) {
      for_candidates<Bins>(row, len, coarse, count, s.cand[src], prefix, mask, [&](int idx, uint32_t key) {
        if (((key >> shift) & 0xffu) > thr) {
          mark(s.picked, idx);
        }
      });
      return 0u;
    }
    __syncthreads();
    if (tx < RADIX + 1) {
      r0[tx] = 0u;
    }
    __syncthreads();
    for_candidates<Bins>(row, len, coarse, count, s.cand[src], prefix, mask, [&](int idx, uint32_t key) {
      const uint32_t b = (key >> shift) & 0xffu;
      if (b > thr) {
        mark(s.picked, idx);
      } else if (b == thr) {
        if (pass == RADIX_ROUNDS - 1) {
          mark(s.ties, idx);
        } else {
          const int pos = atomicAdd(&s.scalars[S_COUNT0 + dst], 1);
          if (pos < CANDIDATES) {
            s.cand[dst][pos] = idx;
          }
          atomicAdd(&r0[(key >> (shift - 8)) & 0xffu], 1u);
        }
      }
    });
    __syncthreads();
    prefix |= thr << shift;
    mask |= 0xffu << shift;
    count = s.scalars[S_COUNT0 + dst];
    src = dst;
  }
  return remaining;
}

// Admits the `need` lowest-indexed ties, then writes every picked block of the row in ascending order.
__device__ void emit(int *out, int len, uint32_t need, SingleSmem &s) {
  const int tx = threadIdx.x;
  const int words = (len + WORD_BITS - 1) / WORD_BITS;
  uint32_t total;
  if (need > 0u) {
    const uint32_t t = tx < words ? s.ties[tx] : 0u;
    uint32_t seen = block_exclusive_sum<uint32_t>(__popc(t), s.warp_sums, &total);
    if (tx < words && seen < need) {
      uint32_t bits = t;
      uint32_t keep = 0u;
      for (; bits != 0u && seen < need; ++seen) {
        const uint32_t low = bits & (0u - bits);
        keep |= low;
        bits ^= low;
      }
      s.picked[tx] |= keep;
    }
    __syncthreads();
  }
  const uint32_t p = tx < words ? s.picked[tx] : 0u;
  uint32_t slot = block_exclusive_sum<uint32_t>(__popc(p), s.warp_sums, &total);
  for (uint32_t bits = p; bits != 0u; bits &= bits - 1u) {
    out[slot++] = tx * WORD_BITS + __ffs((int)bits) - 1;
  }
}

__device__ void clear_row_state(int len, SingleSmem &s) {
  const int words = (len + WORD_BITS - 1) / WORD_BITS;
  for (int i = threadIdx.x; i < words; i += THREADS) {
    s.picked[i] = 0u;
    s.ties[i] = 0u;
  }
  if (threadIdx.x < SCALARS) {
    s.scalars[threadIdx.x] = 0;
  }
}

// histogram_2048_topk: rows of at most 8192 blocks, read once into registers.
__device__ void decode_topk(const float *row, int len, int topk, int *out, SingleSmem &s) {
  const int tx = threadIdx.x;
  __syncthreads();
  for (int i = tx; i < DECODE_BINS; i += THREADS) {
    s.hist[i] = 0u;
  }
  clear_row_state(len, s);
  __syncthreads();

  const bool aligned = (reinterpret_cast<uintptr_t>(row) & 15) == 0;
  uint32_t bins[DECODE_ITEMS];
#pragma unroll
  for (int it = 0; it < DECODE_VECS; ++it) {
    const int base = (tx + it * THREADS) * VEC;
    float v[VEC];
    load4(row, base, len, aligned, v);
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
      const bool ok = base + k < len;
      bins[it * VEC + k] = ok ? DecodeBins::bin(v[k]) : 0u;
      if (ok) {
        atomicAdd(&s.hist[bins[it * VEC + k]], 1u);
      }
    }
  }
  __syncthreads();

  // Threshold bin: at least topk blocks in the bins at or above it, fewer above it.
  const uint32_t h0 = s.hist[2 * tx];
  const uint32_t h1 = s.hist[2 * tx + 1];
  uint32_t total;
  const uint32_t before = block_exclusive_sum<uint32_t>(h0 + h1, s.warp_sums, &total);
  const uint32_t ge0 = total - before;
  const uint32_t ge1 = ge0 - h0;
  const uint32_t ge2 = ge1 - h1;
  const uint32_t k = topk;
  if (ge0 >= k && ge1 < k) {
    s.scalars[S_THRESHOLD] = 2 * tx;
    s.scalars[S_REMAINING] = k - ge1;
  }
  if (ge1 >= k && ge2 < k) {
    s.scalars[S_THRESHOLD] = 2 * tx + 1;
    s.scalars[S_REMAINING] = k - ge2;
  }
  __syncthreads();
  const uint32_t thr = s.scalars[S_THRESHOLD];
  const uint32_t remaining = s.scalars[S_REMAINING];

#pragma unroll
  for (int it = 0; it < DECODE_VECS; ++it) {
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const int idx = (tx + it * THREADS) * VEC + j;
      const bool ok = idx < len;
      const uint32_t b = bins[it * VEC + j];
      if (ok && b > thr) {
        mark(s.picked, idx);
      }
      push_candidate(ok && b == thr, idx, &s.scalars[S_COUNT0], s.cand[0]);
    }
  }
  __syncthreads();
  const uint32_t n_cand = s.scalars[S_COUNT0];
  uint32_t need = 0u;
  if (n_cand <= remaining) {
    for (int i = tx; i < (int)n_cand; i += THREADS) {
      mark(s.picked, s.cand[0][i]);
    }
  } else {
    need = refine<DecodeBins>(row, len, thr, remaining, n_cand, false, s);
  }
  __syncthreads();
  emit(out, len, need, s);
}

// histogram_256_topk: rows past 8192 blocks up to the radix threshold.
__device__ void medium_topk(const float *row, int len, int topk, int *out, SingleSmem &s) {
  const int tx = threadIdx.x;
  unsigned int *r0 = s.hist;
  unsigned int *r1 = s.hist + RADIX_PAD;
  __syncthreads();
  if (tx < RADIX + 1) {
    r0[tx] = 0u;
  }
  clear_row_state(len, s);
  __syncthreads();
  for (int idx = tx; idx < len; idx += THREADS) {
    atomicAdd(&r0[CoarseBins::bin(row[idx])], 1u);
  }
  __syncthreads();
  suffix_sum(r0, r1);
  const uint32_t k = topk;
  if (tx < RADIX && r0[tx] > k && r0[tx + 1] <= k) {
    s.scalars[S_THRESHOLD] = tx;
  }
  __syncthreads();
  const uint32_t thr = s.scalars[S_THRESHOLD];
  const uint32_t remaining = k - r0[thr + 1];
  if (remaining == 0u) {
    for (int idx = tx; idx < len; idx += THREADS) {
      if (CoarseBins::bin(row[idx]) > thr) {
        mark(s.picked, idx);
      }
    }
    __syncthreads();
    emit(out, len, 0u, s);
    return;
  }
  __syncthreads();
  if (tx < RADIX + 1) {
    r0[tx] = 0u;
  }
  __syncthreads();
  for (int idx = tx; idx < len; idx += THREADS) {
    const float x = row[idx];
    const uint32_t b = CoarseBins::bin(x);
    if (b > thr) {
      mark(s.picked, idx);
    } else if (b == thr) {
      const int pos = atomicAdd(&s.scalars[S_COUNT0], 1);
      if (pos < CANDIDATES) {
        s.cand[0][pos] = idx;
      }
      atomicAdd(&r0[ordered_key(x) >> 24], 1u);
    }
  }
  __syncthreads();
  const uint32_t need = refine<CoarseBins>(row, len, thr, remaining, s.scalars[S_COUNT0], true, s);
  __syncthreads();
  emit(out, len, need, s);
}

// Arrives at the group's next barrier and waits for all of its CTAs.
__device__ __forceinline__ void group_barrier(RowState *st, int ctas, int &phase) {
  __syncthreads();
  ++phase;
  if (threadIdx.x == 0) {
    __threadfence();
    atomicAdd(&st->arrival, 1);
    while (load_volatile(&st->arrival) < phase * ctas) {
    }
    __threadfence();
  }
  __syncthreads();
}

// radix_topk: a row past the radix threshold, `chunk` blocks per CTA of the group. Global histograms combine the four
// radix rounds; the CTAs then exchange their counts above and at the pivot so each writes its blocks in order.
__device__ void group_topk(const float *row, int len, int topk, int *out, int cta, int ctas, int chunk, RowState *st,
                           int &phase, int &round, GroupSmem &s) {
  const int tx = threadIdx.x;
  const int begin = cta * chunk;
  const int n = begin < len ? min(chunk, len - begin) : 0;
  __syncthreads();
  const float *src = row + begin;
  if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
    const int vecs = n / VEC;
    for (int i = tx; i < vecs; i += THREADS) {
      const float4 v = *reinterpret_cast<const float4 *>(src + i * VEC);
      s.keys[i * VEC] = ordered_key(v.x);
      s.keys[i * VEC + 1] = ordered_key(v.y);
      s.keys[i * VEC + 2] = ordered_key(v.z);
      s.keys[i * VEC + 3] = ordered_key(v.w);
    }
    for (int i = vecs * VEC + tx; i < n; i += THREADS) {
      s.keys[i] = ordered_key(src[i]);
    }
  } else {
    for (int i = tx; i < n; i += THREADS) {
      s.keys[i] = ordered_key(src[i]);
    }
  }
  if (tx == 0) {
    s.scalars[G_PREFIX] = 0u;
    s.scalars[G_REMAINING] = topk;
  }
  group_barrier(st, ctas, phase);

  for (int r = 0; r < RADIX_ROUNDS; ++r, ++round) {
    const int shift = 24 - 8 * r;
    const uint32_t prefix = s.scalars[G_PREFIX];
    const uint32_t remaining = s.scalars[G_REMAINING];
    unsigned int *cur = st->hist[round % 3];
    unsigned int *next = st->hist[(round + 1) % 3];
    for (int i = tx; i < RADIX; i += THREADS) {
      s.local_hist[i] = 0u;
    }
    __syncthreads();
    const uint32_t mask = r == 0 ? 0u : ~0u << (32 - 8 * r);
    for (int i = tx; i < n; i += THREADS) {
      const uint32_t key = s.keys[i];
      if ((key & mask) == prefix) {
        atomicAdd(&s.local_hist[(key >> shift) & 0xffu], 1u);
      }
    }
    __syncthreads();
    for (int i = tx; i < RADIX; i += THREADS) {
      if (s.local_hist[i] > 0u) {
        atomicAdd(&cur[i], s.local_hist[i]);
      }
    }
    if (cta == 0) {
      for (int i = tx; i < RADIX; i += THREADS) {
        next[i] = 0u;
      }
    }
    group_barrier(st, ctas, phase);

    for (int i = tx; i < RADIX; i += THREADS) {
      s.suffix[i] = __ldcg(&cur[i]);
    }
    __syncthreads();
    for (int stride = 1; stride < RADIX; stride *= 2) {
      uint32_t v = 0u;
      if (tx < RADIX) {
        v = s.suffix[tx];
        if (tx + stride < RADIX) {
          v += s.suffix[tx + stride];
        }
      }
      __syncthreads();
      if (tx < RADIX) {
        s.suffix[tx] = v;
      }
      __syncthreads();
    }
    if (tx == 0) {
      s.scalars[G_BIN] = 0u;
      s.scalars[G_NEXT] = remaining;
    }
    __syncthreads();
    if (tx < RADIX) {
      const uint32_t ge = s.suffix[tx];
      const uint32_t gt = tx + 1 < RADIX ? s.suffix[tx + 1] : 0u;
      if (ge >= remaining && gt < remaining) {
        s.scalars[G_BIN] = tx;
        s.scalars[G_NEXT] = remaining - gt;
      }
    }
    __syncthreads();
    if (tx == 0) {
      s.scalars[G_PREFIX] = prefix | (s.scalars[G_BIN] << shift);
      s.scalars[G_REMAINING] = s.scalars[G_NEXT];
    }
    __syncthreads();
  }

  // Everything above the pivot is in, plus the `need` lowest-indexed ties; each thread owns a contiguous run.
  const uint32_t pivot = s.scalars[G_PREFIX];
  const uint32_t need = s.scalars[G_REMAINING];
  const int per = (n + THREADS - 1) / THREADS;
  const int i0 = min(tx * per, n);
  const int i1 = min(i0 + per, n);
  uint32_t gt = 0u;
  uint32_t eq = 0u;
  for (int i = i0; i < i1; ++i) {
    const uint32_t key = s.keys[i];
    gt += key > pivot ? 1u : 0u;
    eq += key == pivot ? 1u : 0u;
  }
  unsigned long long total;
  const unsigned long long before =
      block_exclusive_sum<unsigned long long>(((unsigned long long)gt << 32) | eq, s.warp_sums, &total);
  if (tx == 0) {
    st->gt[cta] = (uint32_t)(total >> 32);
    st->eq[cta] = (uint32_t)total;
  }
  group_barrier(st, ctas, phase);
  uint32_t gt_before = (uint32_t)(before >> 32);
  uint32_t eq_before = (uint32_t)before;
  for (int c = 0; c < cta; ++c) {
    gt_before += __ldcg(&st->gt[c]);
    eq_before += __ldcg(&st->eq[c]);
  }
  uint32_t slot = gt_before + min(eq_before, need);
  for (int i = i0; i < i1; ++i) {
    const uint32_t key = s.keys[i];
    if (key > pivot) {
      out[slot++] = begin + i;
    } else if (key == pivot) {
      if (eq_before < need) {
        out[slot++] = begin + i;
      }
      ++eq_before;
    }
  }
}

// Complete blocks in token t's causal context, 0 for padding.
__device__ __forceinline__ int blocks_of(const TopkArgs &a, int t) {
  const TopkTokens &l = a.tokens;
  const int seq = l.tok_seq ? l.tok_seq[t] : t / l.q_len;
  if (seq < 0) {
    return 0;
  }
  const int len = l.seq_len ? l.seq_len[seq] : l.q_len;
  const int local = l.tok_seq ? l.tok_local[t] : t % l.q_len;
  const int pos = (int)a.paged.kv_lens[seq] - len + local;
  return pos < 0 ? 0 : (pos + 1) / a.ratio;
}

// persistent_topk_kernel: group g takes rows g, g + groups, ...; its CTA 0 alone takes rows up to the radix threshold.
__global__ void __launch_bounds__(THREADS, 2) qsa_topk_long_kernel(const TopkArgs a, const TopkPlan plan) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  TopkSmem &sm = *reinterpret_cast<TopkSmem *>(smem_raw);
  const int ctas = plan.ctas_per_group;
  const int group = blockIdx.x / ctas;
  const int cta = blockIdx.x % ctas;
  const int groups = gridDim.x / ctas;
  if (cta != 0 && a.stride <= a.radix_threshold) {
    return;
  }
  RowState *st = ctas > 1 ? static_cast<RowState *>(a.states) + group : nullptr;
  int phase = 0;
  int round = 0;
  for (int row = group; row < a.tokens.n_tokens; row += groups) {
    const int nb = blocks_of(a, row);
    const float *scores = a.scores + (size_t)row * a.stride;
    int *out = a.selected + (size_t)row * a.topk;
    if (nb <= a.radix_threshold) {
      if (cta == 0) {
        if (nb <= a.topk) {
          for (int i = threadIdx.x; i < a.topk; i += THREADS) {
            out[i] = i < nb ? i : -1;
          }
        } else if (nb <= DECODE_MAX_LEN) {
          decode_topk(scores, nb, a.topk, out, sm.single);
        } else {
          medium_topk(scores, nb, a.topk, out, sm.single);
        }
        if (threadIdx.x == 0) {
          a.n_selected[row] = min(nb, a.topk);
        }
      }
      continue;
    }
    group_topk(scores, nb, a.topk, out, cta, ctas, plan.chunk, st, phase, round, sm.group);
    if (cta == 0 && threadIdx.x == 0) {
      a.n_selected[row] = a.topk;
    }
  }
}

} // namespace

extern "C" int32_t mistralrs_v100_qsa_topk_long_max_topk() { return MAX_TOPK; }

// Longest row (and score stride) the CTA groups cover.
extern "C" int32_t mistralrs_v100_qsa_topk_long_max_stride() { return MAX_GROUP_CTAS * MAX_CHUNK; }

// Launch shape from shapes alone: rows past radix_threshold blocks split over ceil(stride / 8192) CTAs, and every CTA
// of the grid stays resident on its own SM so the group barriers cannot stall.
extern "C" int32_t mistralrs_v100_qsa_topk_long_plan(int32_t rows, int32_t stride, int32_t topk,
                                                    int32_t radix_threshold, TopkPlan *plan) {
  if (rows < 0 || stride < 1 || topk < 1 || topk > MAX_TOPK || radix_threshold < DECODE_MAX_LEN ||
      radix_threshold > MAX_SINGLE_LEN || stride > MAX_GROUP_CTAS * MAX_CHUNK) {
    return cudaErrorInvalidValue;
  }
  int ctas = 1;
  int chunk = 0;
  if (stride > radix_threshold) {
    ctas = (stride + MAX_CHUNK - 1) / MAX_CHUNK;
    chunk = ((stride + ctas - 1) / ctas + VEC - 1) / VEC * VEC;
  }
  int device = 0;
  int sms = 0;
  cudaError_t err = cudaGetDevice(&device);
  if (err == cudaSuccess) {
    err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  }
  if (err != cudaSuccess) {
    return err;
  }
  const int resident_groups = sms / ctas > 1 ? sms / ctas : 1;
  plan->groups = rows < resident_groups ? (rows > 0 ? rows : 1) : resident_groups;
  plan->ctas_per_group = ctas;
  plan->chunk = chunk;
  plan->workspace_bytes = ctas > 1 ? (long long)plan->groups * (long long)sizeof(RowState) : 0;
  return cudaSuccess;
}

extern "C" int32_t mistralrs_v100_qsa_topk_long(TopkArgs a, TopkPlan plan, int64_t stream) {
  if (a.topk < 1 || a.topk > MAX_TOPK || a.ratio < 1 || a.radix_threshold < DECODE_MAX_LEN ||
      a.radix_threshold > MAX_SINGLE_LEN || plan.groups < 1 || plan.ctas_per_group < 1 ||
      plan.ctas_per_group > MAX_GROUP_CTAS || (plan.ctas_per_group > 1 && a.states == nullptr) ||
      (long long)plan.ctas_per_group * plan.chunk < (plan.ctas_per_group > 1 ? a.stride : 0)) {
    return cudaErrorInvalidValue;
  }
  if (a.tokens.n_tokens == 0) {
    return cudaSuccess;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  if (plan.ctas_per_group > 1) {
    const cudaError_t err = cudaMemsetAsync(a.states, 0, (size_t)plan.workspace_bytes, s);
    if (err != cudaSuccess) {
      return err;
    }
  }
  qsa_topk_long_kernel<<<plan.groups * plan.ctas_per_group, THREADS, sizeof(TopkSmem), s>>>(a, plan);
  return cudaGetLastError();
}
