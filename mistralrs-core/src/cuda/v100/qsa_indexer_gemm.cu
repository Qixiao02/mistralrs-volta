// Ported from 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM) at 3d56d991, Apache License 2.0; modified.
// See THIRD_PARTY_NOTICES.md.
// SM70 cuBLAS QSA indexer kernels: visible causal block counts, single-request paged key gather, float4 vectorized
// relu head-sum epilogue, and float4 + SMEM-cached exact lexicographic top-k over 4-column-aligned logits rows.

#include <cstdint>

#include <cub/block/block_scan.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int HEADS = 4;
constexpr int HEAD_DIM = 128;
constexpr int HALVES_PER_VEC = 8;
constexpr int ROW_VECS = HEAD_DIM / HALVES_PER_VEC;
constexpr float SCORE_DIVISOR = 11.3137084989847604f;
constexpr int VISIBLE_THREADS = 256;
constexpr int GATHER_THREADS = 256;
constexpr int GATHER_COLUMNS = GATHER_THREADS / ROW_VECS;
constexpr int EPILOGUE_COLUMNS = 256;
constexpr int EPILOGUE_THREADS = 128;
constexpr int FLOATS_PER_VEC = 4;
constexpr uintptr_t VEC_ALIGN_MASK = 15u;
constexpr int TOPK_THREADS = 256;
constexpr int TOPK_MIN_BLOCKS = 4;
constexpr int TOPK_BINS = 256;
constexpr uint32_t BIN_MASK = TOPK_BINS - 1;
constexpr int RADIX_BITS = 8;
constexpr int RADIX_PASSES = 4;
constexpr int TOP_SHIFT = 24;
constexpr uint32_t SIGN_BIT = 0x80000000u;
constexpr int COUNT_BITS = 32;
constexpr uint32_t CANDIDATE_CAP = 1536;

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

struct VisibleArgs {
  int *visible;
  TokenRows layout;
  PagedTables pg;
  int seq;
  int row0;
  int rows;
  int ratio;
};

struct GatherArgs {
  const __half *block_keys;
  __half *keys;
  uint8_t *key_valid;
  PagedTables pg;
  long long key_rows;
  int seq;
  int columns;
  int ratio;
};

struct EpilogueArgs {
  const float *scores;
  const int *visible;
  const uint8_t *key_valid;
  float *logits;
  int score_stride;
  int logits_stride;
  int rows;
  int width;
  int column_start;
};

struct TopkArgs {
  const float *logits;
  const int *lengths;
  int *selected;
  int *n_selected;
  int rows;
  int columns;
  int stride;
  int topk;
};

using TopkScan = cub::BlockScan<uint64_t, TOPK_THREADS>;

struct TopkShared {
  uint32_t histogram[TOPK_BINS];
  uint32_t candidates[CANDIDATE_CAP];
  TopkScan::TempStorage scan;
  uint32_t prefix;
  uint32_t pivot;
  uint32_t remaining;
  uint32_t cand_count;
  uint32_t coarse_count;
  uint32_t greater_seen;
  uint32_t equal_seen;
  uint32_t chunk_greater_base;
  uint32_t chunk_equal_base;
};

__global__ void __launch_bounds__(VISIBLE_THREADS) qsa_gemm_visible_kernel(VisibleArgs a) {
  const int i = blockIdx.x * VISIBLE_THREADS + threadIdx.x;
  if (i >= a.rows) {
    return;
  }
  const int t = a.row0 + i;
  const TokenRows &l = a.layout;
  int visible = 0;
  if ((l.tok_seq ? l.tok_seq[t] : t / l.q_len) == a.seq) {
    const int local = l.tok_seq ? l.tok_local[t] : t % l.q_len;
    const int len = l.seq_len ? l.seq_len[a.seq] : l.q_len;
    const int kv_len = static_cast<int>(a.pg.kv_lens[a.seq]);
    const int pos = kv_len - len + local;
    visible = max(min((pos + 1) / a.ratio, kv_len / a.ratio), 0);
  }
  a.visible[t] = visible;
}

__global__ void __launch_bounds__(GATHER_THREADS) qsa_gemm_gather_kernel(GatherArgs a) {
  const int column = blockIdx.x * GATHER_COLUMNS + threadIdx.x / ROW_VECS;
  const int vec = threadIdx.x % ROW_VECS;
  if (column >= a.columns) {
    return;
  }
  const PagedTables &pg = a.pg;
  const long long pos = static_cast<long long>(column) * a.ratio;
  const long long logical_page = pos / pg.block_size;
  long long row = -1;
  if (logical_page < pg.max_blocks_per_seq) {
    const int page = pg.block_tables[static_cast<size_t>(a.seq) * pg.max_blocks_per_seq + logical_page];
    if (page >= 0) {
      row = (static_cast<long long>(page) * pg.block_size + pos % pg.block_size) / a.ratio;
    }
  }
  const bool valid = row >= 0 && row < a.key_rows;
  uint4 key = make_uint4(0u, 0u, 0u, 0u);
  if (valid) {
    key = __ldg(reinterpret_cast<const uint4 *>(a.block_keys + row * HEAD_DIM) + vec);
  }
  reinterpret_cast<uint4 *>(a.keys + static_cast<size_t>(column) * HEAD_DIM)[vec] = key;
  if (vec == 0) {
    a.key_valid[column] = valid;
  }
}

__device__ __forceinline__ float logit_from_score(float score, int column, int visible, uint8_t valid) {
  return (column < visible && valid) ? __fdiv_rn(score, SCORE_DIVISOR) : -INFINITY;
}

__global__ void __launch_bounds__(EPILOGUE_THREADS) qsa_gemm_epilogue_kernel(EpilogueArgs a) {
  const int r = blockIdx.x;
  const int visible = a.visible[r];
  const float *scores = a.scores + static_cast<size_t>(r) * HEADS * a.score_stride;
  float *logits = a.logits + static_cast<size_t>(r) * a.logits_stride;
  const int tile_col0 = blockIdx.y * EPILOGUE_COLUMNS;

  // 4-col aligned strides enable 16B float4 vector reads across all 4 heads and 16B float4 stores into logits.
  const bool aligned4 = ((a.score_stride & (FLOATS_PER_VEC - 1)) == 0) &&
                        ((reinterpret_cast<uintptr_t>(scores) & VEC_ALIGN_MASK) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(logits + a.column_start) & VEC_ALIGN_MASK) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(a.key_valid + a.column_start) & 3u) == 0u);

  int scalar_start = tile_col0;
  if (aligned4) {
    const int vec_width = a.width & ~(FLOATS_PER_VEC - 1);
    const int c4 = tile_col0 + static_cast<int>(threadIdx.x) * FLOATS_PER_VEC;
    if (c4 < vec_width) {
      float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (int h = 0; h < HEADS; ++h) {
        const float4 v = __ldg(reinterpret_cast<const float4 *>(scores + static_cast<size_t>(h) * a.score_stride + c4));
        s0.x += fmaxf(v.x, 0.0f);
        s0.y += fmaxf(v.y, 0.0f);
        s0.z += fmaxf(v.z, 0.0f);
        s0.w += fmaxf(v.w, 0.0f);
      }
      const int col = a.column_start + c4;
      const uint32_t kv4 = *reinterpret_cast<const uint32_t *>(a.key_valid + col);
      float4 out4;
      out4.x = logit_from_score(s0.x, col + 0, visible, static_cast<uint8_t>(kv4 & 0xffu));
      out4.y = logit_from_score(s0.y, col + 1, visible, static_cast<uint8_t>((kv4 >> 8) & 0xffu));
      out4.z = logit_from_score(s0.z, col + 2, visible, static_cast<uint8_t>((kv4 >> 16) & 0xffu));
      out4.w = logit_from_score(s0.w, col + 3, visible, static_cast<uint8_t>((kv4 >> 24) & 0xffu));
      *reinterpret_cast<float4 *>(logits + col) = out4;
    }
    scalar_start = max(tile_col0, vec_width);
  }

  for (int c = scalar_start + static_cast<int>(threadIdx.x);
       c < min(tile_col0 + EPILOGUE_COLUMNS, a.width);
       c += EPILOGUE_THREADS) {
    const int column = a.column_start + c;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
      score += fmaxf(scores[static_cast<size_t>(h) * a.score_stride + c], 0.0f);
    }
    logits[column] = logit_from_score(score, column, visible, a.key_valid[column]);
  }
}

__device__ __forceinline__ uint32_t ordered_float_bits(float value) {
  const uint32_t bits = value == 0.0f ? 0u : __float_as_uint(value);
  return (bits & SIGN_BIT) ? ~bits : (bits | SIGN_BIT);
}

template <typename F>
__device__ __forceinline__ void scan_logits_row(const float *row_logits, uint32_t length, bool aligned4, F fn) {
  const uint32_t tx = threadIdx.x;
  if (aligned4) {
    const uint32_t vecs = length / FLOATS_PER_VEC;
    const float4 *row4 = reinterpret_cast<const float4 *>(row_logits);
    for (uint32_t i = tx; i < vecs; i += TOPK_THREADS) {
      const float4 v = __ldg(row4 + i);
      const uint32_t base = i * FLOATS_PER_VEC;
      fn(base + 0u, ordered_float_bits(v.x));
      fn(base + 1u, ordered_float_bits(v.y));
      fn(base + 2u, ordered_float_bits(v.z));
      fn(base + 3u, ordered_float_bits(v.w));
    }
    const uint32_t tail = vecs * FLOATS_PER_VEC + tx;
    if (tail < length) {
      fn(tail, ordered_float_bits(row_logits[tail]));
    }
  } else {
    for (uint32_t index = tx; index < length; index += TOPK_THREADS) {
      fn(index, ordered_float_bits(row_logits[index]));
    }
  }
}

__global__ void __launch_bounds__(TOPK_THREADS, TOPK_MIN_BLOCKS) qsa_gemm_topk_kernel(TopkArgs a) {
  __shared__ TopkShared shared;
  const uint32_t row = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t topk = a.topk;
  const int raw_length = a.lengths[row];
  const uint32_t length = raw_length > 0 ? min(static_cast<uint32_t>(raw_length), static_cast<uint32_t>(a.columns)) : 0u;
  const float *row_logits = a.logits + static_cast<uint64_t>(row) * a.stride;
  int *row_output = a.selected + static_cast<uint64_t>(row) * topk;
  if (tx == 0) {
    a.n_selected[row] = min(length, topk);
  }
  if (length <= topk) {
    for (uint32_t index = tx; index < topk; index += TOPK_THREADS) {
      row_output[index] = index < length ? static_cast<int>(index) : -1;
    }
    return;
  }

  const bool aligned4 = ((reinterpret_cast<uintptr_t>(row_logits) & VEC_ALIGN_MASK) == 0u);
  if (tx == 0) {
    shared.prefix = 0u;
    shared.remaining = topk;
    shared.cand_count = 0u;
    shared.coarse_count = 0u;
  }
  __syncthreads();

  auto choose_radix_bin = [&](int shift) {
    if (tx == 0) {
      uint32_t remaining = shared.remaining;
      for (int bin = TOPK_BINS - 1; bin >= 0; bin -= 1) {
        const uint32_t count = shared.histogram[bin];
        if (remaining > count) {
          remaining -= count;
        } else {
          shared.prefix |= static_cast<uint32_t>(bin) << shift;
          shared.remaining = remaining;
          if (shift == TOP_SHIFT) {
            shared.coarse_count = count;
          }
          break;
        }
      }
    }
    __syncthreads();
  };

  for (uint32_t bin = tx; bin < TOPK_BINS; bin += TOPK_THREADS) {
    shared.histogram[bin] = 0u;
  }
  __syncthreads();
  scan_logits_row(row_logits, length, aligned4, [&](uint32_t, uint32_t key) {
    atomicAdd(&shared.histogram[(key >> TOP_SHIFT) & BIN_MASK], 1u);
  });
  __syncthreads();
  choose_radix_bin(TOP_SHIFT);

  // Cache the winning coarse byte bucket in SMEM so passes 2 and 3 avoid rescanning HBM.
  const bool cached = shared.coarse_count <= CANDIDATE_CAP;
  for (int pass = 1; pass < RADIX_PASSES; ++pass) {
    for (uint32_t bin = tx; bin < TOPK_BINS; bin += TOPK_THREADS) {
      shared.histogram[bin] = 0u;
    }
    __syncthreads();
    const int shift = TOP_SHIFT - pass * RADIX_BITS;
    const uint32_t prefix = shared.prefix;
    const uint32_t prefix_mask = ~uint32_t{0} << (shift + RADIX_BITS);
    if (pass == 1) {
      scan_logits_row(row_logits, length, aligned4, [&](uint32_t, uint32_t key) {
        if ((key & prefix_mask) == prefix) {
          atomicAdd(&shared.histogram[(key >> shift) & BIN_MASK], 1u);
          if (cached) {
            const uint32_t slot = atomicAdd(&shared.cand_count, 1u);
            shared.candidates[slot] = key;
          }
        }
      });
    } else if (cached) {
      const uint32_t n_cand = shared.cand_count;
      for (uint32_t i = tx; i < n_cand; i += TOPK_THREADS) {
        const uint32_t key = shared.candidates[i];
        if ((key & prefix_mask) == prefix) {
          atomicAdd(&shared.histogram[(key >> shift) & BIN_MASK], 1u);
        }
      }
    } else {
      scan_logits_row(row_logits, length, aligned4, [&](uint32_t, uint32_t key) {
        if ((key & prefix_mask) == prefix) {
          atomicAdd(&shared.histogram[(key >> shift) & BIN_MASK], 1u);
        }
      });
    }
    __syncthreads();
    choose_radix_bin(shift);
  }

  if (tx == 0) {
    shared.pivot = shared.prefix;
    shared.greater_seen = 0u;
    shared.equal_seen = 0u;
  }
  __syncthreads();

  const uint32_t pivot = shared.pivot;
  const uint32_t rem_ties = shared.remaining;
  if (aligned4) {
    constexpr uint32_t CHUNK_ELEMS = TOPK_THREADS * FLOATS_PER_VEC;
    for (uint32_t base = 0; base < length; base += CHUNK_ELEMS) {
      const uint32_t idx0 = base + tx * FLOATS_PER_VEC;
      uint32_t gt0 = 0u, gt1 = 0u, gt2 = 0u, gt3 = 0u;
      uint32_t eq0 = 0u, eq1 = 0u, eq2 = 0u, eq3 = 0u;
      if (idx0 + FLOATS_PER_VEC <= length) {
        const float4 v = __ldg(reinterpret_cast<const float4 *>(row_logits + idx0));
        const uint32_t k0 = ordered_float_bits(v.x);
        const uint32_t k1 = ordered_float_bits(v.y);
        const uint32_t k2 = ordered_float_bits(v.z);
        const uint32_t k3 = ordered_float_bits(v.w);
        gt0 = k0 > pivot ? 1u : 0u;
        eq0 = k0 == pivot ? 1u : 0u;
        gt1 = k1 > pivot ? 1u : 0u;
        eq1 = k1 == pivot ? 1u : 0u;
        gt2 = k2 > pivot ? 1u : 0u;
        eq2 = k2 == pivot ? 1u : 0u;
        gt3 = k3 > pivot ? 1u : 0u;
        eq3 = k3 == pivot ? 1u : 0u;
      } else {
        if (idx0 + 0u < length) {
          const uint32_t k0 = ordered_float_bits(row_logits[idx0 + 0u]);
          gt0 = k0 > pivot ? 1u : 0u;
          eq0 = k0 == pivot ? 1u : 0u;
        }
        if (idx0 + 1u < length) {
          const uint32_t k1 = ordered_float_bits(row_logits[idx0 + 1u]);
          gt1 = k1 > pivot ? 1u : 0u;
          eq1 = k1 == pivot ? 1u : 0u;
        }
        if (idx0 + 2u < length) {
          const uint32_t k2 = ordered_float_bits(row_logits[idx0 + 2u]);
          gt2 = k2 > pivot ? 1u : 0u;
          eq2 = k2 == pivot ? 1u : 0u;
        }
        if (idx0 + 3u < length) {
          const uint32_t k3 = ordered_float_bits(row_logits[idx0 + 3u]);
          gt3 = k3 > pivot ? 1u : 0u;
          eq3 = k3 == pivot ? 1u : 0u;
        }
      }
      const uint32_t gt_sum = gt0 + gt1 + gt2 + gt3;
      const uint32_t eq_sum = eq0 + eq1 + eq2 + eq3;
      const uint64_t counts = (static_cast<uint64_t>(gt_sum) << COUNT_BITS) | eq_sum;
      uint64_t prefix_counts = 0;
      uint64_t aggregate_counts = 0;
      TopkScan(shared.scan).ExclusiveSum(counts, prefix_counts, aggregate_counts);
      __syncthreads();
      if (tx == 0) {
        shared.chunk_greater_base = shared.greater_seen;
        shared.chunk_equal_base = shared.equal_seen;
        shared.greater_seen += static_cast<uint32_t>(aggregate_counts >> COUNT_BITS);
        shared.equal_seen += static_cast<uint32_t>(aggregate_counts);
      }
      __syncthreads();
      uint32_t greater_before = shared.chunk_greater_base + static_cast<uint32_t>(prefix_counts >> COUNT_BITS);
      uint32_t equal_before = shared.chunk_equal_base + static_cast<uint32_t>(prefix_counts);
      if (gt0 || (eq0 && equal_before < rem_ties)) {
        row_output[greater_before + min(equal_before, rem_ties)] = static_cast<int>(idx0 + 0u);
      }
      greater_before += gt0;
      equal_before += eq0;
      if (gt1 || (eq1 && equal_before < rem_ties)) {
        row_output[greater_before + min(equal_before, rem_ties)] = static_cast<int>(idx0 + 1u);
      }
      greater_before += gt1;
      equal_before += eq1;
      if (gt2 || (eq2 && equal_before < rem_ties)) {
        row_output[greater_before + min(equal_before, rem_ties)] = static_cast<int>(idx0 + 2u);
      }
      greater_before += gt2;
      equal_before += eq2;
      if (gt3 || (eq3 && equal_before < rem_ties)) {
        row_output[greater_before + min(equal_before, rem_ties)] = static_cast<int>(idx0 + 3u);
      }
      __syncthreads();
    }
  } else {
    for (uint32_t base = 0; base < length; base += TOPK_THREADS) {
      const uint32_t index = base + tx;
      const uint32_t key = index < length ? ordered_float_bits(row_logits[index]) : 0u;
      const uint32_t greater = index < length && key > pivot ? 1u : 0u;
      const uint32_t equal = index < length && key == pivot ? 1u : 0u;
      const uint64_t counts = (static_cast<uint64_t>(greater) << COUNT_BITS) | equal;
      uint64_t prefix_counts = 0;
      uint64_t aggregate_counts = 0;
      TopkScan(shared.scan).ExclusiveSum(counts, prefix_counts, aggregate_counts);
      __syncthreads();
      if (tx == 0) {
        shared.chunk_greater_base = shared.greater_seen;
        shared.chunk_equal_base = shared.equal_seen;
        shared.greater_seen += static_cast<uint32_t>(aggregate_counts >> COUNT_BITS);
        shared.equal_seen += static_cast<uint32_t>(aggregate_counts);
      }
      __syncthreads();
      const uint32_t greater_before = shared.chunk_greater_base + static_cast<uint32_t>(prefix_counts >> COUNT_BITS);
      const uint32_t equal_before = shared.chunk_equal_base + static_cast<uint32_t>(prefix_counts);
      if (greater || (equal && equal_before < rem_ties)) {
        row_output[greater_before + min(equal_before, rem_ties)] = static_cast<int>(index);
      }
      __syncthreads();
    }
  }
}

}  // namespace

extern "C" int32_t mistralrs_v100_qsa_gemm_align_cols(int32_t cols) {
  return cols <= 0 ? FLOATS_PER_VEC : ((cols + FLOATS_PER_VEC - 1) & ~(FLOATS_PER_VEC - 1));
}

extern "C" int32_t mistralrs_v100_qsa_gemm_visible(VisibleArgs a, int64_t stream) {
  qsa_gemm_visible_kernel<<<(a.rows + VISIBLE_THREADS - 1) / VISIBLE_THREADS, VISIBLE_THREADS, 0,
                            reinterpret_cast<cudaStream_t>(stream)>>>(a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_qsa_gemm_gather(GatherArgs a, int64_t stream) {
  qsa_gemm_gather_kernel<<<(a.columns + GATHER_COLUMNS - 1) / GATHER_COLUMNS, GATHER_THREADS, 0,
                           reinterpret_cast<cudaStream_t>(stream)>>>(a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_qsa_gemm_epilogue(EpilogueArgs a, int64_t stream) {
  const dim3 grid(a.rows, (a.width + EPILOGUE_COLUMNS - 1) / EPILOGUE_COLUMNS);
  qsa_gemm_epilogue_kernel<<<grid, EPILOGUE_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(a);
  return cudaGetLastError();
}

extern "C" int32_t mistralrs_v100_qsa_gemm_topk(TopkArgs a, int64_t stream) {
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) {
    return err;
  }
  static uint32_t configured_topk_mask = 0u;
  const uint32_t dev_bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if ((configured_topk_mask & dev_bit) == 0u) {
    err = cudaFuncSetAttribute(
        qsa_gemm_topk_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) {
      return err;
    }
    configured_topk_mask |= dev_bit;
  }
  qsa_gemm_topk_kernel<<<a.rows, TOPK_THREADS, 0, reinterpret_cast<cudaStream_t>(stream)>>>(a);
  return cudaGetLastError();
}
